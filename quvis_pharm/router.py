"""Unified Specialist Router & Autonomous Local HTTP Daemon for QuVis-Pharm v6.2.

Routes every medicinal-chemistry query to the strongest trained specialist (or cascades them)
using the artifacts published to Hugging Face Hub (`Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b`):

  1. Bulk Zero-Shot Virtual Screening (`N = 1..100,000`) -> Tier-1 Stage-1B Ensemble (`0.208–0.210` ΔAUPRC)
  2. Top-K Cascade / Quantitative Potency (`pAct`)       -> Stage-1B -> Stage-2 Qwen3.5-9B (`0.718` MAE)
  3. Exact Enantiomer `(R)/(S)` Comparison               -> Trained 5-Fold Stage-1 Chiral (`68.2%` Enant Acc)
  4. Diastereomer / Assay-Conditioned Stereo Cliff       -> Warm-Start + 5-Fold + optional Stage-2 (`0.655` AUROC)
  5. 589.3 nm Optical Rotation (`+`/`-`)                 -> Stage-2 / Warm-Start (`78.3%` Acc, `100%` Mirror Flip)
  6. Grounded Medicinal-Chemistry Q&A (`explain`)        -> Stage-1B/Chiral evidence -> Stage-2 Qwen3.5-9B

Designed for autonomous operation on Apple Silicon Mac Studio (Unified Memory: CPU Tier-1/Chiral
+ lazy `mps` `bf16` Stage-2 Qwen3.5-9B) as well as NVIDIA CUDA GPUs and CPU-only servers.
"""

from __future__ import annotations

import json
import logging
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from quvis_pharm.serve import (
    DEFAULT_HF_REPO,
    AssayStreamEncoderCache,
    LiveMace3DEncoder,
    QuVisChiralEngine,
    QuVisScreenEngine,
    QuVisStage2LLMEngine,
    ResolvedModelBundle,
    classify_stereoisomer_pair,
    enumerate_stereoisomers_smiles,
    resolve_model_bundle,
)

logger = logging.getLogger("quvis_pharm.router")

_OPTICAL_KEYWORDS = (
    "optical rotation",
    "589",
    "dextrorotatory",
    "levorotatory",
    "polarimeter",
    "chidek",
    "specific rotation",
)


def _normalize_smiles_list(raw: Any) -> List[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        s = raw.strip()
        return [s] if s else []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    raise ValueError(f"'smiles' must be a list of SMILES strings (or single string), got {type(raw).__name__}")


def _normalize_supports(raw: Any) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    if not raw:
        return out
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"'support_smiles' must be a list, got {type(raw).__name__}")
    for item in raw:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                lbl_i = int(item[1])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid support label in {item!r}: expected 0 or 1") from exc
            out.append((str(item[0]).strip(), 1 if lbl_i > 0 else 0))
        elif isinstance(item, dict) and "smiles" in item:
            lbl = item.get("label", item.get("active", item.get("y", 1)))
            try:
                lbl_i = int(lbl)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid support label in {item!r}: expected 0 or 1") from exc
            out.append((str(item["smiles"]).strip(), 1 if lbl_i > 0 else 0))
        elif isinstance(item, str) and ":" in item:
            sm, lb = item.rsplit(":", 1)
            try:
                lbl_i = int(lb.strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid support string {item!r}: expected 'SMILES:1' or 'SMILES:0'") from exc
            out.append((sm.strip(), 1 if lbl_i > 0 else 0))
        else:
            raise ValueError(f"Invalid support entry {item!r}; expected [smiles, 0|1] or 'SMILES:1'")
    return out


def _bounded_int(val: Any, *, name: str, default: int, lo: int, hi: int) -> int:
    if val is None:
        return default
    try:
        iv = int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer parameter '{name}': {val!r}") from exc
    if iv < lo or iv > hi:
        raise ValueError(f"Parameter '{name}'={iv} out of allowed bounds [{lo}, {hi}]")
    return iv


class QuVisRouter:
    """Unified auto-router orchestrating Stage-1B, Trained 3D Chiral, and lazy Stage-2 Qwen3.5-9B."""

    def __init__(
        self,
        *,
        bundle: Optional[ResolvedModelBundle] = None,
        enable_stage2_llm: bool = False,
        enable_live_mace: bool = False,
        enable_pubchemdeberta: bool = False,
        enable_esm2: bool = False,
        use_stage2_span1_for_tier1: bool = False,
        device_pref: str = "auto",
        stage2_dtype: str = "auto",
        load_in_4bit: bool = False,
        stage2_potency_max_n: int = 16,
        stage2_model_override: Optional[Any] = None,
    ) -> None:
        self.bundle = bundle or ResolvedModelBundle()
        self.enable_stage2_llm = bool(enable_stage2_llm or stage2_model_override is not None)
        self.use_stage2_span1_for_tier1 = bool(use_stage2_span1_for_tier1)
        self.device_pref = device_pref
        self.stage2_potency_max_n = int(stage2_potency_max_n)
        # Separate locks so fast CPU Tier-1 /screen NEVER blocks behind slow MPS Stage-2 /explain calls!
        self._tier1_lock = threading.RLock()
        self._stage2_lock = threading.RLock()

        self.live_mace: Optional[LiveMace3DEncoder] = (
            LiveMace3DEncoder(device_pref=device_pref) if enable_live_mace else None
        )
        self.assay_cache = AssayStreamEncoderCache(
            enable_pubchemdeberta=enable_pubchemdeberta,
            enable_esm2=enable_esm2,
            device_pref=device_pref,
        )

        # Tier 1: Fast Stage-1 5-Fold + Stage-1B Residual LightGBM + Woodbury CCA
        self.screen_engine = QuVisScreenEngine(
            stage1_dir=self.bundle.stage1_dir,
            stage1b_bundle=self.bundle.stage1b_bundle,
            tfidf_path=self.bundle.tfidf_path,
            fp2d_meta_path=self.bundle.fp2d_meta_path,
            device_pref=device_pref,
        )

        # Tier 2 Chiral: Shares loaded 5-fold weights (zero duplicate RAM!) + loads warm-start
        self.chiral_engine = QuVisChiralEngine(
            stage1_dir=None if self.screen_engine.fold_models else self.bundle.stage1_dir,
            stage1_warmstart=self.bundle.stage1_warmstart,
            tfidf_path=self.bundle.tfidf_path,
            fp2d_meta_path=self.bundle.fp2d_meta_path,
            shared_fold_models=self.screen_engine.fold_models if self.screen_engine.fold_models else None,
            live_mace=self.live_mace,
            device_pref=device_pref,
        )

        # Tier 2 LLM: Strictly lazy until a routed call requests Stage-2 (0 GB RAM when idle!)
        self.stage2_engine = QuVisStage2LLMEngine(
            checkpoint_path=self.bundle.stage2_checkpoint,
            tfidf_path=self.bundle.tfidf_path,
            fp2d_meta_path=self.bundle.fp2d_meta_path,
            live_mace=self.live_mace,
            device_pref=device_pref,
            dtype_pref=stage2_dtype,
            load_in_4bit=load_in_4bit,
            model_override=stage2_model_override,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: Union[str, Path] = DEFAULT_HF_REPO,
        *,
        enable_stage2_llm: bool = False,
        enable_live_mace: bool = False,
        enable_pubchemdeberta: bool = False,
        enable_esm2: bool = False,
        device_pref: str = "auto",
        stage2_dtype: str = "auto",
        load_in_4bit: bool = False,
        cache_dir: Optional[Union[str, Path]] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
    ) -> "QuVisRouter":
        """Load the full unified QuVis-Pharm v6.2 specialist suite from HF Hub or a local directory."""
        p_cand = Path(repo_or_dir).expanduser()
        if p_cand.exists():
            bundle = resolve_model_bundle(bundle_dir=p_cand)
        else:
            bundle = resolve_model_bundle(
                hf_repo=str(repo_or_dir),
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
            )
        return cls(
            bundle=bundle,
            enable_stage2_llm=enable_stage2_llm,
            enable_live_mace=enable_live_mace,
            enable_pubchemdeberta=enable_pubchemdeberta,
            enable_esm2=enable_esm2,
            device_pref=device_pref,
            stage2_dtype=stage2_dtype,
            load_in_4bit=load_in_4bit,
        )

    def preload_stage2(self) -> bool:
        with self._stage2_lock:
            self.enable_stage2_llm = True
            return self.stage2_engine.preload()

    def unload_stage2(self) -> None:
        with self._stage2_lock:
            self.stage2_engine.unload()

    def status(self) -> Dict[str, Any]:
        with self._stage2_lock:
            s2_loaded = self.stage2_engine.is_loaded
            s2_err = self.stage2_engine.load_error
        return {
            "status": "ok",
            "bundle": self.bundle.to_summary_dict(),
            "tier1_screen": {
                "device": str(self.screen_engine.device),
                "n_stage1_folds": len(self.screen_engine.fold_models),
                "has_stage1b_lgbm_cca": self.screen_engine.has_stage1b,
            },
            "tier2_chiral": {
                "device": str(self.chiral_engine.device),
                "n_stage1_folds": len(self.chiral_engine.fold_models),
                "has_warmstart": self.chiral_engine.warmstart_model is not None,
                "live_mace_enabled": self.live_mace is not None,
                "live_mace_loaded": bool(self.live_mace and self.live_mace.is_loaded),
            },
            "tier2_stage2_llm": {
                "enabled": self.enable_stage2_llm,
                "available": self.stage2_engine.is_available,
                "loaded": s2_loaded,
                "device": str(self.stage2_engine.device),
                "dtype": self.stage2_engine.eff_dtype,
                "load_error": s2_err,
            },
        }

    def _resolve_assay_streams(
        self, assay_text: str, target_sequence: Optional[str] = None
    ) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
        h_bio = self.assay_cache.encode_bio(assay_text)
        h_esm = self.assay_cache.encode_esm2(target_sequence)
        # Opt-in only so Tier-1 /screen scores stay 100% deterministic across Stage-2 load/unload cycles!
        h_llm = None
        if self.use_stage2_span1_for_tier1 and self.stage2_engine.is_loaded:
            with self._stage2_lock:
                h_llm = self.assay_cache.encode_llm_from_loaded_stage2(assay_text, self.stage2_engine)
        return h_llm, h_bio, h_esm

    def classify_task(self, request: Dict[str, Any]) -> Tuple[str, str]:
        """Determine the optimal routing task (`screen | cascade | potency | compare | optical | explain`)."""
        explicit = str(request.get("task") or "auto").strip().lower()
        if explicit in ("screen", "cascade", "potency", "compare", "optical", "explain"):
            return explicit, f"explicit task={explicit}"
        if explicit != "auto":
            raise ValueError(f"Unknown task {explicit!r}; expected one of auto|screen|cascade|potency|compare|optical|explain")

        question = str(request.get("question") or "").strip()
        assay_text = str(request.get("assay_text") or request.get("assay") or "").strip()
        smiles_list = _normalize_smiles_list(request.get("smiles"))
        smiles_a = str(request.get("smiles_a") or "").strip()
        smiles_b = str(request.get("smiles_b") or "").strip()
        cascade_k = _bounded_int(request.get("cascade_top_k"), name="cascade_top_k", default=0, lo=0, hi=64)
        prioritize = str(request.get("prioritize") or "").strip().lower()
        q_low = question.lower()

        # If a user asks an open-ended question ("Why is this dextrorotatory?"), route to `explain`
        # so the question is actually answered (only route to `optical` if there's no question or it's a pure sign request!)
        if question:
            is_pure_sign_ask = any(kw in q_low for kw in _OPTICAL_KEYWORDS) and not any(
                w in q_low for w in ("why", "explain", "how", "compare", "suggest", "modify")
            )
            if is_pure_sign_ask and not assay_text and (len(smiles_list) == 1 or smiles_a):
                return "optical", "auto-detected 589 nm optical rotation sign query"
            return "explain", "auto-detected natural-language medicinal chemistry question"

        if smiles_a:
            if smiles_b or request.get("support_smiles") or request.get("supports") or assay_text:
                return "compare", "auto-detected stereoisomer comparison (smiles_a provided)"
            # Single smiles_a with no assay/supports: if already stereodefined (1 isomer), treat as optical; else enumerate!
            try:
                isos = enumerate_stereoisomers_smiles(smiles_a, max_isomers=2)
                if len(isos) < 2:
                    return "optical", "auto-detected single defined molecule optical rotation query"
            except ValueError:
                pass
            return "compare", "auto-detected racemic stereoisomer enumeration & comparison"

        # Auto-detect true stereoisomer pairs (NOT racemic_vs_defined!) passed in a 2-element smiles list
        if len(smiles_list) == 2:
            rel, _ = classify_stereoisomer_pair(smiles_list[0], smiles_list[1])
            if rel in ("enantiomer", "diastereomer"):
                return "compare", f"auto-detected {rel} stereoisomer pair in 2-SMILES input"

        if len(smiles_list) == 1 and not assay_text:
            return "optical", "auto-detected single-molecule optical rotation query (no bioassay provided)"

        if cascade_k > 0:
            return "cascade", f"auto-selected Stage-1B -> Stage-2 cascade (top_k={cascade_k})"

        if prioritize == "potency" and 0 < len(smiles_list) <= self.stage2_potency_max_n:
            return "potency", f"auto-selected Stage-2 potency refinement (N={len(smiles_list)} <= {self.stage2_potency_max_n})"

        return "screen", f"auto-selected Tier-1 Stage-1B virtual screening (N={len(smiles_list)})"

    def _stage2_can_run(self, request_use_stage2: Optional[bool] = None) -> bool:
        """Strictly enforce `self.enable_stage2_llm` as a hard server-side memory guardrail!"""
        if not self.enable_stage2_llm:
            return False
        if request_use_stage2 is False:
            return False
        return bool(self.stage2_engine.is_available)

    # ------------------------------------------------------------------
    # Specialist Entrypoints
    # ------------------------------------------------------------------

    def screen(
        self,
        assay_text: str,
        smiles_list: Sequence[str],
        *,
        target_sequence: Optional[str] = None,
        flag_chiral_hits: bool = True,
    ) -> Dict[str, Any]:
        """Tier-1 ultra-fast zero-shot virtual screening via Stage-1B (`0.208–0.210` ΔAUPRC)."""
        t0 = time.perf_counter()
        smis = _normalize_smiles_list(smiles_list)
        if not smis:
            raise ValueError("'smiles' must contain at least one SMILES string for screening.")
        with self._tier1_lock:
            h_llm, h_bio, h_esm = self._resolve_assay_streams(assay_text, target_sequence)
            ranked = self.screen_engine.screen(
                assay_text, smis, h_llm_vec=h_llm, h_bio_vec=h_bio, h_esm_vec=h_esm
            )
        warnings: List[str] = []
        n_invalid = sum(1 for r in ranked if not r.get("valid_smiles", True))
        if n_invalid > 0:
            warnings.append(f"{n_invalid} invalid SMILES could not be parsed by RDKit and were placed at the bottom.")
        if flag_chiral_hits:
            for row in ranked[:25]:
                if not row.get("valid_smiles", True):
                    row["num_enumerated_stereoisomers"] = 0
                    row["has_untested_stereoisomers"] = False
                    continue
                try:
                    isos = enumerate_stereoisomers_smiles(row["smiles"], max_isomers=4)
                    row["num_enumerated_stereoisomers"] = len(isos)
                    row["has_untested_stereoisomers"] = bool(len(isos) > 1)
                except Exception:
                    row["num_enumerated_stereoisomers"] = 1
                    row["has_untested_stereoisomers"] = False
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        specialist = (
            f"stage1b_lgbm_cca_ensemble ({len(self.screen_engine.fold_models)} folds)"
            if self.screen_engine.has_stage1b
            else (
                f"stage1_neural ({len(self.screen_engine.fold_models)} folds)"
                if self.screen_engine.fold_models
                else "untrained_fallback"
            )
        )
        return {
            "routing_decision": {
                "selected_task": "screen",
                "specialists_used": [specialist],
                "cascade_applied": False,
                "device": str(self.screen_engine.device),
                "hf_repo": self.bundle.hf_repo,
                "latency_ms": elapsed_ms,
                "warnings": warnings,
            },
            "assay_text": assay_text,
            "n_compounds": len(smis),
            "ranked": ranked,
        }

    def cascade_screen(
        self,
        assay_text: str,
        smiles_list: Sequence[str],
        *,
        top_k: int = 10,
        target_sequence: Optional[str] = None,
        prompt_mode: str = "with_smiles",
        generate_rationale: bool = False,
        num_confs: int = 4,
        use_stage2: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Two-stage cascade: Stage-1B ranks ALL `N` compounds -> Stage-2 Qwen3.5-9B refines Top-`K` valid hits!"""
        t0 = time.perf_counter()
        base = self.screen(assay_text, smiles_list, target_sequence=target_sequence, flag_chiral_hits=True)
        ranked = base["ranked"]
        specialists = list(base["routing_decision"]["specialists_used"])
        warnings = list(base["routing_decision"]["warnings"])
        cascade_applied = False

        valid_top_rows = [r for r in ranked if r.get("valid_smiles", True)][: max(int(top_k), 0)]
        k_eff = len(valid_top_rows)

        if k_eff > 0 and self._stage2_can_run(use_stage2):
            top_smis = [r["smiles"] for r in valid_top_rows]
            try:
                _, h_bio, h_esm = self._resolve_assay_streams(assay_text, target_sequence)
                with self._stage2_lock:
                    s2_rows = self.stage2_engine.score_potency(
                        assay_text,
                        top_smis,
                        prompt_mode=prompt_mode,
                        num_confs=num_confs,
                        h_bio_vec=h_bio,
                        h_esm_vec=h_esm,
                        generate_rationale=generate_rationale,
                    )
                for r_t1, r_s2 in zip(valid_top_rows, s2_rows):
                    r_t1["stage2_pred_pact"] = r_s2["stage2_pred_pact"]
                    r_t1["stage2_activity_prob"] = r_s2["stage2_activity_prob"]
                    r_t1["stage2_logit"] = r_s2["stage2_logit"]
                    r_t1["stage2_pred_label"] = r_s2["stage2_pred_label"]
                    r_t1["stage1b_pred_pact"] = r_t1["pred_pact"]
                    r_t1["pred_pact"] = r_s2["stage2_pred_pact"]
                    if "stage2_generation" in r_s2:
                        r_t1["stage2_generation"] = r_s2["stage2_generation"]
                specialists.append(f"stage2_qwen_chem_deepstack (top_k={k_eff}, 0.718_pact_mae)")
                cascade_applied = True
            except Exception as exc:
                warnings.append(f"Stage-2 cascade skipped ({type(exc).__name__}: {exc}); returned Stage-1B rankings.")
        elif int(top_k) > 0:
            warnings.append(
                "Stage-2 LLM is disabled on this server or checkpoint unavailable; returned Stage-1B rankings only. "
                "Start with --with-stage2 / enable_stage2_llm=True for Top-K Stage-2 potency refinement."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "routing_decision": {
                "selected_task": "cascade",
                "specialists_used": specialists,
                "cascade_applied": cascade_applied,
                "cascade_top_k": k_eff if cascade_applied else 0,
                "device": f"tier1={self.screen_engine.device}, stage2={self.stage2_engine.device}",
                "hf_repo": self.bundle.hf_repo,
                "latency_ms": elapsed_ms,
                "warnings": warnings,
            },
            "assay_text": assay_text,
            "n_compounds": len(ranked),
            "ranked": ranked,
        }

    def compare(
        self,
        smiles_a: str,
        smiles_b: Optional[str] = None,
        *,
        support_smiles: Sequence[Tuple[str, int]] = (),
        assay_text: str = "",
        target_sequence: Optional[str] = None,
        num_confs: int = 8,
        use_stage2: Optional[bool] = None,
        generate_rationale: bool = False,
        include_sdf: bool = False,
    ) -> Dict[str, Any]:
        """Route stereoisomer comparison: 5-fold chiral (68.2% enantiomers) + optional Stage-2 (0.655 AUROC)."""
        t0 = time.perf_counter()
        if not (smiles_a or "").strip():
            raise ValueError("'smiles_a' (or 2 SMILES in 'smiles') is required for stereoisomer comparison.")
        warnings: List[str] = []
        with self._tier1_lock:
            h_llm, h_bio, h_esm = self._resolve_assay_streams(assay_text, target_sequence)
            res = self.chiral_engine.compare_stereoisomers(
                smiles_a,
                smiles_b,
                support_smiles=support_smiles,
                assay_text=assay_text,
                num_confs=num_confs,
                h_llm_vec=h_llm,
                h_bio_vec=h_bio,
                h_esm_vec=h_esm,
            )
        if not include_sdf:
            res.pop("sdf_a", None)
            res.pop("sdf_b", None)
        if res.get("warning"):
            warnings.append(str(res["warning"]))
        if res.get("relation") in ("distinct_connectivity", "identical", "racemic_vs_defined"):
            warnings.append(
                f"Input pair has relation={res['relation']!r} (not a matched stereoisomer pair); "
                "interpret eutomer comparison accordingly."
            )

        specialists = [str(res.get("specialist_used") or "untrained_local_chiral_3d")]
        stage2_corroboration: Optional[Dict[str, Any]] = None

        is_diast = res.get("relation") == "diastereomer"
        want_s2 = bool(generate_rationale or use_stage2 is True or (is_diast and use_stage2 is None and self.enable_stage2_llm))
        if want_s2 and "error" not in res:
            if self._stage2_can_run(use_stage2):
                try:
                    with self._stage2_lock:
                        stage2_corroboration = self.stage2_engine.compare_stereoisomers(
                            res["smiles_a"],
                            res["smiles_b"],
                            assay_text=assay_text,
                            support_smiles=support_smiles,
                            num_confs=num_confs,
                            h_bio_vec=h_bio,
                            h_esm_vec=h_esm,
                            generate_rationale=generate_rationale,
                        )
                    specialists.append("stage2_qwen_chem_deepstack")
                    res["stage2_corroboration"] = stage2_corroboration
                    res["specialists_agree"] = bool(
                        res["preferred_eutomer"] == stage2_corroboration["preferred_eutomer"]
                    )
                except Exception as exc:
                    warnings.append(f"Stage-2 chiral corroboration skipped ({type(exc).__name__}: {exc}).")
            elif generate_rationale or use_stage2 is True:
                warnings.append(
                    "Stage-2 LLM was requested for chiral corroboration/rationale, but Stage-2 is disabled on this server."
                )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "routing_decision": {
                "selected_task": "compare",
                "relation_detected": res.get("relation", "unknown"),
                "specialists_used": specialists,
                "cascade_applied": stage2_corroboration is not None,
                "device": str(self.chiral_engine.device),
                "hf_repo": self.bundle.hf_repo,
                "latency_ms": elapsed_ms,
                "warnings": warnings,
            },
            "result": res,
        }

    def optical(
        self,
        smiles: str,
        *,
        num_confs: int = 8,
        use_stage2: Optional[bool] = None,
        generate_rationale: bool = False,
        include_sdf: bool = False,
        mol_dict_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Route 589.3 nm optical rotation sign (`+`/`-`) to Stage-2 (78.3%) or Warm-Start+5Fold (78.3%)."""
        t0 = time.perf_counter()
        if not (smiles or "").strip() and mol_dict_override is None:
            raise ValueError("'smiles' is required for 589 nm optical rotation prediction.")
        warnings: List[str] = []
        specialists: List[str] = []

        prefer_s2 = bool(
            (use_stage2 is True or generate_rationale or (use_stage2 is None and self.enable_stage2_llm and self.stage2_engine.is_loaded))
            and self._stage2_can_run(use_stage2)
        )
        res: Dict[str, Any]
        if prefer_s2:
            try:
                with self._stage2_lock:
                    res = self.stage2_engine.predict_optical_rotation(
                        smiles,
                        num_confs=num_confs,
                        mol_dict_override=mol_dict_override,
                        generate_rationale=generate_rationale,
                    )
                specialists.append("stage2_qwen_chem_deepstack")
            except Exception as exc:
                warnings.append(f"Stage-2 optical failed ({type(exc).__name__}: {exc}); falling back to Stage-1 warm-start.")
                prefer_s2 = False

        if not prefer_s2:
            with self._tier1_lock:
                res = self.chiral_engine.predict_optical_rotation(
                    smiles, num_confs=num_confs, mol_dict_override=mol_dict_override
                )
            specialists.append(str(res.get("specialist_used") or "stage1_chiral_optical"))

        if res.get("warning"):
            warnings.append(str(res["warning"]))
        if not include_sdf:
            res.pop("sdf", None)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "routing_decision": {
                "selected_task": "optical",
                "specialists_used": specialists,
                "cascade_applied": False,
                "device": str(self.stage2_engine.device if prefer_s2 else self.chiral_engine.device),
                "hf_repo": self.bundle.hf_repo,
                "latency_ms": elapsed_ms,
                "warnings": warnings,
            },
            "result": res,
        }

    def explain(
        self,
        question: str,
        *,
        assay_text: str = "",
        smiles_list: Sequence[str] = (),
        smiles_a: Optional[str] = None,
        smiles_b: Optional[str] = None,
        support_smiles: Sequence[Tuple[str, int]] = (),
        target_sequence: Optional[str] = None,
        max_new_tokens: int = 256,
        use_stage2: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Grounded medicinal-chemistry Q&A: computes exact Stage-1B/Chiral evidence -> Stage-2 Qwen3.5-9B."""
        t0 = time.perf_counter()
        specialists: List[str] = []
        warnings: List[str] = []
        evidence: Dict[str, Any] = {}
        ctx_lines: List[str] = []

        smis = _normalize_smiles_list(smiles_list)
        sa = smiles_a or (smis[0] if len(smis) >= 1 else None)
        sb = smiles_b or (smis[1] if len(smis) == 2 else None)

        if assay_text.strip() and smis:
            sc_out = self.screen(assay_text, smis, target_sequence=target_sequence, flag_chiral_hits=True)
            evidence["tier1_screening"] = sc_out["ranked"]
            specialists.extend(sc_out["routing_decision"]["specialists_used"])
            top_lines = [
                f"Rank {r['rank']}: {r['smiles']} (prob={r['activity_prob']}, RefLib_pct={r['reflib_percentile']}%, pred_pAct={r['pred_pact']})"
                for r in sc_out["ranked"][:5]
                if r.get("valid_smiles", True)
            ]
            if top_lines:
                ctx_lines.append("Tier-1 Stage-1B Screening Summary:\n" + "\n".join(top_lines))

        if sa and sb:
            rel, _ = classify_stereoisomer_pair(sa, sb)
            if rel in ("enantiomer", "diastereomer"):
                cmp_out = self.compare(
                    sa, sb, support_smiles=support_smiles, assay_text=assay_text, use_stage2=False, include_sdf=False
                )
                evidence["tier2_chiral"] = cmp_out["result"]
                specialists.extend(cmp_out["routing_decision"]["specialists_used"])
                cr = cmp_out["result"]
                ctx_lines.append(
                    f"Tier-2 3D Chiral Audit ({cr['relation']}): preferred={cr['preferred_eutomer']}, "
                    f"score_clean={cr['score_clean']}, score_mirror={cr['score_mirror_P_neg_I']}, "
                    f"badge={cr['mirror_flip_trust_badge']}."
                )

        llm_answer: Optional[str] = None
        if self._stage2_can_run(use_stage2):
            try:
                with self._stage2_lock:
                    ex = self.stage2_engine.explain(
                        question,
                        assay_text=assay_text,
                        smiles_a=sa,
                        smiles_b=sb,
                        support_smiles=support_smiles,
                        context_summary="\n".join(ctx_lines),
                        max_new_tokens=max_new_tokens,
                    )
                llm_answer = ex["answer"]
                specialists.append("stage2_qwen_chem_deepstack")
            except Exception as exc:
                warnings.append(f"Stage-2 explanation failed ({type(exc).__name__}: {exc}); returning structured quantitative evidence.")
        else:
            warnings.append(
                "Stage-2 LLM is disabled on this server or checkpoint unavailable; returned quantitative Stage-1B/Chiral evidence. "
                "Start with --with-stage2 / enable_stage2_llm=True to generate natural-language explanations."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "routing_decision": {
                "selected_task": "explain",
                "specialists_used": specialists,
                "cascade_applied": bool(evidence and llm_answer is not None),
                "device": str(self.stage2_engine.device if llm_answer is not None else self.screen_engine.device),
                "hf_repo": self.bundle.hf_repo,
                "latency_ms": elapsed_ms,
                "warnings": warnings,
            },
            "question": question,
            "answer": llm_answer,
            "quantitative_evidence": evidence,
        }

    def route(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Single unified JSON-in / JSON-out auto-router entrypoint."""
        if not isinstance(request, dict):
            raise ValueError("Request payload must be a JSON object.")
        task, reason = self.classify_task(request)
        assay_text = str(request.get("assay_text") or request.get("assay") or "").strip()
        target_seq = request.get("target_sequence")
        smiles_list = _normalize_smiles_list(request.get("smiles"))
        smiles_a = str(request.get("smiles_a") or "").strip() or None
        smiles_b = str(request.get("smiles_b") or "").strip() or None
        supports = _normalize_supports(request.get("support_smiles") or request.get("supports"))
        question = str(request.get("question") or "").strip()
        default_k = min(len(smiles_list), 16) if task == "potency" else 0
        cascade_k = _bounded_int(request.get("cascade_top_k"), name="cascade_top_k", default=default_k, lo=0, hi=64)
        num_confs = _bounded_int(request.get("num_confs"), name="num_confs", default=8, lo=1, hi=16)
        max_new_tok = _bounded_int(request.get("max_new_tokens"), name="max_new_tokens", default=256, lo=1, hi=1024)
        use_s2 = request.get("use_stage2", None)
        gen_rat = bool(request.get("generate_rationale", False))
        include_sdf = bool(request.get("include_sdf", False))

        if task == "screen":
            out = self.screen(assay_text, smiles_list, target_sequence=target_seq)
        elif task in ("cascade", "potency"):
            out = self.cascade_screen(
                assay_text,
                smiles_list,
                top_k=max(cascade_k, 1) if smiles_list else 0,
                target_sequence=target_seq,
                prompt_mode=str(request.get("prompt_mode") or "with_smiles"),
                generate_rationale=gen_rat,
                num_confs=min(num_confs, 4),
                use_stage2=use_s2,
            )
            if task == "potency":
                out["routing_decision"]["selected_task"] = "potency"
        elif task == "compare":
            sa = smiles_a or (smiles_list[0] if len(smiles_list) >= 1 else "")
            sb = smiles_b or (smiles_list[1] if len(smiles_list) >= 2 else None)
            out = self.compare(
                sa,
                sb,
                support_smiles=supports,
                assay_text=assay_text,
                target_sequence=target_seq,
                num_confs=num_confs,
                use_stage2=use_s2,
                generate_rationale=gen_rat,
                include_sdf=include_sdf,
            )
        elif task == "optical":
            smi_opt = smiles_a or (smiles_list[0] if smiles_list else "")
            out = self.optical(
                smi_opt,
                num_confs=num_confs,
                use_stage2=use_s2,
                generate_rationale=gen_rat,
                include_sdf=include_sdf,
            )
        elif task == "explain":
            out = self.explain(
                question or "Explain the pharmacology and stereochemical findings.",
                assay_text=assay_text,
                smiles_list=smiles_list,
                smiles_a=smiles_a,
                smiles_b=smiles_b,
                support_smiles=supports,
                target_sequence=target_seq,
                max_new_tokens=max_new_tok,
                use_stage2=use_s2,
            )
        else:
            raise ValueError(f"Unsupported task: {task!r}")

        out["routing_decision"]["routing_reason"] = reason
        return out


# ---------------------------------------------------------------------------
# Autonomous Persistent Local HTTP JSON Daemon (Stdlib — Zero Extra Deps!)
# ---------------------------------------------------------------------------

def create_http_daemon_server(
    router: QuVisRouter,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    max_body_bytes: int = 10 * 1024 * 1024,
    socket_timeout: float = 30.0,
) -> ThreadingHTTPServer:
    """Create a thread-safe local HTTP JSON server exposing `QuVisRouter` for autonomous agents."""

    class _QuVisHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            try:
                self.request.settimeout(float(socket_timeout))
            except Exception:
                pass

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("[daemon] %s - %s", self.address_string(), format % args)

        def _send_json(self, status_code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> Dict[str, Any]:
            raw_len = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header") from exc
            if length < 0 or length > max_body_bytes:
                raise ValueError(f"Request body exceeds limit ({max_body_bytes} bytes)")
            if length == 0:
                return {}
            data = self.rfile.read(length)
            parsed = json.loads(data.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("JSON request body must be an object")
            return parsed

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            if path in ("/", "/health", "/status"):
                self._send_json(200, router.status())
                return
            self._send_json(404, {"error": f"Unknown GET endpoint: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0].rstrip("/")
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON request: {exc}"})
                return

            try:
                if path == "/route":
                    self._send_json(200, router.route(body))
                elif path == "/screen":
                    k_val = _bounded_int(body.get("cascade_top_k"), name="cascade_top_k", default=0, lo=0, hi=64)
                    body["task"] = "cascade" if k_val > 0 else "screen"
                    self._send_json(200, router.route(body))
                elif path == "/compare":
                    body["task"] = "compare"
                    self._send_json(200, router.route(body))
                elif path == "/optical":
                    body["task"] = "optical"
                    self._send_json(200, router.route(body))
                elif path == "/explain":
                    body["task"] = "explain"
                    self._send_json(200, router.route(body))
                elif path == "/unload_stage2":
                    router.unload_stage2()
                    self._send_json(200, {"status": "unloaded", "tier2_stage2_llm": router.status()["tier2_stage2_llm"]})
                else:
                    self._send_json(404, {"error": f"Unknown POST endpoint: {path}"})
            except ValueError as exc:
                self._send_json(400, {"error": f"Bad request: {exc}"})
            except Exception as exc:
                logger.exception("Daemon error on %s", path)
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return ThreadingHTTPServer((host, int(port)), _QuVisHandler)


def run_http_daemon(router: QuVisRouter, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the blocking persistent local HTTP JSON router daemon (Ctrl+C to stop cleanly)."""
    srv = create_http_daemon_server(router, host=host, port=port)
    actual_host, actual_port = srv.server_address[0], srv.server_address[1]
    logger.info("QuVis-Pharm v6.2 Autonomous Router Daemon listening on http://%s:%d", actual_host, actual_port)
    logger.info("Endpoints: GET /health | POST /route | POST /screen | POST /compare | POST /optical | POST /explain | POST /unload_stage2")

    def _shutdown_handler(signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; shutting down QuVis-Pharm daemon...", signum)
        threading.Thread(target=srv.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGINT, _shutdown_handler)
        signal.signal(signal.SIGTERM, _shutdown_handler)
    except ValueError:
        pass

    try:
        srv.serve_forever()
    finally:
        srv.server_close()
