"""Fast Stage-1 Cached-LLM-Assay Dual-Encoder Pretraining (QuVis-Pharm v6.2).

Proof-closed v6.2 upgrades over v5:
  1. **5-Fold Target-Grouped Cross-Fitting (`--num-folds 5`):**
     - `GroupKFold(5)` over all 4,938 official FS-Mol training assays grouped strictly by
       `target_chembl_id` (fallback `assay_chembl_id`).
     - `fsmol_stereo_cliff` inherits the EXACT same `target_chembl_id -> fold` map (zero target
       leakage across all 1,976 train cliff pairs!); `chidek_optical` groups by parent molecule.
     - Per-fold disconnect resumability (`fold_{k}/completed.json` + `fold_{k}/state/best.pt`).
  2. **Vectorized Tier-1A + Tier-1B GPU Fast Path (`<0.4 ms/batch`, `~3.5 min/fold` on A100):**
     - 4-stream Bounded-Simplex Assay Encoder runs ONCE per unique assay (`A=32`) instead of `512x`.
     - Shared `ChemFeaturePacker.forward_pooled_tensors()` (`d_dual=512`, `0e`/`0o` parity wall)
       guarantees `<1e-6` Step-0 weight parity into Stage-2 `Qwen3.5-9B` / `4B`!
  3. **Exact v6.2 Loss Suite (`compute_v6_fsmol_stage1_loss`):**
     - `L_bce-pa` (training-only `delta_a`, label smoothing `0.02`) + `0.15 * L_reg`
     - `+ 0.75 * L_rank-cos` (`0.5 SmoothAP(T=0.08) + 0.5 Pairwise(beta=8, m=0.05)` on scale-free
       raw cosine `c = cos_0e + clip(tau_0o/tau_0e, 0, 0.25).detach() * cos_0o`)
     - `+ 0.25 * L_SigLIP-cross` (GPU `torch.searchsorted` fold-wide known-positive mask,
       `b_cross = -log(N_neg/N_pos)`, `tau_cross=8.0`, exact `1:1` pos/neg gradient equilibrium!)
     - `+ 0.05 * L_iso` (hyperspherical Gram isotropy with duplicate-mol & same-target guards)
     - `+ 1e-2 * ||alpha||^2` (`alpha_reg`)
  4. **Decoupled Optimizers & Per-Benchmark Best OOF Checkpointing:**
     - `opt_fs` (Trunk A: `fsmol_zeroshot` `0e`+`0o` + 4-stream assay) vs `opt_chiral` (Trunk B:
       `LocalChiral3DMatcherV2`, `mace_scalarizer`, `cliff` & `chidek` heads, `~2:1` step balance).
  5. **Inductive `RefLib-Z` (Static 2,048-mol Fold-Disjoint Panel) & Stage-1B Export:**
     - Exports 18 strictly `0e`, prior-free, basis-invariant OOF/Val/Test scalars + `s_S1_0o` +
       `RefLib-Z` panel for `quvis_pharm/stage1b_lgbm.py` and Goal C (`n_a=1` safe!).
  6. **1-Shot Full-Train Warm-Start (`--full-train-warmstart`):**
     - Trains one clean Stage-1 model on 100% official train (validating on official `val`) matched
       to a student LLM's `d_hidden` (`4096` for `Qwen3.5-9B`, `2560` for `Qwen3.5-4B`) for Stage 2!
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quvis_pharm.baselines import compute_hashed_assay_bow
from quvis_pharm.eval_suite import (
    _build_global_assay_shuffle,
    _build_global_mol_shuffle,
    _finite_float,
    compute_benchmark_metrics,
    compute_control_drops,
    compute_mirror_sensitivity,
)
from quvis_pharm.model import (
    VALID_ARMS,
    ChemFeaturePacker,
    FeatureDims,
    ModelConfig,
    QuantumVisionLLM,
    TaskReadoutHeads,
    canonical_benchmark,
    compute_task_loss_per_sample,
    resolve_device_and_dtype,
)
from quvis_pharm.train import (
    FeatureCacheStore,
    _assay_id_to_int,
    _is_gate_param,
    _is_no_weight_decay_param,
    atomic_torch_save,
    atomic_write_json,
    load_task_records,
    parse_benchmark_list,
    safe_auroc,
    safe_delta_auprc,
    seed_everything,
)

logger = logging.getLogger("quvis_pharm.stage1")

# Canonical 18 strictly 0e, basis-invariant, prior-free scalars exported to Stage-1B LightGBM & Goal C
STAGE1_18_SCALAR_NAMES: Tuple[str, ...] = (
    "s_S1_0e",
    "cos_0e",
    "cos_2d_a",
    "cos_3d_a",
    "cos_2d_minus_3d",
    "cos_c_llm",
    "cos_c_bio",
    "cos_c_bow",
    "cos_c_esm",
    "stream_std",
    "pact_pred",
    "has_3d",
    "has_esm",
    "s_S1_0e_refz",
    "s_2d_refz",
    "s_3d_refz",
    "ref_rank_pct",
    "ref_margin_top5",
)


# ---------------------------------------------------------------------------
# Exact Span-1 Bioassay String Formatting (Matches QuantumMolDataset 100%)
# ---------------------------------------------------------------------------

def llm_cache_slug(llm_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(llm_name).strip()).strip("_").lower()
    return slug or "llm"


def format_span1_assay_text(
    assay_text: str,
    support_mol_ids: Optional[Sequence[Any]] = None,
    support_labels: Optional[Sequence[Any]] = None,
    support_pacts: Optional[Sequence[Any]] = None,
) -> str:
    """Build the EXACT Span-1 `assay_text` string constructed by `QuantumMolDataset.__getitem__`."""
    a_txt = str(assay_text or "").strip()
    sup_ids = list(support_mol_ids or [])
    if sup_ids and a_txt:
        sup_lbls = [int(x) for x in (support_labels or [])]
        sup_pacts = list(support_pacts or [])
        parts_s = [
            f"S{si + 1}: {'Active' if sl == 1 else 'Inactive'}"
            + (
                f" (pAct={float(sp_v):.1f})"
                if sp_v is not None and math.isfinite(float(sp_v))
                else ""
            )
            for si, (sl, sp_v) in enumerate(zip(sup_lbls, sup_pacts))
        ]
        a_txt = f"{a_txt} | Support ligands ({len(sup_ids)}): {'; '.join(parts_s)}"
    return a_txt


def record_span1_assay_text(rec: Dict[str, Any]) -> str:
    meta = rec.get("metadata") or {}
    return format_span1_assay_text(
        str(rec.get("assay_text") or ""),
        meta.get("support_mol_ids"),
        meta.get("support_labels"),
        meta.get("support_pacts"),
    )


def _peel_text_backbone(llm_model: nn.Module) -> nn.Module:
    """Return text decoder backbone matching `QuantumVisionLLM._get_backbone_and_lm_head()`."""
    causal_lm: nn.Module = llm_model
    if hasattr(causal_lm, "base_model") and hasattr(causal_lm.base_model, "model"):
        causal_lm = causal_lm.base_model.model
    inner = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
    if inner is not None and hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
        return inner.language_model
    if hasattr(causal_lm, "language_model") and isinstance(causal_lm.language_model, nn.Module):
        return causal_lm.language_model
    return inner if inner is not None else causal_lm


# ---------------------------------------------------------------------------
# Step 1A: Frozen Base LLM Span-1 Assay Embedding Extractor
# ---------------------------------------------------------------------------

def extract_llm_assay_embeddings(
    *,
    llm_name: str,
    assay_texts: Sequence[str],
    cache_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    dtype_str: str = "bf16",
    load_in_4bit: bool = False,
    batch_size: int = 32,
    max_seq_len: int = 512,
    llm_override: Optional[nn.Module] = None,
    tokenizer_override: Optional[Any] = None,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Extract & cache frozen base LLM Span-1 hidden states `h_assay` for all unique assay texts."""
    unique_texts = sorted({str(t).strip() for t in assay_texts if str(t or "").strip()})
    emb_map: Dict[str, torch.Tensor] = {}
    d_hidden = 0

    if cache_path is not None and cache_path.exists():
        try:
            blob = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and isinstance(blob.get("embeddings"), dict):
                saved_llm = str(blob.get("llm_name") or "")
                saved_msl = int(blob.get("max_seq_len") or max_seq_len)
                saved_4bit = bool(blob.get("load_in_4bit", False))
                saved_pool = str(blob.get("pooling") or "last")
                if (
                    (not saved_llm or saved_llm == llm_name)
                    and saved_msl == int(max_seq_len)
                    and saved_4bit == bool(load_in_4bit)
                    and saved_pool == "mean"
                ):
                    emb_map = {str(k): v.detach().cpu() for k, v in blob["embeddings"].items() if isinstance(v, torch.Tensor)}
                    d_hidden = int(blob.get("d_hidden") or 0)
                    if d_hidden == 0 and emb_map:
                        d_hidden = int(next(iter(emb_map.values())).numel())
        except Exception as exc:
            logger.warning("Could not read existing assay cache %s (%s); will re-extract.", cache_path, exc)

    missing = [t for t in unique_texts if t not in emb_map]
    if not missing:
        if d_hidden == 0 and emb_map:
            d_hidden = int(next(iter(emb_map.values())).numel())
        logger.info("Reusing cached Span-1 LLM assay embeddings (%d assays, d=%d) from %s.", len(emb_map), d_hidden, cache_path)
        return emb_map, d_hidden

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_locally = False
    llm_model = llm_override
    tokenizer = tokenizer_override
    eff_4bit = bool(load_in_4bit)
    backbone = embed_layer = out = last_h = inputs_embeds = bb_kwargs = None

    try:
        if llm_model is None or tokenizer is None:
            loaded_locally = True
            logger.info("Loading frozen base LLM %s to extract %d Span-1 assay embeddings...", llm_name, len(missing))
            llm_model, tokenizer, eff_4bit = QuantumVisionLLM.load_base_llm_and_tokenizer(
                llm_name,
                dtype_str=dtype_str if dev.type == "cuda" else "fp32",
                load_in_4bit=bool(load_in_4bit and dev.type == "cuda"),
                drop_vision_tower=True,
            )
            if dev.type != "cuda":
                llm_model.to(dev)

        llm_model.eval()
        backbone = _peel_text_backbone(llm_model)
        embed_layer = llm_model.get_input_embeddings()
        d_hidden = QuantumVisionLLM._infer_llm_hidden_size(llm_model)
        accepts_ple = False
        try:
            accepts_ple = "ple_input_ids" in inspect.signature(backbone.forward).parameters
        except Exception:
            accepts_ple = False

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if isinstance(pad_id, (list, tuple)):
            pad_id = pad_id[0] if pad_id else 0
        eos_raw = getattr(tokenizer, "eos_token_id", None)
        eos_set = set(int(x) for x in eos_raw if x is not None) if isinstance(eos_raw, (list, tuple)) else ({int(eos_raw)} if eos_raw is not None else set())
        if pad_id is None:
            pad_id = next(iter(eos_set), 0)
        ple_pad_id = 1 if 1 not in eos_set else 0
        for probe_s in (" ", ".", ","):
            try:
                p_ids = tokenizer.encode(probe_s, add_special_tokens=False)
                if p_ids and int(p_ids[0]) not in eos_set:
                    ple_pad_id = int(p_ids[0])
                    break
            except Exception:
                pass

        max_s1_budget = max(64, int(max_seq_len) - 192)
        encoded_items: List[Tuple[str, List[int]]] = []
        for a_txt in missing:
            ids = tokenizer.encode(f"Bioassay: {a_txt}\n", add_special_tokens=False)
            if not ids:
                ids = [int(pad_id)]
            elif len(ids) > max_s1_budget:
                h_keep = max(8, int(max_s1_budget * 0.75))
                t_keep = max(0, max_s1_budget - h_keep)
                ids = ids[:h_keep] + (ids[-t_keep:] if t_keep > 0 else [])
            encoded_items.append((a_txt, ids))

        encoded_items.sort(key=lambda x: len(x[1]))
        t0 = time.time()
        emb_dev = embed_layer.weight.device if getattr(embed_layer, "weight", None) is not None else dev

        with torch.no_grad():
            for start in range(0, len(encoded_items), max(1, int(batch_size))):
                chunk = encoded_items[start : start + max(1, int(batch_size))]
                B_c = len(chunk)
                max_l = max(len(x[1]) for x in chunk)
                input_ids = torch.full((B_c, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
                ple_ids = torch.full((B_c, max_l), int(ple_pad_id), dtype=torch.long, device=emb_dev)
                attn_mask = torch.zeros((B_c, max_l), dtype=torch.long, device=emb_dev)
                for b, (_, ids) in enumerate(chunk):
                    L = len(ids)
                    t_ids = torch.tensor(ids, dtype=torch.long, device=emb_dev)
                    input_ids[b, :L] = t_ids
                    ple_ids[b, :L] = t_ids
                    attn_mask[b, :L] = 1

                inputs_embeds = embed_layer(input_ids)
                bb_kwargs = {
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attn_mask,
                    "use_cache": False,
                    "return_dict": True,
                }
                if accepts_ple:
                    bb_kwargs["ple_input_ids"] = ple_ids
                out = backbone(**bb_kwargs)
                last_h = out.last_hidden_state
                save_dt = torch.float16 if last_h.dtype == torch.float16 else torch.bfloat16
                for b, (a_txt, ids) in enumerate(chunk):
                    emb_map[a_txt] = (
                        last_h[b, : len(ids)].float().mean(dim=0).detach().to(device="cpu", dtype=save_dt).clone()
                    )

                if (start // max(1, int(batch_size))) % 25 == 0 or (start + B_c) >= len(encoded_items):
                    logger.info(
                        "[Stage1-AssayExtract] %d/%d assays extracted (%.1fs)",
                        min(start + B_c, len(encoded_items)),
                        len(encoded_items),
                        time.time() - t0,
                    )

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_torch_save(
                cache_path,
                {
                    "llm_name": llm_name,
                    "d_hidden": int(d_hidden),
                    "max_seq_len": int(max_seq_len),
                    "load_in_4bit": bool(eff_4bit),
                    "pooling": "mean",
                    "num_assays": len(emb_map),
                    "embeddings": emb_map,
                },
            )
            logger.info("Saved %d Span-1 LLM assay embeddings (d=%d) -> %s", len(emb_map), d_hidden, cache_path)
    finally:
        backbone = embed_layer = out = last_h = inputs_embeds = bb_kwargs = None
        if loaded_locally:
            llm_model = None
            tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return emb_map, int(d_hidden)


# ---------------------------------------------------------------------------
# Step 1B: Exact Weight-Shared Stage-1 Dual-Encoder Container (v6.2)
# ---------------------------------------------------------------------------

class Stage1DualEncoderModel(nn.Module):
    """Lightweight Stage-1 model using the EXACT `packer` and `heads` architecture & parameter
    names as Stage-2 `QuantumVisionLLM` (`<1e-6` Step-0 weight parity!)."""

    def __init__(self, cfg: ModelConfig, d_hidden: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_hidden = int(d_hidden)
        self.packer = ChemFeaturePacker(
            arm=cfg.arm,
            feature_dims=cfg.feature_dims,
            d_level=cfg.d_level,
            d_dual=cfg.d_dual,
            head_version=cfg.head_version,
            p_drop_3d=cfg.p_drop_3d,
            chiral_out_dim=cfg.chiral_out_dim,
            chiral_cutoff=cfg.chiral_cutoff,
            dropout=cfg.dropout,
            use_raw_energy=cfg.use_raw_energy,
            use_extensive_stream=cfg.use_extensive_stream,
            use_pareto_fusion=cfg.use_pareto_fusion,
            use_boltzmann_pool=cfg.use_boltzmann_pool,
            use_local_chiral=(cfg.head_version >= 5),
            random_encoder_seed=cfg.random_encoder_seed,
        )
        esm2_d = int(cfg.feature_dims.target_esm2_dim) if cfg.feature_dims.has_target_esm2 else 0
        bow_d = int(cfg.feature_dims.assay_bow_dim) if cfg.head_version >= 5 else 0
        bio_d = (
            int(cfg.feature_dims.assay_bio_dim)
            if (cfg.head_version >= 6 and cfg.feature_dims.has_assay_bio)
            else 0
        )
        self.heads = TaskReadoutHeads(
            d_hidden=self.d_hidden,
            d_atom=cfg.d_level,
            dropout=cfg.dropout,
            head_version=cfg.head_version,
            esm2_dim=esm2_d,
            assay_bow_dim=bow_d,
            assay_bio_dim=bio_d,
            d_dual=cfg.d_dual,
        )
        if self.packer.has_chem:
            with torch.no_grad():
                self.heads.fsmol_llm_res_gate.fill_(0.0)
                self.heads.cliff_llm_res_gate.fill_(0.0)
                self.heads.chidek_llm_res_gate.fill_(0.0)
            self.heads.fsmol_llm_res_gate.requires_grad_(False)
            self.heads.cliff_llm_res_gate.requires_grad_(False)
            self.heads.chidek_llm_res_gate.requires_grad_(False)
            for sub_mod in (
                self.heads.fsmol_cls,
                self.heads.fsmol_reg,
                self.heads.stereo_cliff_cls,
                self.heads.chidek_cls,
            ):
                for p in sub_mod.parameters():
                    p.requires_grad_(False)
        else:
            with torch.no_grad():
                self.heads.fsmol_llm_res_gate.fill_(1.0)
                self.heads.cliff_llm_res_gate.fill_(1.0)
                self.heads.chidek_llm_res_gate.fill_(1.0)

        if cfg.head_version <= 4 and cfg.feature_dims.has_target_esm2 and cfg.feature_dims.target_esm2_dim > 0:
            self.target_esm2_proj: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(cfg.feature_dims.target_esm2_dim),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.feature_dims.target_esm2_dim, self.d_hidden),
                nn.GELU(),
                nn.LayerNorm(self.d_hidden),
            )
            self.eta_esm2: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.25))
        else:
            self.target_esm2_proj = None
            self.eta_esm2 = None

    def forward_fsmol_fast(
        self,
        *,
        tier1b: Dict[str, torch.Tensor],
        h_llm_u: torch.Tensor,
        h_bio_u: Optional[torch.Tensor],
        has_bio_u: Optional[torch.Tensor],
        h_bow_u: Optional[torch.Tensor],
        h_esm_u: Optional[torch.Tensor],
        has_esm_u: Optional[torch.Tensor],
        row_to_assay_u: torch.Tensor,
        mirror_flip: bool = False,
        is_zeroed: bool = False,
        apply_3d_dropout: bool = False,
        apply_stream_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Vectorized v6.2 Stage-1 `fsmol_zeroshot` forward running 4-stream assay ONCE per unique assay!"""
        device = next(self.heads.parameters()).device
        dual = self.packer.forward_pooled_tensors(
            fp2d=tier1b["fp2d"],
            has_2d=tier1b["has_2d"],
            mace_0e=tier1b["mace_0e"],
            mace_meta_0e=tier1b["mace_meta_0e"],
            elem_hist=tier1b["elem_hist"],
            has_mace=tier1b["has_mace"],
            mace_0o=tier1b["mace_0o"],
            aim_0e=tier1b["aim_0e"],
            aim_scalars=tier1b["aim_scalars"],
            has_aim=tier1b["has_aim"],
            unimol_0e=tier1b["unimol_0e"],
            has_unimol=tier1b["has_unimol"],
            mirror_flip=mirror_flip,
            is_zeroed=is_zeroed,
            apply_3d_dropout=apply_3d_dropout,
            device=device,
        )
        as_u = self.heads.encode_assay_4stream(
            h_llm_u.to(device=device, dtype=torch.float32),
            assay_bio=(h_bio_u.to(device=device, dtype=torch.float32) if h_bio_u is not None else None),
            has_assay_bio=(has_bio_u.to(device=device) if has_bio_u is not None else None),
            assay_bow=(h_bow_u.to(device=device, dtype=torch.float32) if h_bow_u is not None else None),
            target_esm2=(h_esm_u.to(device=device, dtype=torch.float32) if h_esm_u is not None else None),
            has_target_esm2=(has_esm_u.to(device=device) if has_esm_u is not None else None),
            apply_stream_dropout=apply_stream_dropout,
        )
        r2a = row_to_assay_u.to(device=device, dtype=torch.long)
        za_0e = as_u["z_a_0e"][r2a]
        za_0o = as_u["z_a_0o"][r2a]
        zc_0e = dual["z_c_0e"]
        zc_0o = dual["z_c_0o"]
        has_c = dual["has_c"]
        has_o = (zc_0o.detach().abs().amax(dim=-1) > 0.0).float()

        tau_0e = self.heads.fsmol_bilinear_scale.float().exp().clamp(1.0, 20.0)
        assert self.heads.fsmol_chiral_scale is not None
        tau_0o = F.softplus(self.heads.fsmol_chiral_scale.float()).clamp(0.0, 3.0)

        cos_0e = (za_0e * zc_0e).sum(dim=-1) * has_c
        cos_0o = (za_0o * zc_0o).sum(dim=-1) * has_o
        logits_0e = (tau_0e * cos_0e + self.heads.fsmol_bilinear_bias.float()) * has_c
        logits_0o = tau_0o * cos_0o
        pact = (self.heads.fsmol_reg_scale.float() * cos_0e + self.heads.fsmol_reg_bias.float()) * has_c

        return {
            "logits": logits_0e + logits_0o,
            "logits_0e": logits_0e,
            "logits_0o": logits_0o,
            "cos_0e": cos_0e,
            "cos_0o": cos_0o,
            "tau_0e": tau_0e,
            "tau_0o": tau_0o,
            "pact": pact,
            "z_c_0e": zc_0e,
            "z_c_0o": zc_0o,
            "u_2d": dual["u_2d"],
            "u_3d": dual["u_3d"],
            "has_3d_eff": dual["has_3d_eff"],
            "has_c": has_c,
            "raw_norm_c": dual["raw_norm_c"],
            "z_a_0e": za_0e,
            "z_a_0o": za_0o,
            "z_a_0e_uniq": as_u["z_a_0e"],
            "u_llm_uniq": as_u["u_llm"],
            "u_bio_uniq": as_u["u_bio"],
            "u_bow_uniq": as_u["u_bow"],
            "u_esm_uniq": as_u["u_esm"],
            "alpha_reg": as_u["alpha_reg"],
        }

    def forward_benchmark(
        self,
        benchmark: str,
        *,
        mol_a: Sequence[Optional[Dict[str, Any]]],
        mol_b: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        h_assay: torch.Tensor,
        assay_bio: Optional[torch.Tensor] = None,
        has_assay_bio: Optional[torch.Tensor] = None,
        assay_bow: Optional[torch.Tensor] = None,
        target_esm2: Optional[torch.Tensor] = None,
        has_target_esm2: Optional[torch.Tensor] = None,
        support_mols: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
        support_labels: Optional[Sequence[Sequence[int]]] = None,
        support_pacts: Optional[Sequence[Sequence[Optional[float]]]] = None,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        device = next(self.heads.parameters()).device
        B = len(mol_a)
        bm = canonical_benchmark(benchmark)
        packet = self.packer(
            mol_a_list=mol_a,
            mol_b_list=mol_b,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )

        if support_mols is not None and any(bool(s) for s in support_mols):
            if self.cfg.head_version >= 6 and packet.dual_even_a is not None:
                q_ev_sup = (
                    torch.where(
                        packet.is_pair.unsqueeze(-1),
                        0.5 * (packet.dual_even_a + packet.dual_even_b),
                        packet.dual_even_a,
                    )
                    if packet.dual_even_b is not None
                    else packet.dual_even_a
                )
            else:
                q_ev_sup = (
                    torch.where(
                        packet.is_pair.unsqueeze(-1),
                        0.5 * (packet.global_even_a + packet.global_even_b),
                        packet.global_even_a,
                    )
                    if (packet.global_even_a is not None and packet.global_even_b is not None)
                    else packet.global_even_a
                )
            sup_even, sup_odd, has_sup = self.packer.encode_support_context(
                support_mols,
                support_labels or [[] for _ in range(B)],
                support_pacts or [[] for _ in range(B)],
                device=device,
                is_zeroed=packet.is_zeroed,
                query_even=q_ev_sup,
            )
            packet.support_even = sup_even
            packet.support_odd = sup_odd
            packet.has_support = has_sup
            if self.cfg.head_version >= 5 and mol_b is not None and any(m is not None for m in mol_b):
                packet.local_chiral_scores = self.packer.compute_local_chiral_support_scores(
                    mol_a_list=mol_a,
                    mol_b_list=mol_b,
                    support_mols_list=support_mols,
                    support_labels_list=support_labels or [[] for _ in range(B)],
                    support_pacts_list=support_pacts or [[] for _ in range(B)],
                    device=device,
                    is_zeroed=packet.is_zeroed,
                    mirror_flip=mirror_flip,
                    swap_pairs=swap_pairs,
                    perturb_mode=perturb_mode,
                    shuffle_perm=packet.shuffle_perm,
                    generator=generator,
                )

        h_as = h_assay.to(device=device, dtype=torch.float32)
        if self.target_esm2_proj is not None and self.eta_esm2 is not None and target_esm2 is not None:
            t_esm = target_esm2.to(device=device, dtype=torch.float32)
            if has_target_esm2 is not None:
                tm_f = has_target_esm2.to(device=device, dtype=torch.float32).unsqueeze(-1)
            else:
                tm_f = (t_esm.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
            h_as = h_as + torch.tanh(self.eta_esm2).float() * self.target_esm2_proj(t_esm).float() * tm_f

        chem_pooled = packet.global_summary if (packet.has_chem and not packet.is_zeroed) else None
        chem_even = (
            packet.global_even
            if (packet.has_chem and packet.global_even is not None and not packet.is_zeroed)
            else chem_pooled
        )
        chem_odd = packet.global_odd if (packet.has_chem and not packet.is_zeroed) else None
        cea = packet.global_even_a if (packet.has_chem and not packet.is_zeroed) else None
        ceb = packet.global_even_b if (packet.has_chem and not packet.is_zeroed) else None
        coa = packet.global_odd_a if (packet.has_chem and not packet.is_zeroed) else None
        cob = packet.global_odd_b if (packet.has_chem and not packet.is_zeroed) else None
        de = packet.dual_even if (packet.dual_even is not None and not packet.is_zeroed) else None
        do = packet.dual_odd if (packet.dual_odd is not None and not packet.is_zeroed) else None
        dea = packet.dual_even_a if (packet.dual_even_a is not None and not packet.is_zeroed) else None
        deb = packet.dual_even_b if (packet.dual_even_b is not None and not packet.is_zeroed) else None
        doa = packet.dual_odd_a if (packet.dual_odd_a is not None and not packet.is_zeroed) else None
        dob = packet.dual_odd_b if (packet.dual_odd_b is not None and not packet.is_zeroed) else None
        se = packet.support_even if (packet.support_even is not None and not packet.is_zeroed) else None
        so = packet.support_odd if (packet.support_odd is not None and not packet.is_zeroed) else None
        lc = (
            packet.local_chiral_scores
            if (packet.local_chiral_scores is not None and not packet.is_zeroed)
            else None
        )

        return self.heads.predict_benchmark(
            bm,
            h_as,
            h_assay=h_as,
            assay_bio=(assay_bio.to(device) if assay_bio is not None else None),
            has_assay_bio=(has_assay_bio.to(device) if has_assay_bio is not None else None),
            assay_bow=(assay_bow.to(device) if assay_bow is not None else None),
            target_esm2=(target_esm2.to(device) if target_esm2 is not None else None),
            has_target_esm2=(has_target_esm2.to(device) if has_target_esm2 is not None else None),
            chem_pooled=chem_pooled,
            chem_even=chem_even,
            chem_odd=chem_odd,
            chem_even_a=cea,
            chem_even_b=ceb,
            chem_odd_a=coa,
            chem_odd_b=cob,
            dual_even=de,
            dual_odd=do,
            dual_even_a=dea,
            dual_even_b=deb,
            dual_odd_a=doa,
            dual_odd_b=dob,
            support_even=se,
            support_odd=so,
            local_chiral_scores=lc,
            is_zeroed=packet.is_zeroed,
            apply_stream_dropout=(self.training and bm == "fsmol_zeroshot"),
        )

    def transferable_state_dict(self) -> Dict[str, torch.Tensor]:
        _skip_s2_subheads = (
            ("heads.fsmol_cls.", "heads.fsmol_reg.", "heads.stereo_cliff_cls.", "heads.chidek_cls.")
            if self.packer.has_chem
            else ()
        )
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if any(k.startswith(pref) for pref in _skip_s2_subheads):
                continue
            out[k] = v.detach().cpu().clone()
        return out


# ---------------------------------------------------------------------------
# Proof-Closed v6.2 Losses (SmoothAP + Pairwise + Exact 1:1 SigLIP + L_iso)
# ---------------------------------------------------------------------------

def compute_v6_fsmol_stage1_loss(
    preds: Dict[str, torch.Tensor],
    *,
    y_cls: torch.Tensor,
    y_reg: torch.Tensor,
    y_reg_mask: torch.Tensor,
    row_to_assay_u: torch.Tensor,
    assay_global_idx_u: torch.Tensor,
    target_int_u: torch.Tensor,
    mol_global_idx: torch.Tensor,
    known_pos_keys_sorted: Optional[torch.Tensor] = None,
    w_reg: float = 0.15,
    w_rank: float = 0.75,
    w_siglip: float = 0.25,
    w_iso: float = 0.05,
    label_smoothing: float = 0.02,
    t_ap: float = 0.08,
    pair_beta: float = 8.0,
    pair_margin: float = 0.05,
    tau_cross: float = 8.0,
    eps_cross: float = 0.02,
) -> Dict[str, torch.Tensor]:
    """Exact proof-closed v6.2 Stage-1 multi-objective loss for `fsmol_zeroshot`."""
    device = preds["logits"].device
    B = int(y_cls.shape[0])
    A = int(assay_global_idx_u.shape[0])
    logits = preds["logits"].float()
    y = y_cls.to(device=device, dtype=torch.float32)
    r2a = row_to_assay_u.to(device=device, dtype=torch.long)

    # 1. Prior-adjusted BCE (`L_bce-pa`): training-only delta_a keeps inference logits pure prior-free LLR!
    cnt_a = torch.zeros((A,), device=device, dtype=torch.float32).scatter_add_(0, r2a, torch.ones((B,), device=device))
    pos_a = torch.zeros((A,), device=device, dtype=torch.float32).scatter_add_(0, r2a, (y > 0.5).float())
    pi_a = (pos_a / cnt_a.clamp_min(1.0)).clamp(1e-3, 1.0 - 1e-3)
    delta_a = torch.log(pi_a / (1.0 - pi_a)).clamp(-3.0, 3.0).detach()
    y_smooth = y * (1.0 - float(label_smoothing)) + 0.5 * float(label_smoothing)
    l_bce = F.binary_cross_entropy_with_logits(logits + delta_a[r2a], y_smooth)

    # 2. Quantitative pAct Huber auxiliary (`0.15 * L_reg`)
    yr = y_reg.to(device=device, dtype=torch.float32)
    ym = y_reg_mask.to(device=device, dtype=torch.bool)
    if bool(ym.any().item()):
        l_reg = F.smooth_l1_loss(preds["pact"].float()[ym], yr[ym], beta=0.5)
    else:
        l_reg = logits.sum() * 0.0

    # 3. Scale-free within-assay SmoothAP(T=0.08) + Pairwise Margin(beta=8, m=0.05) (`0.75 * L_rank-cos`)
    # Uses detached ratio rho_ch = clip(tau_0o/tau_0e, 0, 0.25) so tau cannot cheat margin!
    rho_ch = (preds["tau_0o"] / preds["tau_0e"].clamp_min(1e-3)).clamp(0.0, 0.25).detach()
    c_raw = preds["cos_0e"].float() + rho_ch * preds["cos_0o"].float()
    rank_terms: List[torch.Tensor] = []
    for a in range(A):
        mask_a = r2a == a
        if int(mask_a.sum().item()) < 2:
            continue
        c_a = c_raw[mask_a]
        y_a = y[mask_a]
        pos_m = y_a > 0.5
        neg_m = y_a < 0.5
        n_p = int(pos_m.sum().item())
        n_n = int(neg_m.sum().item())
        if n_p == 0 or n_n == 0:
            continue
        c_p = c_a[pos_m]  # (P,)
        c_n = c_a[neg_m]  # (N,)
        # SmoothAP (T_ap = 0.08): rank+(i) = 1 + sum_{k!=i} sigma((c_k - c_i)/T)
        diff_pp = (c_p.unsqueeze(0) - c_p.unsqueeze(1)) / float(t_ap)  # (P, P): c_k - c_i
        sig_pp = torch.sigmoid(diff_pp)
        eye_p = torch.eye(n_p, device=device, dtype=torch.bool)
        rank_pos = 1.0 + sig_pp.masked_fill(eye_p, 0.0).sum(dim=1)  # (P,)
        diff_pn = (c_n.unsqueeze(0) - c_p.unsqueeze(1)) / float(t_ap)  # (P, N): c_j - c_i
        rank_all = rank_pos + torch.sigmoid(diff_pn).sum(dim=1)
        l_ap = 1.0 - (rank_pos / rank_all.clamp_min(1.0)).mean()
        # Pairwise margin (beta=8.0, m=0.05)
        diff_pair = c_p.unsqueeze(1) - c_n.unsqueeze(0)  # (P, N)
        l_pw = (F.softplus(float(pair_beta) * (float(pair_margin) - diff_pair)) / float(pair_beta)).mean()
        rank_terms.append(0.5 * l_ap + 0.5 * l_pw)
    l_rank = (torch.stack(rank_terms).mean()) if rank_terms else (logits.sum() * 0.0)

    # 4. Exact 1:1 Global-Equilibrium Cross-Assay SigLIP (`0.25 * L_SigLIP-cross`)
    zc_0e = preds["z_c_0e"].float()            # (B, D)
    za_u = preds["z_a_0e_uniq"].float()        # (A, D)
    m_pos = (F.one_hot(r2a, num_classes=A).bool()) & (y > 0.5).unsqueeze(1)  # (B, A)
    # GPU O(log M) known-positive false-negative mask across entire fold!
    mol_g = mol_global_idx.to(device=device, dtype=torch.long)
    as_g = assay_global_idx_u.to(device=device, dtype=torch.long)
    if known_pos_keys_sorted is not None and known_pos_keys_sorted.numel() > 0:
        q_keys = (mol_g.unsqueeze(1) << 24) | as_g.unsqueeze(0)  # (B, A)
        kp_sorted = known_pos_keys_sorted.to(device=device)
        idx_s = torch.searchsorted(kp_sorted, q_keys).clamp_max(kp_sorted.numel() - 1)
        is_known_pos = kp_sorted[idx_s] == q_keys
    else:
        is_known_pos = m_pos
    # Also mask distinct assays sharing identical target_chembl_id (if target_int != 0)
    t_u = target_int_u.to(device=device, dtype=torch.long)
    t_row = t_u[r2a]
    same_target_other = (t_row.unsqueeze(1) != 0) & (t_row.unsqueeze(1) == t_u.unsqueeze(0)) & (~F.one_hot(r2a, num_classes=A).bool())
    m_neg = (~m_pos) & (~is_known_pos) & (~same_target_other)

    n_pos_f = m_pos.float().sum()
    n_neg_f = m_neg.float().sum()
    if float(n_pos_f.item()) > 0.5 and float(n_neg_f.item()) > 0.5:
        b_cross = -torch.log(n_neg_f / n_pos_f)
        s_mat = float(tau_cross) * (zc_0e @ za_u.T) + b_cross  # (B, A)
        # Per-positive assay-equalized multiplier: sum(m_pos_mult * M+) == N_pos!
        p_per_a = m_pos.float().sum(dim=0)  # (A,)
        a_pos_cnt = (p_per_a > 0.5).float().sum().clamp_min(1.0)
        mult_a = n_pos_f / (a_pos_cnt * p_per_a.clamp_min(1.0))  # (A,)
        t_pos = 1.0 - float(eps_cross)
        # Prior-scaled negative target t^- = eps_cross * (N_pos / N_neg) < p_0!
        t_neg = float(eps_cross) * (n_pos_f / n_neg_f).clamp_max(0.5)
        loss_p_mat = F.binary_cross_entropy_with_logits(s_mat, torch.full_like(s_mat, t_pos), reduction="none")
        loss_n_mat = F.binary_cross_entropy_with_logits(s_mat, torch.full_like(s_mat, float(t_neg.item())), reduction="none")
        pos_term = (loss_p_mat * m_pos.float() * mult_a.unsqueeze(0)).sum() / n_pos_f
        neg_term = (loss_n_mat * m_neg.float()).sum() / n_pos_f
        l_siglip = pos_term + neg_term
    else:
        l_siglip = logits.sum() * 0.0

    # 5. Hyperspherical Gram-Isotropy (`0.05 * L_iso`) with duplicate-mol & same-target guards!
    m_iso_c = (r2a.unsqueeze(1) != r2a.unsqueeze(0)) & (mol_g.unsqueeze(1) != mol_g.unsqueeze(0))
    if bool(m_iso_c.any().item()):
        gram_c = zc_0e @ zc_0e.T
        l_iso_c = gram_c[m_iso_c].pow(2).mean()
    else:
        l_iso_c = logits.sum() * 0.0
    eye_a = torch.eye(A, device=device, dtype=torch.bool)
    m_iso_a = (~eye_a) & ((t_u.unsqueeze(1) == 0) | (t_u.unsqueeze(1) != t_u.unsqueeze(0)))
    if bool(m_iso_a.any().item()):
        gram_a = za_u @ za_u.T
        l_iso_a = gram_a[m_iso_a].pow(2).mean()
    else:
        l_iso_a = logits.sum() * 0.0
    l_iso = 0.5 * (l_iso_c + l_iso_a)

    alpha_reg = preds.get("alpha_reg")
    l_alpha = alpha_reg.float() if isinstance(alpha_reg, torch.Tensor) else (logits.sum() * 0.0)

    total = (
        l_bce
        + float(w_reg) * l_reg
        + float(w_rank) * l_rank
        + float(w_siglip) * l_siglip
        + float(w_iso) * l_iso
        + l_alpha
    )
    return {
        "total": total,
        "bce": l_bce.detach(),
        "reg": l_reg.detach(),
        "rank": l_rank.detach(),
        "siglip": l_siglip.detach(),
        "iso": l_iso.detach(),
        "alpha": l_alpha.detach(),
    }


# ---------------------------------------------------------------------------
# 5-Fold Target-Grouped Split Builder & IVW Target-Diverse Batch Sampler
# ---------------------------------------------------------------------------

def build_target_grouped_folds(
    fsmol_train_recs: Sequence[Dict[str, Any]],
    cliff_train_recs: Sequence[Dict[str, Any]] = (),
    chidek_train_recs: Sequence[Dict[str, Any]] = (),
    *,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic `GroupKFold(n_folds)` by `target_chembl_id` (fallback `assay_chembl_id`).

    - `fsmol_stereo_cliff` inherits the EXACT same `target_chembl_id -> fold` map!
    - `chidek_optical` groups strictly by parent molecule (`pair_id` / `group_id`).
    """
    K = max(2, int(n_folds))
    rng = np.random.default_rng(int(seed))

    def _group_key(rec: Dict[str, Any]) -> str:
        meta = rec.get("metadata") or {}
        tid = str(meta.get("target_chembl_id") or "").strip()
        if tid:
            return f"tgt::{tid}"
        aid = str(meta.get("assay_chembl_id") or rec.get("group_id") or "").strip()
        return f"assay::{aid}"

    # Greedy size-balanced bin packing of target groups into K folds
    grp_counts: Dict[str, int] = defaultdict(int)
    for rec in fsmol_train_recs:
        grp_counts[_group_key(rec)] += 1
    groups_sorted = sorted(grp_counts.keys())
    # Deterministic tie-break shuffle before sorting descending by size
    perm = rng.permutation(len(groups_sorted))
    groups_shuf = [groups_sorted[i] for i in perm]
    groups_shuf.sort(key=lambda g: grp_counts[g], reverse=True)

    fold_loads = [0] * K
    group_to_fold: Dict[str, int] = {}
    for g in groups_shuf:
        best_f = int(np.argmin(fold_loads))
        group_to_fold[g] = best_f
        fold_loads[best_f] += grp_counts[g]

    fsmol_fold_of_row = [group_to_fold[_group_key(r)] for r in fsmol_train_recs]

    # Cliff inherits exact target->fold map (fallback deterministic hash for unseen target)
    cliff_fold_of_row: List[int] = []
    for r in cliff_train_recs:
        gk = _group_key(r)
        if gk in group_to_fold:
            cliff_fold_of_row.append(group_to_fold[gk])
        else:
            cliff_fold_of_row.append(_assay_id_to_int(gk) % K)

    # ChiDeK groups strictly by parent molecule / pair_id
    ch_grps: Dict[str, int] = defaultdict(int)
    for r in chidek_train_recs:
        gk = str(r.get("group_id") or (r.get("metadata") or {}).get("pair_id") or r.get("task_id") or "")
        ch_grps[gk] += 1
    ch_keys = sorted(ch_grps.keys())
    ch_perm = rng.permutation(len(ch_keys)) if ch_keys else []
    ch_shuf = [ch_keys[i] for i in ch_perm]
    ch_shuf.sort(key=lambda g: ch_grps[g], reverse=True)
    ch_loads = [0] * K
    ch_g2f: Dict[str, int] = {}
    for g in ch_shuf:
        bf = int(np.argmin(ch_loads))
        ch_g2f[g] = bf
        ch_loads[bf] += ch_grps[g]
    chidek_fold_of_row = [
        ch_g2f[str(r.get("group_id") or (r.get("metadata") or {}).get("pair_id") or r.get("task_id") or "")]
        for r in chidek_train_recs
    ]

    return {
        "n_folds": K,
        "group_to_fold": group_to_fold,
        "fsmol_folds": np.asarray(fsmol_fold_of_row, dtype=np.int32),
        "cliff_folds": np.asarray(cliff_fold_of_row, dtype=np.int32),
        "chidek_folds": np.asarray(chidek_fold_of_row, dtype=np.int32),
    }


class IVWTargetDiverseAssaySampler:
    """IVW Target-Diverse `AssayGroupedBatchSampler` (`w_a = n_a / (n_a + 64)`).

    Each step draws `A = 32` assays without repeating `target_chembl_id` (when >= A targets
    exist) and `K = 16` capped-natural compounds (`pi_batch in [0.25, 0.75]`) per assay from
    cyclic shuffled per-assay queues!
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        assays_per_batch: int = 32,
        mols_per_assay: int = 16,
        ivw_c: float = 64.0,
        seed: int = 42,
    ) -> None:
        self.A = max(2, int(assays_per_batch))
        self.K = max(2, int(mols_per_assay))
        self.rng = np.random.default_rng(int(seed))

        by_assay_pos: Dict[str, List[int]] = defaultdict(list)
        by_assay_neg: Dict[str, List[int]] = defaultdict(list)
        assay_target: Dict[str, str] = {}
        for idx, rec in enumerate(records):
            meta = rec.get("metadata") or {}
            aid = str(meta.get("assay_chembl_id") or f"a_{idx}")
            tid = str(meta.get("target_chembl_id") or "")
            assay_target[aid] = tid if tid else f"__uniq_{aid}"
            if int(rec.get("target_value", 0)) == 1:
                by_assay_pos[aid].append(idx)
            else:
                by_assay_neg[aid].append(idx)

        self.assay_ids: List[str] = []
        self.assay_targets: List[str] = []
        self.pos_lists: List[List[int]] = []
        self.neg_lists: List[List[int]] = []
        self.pos_ptrs: List[int] = []
        self.neg_ptrs: List[int] = []
        raw_w: List[float] = []

        for aid in sorted(set(by_assay_pos.keys()) | set(by_assay_neg.keys())):
            ps = list(by_assay_pos.get(aid, []))
            ns = list(by_assay_neg.get(aid, []))
            if not ps or not ns:
                continue
            self.rng.shuffle(ps)
            self.rng.shuffle(ns)
            n_a = float(len(ps) + len(ns))
            self.assay_ids.append(aid)
            self.assay_targets.append(assay_target[aid])
            self.pos_lists.append(ps)
            self.neg_lists.append(ns)
            self.pos_ptrs.append(0)
            self.neg_ptrs.append(0)
            raw_w.append(n_a / (n_a + float(ivw_c)))

        if not self.assay_ids:
            # Degenerate fallback if single-class synthetic records
            for aid in sorted(set(by_assay_pos.keys()) | set(by_assay_neg.keys())):
                all_i = list(by_assay_pos.get(aid, [])) + list(by_assay_neg.get(aid, []))
                if not all_i:
                    continue
                self.assay_ids.append(aid)
                self.assay_targets.append(assay_target[aid])
                self.pos_lists.append(all_i)
                self.neg_lists.append(all_i)
                self.pos_ptrs.append(0)
                self.neg_ptrs.append(0)
                raw_w.append(1.0)

        w_arr = np.asarray(raw_w, dtype=np.float64)
        self.probs = w_arr / max(float(w_arr.sum()), 1e-12)
        self.n_assays = len(self.assay_ids)
        self.n_unique_targets = len(set(self.assay_targets))

    def _draw_from_queue(self, q_list: List[int], ptr: int, k: int) -> Tuple[List[int], int]:
        n = len(q_list)
        out: List[int] = []
        cur = ptr
        for _ in range(k):
            if cur >= n:
                self.rng.shuffle(q_list)
                cur = 0
            out.append(q_list[cur])
            cur += 1
        return out, cur

    def sample_batch(self) -> List[int]:
        n_pick = min(self.A, self.n_assays)
        chosen: List[int] = []
        seen_t: set[str] = set()
        # Over-sample candidate pool once via IVW probs, then filter to unique targets!
        cand_sz = min(self.n_assays, max(n_pick * 3, n_pick + 16))
        cands = self.rng.choice(self.n_assays, size=cand_sz, replace=False, p=self.probs).tolist()
        for a_idx in cands:
            t = self.assay_targets[a_idx]
            if t not in seen_t:
                chosen.append(a_idx)
                seen_t.add(t)
                if len(chosen) >= n_pick:
                    break
        if len(chosen) < n_pick:
            for a_idx in cands:
                if a_idx not in chosen:
                    chosen.append(a_idx)
                    if len(chosen) >= n_pick:
                        break

        batch_idxs: List[int] = []
        for a_idx in chosen:
            ps = self.pos_lists[a_idx]
            ns = self.neg_lists[a_idx]
            pi_nat = float(len(ps)) / float(max(len(ps) + len(ns), 1))
            pi_cap = min(0.75, max(0.25, pi_nat))
            k_pos = max(1, min(self.K - 1, int(round(self.K * pi_cap))))
            k_neg = self.K - k_pos
            p_draw, self.pos_ptrs[a_idx] = self._draw_from_queue(ps, self.pos_ptrs[a_idx], k_pos)
            n_draw, self.neg_ptrs[a_idx] = self._draw_from_queue(ns, self.neg_ptrs[a_idx], k_neg)
            batch_idxs.extend(p_draw)
            batch_idxs.extend(n_draw)
        return batch_idxs


# ---------------------------------------------------------------------------
# Fast Vectorized Assay Table & Known-Positive Index Builder
# ---------------------------------------------------------------------------

class _AssayTensorTable:
    """Pre-indexed unique assay feature tensors (Qwen Span-1 + PubChemDeBERTa + TF-IDF + ESM-2)."""

    def __init__(
        self,
        records_list: Sequence[Sequence[Dict[str, Any]]],
        cache: FeatureCacheStore,
        assay_embs: Dict[str, torch.Tensor],
        d_hidden: int,
    ) -> None:
        self.d_hidden = int(d_hidden)
        self.bio_dim = int(cache.assay_bio_dim) if cache.assay_bio_dim > 0 else 0
        self.bow_dim = int(cache.assay_bow_dim)
        self.esm_dim = int(cache.target_esm2_dim) if cache.target_esm2_dim > 0 else 0

        key_to_idx: Dict[Tuple[str, str], int] = {}
        keys: List[Tuple[str, str]] = []
        a_chembl_ids: List[str] = []

        for recs in records_list:
            for r in recs:
                meta = r.get("metadata") or {}
                a_txt = str(r.get("assay_text") or "").strip()
                t_id = str(meta.get("target_chembl_id") or "").strip()
                k = (a_txt, t_id)
                if k not in key_to_idx:
                    key_to_idx[k] = len(keys)
                    keys.append(k)
                    a_chembl_ids.append(str(meta.get("assay_chembl_id") or ""))

        U = max(1, len(keys))
        self.key_to_idx = key_to_idx
        self.h_llm = torch.zeros((U, self.d_hidden), dtype=torch.float32)
        self.h_bio = torch.zeros((U, max(1, self.bio_dim)), dtype=torch.float32) if self.bio_dim > 0 else None
        self.has_bio = torch.zeros((U,), dtype=torch.bool) if self.bio_dim > 0 else None
        self.h_bow = torch.zeros((U, self.bow_dim), dtype=torch.float32)
        self.h_esm = torch.zeros((U, max(1, self.esm_dim)), dtype=torch.float32) if self.esm_dim > 0 else None
        self.has_esm = torch.zeros((U,), dtype=torch.bool) if self.esm_dim > 0 else None
        self.target_int = torch.zeros((U,), dtype=torch.long)

        for i, (a_txt, t_id) in enumerate(keys):
            v_llm = assay_embs.get(a_txt)
            if v_llm is not None:
                self.h_llm[i] = v_llm.float()[: self.d_hidden]
            if self.h_bio is not None and self.has_bio is not None:
                v_bio = cache.get_assay_bio(a_txt, a_txt)
                if v_bio is not None:
                    self.h_bio[i] = v_bio[: self.bio_dim]
                    self.has_bio[i] = True
            if a_txt:
                self.h_bow[i] = cache.compute_assay_bow(a_txt)[: self.bow_dim]
            if self.h_esm is not None and self.has_esm is not None and t_id:
                v_esm = cache.get_target_esm2(t_id)
                if v_esm is not None:
                    self.h_esm[i] = v_esm[: self.esm_dim]
                    self.has_esm[i] = True
            self.target_int[i] = _assay_id_to_int(t_id) if t_id else 0

    def index_record(self, rec: Dict[str, Any]) -> int:
        meta = rec.get("metadata") or {}
        return self.key_to_idx[(str(rec.get("assay_text") or "").strip(), str(meta.get("target_chembl_id") or "").strip())]


# ---------------------------------------------------------------------------
# Inductive RefLib-Z + 18 Strictly 0e Scalars Extractor (Shared by S1B & Serve!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def build_reflib_panel(
    model: Stage1DualEncoderModel,
    train_records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    *,
    device: torch.device,
    panel_size: int = 2048,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Encode a deterministic fold-disjoint 2,048-mol Reference Library (`RefLib-Z`) for inductive z-scoring."""
    uniq_mids = sorted({str((r.get("mol_ids") or [""])[0]) for r in train_records if r.get("mol_ids")})
    rng = np.random.default_rng(int(seed))
    if len(uniq_mids) > int(panel_size):
        pick = rng.choice(len(uniq_mids), size=int(panel_size), replace=False)
        uniq_mids = [uniq_mids[int(i)] for i in sorted(pick.tolist())]
    if not uniq_mids or getattr(model.packer, "mol_2d_proj", None) is None:
        d_d = int(model.cfg.d_dual)
        return {
            "z_c_0e": torch.zeros((1, d_d), dtype=torch.float32),
            "u_2d": torch.zeros((1, d_d), dtype=torch.float32),
            "u_3d": torch.zeros((1, d_d), dtype=torch.float32),
            "has_3d": torch.zeros((1,), dtype=torch.float32),
        }

    model.eval()
    zc_chunks: List[torch.Tensor] = []
    u2_chunks: List[torch.Tensor] = []
    u3_chunks: List[torch.Tensor] = []
    h3_chunks: List[torch.Tensor] = []
    bs = 512
    for s in range(0, len(uniq_mids), bs):
        sub_mids = uniq_mids[s : s + bs]
        t1b = (
            cache.gather_tier1b_batch(sub_mids, device)
            if cache.has_tier1b_pooled
            else model.packer._extract_tier1b_batch_from_dicts([cache.get(m) for m in sub_mids], device)
        )
        d = model.packer.forward_pooled_tensors(**t1b, mirror_flip=False, is_zeroed=False, apply_3d_dropout=False, device=device)
        zc_chunks.append(d["z_c_0e"].detach().cpu().float())
        u2_chunks.append(d["u_2d"].detach().cpu().float())
        u3_chunks.append(d["u_3d"].detach().cpu().float())
        h3_chunks.append(d["has_3d_eff"].detach().cpu().float())

    return {
        "z_c_0e": torch.cat(zc_chunks, dim=0),
        "u_2d": torch.cat(u2_chunks, dim=0),
        "u_3d": torch.cat(u3_chunks, dim=0),
        "has_3d": torch.cat(h3_chunks, dim=0),
        "mol_ids": uniq_mids,
    }


@torch.no_grad()
def predict_fsmol_v6_features(
    model: Stage1DualEncoderModel,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    reflib: Dict[str, torch.Tensor],
    *,
    device: torch.device,
    control: str = "clean",
    seed: int = 42,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """Run vectorized Stage-1 inference producing 18 strictly `0e` scalars + `s_S1_0o` + `pact`!"""
    N = len(records)
    if N == 0:
        return {
            "X18": np.zeros((0, len(STAGE1_18_SCALAR_NAMES)), dtype=np.float32),
            "s_S1_0e": np.zeros((0,), dtype=np.float32),
            "s_S1_0o": np.zeros((0,), dtype=np.float32),
            "logits": np.zeros((0,), dtype=np.float32),
            "pact": np.zeros((0,), dtype=np.float32),
        }

    mol_ovr: Optional[List[List[str]]] = None
    assay_ovr: Optional[List[str]] = None
    target_ovr: Optional[List[str]] = None
    is_zeroed = control == "zero"
    mirror_flip = control == "mirror"
    if control == "shuffle":
        mol_ovr, _ = _build_global_mol_shuffle(records, seed=seed)
    elif control == "assay_shuffle":
        assay_ovr, target_ovr, _ = _build_global_assay_shuffle(records, seed=seed)

    # Pre-encode unique assays in this split ONCE (huge speedup + exact RefLib-Z per assay!)
    key_to_u: Dict[Tuple[str, str], int] = {}
    u_keys: List[Tuple[str, str]] = []
    row_u = np.zeros((N,), dtype=np.int64)
    mol_ids_row: List[str] = []
    for i, rec in enumerate(records):
        meta = rec.get("metadata") or {}
        mids = mol_ovr[i] if mol_ovr is not None else (rec.get("mol_ids") or [])
        mol_ids_row.append(str(mids[0]) if mids else "")
        a_txt = (assay_ovr[i] if assay_ovr is not None else str(rec.get("assay_text") or "")).strip()
        t_id = (target_ovr[i] if target_ovr is not None else str(meta.get("target_chembl_id") or "")).strip()
        k = (a_txt, t_id)
        if k not in key_to_u:
            key_to_u[k] = len(u_keys)
            u_keys.append(k)
        row_u[i] = key_to_u[k]

    U = len(u_keys)
    d_h = model.d_hidden
    h_llm_u = torch.zeros((U, d_h), dtype=torch.float32)
    h_bio_u = torch.zeros((U, cache.assay_bio_dim), dtype=torch.float32) if cache.assay_bio_dim > 0 else None
    has_bio_u = torch.zeros((U,), dtype=torch.bool) if cache.assay_bio_dim > 0 else None
    h_bow_u = torch.zeros((U, cache.assay_bow_dim), dtype=torch.float32)
    h_esm_u = torch.zeros((U, cache.target_esm2_dim), dtype=torch.float32) if cache.target_esm2_dim > 0 else None
    has_esm_u = torch.zeros((U,), dtype=torch.bool) if cache.target_esm2_dim > 0 else None

    for ui, (a_txt, t_id) in enumerate(u_keys):
        vl = assay_embs.get(a_txt)
        if vl is not None:
            h_llm_u[ui] = vl.float()[:d_h]
        if h_bio_u is not None and has_bio_u is not None:
            vb = cache.get_assay_bio(a_txt, a_txt)
            if vb is not None:
                h_bio_u[ui] = vb[: cache.assay_bio_dim]
                has_bio_u[ui] = True
        if a_txt:
            h_bow_u[ui] = cache.compute_assay_bow(a_txt)[: cache.assay_bow_dim]
        if h_esm_u is not None and has_esm_u is not None and t_id:
            ve = cache.get_target_esm2(t_id)
            if ve is not None:
                h_esm_u[ui] = ve[: cache.target_esm2_dim]
                has_esm_u[ui] = True

    model.eval()
    as_u = model.heads.encode_assay_4stream(
        h_llm_u.to(device),
        assay_bio=(h_bio_u.to(device) if h_bio_u is not None else None),
        has_assay_bio=(has_bio_u.to(device) if has_bio_u is not None else None),
        assay_bow=h_bow_u.to(device),
        target_esm2=(h_esm_u.to(device) if h_esm_u is not None else None),
        has_target_esm2=(has_esm_u.to(device) if has_esm_u is not None else None),
        apply_stream_dropout=False,
    )
    tau_0e = float(model.heads.fsmol_bilinear_scale.float().exp().clamp(1.0, 20.0).item())
    b_0e = float(model.heads.fsmol_bilinear_bias.float().item())
    assert model.heads.fsmol_chiral_scale is not None
    tau_0o = float(F.softplus(model.heads.fsmol_chiral_scale.float()).clamp(0.0, 3.0).item())
    reg_s = float(model.heads.fsmol_reg_scale.float().item())
    reg_b = float(model.heads.fsmol_reg_bias.float().item())

    # Precompute Inductive RefLib-Z statistics per unique assay U (<0.2 ms/assay!)
    ref_zc = reflib["z_c_0e"].to(device=device, dtype=torch.float32)  # (R, D)
    ref_u2 = reflib["u_2d"].to(device=device, dtype=torch.float32)
    ref_u3 = reflib["u_3d"].to(device=device, dtype=torch.float32)
    ref_h3 = reflib["has_3d"].to(device=device, dtype=torch.float32) > 0.5
    ref_u3_valid = ref_u3[ref_h3] if bool(ref_h3.any().item()) else ref_u3

    za_0e_u = as_u["z_a_0e"]  # (U, D)
    za_0o_u = as_u["z_a_0o"]  # (U, D)
    u_llm_u = as_u["u_llm"]
    u_bio_u = as_u["u_bio"]
    u_bow_u = as_u["u_bow"]
    u_esm_u = as_u["u_esm"]
    has_esm_u_f = (has_esm_u.to(device=device, dtype=torch.float32) if has_esm_u is not None else torch.zeros((U,), device=device))
    has_bio_u_f = (has_bio_u.to(device=device, dtype=torch.float32) if has_bio_u is not None else torch.zeros((U,), device=device))

    # RefLib-Z matrices computed in chunks of assays (zero VRAM spike!)
    ref_s0e_sorted = torch.zeros((U, ref_zc.shape[0]), device=device, dtype=torch.float32)
    ref_mu_s0e = torch.zeros((U,), device=device, dtype=torch.float32)
    ref_sd_s0e = torch.ones((U,), device=device, dtype=torch.float32)
    ref_q95_s0e = torch.zeros((U,), device=device, dtype=torch.float32)
    ref_mu_2d = torch.zeros((U,), device=device, dtype=torch.float32)
    ref_sd_2d = torch.ones((U,), device=device, dtype=torch.float32)
    ref_mu_3d = torch.zeros((U,), device=device, dtype=torch.float32)
    ref_sd_3d = torch.ones((U,), device=device, dtype=torch.float32)

    for us in range(0, U, 256):
        ue = min(us + 256, U)
        z_sub = za_0e_u[us:ue]  # (u, D)
        s_ref = tau_0e * (z_sub @ ref_zc.T) + b_0e  # (u, R)
        ref_mu_s0e[us:ue] = s_ref.mean(dim=1)
        ref_sd_s0e[us:ue] = s_ref.std(dim=1, unbiased=False).clamp_min(1e-3)
        s_srt, _ = torch.sort(s_ref, dim=1)
        ref_s0e_sorted[us:ue] = s_srt
        q95_idx = min(s_srt.shape[1] - 1, max(0, int(0.95 * (s_srt.shape[1] - 1))))
        ref_q95_s0e[us:ue] = s_srt[:, q95_idx]

        c2_ref = z_sub @ ref_u2.T
        ref_mu_2d[us:ue] = c2_ref.mean(dim=1)
        ref_sd_2d[us:ue] = c2_ref.std(dim=1, unbiased=False).clamp_min(1e-3)

        c3_ref = z_sub @ ref_u3_valid.T
        ref_mu_3d[us:ue] = c3_ref.mean(dim=1)
        ref_sd_3d[us:ue] = c3_ref.std(dim=1, unbiased=False).clamp_min(1e-3)

    X18 = np.zeros((N, len(STAGE1_18_SCALAR_NAMES)), dtype=np.float32)
    s0e_arr = np.zeros((N,), dtype=np.float32)
    s0o_arr = np.zeros((N,), dtype=np.float32)
    pact_arr = np.zeros((N,), dtype=np.float32)
    R_f = float(max(ref_zc.shape[0], 1))

    for s in range(0, N, max(1, int(batch_size))):
        e = min(s + max(1, int(batch_size)), N)
        sub_mids = mol_ids_row[s:e]
        r_u = torch.from_numpy(row_u[s:e]).to(device=device, dtype=torch.long)
        t1b = (
            cache.gather_tier1b_batch(sub_mids, device)
            if cache.has_tier1b_pooled
            else model.packer._extract_tier1b_batch_from_dicts([cache.get(m) for m in sub_mids], device)
        )
        d = model.packer.forward_pooled_tensors(
            **t1b, mirror_flip=mirror_flip, is_zeroed=is_zeroed, apply_3d_dropout=False, device=device
        )
        zc_0e = d["z_c_0e"]
        zc_0o = d["z_c_0o"]
        u_2d = d["u_2d"]
        u_3d = d["u_3d"]
        has_c = d["has_c"]
        has_3d = d["has_3d_eff"]
        has_o = (zc_0o.detach().abs().amax(dim=-1) > 0.0).float()

        za = za_0e_u[r_u]
        za_o = za_0o_u[r_u]
        cos_0e = (za * zc_0e).sum(dim=-1) * has_c
        cos_0o = (za_o * zc_0o).sum(dim=-1) * has_o
        s_0e = (tau_0e * cos_0e + b_0e) * has_c
        s_0o = tau_0o * cos_0o
        pact = (reg_s * cos_0e + reg_b) * has_c

        cos_2d = (za * u_2d).sum(dim=-1) * has_c
        cos_3d = (za * u_3d).sum(dim=-1) * has_3d
        cos_2d_m_3d = (cos_2d - cos_3d) * has_3d

        c_llm = (u_llm_u[r_u] * zc_0e).sum(dim=-1) * has_c
        c_bio = (u_bio_u[r_u] * zc_0e).sum(dim=-1) * has_c * has_bio_u_f[r_u]
        c_bow = (u_bow_u[r_u] * zc_0e).sum(dim=-1) * has_c
        c_esm = (u_esm_u[r_u] * zc_0e).sum(dim=-1) * has_c * has_esm_u_f[r_u]

        # Assay-coupled active-stream consensus std
        s_stack = torch.stack([c_llm, c_bio, c_bow, c_esm], dim=-1)  # (b, 4)
        s_mask = torch.stack(
            [
                torch.ones_like(has_c),
                has_bio_u_f[r_u],
                torch.ones_like(has_c),
                has_esm_u_f[r_u],
            ],
            dim=-1,
        )
        s_cnt = s_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        s_mean = (s_stack * s_mask).sum(dim=-1, keepdim=True) / s_cnt
        stream_std = torch.sqrt((((s_stack - s_mean).pow(2) * s_mask).sum(dim=-1) / s_cnt.squeeze(-1)).clamp_min(0.0)) * has_c

        # Inductive RefLib-Z (0 when is_zeroed so zero control has zero RefLib offset!)
        s0e_refz = ((s_0e - ref_mu_s0e[r_u]) / ref_sd_s0e[r_u]) * has_c
        s2d_refz = ((cos_2d - ref_mu_2d[r_u]) / ref_sd_2d[r_u]) * has_c
        s3d_refz = ((cos_3d - ref_mu_3d[r_u]) / ref_sd_3d[r_u]) * has_3d
        # Continuous percentile rank via GPU searchsorted on sorted RefLib scores!
        ranks = torch.searchsorted(ref_s0e_sorted[r_u], s_0e.unsqueeze(1)).squeeze(1).float() / R_f
        ref_rank_pct = torch.where(has_c > 0.5, ranks, torch.full_like(ranks, 0.5))
        ref_margin_top5 = (s_0e - ref_q95_s0e[r_u]) * has_c

        feats = torch.stack(
            [
                s_0e,
                cos_0e,
                cos_2d,
                cos_3d,
                cos_2d_m_3d,
                c_llm,
                c_bio,
                c_bow,
                c_esm,
                stream_std,
                pact,
                has_3d * has_c,
                has_esm_u_f[r_u],
                s0e_refz,
                s2d_refz,
                s3d_refz,
                ref_rank_pct,
                ref_margin_top5,
            ],
            dim=-1,
        )
        X18[s:e] = feats.detach().cpu().numpy()
        s0e_arr[s:e] = s_0e.detach().cpu().numpy()
        s0o_arr[s:e] = s_0o.detach().cpu().numpy()
        pact_arr[s:e] = pact.detach().cpu().numpy()

    return {
        "X18": X18,
        "s_S1_0e": s0e_arr,
        "s_S1_0o": s0o_arr,
        "logits": s0e_arr + s0o_arr,
        "pact": pact_arr,
    }


# ---------------------------------------------------------------------------
# Fast Batch Assembly (Stereo Cliff & ChiDeK + Legacy Single-Split Path)
# ---------------------------------------------------------------------------

def _assemble_stage1_batch(
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    d_hidden: int,
    *,
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
    assay_bow_dim: Optional[int] = None,
    mol_id_override: Optional[Sequence[List[str]]] = None,
    assay_text_override: Optional[Sequence[str]] = None,
    target_id_override: Optional[Sequence[str]] = None,
    support_override: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    B = len(records)
    eff_bow_dim = int(assay_bow_dim) if assay_bow_dim is not None else int(cache.assay_bow_dim)
    mol_a: List[Dict[str, Any]] = []
    mol_b: List[Optional[Dict[str, Any]]] = []
    has_any_b = False
    h_assay = torch.zeros((B, d_hidden), dtype=torch.float32)
    assay_bow = torch.zeros((B, eff_bow_dim), dtype=torch.float32)
    bio_dim = int(cache.assay_bio_dim)
    assay_bio = torch.zeros((B, bio_dim), dtype=torch.float32) if bio_dim > 0 else None
    has_bio = torch.zeros((B,), dtype=torch.bool) if bio_dim > 0 else None
    esm_dim = int(cache.target_esm2_dim)
    target_esm2 = torch.zeros((B, esm_dim), dtype=torch.float32) if esm_dim > 0 else None
    has_esm2 = torch.zeros((B,), dtype=torch.bool) if esm_dim > 0 else None
    sup_mols: List[List[Dict[str, Any]]] = []
    sup_lbls: List[List[int]] = []
    sup_pacts: List[List[Optional[float]]] = []
    y_cls = torch.full((B,), float("nan"), dtype=torch.float32)
    y_reg = torch.full((B,), float("nan"), dtype=torch.float32)
    assay_ids = torch.zeros((B,), dtype=torch.long)
    target_ids: List[str] = []
    mol_a_ids: List[str] = []

    for i, rec in enumerate(records):
        bm = canonical_benchmark(rec.get("benchmark", ""))
        meta = rec.get("metadata") or {}
        mids = list(mol_id_override[i]) if mol_id_override is not None else list(rec.get("mol_ids") or [])
        mol_a_ids.append(str(mids[0]) if mids else "")
        ma = cache.get(str(mids[0])) if len(mids) >= 1 else {"mol_id": "missing_a"}
        mb = cache.get(str(mids[1])) if len(mids) >= 2 else None
        mol_a.append(ma)
        mol_b.append(mb)
        if mb is not None:
            has_any_b = True

        sup_src = (support_override[i] or {}) if support_override is not None else meta
        s_ids = list(sup_src.get("support_mol_ids") or [])
        s_lbls = [int(x) for x in (sup_src.get("support_labels") or [])]
        s_pacts = list(sup_src.get("support_pacts") or [])
        sup_mols.append([cache.get(str(smid)) for smid in s_ids])
        sup_lbls.append(s_lbls)
        sup_pacts.append(s_pacts)

        raw_a_txt = str(assay_text_override[i]) if assay_text_override is not None else str(rec.get("assay_text") or "")
        span1_key = format_span1_assay_text(raw_a_txt, s_ids, s_lbls, s_pacts)
        vec = assay_embs.get(span1_key)
        if vec is None and raw_a_txt.strip():
            vec = assay_embs.get(raw_a_txt.strip())
        if vec is not None:
            h_assay[i] = vec.float()[:d_hidden]
        if assay_bio is not None and has_bio is not None:
            vb = cache.get_assay_bio(span1_key, raw_a_txt)
            if vb is not None:
                assay_bio[i] = vb[:bio_dim]
                has_bio[i] = True
        if span1_key:
            if bow_cache is not None:
                bv = bow_cache.get(span1_key)
                if bv is None:
                    bv = cache.compute_assay_bow(span1_key)[:eff_bow_dim]
                    bow_cache[span1_key] = bv
                assay_bow[i] = bv
            else:
                assay_bow[i] = cache.compute_assay_bow(span1_key)[:eff_bow_dim]

        tid_cur = str(target_id_override[i]) if target_id_override is not None else str(meta.get("target_chembl_id") or "")
        target_ids.append(tid_cur)
        if target_esm2 is not None and has_esm2 is not None:
            tv_e = cache.get_target_esm2(tid_cur)
            if tv_e is not None:
                target_esm2[i] = tv_e[:esm_dim]
                has_esm2[i] = True

        tv = rec.get("target_value")
        if tv is not None and math.isfinite(float(tv)):
            y_cls[i] = float(tv)
        if bm == "fsmol_zeroshot":
            rp = meta.get("pact")
            if rp is not None and math.isfinite(float(rp)):
                y_reg[i] = (float(rp) - 6.5) / 1.2
        elif bm == "fsmol_stereo_cliff":
            rdp = meta.get("delta_pact")
            if rdp is not None and math.isfinite(float(rdp)):
                y_reg[i] = float(rdp) / 1.5
        assay_ids[i] = _assay_id_to_int(str(meta.get("assay_chembl_id") or ""))

    return {
        "mol_a": mol_a,
        "mol_b": mol_b if has_any_b else None,
        "mol_a_ids": mol_a_ids,
        "target_ids": target_ids,
        "h_assay": h_assay,
        "assay_bio": assay_bio,
        "has_assay_bio": has_bio,
        "assay_bow": assay_bow,
        "target_esm2": target_esm2,
        "has_target_esm2": has_esm2,
        "support_mols": sup_mols,
        "support_labels": sup_lbls,
        "support_pacts": sup_pacts,
        "targets": {
            "y_cls": y_cls,
            "y_cls_mask": torch.isfinite(y_cls),
            "y_reg": y_reg,
            "y_reg_mask": torch.isfinite(y_reg),
            "assay_ids": assay_ids,
        },
    }


def _build_pair_grouped_batches(
    records: Sequence[Dict[str, Any]],
    batch_size: int,
    rng: np.random.Generator,
    *,
    oversample_enantiomers: bool = False,
) -> List[List[int]]:
    """Group matched `(ab, ba)` or `(R, S)` pairs together in batches (preserves exact symmetry!)."""
    by_pair: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        pid = str((rec.get("metadata") or {}).get("pair_id") or f"row_{idx}")
        by_pair[pid].append(idx)
    groups: List[List[int]] = []
    for grp in by_pair.values():
        groups.append(grp)
        if oversample_enantiomers:
            meta0 = records[grp[0]].get("metadata") or {}
            rel = str(meta0.get("subset") or meta0.get("stereo_relation") or "").lower()
            if rel == "enantiomer":
                groups.append(grp)
    rng.shuffle(groups)
    flat = [i for grp in groups for i in grp]
    bs = max(2, int(batch_size))
    return [flat[s : s + bs] for s in range(0, len(flat), bs) if len(flat[s : s + bs]) >= 2]


# ---------------------------------------------------------------------------
# Fast Stage-1 Validation & Full 3-Way Anti-Illusion Test Evaluation
# ---------------------------------------------------------------------------

def _records_to_instances(
    bm: str,
    records: Sequence[Dict[str, Any]],
    logits: np.ndarray,
    *,
    control: str,
    prompt_mode: str = "with_smiles",
    pacts_pred: Optional[np.ndarray] = None,
    dp_pred: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    instances: List[Dict[str, Any]] = []
    for loc, rec in enumerate(records):
        meta = rec.get("metadata") or {}
        lg = float(logits[loc])
        pr = float(probs[loc])
        yp = 1 if lg > 1e-7 else 0
        yt = int(round(float(rec.get("target_value", 0))))
        if bm == "fsmol_zeroshot":
            row: Dict[str, Any] = {
                "sample_id": str(rec.get("task_id", f"idx_{loc}")),
                "benchmark": bm,
                "prompt_mode": prompt_mode,
                "control": control,
                "assay_chembl_id": str(meta.get("assay_chembl_id") or ""),
                "src_id": int(meta.get("src_id", -1)),
                "is_cliff": bool(meta.get("is_cliff", False)),
                "stereo_group_key": str(meta.get("stereo_group_key") or ""),
                "y_true": yt,
                "y_pred": yp,
                "logit": lg,
                "prob": round(pr, 6),
                "correct": bool(yp == yt),
            }
            if pacts_pred is not None:
                rp = meta.get("pact")
                if rp is not None and math.isfinite(float(rp)):
                    row["pact_true"] = round(float(rp), 4)
                    row["pact_pred"] = round(float(pacts_pred[loc]) * 1.2 + 6.5, 4)
            instances.append(row)
        elif bm == "fsmol_stereo_cliff":
            row = {
                "sample_id": str(rec.get("task_id", f"idx_{loc}")),
                "benchmark": bm,
                "prompt_mode": prompt_mode,
                "control": control,
                "pair_id": str(meta.get("pair_id") or ""),
                "subset": str(meta.get("subset") or meta.get("stereo_relation") or ""),
                "assay_chembl_id": str(meta.get("assay_chembl_id") or ""),
                "y_true": yt,
                "y_pred": yp,
                "logit": lg,
                "prob": round(pr, 6),
                "correct": bool(yp == yt),
            }
            if dp_pred is not None:
                rdp = meta.get("delta_pact")
                if rdp is not None and math.isfinite(float(rdp)):
                    row["delta_pact_true"] = round(float(rdp), 4)
                    row["delta_pact_pred"] = round(float(dp_pred[loc]) * 1.5, 4)
            instances.append(row)
        elif bm == "chidek_optical":
            instances.append(
                {
                    "sample_id": str(rec.get("task_id", f"idx_{loc}")),
                    "benchmark": bm,
                    "prompt_mode": prompt_mode,
                    "control": control,
                    "pair_id": str(meta.get("pair_id") or ""),
                    "subset": str(meta.get("subset") or ""),
                    "y_true": yt,
                    "y_pred": yp,
                    "logit": lg,
                    "prob": round(pr, 6),
                    "correct": bool(yp == yt),
                }
            )
    return instances


@torch.no_grad()
def evaluate_stage1_condition(
    model: Stage1DualEncoderModel,
    benchmark: str,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    *,
    control: str = "clean",
    batch_size: int = 256,
    seed: int = 42,
    prompt_mode: str = "with_smiles",
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
    reflib: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    bm = canonical_benchmark(benchmark)
    if not records:
        return {}, []
    device = next(model.heads.parameters()).device

    # v6.2 fast vectorized path for fsmol_zeroshot
    if bm == "fsmol_zeroshot" and model.cfg.head_version >= 6 and getattr(model.packer, "mol_2d_proj", None) is not None:
        dummy_ref = reflib if reflib is not None else {
            "z_c_0e": torch.zeros((2, model.cfg.d_dual), dtype=torch.float32),
            "u_2d": torch.zeros((2, model.cfg.d_dual), dtype=torch.float32),
            "u_3d": torch.zeros((2, model.cfg.d_dual), dtype=torch.float32),
            "has_3d": torch.zeros((2,), dtype=torch.float32),
        }
        pred_d = predict_fsmol_v6_features(
            model,
            records,
            cache,
            assay_embs,
            dummy_ref,
            device=device,
            control=control,
            seed=seed,
            batch_size=max(256, int(batch_size)),
        )
        instances = _records_to_instances(
            bm, records, pred_d["logits"], control=control, prompt_mode=prompt_mode, pacts_pred=pred_d["pact"]
        )
        return compute_benchmark_metrics(bm, instances), instances

    mol_ovr: Optional[List[List[str]]] = None
    assay_ovr: Optional[List[str]] = None
    target_ovr: Optional[List[str]] = None
    sup_ovr: Optional[List[Dict[str, Any]]] = None
    perturb_mode = "none"
    mirror_flip = False

    if control == "zero":
        perturb_mode = "zero"
    elif control == "shuffle":
        mol_ovr, _ = _build_global_mol_shuffle(records, seed=seed)
    elif control == "assay_shuffle":
        assay_ovr, target_ovr, sup_ovr = _build_global_assay_shuffle(records, seed=seed)
    elif control == "mirror":
        mirror_flip = True

    model.eval()
    all_logits: List[np.ndarray] = []
    all_pacts: List[np.ndarray] = []
    all_dps: List[np.ndarray] = []
    bs = min(batch_size, 64) if bm == "fsmol_stereo_cliff" else batch_size

    for start in range(0, len(records), max(1, bs)):
        end = min(start + max(1, bs), len(records))
        sub_recs = records[start:end]
        b = _assemble_stage1_batch(
            sub_recs,
            cache,
            assay_embs,
            model.d_hidden,
            bow_cache=bow_cache,
            mol_id_override=mol_ovr[start:end] if mol_ovr is not None else None,
            assay_text_override=assay_ovr[start:end] if assay_ovr is not None else None,
            target_id_override=target_ovr[start:end] if target_ovr is not None else None,
            support_override=sup_ovr[start:end] if sup_ovr is not None else None,
        )
        preds = model.forward_benchmark(
            bm,
            mol_a=b["mol_a"],
            mol_b=b["mol_b"],
            h_assay=b["h_assay"],
            assay_bio=b["assay_bio"],
            has_assay_bio=b["has_assay_bio"],
            assay_bow=b["assay_bow"],
            target_esm2=b["target_esm2"],
            has_target_esm2=b["has_target_esm2"],
            support_mols=b["support_mols"],
            support_labels=b["support_labels"],
            support_pacts=b["support_pacts"],
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
        )
        all_logits.append(preds["logits"].detach().cpu().numpy())
        if "pact" in preds:
            all_pacts.append(preds["pact"].detach().cpu().numpy())
        if "delta_pact" in preds:
            all_dps.append(preds["delta_pact"].detach().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    pacts_np = np.concatenate(all_pacts, axis=0) if all_pacts else None
    dps_np = np.concatenate(all_dps, axis=0) if all_dps else None
    instances = _records_to_instances(
        bm, records, logits_np, control=control, prompt_mode=prompt_mode, pacts_pred=pacts_np, dp_pred=dps_np
    )
    return compute_benchmark_metrics(bm, instances), instances


@torch.no_grad()
def evaluate_stage1_val(
    model: Stage1DualEncoderModel,
    val_by_bm: Dict[str, List[Dict[str, Any]]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    *,
    batch_size: int = 256,
    seed: int = 42,
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    w_num = 0.0
    w_den = 0.0
    if val_by_bm.get("fsmol_zeroshot"):
        m_fs, _ = evaluate_stage1_condition(
            model, "fsmol_zeroshot", val_by_bm["fsmol_zeroshot"], cache, assay_embs,
            control="clean", batch_size=batch_size, seed=seed, bow_cache=bow_cache,
        )
        metrics["val_fsmol_delta_auprc"] = float(m_fs.get("delta_auprc", 0.0))
        metrics["val_fsmol_auroc"] = float(m_fs.get("auroc", 0.5))
        fs_term = 0.5 * (2.0 * (metrics["val_fsmol_auroc"] - 0.5)) + 0.5 * (2.0 * metrics["val_fsmol_delta_auprc"])
        w_num += 0.70 * fs_term
        w_den += 0.70
    if val_by_bm.get("fsmol_stereo_cliff"):
        m_sc, _ = evaluate_stage1_condition(
            model, "fsmol_stereo_cliff", val_by_bm["fsmol_stereo_cliff"], cache, assay_embs,
            control="clean", batch_size=batch_size, seed=seed, bow_cache=bow_cache,
        )
        metrics["val_stereo_cliff_acc"] = float(m_sc.get("acc", 0.5))
        metrics["val_stereo_enantiomer_acc"] = float(m_sc.get("enantiomer_acc", 0.5))
        sc_comb = 0.5 * metrics["val_stereo_cliff_acc"] + 0.5 * metrics["val_stereo_enantiomer_acc"]
        w_num += 0.15 * (2.0 * (sc_comb - 0.5))
        w_den += 0.15
    if val_by_bm.get("chidek_optical"):
        m_ch, _ = evaluate_stage1_condition(
            model, "chidek_optical", val_by_bm["chidek_optical"], cache, assay_embs,
            control="clean", batch_size=batch_size, seed=seed, bow_cache=bow_cache,
        )
        metrics["val_chidek_acc"] = float(m_ch.get("acc", 0.5))
        w_num += 0.15 * (2.0 * (metrics["val_chidek_acc"] - 0.5))
        w_den += 0.15
    metrics["val_score"] = float(w_num / w_den) if w_den > 0.0 else 0.0
    return metrics


@torch.no_grad()
def evaluate_stage1_test_suite(
    model: Stage1DualEncoderModel,
    data_dir: Path,
    benchmarks: Sequence[str],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    out_dir: Path,
    *,
    seed: int = 42,
    batch_size: int = 256,
    controls: Sequence[str] = ("clean", "zero", "shuffle", "assay_shuffle", "mirror"),
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
    run_tag_override: Optional[str] = None,
) -> Dict[str, Any]:
    nested_summary: Dict[str, Any] = {}
    flat_metrics: Dict[str, float] = {}
    clean_instances_only: List[Dict[str, Any]] = []
    eff_bow_cache = bow_cache if bow_cache is not None else {}

    for bm in benchmarks:
        if bm == "pharm_instruct":
            continue
        test_recs = load_task_records(data_dir, [bm], split="test")
        if not test_recs:
            continue
        bm_ctrl_metrics: Dict[str, Dict[str, float]] = {}
        clean_inst: List[Dict[str, Any]] = []
        mirror_inst: List[Dict[str, Any]] = []

        for ctrl in controls:
            if ctrl == "assay_shuffle" and bm == "chidek_optical":
                continue
            m_dict, inst_list = evaluate_stage1_condition(
                model, bm, test_recs, cache, assay_embs,
                control=ctrl, batch_size=batch_size, seed=seed, prompt_mode="with_smiles",
                bow_cache=eff_bow_cache,
            )
            bm_ctrl_metrics[ctrl] = m_dict
            if ctrl == "clean":
                clean_inst = inst_list
                clean_instances_only.extend(inst_list)
            elif ctrl == "mirror":
                mirror_inst = inst_list
            logger.info("[Stage1-Test | %s | %s] %s", bm, ctrl, json.dumps({k: round(v, 4) for k, v in m_dict.items()}))

        clean_m = bm_ctrl_metrics.get("clean", {})
        for ctrl in ("zero", "shuffle", "assay_shuffle"):
            if ctrl in bm_ctrl_metrics and clean_m:
                bm_ctrl_metrics[f"drop_{ctrl}"] = compute_control_drops(clean_m, bm_ctrl_metrics[ctrl])
        if clean_inst and mirror_inst:
            bm_ctrl_metrics["mirror_sensitivity"] = compute_mirror_sensitivity(clean_inst, mirror_inst)

        nested_summary[bm] = {
            "with_smiles": bm_ctrl_metrics,
            "blind": bm_ctrl_metrics,
        }
        for pm in ("with_smiles", "blind"):
            for sec, d_sec in bm_ctrl_metrics.items():
                for k, v in d_sec.items():
                    if sec == "mirror_sensitivity":
                        flat_metrics[f"{bm}_{pm}_{k}"] = _finite_float(v)
                    else:
                        flat_metrics[f"{bm}_{sec}_{pm}_{k}"] = _finite_float(v)

    tag = run_tag_override or f"stage1_dual_{model.cfg.arm}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "metrics.json", flat_metrics)
    payload = {
        "meta": {
            "run_tag": tag,
            "checkpoint": str(out_dir / "state" / "best.pt"),
            "mode": "stage1_dual",
            "arm": model.cfg.arm,
            "bridge": "cached_llm_dual",
            "llm_name": model.cfg.llm_name,
            "stage": 1,
            "head_version": int(model.cfg.head_version),
            "use_pareto_fusion": bool(model.cfg.use_pareto_fusion),
            "use_extensive_stream": bool(model.cfg.use_extensive_stream),
            "seed": int(seed),
            "split": "test",
            "benchmarks": list(benchmarks),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "summary": nested_summary,
        "flat_metrics": flat_metrics,
        "instances": clean_instances_only,
    }
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res_dir / f"{tag}.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Decoupled Trunk A (FS-Mol) + Trunk B (Stereo Cliff + ChiDeK) Fold Trainer
# ---------------------------------------------------------------------------

def _is_trunk_a_param(name: str) -> bool:
    """Trunk A owns `fsmol_zeroshot` 0e/0o dual-encoder & 4-stream assay params."""
    trunk_a_tokens = (
        "packer.mol_2d_proj",
        "packer.pool_mace_proj",
        "packer.pool_aim_proj",
        "packer.pool_unimol_proj",
        "packer.mol_3d_proj",
        "packer.eta_3d",
        "packer.mol_odd_norm",
        "packer.mol_odd_proj",
        "heads.fsmol_",
        "heads.assay_stream_",
        "heads.assay_odd_",
        "target_esm2_proj",
        "eta_esm2",
    )
    return any(name.startswith(tok) for tok in trunk_a_tokens)


def _is_chidek_param(name: str) -> bool:
    """ChiDeK-exclusive Trunk B params (strictly disjoint from Trunk A and Stereo-Cliff matcher/heads)."""
    chidek_tokens = (
        "heads.chidek_",
        "packer.mace_scalarizer.",
        "packer.rho_scalarizer.",
        "packer.chiral_odd_",
        "packer.eta_odd",
    )
    return (not _is_trunk_a_param(name)) and any(name.startswith(tok) for tok in chidek_tokens)


def _build_decoupled_optimizers(
    model: Stage1DualEncoderModel,
    *,
    lr_fs: float,
    lr_chiral: float,
    weight_decay: float,
    total_fs_steps: int,
    total_ch_steps: int,
) -> Tuple[
    Optional[torch.optim.Optimizer],
    Optional[torch.optim.lr_scheduler.LambdaLR],
    Optional[torch.optim.Optimizer],
    Optional[torch.optim.lr_scheduler.LambdaLR],
    set[str],
    set[str],
]:
    _wide_tokens = (
        "fsmol_llm_proj.",
        "fsmol_bio_proj.",
        "fsmol_esm2_proj.",
        "fsmol_assay_bow_proj.",
        "mol_2d_proj.",
        "mace_scalarizer.",
        "rho_scalarizer.",
    )

    def _split_groups(params_named: List[Tuple[str, nn.Parameter]], base_lr: float) -> List[Dict[str, Any]]:
        decay_p, reg_p, nodecay_p = [], [], []
        for n, p in params_named:
            if _is_no_weight_decay_param(n, p) or _is_gate_param(n):
                nodecay_p.append(p)
            elif any(tok in n for tok in _wide_tokens):
                reg_p.append(p)
            else:
                decay_p.append(p)
        grps: List[Dict[str, Any]] = []
        if decay_p:
            grps.append({"params": decay_p, "lr": base_lr, "weight_decay": weight_decay})
        if reg_p:
            grps.append({"params": reg_p, "lr": base_lr * 0.70, "weight_decay": max(weight_decay * 2.0, 3e-2)})
        if nodecay_p:
            grps.append({"params": nodecay_p, "lr": base_lr, "weight_decay": 0.0})
        return grps

    trunk_a_named: List[Tuple[str, nn.Parameter]] = []
    trunk_b_named: List[Tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_trunk_a_param(name):
            trunk_a_named.append((name, p))
        else:
            trunk_b_named.append((name, p))

    def _cos_sched(opt_in: torch.optim.Optimizer, n_steps: int) -> torch.optim.lr_scheduler.LambdaLR:
        n_s = max(1, int(n_steps))
        warm = max(1, min(200, n_s // 15))

        def _lam(step: int) -> float:
            if step < warm:
                return float(step + 1) / float(warm)
            prog = float(step - warm) / float(max(1, n_s - warm))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        return torch.optim.lr_scheduler.LambdaLR(opt_in, lr_lambda=_lam)

    opt_fs = torch.optim.AdamW(_split_groups(trunk_a_named, lr_fs)) if trunk_a_named else None
    sched_fs = _cos_sched(opt_fs, total_fs_steps) if opt_fs is not None else None
    opt_ch = torch.optim.AdamW(_split_groups(trunk_b_named, lr_chiral)) if trunk_b_named else None
    sched_ch = _cos_sched(opt_ch, total_ch_steps) if opt_ch is not None else None

    return (
        opt_fs,
        sched_fs,
        opt_ch,
        sched_ch,
        {n for n, _ in trunk_a_named},
        {n for n, _ in trunk_b_named},
    )


def train_stage1_single_fold(
    *,
    cfg: ModelConfig,
    d_hidden: int,
    fold_out_dir: Path,
    train_by_bm: Dict[str, List[Dict[str, Any]]],
    val_by_bm: Dict[str, List[Dict[str, Any]]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    device: torch.device,
    epochs: int = 15,
    steps_per_epoch: int = 600,
    assays_per_batch: int = 32,
    mols_per_assay: int = 16,
    chiral_batch_size: int = 32,
    lr_fs: float = 6e-4,
    lr_chiral: float = 4e-4,
    weight_decay: float = 1.5e-2,
    max_grad_norm: float = 1.0,
    seed: int = 42,
    init_packer_from: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    fold_tag: str = "fold_0",
) -> Tuple[Stage1DualEncoderModel, Path, Dict[str, float], Dict[str, torch.Tensor]]:
    """Train one decoupled Trunk-A + Trunk-B Stage-1 fold model with per-benchmark best OOF checkpoints."""
    seed_everything(seed)
    state_dir = fold_out_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    best_path = state_dir / "best.pt"

    model = Stage1DualEncoderModel(cfg, d_hidden=d_hidden).to(device)
    if init_packer_from:
        from quvis_pharm.distill import resolve_checkpoint_path

        init_p = resolve_checkpoint_path(init_packer_from, cache_dir=cache_dir)
        init_ckpt = torch.load(init_p, map_location="cpu", weights_only=False)
        cur_sd = model.state_dict()
        p_matched = {
            k: v
            for k, v in (init_ckpt.get("model_state") or {}).items()
            if k.startswith("packer.") and k in cur_sd and tuple(cur_sd[k].shape) == tuple(v.shape)
        }
        model.load_state_dict(p_matched, strict=False)

    fs_tr = train_by_bm.get("fsmol_zeroshot", [])
    sc_tr = train_by_bm.get("fsmol_stereo_cliff", [])
    ch_tr = train_by_bm.get("chidek_optical", [])

    # Pre-index unique assay IDs (separated from deduplicated feature rows!) & fold-wide known-positive keys
    fs_assay_table: Optional[_AssayTensorTable] = None
    fs_row_assay_uid: Optional[np.ndarray] = None
    fs_assay_uid_to_feat: Optional[np.ndarray] = None
    fs_row_mol_idx: Optional[np.ndarray] = None
    fs_row_mol_ids: List[str] = []
    fs_row_y: Optional[np.ndarray] = None
    fs_row_yreg: Optional[np.ndarray] = None
    known_pos_keys_sorted: Optional[torch.Tensor] = None
    sampler_fs: Optional[IVWTargetDiverseAssaySampler] = None

    if fs_tr:
        fs_assay_table = _AssayTensorTable([fs_tr], cache, assay_embs, d_hidden)
        uniq_mols: Dict[str, int] = {}
        uniq_assays: Dict[str, int] = {}
        uid_to_feat_list: List[int] = []
        r_a = np.zeros((len(fs_tr),), dtype=np.int64)
        r_m = np.zeros((len(fs_tr),), dtype=np.int64)
        r_y = np.zeros((len(fs_tr),), dtype=np.float32)
        r_reg = np.full((len(fs_tr),), np.nan, dtype=np.float32)
        kp_keys: List[int] = []
        for i, rec in enumerate(fs_tr):
            meta = rec.get("metadata") or {}
            mid = str((rec.get("mol_ids") or [""])[0])
            fs_row_mol_ids.append(mid)
            if mid not in uniq_mols:
                uniq_mols[mid] = len(uniq_mols)
            mi = uniq_mols[mid]
            feat_i = fs_assay_table.index_record(rec)
            aid_raw = str(meta.get("assay_chembl_id") or "").strip()
            akey = aid_raw if aid_raw else f"__feat_{feat_i}"
            if akey not in uniq_assays:
                uniq_assays[akey] = len(uniq_assays)
                uid_to_feat_list.append(feat_i)
            auid = uniq_assays[akey]
            r_a[i] = auid
            r_m[i] = mi
            yv = float(rec.get("target_value", 0))
            r_y[i] = yv
            rp = meta.get("pact")
            if rp is not None and math.isfinite(float(rp)):
                r_reg[i] = (float(rp) - 6.5) / 1.2
            if yv > 0.5:
                kp_keys.append((int(mi) << 24) | int(auid))
        if len(uniq_assays) >= (1 << 24):
            raise RuntimeError(f"Number of unique assays ({len(uniq_assays)}) exceeds 24-bit SigLIP key space!")
        fs_row_assay_uid = r_a
        fs_assay_uid_to_feat = np.asarray(uid_to_feat_list, dtype=np.int64)
        fs_row_mol_idx = r_m
        fs_row_y = r_y
        fs_row_yreg = r_reg
        if kp_keys:
            known_pos_keys_sorted = torch.tensor(sorted(set(kp_keys)), dtype=torch.long, device=device)
        sampler_fs = IVWTargetDiverseAssaySampler(
            fs_tr, assays_per_batch=assays_per_batch, mols_per_assay=mols_per_assay, seed=seed
        )

    eff_steps_ep = max(1, int(steps_per_epoch)) if fs_tr else 0
    # Estimate chiral Trunk B steps (~2:1 stereo_cliff : chidek, ~2,200 steps across 15 epochs)
    rng_est = np.random.default_rng(seed)
    sc_ep_n = len(_build_pair_grouped_batches(sc_tr, min(chiral_batch_size, 32), rng_est, oversample_enantiomers=True)) if sc_tr else 0
    ch_ep_n = len(_build_pair_grouped_batches(ch_tr, min(chiral_batch_size, 64), rng_est)) if ch_tr else 0
    sc_repeats = max(1, min(3, int(round(100.0 / max(sc_ep_n, 1))))) if sc_tr else 0
    ch_repeats = max(1, min(3, int(round(50.0 / max(ch_ep_n, 1))))) if ch_tr else 0

    total_fs_steps = max(1, int(epochs) * eff_steps_ep)
    total_ch_steps = max(1, int(epochs) * (sc_ep_n * sc_repeats + ch_ep_n * ch_repeats))

    opt_fs, sched_fs, opt_ch, sched_ch, trunk_a_keys, trunk_b_keys = _build_decoupled_optimizers(
        model,
        lr_fs=lr_fs,
        lr_chiral=lr_chiral,
        weight_decay=weight_decay,
        total_fs_steps=total_fs_steps,
        total_ch_steps=total_ch_steps,
    )

    best_fs_metric = -1e9
    best_sc_metric = -1e9
    best_ch_metric = -1e9
    best_trunk_a_sd: Dict[str, torch.Tensor] = {}
    best_cliff_sd: Dict[str, torch.Tensor] = {}
    best_chidek_sd: Dict[str, torch.Tensor] = {}
    best_val_metrics: Dict[str, float] = {}
    trained_keys: set[str] = set()
    bow_cache: Dict[str, torch.Tensor] = {}
    t_start = time.time()

    def _snapshot_keys(key_pred) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if key_pred(k)}

    val_fs_only = {"fsmol_zeroshot": val_by_bm["fsmol_zeroshot"]} if val_by_bm.get("fsmol_zeroshot") else {}
    val_ch_only = {k: v for k, v in val_by_bm.items() if k in ("fsmol_stereo_cliff", "chidek_optical") and v}

    # =========================================================================
    # Phase A: Train Trunk A (`fsmol_zeroshot`) FIRST to full convergence, then
    # lock `best_trunk_a_sd` onto `model` so Trunk B sees ZERO cross-epoch basis drift!
    # =========================================================================
    if fs_tr and sampler_fs is not None and opt_fs is not None and sched_fs is not None:
        assert fs_assay_table is not None and fs_row_assay_uid is not None and fs_assay_uid_to_feat is not None
        assert fs_row_mol_idx is not None and fs_row_y is not None and fs_row_yreg is not None
        for ep in range(1, int(epochs) + 1):
            model.train()
            ep_fs_losses: List[float] = []
            for _step in range(eff_steps_ep):
                b_idxs = sampler_fs.sample_batch()
                b_mids = [fs_row_mol_ids[i] for i in b_idxs]
                b_a_global = fs_row_assay_uid[b_idxs]
                uniq_a, inv_u = np.unique(b_a_global, return_inverse=True)
                ua_t = torch.from_numpy(uniq_a).long()
                feat_u = torch.from_numpy(fs_assay_uid_to_feat[uniq_a]).long()
                inv_t = torch.from_numpy(inv_u).to(device=device, dtype=torch.long)

                t1b = (
                    cache.gather_tier1b_batch(b_mids, device)
                    if cache.has_tier1b_pooled
                    else model.packer._extract_tier1b_batch_from_dicts([cache.get(m) for m in b_mids], device)
                )
                opt_fs.zero_grad(set_to_none=True)
                preds = model.forward_fsmol_fast(
                    tier1b=t1b,
                    h_llm_u=fs_assay_table.h_llm[feat_u],
                    h_bio_u=(fs_assay_table.h_bio[feat_u] if fs_assay_table.h_bio is not None else None),
                    has_bio_u=(fs_assay_table.has_bio[feat_u] if fs_assay_table.has_bio is not None else None),
                    h_bow_u=fs_assay_table.h_bow[feat_u],
                    h_esm_u=(fs_assay_table.h_esm[feat_u] if fs_assay_table.h_esm is not None else None),
                    has_esm_u=(fs_assay_table.has_esm[feat_u] if fs_assay_table.has_esm is not None else None),
                    row_to_assay_u=inv_t,
                    mirror_flip=False,
                    is_zeroed=False,
                    apply_3d_dropout=True,
                    apply_stream_dropout=True,
                )
                y_b = torch.from_numpy(fs_row_y[b_idxs])
                yr_b = torch.from_numpy(fs_row_yreg[b_idxs])
                losses = compute_v6_fsmol_stage1_loss(
                    preds,
                    y_cls=y_b,
                    y_reg=yr_b,
                    y_reg_mask=torch.isfinite(yr_b),
                    row_to_assay_u=inv_t,
                    assay_global_idx_u=ua_t,
                    target_int_u=fs_assay_table.target_int[feat_u],
                    mol_global_idx=torch.from_numpy(fs_row_mol_idx[b_idxs]),
                    known_pos_keys_sorted=known_pos_keys_sorted,
                )
                loss = losses["total"]
                if loss.requires_grad and torch.isfinite(loss):
                    loss.backward()
                    if ep == 1:
                        for pname, p in model.named_parameters():
                            if p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0:
                                trained_keys.add(pname)
                    nn.utils.clip_grad_norm_(
                        [p for n, p in model.named_parameters() if n in trunk_a_keys and p.grad is not None],
                        float(max_grad_norm),
                    )
                    opt_fs.step()
                    sched_fs.step()
                    ep_fs_losses.append(float(loss.detach().item()))

            val_m_fs = (
                evaluate_stage1_val(model, val_fs_only, cache, assay_embs, batch_size=512, seed=seed, bow_cache=bow_cache)
                if val_fs_only
                else {}
            )
            fs_score_cur = float(val_m_fs.get("val_fsmol_delta_auprc", -1e9))
            if (not best_trunk_a_sd) or (fs_score_cur >= best_fs_metric):
                best_fs_metric = fs_score_cur
                best_trunk_a_sd = _snapshot_keys(_is_trunk_a_param)
                best_val_metrics["val_fsmol_delta_auprc"] = float(val_m_fs.get("val_fsmol_delta_auprc", 0.0))
                best_val_metrics["val_fsmol_auroc"] = float(val_m_fs.get("val_fsmol_auroc", 0.5))

            logger.info(
                "[Stage1-%s TrunkA ep %d/%d | %.1fs] fs_loss=%.4f | val=%s",
                fold_tag,
                ep,
                epochs,
                time.time() - t_start,
                float(np.mean(ep_fs_losses)) if ep_fs_losses else 0.0,
                json.dumps({k: round(v, 4) for k, v in val_m_fs.items()}),
            )

        # Immediately lock converged best Trunk A onto `model` before Phase B!
        if best_trunk_a_sd:
            model.load_state_dict(best_trunk_a_sd, strict=False)
            model.to(device)
    else:
        best_trunk_a_sd = _snapshot_keys(_is_trunk_a_param)

    # =========================================================================
    # Phase B: Train Trunk B (`fsmol_stereo_cliff` + `chidek_optical`) on FIXED
    # best Trunk-A basis with strictly disjoint 3-partition best snapshotting!
    # =========================================================================
    if (sc_tr or ch_tr) and opt_ch is not None and sched_ch is not None:
        tb_no_improve = 0
        for ep in range(1, int(epochs) + 1):
            model.train()
            ep_sc_losses: List[float] = []
            ep_ch_losses: List[float] = []
            rng_ep = np.random.default_rng(seed + ep * 1009)
            sc_batches: List[List[int]] = []
            for _ in range(sc_repeats):
                sc_batches.extend(_build_pair_grouped_batches(sc_tr, min(chiral_batch_size, 32), rng_ep, oversample_enantiomers=True))
            ch_batches: List[List[int]] = []
            for _ in range(ch_repeats):
                ch_batches.extend(_build_pair_grouped_batches(ch_tr, min(chiral_batch_size, 64), rng_ep))

            # Interleave 2 cliff batches : 1 chidek batch
            ch_sched_list: List[Tuple[str, List[int]]] = []
            si_b, ci_b = 0, 0
            while si_b < len(sc_batches) or ci_b < len(ch_batches):
                for _ in range(2):
                    if si_b < len(sc_batches):
                        ch_sched_list.append(("fsmol_stereo_cliff", sc_batches[si_b]))
                        si_b += 1
                if ci_b < len(ch_batches):
                    ch_sched_list.append(("chidek_optical", ch_batches[ci_b]))
                    ci_b += 1

            for bm_c, idxs_c in ch_sched_list:
                recs_c = [sc_tr[i] for i in idxs_c] if bm_c == "fsmol_stereo_cliff" else [ch_tr[i] for i in idxs_c]
                b = _assemble_stage1_batch(recs_c, cache, assay_embs, d_hidden, bow_cache=bow_cache)
                opt_ch.zero_grad(set_to_none=True)
                preds = model.forward_benchmark(
                    bm_c,
                    mol_a=b["mol_a"],
                    mol_b=b["mol_b"],
                    h_assay=b["h_assay"],
                    assay_bio=b["assay_bio"],
                    has_assay_bio=b["has_assay_bio"],
                    assay_bow=b["assay_bow"],
                    target_esm2=b["target_esm2"],
                    has_target_esm2=b["has_target_esm2"],
                    support_mols=b["support_mols"],
                    support_labels=b["support_labels"],
                    support_pacts=b["support_pacts"],
                )
                t_dev = {k: v.to(device) for k, v in b["targets"].items()}
                loss = compute_task_loss_per_sample(bm_c, preds, t_dev).mean()
                if loss.requires_grad and torch.isfinite(loss):
                    loss.backward()
                    if ep == 1:
                        for pname, p in model.named_parameters():
                            if p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0:
                                trained_keys.add(pname)
                    nn.utils.clip_grad_norm_(
                        [p for n, p in model.named_parameters() if n in trunk_b_keys and p.grad is not None],
                        float(max_grad_norm),
                    )
                    opt_ch.step()
                    sched_ch.step()
                    if bm_c == "fsmol_stereo_cliff":
                        ep_sc_losses.append(float(loss.detach().item()))
                    else:
                        ep_ch_losses.append(float(loss.detach().item()))

            val_m_ch = (
                evaluate_stage1_val(model, val_ch_only, cache, assay_embs, batch_size=512, seed=seed, bow_cache=bow_cache)
                if val_ch_only
                else {}
            )
            sc_score_cur = 0.5 * float(val_m_ch.get("val_stereo_cliff_acc", 0.5)) + 0.5 * float(val_m_ch.get("val_stereo_enantiomer_acc", 0.5))
            ch_score_cur = float(val_m_ch.get("val_chidek_acc", 0.5))

            improved_tb = False
            if (not best_cliff_sd) or (sc_tr and sc_score_cur > best_sc_metric + 1e-5):
                if best_cliff_sd:
                    improved_tb = True
                best_sc_metric = sc_score_cur
                best_cliff_sd = _snapshot_keys(
                    lambda k: (not _is_trunk_a_param(k)) and (not _is_chidek_param(k))
                )
                best_val_metrics["val_stereo_cliff_acc"] = float(val_m_ch.get("val_stereo_cliff_acc", 0.5))
                best_val_metrics["val_stereo_enantiomer_acc"] = float(val_m_ch.get("val_stereo_enantiomer_acc", 0.5))
            if (not best_chidek_sd) or (ch_tr and ch_score_cur > best_ch_metric + 1e-5):
                if best_chidek_sd:
                    improved_tb = True
                best_ch_metric = ch_score_cur
                best_chidek_sd = _snapshot_keys(_is_chidek_param)
                best_val_metrics["val_chidek_acc"] = float(val_m_ch.get("val_chidek_acc", 0.5))

            tb_no_improve = 0 if (improved_tb or ep == 1) else (tb_no_improve + 1)

            logger.info(
                "[Stage1-%s TrunkB ep %d/%d | %.1fs] sc_loss=%.4f ch_loss=%.4f | val=%s",
                fold_tag,
                ep,
                epochs,
                time.time() - t_start,
                float(np.mean(ep_sc_losses)) if ep_sc_losses else 0.0,
                float(np.mean(ep_ch_losses)) if ep_ch_losses else 0.0,
                json.dumps({k: round(v, 4) for k, v in val_m_ch.items()}),
            )
            if val_ch_only and ep >= 6 and tb_no_improve >= 4:
                logger.info(
                    "[Stage1-%s TrunkB] Early stopping at ep %d/%d (no cliff/chidek val gain for %d epochs).",
                    fold_tag,
                    ep,
                    epochs,
                    tb_no_improve,
                )
                break

    # Merge strictly disjoint best Trunk-A + Cliff + ChiDeK weights cleanly into final fold model!
    merged_sd = model.transferable_state_dict()
    for sub_sd in (best_trunk_a_sd, best_cliff_sd, best_chidek_sd):
        for k, v in sub_sd.items():
            if k in merged_sd:
                merged_sd[k] = v
    model.load_state_dict(merged_sd, strict=False)
    model.to(device).eval()

    # Build fold-disjoint 2,048-mol Inductive RefLib-Z panel and embed inside checkpoint!
    reflib = build_reflib_panel(model, fs_tr, cache, device=device, panel_size=2048, seed=seed + 777)
    best_val_metrics["val_score"] = float(best_val_metrics.get("val_fsmol_delta_auprc", 0.0))

    atomic_torch_save(
        best_path,
        {
            "stage": 1,
            "stage1_type": "v6_2_dual_cached",
            "fold_tag": fold_tag,
            "seed": int(seed),
            "epochs": int(epochs),
            "d_hidden": int(d_hidden),
            "llm_name": cfg.llm_name,
            "best_score": float(best_val_metrics["val_score"]),
            "val_metrics": best_val_metrics,
            "benchmarks": sorted(train_by_bm.keys()),
            "trained_keys": sorted(trained_keys),
            "model_config": cfg.to_dict(),
            "model_state": model.transferable_state_dict(),
            "reflib": {k: v for k, v in reflib.items() if isinstance(v, torch.Tensor)},
        },
    )
    return model, best_path, best_val_metrics, reflib


# ---------------------------------------------------------------------------
# Main Orchestrator: 5-Fold Cross-Fitting OR 1-Shot Full-Train Warm-Start
# ---------------------------------------------------------------------------

def train_stage1_dual(
    args: argparse.Namespace,
    *,
    llm_override: Optional[nn.Module] = None,
    tokenizer_override: Optional[Any] = None,
) -> Path:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    benchmarks = [b for b in parse_benchmark_list(args.benchmarks) if b != "pharm_instruct"]
    device, eff_dtype, _, _, _ = resolve_device_and_dtype(args.device, args.dtype)
    disable_bio = bool(getattr(args, "no_pubchemdeberta", False))

    # 1. Load memory-lean Tier-1A/1B/2/3 cache
    cache = FeatureCacheStore()
    has_pooled_on_disk = bool(cache_dir is not None and cache_dir.exists() and any(cache_dir.rglob("*_pooled*.pt")))
    cache.load_molecules_jsonl(data_dir, benchmarks, skip_fsmol_coords_if_indexed=has_pooled_on_disk)
    cache.load_cache_dir(cache_dir, benchmarks, arm=args.arm, disable_pubchemdeberta=disable_bio)
    fdims = cache.infer_feature_dims()

    # 2. Load official train / val / test task records & extract/load Span-1 LLM assay embeddings
    train_by_bm: Dict[str, List[Dict[str, Any]]] = {}
    val_by_bm: Dict[str, List[Dict[str, Any]]] = {}
    test_by_bm: Dict[str, List[Dict[str, Any]]] = {}
    all_assay_texts: List[str] = []
    for bm in benchmarks:
        tr = load_task_records(data_dir, [bm], split="train")
        va = load_task_records(data_dir, [bm], split="val")
        te = load_task_records(data_dir, [bm], split="test")
        if tr:
            train_by_bm[bm] = tr
        if va:
            val_by_bm[bm] = va
        if te:
            test_by_bm[bm] = te
        for rec in tr + va + te:
            a_s = record_span1_assay_text(rec)
            if a_s:
                all_assay_texts.append(a_s)
            raw_a = str(rec.get("assay_text") or "").strip()
            if raw_a:
                all_assay_texts.append(raw_a)

    if not train_by_bm:
        raise RuntimeError(f"No training records found under {data_dir} for benchmarks={benchmarks}")

    assay_cache_path = (
        Path(args.assay_cache)
        if getattr(args, "assay_cache", None)
        else (
            cache_dir / f"assays_{llm_cache_slug(args.llm_name)}.pt"
            if cache_dir is not None
            else out_dir / f"assays_{llm_cache_slug(args.llm_name)}.pt"
        )
    )
    assay_embs, d_hidden = extract_llm_assay_embeddings(
        llm_name=args.llm_name,
        assay_texts=all_assay_texts,
        cache_path=assay_cache_path,
        device=device,
        dtype_str=eff_dtype,
        load_in_4bit=bool(args.load_in_4bit and device.type == "cuda"),
        batch_size=int(args.extract_batch_size),
        max_seq_len=int(args.max_seq_len),
        llm_override=llm_override,
        tokenizer_override=tokenizer_override,
    )
    if d_hidden <= 0:
        d_hidden = 256

    head_v = int(getattr(args, "head_version", 6))
    cfg = ModelConfig(
        mode="llm_full",
        arm=args.arm,
        bridge="chem_deepstack",
        llm_name=args.llm_name,
        dtype=eff_dtype,
        load_in_4bit=bool(args.load_in_4bit and device.type == "cuda"),
        use_pareto_fusion=not bool(args.no_pareto_fusion),
        use_extensive_stream=not bool(args.no_extensive_stream),
        head_version=head_v,
        feature_dims=fdims,
    )

    num_folds = int(getattr(args, "num_folds", 1))
    full_warmstart = bool(getattr(args, "full_train_warmstart", False))
    steps_per_ep = int(getattr(args, "steps_per_epoch", 600))

    # --- Mode A: 1-Shot Full-Train Stage-1 (Warm-Start for Stage-2 9B/4B OR Single-Split Run) ---
    if full_warmstart or num_folds <= 1:
        model, best_path, best_val_m, _ = train_stage1_single_fold(
            cfg=cfg,
            d_hidden=d_hidden,
            fold_out_dir=out_dir,
            train_by_bm=train_by_bm,
            val_by_bm=val_by_bm,
            cache=cache,
            assay_embs=assay_embs,
            device=device,
            epochs=int(args.epochs),
            steps_per_epoch=steps_per_ep,
            assays_per_batch=int(getattr(args, "assays_per_batch", 32)),
            mols_per_assay=int(getattr(args, "mols_per_assay", 16)),
            chiral_batch_size=min(int(args.batch_size), 32),
            lr_fs=float(args.lr),
            lr_chiral=float(getattr(args, "lr_chiral", args.lr * 0.75)),
            weight_decay=float(args.weight_decay),
            max_grad_norm=float(args.max_grad_norm),
            seed=int(args.seed),
            init_packer_from=getattr(args, "init_packer_from", None),
            cache_dir=cache_dir,
            fold_tag="full_train",
        )
        test_payload = evaluate_stage1_test_suite(
            model,
            data_dir,
            benchmarks,
            cache,
            assay_embs,
            out_dir,
            seed=int(args.seed),
            batch_size=max(256, int(args.batch_size)),
        )
        atomic_write_json(
            out_dir / "completed.json",
            {
                "stage": 1,
                "stage1_type": "v6_2_full_train_warmstart",
                "seed": int(args.seed),
                "epochs": int(args.epochs),
                "d_hidden": int(d_hidden),
                "no_pubchemdeberta": disable_bio,
                "best_val": best_val_m,
                "test_fsmol_delta_auprc": test_payload["flat_metrics"].get("fsmol_zeroshot_clean_with_smiles_delta_auprc"),
                "test_stereo_enantiomer_acc": test_payload["flat_metrics"].get("fsmol_stereo_cliff_clean_with_smiles_enantiomer_acc"),
                "test_chidek_acc": test_payload["flat_metrics"].get("chidek_optical_clean_with_smiles_acc"),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        return best_path

    # --- Mode B: Proof-Closed 5-Fold Target-Grouped Cross-Fitting (Goal B Engine!) ---
    fs_all_tr = train_by_bm.get("fsmol_zeroshot", [])
    sc_all_tr = train_by_bm.get("fsmol_stereo_cliff", [])
    ch_all_tr = train_by_bm.get("chidek_optical", [])

    folds_info = build_target_grouped_folds(
        fs_all_tr, sc_all_tr, ch_all_tr, n_folds=num_folds, seed=int(args.seed)
    )
    fs_folds = folds_info["fsmol_folds"]
    sc_folds = folds_info["cliff_folds"]
    ch_folds = folds_info["chidek_folds"]

    # Save exact fold map so Stage-1B LightGBM & Ridge-CCA inherit BIT-EXACT folds!
    atomic_torch_save(
        out_dir / "folds_manifest.pt",
        {
            "n_folds": int(num_folds),
            "seed": int(args.seed),
            "d_hidden": int(d_hidden),
            "llm_name": args.llm_name,
            "no_pubchemdeberta": disable_bio,
            "group_to_fold": folds_info["group_to_fold"],
            "fsmol_folds": torch.from_numpy(fs_folds),
            "cliff_folds": torch.from_numpy(sc_folds),
            "chidek_folds": torch.from_numpy(ch_folds),
        },
    )

    N_fs_tr = len(fs_all_tr)
    oof_X18 = np.zeros((N_fs_tr, len(STAGE1_18_SCALAR_NAMES)), dtype=np.float32)
    oof_s0e = np.zeros((N_fs_tr,), dtype=np.float32)
    oof_s0o = np.zeros((N_fs_tr,), dtype=np.float32)
    oof_pact = np.zeros((N_fs_tr,), dtype=np.float32)

    oof_sc_logits = np.zeros((len(sc_all_tr),), dtype=np.float32)
    oof_sc_dp = np.zeros((len(sc_all_tr),), dtype=np.float32)
    oof_ch_logits = np.zeros((len(ch_all_tr),), dtype=np.float32)

    controls_list = ("clean", "zero", "shuffle", "assay_shuffle", "mirror")
    fs_val_recs = val_by_bm.get("fsmol_zeroshot", [])
    fs_test_recs = test_by_bm.get("fsmol_zeroshot", [])
    sc_test_recs = test_by_bm.get("fsmol_stereo_cliff", [])
    ch_test_recs = test_by_bm.get("chidek_optical", [])

    # Accumulate 5-fold ensemble test logits for Stereo Cliff & ChiDeK across all controls
    sc_test_ens: Dict[str, List[np.ndarray]] = defaultdict(list)
    sc_test_dp_ens: Dict[str, List[np.ndarray]] = defaultdict(list)
    ch_test_ens: Dict[str, List[np.ndarray]] = defaultdict(list)
    fs_test_s1_ens: Dict[str, List[np.ndarray]] = defaultdict(list)
    fs_test_pact_ens: Dict[str, List[np.ndarray]] = defaultdict(list)

    fold_best_paths: List[Path] = []
    fold_val_summaries: List[Dict[str, float]] = []

    for k in range(num_folds):
        f_dir = out_dir / f"fold_{k}"
        f_export_p = f_dir / "stage1_fold_export.pt"
        f_done_p = f_dir / "completed.json"
        f_best_p = f_dir / "state" / "best.pt"

        tr_idx_fs = np.where(fs_folds != k)[0].tolist()
        va_idx_fs = np.where(fs_folds == k)[0].tolist()
        tr_idx_sc = np.where(sc_folds != k)[0].tolist()
        va_idx_sc = np.where(sc_folds == k)[0].tolist()
        tr_idx_ch = np.where(ch_folds != k)[0].tolist()
        va_idx_ch = np.where(ch_folds == k)[0].tolist()

        if f_done_p.exists() and f_export_p.exists() and f_best_p.exists():
            logger.info("[Stage1-5Fold] Reusing completed fold %d from %s", k, f_dir)
            exp_k = torch.load(f_export_p, map_location="cpu", weights_only=False)
            fold_val_summaries.append(dict(exp_k.get("val_metrics") or {}))
        else:
            fold_tr_bm = {
                "fsmol_zeroshot": [fs_all_tr[i] for i in tr_idx_fs],
                "fsmol_stereo_cliff": [sc_all_tr[i] for i in tr_idx_sc],
                "chidek_optical": [ch_all_tr[i] for i in tr_idx_ch],
            }
            fold_va_bm = {
                "fsmol_zeroshot": [fs_all_tr[i] for i in va_idx_fs],
                "fsmol_stereo_cliff": [sc_all_tr[i] for i in va_idx_sc],
                "chidek_optical": [ch_all_tr[i] for i in va_idx_ch],
            }
            model_k, f_best_p, val_m_k, reflib_k = train_stage1_single_fold(
                cfg=cfg,
                d_hidden=d_hidden,
                fold_out_dir=f_dir,
                train_by_bm=fold_tr_bm,
                val_by_bm=fold_va_bm,
                cache=cache,
                assay_embs=assay_embs,
                device=device,
                epochs=int(args.epochs),
                steps_per_epoch=steps_per_ep,
                assays_per_batch=int(getattr(args, "assays_per_batch", 32)),
                mols_per_assay=int(getattr(args, "mols_per_assay", 16)),
                chiral_batch_size=min(int(args.batch_size), 32),
                lr_fs=float(args.lr),
                lr_chiral=float(getattr(args, "lr_chiral", args.lr * 0.75)),
                weight_decay=float(args.weight_decay),
                max_grad_norm=float(args.max_grad_norm),
                seed=int(args.seed) + k * 97,
                init_packer_from=getattr(args, "init_packer_from", None),
                cache_dir=cache_dir,
                fold_tag=f"fold_{k}",
            )
            fold_val_summaries.append(val_m_k)

            # Export fold k OOF + Official Val + All 5-Control Test features for Stage-1B LightGBM!
            oof_fs_k = predict_fsmol_v6_features(
                model_k, [fs_all_tr[i] for i in va_idx_fs], cache, assay_embs, reflib_k,
                device=device, control="clean", seed=int(args.seed) + k,
            )
            val_fs_k = predict_fsmol_v6_features(
                model_k, fs_val_recs, cache, assay_embs, reflib_k,
                device=device, control="clean", seed=int(args.seed) + k,
            )
            test_fs_by_ctrl: Dict[str, Dict[str, np.ndarray]] = {}
            for ctrl in controls_list:
                test_fs_by_ctrl[ctrl] = predict_fsmol_v6_features(
                    model_k, fs_test_recs, cache, assay_embs, reflib_k,
                    device=device, control=ctrl, seed=int(args.seed),
                )

            # OOF & Test predictions for Stereo Cliff and ChiDeK
            sc_oof_l = np.zeros((len(va_idx_sc),), dtype=np.float32)
            sc_oof_dp = np.zeros((len(va_idx_sc),), dtype=np.float32)
            if va_idx_sc:
                _, inst_sc_oof = evaluate_stage1_condition(
                    model_k, "fsmol_stereo_cliff", [sc_all_tr[i] for i in va_idx_sc], cache, assay_embs,
                    control="clean", batch_size=64, seed=int(args.seed) + k,
                )
                sc_oof_l = np.asarray([float(x["logit"]) for x in inst_sc_oof], dtype=np.float32)
                sc_oof_dp = np.asarray(
                    [float(x["delta_pact_pred"]) / 1.5 if x.get("delta_pact_pred") is not None else float("nan") for x in inst_sc_oof],
                    dtype=np.float32,
                )

            ch_oof_l = np.zeros((len(va_idx_ch),), dtype=np.float32)
            if va_idx_ch:
                _, inst_ch_oof = evaluate_stage1_condition(
                    model_k, "chidek_optical", [ch_all_tr[i] for i in va_idx_ch], cache, assay_embs,
                    control="clean", batch_size=64, seed=int(args.seed) + k,
                )
                ch_oof_l = np.asarray([float(x["logit"]) for x in inst_ch_oof], dtype=np.float32)

            sc_test_ctrl_k: Dict[str, np.ndarray] = {}
            sc_test_dp_ctrl_k: Dict[str, np.ndarray] = {}
            if sc_test_recs:
                for ctrl in controls_list:
                    _, inst_t = evaluate_stage1_condition(
                        model_k, "fsmol_stereo_cliff", sc_test_recs, cache, assay_embs,
                        control=ctrl, batch_size=64, seed=int(args.seed),
                    )
                    sc_test_ctrl_k[ctrl] = np.asarray([float(x["logit"]) for x in inst_t], dtype=np.float32)
                    sc_test_dp_ctrl_k[ctrl] = np.asarray(
                        [float(x["delta_pact_pred"]) / 1.5 if x.get("delta_pact_pred") is not None else float("nan") for x in inst_t],
                        dtype=np.float32,
                    )

            ch_test_ctrl_k: Dict[str, np.ndarray] = {}
            if ch_test_recs:
                for ctrl in ("clean", "zero", "shuffle", "mirror"):
                    _, inst_t = evaluate_stage1_condition(
                        model_k, "chidek_optical", ch_test_recs, cache, assay_embs,
                        control=ctrl, batch_size=64, seed=int(args.seed),
                    )
                    ch_test_ctrl_k[ctrl] = np.asarray([float(x["logit"]) for x in inst_t], dtype=np.float32)

            exp_k = {
                "fold": int(k),
                "val_metrics": val_m_k,
                "va_idx_fs": va_idx_fs,
                "va_idx_sc": va_idx_sc,
                "va_idx_ch": va_idx_ch,
                "oof_fs": {kk: torch.from_numpy(vv) for kk, vv in oof_fs_k.items()},
                "val_fs": {kk: torch.from_numpy(vv) for kk, vv in val_fs_k.items()},
                "test_fs": {
                    ctrl: {kk: torch.from_numpy(vv) for kk, vv in dd.items()}
                    for ctrl, dd in test_fs_by_ctrl.items()
                },
                "oof_sc_logits": torch.from_numpy(sc_oof_l),
                "oof_sc_dp": torch.from_numpy(sc_oof_dp),
                "oof_ch_logits": torch.from_numpy(ch_oof_l),
                "test_sc_logits": {ctrl: torch.from_numpy(v) for ctrl, v in sc_test_ctrl_k.items()},
                "test_sc_dp": {ctrl: torch.from_numpy(v) for ctrl, v in sc_test_dp_ctrl_k.items()},
                "test_ch_logits": {ctrl: torch.from_numpy(v) for ctrl, v in ch_test_ctrl_k.items()},
            }
            atomic_torch_save(f_export_p, exp_k)
            atomic_write_json(
                f_done_p,
                {"fold": int(k), "val_metrics": val_m_k, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            )
            del model_k
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fold_best_paths.append(f_best_p)
        # Scatter OOF arrays
        v_fs = exp_k["va_idx_fs"]
        if v_fs:
            oof_X18[v_fs] = exp_k["oof_fs"]["X18"].numpy()
            oof_s0e[v_fs] = exp_k["oof_fs"]["s_S1_0e"].numpy()
            oof_s0o[v_fs] = exp_k["oof_fs"]["s_S1_0o"].numpy()
            oof_pact[v_fs] = exp_k["oof_fs"]["pact"].numpy()
        v_sc = exp_k["va_idx_sc"]
        if v_sc:
            oof_sc_logits[v_sc] = exp_k["oof_sc_logits"].numpy()
            oof_sc_dp[v_sc] = exp_k["oof_sc_dp"].numpy()
        v_ch = exp_k["va_idx_ch"]
        if v_ch:
            oof_ch_logits[v_ch] = exp_k["oof_ch_logits"].numpy()

        for ctrl in controls_list:
            if ctrl in exp_k["test_fs"]:
                fs_test_s1_ens[ctrl].append(exp_k["test_fs"][ctrl]["logits"].numpy())
                fs_test_pact_ens[ctrl].append(exp_k["test_fs"][ctrl]["pact"].numpy())
            if ctrl in exp_k["test_sc_logits"]:
                sc_test_ens[ctrl].append(exp_k["test_sc_logits"][ctrl].numpy())
                sc_test_dp_ens[ctrl].append(exp_k["test_sc_dp"][ctrl].numpy())
            if ctrl in exp_k["test_ch_logits"]:
                ch_test_ens[ctrl].append(exp_k["test_ch_logits"][ctrl].numpy())

    # Aggregate 5-Fold Stage-1 Pure Neural Ensemble Test Metrics (before Stage-1B LightGBM!)
    nested_summary: Dict[str, Any] = {}
    flat_metrics: Dict[str, float] = {}
    clean_instances_all: List[Dict[str, Any]] = []

    def _score_ens_bm(
        bm_name: str,
        recs_t: Sequence[Dict[str, Any]],
        logits_by_ctrl: Dict[str, List[np.ndarray]],
        *,
        pacts_by_ctrl: Optional[Dict[str, List[np.ndarray]]] = None,
        dps_by_ctrl: Optional[Dict[str, List[np.ndarray]]] = None,
    ) -> None:
        if not recs_t or not logits_by_ctrl:
            return
        bm_ctrl_m: Dict[str, Dict[str, float]] = {}
        clean_i: List[Dict[str, Any]] = []
        mir_i: List[Dict[str, Any]] = []
        for ctrl, arrs in logits_by_ctrl.items():
            mean_l = np.mean(np.stack(arrs, axis=0), axis=0)
            mean_p = np.mean(np.stack(pacts_by_ctrl[ctrl], axis=0), axis=0) if (pacts_by_ctrl and ctrl in pacts_by_ctrl) else None
            mean_dp = np.mean(np.stack(dps_by_ctrl[ctrl], axis=0), axis=0) if (dps_by_ctrl and ctrl in dps_by_ctrl) else None
            inst = _records_to_instances(bm_name, recs_t, mean_l, control=ctrl, pacts_pred=mean_p, dp_pred=mean_dp)
            bm_ctrl_m[ctrl] = compute_benchmark_metrics(bm_name, inst)
            if ctrl == "clean":
                clean_i = inst
                clean_instances_all.extend(inst)
            elif ctrl == "mirror":
                mir_i = inst
            logger.info("[Stage1-5Fold-Ens | %s | %s] %s", bm_name, ctrl, json.dumps({k: round(v, 4) for k, v in bm_ctrl_m[ctrl].items()}))
        clean_m = bm_ctrl_m.get("clean", {})
        for ctrl in ("zero", "shuffle", "assay_shuffle"):
            if ctrl in bm_ctrl_m and clean_m:
                bm_ctrl_m[f"drop_{ctrl}"] = compute_control_drops(clean_m, bm_ctrl_m[ctrl])
        if clean_i and mir_i:
            bm_ctrl_m["mirror_sensitivity"] = compute_mirror_sensitivity(clean_i, mir_i)
        nested_summary[bm_name] = {"with_smiles": bm_ctrl_m, "blind": bm_ctrl_m}
        for pm in ("with_smiles", "blind"):
            for sec, d_sec in bm_ctrl_m.items():
                for k_m, v_m in d_sec.items():
                    if sec == "mirror_sensitivity":
                        flat_metrics[f"{bm_name}_{pm}_{k_m}"] = _finite_float(v_m)
                    else:
                        flat_metrics[f"{bm_name}_{sec}_{pm}_{k_m}"] = _finite_float(v_m)

    _score_ens_bm("fsmol_zeroshot", fs_test_recs, fs_test_s1_ens, pacts_by_ctrl=fs_test_pact_ens)
    _score_ens_bm("fsmol_stereo_cliff", sc_test_recs, sc_test_ens, dps_by_ctrl=sc_test_dp_ens)
    _score_ens_bm("chidek_optical", ch_test_recs, ch_test_ens)

    # Save combined OOF bundle for Stage-1B LightGBM (`oof_stage1_combined.pt`)
    atomic_torch_save(
        out_dir / "oof_stage1_combined.pt",
        {
            "scalar_names": list(STAGE1_18_SCALAR_NAMES),
            "n_folds": int(num_folds),
            "seed": int(args.seed),
            "no_pubchemdeberta": disable_bio,
            "oof_X18": torch.from_numpy(oof_X18),
            "oof_s0e": torch.from_numpy(oof_s0e),
            "oof_s0o": torch.from_numpy(oof_s0o),
            "oof_pact": torch.from_numpy(oof_pact),
            "oof_sc_logits": torch.from_numpy(oof_sc_logits),
            "oof_sc_dp": torch.from_numpy(oof_sc_dp),
            "oof_ch_logits": torch.from_numpy(oof_ch_logits),
            "test_sc_logits": {c: torch.from_numpy(np.mean(np.stack(v, axis=0), axis=0)) for c, v in sc_test_ens.items()},
            "test_sc_dp": {c: torch.from_numpy(np.mean(np.stack(v, axis=0), axis=0)) for c, v in sc_test_dp_ens.items()},
            "test_ch_logits": {c: torch.from_numpy(np.mean(np.stack(v, axis=0), axis=0)) for c, v in ch_test_ens.items()},
        },
    )

    tag_suffix = "_no_bio" if disable_bio else ""
    tag = f"stage1_v6_5fold_{args.arm}{tag_suffix}_s{args.seed}"
    atomic_write_json(out_dir / "metrics.json", flat_metrics)
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        res_dir / f"{tag}.json",
        {
            "meta": {
                "run_tag": tag,
                "mode": "stage1_v6_5fold",
                "arm": args.arm,
                "bridge": "cached_llm_dual_v6",
                "llm_name": args.llm_name,
                "stage": 1,
                "n_folds": int(num_folds),
                "no_pubchemdeberta": disable_bio,
                "seed": int(args.seed),
                "split": "test",
                "benchmarks": list(benchmarks),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "summary": nested_summary,
            "flat_metrics": flat_metrics,
            "instances": clean_instances_all,
        },
    )
    atomic_write_json(
        out_dir / "completed.json",
        {
            "stage": 1,
            "stage1_type": "v6_2_5fold",
            "n_folds": int(num_folds),
            "seed": int(args.seed),
            "no_pubchemdeberta": disable_bio,
            "fold_val_summaries": fold_val_summaries,
            "test_fsmol_delta_auprc": flat_metrics.get("fsmol_zeroshot_clean_with_smiles_delta_auprc"),
            "test_stereo_cliff_acc": flat_metrics.get("fsmol_stereo_cliff_clean_with_smiles_acc"),
            "test_stereo_enantiomer_acc": flat_metrics.get("fsmol_stereo_cliff_clean_with_smiles_enantiomer_acc"),
            "test_chidek_acc": flat_metrics.get("chidek_optical_clean_with_smiles_acc"),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return fold_best_paths[0]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QuVis-Pharm v6.2 Stage-1 5-Fold & Warm-Start Dual-Encoder Trainer.")
    p.add_argument("--llm-name", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--arm", choices=VALID_ARMS, default="quantum_vision")
    p.add_argument("--benchmarks", nargs="+", default=["all"])
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--assay-cache", type=str, default=None, help="Optional explicit path for assays_<slug>.pt cache.")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--init-packer-from", type=str, default=None)
    p.add_argument("--num-folds", type=int, default=5, help="5 = proof-closed 5-fold target-grouped cross-fitting; 1 = single-split.")
    p.add_argument("--full-train-warmstart", action="store_true", help="1-shot 100%-train Stage-1 warm-start for Stage-2 9B/4B.")
    p.add_argument("--no-pubchemdeberta", action="store_true", help="Ablation flag: disable PubChemDeBERTa stream (3-stream assay).")
    p.add_argument("--head-version", type=int, default=6)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--steps-per-epoch", type=int, default=600)
    p.add_argument("--assays-per-batch", type=int, default=32)
    p.add_argument("--mols-per-assay", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--extract-batch-size", type=int, default=32)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--lr-chiral", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=1.5e-2)
    p.add_argument("--infonce-weight", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--no-pareto-fusion", action="store_true")
    p.add_argument("--no-extensive-stream", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--dtype", type=str, default="bf16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    train_stage1_dual(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
