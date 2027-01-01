"""Comprehensive Evaluation Suite & 3-Way Anti-Illusion Controls for QuVis-Pharm.

Evaluates any trained checkpoint (`fast_probe` or `llm_full`) across all pharmacology benchmarks:
  - `fsmol_zeroshot`     : Official FS-Mol per-assay ΔAUPRC, AUPRC, AUROC, cliff-subset ΔAUPRC,
                           within-assay stereoisomer ranking accuracy, and pAct MAE.
  - `fsmol_stereo_cliff` : Overall eutomer ranking accuracy, exact Enantiomer Cliff accuracy,
                           Diastereomer Cliff accuracy, Pairwise Swap/Mirror Consistency Rate (MCR),
                           Both-Correct Rate, AUROC, and signed ΔpAct MAE.
  - `chidek_optical`     : Real experimental 589 nm optical rotation accuracy, AUROC, MCR.
  - `pharm_instruct`     : Causal LM NLL & Perplexity.

Automatically executes ALL 4 Mandatory Anti-Illusion Controls (proving BOTH 3D Physics AND
Natural-Language Assay Text are irreducibly required!):
  1. `clean`         : True 3D molecule + true ChEMBL assay description
  2. `zero`          : 3D molecular embeddings strictly zeroed, assay text unchanged -> `Δ_mol_zero`
  3. `shuffle`       : 3D molecular embeddings globally deranged, assay text unchanged -> `Δ_mol_shuffle`
  4. `assay_shuffle` : ChEMBL assay descriptions globally deranged, 3D molecules unchanged -> `Δ_assay_shuffle`
  5. `mirror`        : Exact 3D spatial inversion (P = -I) applied to molecular embeddings ->
                       measures `mirror_pred_flip_rate` & `mirror_prob_shift` (strictly 0.0 for E(3) models!)

CLI Usage:
  python -m quvis_pharm.eval_suite \\
      --checkpoint runs/exp/state/best.pt \\
      --data-dir data/processed \\
      --cache-dir data/cache \\
      --out-dir runs/exp \\
      --eval-generation
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from quvis_pharm.baselines import compute_fsmol_per_assay_metrics
from quvis_pharm.model import (
    ModelConfig,
    QuantumVisionLLM,
    canonical_benchmark,
    make_derangement,
    resolve_device_and_dtype,
)
from quvis_pharm.train import (
    FeatureCacheStore,
    QuantumBatchCollator,
    QuantumMolDataset,
    _canonical_target_answer,
    atomic_write_json,
    load_task_records,
    parse_benchmark_list,
    parse_generated_answer,
    safe_auroc,
    seed_everything,
)

logger = logging.getLogger("quvis_pharm.eval")

GENERATION_EVAL_BENCHMARKS = frozenset(
    {"fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical"}
)

LOWER_IS_BETTER_KEYS = frozenset(
    {"pact_mae", "delta_pact_mae", "lm_nll", "perplexity"}
)


def _finite_float(val: Any, fallback: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else float(fallback)
    except Exception:
        return float(fallback)


# ---------------------------------------------------------------------------
# Benchmark Metric Computation
# ---------------------------------------------------------------------------

def _compute_pair_consistency(instances: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        pid = inst.get("pair_id")
        if pid:
            by_pair[str(pid)].append(inst)

    n_pairs, n_cons, n_both = 0, 0, 0
    gaps: List[float] = []
    for grp in by_pair.values():
        if len(grp) != 2 or int(grp[0]["y_true"]) == int(grp[1]["y_true"]):
            continue
        n_pairs += 1
        if int(grp[0]["y_pred"]) != int(grp[1]["y_pred"]):
            n_cons += 1
        if bool(grp[0]["correct"]) and bool(grp[1]["correct"]):
            n_both += 1
        gaps.append(abs(float(grp[0]["prob"]) - float(grp[1]["prob"])))

    if n_pairs == 0:
        return {
            "mirror_consistency_rate": 0.0,
            "mirror_both_correct_rate": 0.0,
            "mirror_prob_gap": 0.0,
            "n_mirror_pairs": 0.0,
        }
    return {
        "mirror_consistency_rate": float(n_cons) / float(n_pairs),
        "mirror_both_correct_rate": float(n_both) / float(n_pairs),
        "mirror_prob_gap": float(np.mean(gaps)),
        "n_mirror_pairs": float(n_pairs),
    }


def compute_benchmark_metrics(benchmark: str, instances: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    bm = canonical_benchmark(benchmark)
    if not instances:
        return {}

    if bm == "fsmol_zeroshot":
        m = compute_fsmol_per_assay_metrics(instances)
        p_errs = [
            abs(float(x["pact_pred"]) - float(x["pact_true"]))
            for x in instances
            if x.get("pact_true") is not None and x.get("pact_pred") is not None
        ]
        if p_errs:
            m["pact_mae"] = _finite_float(np.mean(p_errs))
        return {k: _finite_float(v) for k, v in m.items()}

    if bm == "fsmol_stereo_cliff":
        y_cls = [float(x["y_true"]) for x in instances]
        scores = [float(x["logit"]) if x.get("logit") is not None else float(x["prob"]) for x in instances]
        acc = float(np.mean([bool(x["correct"]) for x in instances]))
        auroc = safe_auroc(y_cls, scores)
        pair_m = _compute_pair_consistency(instances)
        en = [x for x in instances if x.get("subset") == "enantiomer"]
        di = [x for x in instances if x.get("subset") == "diastereomer"]
        by_assay_acc: Dict[str, List[float]] = defaultdict(list)
        for x in instances:
            by_assay_acc[str(x.get("assay_chembl_id") or "unknown")].append(1.0 if x.get("correct") else 0.0)
        macro_acc = float(np.mean([float(np.mean(v)) for v in by_assay_acc.values()])) if by_assay_acc else acc
        dp_errs = [
            abs(float(x["delta_pact_pred"]) - float(x["delta_pact_true"]))
            for x in instances
            if x.get("delta_pact_true") is not None and x.get("delta_pact_pred") is not None
        ]
        out = {
            "acc": _finite_float(acc),
            "macro_acc": _finite_float(macro_acc),
            "auroc": _finite_float(auroc),
            "enantiomer_acc": _finite_float(np.mean([bool(x["correct"]) for x in en])) if en else 0.5,
            "diastereomer_acc": _finite_float(np.mean([bool(x["correct"]) for x in di])) if di else 0.5,
            "mirror_consistency_rate": _finite_float(pair_m["mirror_consistency_rate"]),
            "mirror_both_correct_rate": _finite_float(pair_m["mirror_both_correct_rate"]),
            "mirror_prob_gap": _finite_float(pair_m["mirror_prob_gap"]),
            "n_enantiomer": float(len(en)),
            "n_diastereomer": float(len(di)),
            "n_assays_scored": float(len(by_assay_acc)),
            "n": float(len(instances)),
        }
        if dp_errs:
            out["delta_pact_mae"] = _finite_float(np.mean(dp_errs))
        return out

    if bm == "chidek_optical":
        y_cls = [float(x["y_true"]) for x in instances]
        scores = [float(x["logit"]) if x.get("logit") is not None else float(x["prob"]) for x in instances]
        pair_m = _compute_pair_consistency(instances)
        return {
            "acc": _finite_float(np.mean([bool(x["correct"]) for x in instances])),
            "auroc": _finite_float(safe_auroc(y_cls, scores)),
            "mirror_consistency_rate": _finite_float(pair_m["mirror_consistency_rate"]),
            "mirror_both_correct_rate": _finite_float(pair_m["mirror_both_correct_rate"]),
            "mirror_prob_gap": _finite_float(pair_m["mirror_prob_gap"]),
            "n": float(len(instances)),
        }

    if bm == "pharm_instruct":
        nlls = [float(x["lm_nll"]) for x in instances if x.get("lm_nll") is not None]
        mean_nll = float(np.mean(nlls)) if nlls else 0.0
        return {
            "lm_nll": _finite_float(mean_nll),
            "perplexity": _finite_float(math.exp(min(mean_nll, 20.0))),
            "n": float(len(instances)),
        }

    return {}


# ---------------------------------------------------------------------------
# Global Derangement Helpers for Molecule Shuffle & Assay-Text Shuffle
# ---------------------------------------------------------------------------

def _build_global_mol_shuffle(
    records: Sequence[Dict[str, Any]], seed: int
) -> Tuple[List[List[str]], List[str]]:
    """Globally derange BOTH 3D `mol_ids` AND `non_isomeric_smiles` together so
    `shuffle_with_smiles` never leaks the true SMILES in prompt text!"""
    n = len(records)
    orig = [list(r.get("mol_ids") or []) for r in records]
    orig_smi = [str((r.get("metadata") or {}).get("non_isomeric_smiles") or "") for r in records]
    if n <= 1:
        return orig, orig_smi
    perm = make_derangement(n, generator=torch.Generator(device="cpu").manual_seed(seed))
    n_uniq_smi = len({s for s in orig_smi if s})
    out_ids: List[List[str]] = []
    out_smi: List[str] = []
    for i, j in enumerate(perm):
        pick = j
        set_i = set(orig[i])
        bad_pair = (set(orig[pick]) == set_i) or (n_uniq_smi > 1 and orig_smi[pick] and orig_smi[pick] == orig_smi[i])
        if bad_pair and n > 2:
            for off in range(1, n):
                alt = (j + off) % n
                if set(orig[alt]) != set_i and (n_uniq_smi <= 1 or not orig_smi[alt] or orig_smi[alt] != orig_smi[i]):
                    pick = alt
                    break
        out_ids.append(orig[pick])
        out_smi.append(orig_smi[pick])
    return out_ids, out_smi


def _build_global_assay_shuffle(
    records: Sequence[Dict[str, Any]], seed: int
) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    """Globally derange ChEMBL assay descriptions, target_chembl_ids (ESM-2), AND
    few-shot support sets together across DISTINCT assays while keeping query molecules fixed!"""
    n = len(records)
    orig_txt = [str(r.get("assay_text") or "") for r in records]
    orig_aid = [str((r.get("metadata") or {}).get("assay_chembl_id") or "") for r in records]
    orig_tid = [str((r.get("metadata") or {}).get("target_chembl_id") or "") for r in records]
    orig_sup = [
        {
            "support_mol_ids": list((r.get("metadata") or {}).get("support_mol_ids") or []),
            "support_labels": list((r.get("metadata") or {}).get("support_labels") or []),
            "support_pacts": list((r.get("metadata") or {}).get("support_pacts") or []),
        }
        for r in records
    ]
    if n <= 1 or len(set(orig_aid)) <= 1:
        return orig_txt, orig_tid, orig_sup
    perm = make_derangement(n, generator=torch.Generator(device="cpu").manual_seed(seed))
    out_txt: List[str] = []
    out_tid: List[str] = []
    out_sup: List[Dict[str, Any]] = []
    for i, j in enumerate(perm):
        pick = j
        if orig_aid[pick] == orig_aid[i]:
            for off in range(1, n):
                jj = (j + off) % n
                if orig_aid[jj] != orig_aid[i]:
                    pick = jj
                    break
        out_txt.append(orig_txt[pick])
        out_tid.append(orig_tid[pick])
        out_sup.append(orig_sup[pick])
    return out_txt, out_tid, out_sup


# ---------------------------------------------------------------------------
# Single-Condition Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_benchmark_condition(
    model: QuantumVisionLLM,
    benchmark: str,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    *,
    prompt_mode: str,
    control: str,
    batch_size: int,
    max_seq_len: int,
    seed: int,
    dtype_amp: torch.dtype,
    use_amp: bool,
    clean_instances_ref: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    bm = canonical_benchmark(benchmark)
    device = next(model.heads.parameters()).device

    mol_id_override: Optional[List[List[str]]] = None
    smiles_override: Optional[List[str]] = None
    assay_text_override: Optional[List[str]] = None
    target_id_override: Optional[List[str]] = None
    support_override: Optional[List[Dict[str, Any]]] = None
    model_perturb = "none"
    mirror_flip = False

    if control == "shuffle":
        if len(records) >= 2:
            mol_id_override, smiles_override = _build_global_mol_shuffle(records, seed=seed + 9137)
        else:
            model_perturb = "shuffle"
    elif control == "assay_shuffle":
        assay_text_override, target_id_override, support_override = _build_global_assay_shuffle(records, seed=seed + 6151)
    elif control == "zero":
        model_perturb = "zero"
    elif control == "mirror":
        mirror_flip = True
    elif control == "clean":
        pass
    else:
        raise ValueError(f"Unknown control condition {control!r}")

    # Fast v6.2 optimization: on fsmol_zeroshot `mirror` control, strictly achiral molecules
    # (||mace_0o|| <= 1e-4) have bit-exact identical outputs to `clean`! Copy directly and run
    # mirror pass ONLY on chiral molecules!
    n_total = len(records)
    active_orig_indices: List[int] = list(range(n_total))
    pre_copied: Dict[int, Dict[str, Any]] = {}
    if (
        bm == "fsmol_zeroshot"
        and control == "mirror"
        and clean_instances_ref is not None
        and len(clean_instances_ref) == n_total
        and getattr(model.cfg, "head_version", 5) >= 6
        and cache.pool_mace_0o is not None
    ):
        chiral_indices: List[int] = []
        for idx_r, rec in enumerate(records):
            mids = rec.get("mol_ids") or []
            mid0 = str(mids[0]) if mids else ""
            m_idx = cache.pool_mace_mid_to_idx.get(mid0)
            is_chiral_3d = False
            if m_idx is not None and cache.pool_has_mace is not None and int(cache.pool_has_mace[m_idx].item()) > 0:
                if float(cache.pool_mace_0o[m_idx].float().norm().item()) > 1e-4:
                    is_chiral_3d = True
            else:
                meta = rec.get("metadata") or {}
                is_chiral_3d = bool(meta.get("is_chiral", False))
            if is_chiral_3d:
                chiral_indices.append(idx_r)
            else:
                copied = dict(clean_instances_ref[idx_r])
                copied["control"] = "mirror"
                pre_copied[idx_r] = copied
        active_orig_indices = chiral_indices
        if pre_copied:
            logger.info(
                "[eval:%s:mirror] Skipped %d strictly achiral molecules (exact copy from clean); running mirror on %d chiral molecules.",
                bm,
                len(pre_copied),
                len(active_orig_indices),
            )

    # Length-sort active indices for llm_full so GPU padding waste drops ~2x (restored to exact original order!)
    if model.mode == "llm_full" and len(active_orig_indices) > batch_size:
        def _est_len(orig_i: int) -> int:
            a_s = assay_text_override[orig_i] if assay_text_override is not None else str(records[orig_i].get("assay_text") or "")
            q_s = str(records[orig_i].get("question_with_smiles") or records[orig_i].get("prompt_with_smiles") or "")
            return len(a_s) + len(q_s)
        eval_order = sorted(active_orig_indices, key=_est_len)
    else:
        eval_order = active_orig_indices

    sub_recs = [records[i] for i in eval_order]
    sub_mol_ovr = [mol_id_override[i] for i in eval_order] if mol_id_override is not None else None
    sub_smi_ovr = [smiles_override[i] for i in eval_order] if smiles_override is not None else None
    sub_assay_ovr = [assay_text_override[i] for i in eval_order] if assay_text_override is not None else None
    sub_tgt_ovr = [target_id_override[i] for i in eval_order] if target_id_override is not None else None
    sub_sup_ovr = [support_override[i] for i in eval_order] if support_override is not None else None

    inst_by_orig: Dict[int, Dict[str, Any]] = dict(pre_copied)
    if sub_recs:
        ds = QuantumMolDataset(
            records=sub_recs,
            cache=cache,
            prompt_mode=prompt_mode,
            mol_id_override=sub_mol_ovr,
            smiles_override=sub_smi_ovr,
            assay_text_override=sub_assay_ovr,
            target_id_override=sub_tgt_ovr,
            support_override=sub_sup_ovr,
            seed=seed,
        )
        collator = QuantumBatchCollator(
            mode=model.mode,
            tokenizer=model.tokenizer,
            max_seq_len=max_seq_len,
            include_targets_in_lm=(bm == "pharm_instruct"),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collator)

        perturb_gen = torch.Generator(device="cpu").manual_seed(seed + 4242)
        amp_device = "cuda" if device.type == "cuda" else "cpu"
        model.eval()
        cursor = 0
        try:
            for batch in loader:
                b_len = len(batch["benchmarks"])
                batch_orig_ids = eval_order[cursor : cursor + b_len]
                cursor += b_len
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    out = model(
                        batch,
                        perturb_mode=model_perturb,
                        mirror_flip=mirror_flip,
                        generator=perturb_gen,
                    )
                model.clear_bridge_context()

                bpred = out["preds_by_benchmark"].get(bm)
                if bpred is None:
                    continue
                idxs = bpred["indices"]
                targets = batch["targets"]

                if bm == "fsmol_zeroshot":
                    logits_np = bpred["logits"].detach().float().cpu().numpy()
                    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
                    pacts_pred = bpred["pact"].detach().float().cpu().numpy() * 1.2 + 6.5
                    y_cls = targets["y_cls"][idxs].numpy()
                    y_reg = targets["y_reg"][idxs].numpy() * 1.2 + 6.5
                    src_ids_b = batch.get("src_ids") or [-1] * b_len
                    for loc, i in enumerate(idxs):
                        lg = float(logits_np[loc])
                        pr = float(probs[loc])
                        yt = int(round(float(y_cls[loc])))
                        yp = 1 if lg >= 0.0 else 0
                        pt = float(y_reg[loc]) if math.isfinite(float(y_reg[loc])) else None
                        inst_by_orig[batch_orig_ids[i]] = {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "assay_chembl_id": batch["assay_chembl_ids"][i],
                            "src_id": int(src_ids_b[i]),
                            "is_cliff": bool(batch["is_cliffs"][i]),
                            "stereo_group_key": batch["stereo_group_keys"][i],
                            "y_true": yt,
                            "y_pred": yp,
                            "logit": lg,
                            "prob": round(pr, 6),
                            "correct": bool(yp == yt),
                            "pact_true": round(pt, 5) if pt is not None else None,
                            "pact_pred": round(float(pacts_pred[loc]), 5),
                        }

                elif bm == "fsmol_stereo_cliff":
                    logits_np = bpred["logits"].detach().float().cpu().numpy()
                    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
                    dp_pred = bpred["delta_pact"].detach().float().cpu().numpy() * 1.5
                    y_cls = targets["y_cls"][idxs].numpy()
                    y_reg = targets["y_reg"][idxs].numpy() * 1.5
                    for loc, i in enumerate(idxs):
                        lg = float(logits_np[loc])
                        pr = float(probs[loc])
                        yt = int(round(float(y_cls[loc])))
                        yp = 1 if lg > 1e-7 else 0
                        dp_t = float(y_reg[loc]) if math.isfinite(float(y_reg[loc])) else None
                        inst_by_orig[batch_orig_ids[i]] = {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "pair_id": batch["pair_ids"][i],
                            "subset": batch["subsets"][i],
                            "assay_chembl_id": batch["assay_chembl_ids"][i],
                            "y_true": yt,
                            "y_pred": yp,
                            "logit": lg,
                            "prob": round(pr, 6),
                            "correct": bool(yp == yt),
                            "delta_pact_true": round(dp_t, 5) if dp_t is not None else None,
                            "delta_pact_pred": round(float(dp_pred[loc]), 5),
                        }

                elif bm == "chidek_optical":
                    logits_np = bpred["logits"].detach().float().cpu().numpy()
                    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
                    y_cls = targets["y_cls"][idxs].numpy()
                    for loc, i in enumerate(idxs):
                        lg = float(logits_np[loc])
                        pr = float(probs[loc])
                        yt = int(round(float(y_cls[loc])))
                        yp = 1 if lg > 1e-7 else 0
                        inst_by_orig[batch_orig_ids[i]] = {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "pair_id": batch["pair_ids"][i],
                            "subset": batch["subsets"][i],
                            "y_true": yt,
                            "y_pred": yp,
                            "logit": lg,
                            "prob": round(pr, 6),
                            "correct": bool(yp == yt),
                        }

                elif bm == "pharm_instruct":
                    lm_vec = out.get("lm_loss_per_sample")
                    for loc, i in enumerate(idxs):
                        nll = float(lm_vec[i].detach().cpu().item()) if lm_vec is not None else 0.0
                        inst_by_orig[batch_orig_ids[i]] = {
                            "sample_id": batch["task_ids"][i],
                            "benchmark": bm,
                            "prompt_mode": prompt_mode,
                            "control": control,
                            "lm_nll": round(nll, 6),
                        }
        finally:
            model.clear_bridge_context()

    instances = [inst_by_orig[i] for i in range(n_total) if i in inst_by_orig]
    return compute_benchmark_metrics(bm, instances), instances


def compute_control_drops(clean_m: Dict[str, float], pert_m: Dict[str, float]) -> Dict[str, float]:
    drops: Dict[str, float] = {}
    for k, cv in clean_m.items():
        if k in ("n", "n_assays_scored", "n_mirror_pairs", "n_enantiomer", "n_diastereomer") or k not in pert_m:
            continue
        pv = pert_m[k]
        drops[k] = _finite_float((pv - cv) if k in LOWER_IS_BETTER_KEYS else (cv - pv))
    return drops


def compute_mirror_sensitivity(
    clean_inst: Sequence[Dict[str, Any]],
    mirror_inst: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Compare clean vs P=-I mirrored predictions on the exact same records.

    For strictly E(3)-invariant encoders (`unimol2`, `mace_l0`), `mirror_prob_shift == 0.0`
    and `mirror_pred_flip_rate == 0.0` identically.
    """
    by_id = {x["sample_id"]: x for x in mirror_inst}
    shifts: List[float] = []
    flips: List[float] = []
    for c in clean_inst:
        m = by_id.get(c["sample_id"])
        if m is None or "prob" not in c or "prob" not in m:
            continue
        shifts.append(abs(float(c["prob"]) - float(m["prob"])))
        flips.append(1.0 if int(c["y_pred"]) != int(m["y_pred"]) else 0.0)
    return {
        "mirror_prob_shift": _finite_float(np.mean(shifts)) if shifts else 0.0,
        "mirror_pred_flip_rate": _finite_float(np.mean(flips)) if flips else 0.0,
    }


def _select_stratified_gen_records(
    benchmark: str, records: Sequence[Dict[str, Any]], max_samples: int
) -> List[Dict[str, Any]]:
    """Deterministically select a balanced, stratified subset for generation evaluation:
    - `fsmol_zeroshot`: 1 active + 1 inactive per distinct test assay (not just the first 1.3 assays!)
    - `fsmol_stereo_cliff` / `chidek_optical`: complete mirror/swap pairs covering both enantiomers & diastereomers.
    """
    if max_samples <= 0 or len(records) <= max_samples:
        return list(records)
    bm = canonical_benchmark(benchmark)

    if bm == "fsmol_zeroshot":
        by_assay: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = defaultdict(lambda: ([], []))
        for r in records:
            aid = str((r.get("metadata") or {}).get("assay_chembl_id") or "")
            if int(r.get("target_value", 0)) == 1:
                by_assay[aid][0].append(r)
            else:
                by_assay[aid][1].append(r)
        picked: List[Dict[str, Any]] = []
        aids = sorted(aid for aid, (p, n) in by_assay.items() if p and n)
        for aid in aids:
            picked.append(by_assay[aid][0][0])
            picked.append(by_assay[aid][1][0])
            if len(picked) >= max_samples:
                break
        return picked[:max_samples] if picked else list(records[:max_samples])

    if bm in ("fsmol_stereo_cliff", "chidek_optical"):
        by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in records:
            pid = str((r.get("metadata") or {}).get("pair_id") or r.get("task_id"))
            by_pair[pid].append(r)
        # Prioritize exact enantiomer pairs first, then diastereomer pairs, keeping BOTH directions together
        en_pids = sorted(
            pid for pid, grp in by_pair.items() if len(grp) == 2 and (grp[0].get("metadata") or {}).get("subset") == "enantiomer"
        )
        other_pids = sorted(pid for pid, grp in by_pair.items() if len(grp) == 2 and pid not in en_pids)
        ordered_pids = en_pids + other_pids
        picked = []
        for pid in ordered_pids:
            if len(picked) + 2 > max_samples:
                break
            picked.extend(by_pair[pid])
        return picked if picked else list(records[:max_samples])

    step = max(1, len(records) // max_samples)
    return list(records[::step][:max_samples])


@torch.no_grad()
def evaluate_generation(
    model: QuantumVisionLLM,
    benchmark: str,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    *,
    prompt_mode: str = "with_smiles",
    batch_size: int = 4,
    max_seq_len: int = 384,
    max_new_tokens: int = 24,
    max_samples: int = 64,
    seed: int = 42,
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
) -> Dict[str, float]:
    bm = canonical_benchmark(benchmark)
    if model.mode != "llm_full" or model.llm is None or model.tokenizer is None or not records:
        return {"gen_exact_acc": 0.0, "gen_mcr": 0.0, "gen_drop_zero": 0.0, "gen_n": 0.0}

    sub = _select_stratified_gen_records(bm, records, max_samples=max_samples)
    ds = QuantumMolDataset(sub, cache, prompt_mode=prompt_mode, seed=seed)
    coll = QuantumBatchCollator(mode="llm_full", tokenizer=model.tokenizer, max_seq_len=max_seq_len, include_targets_in_lm=False)
    loader = DataLoader(ds, batch_size=min(batch_size, 4), shuffle=False, num_workers=0, collate_fn=coll)

    model.eval()
    clean_ok: List[float] = []
    zero_ok: List[float] = []
    clean_parsed: List[float] = []
    zero_parsed: List[float] = []
    by_pair: Dict[str, List[Tuple[str, Optional[str]]]] = defaultdict(list)

    for batch in loader:
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            c_txts = model.generate_text(batch, max_new_tokens=max_new_tokens, perturb_mode="none", do_sample=False)
            z_txts = model.generate_text(batch, max_new_tokens=max_new_tokens, perturb_mode="zero", do_sample=False)
        y_cls_t = batch["targets"]["y_cls"]
        for i in range(len(batch["benchmarks"])):
            yc = float(y_cls_t[i].item()) if math.isfinite(float(y_cls_t[i].item())) else None
            gold = _canonical_target_answer(batch["target_texts"][i], bm, y_cls=yc)
            pc, _ = parse_generated_answer(str(c_txts[i]), bm)
            pz, _ = parse_generated_answer(str(z_txts[i]), bm)
            clean_parsed.append(1.0 if pc is not None else 0.0)
            zero_parsed.append(1.0 if pz is not None else 0.0)
            clean_ok.append(1.0 if (gold is not None and pc == gold) else 0.0)
            zero_ok.append(1.0 if (gold is not None and pz == gold) else 0.0)
            pid = batch["pair_ids"][i]
            if pid and gold is not None:
                by_pair[str(pid)].append((gold, pc))

    acc_c = float(np.mean(clean_ok)) if clean_ok else 0.0
    acc_z = float(np.mean(zero_ok)) if zero_ok else 0.0
    pr_c = float(np.mean(clean_parsed)) if clean_parsed else 0.0
    pr_z = float(np.mean(zero_parsed)) if zero_parsed else 0.0
    n_p, n_cons = 0, 0
    for grp in by_pair.values():
        if len(grp) == 2 and grp[0][0] != grp[1][0]:
            n_p += 1
            if grp[0][1] is not None and grp[1][1] is not None and grp[0][1] != grp[1][1]:
                n_cons += 1
    mcr = float(n_cons) / float(n_p) if n_p > 0 else 0.0
    return {
        "gen_exact_acc": _finite_float(acc_c),
        "gen_exact_acc_zero": _finite_float(acc_z),
        "gen_parse_rate": _finite_float(pr_c),
        "gen_parse_rate_zero": _finite_float(pr_z),
        "gen_mcr": _finite_float(mcr),
        "gen_drop_zero": _finite_float(acc_c - acc_z),
        "gen_n": float(len(clean_ok)),
    }


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    *,
    eff_dtype: Optional[str] = None,
    load_in_4bit: Optional[bool] = None,
) -> Tuple[QuantumVisionLLM, Dict[str, Any]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("model_config") or {}
    cfg = ModelConfig.from_dict(raw_cfg)
    st = ckpt.get("model_state") or {}
    # Auto-detect legacy v3 / v4 / v5 checkpoints for 100% lossless eval & distillation!
    if "head_version" not in raw_cfg:
        if "heads.cliff_llm_proj.1.weight" in st or (
            isinstance(st.get("heads.fsmol_llm_proj.2.weight"), torch.Tensor)
            and "heads.fsmol_llm_proj.6.weight" not in st
            and int(st["heads.fsmol_llm_proj.2.weight"].shape[0]) == int(cfg.d_level)
        ):
            cfg.head_version = 3
            logger.info("Auto-detected legacy v3 readout heads in %s; loading head_version=3.", checkpoint_path)
        elif (
            "heads.cliff_odd_proj.fc1.weight" in st
            and "heads.cliff_local_odd_scale" not in st
            and "heads.fsmol_assay_bow_proj.1.weight" not in st
            and "heads.fsmol_chiral_scale" not in st
        ):
            cfg.head_version = 4
            logger.info("Auto-detected legacy v4 readout heads in %s; loading head_version=4.", checkpoint_path)
        elif "heads.fsmol_bio_proj.1.weight" not in st and "heads.fsmol_chiral_scale" not in st:
            cfg.head_version = 5
            logger.info("Auto-detected legacy v5 readout heads in %s; loading head_version=5.", checkpoint_path)
    if eff_dtype is not None:
        cfg.dtype = eff_dtype
    if load_in_4bit is not None:
        cfg.load_in_4bit = bool(load_in_4bit)
    if device.type != "cuda":
        cfg.load_in_4bit = False
    model = QuantumVisionLLM(
        cfg,
        device_pref=str(device),
        preserve_requested_dtype=(eff_dtype is not None),
    )
    model.load_trainable_state_dict(ckpt["model_state"], strict=False)
    model.to(device)
    model.eval()
    return model, ckpt


def run_evaluation(
    checkpoint_path: Path,
    data_dir: Path,
    cache_dir: Optional[Path],
    out_dir: Path,
    *,
    benchmarks: Optional[Sequence[str]] = None,
    run_tag: Optional[str] = None,
    batch_size: int = 16,
    max_seq_len: int = 512,
    prompt_modes: Sequence[str] = ("with_smiles", "blind"),
    controls: Sequence[str] = ("clean", "zero", "shuffle", "assay_shuffle", "mirror"),
    split: str = "test",
    seed: int = 42,
    device_pref: str = "auto",
    load_in_4bit: Optional[bool] = None,
    eval_generation: bool = False,
    eval_gen_max_samples: int = 160,
) -> Dict[str, Any]:
    seed_everything(seed)
    ckpt_peek = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_dtype = str(ckpt_peek.get("model_config", {}).get("dtype", "bf16"))
    device, eff_dtype, dtype_amp, use_amp, _ = resolve_device_and_dtype(device_pref, saved_dtype)
    model, ckpt = load_model_from_checkpoint(checkpoint_path, device, eff_dtype=eff_dtype, load_in_4bit=load_in_4bit)
    cfg = model.cfg

    active_bms = parse_benchmark_list(benchmarks) if benchmarks else parse_benchmark_list(ckpt.get("benchmarks", ["all"]))
    tag = run_tag or f"{cfg.mode}_{cfg.arm}_{cfg.bridge}_s{ckpt.get('seed', seed)}"

    disable_bio = not bool(cfg.feature_dims.has_assay_bio)
    cache = FeatureCacheStore()
    has_pooled_on_disk = bool(cache_dir is not None and cache_dir.exists() and any(cache_dir.rglob("*_pooled*.pt")))
    cache.load_molecules_jsonl(data_dir, active_bms, skip_fsmol_coords_if_indexed=has_pooled_on_disk)
    cache.load_cache_dir(cache_dir, active_bms, arm=cfg.arm, disable_pubchemdeberta=disable_bio)

    ckpt_stat = checkpoint_path.stat()
    eval_fingerprint = {
        "checkpoint": str(checkpoint_path.resolve()),
        "ckpt_mtime_ns": int(ckpt_stat.st_mtime_ns),
        "ckpt_size": int(ckpt_stat.st_size),
        "ckpt_step": int(ckpt.get("step", ckpt.get("epochs", -1))),
        "split": str(split),
        "seed": int(seed),
        "max_seq_len": int(max_seq_len),
        "no_pubchemdeberta": bool(disable_bio),
    }

    nested_summary: Dict[str, Any] = {}
    flat_metrics: Dict[str, float] = {}
    clean_instances_only: List[Dict[str, Any]] = []
    eval_cache_dir = out_dir / "eval_cache" / tag
    eval_cache_dir.mkdir(parents=True, exist_ok=True)

    for bm in active_bms:
        records = load_task_records(data_dir, [bm], split=split)
        if not records:
            continue
        nested_summary[bm] = {}

        for pm in prompt_modes:
            nested_summary[bm][pm] = {}
            clean_inst: List[Dict[str, Any]] = []
            mirror_inst: List[Dict[str, Any]] = []

            for ctrl in controls:
                if ctrl == "assay_shuffle" and bm == "chidek_optical":
                    continue
                ctrl_cache_p = eval_cache_dir / f"{split}__{bm}__{pm}__{ctrl}.json"
                m_dict: Dict[str, float]
                inst_list: List[Dict[str, Any]]
                reused_cache = False
                if ctrl_cache_p.exists():
                    try:
                        cached_c = json.loads(ctrl_cache_p.read_text(encoding="utf-8"))
                        if cached_c.get("fingerprint") == eval_fingerprint and isinstance(cached_c.get("metrics"), dict):
                            m_dict = cached_c["metrics"]
                            inst_list = cached_c.get("instances") or []
                            reused_cache = True
                            logger.info("[%s | %s | %s] Reused verified cached control eval from %s", bm, pm, ctrl, ctrl_cache_p.name)
                    except Exception:
                        reused_cache = False
                if not reused_cache:
                    m_dict, inst_list = evaluate_benchmark_condition(
                        model,
                        bm,
                        records,
                        cache,
                        prompt_mode=pm,
                        control=ctrl,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                        seed=seed,
                        dtype_amp=dtype_amp,
                        use_amp=use_amp,
                        clean_instances_ref=(clean_inst if ctrl == "mirror" else None),
                    )
                    atomic_write_json(
                        ctrl_cache_p,
                        {
                            "fingerprint": eval_fingerprint,
                            "metrics": m_dict,
                            "instances": inst_list if ctrl in ("clean", "mirror") else [],
                        },
                    )
                nested_summary[bm][pm][ctrl] = m_dict
                if ctrl == "clean":
                    clean_inst = inst_list
                    clean_instances_only.extend(inst_list)
                elif ctrl == "mirror":
                    mirror_inst = inst_list
                for k, v in m_dict.items():
                    flat_metrics[f"{bm}_{ctrl}_{pm}_{k}"] = _finite_float(v)
                logger.info("[%s | %s | %s] %s", bm, pm, ctrl, json.dumps({k: round(v, 4) for k, v in m_dict.items()}))

            clean_m = nested_summary[bm][pm].get("clean", {})
            for ctrl in ("zero", "shuffle", "assay_shuffle"):
                if ctrl in nested_summary[bm][pm] and clean_m:
                    drops = compute_control_drops(clean_m, nested_summary[bm][pm][ctrl])
                    nested_summary[bm][pm][f"drop_{ctrl}"] = drops
                    for k, v in drops.items():
                        flat_metrics[f"{bm}_drop_{ctrl}_{pm}_{k}"] = _finite_float(v)

            if clean_inst and mirror_inst:
                msens = compute_mirror_sensitivity(clean_inst, mirror_inst)
                nested_summary[bm][pm]["mirror_sensitivity"] = msens
                for k, v in msens.items():
                    flat_metrics[f"{bm}_{pm}_{k}"] = _finite_float(v)

        if eval_generation and bm in GENERATION_EVAL_BENCHMARKS and model.mode == "llm_full":
            amp_dev = "cuda" if device.type == "cuda" else "cpu"
            for g_idx, g_pm in enumerate(prompt_modes):
                gen_m = evaluate_generation(
                    model, bm, records, cache, prompt_mode=g_pm,
                    batch_size=min(batch_size, 4), max_seq_len=max_seq_len,
                    max_samples=eval_gen_max_samples, seed=seed,
                    amp_device=amp_dev, dtype_amp=dtype_amp, use_amp=use_amp,
                )
                sec_key = "generation" if g_idx == 0 else f"generation_{g_pm}"
                nested_summary[bm][sec_key] = gen_m
                for k, v in gen_m.items():
                    flat_metrics[f"{bm}_{g_pm}_{k}"] = _finite_float(v)
                    if g_idx == 0:
                        flat_metrics[f"{bm}_{k}"] = _finite_float(v)

    gate_stats = model.bridge.gate_stats() if model.bridge is not None else {}
    for k, v in gate_stats.items():
        flat_metrics[k] = _finite_float(v)

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "metrics.json", flat_metrics)
    payload = {
        "meta": {
            "run_tag": tag,
            "checkpoint": str(checkpoint_path),
            "mode": cfg.mode,
            "arm": cfg.arm,
            "bridge": cfg.bridge,
            "stage": int(ckpt.get("stage", 1 if cfg.mode == "fast_probe" else 2)),
            "use_pareto_fusion": bool(cfg.use_pareto_fusion),
            "use_extensive_stream": bool(cfg.use_extensive_stream),
            "use_uncertainty_weighting": bool(cfg.use_uncertainty_weighting),
            "no_pubchemdeberta": bool(disable_bio),
            "seed": int(ckpt.get("seed", seed)),
            "split": split,
            "benchmarks": active_bms,
            "gate_stats": gate_stats,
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


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate QuVis-Pharm checkpoints + 3-Way Anti-Illusion Controls.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--benchmarks", nargs="+", default=None)
    p.add_argument("--run-tag", type=str, default=None)
    p.add_argument("--split", choices=("train", "val", "test"), default="test")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--prompt-modes", type=str, default="with_smiles,blind")
    p.add_argument("--controls", type=str, default="clean,zero,shuffle,assay_shuffle,mirror")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--load-in-4bit", action="store_true", default=None)
    p.add_argument("--eval-generation", action="store_true")
    p.add_argument("--eval-gen-max-samples", type=int, default=160)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    ckpt = Path(args.checkpoint)
    out_dir = Path(args.out_dir or (ckpt.parent.parent if ckpt.parent.name == "state" else ckpt.parent))
    run_evaluation(
        checkpoint_path=ckpt,
        data_dir=Path(args.data_dir),
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        out_dir=out_dir,
        benchmarks=args.benchmarks,
        run_tag=args.run_tag,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        prompt_modes=[x.strip() for x in args.prompt_modes.split(",") if x.strip()],
        controls=[x.strip() for x in args.controls.split(",") if x.strip()],
        split=args.split,
        seed=args.seed,
        device_pref=args.device,
        load_in_4bit=args.load_in_4bit,
        eval_generation=args.eval_generation,
        eval_gen_max_samples=args.eval_gen_max_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
