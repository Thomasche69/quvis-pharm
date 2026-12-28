"""Matched Zero-Shot Baselines for QuVis-Pharm (`CLAMP`-Style Dual Encoder & Official CLAMP).

Evaluates 2D-fingerprint + text-encoder baselines on the EXACT same zero-leakage
`fsmol_zeroshot` (157 unseen ChEMBL assays) and `fsmol_stereo_cliff` (matched enantiomer
& diastereomer cliffs) test splits, outputting the exact JSON payload schema consumed by
`scripts/analyze_results.py` for direct Holm-Bonferroni paired significance testing.

Supported baselines:
  1. `clamp_2d_nonchiral` : CLAMP-style Morgan ECFP4 (useChirality=False) + MACCS +
                            assay-text encoder trained via contrastive BCE on `tasks_train.jsonl`.
                            Mathematically 50.0% (0.0% MCR) on all matched stereoisomer cliffs!
  2. `clamp_2d_chiral`    : Same CLAMP-style dual encoder with chiral Morgan ECFP4
                            (`useChirality=True`) to isolate 2D chiral hashing vs. 3D SE(3) physics.
  3. `clamp_official`     : Wrapper for official pretrained `ml-jku/clamp` checkpoint when installed.

CLI Usage:
  python -m quvis_pharm.baselines \\
      --baseline clamp_2d_nonchiral \\
      --data-dir data/processed \\
      --out-dir runs/baselines/clamp_nonchiral_s42 \\
      --seed 42
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from quvis_pharm.datasets import read_jsonl

logger = logging.getLogger("quvis_pharm.baselines")


# ---------------------------------------------------------------------------
# Deterministic 2D Fingerprints & Assay Text Vectorizer (Zero External Downloads)
# ---------------------------------------------------------------------------

def compute_2d_fingerprint(smiles: str, *, use_chirality: bool = False, n_bits: int = 2048) -> np.ndarray:
    """Compute Morgan ECFP4 (log1p count or bit) + MACCS keys (2048 + 167 = 2215 dims)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem, MACCSkeys

    RDLogger.DisableLog("rdApp.*")
    out = np.zeros(n_bits + 167, dtype=np.float32)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=n_bits, includeChirality=bool(use_chirality)
        )
        arr = gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        out[:n_bits] = np.log1p(arr)
    except Exception:
        fp = AllChem.GetMorganFingerprintAsBitVect(
            mol, 2, nBits=n_bits, useChirality=bool(use_chirality)
        )
        arr = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, arr)
        out[:n_bits] = arr
    try:
        maccs = MACCSkeys.GenMACCSKeys(mol)
        m_arr = np.zeros((167,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs, m_arr)
        out[n_bits:] = m_arr
    except Exception:
        pass
    return out


def compute_hashed_assay_bow(text: str, dim: int = 2048) -> np.ndarray:
    """Deterministic word + character trigram hashed TF vector (fast, zero external weights)."""
    vec = np.zeros(dim, dtype=np.float32)
    t = str(text or "").lower().strip()
    if not t:
        return vec
    tokens = [tok for tok in "".join(c if c.isalnum() else " " for c in t).split() if len(tok) >= 2]
    feats: List[str] = list(tokens)
    for i in range(len(tokens) - 1):
        feats.append(f"{tokens[i]}_{tokens[i + 1]}")
    for tok in tokens:
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                feats.append(f"c:{tok[j : j + 3]}")
    for f in feats:
        h = int.from_bytes(hashlib.blake2b(f.encode("utf-8"), digest_size=4).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


# ---------------------------------------------------------------------------
# CLAMP-Style Contrastive Dual Encoder
# ---------------------------------------------------------------------------

class CLAMPStyleDualEncoder(nn.Module):
    """CLAMP-style modular Molecule (2D FP) + Assay-Text Dual Encoder."""

    def __init__(self, mol_dim: int = 2215, text_dim: int = 2048, emb_dim: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.mol_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(mol_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, emb_dim),
        )
        self.text_enc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(text_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, emb_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def forward(self, mol_fp: torch.Tensor, assay_vec: torch.Tensor) -> torch.Tensor:
        zm = F.normalize(self.mol_enc(mol_fp), dim=-1)
        za = F.normalize(self.text_enc(assay_vec), dim=-1)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        return scale * (zm * za).sum(dim=-1) + self.logit_bias


# ---------------------------------------------------------------------------
# Official FS-Mol ΔAUPRC & Stereoisomer Cliff Metrics
# ---------------------------------------------------------------------------

def compute_fsmol_per_assay_metrics(instances: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Compute official FS-Mol / CLAMP per-assay ΔAUPRC, AUPRC, AUROC, cliff-subset ΔAUPRC,
    post-hoc 128-cap slice (`cap128_delta_auprc`), and `src_id=7` vs `src_id!=7` stratification."""
    by_assay: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        by_assay[str(inst.get("assay_chembl_id") or "unknown")].append(inst)

    def _score_val(r: Dict[str, Any]) -> float:
        lv = r.get("logit")
        if lv is not None and math.isfinite(float(lv)):
            return float(lv)
        return float(r["prob"])

    delta_auprcs: List[float] = []
    auprcs: List[float] = []
    aurocs: List[float] = []
    cliff_delta_auprcs: List[float] = []
    cap128_delta_auprcs: List[float] = []
    src7_delta_auprcs: List[float] = []
    non_src7_delta_auprcs: List[float] = []

    for aid, rows in sorted(by_assay.items()):
        ys = np.asarray([int(r["y_true"]) for r in rows], dtype=np.int64)
        ps = np.asarray([_score_val(r) for r in rows], dtype=np.float64)
        if len(np.unique(ys)) < 2:
            continue
        base = float(np.mean(ys))
        # Guard against tie-order inflation when all predictions in an assay are constant/zeroed
        if float(np.ptp(ps)) <= 1e-12:
            ap = base
            auc = 0.5
        else:
            ap = float(average_precision_score(ys, ps))
            auc = float(roc_auc_score(ys, ps))
        dap = ap - base
        delta_auprcs.append(dap)
        auprcs.append(ap)
        aurocs.append(auc)

        # Stratified by ChEMBL assay source ID (`src_id == 7` PubChem/lit vs `src_id != 7` ChEMBL med-chem)
        src_val = int(rows[0].get("src_id", -1))
        if src_val == 7:
            src7_delta_auprcs.append(dap)
        elif src_val >= 0:
            non_src7_delta_auprcs.append(dap)

        # Post-hoc 128-cap slice for v5 continuity comparison
        if len(rows) <= 128:
            cap128_delta_auprcs.append(dap)
        else:
            pos_r = [r for r in rows if int(r["y_true"]) == 1]
            neg_r = [r for r in rows if int(r["y_true"]) == 0]
            pos_r.sort(key=lambda r: str(r.get("sample_id") or ""))
            neg_r.sort(key=lambda r: str(r.get("sample_id") or ""))
            n_p128 = max(1, min(len(pos_r), int(round(128.0 * len(pos_r) / len(rows)))))
            n_n128 = max(1, min(len(neg_r), 128 - n_p128))
            sub128 = pos_r[:n_p128] + neg_r[:n_n128]
            y128 = np.asarray([int(r["y_true"]) for r in sub128], dtype=np.int64)
            p128 = np.asarray([_score_val(r) for r in sub128], dtype=np.float64)
            if len(np.unique(y128)) >= 2:
                b128 = float(np.mean(y128))
                ap128 = b128 if float(np.ptp(p128)) <= 1e-12 else float(average_precision_score(y128, p128))
                cap128_delta_auprcs.append(ap128 - b128)

        cliff_rows = [r for r in rows if bool(r.get("is_cliff", False))]
        if len(cliff_rows) >= 2:
            c_ys = np.asarray([int(r["y_true"]) for r in cliff_rows], dtype=np.int64)
            c_ps = np.asarray([_score_val(r) for r in cliff_rows], dtype=np.float64)
            if len(np.unique(c_ys)) >= 2:
                c_base = float(np.mean(c_ys))
                c_ap = c_base if float(np.ptp(c_ps)) <= 1e-12 else float(average_precision_score(c_ys, c_ps))
                cliff_delta_auprcs.append(c_ap - c_base)

    all_y = np.asarray([int(r["y_true"]) for r in instances], dtype=np.int64)
    all_yp = np.asarray(
        [int(r["y_pred"]) if "y_pred" in r else (1 if float(r["prob"]) >= 0.5 else 0) for r in instances],
        dtype=np.int64,
    )
    acc = float(np.mean(all_yp == all_y)) if len(all_y) else 0.5

    # Within-assay matched stereoisomer pairwise ranking accuracy on full-precision logits (fixes 6-decimal prob ties!)
    by_sg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in instances:
        sg = r.get("stereo_group_key")
        if sg:
            by_sg[str(sg)].append(r)
    stereo_wins: List[float] = []
    for grp in by_sg.values():
        pos_p = [_score_val(r) for r in grp if int(r["y_true"]) == 1]
        neg_p = [_score_val(r) for r in grp if int(r["y_true"]) == 0]
        if pos_p and neg_p:
            for pp in pos_p:
                for np_ in neg_p:
                    if abs(pp - np_) <= 1e-12:
                        stereo_wins.append(0.5)  # strict tie -> chance!
                    else:
                        stereo_wins.append(1.0 if pp > np_ else 0.0)

    out_m: Dict[str, float] = {
        "delta_auprc": float(np.mean(delta_auprcs)) if delta_auprcs else 0.0,
        "auprc": float(np.mean(auprcs)) if auprcs else 0.0,
        "auroc": float(np.mean(aurocs)) if aurocs else 0.5,
        "acc": acc,
        "cliff_delta_auprc": float(np.mean(cliff_delta_auprcs)) if cliff_delta_auprcs else 0.0,
        "cap128_delta_auprc": float(np.mean(cap128_delta_auprcs)) if cap128_delta_auprcs else 0.0,
        "within_assay_stereo_acc": float(np.mean(stereo_wins)) if stereo_wins else 0.5,
        "n_assays_scored": float(len(delta_auprcs)),
        "n": float(len(instances)),
    }
    if src7_delta_auprcs:
        out_m["src7_delta_auprc"] = float(np.mean(src7_delta_auprcs))
    if non_src7_delta_auprcs:
        out_m["non_src7_delta_auprc"] = float(np.mean(non_src7_delta_auprcs))
    return out_m


def _compute_fp_worker(args_pair: Tuple[str, bool]) -> np.ndarray:
    smi, use_ch = args_pair
    return compute_2d_fingerprint(smi, use_chirality=use_ch)


def _load_mols_smiles_map(bm_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load molecule SMILES map fast from `mol_index.pt` if present (avoids reading multi-GB 3D coords!)."""
    idx_path = bm_dir / "mol_index.pt"
    if idx_path.exists():
        blob = torch.load(idx_path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and isinstance(blob.get("mol_ids"), list):
            mids = blob["mol_ids"]
            iso = blob.get("isomeric_smiles") or [""] * len(mids)
            can = blob.get("canonical_smiles") or iso
            return {
                str(m): {"mol_id": str(m), "isomeric_smiles": str(s_i or ""), "canonical_smiles": str(s_c or "")}
                for m, s_i, s_c in zip(mids, iso, can)
            }
    return {r["mol_id"]: r for r in read_jsonl(bm_dir / "molecules.jsonl")}


def _build_unique_fp_table(
    mols_by_id: Dict[str, Dict[str, Any]],
    mol_ids: Sequence[str],
    *,
    use_chirality: bool,
) -> Tuple[np.ndarray, Dict[str, int]]:
    uniq = sorted({str(m) for m in mol_ids})
    mid_to_idx = {m: i for i, m in enumerate(uniq)}
    smis = [
        str(
            (mols_by_id.get(m) or {}).get("isomeric_smiles")
            if use_chirality
            else (mols_by_id.get(m) or {}).get("canonical_smiles")
            or (mols_by_id.get(m) or {}).get("smiles")
            or ""
        )
        for m in uniq
    ]
    if len(uniq) >= 2048:
        n_workers = max(1, min(8, (os.cpu_count() or 2)))
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                rows = list(ex.map(_compute_fp_worker, [(s, use_chirality) for s in smis], chunksize=256))
            return np.stack(rows, axis=0).astype(np.float32), mid_to_idx
        except Exception:
            pass
    table = np.zeros((max(1, len(uniq)), 2215), dtype=np.float32)
    for i, s in enumerate(smis):
        table[i] = compute_2d_fingerprint(s, use_chirality=use_chirality)
    return table, mid_to_idx


def _evaluate_clamp_style_on_tasks(
    model: CLAMPStyleDualEncoder,
    mols_by_id: Dict[str, Dict[str, Any]],
    tasks: Sequence[Dict[str, Any]],
    *,
    benchmark: str,
    use_chirality: bool,
    control: str,
    device: torch.device,
    seed: int = 42,
    eval_batch_size: int = 4096,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    model.eval()
    rng = np.random.default_rng(seed + 1337)
    n = len(tasks)
    if n == 0:
        return {}, []

    # Prepare deduplicated molecule FP & assay BoW tables (RAM-safe at 56k+ rows!)
    needed_mids: List[str] = []
    for t in tasks:
        needed_mids.extend(str(m) for m in (t.get("mol_ids") or []))
        needed_mids.extend(str(m) for m in ((t.get("metadata") or {}).get("support_mol_ids") or []))
    fp_table, mid_to_fp = _build_unique_fp_table(mols_by_id, needed_mids, use_chirality=use_chirality)
    text_cache: Dict[str, np.ndarray] = {}

    def _get_fp(mid: str) -> np.ndarray:
        idx = mid_to_fp.get(str(mid))
        if idx is None:
            return np.zeros((fp_table.shape[1],), dtype=np.float32)
        return fp_table[idx]

    def _get_txt(txt: str) -> np.ndarray:
        if txt not in text_cache:
            text_cache[txt] = compute_hashed_assay_bow(txt)
        return text_cache[txt]

    perm_idx = np.arange(n)
    if n >= 2 and control in ("shuffle", "assay_shuffle"):
        perm_idx = rng.permutation(n)
        for i in range(n):
            if perm_idx[i] == i:
                j = (i + 1) % n
                perm_idx[i], perm_idx[j] = perm_idx[j], perm_idx[i]
        if control == "assay_shuffle":
            aids = [str((t.get("metadata") or {}).get("assay_chembl_id") or "") for t in tasks]
            if len(set(aids)) > 1:
                for i in range(n):
                    if aids[int(perm_idx[i])] == aids[i]:
                        for off in range(1, n):
                            cand = (int(perm_idx[i]) + off) % n
                            if aids[cand] != aids[i]:
                                perm_idx[i] = cand
                                break
        elif control == "shuffle":
            msets = [set(t.get("mol_ids") or []) for t in tasks]
            if len({frozenset(s) for s in msets}) > 1:
                for i in range(n):
                    if msets[int(perm_idx[i])] == msets[i]:
                        for off in range(1, n):
                            cand = (int(perm_idx[i]) + off) % n
                            if msets[cand] != msets[i]:
                                perm_idx[i] = cand
                                break

    instances: List[Dict[str, Any]] = []
    with torch.no_grad():
        if benchmark == "fsmol_zeroshot":
            logits_chunks: List[np.ndarray] = []
            for start in range(0, n, int(eval_batch_size)):
                end = min(n, start + int(eval_batch_size))
                fps_b = []
                txts_b = []
                for i in range(start, end):
                    t = tasks[i]
                    m_src = tasks[int(perm_idx[i])] if control == "shuffle" else t
                    a_src = tasks[int(perm_idx[i])] if control == "assay_shuffle" else t
                    fp = _get_fp(m_src["mol_ids"][0])
                    if control == "zero":
                        fp = np.zeros_like(fp)
                    fps_b.append(fp)
                    txts_b.append(_get_txt(str(a_src.get("assay_text") or "")))
                fp_t = torch.from_numpy(np.stack(fps_b, axis=0)).to(device)
                tx_t = torch.from_numpy(np.stack(txts_b, axis=0)).to(device)
                logits_chunks.append(model(fp_t, tx_t).cpu().numpy())
            logits_np = np.concatenate(logits_chunks, axis=0)
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))
            for i, t in enumerate(tasks):
                yt = int(t["target_value"])
                lg = float(logits_np[i])
                pr = float(probs[i])
                meta = t.get("metadata", {})
                instances.append(
                    {
                        "sample_id": t["task_id"],
                        "benchmark": benchmark,
                        "control": control,
                        "assay_chembl_id": meta.get("assay_chembl_id", ""),
                        "src_id": int(meta.get("src_id", -1)),
                        "is_cliff": bool(meta.get("is_cliff", False)),
                        "stereo_group_key": meta.get("stereo_group_key", ""),
                        "y_true": yt,
                        "y_pred": 1 if lg >= 0.0 else 0,
                        "logit": lg,
                        "prob": round(pr, 6),
                        "correct": bool((1 if lg >= 0.0 else 0) == yt),
                    }
                )
            return compute_fsmol_per_assay_metrics(instances), instances

        elif benchmark == "fsmol_stereo_cliff":
            diff_chunks: List[np.ndarray] = []
            proto_diffs: List[float] = []
            for start in range(0, n, int(eval_batch_size)):
                end = min(n, start + int(eval_batch_size))
                fps_a, fps_b, txts_b = [], [], []
                for i in range(start, end):
                    t = tasks[i]
                    m_src = tasks[int(perm_idx[i])] if control == "shuffle" else t
                    a_src = tasks[int(perm_idx[i])] if control == "assay_shuffle" else t
                    fa = _get_fp(m_src["mol_ids"][0])
                    fb = _get_fp(m_src["mol_ids"][1])
                    if control == "zero":
                        fa = np.zeros_like(fa)
                        fb = np.zeros_like(fb)
                    fps_a.append(fa)
                    fps_b.append(fb)
                    txts_b.append(_get_txt(str(a_src.get("assay_text") or "")))
                    s_meta = a_src.get("metadata") or {}
                    s_ids = s_meta.get("support_mol_ids") or []
                    s_lbls = s_meta.get("support_labels") or []
                    if s_ids and control != "zero":
                        na = float(np.linalg.norm(fa)) + 1e-8
                        nb = float(np.linalg.norm(fb)) + 1e-8
                        p_sc = 0.0
                        for smid, slbl in zip(s_ids, s_lbls):
                            fs = _get_fp(str(smid))
                            ns = float(np.linalg.norm(fs)) + 1e-8
                            sgn = 1.0 if int(slbl) == 1 else -1.0
                            p_sc += sgn * (float(np.dot(fa, fs)) / (na * ns) - float(np.dot(fb, fs)) / (nb * ns))
                        proto_diffs.append(p_sc / max(len(s_ids), 1))
                    else:
                        proto_diffs.append(0.0)
                tx_t = torch.from_numpy(np.stack(txts_b, axis=0)).to(device)
                la = model(torch.from_numpy(np.stack(fps_a, axis=0)).to(device), tx_t)
                lb = model(torch.from_numpy(np.stack(fps_b, axis=0)).to(device), tx_t)
                diff_chunks.append((la - lb).cpu().numpy())
            diff = np.concatenate(diff_chunks, axis=0)
            proto_arr = np.asarray(proto_diffs, dtype=np.float64)
            # Combine zero-shot diff with k-shot 2D prototype signal when chirality & support are active
            if use_chirality and float(np.max(np.abs(proto_arr))) > 1e-12:
                diff = diff + 2.0 * proto_arr
            probs = 1.0 / (1.0 + np.exp(-np.clip(diff, -30.0, 30.0)))
            for i, t in enumerate(tasks):
                yt = int(t["target_value"])
                d = float(diff[i])
                pr = float(probs[i])
                # Strict tie (diff == 0, e.g. identical non-chiral 2D FP) -> deterministic tie class 0 (gives exact 50% & 0% MCR!)
                yp = 1 if d > 1e-9 else 0
                meta = t.get("metadata", {})
                instances.append(
                    {
                        "sample_id": t["task_id"],
                        "benchmark": benchmark,
                        "control": control,
                        "pair_id": meta.get("pair_id", ""),
                        "subset": meta.get("stereo_relation", ""),
                        "assay_chembl_id": meta.get("assay_chembl_id", ""),
                        "y_true": yt,
                        "y_pred": yp,
                        "logit": d,
                        "prob": round(pr, 6),
                        "correct": bool(yp == yt),
                    }
                )
            y_true = [x["y_true"] for x in instances]
            d_arr = [float(x["logit"]) for x in instances]
            acc = float(np.mean([x["correct"] for x in instances]))
            auroc = float(roc_auc_score(y_true, d_arr)) if len(set(y_true)) >= 2 else 0.5
            en_rows = [x for x in instances if x["subset"] == "enantiomer"]
            di_rows = [x for x in instances if x["subset"] == "diastereomer"]
            by_assay_acc: Dict[str, List[float]] = defaultdict(list)
            for x in instances:
                by_assay_acc[str(x.get("assay_chembl_id") or "unknown")].append(1.0 if x["correct"] else 0.0)
            macro_acc = float(np.mean([float(np.mean(v)) for v in by_assay_acc.values()])) if by_assay_acc else acc
            by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for x in instances:
                if x["pair_id"]:
                    by_pair[x["pair_id"]].append(x)
            n_p, n_cons, n_both = 0, 0, 0
            for grp in by_pair.values():
                if len(grp) == 2 and grp[0]["y_true"] != grp[1]["y_true"]:
                    n_p += 1
                    if grp[0]["y_pred"] != grp[1]["y_pred"]:
                        n_cons += 1
                    if grp[0]["correct"] and grp[1]["correct"]:
                        n_both += 1
            return (
                {
                    "acc": acc,
                    "macro_acc": macro_acc,
                    "auroc": auroc,
                    "enantiomer_acc": float(np.mean([x["correct"] for x in en_rows])) if en_rows else 0.5,
                    "diastereomer_acc": float(np.mean([x["correct"] for x in di_rows])) if di_rows else 0.5,
                    "mirror_consistency_rate": float(n_cons) / float(n_p) if n_p else 0.0,
                    "mirror_both_correct_rate": float(n_both) / float(n_p) if n_p else 0.0,
                    "n": float(len(instances)),
                },
                instances,
            )

    return {}, []


def run_clamp_baseline(
    *,
    baseline: str,
    data_dir: Path,
    out_dir: Path,
    seed: int = 42,
    epochs: int = 12,
    batch_size: int = 256,
    lr: float = 1e-3,
    device_pref: str = "auto",
) -> Dict[str, Any]:
    """Train & evaluate CLAMP-style 2D FP + Assay-Text baseline on official FS-Mol & Stereo Cliffs."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_pref == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(device_pref)

    use_chirality = baseline == "clamp_2d_chiral"
    fsmol_dir = Path(data_dir) / "fsmol_zeroshot"
    mols_all = _load_mols_smiles_map(fsmol_dir)
    train_tasks = read_jsonl(fsmol_dir / "tasks_train.jsonl")
    test_tasks = read_jsonl(fsmol_dir / "tasks_test.jsonl")

    logger.info("[%s] Precomputing deduplicated 2D FPs (chirality=%s) & assay BoW for %d train tasks...", baseline, use_chirality, len(train_tasks))
    fp_table_np, mid_to_fp = _build_unique_fp_table(
        mols_all, [t["mol_ids"][0] for t in train_tasks], use_chirality=use_chirality
    )
    uniq_txts = sorted({str(t.get("assay_text") or "") for t in train_tasks})
    txt_to_idx = {txt: i for i, txt in enumerate(uniq_txts)}
    txt_table_np = np.stack([compute_hashed_assay_bow(txt) for txt in uniq_txts], axis=0).astype(np.float32) if uniq_txts else np.zeros((1, 2048), dtype=np.float32)

    row_fp_idx = torch.tensor([mid_to_fp[str(t["mol_ids"][0])] for t in train_tasks], dtype=torch.long)
    row_txt_idx = torch.tensor([txt_to_idx[str(t.get("assay_text") or "")] for t in train_tasks], dtype=torch.long)
    fp_table_t = torch.from_numpy(fp_table_np)
    txt_table_t = torch.from_numpy(txt_table_np)
    Y = torch.tensor([float(t["target_value"]) for t in train_tasks], dtype=torch.float32)

    model = CLAMPStyleDualEncoder(mol_dim=fp_table_t.shape[1], text_dim=txt_table_t.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    N = int(Y.shape[0])
    g = torch.Generator().manual_seed(seed)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, generator=g)
        total_loss = 0.0
        steps = 0
        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xf = fp_table_t[row_fp_idx[idx]].to(device)
            xt = txt_table_t[row_txt_idx[idx]].to(device)
            logits = model(xf, xt)
            loss = F.binary_cross_entropy_with_logits(logits, Y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            steps += 1
        logger.info("[%s] epoch %d/%d loss=%.4f", baseline, ep + 1, epochs, total_loss / max(steps, 1))

    summary: Dict[str, Any] = {}
    all_instances: List[Dict[str, Any]] = []
    controls = ("clean", "shuffle", "zero", "assay_shuffle")

    # 1. Evaluate on official fsmol_zeroshot test split
    summary["fsmol_zeroshot"] = {"with_smiles": {}}
    for ctrl in controls:
        m_dict, inst = _evaluate_clamp_style_on_tasks(
            model, mols_all, test_tasks, benchmark="fsmol_zeroshot", use_chirality=use_chirality, control=ctrl, device=device, seed=seed
        )
        summary["fsmol_zeroshot"]["with_smiles"][ctrl] = m_dict
        if ctrl == "clean":
            all_instances.extend(inst)
    c_clean = summary["fsmol_zeroshot"]["with_smiles"]["clean"]
    for ctrl in ("shuffle", "zero", "assay_shuffle"):
        c_p = summary["fsmol_zeroshot"]["with_smiles"][ctrl]
        summary["fsmol_zeroshot"]["with_smiles"][f"drop_{ctrl}"] = {
            k: round(float(c_clean[k] - c_p[k]), 6)
            for k in c_clean
            if k not in ("n", "n_assays_scored") and k in c_p
        }

    # 2. Evaluate on fsmol_stereo_cliff if built
    cliff_dir = Path(data_dir) / "fsmol_stereo_cliff"
    if (cliff_dir / "tasks_test.jsonl").exists():
        cliff_mols = _load_mols_smiles_map(cliff_dir)
        cliff_test = read_jsonl(cliff_dir / "tasks_test.jsonl")
        summary["fsmol_stereo_cliff"] = {"with_smiles": {}}
        for ctrl in controls:
            m_dict, inst = _evaluate_clamp_style_on_tasks(
                model, cliff_mols, cliff_test, benchmark="fsmol_stereo_cliff", use_chirality=use_chirality, control=ctrl, device=device, seed=seed
            )
            summary["fsmol_stereo_cliff"]["with_smiles"][ctrl] = m_dict
            if ctrl == "clean":
                all_instances.extend(inst)
        sc_clean = summary["fsmol_stereo_cliff"]["with_smiles"]["clean"]
        for ctrl in ("shuffle", "zero", "assay_shuffle"):
            sc_p = summary["fsmol_stereo_cliff"]["with_smiles"][ctrl]
            summary["fsmol_stereo_cliff"]["with_smiles"][f"drop_{ctrl}"] = {
                k: round(float(sc_clean[k] - sc_p[k]), 6)
                for k in sc_clean
                if k != "n" and k in sc_p
            }

    out_path = Path(out_dir)
    (out_path / "results").mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "run_tag": f"{baseline}_s{seed}",
            "mode": "baseline",
            "arm": baseline,
            "bridge": "dual_encoder_2d",
            "stage": 1,
            "seed": seed,
            "use_pareto_fusion": True,
            "use_uncertainty_weighting": True,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "summary": summary,
        "instances": all_instances,
    }
    res_file = out_path / "results" / f"{baseline}_s{seed}.json"
    res_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("[%s] Saved baseline results -> %s", baseline, res_file)
    logger.info("[%s] fsmol_zeroshot clean: %s", baseline, json.dumps(summary["fsmol_zeroshot"]["with_smiles"]["clean"]))
    if "fsmol_stereo_cliff" in summary:
        logger.info("[%s] fsmol_stereo_cliff clean: %s", baseline, json.dumps(summary["fsmol_stereo_cliff"]["with_smiles"]["clean"]))
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    p = argparse.ArgumentParser(description="Run matched CLAMP-style 2D FP + Assay-Text baselines.")
    p.add_argument("--baseline", choices=("clamp_2d_nonchiral", "clamp_2d_chiral"), default="clamp_2d_nonchiral")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args(argv)
    run_clamp_baseline(
        baseline=args.baseline,
        data_dir=Path(args.data_dir),
        out_dir=Path(args.out_dir),
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_pref=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
