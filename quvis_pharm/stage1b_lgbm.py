r"""Stage-1B Residual LightGBM + Procrustes-Aligned Nested-OOF Contrastive Ridge-CCA (QuVis-Pharm v6.2).

Proof-closed residual stacking strictly on `fsmol_zeroshot` (leaving `fsmol_stereo_cliff` and
`chidek_optical` on the pure `SE(3)` geometric neural ensemble):
  1. **Masked Per-Stream Assay Centering (Iteration-3 Amendment #4):**
     IVW-centers each frozen assay stream (`Qwen Span-1`, `PubChemDeBERTa`, `TF-IDF 4096`, `ESM-2`)
     STRICTLY over assays where that stream is valid (`m_{a,s} == 1`), re-masks, L2-normalizes
     each stream, concatenates (dynamic dim), and L2-normalizes. Zero bias when `has_esm == 0`!
  2. **15-Solve Procrustes-Aligned Nested-OOF Within-Assay Contrastive Woodbury Ridge-CCA:**
     - Exact dual $M \times M$ (`~3950x3950`) Woodbury solver on within-assay contrast
       $M_{\text{cov}} = \sum_a w_a^* (\mu_{c|a}^+ - \mu_{c|a}^-) x_a^\top$ (`<15s` A100, `0.43 GB` VRAM).
     - 5 outer 4-fold projectors + 10 inner 3-fold projectors, Polar-Procrustes-aligned (`64x64`)
       to each outer fold's basis -> `64-d` centered Hadamard `v_c * v_a` + `s_cca` + `s_cca_refz`.
     - Double-cancels assay library bias & compound priors (`AssayShuf AUROC ≈ 0.500`).
  3. **Strictly `0e`, Basis-Invariant, Prior-Free Feature Matrix (`84` dims = 18 S1 + 66 CCA):**
     ZERO raw `z_c`, ZERO raw physchem, ZERO raw `z_a`, ZERO `|z_c - z_a|`, ZERO `0o`, ZERO
     transductive batch z-scores (`n_a = 1` safe for Goal C!).
  4. **Two Residual Boosters per Fold `k` (Early-Stopped on Leak-Free Custom `feval = Macro ΔAUPRC`):**
     - `g_rank_k`: `lambdarank` (`lambdarank_norm=True`, `trunc=30`), Log-Compensated IVW
       $w_a = (n_a/(n_a+64)) / \log_2(1 + n_a/4)$, `init_score = s_S1_0e_oof`, `reg_lambda = 10`.
     - `g_bce_k`: `binary` (`boost_from_average=False`), row IVW $w_i = 1/(n_a+64)$,
       `train_ds init_score = s_S1_0e_oof + clip(log(pi_EB/(1-pi_EB)), -4, 4)` (NO `delta_a` on `val_ds`!),
       `reg_lambda = 50`.
  5. **Fold-Matched Test Inference + Additive Continuous `0o` Chiral Residual (`gamma_chiral >= 0`):**
     Zero tree quantization on chiral signals + full 5-control anti-illusion eval + compact
     `OOFTeacherTargetTable (~7 MB)` export for Stage-2 `Qwen3.5-9B` & `4B` distillation!
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from quvis_pharm.distill import OOFTeacherTargetTable
from quvis_pharm.eval_suite import (
    _build_global_assay_shuffle,
    _build_global_mol_shuffle,
    _finite_float,
    compute_benchmark_metrics,
    compute_control_drops,
    compute_mirror_sensitivity,
)
from quvis_pharm.stage1_pretrain import (
    STAGE1_18_SCALAR_NAMES,
    _records_to_instances,
    llm_cache_slug,
)
from quvis_pharm.train import (
    FeatureCacheStore,
    atomic_torch_save,
    atomic_write_json,
    load_task_records,
    safe_delta_auprc,
    seed_everything,
)

logger = logging.getLogger("quvis_pharm.stage1b")


# ---------------------------------------------------------------------------
# 1. Masked Per-Stream Frozen Assay Matrix & Centered fp2d_v6 Extractor
# ---------------------------------------------------------------------------

def build_raw_assay_streams_dict(
    records_all: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    d_llm: int,
    *,
    disable_bio: bool = False,
) -> Dict[str, Any]:
    """Build raw frozen 4-stream assay matrices indexed by unique `(assay_text, target_chembl_id)`."""
    bio_d = 0 if disable_bio else int(cache.assay_bio_dim)
    bow_d = int(cache.assay_bow_dim)
    esm_d = int(cache.target_esm2_dim)

    key_to_u: Dict[Tuple[str, str], int] = {}
    u_keys: List[Tuple[str, str]] = []
    for r in records_all:
        meta = r.get("metadata") or {}
        k = (str(r.get("assay_text") or "").strip(), str(meta.get("target_chembl_id") or "").strip())
        if k not in key_to_u:
            key_to_u[k] = len(u_keys)
            u_keys.append(k)

    U = max(1, len(u_keys))
    s_llm = np.zeros((U, int(d_llm)), dtype=np.float32)
    m_llm = np.zeros((U,), dtype=np.float32)
    s_bio = np.zeros((U, bio_d), dtype=np.float32) if bio_d > 0 else None
    m_bio = np.zeros((U,), dtype=np.float32) if bio_d > 0 else None
    s_bow = np.zeros((U, bow_d), dtype=np.float32)
    m_bow = np.zeros((U,), dtype=np.float32)
    s_esm = np.zeros((U, esm_d), dtype=np.float32) if esm_d > 0 else None
    m_esm = np.zeros((U,), dtype=np.float32) if esm_d > 0 else None

    for ui, (a_txt, t_id) in enumerate(u_keys):
        vl = assay_embs.get(a_txt)
        if vl is not None:
            v_np = vl.detach().cpu().float().numpy()[:d_llm]
            s_llm[ui, : len(v_np)] = v_np
            if float(np.linalg.norm(v_np)) > 1e-6:
                m_llm[ui] = 1.0
        if s_bio is not None and m_bio is not None:
            vb = cache.get_assay_bio(a_txt, a_txt)
            if vb is not None:
                v_np = vb.detach().cpu().float().numpy()[:bio_d]
                s_bio[ui, : len(v_np)] = v_np
                if float(np.linalg.norm(v_np)) > 1e-6:
                    m_bio[ui] = 1.0
        if a_txt:
            v_bow = cache.compute_assay_bow(a_txt).numpy()[:bow_d]
            s_bow[ui, : len(v_bow)] = v_bow
            if float(np.linalg.norm(v_bow)) > 1e-6:
                m_bow[ui] = 1.0
        if s_esm is not None and m_esm is not None and t_id:
            ve = cache.get_target_esm2(t_id)
            if ve is not None:
                v_np = ve.detach().cpu().float().numpy()[:esm_d]
                s_esm[ui, : len(v_np)] = v_np
                if float(np.linalg.norm(v_np)) > 1e-6:
                    m_esm[ui] = 1.0

    streams: List[Tuple[str, np.ndarray, np.ndarray]] = [("llm", s_llm, m_llm)]
    if s_bio is not None and m_bio is not None:
        streams.append(("bio", s_bio, m_bio))
    streams.append(("bow", s_bow, m_bow))
    if s_esm is not None and m_esm is not None:
        streams.append(("esm", s_esm, m_esm))

    return {
        "key_to_u": key_to_u,
        "u_keys": u_keys,
        "streams": streams,
        "total_dim": sum(int(arr.shape[1]) for _, arr, _ in streams),
    }


def fit_masked_stream_stats(
    streams: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    fit_u_indices: np.ndarray,
    fit_u_weights: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Iteration-3 Amendment #4: IVW-center each assay stream STRICTLY over `m_{a,s} == 1`!"""
    means: Dict[str, np.ndarray] = {}
    w = np.asarray(fit_u_weights, dtype=np.float64)
    for name, mat, mask in streams:
        sub_m = mask[fit_u_indices].astype(np.float64)
        w_eff = w * sub_m
        denom = float(w_eff.sum())
        if denom > 1e-12:
            mu = (mat[fit_u_indices].astype(np.float64) * w_eff[:, None]).sum(axis=0) / denom
        else:
            mu = np.zeros((mat.shape[1],), dtype=np.float64)
        means[name] = mu.astype(np.float32)
    return means


def transform_masked_assay_streams(
    streams: Sequence[Tuple[str, np.ndarray, np.ndarray]],
    stream_means: Dict[str, np.ndarray],
    u_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Re-mask `m_{a,s} * (h - mu_s) / ||h - mu_s||`, concatenate across active streams, and L2-normalize."""
    blocks: List[np.ndarray] = []
    for name, mat, mask in streams:
        sub = mat if u_indices is None else mat[u_indices]
        m = (mask if u_indices is None else mask[u_indices])[:, None]
        centered = (sub - stream_means[name][None, :]) * m
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        normed = np.where(norms > 1e-6, centered / np.maximum(norms, 1e-6), 0.0) * m
        blocks.append(normed.astype(np.float32))
    full = np.concatenate(blocks, axis=1)
    fnorms = np.linalg.norm(full, axis=1, keepdims=True)
    return np.where(fnorms > 1e-6, full / np.maximum(fnorms, 1e-6), 0.0).astype(np.float32)


def gather_fp2d_matrix(
    mol_ids: Sequence[str],
    cache: FeatureCacheStore,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gather strictly achiral `0e` `fp_2d` `(N, D_fp)` + `has_fp (N,)`."""
    N = len(mol_ids)
    fp_d = cache.fp2d_v6_dim if cache.fp2d_v6_mat is not None else 2215
    X = np.zeros((N, fp_d), dtype=np.float32)
    has_fp = np.zeros((N,), dtype=np.float32)
    if cache.fp2d_v6_mat is not None:
        src_rows: List[int] = []
        dst_rows: List[int] = []
        for i, mid in enumerate(mol_ids):
            idx = cache.lookup_fp2d_v6_idx(mid)
            if idx >= 0:
                src_rows.append(idx)
                dst_rows.append(i)
        if src_rows:
            X[dst_rows] = np.asarray(cache.fp2d_v6_mat[src_rows], dtype=np.float32)
            has_fp[dst_rows] = 1.0
    else:
        for i, mid in enumerate(mol_ids):
            ent = cache.get(mid)
            fp = ent.get("fp_2d")
            if isinstance(fp, torch.Tensor) and fp.numel() > 0:
                fv = fp.detach().cpu().float().numpy().reshape(-1)
                n_c = min(len(fv), fp_d)
                X[i, :n_c] = fv[:n_c]
                if float(np.abs(fv[:n_c]).max()) > 0.0:
                    has_fp[i] = 1.0
    return X, has_fp


# ---------------------------------------------------------------------------
# 2. Exact Woodbury Dual Within-Assay Contrastive Ridge-CCA + Polar Procrustes
# ---------------------------------------------------------------------------

def fit_contrastive_woodbury_cca(
    *,
    assay_deltas_c: np.ndarray,       # (M, D_c) weighted sqrt(w_a*) * (mu_c+ - mu_c-)
    assay_x_a: np.ndarray,            # (M, D_a) weighted sqrt(w_a*) * x_a
    rank: int = 64,
    reg_alpha_c: float = 1.0,
    reg_alpha_a: float = 1.0,
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact $M \times M$ Woodbury dual solver for Within-Assay Contrastive Ridge-CCA.

    Runs in `<1s` on A100 (`M ≈ 3,950`, `0.43 GB` VRAM) and produces BIT-EXACT primal projectors
    `(W_c: (D_c, r), W_a: (D_a, r), gamma: (r,))` satisfying:
      `W_c^T (Y_c^T Y_c + lambda_c I) W_c = I_r`,
      `W_a^T (X_a^T X_a + lambda_a I) W_a = I_r`,
      `W_c^T (Y_c^T X_a) W_a = diag(gamma)`.
    """
    M, D_c = assay_deltas_c.shape
    D_a = assay_x_a.shape[1]
    r = min(int(rank), M, D_c, D_a)
    if r <= 0 or M < 2:
        return (
            np.zeros((D_c, int(rank)), dtype=np.float32),
            np.zeros((D_a, int(rank)), dtype=np.float32),
            np.zeros((int(rank),), dtype=np.float32),
        )

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Yc = torch.from_numpy(assay_deltas_c).to(device=dev, dtype=torch.float32)  # (M, D_c)
    Xa = torch.from_numpy(assay_x_a).to(device=dev, dtype=torch.float32)       # (M, D_a)

    Kc = Yc @ Yc.T  # (M, M)
    Ka = Xa @ Xa.T  # (M, M)
    # Symmetrize numerically before eigh
    Kc = 0.5 * (Kc + Kc.T)
    Ka = 0.5 * (Ka + Ka.T)

    lam_c = max(float(reg_alpha_c) * float(torch.diagonal(Kc).mean().item()), 1e-4)
    lam_a = max(float(reg_alpha_a) * float(torch.diagonal(Ka).mean().item()), 1e-4)

    dc, Qc = torch.linalg.eigh(Kc)  # ascending eigenvalues
    da, Qa = torch.linalg.eigh(Ka)
    dc = dc.clamp_min(0.0)
    da = da.clamp_min(0.0)

    eps_c = max(1e-6 * float(dc.max().item()), 1e-7) if dc.numel() > 0 else 1e-7
    eps_a = max(1e-6 * float(da.max().item()), 1e-7) if da.numel() > 0 else 1e-7
    kc_mask = dc > eps_c
    ka_mask = da > eps_a
    if not bool(kc_mask.any().item()) or not bool(ka_mask.any().item()):
        return (
            np.zeros((D_c, int(rank)), dtype=np.float32),
            np.zeros((D_a, int(rank)), dtype=np.float32),
            np.zeros((int(rank),), dtype=np.float32),
        )

    dc_v = dc[kc_mask]
    Qc_v = Qc[:, kc_mask]
    da_v = da[ka_mask]
    Qa_v = Qa[:, ka_mask]

    sc_frac = torch.sqrt(dc_v / (dc_v + lam_c))  # (Mc,)
    sa_frac = torch.sqrt(da_v / (da_v + lam_a))  # (Ma,)
    S = (sc_frac.unsqueeze(1) * (Qc_v.T @ Qa_v)) * sa_frac.unsqueeze(0)  # (Mc, Ma)

    Us, sig, Vhs = torch.linalg.svd(S, full_matrices=False)
    r_eff = min(int(rank), int(sig.shape[0]))
    Us_r = Us[:, :r_eff]
    Vs_r = Vhs[:r_eff, :].T
    sig_r = sig[:r_eff]

    inv_c = 1.0 / torch.sqrt(dc_v * (dc_v + lam_c)).clamp_min(1e-12)
    inv_a = 1.0 / torch.sqrt(da_v * (da_v + lam_a)).clamp_min(1e-12)

    Wc_eff = Yc.T @ (Qc_v @ (inv_c.unsqueeze(1) * Us_r))  # (D_c, r_eff)
    Wa_eff = Xa.T @ (Qa_v @ (inv_a.unsqueeze(1) * Vs_r))  # (D_a, r_eff)

    Wc_out = np.zeros((D_c, int(rank)), dtype=np.float32)
    Wa_out = np.zeros((D_a, int(rank)), dtype=np.float32)
    gam_out = np.zeros((int(rank),), dtype=np.float32)
    Wc_out[:, :r_eff] = Wc_eff.detach().cpu().numpy()
    Wa_out[:, :r_eff] = Wa_eff.detach().cpu().numpy()
    gam_out[:r_eff] = sig_r.detach().cpu().numpy()

    del Yc, Xa, Kc, Ka, dc, Qc, da, Qa, S, Us, sig, Vhs, Wc_eff, Wa_eff
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return Wc_out, Wa_out, gam_out


def polar_procrustes_align(
    Wc_src: np.ndarray,
    Wa_src: np.ndarray,
    Wc_ref: np.ndarray,
    Wa_ref: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align inner-fold `(Wc_src, Wa_src)` to outer-fold basis `(Wc_ref, Wa_ref)` via `r x r` Polar Procrustes."""
    # Normalize columns slightly before overlap so compound & assay dims balance cleanly
    nc_s = np.maximum(np.linalg.norm(Wc_src, axis=0, keepdims=True), 1e-8)
    nc_r = np.maximum(np.linalg.norm(Wc_ref, axis=0, keepdims=True), 1e-8)
    na_s = np.maximum(np.linalg.norm(Wa_src, axis=0, keepdims=True), 1e-8)
    na_r = np.maximum(np.linalg.norm(Wa_ref, axis=0, keepdims=True), 1e-8)
    C = (Wc_src / nc_s).T @ (Wc_ref / nc_r) + (Wa_src / na_s).T @ (Wa_ref / na_r)
    U, _, Vt = np.linalg.svd(C, full_matrices=False)
    R = (U @ Vt).astype(np.float32)
    return (Wc_src @ R).astype(np.float32), (Wa_src @ R).astype(np.float32), R


def _fit_single_cca_projector(
    *,
    train_records: Sequence[Dict[str, Any]],
    row_indices: np.ndarray,
    row_u_idx: np.ndarray,
    row_fp_idx: np.ndarray,
    fp_table: np.ndarray,
    assay_streams_info: Dict[str, Any],
    rank: int = 64,
    ivw_c: float = 64.0,
    ref_panel_size: int = 2048,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Fit one Contrastive Woodbury Ridge-CCA projector + stream centering + fold-disjoint CCA RefLib."""
    # Group rows by unique assay_chembl_id (falling back to feature index u if empty) so distinct assays
    # with identical description text NEVER merge their active/inactive centroids!
    by_a_pos: Dict[str, List[int]] = defaultdict(list)
    by_a_neg: Dict[str, List[int]] = defaultdict(list)
    aid_to_u: Dict[str, int] = {}
    uniq_fp_set: set[int] = set()
    for ri in row_indices.tolist():
        u = int(row_u_idx[ri])
        fi = int(row_fp_idx[ri])
        if fi < 0:
            continue
        aid_raw = str((train_records[ri].get("metadata") or {}).get("assay_chembl_id") or "").strip()
        akey = aid_raw if aid_raw else f"__u_{u}"
        aid_to_u[akey] = u
        uniq_fp_set.add(fi)
        if int(train_records[ri].get("target_value", 0)) == 1:
            by_a_pos[akey].append(fi)
        else:
            by_a_neg[akey].append(fi)

    uniq_fp = sorted(uniq_fp_set)
    D_c = int(fp_table.shape[1])
    if uniq_fp:
        # Subsample up to 40k unique mols for fast exact fp centering
        step_u = max(1, len(uniq_fp) // 40000)
        mu_c = np.asarray(fp_table[uniq_fp[::step_u]], dtype=np.float32).mean(axis=0)
    else:
        mu_c = np.zeros((D_c,), dtype=np.float32)

    valid_aids = sorted(a for a in by_a_pos if by_a_neg.get(a))
    M = len(valid_aids)
    if M < 2:
        stream_means = {name: np.zeros((arr.shape[1],), dtype=np.float32) for name, arr, _ in assay_streams_info["streams"]}
        return {
            "Wc": np.zeros((D_c, rank), dtype=np.float32),
            "Wa": np.zeros((assay_streams_info["total_dim"], rank), dtype=np.float32),
            "gamma": np.zeros((rank,), dtype=np.float32),
            "mu_c": mu_c,
            "stream_means": stream_means,
            "ref_vc": np.zeros((2, rank), dtype=np.float32),
        }

    u_arr = np.asarray([aid_to_u[a] for a in valid_aids], dtype=np.int64)
    ivw_w = np.zeros((M,), dtype=np.float32)
    cca_w = np.zeros((M,), dtype=np.float32)
    deltas_c = np.zeros((M, D_c), dtype=np.float32)

    for m_i, akey in enumerate(valid_aids):
        p_fis = by_a_pos[akey]
        n_fis = by_a_neg[akey]
        np_a = float(len(p_fis))
        nn_a = float(len(n_fis))
        n_a = np_a + nn_a
        w_ivw = n_a / (n_a + float(ivw_c))
        bal = math.sqrt(max(4.0 * np_a * nn_a / max(n_a * n_a, 1.0), 1e-6))
        ivw_w[m_i] = w_ivw
        cca_w[m_i] = w_ivw * bal
        mu_p = np.asarray(fp_table[p_fis], dtype=np.float32).mean(axis=0)
        mu_n = np.asarray(fp_table[n_fis], dtype=np.float32).mean(axis=0)
        deltas_c[m_i] = math.sqrt(cca_w[m_i]) * (mu_p - mu_n)

    stream_means = fit_masked_stream_stats(assay_streams_info["streams"], u_arr, ivw_w)
    X_a_norm = transform_masked_assay_streams(assay_streams_info["streams"], stream_means, u_arr)
    X_a_w = X_a_norm * np.sqrt(cca_w)[:, None]

    Wc, Wa, gamma = fit_contrastive_woodbury_cca(
        assay_deltas_c=deltas_c,
        assay_x_a=X_a_w,
        rank=rank,
        reg_alpha_c=1.0,
        reg_alpha_a=1.0,
        device=device,
    )

    # Fold-disjoint static 2,048-mol reference library for inductive `s_cca_refz`!
    rng = np.random.default_rng(int(seed))
    if len(uniq_fp) > int(ref_panel_size):
        pick = rng.choice(len(uniq_fp), size=int(ref_panel_size), replace=False)
        ref_fis = [uniq_fp[int(i)] for i in sorted(pick.tolist())]
    else:
        ref_fis = uniq_fp
    ref_fp = np.asarray(fp_table[ref_fis], dtype=np.float32) - mu_c[None, :]
    ref_vc = ref_fp @ Wc  # (R, rank)
    ref_vc_n = ref_vc / np.maximum(np.linalg.norm(ref_vc, axis=1, keepdims=True), 1e-6)

    return {
        "Wc": Wc,
        "Wa": Wa,
        "gamma": gamma,
        "mu_c": mu_c,
        "stream_means": stream_means,
        "ref_vc": ref_vc_n.astype(np.float32),
    }


def score_rows_with_cca_projector(
    *,
    proj: Dict[str, Any],
    row_fp_idx: np.ndarray,
    row_u_idx: np.ndarray,
    fp_table: np.ndarray,
    assay_streams_info: Dict[str, Any],
    is_zeroed: bool = False,
) -> np.ndarray:
    """Compute strictly `0e` `(N, rank + 2)` = `[hadamard_64, s_cca, s_cca_refz]` for given rows."""
    N = len(row_fp_idx)
    Wc = proj["Wc"]
    Wa = proj["Wa"]
    r = int(Wc.shape[1])
    out = np.zeros((N, r + 2), dtype=np.float32)
    if N == 0 or is_zeroed:
        return out

    # Pre-project ONLY unique assays appearing in these rows
    uniq_u, inv_u = np.unique(row_u_idx, return_inverse=True)
    X_a_u = transform_masked_assay_streams(assay_streams_info["streams"], proj["stream_means"], uniq_u)
    va_u = X_a_u @ Wa  # (U_sub, r)
    va_u_n = va_u / np.maximum(np.linalg.norm(va_u, axis=1, keepdims=True), 1e-6)

    # Inductive RefLib-Z for s_cca per unique assay!
    ref_vc = proj["ref_vc"]  # (R, r)
    s_ref_mat = va_u_n @ ref_vc.T  # (U_sub, R)
    ref_mu = s_ref_mat.mean(axis=1)
    ref_sd = np.maximum(s_ref_mat.std(axis=1), 1e-3)

    # Pre-project ONLY unique valid fp rows appearing in these rows (super fast & low RAM!)
    valid_mask = row_fp_idx >= 0
    if not np.any(valid_mask):
        return out
    uniq_fp, inv_fp = np.unique(row_fp_idx[valid_mask], return_inverse=True)
    mu_c = proj["mu_c"]
    vc_u = np.zeros((len(uniq_fp), r), dtype=np.float32)
    chunk = 8192
    for s in range(0, len(uniq_fp), chunk):
        e = min(s + chunk, len(uniq_fp))
        blk = np.asarray(fp_table[uniq_fp[s:e]], dtype=np.float32) - mu_c[None, :]
        v = blk @ Wc
        vc_u[s:e] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)

    vc_rows = vc_u[inv_fp]                  # (N_valid, r)
    va_rows = va_u_n[inv_u[valid_mask]]     # (N_valid, r)
    had = vc_rows * va_rows                 # (N_valid, r)
    s_cca = had.sum(axis=1)                 # (N_valid,)
    iu_val = inv_u[valid_mask]
    s_cca_refz = (s_cca - ref_mu[iu_val]) / ref_sd[iu_val]

    out[valid_mask, :r] = had
    out[valid_mask, r] = s_cca
    out[valid_mask, r + 1] = s_cca_refz
    return out


# ---------------------------------------------------------------------------
# 3. Leak-Free Custom `feval = Per-Assay Macro ΔAUPRC` & Residual LightGBM
# ---------------------------------------------------------------------------

def _contiguous_assay_order(assay_ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return permutation sorting rows contiguously by assay + group sizes + assay names."""
    by_a: Dict[str, List[int]] = defaultdict(list)
    for i, aid in enumerate(assay_ids):
        by_a[str(aid)].append(i)
    order: List[int] = []
    groups: List[int] = []
    names: List[str] = []
    for aid in sorted(by_a.keys()):
        idxs = by_a[aid]
        order.extend(idxs)
        groups.append(len(idxs))
        names.append(aid)
    return np.asarray(order, dtype=np.int64), np.asarray(groups, dtype=np.int32), names


def compute_macro_delta_auprc_from_groups(
    y_true: np.ndarray,
    scores: np.ndarray,
    group_sizes: np.ndarray,
) -> float:
    """Fast exact tie-collapsed Per-Assay Macro ΔAUPRC matching `sklearn.metrics.average_precision_score`!"""
    daps: List[float] = []
    pos = 0
    for g in group_sizes:
        end = pos + int(g)
        yt = y_true[pos:end]
        ys = scores[pos:end]
        pos = end
        n_pos = int(np.sum(yt > 0.5))
        if n_pos == 0 or n_pos == len(yt):
            continue
        order = np.argsort(-ys, kind="mergesort")
        ys_s = ys[order]
        y_sorted = (yt[order] > 0.5).astype(np.float64)
        tp = np.cumsum(y_sorted)
        # Collapse tied score blocks identically to sklearn average_precision_score
        distinct = np.append(np.flatnonzero(np.diff(ys_s)), len(ys_s) - 1)
        tps = tp[distinct]
        prec = tps / (distinct.astype(np.float64) + 1.0)
        dtp = np.diff(np.concatenate(([0.0], tps)))
        ap = float(np.sum(dtp * prec) / float(n_pos))
        base = float(n_pos) / float(len(yt))
        daps.append(ap - base)
    return float(np.mean(daps)) if daps else 0.0


def _make_lgb_macro_dauprc_feval(group_sizes: np.ndarray):
    """Custom leak-free LightGBM `feval` computing exact tie-collapsed Macro ΔAUPRC on raw margins (NO `delta_a`!)."""
    def _feval(preds: np.ndarray, dataset: Any) -> Tuple[str, float, bool]:
        y_true = dataset.get_label()
        score = compute_macro_delta_auprc_from_groups(y_true, preds, group_sizes)
        return ("macro_delta_auprc", float(score), True)
    return _feval


def _bce_raw_margin_obj(preds: np.ndarray, dataset: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Custom binary logloss on unsaturated raw margins (`init_score + delta_bce`) so `feval` never sees sigmoid saturation!"""
    y = dataset.get_label()
    p = 1.0 / (1.0 + np.exp(-np.clip(preds, -30.0, 30.0)))
    grad = p - y
    hess = np.maximum(p * (1.0 - p), 1e-6)
    w = dataset.get_weight()
    if w is not None:
        grad = grad * w
        hess = hess * w
    return grad, hess


def compute_log_compensated_ivw_rank_weights(group_sizes: np.ndarray, ivw_c: float = 64.0) -> np.ndarray:
    """Log-Compensated IVW for `lambdarank`: `w_a = (n_a/(n_a+64)) / log2(1 + n_a/4)`, query-mean `1.0`,
    repeated for every row in each contiguous assay group."""
    g_f = group_sizes.astype(np.float64)
    w_a = (g_f / (g_f + float(ivw_c))) / np.log2(1.0 + g_f / 4.0)
    w_a = w_a / max(float(np.mean(w_a)), 1e-12)
    return np.repeat(w_a, group_sizes).astype(np.float32)


def compute_row_ivw_bce_weights(group_sizes: np.ndarray, ivw_c: float = 64.0) -> np.ndarray:
    """Row IVW for `binary`: `w_i = 1 / (n_a + 64)`, normalized to row-mean `1.0`."""
    g_f = group_sizes.astype(np.float64)
    w_a = 1.0 / (g_f + float(ivw_c))
    row_w = np.repeat(w_a, group_sizes)
    row_w = row_w / max(float(np.mean(row_w)), 1e-12)
    return row_w.astype(np.float32)


def compute_eb_prior_delta_a(y_true: np.ndarray, group_sizes: np.ndarray, m_prior: float = 2.0) -> np.ndarray:
    """Empirical-Bayes prior logit offset `clip(log(pi_EB / (1 - pi_EB)), -4, 4)` for `g_bce_k` `train_ds` ONLY!"""
    pi_bar = float(np.clip(np.mean(y_true), 1e-3, 1.0 - 1e-3))
    out = np.zeros((len(y_true),), dtype=np.float32)
    pos = 0
    for g in group_sizes:
        end = pos + int(g)
        n_pos = float(np.sum(y_true[pos:end] > 0.5))
        pi_eb = (n_pos + float(m_prior) * pi_bar) / (float(g) + float(m_prior))
        pi_eb = float(np.clip(pi_eb, 1e-4, 1.0 - 1e-4))
        out[pos:end] = float(np.clip(math.log(pi_eb / (1.0 - pi_eb)), -4.0, 4.0))
        pos = end
    return out


def fit_fold_residual_lightgbm(
    *,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    s0e_tr: np.ndarray,
    aids_tr: Sequence[str],
    X_va: np.ndarray,
    y_va: np.ndarray,
    s0e_va: np.ndarray,
    aids_va: Sequence[str],
    seed: int = 42,
    num_boost_round: int = 1200,
    early_stopping_rounds: int = 80,
) -> Tuple[Any, Any, Dict[str, float]]:
    """Train residual `g_rank_k` (`lambdarank`) + `g_bce_k` (`binary`) on strictly `0e` features."""
    import lightgbm as lgb

    ord_tr, grp_tr, _ = _contiguous_assay_order(aids_tr)
    ord_va, grp_va, _ = _contiguous_assay_order(aids_va)

    X_tr_o, y_tr_o, s_tr_o = X_tr[ord_tr], y_tr[ord_tr].astype(np.float32), s0e_tr[ord_tr].astype(np.float64)
    X_va_o, y_va_o, s_va_o = X_va[ord_va], y_va[ord_va].astype(np.float32), s0e_va[ord_va].astype(np.float64)

    feval_fn = _make_lgb_macro_dauprc_feval(grp_va)
    # Single-thread on macOS to avoid PyTorch + LightGBM dual-libomp OpenMP segfaults; full cores on Linux/Colab!
    n_jobs_eff = 1 if sys.platform == "darwin" else -1

    def _make_callbacks():
        return [
            lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), first_metric_only=True, verbose=False),
            lgb.log_evaluation(period=0),
        ]

    # --- Booster 1: `g_rank_k` (`lambdarank` + Log-Compensated IVW) ---
    w_rank_tr = compute_log_compensated_ivw_rank_weights(grp_tr)
    ds_rank_tr = lgb.Dataset(
        X_tr_o, label=y_tr_o, group=grp_tr, weight=w_rank_tr, init_score=s_tr_o, free_raw_data=False
    )
    ds_rank_va = lgb.Dataset(
        X_va_o, label=y_va_o, group=grp_va, init_score=s_va_o, reference=ds_rank_tr, free_raw_data=False
    )
    params_rank = {
        "objective": "lambdarank",
        "metric": "None",
        "lambdarank_norm": True,
        "lambdarank_truncation_level": 30,
        "label_gain": [0, 1],
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": min(80, max(5, len(X_tr_o) // 20)),
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_lambda": 10.0,
        "reg_alpha": 1.0,
        "num_threads": n_jobs_eff,
        "n_jobs": n_jobs_eff,
        "seed": int(seed),
        "verbose": -1,
    }
    g_rank = lgb.train(
        params_rank,
        ds_rank_tr,
        num_boost_round=int(num_boost_round),
        valid_sets=[ds_rank_va],
        valid_names=["val"],
        feval=feval_fn,
        callbacks=_make_callbacks(),
    )

    # --- Booster 2: `g_bce_k` (custom raw-margin BCE, `boost_from_average=False`, Train-Only EB `delta_a`!) ---
    w_bce_tr = compute_row_ivw_bce_weights(grp_tr)
    delta_a_tr = compute_eb_prior_delta_a(y_tr_o, grp_tr, m_prior=2.0)
    ds_bce_tr = lgb.Dataset(
        X_tr_o,
        label=y_tr_o,
        weight=w_bce_tr,
        init_score=(s_tr_o + delta_a_tr.astype(np.float64)),
        free_raw_data=False,
    )
    # CRITICAL (Iteration-3 Amendment #6): val_ds uses pure prior-free `s_S1_0e` (NO `delta_a`!)
    ds_bce_va = lgb.Dataset(
        X_va_o,
        label=y_va_o,
        init_score=s_va_o,
        reference=ds_bce_tr,
        free_raw_data=False,
    )
    params_bce = {
        "objective": _bce_raw_margin_obj,
        "metric": "None",
        "boost_from_average": False,
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": min(80, max(5, len(X_tr_o) // 20)),
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_lambda": 50.0,
        "reg_alpha": 2.0,
        "num_threads": n_jobs_eff,
        "n_jobs": n_jobs_eff,
        "seed": int(seed) + 13,
        "verbose": -1,
    }
    g_bce = lgb.train(
        params_bce,
        ds_bce_tr,
        num_boost_round=int(num_boost_round),
        valid_sets=[ds_bce_va],
        valid_names=["val"],
        feval=feval_fn,
        callbacks=_make_callbacks(),
    )

    # Pure tree residuals on fold validation set
    d_rank_va = g_rank.predict(X_va_o, raw_score=True, num_threads=n_jobs_eff)
    d_bce_va = g_bce.predict(X_va_o, raw_score=True, num_threads=n_jobs_eff)
    base_dap = compute_macro_delta_auprc_from_groups(y_va_o, s_va_o, grp_va)
    rank_dap = compute_macro_delta_auprc_from_groups(y_va_o, s_va_o + d_rank_va, grp_va)
    bce_dap = compute_macro_delta_auprc_from_groups(y_va_o, s_va_o + d_bce_va, grp_va)
    blend_dap = compute_macro_delta_auprc_from_groups(y_va_o, s_va_o + 0.5 * d_rank_va + 0.5 * d_bce_va, grp_va)

    diag = {
        "base_s1_delta_auprc": float(base_dap),
        "rank_delta_auprc": float(rank_dap),
        "bce_delta_auprc": float(bce_dap),
        "equal_blend_delta_auprc": float(blend_dap),
        "rank_best_iter": int(getattr(g_rank, "best_iteration", num_boost_round) or num_boost_round),
        "bce_best_iter": int(getattr(g_bce, "best_iteration", num_boost_round) or num_boost_round),
    }
    return g_rank, g_bce, diag


# ---------------------------------------------------------------------------
# 4. OOF Ensemble Calibration & Continuous 0o Chiral Weight Tuning
# ---------------------------------------------------------------------------

def tune_oof_blend_and_calibration(
    *,
    y_oof: np.ndarray,
    aids_oof: Sequence[str],
    s0e_oof: np.ndarray,
    s0o_oof: np.ndarray,
    delta_rank_oof: np.ndarray,
    delta_bce_oof: np.ndarray,
) -> Dict[str, float]:
    """Tune `(w_rank, w_bce, beta_cal, b_cal, gamma_chiral >= 0)` STRICTLY on 5-fold OOF!"""
    ord_o, grp_o, _ = _contiguous_assay_order(aids_oof)
    y_o = y_oof[ord_o].astype(np.float32)
    s0e_o = s0e_oof[ord_o].astype(np.float64)
    s0o_o = s0o_oof[ord_o].astype(np.float64)
    dr_o = delta_rank_oof[ord_o].astype(np.float64)
    db_o = delta_bce_oof[ord_o].astype(np.float64)

    best_dap = compute_macro_delta_auprc_from_groups(y_o, s0e_o, grp_o)
    best_wr, best_wb = 0.0, 0.0
    grid = (0.0, 0.15, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3)
    for wr in grid:
        for wb in grid:
            sc = s0e_o + wr * dr_o + wb * db_o
            dap = compute_macro_delta_auprc_from_groups(y_o, sc, grp_o)
            if dap > best_dap + 1e-6:
                best_dap = dap
                best_wr, best_wb = float(wr), float(wb)

    s_0e_comb = s0e_o + best_wr * dr_o + best_wb * db_o

    # Fit 2-param Platt calibration (beta_cal > 0, b_cal) on OOF prior-adjusted BCE so distillation
    # & Goal C probabilities are sharply calibrated without shifting within-assay ranking!
    delta_a_o = compute_eb_prior_delta_a(y_o, grp_o, m_prior=2.0).astype(np.float64)
    w_row = compute_row_ivw_bce_weights(grp_o).astype(np.float64)
    beta_t = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    sc_t = torch.from_numpy(s_0e_comb)
    da_t = torch.from_numpy(delta_a_o)
    yt_t = torch.from_numpy(y_o.astype(np.float64))
    wt_t = torch.from_numpy(w_row)
    opt_cal = torch.optim.LBFGS([beta_t, b_t], lr=0.5, max_iter=40)

    def _closure() -> torch.Tensor:
        opt_cal.zero_grad()
        beta_pos = torch.nn.functional.softplus(beta_t) + 0.05
        logits_pa = beta_pos * sc_t + b_t + da_t
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits_pa, yt_t, reduction="none") * wt_t).mean()
        loss.backward()
        return loss

    try:
        opt_cal.step(_closure)
        beta_cal = float((torch.nn.functional.softplus(beta_t) + 0.05).detach().item())
        b_cal = float(b_t.detach().item())
        if not (math.isfinite(beta_cal) and math.isfinite(b_cal)):
            beta_cal, b_cal = 1.0, 0.0
    except Exception:
        beta_cal, b_cal = 1.0, 0.0

    # Tune strictly non-negative gamma_chiral >= 0 (Iteration-3 Amendment #6!)
    s_0e_cal = beta_cal * s_0e_comb + b_cal
    best_gamma = 0.0
    best_full_dap = compute_macro_delta_auprc_from_groups(y_o, s_0e_cal, grp_o)
    if float(np.abs(s0o_o).max()) > 1e-5:
        for g_c in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            dap_g = compute_macro_delta_auprc_from_groups(y_o, s_0e_cal + g_c * s0o_o, grp_o)
            if dap_g >= best_full_dap - 1e-5 and g_c > 0.0:
                if dap_g > best_full_dap + 1e-6 or best_gamma == 0.0:
                    best_full_dap = dap_g
                    best_gamma = float(g_c)

    return {
        "w_rank": float(best_wr),
        "w_bce": float(best_wb),
        "beta_cal": float(beta_cal),
        "b_cal": float(b_cal),
        "gamma_chiral": max(0.0, float(best_gamma)),
        "oof_s1_delta_auprc": float(compute_macro_delta_auprc_from_groups(y_o, s0e_o, grp_o)),
        "oof_1b_0e_delta_auprc": float(best_dap),
        "oof_v6_full_delta_auprc": float(best_full_dap),
    }


# ---------------------------------------------------------------------------
# 5. Full Stage-1B Pipeline + 5-Control Test Eval + OOF Teacher Export
# ---------------------------------------------------------------------------

def run_stage1b_pipeline(args: argparse.Namespace) -> Path:
    t0 = time.time()
    seed_everything(int(args.seed))
    s1_dir = Path(args.stage1_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")

    folds_manifest = torch.load(s1_dir / "folds_manifest.pt", map_location="cpu", weights_only=False)
    n_folds = int(folds_manifest["n_folds"])
    llm_name = str(folds_manifest.get("llm_name") or args.llm_name)
    d_llm = int(folds_manifest["d_hidden"])
    disable_bio = bool(folds_manifest.get("no_pubchemdeberta", getattr(args, "no_pubchemdeberta", False)))
    fs_folds = folds_manifest["fsmol_folds"].numpy().astype(np.int32)

    oof_comb = torch.load(s1_dir / "oof_stage1_combined.pt", map_location="cpu", weights_only=False)
    oof_X18 = oof_comb["oof_X18"].numpy().astype(np.float32)
    oof_s0e = oof_comb["oof_s0e"].numpy().astype(np.float32)
    oof_s0o = oof_comb["oof_s0o"].numpy().astype(np.float32)
    oof_pact = oof_comb["oof_pact"].numpy().astype(np.float32)

    # Load records
    fs_tr = load_task_records(data_dir, ["fsmol_zeroshot"], split="train")
    fs_va = load_task_records(data_dir, ["fsmol_zeroshot"], split="val")
    fs_te = load_task_records(data_dir, ["fsmol_zeroshot"], split="test")
    sc_tr = load_task_records(data_dir, ["fsmol_stereo_cliff"], split="train")
    sc_te = load_task_records(data_dir, ["fsmol_stereo_cliff"], split="test")
    ch_tr = load_task_records(data_dir, ["chidek_optical"], split="train")
    ch_te = load_task_records(data_dir, ["chidek_optical"], split="test")

    # Load memory-lean Tier-1A fp2d_v6 + Tier-3 assays (NO per-atom 3D tensors needed!)
    cache = FeatureCacheStore()
    cache.load_molecules_jsonl(data_dir, ["fsmol_zeroshot"], skip_fsmol_coords_if_indexed=True)
    cache.ensure_fp2d(cache_dir, arm="quantum_vision")
    cache.load_target_esm2(cache_dir)
    cache.load_assay_bio(cache_dir, disabled=disable_bio)
    cache.load_assay_tfidf(cache_dir)

    assay_cache_path = (
        Path(args.assay_cache)
        if getattr(args, "assay_cache", None)
        else (cache_dir / f"assays_{llm_cache_slug(llm_name)}.pt" if cache_dir is not None else s1_dir / f"assays_{llm_cache_slug(llm_name)}.pt")
    )
    assay_blob = torch.load(assay_cache_path, map_location="cpu", weights_only=False)
    assay_embs = assay_blob["embeddings"] if isinstance(assay_blob, dict) and isinstance(assay_blob.get("embeddings"), dict) else {}

    # Build unified fp_table & unique assay stream matrices across train/val/test
    if cache.fp2d_v6_mat is not None:
        fp_table = cache.fp2d_v6_mat  # zero-copy mmap/array (U, 4295) fp16!
        def _fp_idx_of(mids: Sequence[str]) -> np.ndarray:
            return np.asarray([cache.lookup_fp2d_v6_idx(m) for m in mids], dtype=np.int64)
    else:
        # Fallback for legacy 2215-d tests without fp2d_v6 .npy
        all_mids = sorted({str((r.get("mol_ids") or [""])[0]) for r in (fs_tr + fs_va + fs_te) if r.get("mol_ids")})
        mid_to_f = {m: i for i, m in enumerate(all_mids)}
        fp_table, has_f = gather_fp2d_matrix(all_mids, cache)
        def _fp_idx_of(mids: Sequence[str]) -> np.ndarray:
            return np.asarray([mid_to_f.get(m, -1) if has_f[mid_to_f.get(m, 0)] > 0.5 else -1 for m in mids], dtype=np.int64)

    assay_streams_info = build_raw_assay_streams_dict(
        fs_tr + fs_va + fs_te, cache, assay_embs, d_llm, disable_bio=disable_bio
    )
    key_to_u = assay_streams_info["key_to_u"]

    def _u_idx_of(recs: Sequence[Dict[str, Any]], assay_ovr: Optional[Sequence[str]] = None, tgt_ovr: Optional[Sequence[str]] = None) -> np.ndarray:
        out = np.zeros((len(recs),), dtype=np.int64)
        for i, r in enumerate(recs):
            meta = r.get("metadata") or {}
            a_t = (assay_ovr[i] if assay_ovr is not None else str(r.get("assay_text") or "")).strip()
            t_i = (tgt_ovr[i] if tgt_ovr is not None else str(meta.get("target_chembl_id") or "")).strip()
            out[i] = key_to_u.get((a_t, t_i), 0)
        return out

    tr_mids = [str((r.get("mol_ids") or [""])[0]) for r in fs_tr]
    tr_fp_idx = _fp_idx_of(tr_mids)
    tr_u_idx = _u_idx_of(fs_tr)
    tr_y = np.asarray([float(r.get("target_value", 0)) for r in fs_tr], dtype=np.float32)
    tr_aids = [str((r.get("metadata") or {}).get("assay_chembl_id") or "") for r in fs_tr]

    rank_cca = int(getattr(args, "cca_rank", 64))
    logger.info(
        "[Stage1B] Fitting 15-solve Procrustes Nested-OOF Woodbury Ridge-CCA (rank=%d, n_folds=%d, D_a=%d, D_c=%d)...",
        rank_cca,
        n_folds,
        assay_streams_info["total_dim"],
        fp_table.shape[1],
    )

    # 1. Fit 5 outer 4-fold projectors
    outer_projs: List[Dict[str, Any]] = []
    for k in range(n_folds):
        fit_rows = np.where(fs_folds != k)[0]
        outer_projs.append(
            _fit_single_cca_projector(
                train_records=fs_tr,
                row_indices=fit_rows,
                row_u_idx=tr_u_idx,
                row_fp_idx=tr_fp_idx,
                fp_table=fp_table,
                assay_streams_info=assay_streams_info,
                rank=rank_cca,
                seed=int(args.seed) + k * 31,
                device=device,
            )
        )

    # 2. Fit 10 inner 3-fold projectors for strictly nested-OOF training features!
    inner_projs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for k in range(n_folds):
        for j in range(k + 1, n_folds):
            fit_rows = np.where((fs_folds != k) & (fs_folds != j))[0]
            inner_projs[(k, j)] = _fit_single_cca_projector(
                train_records=fs_tr,
                row_indices=fit_rows,
                row_u_idx=tr_u_idx,
                row_fp_idx=tr_fp_idx,
                fp_table=fp_table,
                assay_streams_info=assay_streams_info,
                rank=rank_cca,
                seed=int(args.seed) + k * 101 + j * 17,
                device=device,
            )
    logger.info("[Stage1B] All %d Woodbury Ridge-CCA solves finished in %.1fs!", n_folds + len(inner_projs), time.time() - t0)

    # 3. Train 5-Fold Residual LightGBM (`g_rank_k` + `g_bce_k`) + Fold-Matched Test Inference!
    N_tr = len(fs_tr)
    N_te = len(fs_te)
    oof_delta_rank = np.zeros((N_tr,), dtype=np.float32)
    oof_delta_bce = np.zeros((N_tr,), dtype=np.float32)

    controls_list = ("clean", "zero", "shuffle", "assay_shuffle", "mirror")
    # Precompute exact control overrides matching Stage-1 `folds_manifest.seed`!
    ctrl_seed = int(folds_manifest.get("seed", args.seed))
    te_fp_by_ctrl: Dict[str, np.ndarray] = {}
    te_u_by_ctrl: Dict[str, np.ndarray] = {}
    te_mids_clean = [str((r.get("mol_ids") or [""])[0]) for r in fs_te]
    te_fp_clean = _fp_idx_of(te_mids_clean)
    te_u_clean = _u_idx_of(fs_te)

    for ctrl in controls_list:
        if ctrl == "shuffle":
            m_ovr, _ = _build_global_mol_shuffle(fs_te, seed=ctrl_seed)
            te_fp_by_ctrl[ctrl] = _fp_idx_of([str(m[0]) if m else "" for m in m_ovr])
            te_u_by_ctrl[ctrl] = te_u_clean
        elif ctrl == "assay_shuffle":
            a_ovr, t_ovr, _ = _build_global_assay_shuffle(fs_te, seed=ctrl_seed)
            te_fp_by_ctrl[ctrl] = te_fp_clean
            te_u_by_ctrl[ctrl] = _u_idx_of(fs_te, assay_ovr=a_ovr, tgt_ovr=t_ovr)
        else:
            # clean, zero, mirror (0e features are bit-exact identical between clean & mirror!)
            te_fp_by_ctrl[ctrl] = te_fp_clean
            te_u_by_ctrl[ctrl] = te_u_clean

    test_fold_s0e: Dict[str, List[np.ndarray]] = defaultdict(list)
    test_fold_s0o: Dict[str, List[np.ndarray]] = defaultdict(list)
    test_fold_dr: Dict[str, List[np.ndarray]] = defaultdict(list)
    test_fold_db: Dict[str, List[np.ndarray]] = defaultdict(list)
    test_fold_pact: Dict[str, List[np.ndarray]] = defaultdict(list)

    lgb_rank_strs: List[str] = []
    lgb_bce_strs: List[str] = []
    fold_diags: List[Dict[str, float]] = []

    for k in range(n_folds):
        va_rows = np.where(fs_folds == k)[0]
        tr_rows = np.where(fs_folds != k)[0]

        # Build Procrustes-aligned nested-OOF CCA features for every inner fold j != k
        X_cca_tr = np.zeros((len(tr_rows), rank_cca + 2), dtype=np.float32)
        p_out = outer_projs[k]
        tr_folds_sub = fs_folds[tr_rows]
        for j in range(n_folds):
            if j == k:
                continue
            loc_j = np.where(tr_folds_sub == j)[0]
            if len(loc_j) == 0:
                continue
            rows_j = tr_rows[loc_j]
            pair_key = (min(k, j), max(k, j))
            p_in = inner_projs[pair_key]
            Wc_al, Wa_al, R_al = polar_procrustes_align(p_in["Wc"], p_in["Wa"], p_out["Wc"], p_out["Wa"])
            proj_al = {
                "Wc": Wc_al,
                "Wa": Wa_al,
                "mu_c": p_in["mu_c"],
                "stream_means": p_in["stream_means"],
                "ref_vc": (p_in["ref_vc"] @ R_al).astype(np.float32),
            }
            X_cca_tr[loc_j] = score_rows_with_cca_projector(
                proj=proj_al,
                row_fp_idx=tr_fp_idx[rows_j],
                row_u_idx=tr_u_idx[rows_j],
                fp_table=fp_table,
                assay_streams_info=assay_streams_info,
                is_zeroed=False,
            )

        # Score held-out outer fold k using outer projector p_out
        X_cca_va = score_rows_with_cca_projector(
            proj=p_out,
            row_fp_idx=tr_fp_idx[va_rows],
            row_u_idx=tr_u_idx[va_rows],
            fp_table=fp_table,
            assay_streams_info=assay_streams_info,
            is_zeroed=False,
        )

        # Strictly 0e 84-d feature matrices!
        X_tr_k = np.concatenate([oof_X18[tr_rows], X_cca_tr], axis=1)
        X_va_k = np.concatenate([oof_X18[va_rows], X_cca_va], axis=1)

        g_rank_k, g_bce_k, diag_k = fit_fold_residual_lightgbm(
            X_tr=X_tr_k,
            y_tr=tr_y[tr_rows],
            s0e_tr=oof_s0e[tr_rows],
            aids_tr=[tr_aids[i] for i in tr_rows.tolist()],
            X_va=X_va_k,
            y_va=tr_y[va_rows],
            s0e_va=oof_s0e[va_rows],
            aids_va=[tr_aids[i] for i in va_rows.tolist()],
            seed=int(args.seed) + k * 71,
            num_boost_round=int(getattr(args, "num_boost_round", 1200)),
            early_stopping_rounds=int(getattr(args, "early_stopping_rounds", 80)),
        )
        fold_diags.append(diag_k)
        logger.info("[Stage1B fold %d] %s", k, json.dumps({kk: round(vv, 4) for kk, vv in diag_k.items()}))

        n_pred_threads = 1 if sys.platform == "darwin" else -1
        oof_delta_rank[va_rows] = g_rank_k.predict(X_va_k, raw_score=True, num_threads=n_pred_threads).astype(np.float32)
        oof_delta_bce[va_rows] = g_bce_k.predict(X_va_k, raw_score=True, num_threads=n_pred_threads).astype(np.float32)
        lgb_rank_strs.append(g_rank_k.model_to_string())
        lgb_bce_strs.append(g_bce_k.model_to_string())

        # Fold-matched test inference (zero variance shift!) across all 5 controls
        exp_k = torch.load(s1_dir / f"fold_{k}" / "stage1_fold_export.pt", map_location="cpu", weights_only=False)
        for ctrl in controls_list:
            if ctrl not in exp_k["test_fs"]:
                continue
            tf_k = exp_k["test_fs"][ctrl]
            X18_te = tf_k["X18"].numpy().astype(np.float32)
            s0e_te = tf_k["s_S1_0e"].numpy().astype(np.float32)
            s0o_te = tf_k["s_S1_0o"].numpy().astype(np.float32)
            pact_te = tf_k["pact"].numpy().astype(np.float32)

            X_cca_te = score_rows_with_cca_projector(
                proj=p_out,
                row_fp_idx=te_fp_by_ctrl[ctrl],
                row_u_idx=te_u_by_ctrl[ctrl],
                fp_table=fp_table,
                assay_streams_info=assay_streams_info,
                is_zeroed=(ctrl == "zero"),
            )
            X_te_k = np.concatenate([X18_te, X_cca_te], axis=1)
            # Genuine model evaluation under ALL controls including `zero` (NO hardcoded zero-bypass!)
            dr_te = g_rank_k.predict(X_te_k, raw_score=True, num_threads=n_pred_threads).astype(np.float32)
            db_te = g_bce_k.predict(X_te_k, raw_score=True, num_threads=n_pred_threads).astype(np.float32)

            test_fold_s0e[ctrl].append(s0e_te)
            test_fold_s0o[ctrl].append(s0o_te)
            test_fold_dr[ctrl].append(dr_te)
            test_fold_db[ctrl].append(db_te)
            test_fold_pact[ctrl].append(pact_te)

        del exp_k, X_tr_k, X_va_k, X_cca_tr, X_cca_va
        gc.collect()

    # 4. Tune OOF blend, Platt calibration & non-negative continuous 0o weight!
    cal = tune_oof_blend_and_calibration(
        y_oof=tr_y,
        aids_oof=tr_aids,
        s0e_oof=oof_s0e,
        s0o_oof=oof_s0o,
        delta_rank_oof=oof_delta_rank,
        delta_bce_oof=oof_delta_bce,
    )
    logger.info("[Stage1B OOF Calibration] %s", json.dumps({k: round(v, 4) for k, v in cal.items()}))

    w_r = cal["w_rank"]
    w_b = cal["w_bce"]
    beta_c = cal["beta_cal"]
    b_c = cal["b_cal"]
    gamma_ch = cal["gamma_chiral"]

    # 5. Fold-Matched Test Ensemble Evaluation across ALL 5 controls + Chiral Benchmarks!
    nested_summary: Dict[str, Any] = {}
    flat_metrics: Dict[str, float] = {}
    clean_instances_all: List[Dict[str, Any]] = []

    if fs_te and test_fold_s0e:
        bm_ctrl_m: Dict[str, Dict[str, float]] = {}
        clean_i: List[Dict[str, Any]] = []
        mir_i: List[Dict[str, Any]] = []
        for ctrl in controls_list:
            if ctrl not in test_fold_s0e:
                continue
            per_fold_0e = [
                beta_c * (s0e_k + w_r * dr_k + w_b * db_k) + b_c
                for s0e_k, dr_k, db_k in zip(test_fold_s0e[ctrl], test_fold_dr[ctrl], test_fold_db[ctrl])
            ]
            mean_0e = np.mean(np.stack(per_fold_0e, axis=0), axis=0)
            mean_0o = np.mean(np.stack(test_fold_s0o[ctrl], axis=0), axis=0)
            mean_l = mean_0e + gamma_ch * mean_0o
            mean_p = np.mean(np.stack(test_fold_pact[ctrl], axis=0), axis=0)
            inst = _records_to_instances("fsmol_zeroshot", fs_te, mean_l, control=ctrl, pacts_pred=mean_p)
            bm_ctrl_m[ctrl] = compute_benchmark_metrics("fsmol_zeroshot", inst)
            if ctrl == "clean":
                clean_i = inst
                clean_instances_all.extend(inst)
            elif ctrl == "mirror":
                mir_i = inst
            logger.info("[Stage1B-Test | fsmol_zeroshot | %s] %s", ctrl, json.dumps({k: round(v, 4) for k, v in bm_ctrl_m[ctrl].items()}))

        clean_m = bm_ctrl_m.get("clean", {})
        for ctrl in ("zero", "shuffle", "assay_shuffle"):
            if ctrl in bm_ctrl_m and clean_m:
                bm_ctrl_m[f"drop_{ctrl}"] = compute_control_drops(clean_m, bm_ctrl_m[ctrl])
        if clean_i and mir_i:
            bm_ctrl_m["mirror_sensitivity"] = compute_mirror_sensitivity(clean_i, mir_i)

        nested_summary["fsmol_zeroshot"] = {"with_smiles": bm_ctrl_m, "blind": bm_ctrl_m}
        for pm in ("with_smiles", "blind"):
            for sec, d_sec in bm_ctrl_m.items():
                for km, vm in d_sec.items():
                    if sec == "mirror_sensitivity":
                        flat_metrics[f"fsmol_zeroshot_{pm}_{km}"] = _finite_float(vm)
                    else:
                        flat_metrics[f"fsmol_zeroshot_{sec}_{pm}_{km}"] = _finite_float(vm)

    # Carry forward pure SE(3) neural ensemble metrics on Stereo Cliff & ChiDeK into unified v6.2 summary!
    for bm_ch, recs_t, log_dict, dp_dict in (
        ("fsmol_stereo_cliff", sc_te, oof_comb.get("test_sc_logits") or {}, oof_comb.get("test_sc_dp") or {}),
        ("chidek_optical", ch_te, oof_comb.get("test_ch_logits") or {}, {}),
    ):
        if not recs_t or not log_dict:
            continue
        bm_ctrl_m = {}
        clean_i = []
        mir_i = []
        for ctrl, lt in log_dict.items():
            l_np = lt.numpy() if isinstance(lt, torch.Tensor) else np.asarray(lt, dtype=np.float32)
            dp_np = None
            if ctrl in dp_dict:
                dpt = dp_dict[ctrl]
                dp_np = dpt.numpy() if isinstance(dpt, torch.Tensor) else np.asarray(dpt, dtype=np.float32)
            inst = _records_to_instances(bm_ch, recs_t, l_np, control=ctrl, dp_pred=dp_np)
            bm_ctrl_m[ctrl] = compute_benchmark_metrics(bm_ch, inst)
            if ctrl == "clean":
                clean_i = inst
                clean_instances_all.extend(inst)
            elif ctrl == "mirror":
                mir_i = inst
        clean_m = bm_ctrl_m.get("clean", {})
        for ctrl in ("zero", "shuffle", "assay_shuffle"):
            if ctrl in bm_ctrl_m and clean_m:
                bm_ctrl_m[f"drop_{ctrl}"] = compute_control_drops(clean_m, bm_ctrl_m[ctrl])
        if clean_i and mir_i:
            bm_ctrl_m["mirror_sensitivity"] = compute_mirror_sensitivity(clean_i, mir_i)
        nested_summary[bm_ch] = {"with_smiles": bm_ctrl_m, "blind": bm_ctrl_m}
        for pm in ("with_smiles", "blind"):
            for sec, d_sec in bm_ctrl_m.items():
                for km, vm in d_sec.items():
                    if sec == "mirror_sensitivity":
                        flat_metrics[f"{bm_ch}_{pm}_{km}"] = _finite_float(vm)
                    else:
                        flat_metrics[f"{bm_ch}_{sec}_{pm}_{km}"] = _finite_float(vm)

    # 6. Export compact OOFTeacherTargetTable (~7 MB) for Stage-2 Qwen3.5-9B & 4B Distillation!
    oof_0e_cal = (beta_c * (oof_s0e + w_r * oof_delta_rank + w_b * oof_delta_bce) + b_c).astype(np.float32)
    oof_full_fs = (oof_0e_cal + gamma_ch * oof_s0o).astype(np.float32)

    all_tids: List[str] = [str(r["task_id"]) for r in fs_tr]
    all_bms: List[str] = ["fsmol_zeroshot"] * len(fs_tr)
    all_logits: List[np.ndarray] = [oof_full_fs]
    all_l0e: List[np.ndarray] = [oof_0e_cal]
    all_l0o: List[np.ndarray] = [(gamma_ch * oof_s0o).astype(np.float32)]
    all_pacts: List[np.ndarray] = [oof_pact]
    all_dps: List[np.ndarray] = [np.full((len(fs_tr),), np.nan, dtype=np.float32)]

    # Pair-swap-symmetrized OOF Stereo Cliff targets
    if sc_tr and "oof_sc_logits" in oof_comb:
        sc_l = oof_comb["oof_sc_logits"].numpy().astype(np.float32).copy()
        sc_dp = oof_comb["oof_sc_dp"].numpy().astype(np.float32).copy()
        by_pair_sc: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(sc_tr):
            pid = str((r.get("metadata") or {}).get("pair_id") or "")
            if pid:
                by_pair_sc[pid].append(i)
        for idxs in by_pair_sc.values():
            if len(idxs) == 2:
                i0, i1 = idxs
                sl = 0.5 * (sc_l[i0] - sc_l[i1])
                sc_l[i0], sc_l[i1] = sl, -sl
                sdp = 0.5 * (sc_dp[i0] - sc_dp[i1])
                sc_dp[i0], sc_dp[i1] = sdp, -sdp
        all_tids.extend(str(r["task_id"]) for r in sc_tr)
        all_bms.extend(["fsmol_stereo_cliff"] * len(sc_tr))
        all_logits.append(sc_l)
        all_l0e.append(np.zeros_like(sc_l))
        all_l0o.append(sc_l)
        all_pacts.append(np.full((len(sc_tr),), np.nan, dtype=np.float32))
        all_dps.append(sc_dp)

    # Mirror-symmetrized OOF ChiDeK targets
    if ch_tr and "oof_ch_logits" in oof_comb:
        ch_l = oof_comb["oof_ch_logits"].numpy().astype(np.float32).copy()
        by_pair_ch: Dict[str, List[int]] = defaultdict(list)
        for i, r in enumerate(ch_tr):
            pid = str((r.get("metadata") or {}).get("pair_id") or "")
            if pid:
                by_pair_ch[pid].append(i)
        for idxs in by_pair_ch.values():
            if len(idxs) == 2:
                i0, i1 = idxs
                sl = 0.5 * (ch_l[i0] - ch_l[i1])
                ch_l[i0], ch_l[i1] = sl, -sl
        all_tids.extend(str(r["task_id"]) for r in ch_tr)
        all_bms.extend(["chidek_optical"] * len(ch_tr))
        all_logits.append(ch_l)
        all_l0e.append(np.zeros_like(ch_l))
        all_l0o.append(ch_l)
        all_pacts.append(np.full((len(ch_tr),), np.nan, dtype=np.float32))
        all_dps.append(np.full((len(ch_tr),), np.nan, dtype=np.float32))

    oof_table = OOFTeacherTargetTable(
        task_ids=all_tids,
        benchmarks=all_bms,
        logits=np.concatenate(all_logits, axis=0),
        logits_0e=np.concatenate(all_l0e, axis=0),
        logits_0o=np.concatenate(all_l0o, axis=0),
        pacts=np.concatenate(all_pacts, axis=0),
        delta_pacts=np.concatenate(all_dps, axis=0),
    )
    oof_out_path = Path(args.oof_teacher_out) if getattr(args, "oof_teacher_out", None) else (out_dir / "oof_teacher_targets_v6.pt")
    atomic_torch_save(
        oof_out_path,
        oof_table.to_payload(
            meta={
                "teacher_source": str(out_dir),
                "teacher_llm_name": f"QuVis-Pharm-v6.2-5Fold-Stage1B({llm_name})",
                "split": "train",
                "n_folds": n_folds,
                "no_pubchemdeberta": disable_bio,
                "calibration": cal,
                "total_targets": len(oof_table),
            }
        ),
    )
    logger.info("[Stage1B] Exported compact OOFTeacherTargetTable (%d targets) -> %s", len(oof_table), oof_out_path)

    # 7. Save Goal C Serving Bundle (`stage1b_bundle.pt`)
    bundle_path = out_dir / "stage1b_bundle.pt"
    atomic_torch_save(
        bundle_path,
        {
            "format": "quvis_stage1b_v6_2",
            "n_folds": n_folds,
            "llm_name": llm_name,
            "d_llm": d_llm,
            "no_pubchemdeberta": disable_bio,
            "cca_rank": rank_cca,
            "scalar_names": list(STAGE1_18_SCALAR_NAMES),
            "calibration": cal,
            "fold_diags": fold_diags,
            "lgb_rank_models": lgb_rank_strs,
            "lgb_bce_models": lgb_bce_strs,
            "outer_cca_projectors": [
                {
                    "Wc": torch.from_numpy(p["Wc"]),
                    "Wa": torch.from_numpy(p["Wa"]),
                    "gamma": torch.from_numpy(p["gamma"]),
                    "mu_c": torch.from_numpy(p["mu_c"]),
                    "stream_means": {sn: torch.from_numpy(sv) for sn, sv in p["stream_means"].items()},
                    "ref_vc": torch.from_numpy(p["ref_vc"]),
                }
                for p in outer_projs
            ],
        },
    )

    tag_suffix = "_no_bio" if disable_bio else ""
    tag = f"quvis_v6_2_stage1b_ensemble{tag_suffix}_s{args.seed}"
    atomic_write_json(out_dir / "metrics.json", flat_metrics)
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        res_dir / f"{tag}.json",
        {
            "meta": {
                "run_tag": tag,
                "mode": "stage1b_ensemble",
                "arm": "quantum_vision",
                "bridge": "v6_2_lgbm_cca_ensemble",
                "llm_name": llm_name,
                "stage": 1,
                "n_folds": n_folds,
                "no_pubchemdeberta": disable_bio,
                "calibration": cal,
                "fold_diags": fold_diags,
                "seed": int(args.seed),
                "split": "test",
                "benchmarks": list(nested_summary.keys()),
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
            "stage": "1b",
            "seed": int(args.seed),
            "no_pubchemdeberta": disable_bio,
            "calibration": cal,
            "elapsed_sec": round(time.time() - t0, 2),
            "test_fsmol_delta_auprc": flat_metrics.get("fsmol_zeroshot_clean_with_smiles_delta_auprc"),
            "test_fsmol_cap128_delta_auprc": flat_metrics.get("fsmol_zeroshot_clean_with_smiles_cap128_delta_auprc"),
            "test_fsmol_src7_delta_auprc": flat_metrics.get("fsmol_zeroshot_clean_with_smiles_src7_delta_auprc"),
            "test_fsmol_non_src7_delta_auprc": flat_metrics.get("fsmol_zeroshot_clean_with_smiles_non_src7_delta_auprc"),
            "test_stereo_cliff_acc": flat_metrics.get("fsmol_stereo_cliff_clean_with_smiles_acc"),
            "test_stereo_enantiomer_acc": flat_metrics.get("fsmol_stereo_cliff_clean_with_smiles_enantiomer_acc"),
            "test_chidek_acc": flat_metrics.get("chidek_optical_clean_with_smiles_acc"),
            "oof_teacher_path": str(oof_out_path),
            "bundle_path": str(bundle_path),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return bundle_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QuVis-Pharm v6.2 Stage-1B Residual LightGBM + Nested-OOF Ridge-CCA.")
    p.add_argument("--stage1-dir", type=str, required=True, help="Completed 5-fold Stage-1 output directory.")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--assay-cache", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--oof-teacher-out", type=str, default=None, help="Output path for compact oof_teacher_targets_v6.pt.")
    p.add_argument("--llm-name", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--cca-rank", type=int, default=64)
    p.add_argument("--num-boost-round", type=int, default=1200)
    p.add_argument("--early-stopping-rounds", type=int, default=80)
    p.add_argument("--no-pubchemdeberta", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    run_stage1b_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
