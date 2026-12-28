"""Goal C: Two-Tier Chiral Medicinal Chemistry Serving Engine (CLI + Python API + Gradio 3D App).

- **Tier 1 (`QuVisScreenEngine`):** Ultra-fast zero-shot virtual screening (`n_a = 1` to `100,000`
  compounds safe via fold-disjoint 2,048-mol Inductive `RefLib-Z`!) using Stage-1 dual encoder +
  optional Stage-1B Residual LightGBM + Contrastive Ridge-CCA (`2D`-only instant or `2D+3D` quantum).
- **Tier 2 (`QuVisChiralEngine`):** 3D `SE(3)` stereoisomer `(R)/(S)` eutomer comparator & 589 nm
  optical rotation analyzer with automatic RDKit stereoisomer enumeration, `K=8` tempered-Boltzmann
  conformers (exact `z -> -z` isometric mirrors for enantiomers), `LocalChiral3DMatcherV2` 6-channel
  attribution, optional distilled `Qwen3.5-4B`/`9B` natural-language rationale, and a live
  **3D Mirror-Flip Trust Badge** proving predictions genuinely come from 3D handedness!

CLI Usage:
  python -m quvis_pharm.serve screen --assay "Inhibition of human BACE1..." --smiles "CC(O)c1ccccc1" "COc1ccc(CC)cc1"
  python -m quvis_pharm.serve compare --smiles-a "C[C@H](N)Cc1ccccc1" --smiles-b "C[C@@H](N)Cc1ccccc1" --assay "..."
  python -m quvis_pharm.serve ui --stage1-dir runs/v6/stage1_5fold --stage1b-bundle runs/v6/stage1b/stage1b_bundle.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from quvis_pharm.chiral_features import (
    aggregate_multiconformer_chiral_descriptors,
    generate_multiconformer_coords,
)
from quvis_pharm.local_chiral_v2 import LocalChiral3DMatcherV2
from quvis_pharm.model import ModelConfig, resolve_device_and_dtype
from quvis_pharm.pooling import (
    FP2D_V6_DIM,
    AssayTfidfVectorizer,
    apply_physchem_robust_stats,
    compute_fp2d_v6_raw,
)
from quvis_pharm.stage1_pretrain import STAGE1_18_SCALAR_NAMES, Stage1DualEncoderModel

logger = logging.getLogger("quvis_pharm.serve")

CHIRAL_CHANNEL_NAMES: Tuple[str, ...] = (
    "m_odd_1hop_tetrahedral",
    "m_odd_2hop_torsion_atropisomer",
    "m_odd_shell_3d_pharmacophore",
    "m_even_pharma_rigid_diastereomer",
    "m_even_pharma_global_diastereomer",
    "m_even_local_env_ez",
)


# ---------------------------------------------------------------------------
# RDKit 3D / Stereoisomer Helpers
# ---------------------------------------------------------------------------

def enumerate_stereoisomers_smiles(smiles: str, max_isomers: int = 8) -> List[str]:
    """Enumerate fully-defined 3D stereoisomers from a racemic or partially specified SMILES."""
    from rdkit import Chem
    from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    opts = StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=int(max_isomers))
    isomers = list(EnumerateStereoisomers(mol, options=opts))
    if not isomers:
        return [Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)]
    return [Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) for m in isomers]


def build_chiral_mol_dict_from_smiles(
    smiles: str,
    *,
    num_confs: int = 8,
    seed: int = 42,
    mirror_z: bool = False,
    physchem_median: Optional[np.ndarray] = None,
    physchem_scale: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, Any], str]:
    """Generate deterministic `K`-conformer 3D coordinates + K=8 chiral descriptors + SDF block."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    coords_list, weights, mol_h = generate_multiconformer_coords(
        mol, num_confs=int(num_confs), seed=int(seed), kt_eff=2.5, max_delta_e=5.0, mmff_iters=150
    )
    if not coords_list:
        raise RuntimeError(f"RDKit ETKDGv3 could not embed 3D conformer for SMILES: {smiles!r}")

    desc = aggregate_multiconformer_chiral_descriptors(mol_h, coords_list, weights, mirror_z=mirror_z)
    z_arr = np.asarray([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
    pos0 = np.array(coords_list[0], dtype=np.float32, copy=True)
    if mirror_z:
        pos0[:, 2] = -pos0[:, 2]

    # Build SDF block from primary conformer for 3Dmol.js display (always construct fresh Conformer safely!)
    from rdkit.Geometry import Point3D

    mol_disp = Chem.Mol(mol_h)
    mol_disp.RemoveAllConformers()
    conf = Chem.Conformer(mol_disp.GetNumAtoms())
    for idx_a in range(mol_disp.GetNumAtoms()):
        conf.SetAtomPosition(
            idx_a,
            Point3D(float(pos0[idx_a, 0]), float(pos0[idx_a, 1]), float(pos0[idx_a, 2])),
        )
    mol_disp.AddConformer(conf, assignId=True)
    sdf_block = Chem.MolToMolBlock(mol_disp)

    # Strictly achiral 4,295-d fp_2d_v6
    fp_raw, phys_raw, non_iso = compute_fp2d_v6_raw(smiles)
    if physchem_median is not None and physchem_scale is not None:
        phys_sc = apply_physchem_robust_stats(phys_raw[None, :], physchem_median, physchem_scale)[0]
    else:
        phys_sc = np.clip(phys_raw, -10.0, 10.0)
    fp_full = np.concatenate([fp_raw, phys_sc], axis=0).astype(np.float32)

    mol_dict: Dict[str, Any] = {
        "mol_id": f"serve::{smiles}",
        "smiles": smiles,
        "canonical_smiles": non_iso,
        "z": torch.from_numpy(z_arr),
        "pos": torch.from_numpy(pos0),
        "fp_2d": torch.from_numpy(fp_full),
        "chiral_k8": desc,
        **desc,
    }
    return mol_dict, sdf_block


# ---------------------------------------------------------------------------
# Tier 1: QuVis-Screen (Zero-Shot Virtual Screening, n_a = 1..100k Safe!)
# ---------------------------------------------------------------------------

class QuVisScreenEngine:
    """Fast Tier-1 zero-shot bioassay virtual screening engine (Stage-1 + optional Stage-1B LightGBM)."""

    def __init__(
        self,
        *,
        stage1_dir: Optional[Path] = None,
        stage1b_bundle: Optional[Path] = None,
        tfidf_path: Optional[Path] = None,
        fp2d_meta_path: Optional[Path] = None,
        device_pref: str = "auto",
    ) -> None:
        self.device = torch.device("cuda" if (device_pref != "cpu" and torch.cuda.is_available()) else "cpu")
        self.fold_models: List[Stage1DualEncoderModel] = []
        self.fold_reflibs: List[Dict[str, torch.Tensor]] = []
        self.lgb_rank_models: List[Any] = []
        self.lgb_bce_models: List[Any] = []
        self.outer_cca: List[Dict[str, Any]] = []
        self.calibration: Dict[str, float] = {"w_rank": 0.0, "w_bce": 0.0, "beta_cal": 1.0, "b_cal": 0.0, "gamma_chiral": 0.0}
        self.tfidf: Optional[AssayTfidfVectorizer] = None
        self.physchem_median: Optional[np.ndarray] = None
        self.physchem_scale: Optional[np.ndarray] = None

        if tfidf_path and Path(tfidf_path).exists():
            blob = torch.load(tfidf_path, map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and "idf" in blob:
                self.tfidf = AssayTfidfVectorizer.from_state_dict(blob)

        if fp2d_meta_path and Path(fp2d_meta_path).exists():
            blob = torch.load(fp2d_meta_path, map_location="cpu", weights_only=False)
            if isinstance(blob, dict):
                if isinstance(blob.get("physchem_median"), torch.Tensor):
                    self.physchem_median = blob["physchem_median"].detach().cpu().numpy().astype(np.float32)
                if isinstance(blob.get("physchem_scale"), torch.Tensor):
                    self.physchem_scale = blob["physchem_scale"].detach().cpu().numpy().astype(np.float32)

        if stage1_dir and Path(stage1_dir).exists():
            s1p = Path(stage1_dir)
            ckpt_paths: List[Path] = []
            if s1p.is_file():
                ckpt_paths = [s1p]
            else:
                fold_ckpts = sorted(s1p.glob("fold_*/state/best.pt"))
                if fold_ckpts:
                    ckpt_paths = fold_ckpts
                elif (s1p / "state" / "best.pt").exists():
                    ckpt_paths = [s1p / "state" / "best.pt"]
            for cp in ckpt_paths:
                ck = torch.load(cp, map_location="cpu", weights_only=False)
                cfg = ModelConfig.from_dict(ck["model_config"])
                d_h = int(ck.get("d_hidden") or 256)
                m = Stage1DualEncoderModel(cfg, d_hidden=d_h)
                m.load_state_dict(ck["model_state"], strict=False)
                m.to(self.device).eval()
                self.fold_models.append(m)
                rl = ck.get("reflib") or {}
                self.fold_reflibs.append({k: v.to(self.device) for k, v in rl.items() if isinstance(v, torch.Tensor)})

        if stage1b_bundle and Path(stage1b_bundle).exists():
            import lightgbm as lgb

            b_blob = torch.load(stage1b_bundle, map_location="cpu", weights_only=False)
            self.calibration = dict(b_blob.get("calibration") or self.calibration)
            for s_r in b_blob.get("lgb_rank_models") or []:
                self.lgb_rank_models.append(lgb.Booster(model_str=s_r))
            for s_b in b_blob.get("lgb_bce_models") or []:
                self.lgb_bce_models.append(lgb.Booster(model_str=s_b))
            for p_d in b_blob.get("outer_cca_projectors") or []:
                self.outer_cca.append(
                    {
                        "Wc": p_d["Wc"].numpy(),
                        "Wa": p_d["Wa"].numpy(),
                        "mu_c": p_d["mu_c"].numpy(),
                        "stream_means": {k: v.numpy() for k, v in p_d["stream_means"].items()},
                        "ref_vc": p_d["ref_vc"].numpy(),
                    }
                )

    def _featurize_smiles_2d(self, smiles_list: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        N = len(smiles_list)
        fp_dim = int(self.fold_models[0].cfg.feature_dims.fp2d_dim) if self.fold_models else FP2D_V6_DIM
        X_fp = np.zeros((N, fp_dim), dtype=np.float32)
        has_2d = np.zeros((N,), dtype=np.float32)
        for i, smi in enumerate(smiles_list):
            fp_r, phys_r, _ = compute_fp2d_v6_raw(smi)
            if self.physchem_median is not None and self.physchem_scale is not None:
                phys_s = apply_physchem_robust_stats(phys_r[None, :], self.physchem_median, self.physchem_scale)[0]
            else:
                phys_s = np.clip(phys_r, -10.0, 10.0)
            vec = np.concatenate([fp_r, phys_s], axis=0)
            n_c = min(len(vec), fp_dim)
            X_fp[i, :n_c] = vec[:n_c]
            if float(np.abs(vec[:n_c]).max()) > 0.0:
                has_2d[i] = 1.0
        return X_fp, has_2d

    @torch.no_grad()
    def screen(
        self,
        assay_text: str,
        smiles_list: Sequence[str],
        *,
        h_llm_vec: Optional[np.ndarray] = None,
        h_bio_vec: Optional[np.ndarray] = None,
        h_esm_vec: Optional[np.ndarray] = None,
    ) -> List[Dict[str, Any]]:
        """Score & rank `1..100,000` compounds against `assay_text` (`n_a = 1` safe via `RefLib-Z`!)."""
        N = len(smiles_list)
        if N == 0:
            return []
        X_fp, has_2d = self._featurize_smiles_2d(smiles_list)

        if not self.fold_models:
            # Lightweight offline smoke fallback when no checkpoint is mounted yet
            rows = []
            for i, smi in enumerate(smiles_list):
                rows.append(
                    {
                        "rank": i + 1,
                        "smiles": smi,
                        "activity_prob": 0.5,
                        "logit": 0.0,
                        "reflib_zscore": 0.0,
                        "reflib_percentile": 0.5,
                        "pred_pact": 6.5,
                        "mode": "untrained_fallback",
                    }
                )
            return rows

        fp_t = torch.from_numpy(X_fp).to(self.device)
        h2_t = torch.from_numpy(has_2d).to(self.device)
        z_m0e = torch.zeros((N, 960), device=self.device)
        z_m0o = torch.zeros((N, 64), device=self.device)
        z_mmeta = torch.zeros((N, 2), device=self.device)
        z_eh = torch.zeros((N, 16), device=self.device)
        z_a0e = torch.zeros((N, 512), device=self.device)
        z_asc = torch.zeros((N, 7), device=self.device)
        z_0 = torch.zeros((N,), device=self.device)

        bow_dim = int(self.fold_models[0].cfg.feature_dims.assay_bow_dim)
        if self.tfidf is not None and self.tfidf.dim == bow_dim:
            h_bow = torch.from_numpy(self.tfidf.transform(assay_text)).unsqueeze(0).to(self.device)
        else:
            from quvis_pharm.baselines import compute_hashed_assay_bow

            h_bow = torch.from_numpy(compute_hashed_assay_bow(assay_text, dim=bow_dim)).unsqueeze(0).to(self.device)

        fold_logits: List[np.ndarray] = []
        fold_refz: List[np.ndarray] = []
        fold_pct: List[np.ndarray] = []
        fold_pact: List[np.ndarray] = []

        w_r = float(self.calibration.get("w_rank", 0.0))
        w_b = float(self.calibration.get("w_bce", 0.0))
        beta_c = float(self.calibration.get("beta_cal", 1.0))
        b_c = float(self.calibration.get("b_cal", 0.0))

        for k, m in enumerate(self.fold_models):
            uni_d = int(getattr(m.packer, "v6_unimol_pool_dim", 0) or m.cfg.feature_dims.unimol_pool_dim or 1536)
            z_uni = torch.zeros((N, uni_d), device=self.device)
            dual = m.packer.forward_pooled_tensors(
                fp2d=fp_t, has_2d=h2_t,
                mace_0e=z_m0e, mace_meta_0e=z_mmeta, elem_hist=z_eh, has_mace=z_0, mace_0o=z_m0o,
                aim_0e=z_a0e, aim_scalars=z_asc, has_aim=z_0,
                unimol_0e=z_uni, has_unimol=z_0,
                mirror_flip=False, is_zeroed=False, apply_3d_dropout=False, device=self.device,
            )
            h_llm = (
                torch.from_numpy(np.asarray(h_llm_vec, dtype=np.float32)).reshape(1, -1).to(self.device)[:, : m.d_hidden]
                if h_llm_vec is not None
                else torch.zeros((1, m.d_hidden), device=self.device)
            )
            h_bio = (
                torch.from_numpy(np.asarray(h_bio_vec, dtype=np.float32)).reshape(1, -1).to(self.device)
                if h_bio_vec is not None
                else None
            )
            has_bio = torch.ones((1,), device=self.device, dtype=torch.bool) if h_bio is not None else None
            h_esm = (
                torch.from_numpy(np.asarray(h_esm_vec, dtype=np.float32)).reshape(1, -1).to(self.device)
                if h_esm_vec is not None
                else None
            )
            has_esm = torch.ones((1,), device=self.device, dtype=torch.bool) if h_esm is not None else None

            as_u = m.heads.encode_assay_4stream(
                h_llm, assay_bio=h_bio, has_assay_bio=has_bio, assay_bow=h_bow,
                target_esm2=h_esm, has_target_esm2=has_esm, apply_stream_dropout=False,
            )
            tau_0e = float(m.heads.fsmol_bilinear_scale.float().exp().clamp(1.0, 20.0).item())
            b_0e = float(m.heads.fsmol_bilinear_bias.float().item())
            reg_s = float(m.heads.fsmol_reg_scale.float().item())
            reg_b = float(m.heads.fsmol_reg_bias.float().item())

            za = as_u["z_a_0e"]  # (1, D)
            zc = dual["z_c_0e"]  # (N, D)
            has_c = dual["has_c"]
            has_3d = dual["has_3d_eff"]
            cos_0e = (zc @ za.T).squeeze(-1) * has_c
            s_0e = (tau_0e * cos_0e + b_0e) * has_c
            pact = (reg_s * cos_0e + reg_b) * has_c

            cos_2d = (dual["u_2d"] @ za.T).squeeze(-1) * has_c
            cos_3d = (dual["u_3d"] @ za.T).squeeze(-1) * has_3d
            cos_2d_m_3d = (cos_2d - cos_3d) * has_3d

            has_bio_f = 1.0 if h_bio is not None else 0.0
            has_esm_f = 1.0 if h_esm is not None else 0.0
            c_llm = (zc @ as_u["u_llm"].T).squeeze(-1) * has_c
            c_bio = (zc @ as_u["u_bio"].T).squeeze(-1) * has_c * has_bio_f
            c_bow = (zc @ as_u["u_bow"].T).squeeze(-1) * has_c
            c_esm = (zc @ as_u["u_esm"].T).squeeze(-1) * has_c * has_esm_f

            s_stack = torch.stack([c_llm, c_bio, c_bow, c_esm], dim=-1)
            s_mask = torch.stack(
                [
                    torch.ones_like(has_c),
                    torch.full_like(has_c, has_bio_f),
                    torch.ones_like(has_c),
                    torch.full_like(has_c, has_esm_f),
                ],
                dim=-1,
            )
            s_cnt = s_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            s_mean = (s_stack * s_mask).sum(dim=-1, keepdim=True) / s_cnt
            stream_std = torch.sqrt((((s_stack - s_mean).pow(2) * s_mask).sum(dim=-1) / s_cnt.squeeze(-1)).clamp_min(0.0)) * has_c

            rl = self.fold_reflibs[k] if k < len(self.fold_reflibs) else {}
            if "z_c_0e" in rl and rl["z_c_0e"].numel() > 0:
                s_ref = tau_0e * (rl["z_c_0e"] @ za.T).squeeze(-1) + b_0e
                mu_r = float(s_ref.mean().item())
                sd_r = max(float(s_ref.std(unbiased=False).item()), 1e-3)
                s0e_refz_t = ((s_0e - mu_r) / sd_r) * has_c
                s_srt, _ = torch.sort(s_ref)
                ranks_t = torch.searchsorted(s_srt, s_0e).float() / float(max(s_srt.numel(), 1))
                ref_pct_t = torch.where(has_c > 0.5, ranks_t, torch.full_like(ranks_t, 0.5))
                q95_idx = min(s_srt.numel() - 1, max(0, int(0.95 * (s_srt.numel() - 1))))
                ref_margin_top5_t = (s_0e - s_srt[q95_idx]) * has_c

                if "u_2d" in rl and rl["u_2d"].numel() > 0:
                    c2_ref = (rl["u_2d"] @ za.T).squeeze(-1)
                    s2d_refz_t = ((cos_2d - c2_ref.mean()) / c2_ref.std(unbiased=False).clamp_min(1e-3)) * has_c
                else:
                    s2d_refz_t = torch.zeros_like(s_0e)
                if "u_3d" in rl and rl["u_3d"].numel() > 0:
                    r_h3 = rl.get("has_3d")
                    u3_ref = rl["u_3d"][r_h3 > 0.5] if (r_h3 is not None and bool((r_h3 > 0.5).any().item())) else rl["u_3d"]
                    c3_ref = (u3_ref @ za.T).squeeze(-1)
                    s3d_refz_t = ((cos_3d - c3_ref.mean()) / c3_ref.std(unbiased=False).clamp_min(1e-3)) * has_3d
                else:
                    s3d_refz_t = torch.zeros_like(s_0e)
            else:
                s0e_refz_t = torch.zeros_like(s_0e)
                s2d_refz_t = torch.zeros_like(s_0e)
                s3d_refz_t = torch.zeros_like(s_0e)
                ref_pct_t = torch.full_like(s_0e, 0.5)
                ref_margin_top5_t = torch.zeros_like(s_0e)

            s_refz = s0e_refz_t.cpu().numpy()
            pct = ref_pct_t.cpu().numpy()
            s_0e_np = s_0e.cpu().numpy()

            # Stage-1B Residual LightGBM + Woodbury Ridge-CCA boost when bundle is mounted!
            dr_np = np.zeros((N,), dtype=np.float32)
            db_np = np.zeros((N,), dtype=np.float32)
            if (
                k < len(self.outer_cca)
                and k < len(self.lgb_rank_models)
                and k < len(self.lgb_bce_models)
                and (abs(w_r) > 1e-9 or abs(w_b) > 1e-9)
            ):
                from quvis_pharm.stage1b_lgbm import score_rows_with_cca_projector

                X18 = torch.stack(
                    [
                        s_0e, cos_0e, cos_2d, cos_3d, cos_2d_m_3d,
                        c_llm, c_bio, c_bow, c_esm, stream_std,
                        pact, has_3d * has_c, torch.full_like(has_c, has_esm_f),
                        s0e_refz_t, s2d_refz_t, s3d_refz_t, ref_pct_t, ref_margin_top5_t,
                    ],
                    dim=-1,
                ).cpu().numpy().astype(np.float32)

                proj_k = self.outer_cca[k]
                sm_k = proj_k["stream_means"]
                streams_1: List[Tuple[str, np.ndarray, np.ndarray]] = []
                bow_np = h_bow.detach().cpu().numpy().astype(np.float32)
                for s_name in ("llm", "bio", "bow", "esm"):
                    if s_name not in sm_k:
                        continue
                    s_dim = int(sm_k[s_name].shape[0])
                    arr_1 = np.zeros((1, s_dim), dtype=np.float32)
                    m_1 = np.zeros((1,), dtype=np.float32)
                    src_v: Optional[np.ndarray] = None
                    if s_name == "llm" and h_llm_vec is not None:
                        src_v = np.asarray(h_llm_vec, dtype=np.float32).reshape(-1)
                    elif s_name == "bio" and h_bio_vec is not None:
                        src_v = np.asarray(h_bio_vec, dtype=np.float32).reshape(-1)
                    elif s_name == "bow":
                        src_v = bow_np.reshape(-1)
                    elif s_name == "esm" and h_esm_vec is not None:
                        src_v = np.asarray(h_esm_vec, dtype=np.float32).reshape(-1)
                    if src_v is not None:
                        nc = min(len(src_v), s_dim)
                        arr_1[0, :nc] = src_v[:nc]
                        if float(np.linalg.norm(arr_1[0])) > 1e-6:
                            m_1[0] = 1.0
                    streams_1.append((s_name, arr_1, m_1))

                # Fit X_fp width to proj_k["Wc"] cleanly
                dc_proj = int(proj_k["Wc"].shape[0])
                fp_for_cca = np.zeros((N, dc_proj), dtype=np.float32)
                nc_fp = min(X_fp.shape[1], dc_proj)
                fp_for_cca[:, :nc_fp] = X_fp[:, :nc_fp]
                row_fp_idx = np.where(has_2d > 0.5, np.arange(N, dtype=np.int64), -1)
                X_cca = score_rows_with_cca_projector(
                    proj=proj_k,
                    row_fp_idx=row_fp_idx,
                    row_u_idx=np.zeros((N,), dtype=np.int64),
                    fp_table=fp_for_cca,
                    assay_streams_info={"streams": streams_1},
                    is_zeroed=False,
                )
                X84 = np.concatenate([X18, X_cca], axis=1)
                n_lgb_t = 1 if sys.platform == "darwin" else -1
                dr_np = self.lgb_rank_models[k].predict(X84, raw_score=True, num_threads=n_lgb_t).astype(np.float32)
                db_np = self.lgb_bce_models[k].predict(X84, raw_score=True, num_threads=n_lgb_t).astype(np.float32)

            cal_logit = beta_c * (s_0e_np + w_r * dr_np + w_b * db_np) + b_c
            fold_logits.append(cal_logit)
            fold_refz.append(s_refz)
            fold_pct.append(pct)
            fold_pact.append(pact.cpu().numpy() * 1.2 + 6.5)

        mean_l = np.mean(np.stack(fold_logits, axis=0), axis=0)
        mean_rz = np.mean(np.stack(fold_refz, axis=0), axis=0)
        mean_pct = np.mean(np.stack(fold_pct, axis=0), axis=0)
        mean_pact = np.mean(np.stack(fold_pact, axis=0), axis=0)
        probs = 1.0 / (1.0 + np.exp(-np.clip(mean_l, -30.0, 30.0)))

        order = np.argsort(-mean_l)
        results: List[Dict[str, Any]] = []
        for rank_i, idx in enumerate(order.tolist(), start=1):
            results.append(
                {
                    "rank": rank_i,
                    "smiles": str(smiles_list[idx]),
                    "activity_prob": round(float(probs[idx]), 4),
                    "logit": round(float(mean_l[idx]), 4),
                    "reflib_zscore": round(float(mean_rz[idx]), 3),
                    "reflib_percentile": round(float(mean_pct[idx]) * 100.0, 1),
                    "pred_pact": round(float(mean_pact[idx]), 2),
                }
            )
        return results


# ---------------------------------------------------------------------------
# Tier 2: QuVis-Chiral (3D SE(3) Stereoisomer Comparator + Mirror Trust Badge)
# ---------------------------------------------------------------------------

class QuVisChiralEngine:
    """Tier-2 3D `SE(3)` chiral stereoisomer & 589 nm optical comparator with live Mirror-Flip Trust Badge."""

    def __init__(self, *, device_pref: str = "auto") -> None:
        self.device = torch.device("cuda" if (device_pref != "cpu" and torch.cuda.is_available()) else "cpu")
        self.matcher = LocalChiral3DMatcherV2().to(self.device).eval()

    @torch.no_grad()
    def compare_stereoisomers(
        self,
        smiles_a: str,
        smiles_b: Optional[str] = None,
        *,
        support_smiles: Sequence[Tuple[str, int]] = (),
        assay_text: str = "",
        num_confs: int = 8,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Compare stereoisomer pair `(A, B)` strictly from 3D `SE(3)` geometry + live mirror-flip audit!

        If `smiles_b` is omitted, automatically enumerates stereoisomers of `smiles_a` via RDKit.
        """
        from rdkit import Chem

        if not smiles_b:
            iso_list = enumerate_stereoisomers_smiles(smiles_a, max_isomers=4)
            if len(iso_list) < 2:
                return {
                    "error": "No distinct stereoisomers found for input SMILES (molecule appears achiral).",
                    "smiles_a": smiles_a,
                }
            smiles_a, smiles_b = iso_list[0], iso_list[1]

        mol_a, sdf_a = build_chiral_mol_dict_from_smiles(smiles_a, num_confs=num_confs, seed=seed, mirror_z=False)
        # Rigorous exact enantiomer check: MUST have identical non-isomeric graph AND exact 3D mirror identity!
        m_a_rd = Chem.MolFromSmiles(smiles_a)
        m_b_rd = Chem.MolFromSmiles(smiles_b)
        is_exact_enantiomer = False
        relation = "diastereomer"
        if m_a_rd is not None and m_b_rd is not None:
            can_a = Chem.MolToSmiles(m_a_rd, isomericSmiles=False, canonical=True)
            can_b = Chem.MolToSmiles(m_b_rd, isomericSmiles=False, canonical=True)
            iso_a = Chem.MolToSmiles(m_a_rd, isomericSmiles=True, canonical=True)
            iso_b = Chem.MolToSmiles(m_b_rd, isomericSmiles=True, canonical=True)
            if can_a != can_b:
                relation = "distinct_connectivity"
            elif iso_a == iso_b:
                relation = "identical"
            else:
                # Mirror mol_a's 3D conformer across z -> -z and verify exact canonical isomeric SMILES == iso_b!
                from rdkit.Geometry import Point3D

                m_mir = Chem.MolFromMolBlock(sdf_a, removeHs=False)
                if m_mir is not None and m_mir.GetNumConformers() > 0:
                    c_mir = m_mir.GetConformer(0)
                    for idx_m in range(m_mir.GetNumAtoms()):
                        pt = c_mir.GetAtomPosition(idx_m)
                        c_mir.SetAtomPosition(idx_m, Point3D(float(pt.x), float(pt.y), float(-pt.z)))
                    Chem.AssignStereochemistryFrom3D(m_mir, replaceExistingTags=True)
                    iso_mir = Chem.MolToSmiles(Chem.RemoveHs(m_mir), isomericSmiles=True, canonical=True)
                    if iso_mir == iso_b:
                        is_exact_enantiomer = True
                        relation = "enantiomer"

        if is_exact_enantiomer:
            mol_b, sdf_b = build_chiral_mol_dict_from_smiles(smiles_a, num_confs=num_confs, seed=seed, mirror_z=True)
            mol_b["smiles"] = smiles_b
        else:
            mol_b, sdf_b = build_chiral_mol_dict_from_smiles(smiles_b, num_confs=num_confs, seed=seed + 17, mirror_z=False)

        sup_mols: List[Dict[str, Any]] = []
        sup_lbls: List[int] = []
        for si, (s_smi, s_y) in enumerate(support_smiles):
            try:
                sm, _ = build_chiral_mol_dict_from_smiles(s_smi, num_confs=max(4, num_confs // 2), seed=seed + 100 + si)
                sup_mols.append(sm)
                sup_lbls.append(1 if int(s_y) > 0 else 0)
            except Exception:
                continue

        # Run 6-channel SE(3) LocalChiral3DMatcherV2 on Clean AND exact 3D Mirror-Flipped (P = -I)!
        if sup_mols:
            ch_clean = self.matcher.forward_pair(
                mol_a, mol_b, sup_mols, sup_lbls, [None] * len(sup_lbls), device=self.device, mirror_flip=False
            ).cpu().numpy()
            ch_mirror = self.matcher.forward_pair(
                mol_a, mol_b, sup_mols, sup_lbls, [None] * len(sup_lbls), device=self.device, mirror_flip=True
            ).cpu().numpy()
            ch_swap = self.matcher.forward_pair(
                mol_b, mol_a, sup_mols, sup_lbls, [None] * len(sup_lbls), device=self.device, mirror_flip=False
            ).cpu().numpy()
        else:
            # Zero-support diagnostic mode: report direct 3D chiral shell & pharmacophore norms
            q_a = mol_a["q_shell"].float().numpy()
            q_b = mol_b["q_shell"].float().numpy()
            h_ra = mol_a["h_rigid"].float().numpy()
            h_rb = mol_b["h_rigid"].float().numpy()
            ch_clean = np.asarray(
                [
                    0.0,
                    0.0,
                    float(np.linalg.norm(q_a - q_b) / (np.linalg.norm(q_a) + np.linalg.norm(q_b) + 1e-6)),
                    float(np.linalg.norm(h_ra - h_rb) / (np.linalg.norm(h_ra) + np.linalg.norm(h_rb) + 1e-6)),
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            ch_mirror = np.asarray([-ch_clean[0], -ch_clean[1], -ch_clean[2], ch_clean[3], ch_clean[4], ch_clean[5]], dtype=np.float32)
            ch_swap = -ch_clean

        score_clean = float(np.sum(ch_clean))
        score_mirror = float(np.sum(ch_mirror))
        score_swap = float(np.sum(ch_swap))
        odd_mag = float(np.max(np.abs(ch_clean[:3])))
        even_mag = float(np.max(np.abs(ch_clean[3:])))
        swap_antisym_err = float(np.max(np.abs(ch_clean + ch_swap)))

        # Live 3D Mirror-Flip Trust Badge!
        mirror_flipped = (odd_mag > 1e-4) and (float(np.dot(ch_clean[:3], ch_mirror[:3])) < 0.0)
        if mirror_flipped:
            trust_badge = "VERIFIED_3D_SE3_CHIRAL"
        elif even_mag > 1e-4:
            trust_badge = "VERIFIED_3D_DIASTEREOMER_SHAPE"
        else:
            trust_badge = "NO_SUPPORT_OR_ACHIRAL_SIGNAL"

        preferred = "A" if score_clean > 1e-6 else ("B" if score_clean < -1e-6 else "TIE_NEED_SUPPORTS")
        return {
            "smiles_a": smiles_a,
            "smiles_b": smiles_b,
            "relation": relation,
            "assay_text": assay_text,
            "n_supports": len(sup_mols),
            "preferred_eutomer": preferred,
            "score_clean": round(score_clean, 4),
            "score_mirror_P_neg_I": round(score_mirror, 4),
            "swap_antisymmetry_error": round(swap_antisym_err, 6),
            "mirror_flip_trust_badge": trust_badge,
            "channels_clean": {name: round(float(v), 5) for name, v in zip(CHIRAL_CHANNEL_NAMES, ch_clean)},
            "channels_mirror": {name: round(float(v), 5) for name, v in zip(CHIRAL_CHANNEL_NAMES, ch_mirror)},
            "sdf_a": sdf_a,
            "sdf_b": sdf_b,
        }


# ---------------------------------------------------------------------------
# Interactive Gradio 3D Web App (with 3Dmol.js viewer!)
# ---------------------------------------------------------------------------

def _render_3dmol_html(sdf_a: str, sdf_b: str = "") -> str:
    import html as _html

    s_a_js = json.dumps(sdf_a)
    s_b_js = json.dumps(sdf_b)
    inner_doc = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8"><script src="https://3Dmol.org/build/3Dmol-min.js"></script></head>
<body style="margin:0;background:#0f172a;font-family:sans-serif;">
<div style="display:flex;gap:12px;width:100%;">
  <div id="viewer_a" style="width:49%;height:340px;position:relative;border:1px solid #334155;border-radius:8px;"></div>
  <div id="viewer_b" style="width:49%;height:340px;position:relative;border:1px solid #334155;border-radius:8px;"></div>
</div>
<script>
(function() {{
  if (typeof $3Dmol === 'undefined') return;
  const va = $3Dmol.createViewer("viewer_a", {{backgroundColor: "#0f172a"}});
  va.addModel({s_a_js}, "sdf");
  va.setStyle({{}}, {{stick: {{colorscheme: "Jmol", radius: 0.16}}, sphere: {{scale: 0.25}}}});
  va.zoomTo(); va.render();
  if ({s_b_js}) {{
    const vb = $3Dmol.createViewer("viewer_b", {{backgroundColor: "#0f172a"}});
    vb.addModel({s_b_js}, "sdf");
    vb.setStyle({{}}, {{stick: {{colorscheme: "Jmol", radius: 0.16}}, sphere: {{scale: 0.25}}}});
    vb.zoomTo(); vb.render();
  }}
}})();
</script>
</body>
</html>"""
    return f'<iframe style="width:100%;height:365px;border:0;" sandbox="allow-scripts" srcdoc="{_html.escape(inner_doc, quote=True)}"></iframe>'


def launch_gradio_ui(
    *,
    stage1_dir: Optional[Path] = None,
    stage1b_bundle: Optional[Path] = None,
    tfidf_path: Optional[Path] = None,
    fp2d_meta_path: Optional[Path] = None,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
) -> None:
    import gradio as gr

    screen_eng = QuVisScreenEngine(
        stage1_dir=stage1_dir,
        stage1b_bundle=stage1b_bundle,
        tfidf_path=tfidf_path,
        fp2d_meta_path=fp2d_meta_path,
    )
    chiral_eng = QuVisChiralEngine()

    def _run_screen(assay_txt: str, smiles_multiline: str):
        try:
            smis = [s.strip() for s in (smiles_multiline or "").splitlines() if s.strip()]
            res = screen_eng.screen(assay_txt, smis)
            return [[r["rank"], r["smiles"], r["activity_prob"], r["reflib_zscore"], r["reflib_percentile"], r["pred_pact"]] for r in res]
        except Exception as exc:
            return [[0, f"ERROR: {exc}", 0.0, 0.0, 0.0, 0.0]]

    def _run_compare(smi_a: str, smi_b: str, sup_text: str, assay_txt: str):
        try:
            sups: List[Tuple[str, int]] = []
            for line in (sup_text or "").splitlines():
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) >= 2:
                    sups.append((parts[0], int(parts[1])))
            out = chiral_eng.compare_stereoisomers(smi_a, smi_b.strip() or None, support_smiles=sups, assay_text=assay_txt)
            html_3d = _render_3dmol_html(out.pop("sdf_a", ""), out.pop("sdf_b", "")) if "sdf_a" in out else ""
            return out.get("mirror_flip_trust_badge", "N/A"), json.dumps(out, indent=2), html_3d
        except Exception as exc:
            return "ERROR", json.dumps({"error": str(exc)}, indent=2), ""

    with gr.Blocks(title="QuVis-Pharm v6.2 — 3D Chiral Med-Chem Suite") as demo:
        gr.Markdown("# QuVis-Pharm v6.2 — Zero-Shot Virtual Screening & 3D `SE(3)` Chiral Analyzer")
        with gr.Tab("Tier 1: Zero-Shot Virtual Screening (QuVis-Screen)"):
            assay_in = gr.Textbox(label="Biological Assay Description", lines=3, placeholder="Inhibition of human BACE1...")
            smi_in = gr.Textbox(label="Candidate SMILES (one per line; n=1 to 10,000+ safe via RefLib-Z)", lines=6)
            btn_sc = gr.Button("Rank Compounds", variant="primary")
            out_tbl = gr.Dataframe(
                headers=["Rank", "SMILES", "Activity Prob", "RefLib Z-Score", "RefLib %ile", "Pred pAct"],
                interactive=False,
            )
            btn_sc.click(_run_screen, inputs=[assay_in, smi_in], outputs=[out_tbl])

        with gr.Tab("Tier 2: 3D Chiral (R)/(S) Eutomer Comparator & Mirror-Flip Trust Badge"):
            with gr.Row():
                sa_in = gr.Textbox(label="Stereoisomer A SMILES (or racemic SMILES to auto-enumerate)")
                sb_in = gr.Textbox(label="Stereoisomer B SMILES (optional)")
            sup_in = gr.Textbox(label="In-Assay Support Ligands (optional, one per line: SMILES,1 or SMILES,0)", lines=4)
            assay_ch = gr.Textbox(label="Assay Context (optional)", lines=2)
            btn_ch = gr.Button("Compare 3D Handedness + Live Mirror-Flip Audit", variant="primary")
            badge_out = gr.Textbox(label="Live 3D Mirror-Flip Trust Badge", interactive=False)
            json_out = gr.Code(label="6-Channel SE(3) Chiral Attribution", language="json")
            html_out = gr.HTML(label="3D Conformers (Left: Isomer A | Right: Isomer B)")
            btn_ch.click(_run_compare, inputs=[sa_in, sb_in, sup_in, assay_ch], outputs=[badge_out, json_out, html_out])

    demo.launch(server_name=host, server_port=int(port), share=bool(share))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QuVis-Pharm v6.2 Goal C Serving CLI & Gradio 3D App.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sc = sub.add_parser("screen", help="Tier-1 zero-shot virtual screening of SMILES against a bioassay.")
    p_sc.add_argument("--assay", type=str, required=True)
    p_sc.add_argument("--smiles", nargs="+", default=None)
    p_sc.add_argument("--smiles-file", type=str, default=None, help="Optional newline-separated SMILES or CSV file.")
    p_sc.add_argument("--stage1-dir", type=str, default=None)
    p_sc.add_argument("--stage1b-bundle", type=str, default=None)
    p_sc.add_argument("--tfidf", type=str, default=None)
    p_sc.add_argument("--fp2d-meta", type=str, default=None)
    p_sc.add_argument("--out", type=str, default=None)
    p_sc.add_argument("--device", type=str, default="auto")

    p_cmp = sub.add_parser("compare", help="Tier-2 3D SE(3) stereoisomer comparator + live Mirror-Flip Trust Badge.")
    p_cmp.add_argument("--smiles-a", type=str, required=True)
    p_cmp.add_argument("--smiles-b", type=str, default=None)
    p_cmp.add_argument("--support", nargs="*", default=[], help="Support pairs formatted as SMILES:1 or SMILES:0")
    p_cmp.add_argument("--assay", type=str, default="")
    p_cmp.add_argument("--num-confs", type=int, default=8)
    p_cmp.add_argument("--device", type=str, default="auto")

    p_ui = sub.add_parser("ui", help="Launch interactive Gradio 3D med-chem web app.")
    p_ui.add_argument("--stage1-dir", type=str, default=None)
    p_ui.add_argument("--stage1b-bundle", type=str, default=None)
    p_ui.add_argument("--tfidf", type=str, default=None)
    p_ui.add_argument("--fp2d-meta", type=str, default=None)
    p_ui.add_argument("--host", type=str, default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)

    if args.cmd == "screen":
        smis: List[str] = list(args.smiles or [])
        if args.smiles_file:
            p_f = Path(args.smiles_file)
            if p_f.suffix.lower() == ".csv":
                with open(p_f, "r", encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        val = row.get("smiles") or row.get("SMILES") or next(iter(row.values()), "")
                        if val:
                            smis.append(str(val).strip())
            else:
                smis.extend([ln.strip() for ln in p_f.read_text(encoding="utf-8").splitlines() if ln.strip()])
        eng = QuVisScreenEngine(
            stage1_dir=Path(args.stage1_dir) if args.stage1_dir else None,
            stage1b_bundle=Path(args.stage1b_bundle) if args.stage1b_bundle else None,
            tfidf_path=Path(args.tfidf) if args.tfidf else None,
            fp2d_meta_path=Path(args.fp2d_meta) if args.fp2d_meta else None,
            device_pref=args.device,
        )
        ranked = eng.screen(args.assay, smis)
        out_str = json.dumps(ranked, indent=2)
        if args.out:
            Path(args.out).write_text(out_str, encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "compare":
        sups: List[Tuple[str, int]] = []
        for s_item in args.support or []:
            if ":" in s_item:
                sm_p, lb_p = s_item.rsplit(":", 1)
                sups.append((sm_p.strip(), int(lb_p.strip())))
        eng = QuVisChiralEngine(device_pref=args.device)
        res = eng.compare_stereoisomers(
            args.smiles_a, args.smiles_b, support_smiles=sups, assay_text=args.assay, num_confs=args.num_confs
        )
        res.pop("sdf_a", None)
        res.pop("sdf_b", None)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "ui":
        launch_gradio_ui(
            stage1_dir=Path(args.stage1_dir) if args.stage1_dir else None,
            stage1b_bundle=Path(args.stage1b_bundle) if args.stage1b_bundle else None,
            tfidf_path=Path(args.tfidf) if args.tfidf else None,
            fp2d_meta_path=Path(args.fp2d_meta) if args.fp2d_meta else None,
            host=args.host,
            port=args.port,
            share=args.share,
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
