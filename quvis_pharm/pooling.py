"""Canonical Tier-1A / Tier-1B Pooled Molecular & Assay Feature Primitives (QuVis-Pharm v6.2).

Single source of truth shared across:
  - `encoders.py` (`--pooled-out` streaming GPU extraction & legacy per-atom `.pt` ingestion),
  - `model.py` (`ChemFeaturePacker._pool_per_atom_to_tier1b()` & `forward_pooled_tensors()`),
  - `datasets.py` / `train.py` / `stage1_pretrain.py` / `stage1b_lgbm.py` / `serve.py`.

Strict symmetry & zero-leakage guarantees:
  1. `pool_mace_atom_tensors()` separates pure `0e` (`mace_0e`: 960 fp16, `mace_meta_0e`: 2 fp32)
     from pure `0o` (`mace_0o`: 64 fp32) so `mirror_flip=True` flips ONLY `mace_0o -> -mace_0o`!
  2. `compute_fp2d_v6_raw()` extracts the largest organic fragment, strips stereochemistry AND
     isotopes unconditionally (`Chem.RemoveStereochemistry` + `isomericSmiles=False` round-trip),
     and computes strictly achiral `0e` fingerprints (`4,263-d`) + zero-NaN physchem (`32-d`) = `4,295-d`.
  3. `fit_physchem_robust_stats()` uses zero-IQR-safe scaling (`iqr/1.349` when `iqr > 1e-2` else
     `max(std, 1.0)`) strictly on train-assay unique molecules after `asinh(clamp(x, -1e3, 1e3))`.
  4. `AssayTfidfVectorizer` fits smooth sublinear IDF strictly on training assays (`4096-d`),
     outputting unit-L2 vectors (scaled by `sqrt(4096) = 64` inside `TaskReadoutHeads`).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

# ============================================================================
# Canonical Constants & Dimensions
# ============================================================================

FP2D_V6_MORGAN_R1_BITS = 512
FP2D_V6_MORGAN_R2_BITS = 2048
FP2D_V6_MORGAN_R3_BITS = 1024
FP2D_V6_ATOMPAIR_BITS = 256
FP2D_V6_TORSION_BITS = 256
FP2D_V6_MACCS_BITS = 167
FP2D_V6_PHYSCHEM_DIM = 32
FP2D_V6_FP_DIM = (
    FP2D_V6_MORGAN_R1_BITS
    + FP2D_V6_MORGAN_R2_BITS
    + FP2D_V6_MORGAN_R3_BITS
    + FP2D_V6_ATOMPAIR_BITS
    + FP2D_V6_TORSION_BITS
    + FP2D_V6_MACCS_BITS
)  # 4263
FP2D_V6_DIM = FP2D_V6_FP_DIM + FP2D_V6_PHYSCHEM_DIM  # 4295

TIER1B_MACE_0E_DIM = 960       # 5 * 192: [h0_sum, h0_mean, h0_std, hf_sum, hf_mean]
TIER1B_MACE_0O_DIM = 64        # 2 * 32: [ps_sum(32), ps_mean(32)]
TIER1B_MACE_META_0E_DIM = 2    # [log1p(N_atoms), energy_per_atom]
TIER1B_AIM_0E_DIM = 512        # 2 * 256: [aim_sum, aim_mean]
TIER1B_AIM_SCALARS_DIM = 7     # [q_sum, q_std, q_max_abs, q_min, q_max, log1p(||dip||), asinh(||dip||)]
TIER1B_ELEM_HIST_DIM = 16      # H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I, Metal/Other, HeavyCount/50

ASSAY_BOW_V6_DIM = 4096

# Element bucket map for 16-d molecular composition histogram (strictly 0e)
_ELEM_Z_TO_BUCKET: Dict[int, int] = {
    1: 0, 5: 1, 6: 2, 7: 3, 8: 4, 9: 5, 14: 6, 15: 7,
    16: 8, 17: 9, 33: 10, 34: 11, 35: 12, 53: 13,
}

# Regex stripping ChEMBL / PubChem accession IDs prior to PubChemDeBERTa encoding
_ASSAY_ID_STRIP_RE = re.compile(
    r"\b(?:CHEMBL\d+|AID[\s:_-]*\d+|PUBCHEM(?:_BIOASSAY)?[\s:_-]*\d+)\b",
    flags=re.IGNORECASE,
)
_MULTI_WS_RE = re.compile(r"\s+")


def strip_assay_accession_ids(text: str) -> str:
    """Remove raw ChEMBL/PubChem AID accession tokens before biomedical encoder tokenization."""
    cleaned = _ASSAY_ID_STRIP_RE.sub(" ", str(text or ""))
    return _MULTI_WS_RE.sub(" ", cleaned).strip()


# ============================================================================
# 1. Deterministic Tier-1B Quantum Poolers (Strict 0e / 0o Separation!)
# ============================================================================

UnionLike = Any


def compute_elem_hist(atomic_numbers: UnionLike) -> torch.Tensor:
    """Compute compact 16-d element histogram `(16,) fp16` (strictly 0e)."""
    hist = torch.zeros((TIER1B_ELEM_HIST_DIM,), dtype=torch.float32)
    if atomic_numbers is None:
        return hist.to(torch.float16)
    if isinstance(atomic_numbers, torch.Tensor):
        zs = atomic_numbers.detach().cpu().reshape(-1).tolist()
    else:
        zs = [int(z) for z in atomic_numbers]
    n_heavy = 0
    for z in zs:
        zi = int(z)
        if zi <= 0:
            continue
        if zi > 1:
            n_heavy += 1
        b = _ELEM_Z_TO_BUCKET.get(zi, 14)
        hist[b] += 1.0
    hist[:15] = torch.log1p(hist[:15])
    hist[15] = float(n_heavy) / 50.0
    return hist.to(torch.float16)


def _fit_vec_dim(t: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Pad with zeros or truncate last dimension deterministically."""
    d = int(t.shape[-1])
    if d == target_dim:
        return t
    if d > target_dim:
        return t[..., :target_dim]
    pad_shape = list(t.shape[:-1]) + [target_dim - d]
    return torch.cat([t, torch.zeros(pad_shape, device=t.device, dtype=t.dtype)], dim=-1)


def pool_mace_atom_tensors(
    h_l0: torch.Tensor,
    h_l1: Optional[torch.Tensor] = None,
    h_final_l0: Optional[torch.Tensor] = None,
    energy: Optional[torch.Tensor] = None,
    *,
    c0_dim: int = 192,
    ps_pairs: int = 32,
) -> Dict[str, torch.Tensor]:
    """Single canonical MACE Tier-1B pooler shared by `encoders.py`, legacy ingest, & `model.py`.

    Returns dict of CPU/same-device tensors:
      - `mace_0e`:      `(960,) fp16` — `[h0_sum, h0_mean, h0_std, hf_sum, hf_mean]` (strictly `0e`)
      - `mace_0o`:      `(64,)  fp32` — `[ps_sum(32), ps_mean(32)]` from unit-normalized strided `h_l1`
                        triple products `u_hat . (v_hat x w_hat) * log1p(||u||*||v||*||w||)` (strictly `0o`!)
      - `mace_meta_0e`: `(2,)   fp32` — `[log1p(N_atoms), energy_per_atom]` (strictly `0e`)
    """
    dev = h_l0.device
    h0 = _fit_vec_dim(torch.nan_to_num(h_l0.float(), nan=0.0, posinf=0.0, neginf=0.0), c0_dim)
    n_atoms = max(int(h0.shape[0]), 1)
    if h_final_l0 is not None and h_final_l0.ndim == 2 and h_final_l0.shape[0] == h0.shape[0]:
        hf = _fit_vec_dim(torch.nan_to_num(h_final_l0.float(), nan=0.0, posinf=0.0, neginf=0.0), c0_dim)
    else:
        hf = h0

    h0_sum = h0.sum(dim=0)
    h0_mean = h0.mean(dim=0)
    h0_std = h0.var(dim=0, unbiased=False).add(1e-6).sqrt() if n_atoms > 1 else torch.zeros_like(h0_mean)
    hf_sum = hf.sum(dim=0)
    hf_mean = hf.mean(dim=0)
    mace_0e = torch.cat([h0_sum, h0_mean, h0_std, hf_sum, hf_mean], dim=-1)
    mace_0e = torch.clamp(torch.nan_to_num(mace_0e, nan=0.0, posinf=65000.0, neginf=-65000.0), -65000.0, 65000.0).to(torch.float16)

    # Pure 0o deterministic triple products from h_l1 (N, C1, 3) -> (ps_pairs * 2,) fp32
    mace_0o = torch.zeros((ps_pairs * 2,), device=dev, dtype=torch.float32)
    if h_l1 is not None and h_l1.ndim == 3 and h_l1.shape[0] == h0.shape[0] and h_l1.shape[1] >= 3 and h_l1.shape[2] == 3:
        v1 = torch.nan_to_num(h_l1.float(), nan=0.0, posinf=0.0, neginf=0.0)
        c1 = int(v1.shape[1])
        # Build ps_pairs deterministic non-degenerate channel triples spanning full [0, c1)
        idx_a = torch.arange(ps_pairs, device=dev, dtype=torch.long) % c1
        stride1 = max(1, c1 // 3)
        stride2 = max(2, (2 * c1) // 3)
        idx_b = (idx_a + stride1) % c1
        idx_c = (idx_a + stride2) % c1
        # Guard degenerate collisions if c1 < 3 (already excluded by c1 >= 3) or multiples
        same_bc = idx_b == idx_c
        if bool(same_bc.any().item()):
            idx_c = torch.where(same_bc, (idx_c + 1) % c1, idx_c)
        same_ac = idx_a == idx_c
        if bool(same_ac.any().item()):
            idx_c = torch.where(same_ac, (idx_c + 1) % c1, idx_c)

        ua = v1[:, idx_a, :]  # (N, P, 3)
        ub = v1[:, idx_b, :]
        uc = v1[:, idx_c, :]
        na = torch.sqrt((ua * ua).sum(dim=-1) + 1e-8)
        nb = torch.sqrt((ub * ub).sum(dim=-1) + 1e-8)
        nc = torch.sqrt((uc * uc).sum(dim=-1) + 1e-8)
        ua_hat = ua / na.unsqueeze(-1)
        ub_hat = ub / nb.unsqueeze(-1)
        uc_hat = uc / nc.unsqueeze(-1)
        raw_tp = (ua_hat * torch.cross(ub_hat, uc_hat, dim=-1)).sum(dim=-1)  # (N, P) strictly 0o in [-1, 1]
        mag_w = torch.log1p((na * nb * nc).clamp(0.0, 1e6))  # strictly 0e >= 0
        ps = raw_tp * mag_w  # strictly 0o!
        # Zero tiny numerical noise on achiral/planar molecules (<1e-6)
        ps = torch.where(ps.abs() > 1e-6, ps, torch.zeros_like(ps))
        mace_0o = torch.cat([ps.sum(dim=0), ps.mean(dim=0)], dim=-1)
        mace_0o = torch.nan_to_num(mace_0o, nan=0.0, posinf=0.0, neginf=0.0)

    e_per_atom = 0.0
    if energy is not None:
        try:
            ev = float(energy.detach().reshape(-1)[0].item()) if isinstance(energy, torch.Tensor) else float(energy)
            if math.isfinite(ev):
                e_per_atom = ev / float(n_atoms)
        except Exception:
            e_per_atom = 0.0
    mace_meta_0e = torch.tensor([math.log1p(float(n_atoms)), float(e_per_atom)], device=dev, dtype=torch.float32)

    return {
        "mace_0e": mace_0e,
        "mace_0o": mace_0o,
        "mace_meta_0e": mace_meta_0e,
    }


def pool_aimnet2_atom_tensors(
    aim: torch.Tensor,
    charges: Optional[torch.Tensor] = None,
    dipole: Optional[torch.Tensor] = None,
    *,
    aim_dim: int = 256,
) -> Dict[str, torch.Tensor]:
    """Canonical AIMNet2 Tier-1B pooler (strictly 0e)."""
    dev = aim.device
    a = _fit_vec_dim(torch.nan_to_num(aim.float(), nan=0.0, posinf=0.0, neginf=0.0), aim_dim)
    aim_0e = torch.cat([a.sum(dim=0), a.mean(dim=0)], dim=-1)
    aim_0e = torch.clamp(torch.nan_to_num(aim_0e, nan=0.0, posinf=65000.0, neginf=-65000.0), -65000.0, 65000.0).to(torch.float16)

    q_sum = q_std = q_max_abs = q_min = q_max = 0.0
    if charges is not None and charges.numel() > 0:
        q = torch.nan_to_num(charges.float().reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        q_sum = float(q.sum().item())
        q_std = float(q.var(unbiased=False).add(1e-8).sqrt().item()) if q.numel() > 1 else 0.0
        q_max_abs = float(q.abs().max().item())
        q_min = float(q.min().item())
        q_max = float(q.max().item())

    dip_norm = 0.0
    if dipole is not None and dipole.numel() >= 3:
        d = torch.nan_to_num(dipole.float().reshape(-1)[:3], nan=0.0, posinf=0.0, neginf=0.0)
        dip_norm = float(torch.linalg.norm(d).item())

    aim_scalars = torch.tensor(
        [q_sum, q_std, q_max_abs, q_min, q_max, math.log1p(max(dip_norm, 0.0)), math.asinh(max(dip_norm, 0.0))],
        device=dev,
        dtype=torch.float32,
    )
    return {
        "aim_0e": aim_0e,
        "aim_scalars": aim_scalars,
    }


def pool_unimol_atom_tensors(
    h_l0: torch.Tensor,
    cls_vec: Optional[torch.Tensor] = None,
    atomic_numbers: Optional[UnionLike] = None,
) -> torch.Tensor:
    """Canonical Uni-Mol Tier-1B pooler `(2 * D_uni,) fp16` (strictly 0e, supports 512 or 768 dynamically)."""
    h = torch.nan_to_num(h_l0.float(), nan=0.0, posinf=0.0, neginf=0.0)
    d_uni = int(h.shape[-1])
    if atomic_numbers is not None:
        if isinstance(atomic_numbers, torch.Tensor):
            z_t = atomic_numbers.to(device=h.device).reshape(-1)
        else:
            z_t = torch.tensor([int(z) for z in atomic_numbers], device=h.device, dtype=torch.long)
        n_m = min(int(z_t.shape[0]), int(h.shape[0]))
        heavy = z_t[:n_m] > 1
        if bool(heavy.any().item()):
            h_mean = h[:n_m][heavy].mean(dim=0)
        else:
            h_mean = h.mean(dim=0)
    else:
        h_mean = h.mean(dim=0)

    if cls_vec is not None and cls_vec.numel() >= d_uni:
        c = torch.nan_to_num(cls_vec.float().reshape(-1)[:d_uni], nan=0.0, posinf=0.0, neginf=0.0)
    else:
        c = h_mean

    out = torch.cat([h_mean, c], dim=-1)
    return torch.clamp(out, -65000.0, 65000.0).to(torch.float16)


# ============================================================================
# 2. Safe Strictly-Achiral fp_2d_v6 (4,295-d) + Zero-IQR-Safe Physchem Scaling
# ============================================================================

def canonicalize_achiral_largest_fragment(smiles: str) -> Tuple[Optional[Any], str]:
    """Extract largest organic fragment, strip ALL stereochemistry & isotopes unconditionally."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    s = str(smiles or "").strip()
    if not s:
        return None, ""
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None, ""
    # Largest organic fragment (eliminates counterion jumps in descriptors!)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    # Unconditionally remove stereo AND isotope labels, then round-trip canonical non-isomeric SMILES
    Chem.RemoveStereochemistry(mol)
    for atom in mol.GetAtoms():
        if atom.GetIsotope() != 0:
            atom.SetIsotope(0)
    canon_ni = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    mol_clean = Chem.MolFromSmiles(canon_ni)
    if mol_clean is None:
        return mol, canon_ni
    return mol_clean, canon_ni


def _compute_32_achiral_physchem_raw(mol: Any) -> np.ndarray:
    """Compute 32 zero-NaN strictly achiral 2D descriptors, clamped to [-1e3, 1e3] and asinh-transformed."""
    from rdkit.Chem import Descriptors, GraphDescriptors, Lipinski, QED, rdMolDescriptors

    raw = np.zeros((FP2D_V6_PHYSCHEM_DIM,), dtype=np.float32)
    fns = (
        lambda m: Descriptors.MolWt(m),
        lambda m: Descriptors.MolLogP(m),
        lambda m: rdMolDescriptors.CalcTPSA(m),
        lambda m: Lipinski.NumHDonors(m),
        lambda m: Lipinski.NumHAcceptors(m),
        lambda m: Lipinski.NumRotatableBonds(m),
        lambda m: rdMolDescriptors.CalcNumAromaticRings(m),
        lambda m: rdMolDescriptors.CalcNumAliphaticRings(m),
        lambda m: rdMolDescriptors.CalcNumSaturatedRings(m),
        lambda m: rdMolDescriptors.CalcNumAromaticHeterocycles(m),
        lambda m: rdMolDescriptors.CalcNumAliphaticCarbocycles(m),
        lambda m: rdMolDescriptors.CalcNumBridgeheadAtoms(m),
        lambda m: rdMolDescriptors.CalcNumSpiroAtoms(m),
        lambda m: rdMolDescriptors.CalcFractionCSP3(m),
        lambda m: Descriptors.MolMR(m),
        lambda m: m.GetNumHeavyAtoms(),
        lambda m: rdMolDescriptors.CalcNumHeteroatoms(m),
        lambda m: QED.qed(m),
        lambda m: GraphDescriptors.BertzCT(m),
        lambda m: rdMolDescriptors.CalcLabuteASA(m),
        lambda m: GraphDescriptors.HallKierAlpha(m),
        lambda m: GraphDescriptors.Kappa1(m),
        lambda m: GraphDescriptors.Kappa2(m),
        lambda m: GraphDescriptors.Kappa3(m),
        lambda m: GraphDescriptors.Chi0v(m),
        lambda m: GraphDescriptors.Chi1v(m),
        lambda m: GraphDescriptors.Chi2v(m),
        lambda m: GraphDescriptors.Chi3v(m),
        lambda m: GraphDescriptors.Chi4v(m),
        lambda m: sum(a.GetFormalCharge() for a in m.GetAtoms()),
        lambda m: Descriptors.NumValenceElectrons(m),
        lambda m: rdMolDescriptors.CalcNumRings(m),
    )
    for idx, fn in enumerate(fns):
        try:
            v = float(fn(mol))
            if not math.isfinite(v):
                v = 0.0
        except Exception:
            v = 0.0
        v = max(-1000.0, min(1000.0, v))
        raw[idx] = math.asinh(v)
    return raw


def compute_fp2d_v6_raw(smiles: str) -> Tuple[np.ndarray, np.ndarray, str]:
    """Compute raw `(fp_4263 fp32, physchem_asinh_32 fp32, canon_ni_smiles)`.

    Strictly achiral `0e`: identical bit-for-bit across all R/S enantiomers, diastereomers,
    E/Z isomers, and isotopologues!
    """
    from rdkit import DataStructs
    from rdkit.Chem import MACCSkeys

    fp = np.zeros((FP2D_V6_FP_DIM,), dtype=np.float32)
    phys = np.zeros((FP2D_V6_PHYSCHEM_DIM,), dtype=np.float32)
    mol, canon_ni = canonicalize_achiral_largest_fragment(smiles)
    if mol is None:
        return fp, phys, ""

    off = 0
    try:
        from rdkit.Chem import rdFingerprintGenerator

        for rad, nbits in (
            (1, FP2D_V6_MORGAN_R1_BITS),
            (2, FP2D_V6_MORGAN_R2_BITS),
            (3, FP2D_V6_MORGAN_R3_BITS),
        ):
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=rad, fpSize=nbits, includeChirality=False)
            arr = gen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
            fp[off : off + nbits] = np.log1p(np.maximum(arr, 0.0))
            off += nbits

        ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=FP2D_V6_ATOMPAIR_BITS, includeChirality=False)
        fp[off : off + FP2D_V6_ATOMPAIR_BITS] = np.log1p(
            np.maximum(ap_gen.GetCountFingerprintAsNumPy(mol).astype(np.float32), 0.0)
        )
        off += FP2D_V6_ATOMPAIR_BITS

        tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(
            fpSize=FP2D_V6_TORSION_BITS, includeChirality=False
        )
        fp[off : off + FP2D_V6_TORSION_BITS] = np.log1p(
            np.maximum(tt_gen.GetCountFingerprintAsNumPy(mol).astype(np.float32), 0.0)
        )
        off += FP2D_V6_TORSION_BITS
    except Exception:
        from rdkit.Chem import AllChem

        off = 0
        for rad, nbits in (
            (1, FP2D_V6_MORGAN_R1_BITS),
            (2, FP2D_V6_MORGAN_R2_BITS),
            (3, FP2D_V6_MORGAN_R3_BITS),
        ):
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, rad, nBits=nbits, useChirality=False)
            arr = np.zeros((nbits,), dtype=np.float32)
            DataStructs.ConvertToNumpyArray(bv, arr)
            fp[off : off + nbits] = arr
            off += nbits
        bv_ap = AllChem.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=FP2D_V6_ATOMPAIR_BITS, includeChirality=False)
        arr_ap = np.zeros((FP2D_V6_ATOMPAIR_BITS,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bv_ap, arr_ap)
        fp[off : off + FP2D_V6_ATOMPAIR_BITS] = arr_ap
        off += FP2D_V6_ATOMPAIR_BITS
        bv_tt = AllChem.GetHashedTopologicalTorsionFingerprintAsBitVect(
            mol, nBits=FP2D_V6_TORSION_BITS, includeChirality=False
        )
        arr_tt = np.zeros((FP2D_V6_TORSION_BITS,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(bv_tt, arr_tt)
        fp[off : off + FP2D_V6_TORSION_BITS] = arr_tt
        off += FP2D_V6_TORSION_BITS

    try:
        maccs = MACCSkeys.GenMACCSKeys(mol)
        m_arr = np.zeros((FP2D_V6_MACCS_BITS,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(maccs, m_arr)
        fp[off : off + FP2D_V6_MACCS_BITS] = m_arr
    except Exception:
        pass

    phys = _compute_32_achiral_physchem_raw(mol)
    return fp, phys, canon_ni


def fit_physchem_robust_stats(physchem_asinh_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit zero-IQR-safe `(median, scale)` strictly on train-assay unique molecules (`(N, 32)`)."""
    x = np.asarray(physchem_asinh_train, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] == 0:
        return np.zeros((FP2D_V6_PHYSCHEM_DIM,), dtype=np.float32), np.ones((FP2D_V6_PHYSCHEM_DIM,), dtype=np.float32)
    med = np.median(x, axis=0).astype(np.float32)
    q75 = np.percentile(x, 75, axis=0).astype(np.float32)
    q25 = np.percentile(x, 25, axis=0).astype(np.float32)
    iqr = q75 - q25
    std = np.std(x, axis=0).astype(np.float32)
    # Zero-IQR guard (FormalCharge, NumSpiroAtoms, NumBridgeheadAtoms have IQR == 0!)
    scale = np.where(iqr > 1e-2, iqr / 1.349, np.maximum(std, 1.0)).astype(np.float32)
    return med, scale


def apply_physchem_robust_stats(
    physchem_asinh: np.ndarray,
    median: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Scale `asinh`-transformed physchem descriptors cleanly into `[-10.0, 10.0]`."""
    z = (np.asarray(physchem_asinh, dtype=np.float32) - median) / np.maximum(scale, 1e-4)
    return np.clip(np.nan_to_num(z, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0).astype(np.float32)


def compute_fp2d_v6(
    smiles: str,
    *,
    physchem_median: Optional[np.ndarray] = None,
    physchem_scale: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute final `4,295-d` strictly non-chiral `0e` vector (fp32)."""
    fp, phys, _ = compute_fp2d_v6_raw(smiles)
    if physchem_median is not None and physchem_scale is not None:
        phys = apply_physchem_robust_stats(phys, physchem_median, physchem_scale)
    else:
        phys = np.clip(phys, -10.0, 10.0)
    return np.concatenate([fp, phys], axis=-1).astype(np.float32)


# ============================================================================
# 3. Train-Fit Sublinear TF-IDF Hashed Assay Vectorizer (4096-d, Zero Leakage)
# ============================================================================

def _tokenize_assay_ngrams(text: str) -> List[str]:
    t = str(text or "").lower().strip()
    if not t:
        return []
    tokens = [tok for tok in "".join(c if c.isalnum() else " " for c in t).split() if len(tok) >= 2]
    feats: List[str] = list(tokens)
    for i in range(len(tokens) - 1):
        feats.append(f"{tokens[i]}_{tokens[i + 1]}")
    for tok in tokens:
        if len(tok) >= 4:
            for j in range(len(tok) - 2):
                feats.append(f"c:{tok[j : j + 3]}")
    return feats


def _hash_feature_bucket(feat: str, dim: int) -> Tuple[int, float]:
    h = int.from_bytes(hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest(), "little")
    idx = h % dim
    sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
    return idx, sign


class AssayTfidfVectorizer:
    """Train-fit sublinear TF-IDF signed hashing vectorizer (`4096-d`, zero val/test leakage).

    IDF is fit STRICTLY on unique training assay descriptions:
        `idf[b] = log((1 + N_train) / (1 + df_train[b])) + 1.0`
    Output vectors are unit L2-normalized (`||v||_2 == 1.0`), and `TaskReadoutHeads` scales them
    by `sqrt(dim) = 64.0` before `Linear(4096, 512)` to match `LayerNorm`-normalized LLM/ESM-2!
    """

    def __init__(self, dim: int = ASSAY_BOW_V6_DIM, idf: Optional[np.ndarray] = None) -> None:
        self.dim = int(dim)
        if idf is not None:
            arr = np.asarray(idf, dtype=np.float32).reshape(-1)
            if arr.shape[0] != self.dim:
                raise ValueError(f"IDF length {arr.shape[0]} != dim {self.dim}")
            self.idf = arr
        else:
            self.idf = np.ones((self.dim,), dtype=np.float32)

    @classmethod
    def fit(cls, train_assay_texts: Sequence[str], dim: int = ASSAY_BOW_V6_DIM) -> "AssayTfidfVectorizer":
        uniq_docs = sorted({str(t or "").strip() for t in train_assay_texts if str(t or "").strip()})
        n_docs = len(uniq_docs)
        df = np.zeros((int(dim),), dtype=np.float64)
        for doc in uniq_docs:
            seen_buckets = {_hash_feature_bucket(f, int(dim))[0] for f in _tokenize_assay_ngrams(doc)}
            for b in seen_buckets:
                df[b] += 1.0
        if n_docs > 0:
            idf = (np.log((1.0 + float(n_docs)) / (1.0 + df)) + 1.0).astype(np.float32)
        else:
            idf = np.ones((int(dim),), dtype=np.float32)
        return cls(dim=int(dim), idf=idf)

    def transform_one(self, text: str) -> np.ndarray:
        vec = np.zeros((self.dim,), dtype=np.float32)
        feats = _tokenize_assay_ngrams(text)
        if not feats:
            return vec
        counts = Counter(feats)
        for feat, cnt in counts.items():
            idx, sign = _hash_feature_bucket(feat, self.dim)
            tf = 1.0 + math.log(float(cnt))
            vec[idx] += sign * tf
        vec *= self.idf
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def transform(self, text: str) -> np.ndarray:
        """Alias for `transform_one` used by dataset loaders and serving engine."""
        return self.transform_one(text)

    def state_dict(self) -> Dict[str, Any]:
        return {"dim": self.dim, "idf": torch.from_numpy(self.idf.copy())}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Any]) -> "AssayTfidfVectorizer":
        idf_t = state["idf"]
        idf_np = idf_t.detach().cpu().numpy() if isinstance(idf_t, torch.Tensor) else np.asarray(idf_t, dtype=np.float32)
        return cls(dim=int(state.get("dim", idf_np.shape[0])), idf=idf_np)
