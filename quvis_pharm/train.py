"""Unified 3-Stage Training Loop for QuVis-Pharm (Zero-Shot Chiral Pharmacology LLM).

Supports:
  - Stage 1 (`fast_probe`): Zero-Gated Pareto Fusion + ChemFeaturePacker pre-alignment
    with lightweight assay-text conditioning (never used in Stage 2/3).
  - Stage 2 (`llm_full`): Frontier LLM (`Qwen/Qwen4-35B-A3B` | `meta-models/Muse-Glimmer-1.5-30B`
    | `Qwen/Qwen3.8-27B` | `Qwen/Qwen3.5-*`) + Full-Attention-snapped `Chem-DeepStack`
    + decoupled 2-pass `MolPO` counterfactual anti-shortcut loss + Kendall-Gal uncertainty
    weighting + within-assay ΔAUPRC pairwise ranking loss.
  - Stage 3 (`grpo`): Physics-Verified GRPO / RLVR optimizing exact `Active`/`Inactive`,
    eutomer `A`/`B`, and optical rotation `+`/`-` accuracy + swap/mirror flip anti-symmetry
    reward + format validity + continuous Stage-2 SFT anchor.

CLI Usage:
  python -m quvis_pharm.train --stage 1 --arm quantum_vision --benchmarks all --data-dir data/processed --out-dir runs/s1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler

from quvis_pharm.baselines import compute_hashed_assay_bow
from quvis_pharm.model import (
    VALID_ARMS,
    VALID_BRIDGES,
    VALID_MODES,
    FeatureDims,
    ModelConfig,
    QuantumVisionLLM,
    canonical_benchmark,
    compute_counterfactual_margin_weights,
    make_derangement,
    resolve_device_and_dtype,
)

logger = logging.getLogger("quvis_pharm.train")

ALL_BENCHMARKS: Tuple[str, ...] = (
    "fsmol_zeroshot",
    "fsmol_stereo_cliff",
    "chidek_optical",
)

EXTENDED_BENCHMARKS: Tuple[str, ...] = ALL_BENCHMARKS + ("pharm_instruct",)

VERIFIABLE_GRPO_BENCHMARKS = frozenset(
    {"fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical"}
)


# ---------------------------------------------------------------------------
# Seeding, Atomic IO & Metrics Helpers
# ---------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f"{path.name}.{os.getpid()}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def safe_auroc(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(yt) < 2 or len(np.unique(yt)) < 2:
        return 0.5
    try:
        v = float(roc_auc_score(yt, ys))
        return v if math.isfinite(v) else 0.5
    except Exception:
        return 0.5


def safe_delta_auprc(y_true: Sequence[float], y_score: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    ys = np.asarray(y_score, dtype=np.float64)
    if len(yt) < 2 or len(np.unique(yt)) < 2 or float(np.ptp(ys)) <= 1e-12:
        return 0.0
    try:
        ap = float(average_precision_score(yt, ys))
        base = float(np.mean(yt))
        v = ap - base
        return v if math.isfinite(v) else 0.0
    except Exception:
        return 0.0


def parse_benchmark_list(raw: Sequence[str]) -> List[str]:
    items: List[str] = []
    for entry in raw:
        for tok in entry.split(","):
            t = tok.strip().lower()
            if not t:
                continue
            if t == "all":
                for b in ALL_BENCHMARKS:
                    if b not in items:
                        items.append(b)
                continue
            if t == "all_ext":
                for b in EXTENDED_BENCHMARKS:
                    if b not in items:
                        items.append(b)
                continue
            bm = canonical_benchmark(t)
            if bm not in items:
                items.append(bm)
    return items or list(ALL_BENCHMARKS)


# ---------------------------------------------------------------------------
# Feature Cache Store (MACE + PET-rho + AIMNet2 + Uni-Mol2)
# ---------------------------------------------------------------------------

def _needed_encoders_for_arm(arm: str) -> Tuple[str, ...]:
    if arm in ("smiles_only", "random_encoder"):
        return ()
    if arm == "unimol2":
        return ("unimol2",)
    if arm in ("mace_l0", "mace_chiral"):
        return ("mace",)
    if arm == "electronic_only":
        return ("aimnet2", "pet_rho")
    # v2 quantum_vision fuses MACE (SE(3) chiral) + AIMNet2 (elec) + Uni-Mol2 (209M-drug 3D scaffolds) + optional PET-rho
    return ("mace", "aimnet2", "unimol2", "pet_rho")


def _file_matches_encoder(fname: str, needed: Sequence[str]) -> bool:
    if not needed:
        return False
    low = fname.lower()
    if any(
        skip in low
        for skip in (
            "esm2",
            "targets_esm",
            "fp2d",
            "assays_",
            "assay_tfidf",
            "teacher_targets",
            "oof_teacher",
            "chiral_k8",
            "_pooled",
            "pooled_",
        )
    ):
        return False
    for enc in needed:
        if enc == "mace" and ("mace" in low or "support_l0" in low):
            return True
        if enc == "aimnet2" and "aimnet" in low:
            return True
        if enc == "pet_rho" and ("pet" in low or "rho" in low):
            return True
        if enc == "unimol2" and "unimol" in low:
            return True
    return False


def _extract_compound_idx_from_id(mol_id: str) -> Optional[int]:
    """Parse integer `compound_idx` from canonical `fsmol__cid_012345` or `stereo_sup__cid_012345` IDs."""
    m = re.search(r"__cid_(\d+)$", str(mol_id))
    return int(m.group(1)) if m else None


class FeatureCacheStore:
    """Memory-lean 2-Tier store (<=5.85 GB CPU RAM on full 240k-mol FS-Mol!).

    - **Tier-1A (`fp_2d_v6`, `4,295-d fp16`):** Single flat deduplicated numpy array / memmap (~2.02 GB)
      indexed by `mol_id` / `compound_idx` / `canonical_smiles` (falls back cleanly to legacy `2215-d`
      `fp2d_nonchiral.pt` when `fp2d_v6_nonchiral.pt` is absent).
    - **Tier-1B (`*_pooled.pt`, `1.28-1.52 GB`):** Flat contiguous tables (`mace_0e/0o/meta/elem_hist`,
      `aim_0e/scalars`, `unimol_0e`) for 240k `fsmol_zeroshot` mols + shared `compound_idx` lookup
      for `stereo_sup__cid_*` supports!
    - **Tier-2 (`entries`, ~22.9k chiral/support mols):** Per-atom MACE/AIMNet2/UniMol2 + `support_l0`
      + `chiral_k8.pt` tempered-Boltzmann descriptors (`h_rigid`, `h_global`, `q_shell`, `psi_2hop`).
    - **Tier-3 (Assay & Target tables, ~0.11 GB):** `targets_esm2.pt`, `assays_pubchemdeberta.pt`,
      `assay_tfidf_4096.pt`.
    """

    def __init__(self) -> None:
        self.entries: Dict[str, Dict[str, Any]] = {}
        # Tier-1A: deduplicated 4,295-d achiral 0e fingerprints
        self.fp2d_v6_mat: Optional[np.ndarray] = None  # (U, 4295) float16
        self.fp2d_v6_mol_to_idx: Dict[str, int] = {}
        self.fp2d_v6_smi_to_idx: Dict[str, int] = {}
        self.fp2d_v6_cid_to_idx: Dict[int, int] = {}
        self.fp2d_v6_dim: int = 0
        self.fp2d_v6_physchem_median: Optional[np.ndarray] = None
        self.fp2d_v6_physchem_scale: Optional[np.ndarray] = None
        # Tier-1B: flat pooled quantum tables (GPU-gatherable!)
        self.pool_mace_mid_to_idx: Dict[str, int] = {}
        self.pool_mace_cid_to_idx: Dict[int, int] = {}
        self.pool_mace_0e: Optional[torch.Tensor] = None       # (N, 960) fp16
        self.pool_mace_0o: Optional[torch.Tensor] = None       # (N, 64) fp32
        self.pool_mace_meta_0e: Optional[torch.Tensor] = None  # (N, 2) fp32
        self.pool_elem_hist: Optional[torch.Tensor] = None     # (N, 16) fp16
        self.pool_has_mace: Optional[torch.Tensor] = None      # (N,) uint8

        self.pool_aim_mid_to_idx: Dict[str, int] = {}
        self.pool_aim_cid_to_idx: Dict[int, int] = {}
        self.pool_aim_0e: Optional[torch.Tensor] = None        # (N, 512) fp16
        self.pool_aim_scalars: Optional[torch.Tensor] = None   # (N, 7) fp32
        self.pool_has_aim: Optional[torch.Tensor] = None       # (N,) uint8

        self.pool_uni_mid_to_idx: Dict[str, int] = {}
        self.pool_uni_cid_to_idx: Dict[int, int] = {}
        self.pool_unimol_0e: Optional[torch.Tensor] = None     # (N, 2*D_uni) fp16
        self.pool_has_unimol: Optional[torch.Tensor] = None    # (N,) uint8
        self.pool_unimol_dim: int = 0

        # Tier-2: K=8 multi-conformer chiral descriptors (h_rigid, h_global, q_shell, psi_2hop)
        self.chiral_k8: Dict[str, Dict[str, Any]] = {}

        # Tier-3: Target ESM-2 + PubChemDeBERTa bioassay + Train-fit TF-IDF 4096
        self.target_esm2: Dict[str, torch.Tensor] = {}
        self.target_esm2_dim: int = 0
        self.assay_bio: Dict[str, torch.Tensor] = {}
        self.assay_bio_dim: int = 0
        self.assay_tfidf: Optional[Any] = None  # AssayTfidfVectorizer
        self.assay_bow_dim: int = 2048
        self._mol_smiles: Dict[str, str] = {}

    def _ensure(self, mol_id: str) -> Dict[str, Any]:
        if mol_id not in self.entries:
            self.entries[mol_id] = {"mol_id": mol_id}
        return self.entries[mol_id]

    def load_molecules_jsonl(
        self,
        data_dir: Path,
        benchmarks: Sequence[str],
        *,
        skip_fsmol_coords_if_indexed: bool = False,
    ) -> int:
        loaded = 0
        seen_paths: set[Path] = set()
        for raw_bm in benchmarks:
            for dname in dict.fromkeys((raw_bm, canonical_benchmark(raw_bm))):
                bm_dir = Path(data_dir) / dname
                idx_pt = bm_dir / "mol_index.pt"
                # Memory-lean fast path for 240k fsmol_zeroshot when Tier-1B pooled tables are used!
                if (
                    skip_fsmol_coords_if_indexed
                    and canonical_benchmark(dname) == "fsmol_zeroshot"
                    and idx_pt.exists()
                    and idx_pt not in seen_paths
                ):
                    seen_paths.add(idx_pt)
                    blob = torch.load(idx_pt, map_location="cpu", weights_only=False)
                    for mid, csmi in zip(blob.get("mol_ids", []), blob.get("canonical_smiles", [])):
                        mid_s = str(mid)
                        csmi_s = str(csmi or "")
                        self._mol_smiles[mid_s] = csmi_s
                        e = self._ensure(mid_s)
                        e["canonical_smiles"] = csmi_s
                        e["smiles"] = csmi_s
                        loaded += 1
                    logger.info(
                        "Fast-loaded %d molecule index entries from %s (skipping 3D coords for Tier-1B pooled mode).",
                        loaded,
                        idx_pt,
                    )
                    break

                p = bm_dir / "molecules.jsonl"
                if p.exists() and p not in seen_paths:
                    seen_paths.add(p)
                    with open(p, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line:
                                continue
                            rec = json.loads(line)
                            mid = str(rec["mol_id"])
                            e = self._ensure(mid)
                            z_list = rec.get("atomic_numbers") or []
                            c_list = rec.get("coords") or []
                            if z_list and c_list and bool(rec.get("has_3d", True)):
                                e["z"] = torch.tensor(z_list, dtype=torch.long)
                                e["pos"] = torch.tensor(c_list, dtype=torch.float32)
                            csmi = str(rec.get("canonical_smiles") or rec.get("smiles") or "")
                            e["canonical_smiles"] = csmi
                            e["smiles"] = str(rec.get("smiles") or csmi)
                            self._mol_smiles[mid] = csmi
                            loaded += 1
                    break
        return loaded

    def load_target_esm2(self, cache_dir: Optional[Path]) -> int:
        """Load cached ESM-2 protein target embeddings (`targets_esm2.pt`) if present."""
        if cache_dir is None or not Path(cache_dir).exists():
            return 0
        cdir = Path(cache_dir)
        loaded = 0
        cand_files = sorted(
            [p for p in cdir.rglob("*.pt") if "esm2" in p.name.lower() or "targets_esm" in p.name.lower()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for pt_path in cand_files:
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                logger.warning("Skipping unreadable ESM-2 target cache %s: %s", pt_path, exc)
                continue
            if not isinstance(blob, dict):
                continue
            t_dict = blob.get("molecules") if isinstance(blob.get("molecules"), dict) else blob
            if not isinstance(t_dict, dict):
                continue
            for tid, feat in t_dict.items():
                if not isinstance(feat, dict):
                    continue
                if feat.get("valid", True) is False:
                    continue
                tv = feat.get("esm2")
                if isinstance(tv, torch.Tensor) and tv.numel() > 0:
                    vec = tv.detach().cpu().float().reshape(-1)
                    if str(tid) not in self.target_esm2:
                        self.target_esm2[str(tid)] = vec
                        self.target_esm2_dim = int(vec.shape[0])
                        loaded += 1
        if loaded:
            logger.info("Loaded %d ESM-2 target protein embeddings (dim=%d).", loaded, self.target_esm2_dim)
        return loaded

    def get_target_esm2(self, target_chembl_id: str) -> Optional[torch.Tensor]:
        if not target_chembl_id:
            return None
        return self.target_esm2.get(str(target_chembl_id).strip())

    def load_assay_bio(self, cache_dir: Optional[Path], *, disabled: bool = False) -> int:
        """Load cached `PubChemDeBERTa` bioassay embeddings (`assays_pubchemdeberta.pt`) if present."""
        if disabled or cache_dir is None or not Path(cache_dir).exists():
            return 0
        cdir = Path(cache_dir)
        cand_files = sorted(
            [p for p in cdir.rglob("*.pt") if "pubchemdeberta" in p.name.lower() or "assay_bio" in p.name.lower()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for pt_path in cand_files:
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                logger.warning("Skipping unreadable PubChemDeBERTa cache %s: %s", pt_path, exc)
                continue
            if not isinstance(blob, dict) or not isinstance(blob.get("embeddings"), dict):
                continue
            embs = blob["embeddings"]
            cnt = 0
            for k, v in embs.items():
                if isinstance(v, torch.Tensor) and v.numel() > 0:
                    ks = sys.intern(str(k).strip())
                    if ks not in self.assay_bio:
                        self.assay_bio[ks] = v.detach().cpu()
                        self.assay_bio_dim = int(v.numel())
                        cnt += 1
            if cnt > 0:
                logger.info(
                    "Loaded %d PubChemDeBERTa bioassay embeddings (dim=%d, model=%s) from %s.",
                    cnt,
                    self.assay_bio_dim,
                    blob.get("model_name", "?"),
                    pt_path,
                )
                return cnt
        return 0

    def get_assay_bio(self, span1_text: str, raw_assay_text: str = "") -> Optional[torch.Tensor]:
        if not self.assay_bio:
            return None
        s1 = str(span1_text or "").strip()
        if s1 and s1 in self.assay_bio:
            return self.assay_bio[s1].float()
        raw = str(raw_assay_text or "").strip()
        if raw and raw in self.assay_bio:
            return self.assay_bio[raw].float()
        return None

    def load_assay_tfidf(self, cache_dir: Optional[Path]) -> bool:
        """Load train-fit 4,096-d sublinear TF-IDF vectorizer (`assay_tfidf_4096.pt`) if present."""
        if cache_dir is None or not Path(cache_dir).exists():
            return False
        from quvis_pharm.pooling import AssayTfidfVectorizer

        cdir = Path(cache_dir)
        cand_files = sorted(
            [p for p in cdir.rglob("*.pt") if "assay_tfidf" in p.name.lower()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for pt_path in cand_files:
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
                if isinstance(blob, dict) and "idf" in blob and "dim" in blob:
                    self.assay_tfidf = AssayTfidfVectorizer.from_state_dict(blob)
                    self.assay_bow_dim = int(self.assay_tfidf.dim)
                    logger.info("Loaded train-fit AssayTfidfVectorizer (dim=%d) from %s.", self.assay_bow_dim, pt_path)
                    return True
            except Exception as exc:
                logger.warning("Skipping unreadable TF-IDF cache %s: %s", pt_path, exc)
        return False

    def compute_assay_bow(self, assay_text: str) -> torch.Tensor:
        if self.assay_tfidf is not None:
            return torch.from_numpy(self.assay_tfidf.transform(assay_text))
        return torch.from_numpy(compute_hashed_assay_bow(assay_text, dim=int(self.assay_bow_dim)))

    def load_fp2d_v6(self, cache_dir: Optional[Path]) -> int:
        """Load Tier-1A deduplicated `4,295-d fp16` `fp2d_v6_nonchiral.pt` + `.npy` if present."""
        if cache_dir is None or not Path(cache_dir).exists():
            return 0
        cdir = Path(cache_dir)
        cands = sorted(
            [p for p in cdir.rglob("fp2d_v6*.pt")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for pt_path in cands:
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
                if not isinstance(blob, dict) or str(blob.get("encoder") or "") != "fp2d_v6_nonchiral":
                    continue
                npy_name = str(blob.get("npy_file") or pt_path.with_suffix(".npy").name)
                npy_path = pt_path.parent / npy_name
                if not npy_path.exists():
                    continue
                # Memory-map read-only when on local filesystem (instant <0.1s, zero copy!)
                mat = np.load(npy_path, mmap_mode="r")
                self.fp2d_v6_mat = mat
                self.fp2d_v6_dim = int(mat.shape[1])
                self.fp2d_v6_smi_to_idx = {str(k): int(v) for k, v in (blob.get("smiles_to_idx") or {}).items()}
                self.fp2d_v6_mol_to_idx = {str(k): int(v) for k, v in (blob.get("mol_id_to_idx") or {}).items()}
                for mid_k, idx_v in self.fp2d_v6_mol_to_idx.items():
                    cid = _extract_compound_idx_from_id(mid_k)
                    if cid is not None and cid not in self.fp2d_v6_cid_to_idx:
                        self.fp2d_v6_cid_to_idx[cid] = idx_v
                if isinstance(blob.get("physchem_median"), torch.Tensor):
                    self.fp2d_v6_physchem_median = blob["physchem_median"].detach().cpu().numpy().astype(np.float32)
                if isinstance(blob.get("physchem_scale"), torch.Tensor):
                    self.fp2d_v6_physchem_scale = blob["physchem_scale"].detach().cpu().numpy().astype(np.float32)
                logger.info(
                    "Loaded Tier-1A fp2d_v6 table (%d unique x %d fp16, %d mol_ids) from %s",
                    mat.shape[0],
                    mat.shape[1],
                    len(self.fp2d_v6_mol_to_idx),
                    pt_path,
                )
                return len(self.fp2d_v6_mol_to_idx)
            except Exception as exc:
                logger.warning("Skipping unreadable fp2d_v6 cache %s: %s", pt_path, exc)
        return 0

    def lookup_fp2d_v6_idx(self, mol_id: str, canonical_smiles: str = "") -> int:
        if self.fp2d_v6_mat is None:
            return -1
        idx = self.fp2d_v6_mol_to_idx.get(mol_id)
        if idx is not None:
            return idx
        cid = _extract_compound_idx_from_id(mol_id)
        if cid is not None and cid in self.fp2d_v6_cid_to_idx:
            return self.fp2d_v6_cid_to_idx[cid]
        csmi = canonical_smiles or self._mol_smiles.get(mol_id, "")
        if csmi and csmi in self.fp2d_v6_smi_to_idx:
            return self.fp2d_v6_smi_to_idx[csmi]
        return -1

    def load_pooled_quantum_caches(self, cache_dir: Optional[Path], *, arm: str = "quantum_vision") -> int:
        """Load Tier-1B flat pooled MACE / AIMNet2 / Uni-Mol2 caches (`*_pooled.pt`) if present."""
        if cache_dir is None or not Path(cache_dir).exists():
            return 0
        needed = _needed_encoders_for_arm(arm)
        if not needed:
            return 0
        cdir = Path(cache_dir)
        loaded_files = 0
        pt_files = sorted(
            [p for p in cdir.rglob("*.pt") if "pooled" in p.name.lower()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for pt_path in pt_files:
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                logger.warning("Skipping unreadable pooled cache %s: %s", pt_path, exc)
                continue
            if not isinstance(blob, dict):
                continue
            fmt = str(blob.get("format") or "")
            mids = [str(x) for x in (blob.get("mol_ids") or [])]
            if not mids:
                continue
            if fmt == "tier1b_mace_pooled" and "mace" in needed and self.pool_mace_0e is None:
                self.pool_mace_0e = blob["mace_0e"]
                self.pool_mace_0o = blob["mace_0o"]
                self.pool_mace_meta_0e = blob["mace_meta_0e"]
                self.pool_elem_hist = blob["elem_hist"]
                self.pool_has_mace = blob["has_mace"]
                self.pool_mace_mid_to_idx = {mid: i for i, mid in enumerate(mids)}
                for i, mid in enumerate(mids):
                    cid = _extract_compound_idx_from_id(mid)
                    if cid is not None and cid not in self.pool_mace_cid_to_idx:
                        self.pool_mace_cid_to_idx[cid] = i
                loaded_files += 1
                logger.info("Loaded Tier-1B pooled MACE (%d mols, valid=%d) from %s", len(mids), int(self.pool_has_mace.sum().item()), pt_path)
            elif fmt == "tier1b_aimnet2_pooled" and "aimnet2" in needed and self.pool_aim_0e is None:
                self.pool_aim_0e = blob["aim_0e"]
                self.pool_aim_scalars = blob["aim_scalars"]
                self.pool_has_aim = blob["has_aim"]
                self.pool_aim_mid_to_idx = {mid: i for i, mid in enumerate(mids)}
                for i, mid in enumerate(mids):
                    cid = _extract_compound_idx_from_id(mid)
                    if cid is not None and cid not in self.pool_aim_cid_to_idx:
                        self.pool_aim_cid_to_idx[cid] = i
                loaded_files += 1
                logger.info("Loaded Tier-1B pooled AIMNet2 (%d mols, valid=%d) from %s", len(mids), int(self.pool_has_aim.sum().item()), pt_path)
            elif fmt == "tier1b_unimol_pooled" and "unimol2" in needed and self.pool_unimol_0e is None:
                self.pool_unimol_0e = blob["unimol_0e"]
                self.pool_has_unimol = blob["has_unimol"]
                self.pool_unimol_dim = int(self.pool_unimol_0e.shape[-1])
                self.pool_uni_mid_to_idx = {mid: i for i, mid in enumerate(mids)}
                for i, mid in enumerate(mids):
                    cid = _extract_compound_idx_from_id(mid)
                    if cid is not None and cid not in self.pool_uni_cid_to_idx:
                        self.pool_uni_cid_to_idx[cid] = i
                loaded_files += 1
                logger.info("Loaded Tier-1B pooled Uni-Mol (%d mols, dim=%d, valid=%d) from %s", len(mids), self.pool_unimol_dim, int(self.pool_has_unimol.sum().item()), pt_path)
        return loaded_files

    def load_chiral_k8(self, cache_dir: Optional[Path]) -> int:
        """Load Tier-2 multi-conformer K=8 chiral descriptors (`chiral_k8*.pt`) if present."""
        if cache_dir is None or not Path(cache_dir).exists():
            return 0
        cdir = Path(cache_dir)
        cands = sorted(
            [p for p in cdir.rglob("*chiral_k8*.pt")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        loaded = 0
        for pt_path in cands:
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
                if not isinstance(blob, dict):
                    continue
                mols = blob.get("molecules") if isinstance(blob.get("molecules"), dict) else blob
                if not isinstance(mols, dict):
                    continue
                for mid, d in mols.items():
                    if isinstance(d, dict) and str(mid) not in self.chiral_k8:
                        self.chiral_k8[str(mid)] = d
                        loaded += 1
                if loaded > 0:
                    logger.info("Loaded %d K=8 multi-conformer chiral descriptors from %s.", loaded, pt_path)
                    break
            except Exception as exc:
                logger.warning("Skipping unreadable chiral_k8 cache %s: %s", pt_path, exc)
        return loaded

    @property
    def has_tier1b_pooled(self) -> bool:
        return (
            self.pool_mace_0e is not None
            or self.pool_aim_0e is not None
            or self.pool_unimol_0e is not None
            or self.fp2d_v6_mat is not None
        )

    def gather_tier1b_batch(self, mol_ids: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
        """Fast vectorized Tier-1A + Tier-1B gather for `B` molecule IDs (Stage-1 & Stage-1B fast path!)."""
        B = len(mol_ids)
        fp_d = self.fp2d_v6_dim if self.fp2d_v6_mat is not None else 2215
        uni_d = self.pool_unimol_dim if self.pool_unimol_dim > 0 else 1024

        fp2d = torch.zeros((B, fp_d), dtype=torch.float32)
        has_2d = torch.zeros((B,), dtype=torch.float32)
        mace_0e = torch.zeros((B, 960), dtype=torch.float32)
        mace_0o = torch.zeros((B, 64), dtype=torch.float32)
        mace_meta_0e = torch.zeros((B, 2), dtype=torch.float32)
        elem_hist = torch.zeros((B, 16), dtype=torch.float32)
        has_mace = torch.zeros((B,), dtype=torch.float32)
        aim_0e = torch.zeros((B, 512), dtype=torch.float32)
        aim_scalars = torch.zeros((B, 7), dtype=torch.float32)
        has_aim = torch.zeros((B,), dtype=torch.float32)
        unimol_0e = torch.zeros((B, uni_d), dtype=torch.float32)
        has_unimol = torch.zeros((B,), dtype=torch.float32)

        # Vectorized Tier-1A fp2d gather
        if self.fp2d_v6_mat is not None:
            fp_rows: List[int] = []
            fp_dst: List[int] = []
            for b, mid in enumerate(mol_ids):
                idx = self.lookup_fp2d_v6_idx(mid)
                if idx >= 0:
                    fp_rows.append(idx)
                    fp_dst.append(b)
            if fp_rows:
                arr_sub = np.asarray(self.fp2d_v6_mat[fp_rows], dtype=np.float32)
                dst_t = torch.tensor(fp_dst, dtype=torch.long)
                fp2d[dst_t] = torch.from_numpy(arr_sub)
                has_2d[dst_t] = 1.0
        else:
            for b, mid in enumerate(mol_ids):
                ent = self.entries.get(mid)
                if ent is not None and isinstance(ent.get("fp_2d"), torch.Tensor):
                    fv = ent["fp_2d"].float().reshape(-1)
                    n_c = min(fv.numel(), fp_d)
                    fp2d[b, :n_c] = fv[:n_c]
                    if float(fv.abs().max().item()) > 0.0:
                        has_2d[b] = 1.0

        # Vectorized Tier-1B MACE gather
        if self.pool_mace_0e is not None and self.pool_has_mace is not None:
            m_src: List[int] = []
            m_dst: List[int] = []
            for b, mid in enumerate(mol_ids):
                idx = self.pool_mace_mid_to_idx.get(mid)
                if idx is None:
                    cid = _extract_compound_idx_from_id(mid)
                    if cid is not None:
                        idx = self.pool_mace_cid_to_idx.get(cid)
                if idx is not None and int(self.pool_has_mace[idx].item()) > 0:
                    m_src.append(idx)
                    m_dst.append(b)
            if m_src:
                s_t = torch.tensor(m_src, dtype=torch.long)
                d_t = torch.tensor(m_dst, dtype=torch.long)
                mace_0e[d_t] = self.pool_mace_0e[s_t].float()
                assert self.pool_mace_0o is not None and self.pool_mace_meta_0e is not None and self.pool_elem_hist is not None
                mace_0o[d_t] = self.pool_mace_0o[s_t].float()
                mace_meta_0e[d_t] = self.pool_mace_meta_0e[s_t].float()
                elem_hist[d_t] = self.pool_elem_hist[s_t].float()
                has_mace[d_t] = 1.0

        # Vectorized Tier-1B AIMNet2 gather
        if self.pool_aim_0e is not None and self.pool_has_aim is not None:
            a_src: List[int] = []
            a_dst: List[int] = []
            for b, mid in enumerate(mol_ids):
                idx = self.pool_aim_mid_to_idx.get(mid)
                if idx is None:
                    cid = _extract_compound_idx_from_id(mid)
                    if cid is not None:
                        idx = self.pool_aim_cid_to_idx.get(cid)
                if idx is not None and int(self.pool_has_aim[idx].item()) > 0:
                    a_src.append(idx)
                    a_dst.append(b)
            if a_src:
                s_t = torch.tensor(a_src, dtype=torch.long)
                d_t = torch.tensor(a_dst, dtype=torch.long)
                assert self.pool_aim_scalars is not None
                aim_0e[d_t] = self.pool_aim_0e[s_t].float()
                aim_scalars[d_t] = self.pool_aim_scalars[s_t].float()
                has_aim[d_t] = 1.0

        # Vectorized Tier-1B Uni-Mol gather
        if self.pool_unimol_0e is not None and self.pool_has_unimol is not None:
            u_src: List[int] = []
            u_dst: List[int] = []
            for b, mid in enumerate(mol_ids):
                idx = self.pool_uni_mid_to_idx.get(mid)
                if idx is None:
                    cid = _extract_compound_idx_from_id(mid)
                    if cid is not None:
                        idx = self.pool_uni_cid_to_idx.get(cid)
                if idx is not None and int(self.pool_has_unimol[idx].item()) > 0:
                    u_src.append(idx)
                    u_dst.append(b)
            if u_src:
                s_t = torch.tensor(u_src, dtype=torch.long)
                d_t = torch.tensor(u_dst, dtype=torch.long)
                unimol_0e[d_t] = self.pool_unimol_0e[s_t].float()
                has_unimol[d_t] = 1.0

        def _mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device, non_blocking=True) if device.type != "cpu" else t

        return {
            "fp2d": _mv(fp2d),
            "has_2d": _mv(has_2d),
            "mace_0e": _mv(mace_0e),
            "mace_0o": _mv(mace_0o),
            "mace_meta_0e": _mv(mace_meta_0e),
            "elem_hist": _mv(elem_hist),
            "has_mace": _mv(has_mace),
            "aim_0e": _mv(aim_0e),
            "aim_scalars": _mv(aim_scalars),
            "has_aim": _mv(has_aim),
            "unimol_0e": _mv(unimol_0e),
            "has_unimol": _mv(has_unimol),
        }

    def ensure_fp2d(self, cache_dir: Optional[Path], *, arm: str = "quantum_vision") -> int:
        """Load Tier-1A `fp2d_v6_nonchiral.pt` (4,295-d) if present, else fallback to legacy `fp2d_nonchiral.pt` (2,215-d)."""
        if arm != "quantum_vision":
            return 0
        if self.load_fp2d_v6(cache_dir) > 0:
            return len(self.fp2d_v6_mol_to_idx)
        if not self.entries:
            return 0
        from quvis_pharm.baselines import compute_2d_fingerprint

        fp_path = (Path(cache_dir) / "fp2d_nonchiral.pt") if cache_dir is not None else None
        disk_map: Dict[str, torch.Tensor] = {}
        if fp_path is not None and fp_path.exists():
            try:
                blob = torch.load(fp_path, map_location="cpu", weights_only=False)
                if isinstance(blob, dict) and str(blob.get("encoder") or "fp2d_nonchiral") == "fp2d_nonchiral":
                    raw_m = blob.get("molecules") if isinstance(blob.get("molecules"), dict) else blob
                    if isinstance(raw_m, dict):
                        disk_map = {
                            str(k): v.detach().cpu()
                            for k, v in raw_m.items()
                            if isinstance(v, torch.Tensor) and v.numel() == 2215
                        }
            except Exception as exc:
                logger.warning("Could not read cached fp2d %s (%s); recomputing.", fp_path, exc)

        populated = 0
        newly_computed = 0
        smi_cache: Dict[str, torch.Tensor] = {}
        for mid, entry in self.entries.items():
            if isinstance(entry.get("fp_2d"), torch.Tensor) and entry["fp_2d"].numel() == 2215:
                populated += 1
                continue
            cached_t = disk_map.get(mid)
            if cached_t is not None and cached_t.numel() == 2215:
                entry["fp_2d"] = cached_t.to(torch.float16)
                populated += 1
                continue
            smi = str(entry.get("canonical_smiles") or "").strip()
            if not smi:
                continue
            if any(ch in smi for ch in ("@", "/", "\\")):
                try:
                    from rdkit import Chem

                    m_tmp = Chem.MolFromSmiles(smi)
                    if m_tmp is not None:
                        smi = Chem.MolToSmiles(m_tmp, canonical=True, isomericSmiles=False)
                except Exception:
                    pass
            if smi not in smi_cache:
                arr = compute_2d_fingerprint(smi, use_chirality=False)
                if float(np.abs(arr).max()) <= 0.0:
                    continue
                smi_cache[smi] = torch.from_numpy(arr).to(torch.float16)
            t_fp = smi_cache[smi]
            entry["fp_2d"] = t_fp
            disk_map[mid] = t_fp
            populated += 1
            newly_computed += 1

        if newly_computed > 0 and fp_path is not None:
            try:
                fp_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_torch_save(fp_path, {"encoder": "fp2d_nonchiral", "dim": 2215, "molecules": disk_map})
                logger.info(
                    "Computed & cached %d strictly non-chiral 0e fp_2d descriptors (%d total) -> %s",
                    newly_computed,
                    populated,
                    fp_path,
                )
            except Exception as exc:
                logger.warning("Could not save fp2d cache to %s: %s", fp_path, exc)
        elif populated > 0:
            logger.info("Loaded %d cached strictly non-chiral 0e fp_2d descriptors for arm=%s.", populated, arm)
        return populated

    def load_cache_dir(
        self,
        cache_dir: Optional[Path],
        benchmarks: Sequence[str],
        *,
        arm: str = "quantum_vision",
        disable_pubchemdeberta: bool = False,
    ) -> int:
        if arm == "quantum_vision":
            self.ensure_fp2d(cache_dir, arm=arm)
        if cache_dir is None or not Path(cache_dir).exists():
            return 0
        self.load_target_esm2(cache_dir)
        self.load_assay_bio(cache_dir, disabled=disable_pubchemdeberta)
        self.load_assay_tfidf(cache_dir)
        self.load_pooled_quantum_caches(cache_dir, arm=arm)
        self.load_chiral_k8(cache_dir)
        needed = _needed_encoders_for_arm(arm)
        if not needed:
            return 0
        cdir = Path(cache_dir)
        bm_tokens = {canonical_benchmark(b) for b in benchmarks} | {b.lower() for b in benchmarks}
        merged_count = 0

        # Sort newest mtime first so updated caches win over stale .pt files
        pt_files = sorted(cdir.rglob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        for pt_path in pt_files:
            if not _file_matches_encoder(pt_path.name, needed):
                continue
            low = pt_path.name.lower()
            # When Tier-1B pooled tables are already loaded for fsmol_zeroshot, skip huge legacy per-atom
            # fsmol_zeroshot_*.pt files to stay strictly under 5.85 GB CPU RAM!
            if (
                "fsmol_zeroshot" in low
                and "stereo" not in low
                and "support" not in low
                and (
                    ("mace" in low and self.pool_mace_0e is not None)
                    or ("aimnet" in low and self.pool_aim_0e is not None)
                    or ("unimol" in low and self.pool_unimol_0e is not None)
                )
            ):
                logger.info("Skipping legacy per-atom %s (Tier-1B pooled table already loaded).", pt_path.name)
                continue
            if (
                bm_tokens
                and not any(tok in low for tok in bm_tokens)
                and "all" not in low
                and "merged" not in low
                and "support_l0" not in low
            ):
                continue
            try:
                blob = torch.load(pt_path, map_location="cpu", weights_only=False)
            except Exception as exc:
                logger.warning("Skipping unreadable cache %s: %s", pt_path, exc)
                continue
            if not isinstance(blob, dict):
                continue
            enc_name = str(blob.get("encoder", "")).lower()
            mols_dict = blob.get("molecules") if isinstance(blob.get("molecules"), dict) else blob
            if not isinstance(mols_dict, dict):
                continue

            for mid, feat in mols_dict.items():
                if not isinstance(feat, dict):
                    continue
                if feat.get("valid", True) is False:
                    # Skip explicitly invalid all-zero fallback entries!
                    continue
                if self.entries and str(mid) not in self.entries:
                    continue
                e = self._ensure(str(mid))
                is_mace = ("mace" in enc_name) or ("mace" in low)
                is_pet = ("pet" in enc_name) or ("rho" in low)
                is_unimol = ("unimol" in enc_name) or ("unimol" in low)
                is_aimnet = ("aimnet" in enc_name) or ("aimnet" in low)

                def _get_t(key: str) -> Optional[torch.Tensor]:
                    val = feat.get(key)
                    return val.detach().cpu() if isinstance(val, torch.Tensor) else None

                if is_mace:
                    for src_k, dst_k in (
                        ("mace_l0", "mace_l0"),
                        ("h_l0", "mace_l0"),
                        ("mace_l1", "mace_l1"),
                        ("h_l1", "mace_l1"),
                        ("mace_l2", "mace_l2"),
                        ("h_l2", "mace_l2"),
                        ("mace_l0_final", "mace_l0_final"),
                        ("h_final_l0", "mace_l0_final"),
                        ("mace_forces_norm", "mace_forces_norm"),
                        ("forces_norm", "mace_forces_norm"),
                        ("mace_energy", "mace_energy"),
                        ("energy", "mace_energy"),
                    ):
                        tv = _get_t(src_k)
                        if tv is not None and dst_k not in e:
                            e[dst_k] = tv
                elif is_unimol:
                    for src_k, dst_k in (
                        ("unimol_atom", "unimol_atom"),
                        ("atom_repr", "unimol_atom"),
                        ("h_l0", "unimol_atom"),
                        ("unimol_mol", "unimol_mol"),
                        ("mol_repr", "unimol_mol"),
                        ("cls", "unimol_mol"),
                    ):
                        tv = _get_t(src_k)
                        if tv is not None and dst_k not in e:
                            e[dst_k] = tv
                elif is_aimnet:
                    for src_k, dst_k in (
                        ("aim", "aim"),
                        ("aimnet_aim", "aim"),
                        ("charges", "charges"),
                        ("aimnet_charges", "charges"),
                        ("local_dipole", "local_dipole"),
                        ("dipole", "dipole"),
                        ("aimnet_dipole", "dipole"),
                        ("energy", "aimnet_energy"),
                    ):
                        tv = _get_t(src_k)
                        if tv is not None:
                            # Newest AIMNet2 file sets/overrides physical dipole (never let an older AIMNet2 file overwrite a newer one!)
                            if dst_k == "dipole":
                                if not e.get("_dipole_from_aimnet", False):
                                    e[dst_k] = tv
                                    e["_dipole_from_aimnet"] = True
                            elif dst_k not in e:
                                e[dst_k] = tv
                elif is_pet:
                    for src_k, dst_k in (
                        ("rho_l0", "rho_l0"),
                        ("h_l0", "rho_l0"),
                        ("rho_l1", "rho_l1"),
                        ("h_l1", "rho_l1"),
                        ("rho_l2", "rho_l2"),
                        ("h_l2", "rho_l2"),
                        ("rho_power", "rho_power"),
                        ("rho_pseudoscalars", "rho_pseudoscalars"),
                        ("dipole", "pet_rho_dipole"),
                    ):
                        tv = _get_t(src_k)
                        if tv is not None and dst_k not in e:
                            e[dst_k] = tv
                    # Only fall back to PET-rho dipole if AIMNet2 physical dipole is absent
                    if "dipole" not in e and "pet_rho_dipole" in e:
                        e["dipole"] = e["pet_rho_dipole"]
                else:
                    for k, v in feat.items():
                        if k in ("mol_id", "smiles", "canonical_smiles", "coords", "pos", "valid"):
                            continue
                        if isinstance(v, torch.Tensor) and k not in e:
                            e[k] = v.detach().cpu()
                        elif isinstance(v, (int, float)) and k not in e:
                            e[k] = v
                merged_count += 1
        logger.info("Loaded encoder cache features (%d molecule-encoder merges) for arm=%s.", merged_count, arm)
        return merged_count

    def get(self, mol_id: str) -> Dict[str, Any]:
        mid = str(mol_id)
        base = self.entries.get(mid)
        needs_merge = (
            self.fp2d_v6_mat is not None
            or self.pool_mace_0e is not None
            or self.pool_aim_0e is not None
            or self.pool_unimol_0e is not None
            or mid in self.chiral_k8
        )
        if not needs_merge:
            return base if base is not None else {"mol_id": mid}

        out: Dict[str, Any] = dict(base) if base is not None else {"mol_id": mid}
        csmi = str(out.get("canonical_smiles") or self._mol_smiles.get(mid) or "")
        if "fp_2d" not in out and self.fp2d_v6_mat is not None:
            fidx = self.lookup_fp2d_v6_idx(mid, csmi)
            if fidx >= 0:
                out["fp_2d"] = torch.from_numpy(np.array(self.fp2d_v6_mat[fidx], dtype=np.float16, copy=True))
                out["_fp2d_idx"] = int(fidx)

        cid = _extract_compound_idx_from_id(mid)
        if "mace_0e" not in out and self.pool_mace_0e is not None and self.pool_has_mace is not None:
            midx = self.pool_mace_mid_to_idx.get(mid)
            if midx is None and cid is not None:
                midx = self.pool_mace_cid_to_idx.get(cid)
            if midx is not None and int(self.pool_has_mace[midx].item()) > 0:
                assert self.pool_mace_0o is not None and self.pool_mace_meta_0e is not None and self.pool_elem_hist is not None
                out["mace_0e"] = self.pool_mace_0e[midx]
                out["mace_0o"] = self.pool_mace_0o[midx]
                out["mace_meta_0e"] = self.pool_mace_meta_0e[midx]
                out["elem_hist"] = self.pool_elem_hist[midx]
                out["has_mace"] = 1.0

        if "aim_0e" not in out and self.pool_aim_0e is not None and self.pool_has_aim is not None:
            aidx = self.pool_aim_mid_to_idx.get(mid)
            if aidx is None and cid is not None:
                aidx = self.pool_aim_cid_to_idx.get(cid)
            if aidx is not None and int(self.pool_has_aim[aidx].item()) > 0:
                assert self.pool_aim_scalars is not None
                out["aim_0e"] = self.pool_aim_0e[aidx]
                out["aim_scalars"] = self.pool_aim_scalars[aidx]
                out["has_aim"] = 1.0

        if "unimol_0e" not in out and self.pool_unimol_0e is not None and self.pool_has_unimol is not None:
            uidx = self.pool_uni_mid_to_idx.get(mid)
            if uidx is None and cid is not None:
                uidx = self.pool_uni_cid_to_idx.get(cid)
            if uidx is not None and int(self.pool_has_unimol[uidx].item()) > 0:
                out["unimol_0e"] = self.pool_unimol_0e[uidx]
                out["has_unimol"] = 1.0

        k8 = self.chiral_k8.get(mid)
        if k8 is not None:
            out["chiral_k8"] = k8
            for k_c, v_c in k8.items():
                if k_c not in out:
                    out[k_c] = v_c
        return out

    def infer_feature_dims(self) -> FeatureDims:
        fdims = FeatureDims(
            has_unimol=False,
            has_mace_l0=False,
            has_mace_l1=False,
            has_mace_l2=False,
            has_mace_final=False,
            has_rho_l0=False,
            has_rho_l1=False,
            has_rho_l2=False,
            has_aimnet=False,
            has_forces=False,
            has_dipole=False,
            has_fp2d=False,
            has_assay_bio=False,
            has_pooled_quantum=False,
        )
        if self.fp2d_v6_mat is not None and self.fp2d_v6_dim > 0:
            fdims.fp2d_dim = int(self.fp2d_v6_dim)
            fdims.has_fp2d = True
        if self.pool_mace_0e is not None:
            fdims.has_mace_l0 = True
            fdims.has_mace_l1 = True
            fdims.has_mace_final = True
            fdims.has_pooled_quantum = True
        if self.pool_aim_0e is not None:
            fdims.has_aimnet = True
            fdims.has_dipole = True
            fdims.has_pooled_quantum = True
        if self.pool_unimol_0e is not None and self.pool_unimol_dim > 0:
            fdims.has_unimol = True
            fdims.unimol_pool_dim = int(self.pool_unimol_dim)
            fdims.unimol_atom = int(self.pool_unimol_dim // 2)
            fdims.unimol_mol = int(self.pool_unimol_dim // 2)
            fdims.has_pooled_quantum = True

        # Infer actual per-atom dims independently of Tier-1B pooled flags so Tier-2 chiral tensors match!
        seen_atom_unimol = False
        seen_atom_unimol_mol = False
        seen_atom_mace_l0 = False
        seen_atom_mace_l1 = False
        seen_atom_mace_l2 = False
        seen_atom_mace_final = False
        seen_atom_aim = False

        for e in self.entries.values():
            if isinstance(e.get("fp_2d"), torch.Tensor) and e["fp_2d"].numel() > 0 and not fdims.has_fp2d:
                fdims.fp2d_dim = int(e["fp_2d"].numel())
                fdims.has_fp2d = True
            if isinstance(e.get("unimol_atom"), torch.Tensor) and not seen_atom_unimol:
                fdims.unimol_atom = int(e["unimol_atom"].shape[-1])
                if fdims.unimol_pool_dim <= 0:
                    fdims.unimol_pool_dim = int(fdims.unimol_atom * 2)
                fdims.has_unimol = True
                seen_atom_unimol = True
            if isinstance(e.get("unimol_mol"), torch.Tensor) and not seen_atom_unimol_mol:
                fdims.unimol_mol = int(e["unimol_mol"].shape[-1])
                fdims.has_unimol = True
                seen_atom_unimol_mol = True
            if isinstance(e.get("mace_l0"), torch.Tensor) and not seen_atom_mace_l0:
                fdims.mace_l0 = int(e["mace_l0"].shape[-1])
                fdims.has_mace_l0 = True
                seen_atom_mace_l0 = True
            if isinstance(e.get("mace_l1"), torch.Tensor) and not seen_atom_mace_l1:
                fdims.mace_l1 = int(e["mace_l1"].shape[1])
                fdims.has_mace_l1 = True
                seen_atom_mace_l1 = True
            if isinstance(e.get("mace_l2"), torch.Tensor) and not seen_atom_mace_l2:
                fdims.mace_l2 = int(e["mace_l2"].shape[1])
                fdims.has_mace_l2 = True
                seen_atom_mace_l2 = True
            if isinstance(e.get("mace_l0_final"), torch.Tensor) and not seen_atom_mace_final:
                fdims.mace_l0_final = int(e["mace_l0_final"].shape[-1])
                fdims.has_mace_final = True
                seen_atom_mace_final = True
            if isinstance(e.get("rho_l0"), torch.Tensor) and not fdims.has_rho_l0:
                fdims.rho_l0 = int(e["rho_l0"].shape[-1])
                fdims.has_rho_l0 = True
            if isinstance(e.get("rho_l1"), torch.Tensor) and not fdims.has_rho_l1:
                fdims.rho_l1 = int(e["rho_l1"].shape[1])
                fdims.has_rho_l1 = True
            if isinstance(e.get("rho_l2"), torch.Tensor) and not fdims.has_rho_l2:
                fdims.rho_l2 = int(e["rho_l2"].shape[1])
                fdims.has_rho_l2 = True
            if isinstance(e.get("aim"), torch.Tensor) and not seen_atom_aim:
                fdims.aimnet_aim = int(e["aim"].shape[-1])
                fdims.has_aimnet = True
                seen_atom_aim = True
            if isinstance(e.get("dipole"), torch.Tensor):
                fdims.has_dipole = True
            if isinstance(e.get("mace_forces_norm"), torch.Tensor):
                fdims.has_forces = True
        if self.target_esm2 and self.target_esm2_dim > 0:
            fdims.target_esm2_dim = int(self.target_esm2_dim)
            fdims.has_target_esm2 = True
        if self.assay_bio and self.assay_bio_dim > 0:
            fdims.assay_bio_dim = int(self.assay_bio_dim)
            fdims.has_assay_bio = True
        fdims.assay_bow_dim = int(self.assay_bow_dim)
        fdims.has_assay_bow = True
        return fdims


# ---------------------------------------------------------------------------
# Task Loader, Dataset, Collator & Assay-Aware Balanced Batch Sampler
# ---------------------------------------------------------------------------

def load_task_records(data_dir: Path, benchmarks: Sequence[str], split: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    loaded_paths: set[Path] = set()
    for raw_bm in benchmarks:
        for dname in dict.fromkeys((raw_bm, canonical_benchmark(raw_bm))):
            p = Path(data_dir) / dname / f"tasks_{split}.jsonl"
            if p.exists() and p not in loaded_paths:
                loaded_paths.add(p)
                with open(p, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        rec["benchmark"] = sys.intern(canonical_benchmark(rec.get("benchmark", raw_bm)))
                        if isinstance(rec.get("assay_text"), str):
                            rec["assay_text"] = sys.intern(rec["assay_text"])
                        if isinstance(rec.get("group_id"), str):
                            rec["group_id"] = sys.intern(rec["group_id"])
                        meta = rec.get("metadata")
                        if isinstance(meta, dict):
                            for mk in ("assay_chembl_id", "target_chembl_id"):
                                mv = meta.get(mk)
                                if isinstance(mv, str):
                                    meta[mk] = sys.intern(mv)
                        records.append(rec)
                break
    return records


def _assay_id_to_int(assay_str: str) -> int:
    if not assay_str:
        return 0
    h = hashlib.blake2b(assay_str.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


class QuantumMolDataset(Dataset):
    """Dataset yielding pharmacology task records + cached molecular feature dicts + ESM-2 + k-shot support."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        cache: FeatureCacheStore,
        *,
        prompt_mode: str = "with_smiles",
        mol_id_override: Optional[Sequence[List[str]]] = None,
        smiles_override: Optional[Sequence[str]] = None,
        assay_text_override: Optional[Sequence[str]] = None,
        target_id_override: Optional[Sequence[str]] = None,
        support_override: Optional[Sequence[Dict[str, Any]]] = None,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.cache = cache
        self.prompt_mode = prompt_mode
        self.mol_id_override = list(mol_id_override) if mol_id_override is not None else None
        self.smiles_override = list(smiles_override) if smiles_override is not None else None
        self.assay_text_override = list(assay_text_override) if assay_text_override is not None else None
        self.target_id_override = list(target_id_override) if target_id_override is not None else None
        self.support_override = list(support_override) if support_override is not None else None
        self.seed = int(seed)
        self._epoch_counter = 0
        self._bow_cache: Dict[str, torch.Tensor] = {}

    def set_epoch(self, epoch: int) -> None:
        self._epoch_counter = int(epoch)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        bm = canonical_benchmark(rec.get("benchmark", ""))
        meta = rec.get("metadata") or {}
        mol_ids = (
            list(self.mol_id_override[idx])
            if self.mol_id_override is not None
            else list(rec.get("mol_ids") or [])
        )
        mol_a = self.cache.get(str(mol_ids[0])) if len(mol_ids) >= 1 else {"mol_id": "missing_a"}
        mol_b = self.cache.get(str(mol_ids[1])) if len(mol_ids) >= 2 else None

        if self.prompt_mode == "mixed":
            # Dynamic per-epoch randomization (never frozen across epochs!) and pair-consistent
            # so matched (ab, ba) pairs always get identical prompt_mode within an epoch!
            key_str = str(meta.get("pair_id") or meta.get("assay_chembl_id") or idx)
            h_mix = int.from_bytes(
                hashlib.blake2b(f"{self.seed}:{self._epoch_counter}:{key_str}".encode("utf-8"), digest_size=4).digest(),
                "little",
            )
            resolved_pm = "with_smiles" if ((h_mix % 100) < 70) else "blind"
        else:
            resolved_pm = self.prompt_mode

        orig_assay_txt = str(rec.get("assay_text") or "")
        assay_txt = (
            str(self.assay_text_override[idx])
            if self.assay_text_override is not None
            else orig_assay_txt
        )
        target_chembl_id = (
            str(self.target_id_override[idx])
            if self.target_id_override is not None
            else str(meta.get("target_chembl_id") or "")
        )
        target_esm2 = self.cache.get_target_esm2(target_chembl_id)

        orig_non_iso = str(meta.get("non_isomeric_smiles") or mol_a.get("canonical_smiles") or "")
        active_non_iso = (
            str(self.smiles_override[idx])
            if self.smiles_override is not None
            else orig_non_iso
        )
        non_iso = "" if resolved_pm == "blind" else active_non_iso

        # Extract Span 2 question cleanly (backwards-compatible with v1/v2 records lacking question_*)
        q_raw = (
            str(rec.get("question_blind") or "")
            if resolved_pm == "blind"
            else str(rec.get("question_with_smiles") or "")
        )
        prompt_raw = (
            str(rec.get("prompt_blind") or rec.get("prompt") or "")
            if resolved_pm == "blind"
            else str(rec.get("prompt_with_smiles") or rec.get("prompt") or "")
        )
        if not q_raw:
            if orig_assay_txt and prompt_raw.startswith(f"Bioassay: {orig_assay_txt}\n"):
                q_raw = prompt_raw[len(f"Bioassay: {orig_assay_txt}\n") :]
            else:
                q_raw = prompt_raw
        # Strip any legacy baked-in support summary from Span 2 so active support summary lives strictly in Span 1
        if q_raw.startswith("In-assay 3D support ligands ("):
            _dot = q_raw.find(". ")
            if _dot != -1:
                q_raw = q_raw[_dot + 2 :]

        # Scrub SMILES inside question/prompt under `control == "shuffle"` using exact delimiter
        # so short SMILES like "CO"/"CC"/"CN" NEVER corrupt assay terms like "COX-2"/"CC50"!
        if (
            self.smiles_override is not None
            and resolved_pm != "blind"
            and orig_non_iso
            and active_non_iso
            and orig_non_iso != active_non_iso
        ):
            for _pat_old, _pat_new in (
                (f"(non-isomeric SMILES: {orig_non_iso})", f"(non-isomeric SMILES: {active_non_iso})"),
                (f"SMILES: {orig_non_iso}", f"SMILES: {active_non_iso}"),
            ):
                if _pat_old in q_raw:
                    q_raw = q_raw.replace(_pat_old, _pat_new)
                if _pat_old in prompt_raw:
                    prompt_raw = prompt_raw.replace(_pat_old, _pat_new)

        # Resolve optional few-shot 3D in-assay support molecules (shuffled atomically under assay_shuffle!)
        if self.support_override is not None:
            sup_src = self.support_override[idx] or {}
        else:
            sup_src = meta
        sup_ids = list(sup_src.get("support_mol_ids") or [])
        sup_lbls = [int(x) for x in (sup_src.get("support_labels") or [])]
        sup_pacts = list(sup_src.get("support_pacts") or [])
        sup_mols = [self.cache.get(str(smid)) for smid in sup_ids]

        # Dynamically append active support summary to Span 1 (`assay_txt`) — 100% query-molecule-free!
        # Guarantees `assay_shuffle` (both eval AND MolPO) shuffles assay text + ESM-2 + 3D supports + support text together!
        assay_txt = assay_txt.strip()
        if sup_ids and assay_txt:
            parts_s = [
                f"S{si+1}: {'Active' if sl == 1 else 'Inactive'}"
                + (f" (pAct={float(sp_v):.1f})" if sp_v is not None and math.isfinite(float(sp_v)) else "")
                for si, (sl, sp_v) in enumerate(zip(sup_lbls, sup_pacts))
            ]
            assay_txt = f"{assay_txt} | Support ligands ({len(sup_ids)}): {'; '.join(parts_s)}"

        if assay_txt:
            prompt_text = f"Bioassay: {assay_txt}\n{q_raw}"
        else:
            prompt_text = q_raw

        target_text = str(rec.get("target_text") or "")

        tv = rec.get("target_value")
        y_cls = float(tv) if tv is not None and math.isfinite(float(tv)) else float("nan")
        if bm == "fsmol_zeroshot":
            raw_pact = meta.get("pact")
            # Standardize pAct around medicinal-chemistry center 6.5 (std ~1.2)
            y_reg = (float(raw_pact) - 6.5) / 1.2 if (raw_pact is not None and math.isfinite(float(raw_pact))) else float("nan")
        elif bm == "fsmol_stereo_cliff":
            raw_dp = meta.get("delta_pact")
            # Scale signed delta_pact by 1.5 so SmoothL1 magnitude matches standardized pAct!
            y_reg = float(raw_dp) / 1.5 if (raw_dp is not None and math.isfinite(float(raw_dp))) else float("nan")
        else:
            y_reg = float("nan")

        assay_chembl_id = str(meta.get("assay_chembl_id") or "")
        bow_dim = int(self.cache.assay_bow_dim)
        if assay_txt:
            bow_t = self._bow_cache.get(assay_txt)
            if bow_t is None:
                bow_t = self.cache.compute_assay_bow(assay_txt)
                self._bow_cache[assay_txt] = bow_t
        else:
            bow_t = torch.zeros((bow_dim,), dtype=torch.float32)
        assay_bio = self.cache.get_assay_bio(assay_txt, orig_assay_txt)
        return {
            "task_id": str(rec.get("task_id", f"idx_{idx}")),
            "benchmark": bm,
            "mol_ids": mol_ids,
            "mol_a": mol_a,
            "mol_b": mol_b,
            "smiles": non_iso,
            "assay_text": assay_txt,
            "assay_bow": bow_t,
            "assay_bio": assay_bio,
            "has_assay_bio": assay_bio is not None,
            "question_text": q_raw,
            "assay_chembl_id": assay_chembl_id,
            "target_chembl_id": target_chembl_id,
            "target_esm2": target_esm2,
            "has_target_esm2": target_esm2 is not None,
            "support_mols": sup_mols,
            "support_labels": sup_lbls,
            "support_pacts": sup_pacts,
            "assay_id_int": _assay_id_to_int(assay_chembl_id),
            "prompt_text": prompt_text,
            "target_text": target_text,
            "pair_id": str(meta.get("pair_id") or ""),
            "subset": str(meta.get("subset") or meta.get("stereo_relation") or ""),
            "is_cliff": bool(meta.get("is_cliff", False)),
            "src_id": int(meta.get("src_id", -1)),
            "stereo_group_key": str(meta.get("stereo_group_key") or ""),
            "y_cls": y_cls,
            "y_reg": y_reg,
        }


class QuantumBatchCollator:
    """Collates mixed-benchmark pharmacology batches with zero-truncation causal span splitting:
      - Span 1 (`Bioassay: {assay_text}\\n`): truncated ONLY in the middle if over budget;
        DeepStack is masked OFF on Span 1 so `h_assay` is 100% molecule-free!
      - Span 2 (`{question_text}\\nAnswer: <answer>`): NEVER truncated; SMILES, Support,
        Question, and `<answer>` register token are always 100% preserved!
      - Target (`{label}</answer><eos>`): weighted 1.0 on the actual label token(s) and 0.1
        on closing `</answer><eos>` boilerplate!
    """

    def __init__(
        self,
        *,
        mode: str = "fast_probe",
        tokenizer: Optional[Any] = None,
        max_seq_len: int = 512,
        include_targets_in_lm: bool = True,
    ) -> None:
        self.mode = mode
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.include_targets_in_lm = bool(include_targets_in_lm)

    def _encode_text(self, text: str) -> List[int]:
        assert self.tokenizer is not None
        if not text:
            return []
        out = self.tokenizer.encode(text, add_special_tokens=False)
        return list(out)

    def __call__(self, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(items)
        y_cls = torch.tensor([float(it["y_cls"]) for it in items], dtype=torch.float32)
        y_reg = torch.tensor([float(it["y_reg"]) for it in items], dtype=torch.float32)
        assay_ids = torch.tensor([int(it["assay_id_int"]) for it in items], dtype=torch.long)

        # Stack optional ESM-2 target embeddings
        esm_dim = 0
        for it in items:
            tv = it.get("target_esm2")
            if isinstance(tv, torch.Tensor) and tv.numel() > 0:
                esm_dim = int(tv.shape[0])
                break
        target_esm2_t: Optional[torch.Tensor] = None
        has_esm2_t: Optional[torch.Tensor] = None
        if esm_dim > 0:
            target_esm2_t = torch.zeros((B, esm_dim), dtype=torch.float32)
            has_esm2_t = torch.zeros((B,), dtype=torch.bool)
            for b, it in enumerate(items):
                tv = it.get("target_esm2")
                if isinstance(tv, torch.Tensor) and tv.numel() == esm_dim:
                    target_esm2_t[b] = tv
                    has_esm2_t[b] = True

        # Stack optional PubChemDeBERTa bioassay embeddings
        bio_dim = 0
        for it in items:
            bv = it.get("assay_bio")
            if isinstance(bv, torch.Tensor) and bv.numel() > 0:
                bio_dim = int(bv.shape[0])
                break
        assay_bio_t: Optional[torch.Tensor] = None
        has_bio_t: Optional[torch.Tensor] = None
        if bio_dim > 0:
            assay_bio_t = torch.zeros((B, bio_dim), dtype=torch.float32)
            has_bio_t = torch.zeros((B,), dtype=torch.bool)
            for b, it in enumerate(items):
                bv = it.get("assay_bio")
                if isinstance(bv, torch.Tensor) and bv.numel() == bio_dim:
                    assay_bio_t[b] = bv
                    has_bio_t[b] = True

        assay_bow_t: Optional[torch.Tensor] = (
            torch.stack([it["assay_bow"] for it in items], dim=0)
            if items and isinstance(items[0].get("assay_bow"), torch.Tensor)
            else None
        )

        batch: Dict[str, Any] = {
            "task_ids": [it["task_id"] for it in items],
            "benchmarks": [it["benchmark"] for it in items],
            "mol_ids": [it["mol_ids"] for it in items],
            "mol_a": [it["mol_a"] for it in items],
            "mol_b": [it["mol_b"] for it in items],
            "smiles": [it["smiles"] for it in items],
            "assay_texts": [it["assay_text"] for it in items],
            "assay_bow": assay_bow_t,
            "assay_bio": assay_bio_t,
            "has_assay_bio": has_bio_t,
            "assay_chembl_ids": [it["assay_chembl_id"] for it in items],
            "target_chembl_ids": [it.get("target_chembl_id", "") for it in items],
            "target_esm2": target_esm2_t,
            "has_target_esm2": has_esm2_t,
            "support_mols": [it.get("support_mols") or [] for it in items],
            "support_labels": [it.get("support_labels") or [] for it in items],
            "support_pacts": [it.get("support_pacts") or [] for it in items],
            "prompt_texts": [it["prompt_text"] for it in items],
            "target_texts": [it["target_text"] for it in items],
            "pair_ids": [it["pair_id"] for it in items],
            "subsets": [it["subset"] for it in items],
            "is_cliffs": [it["is_cliff"] for it in items],
            "src_ids": [it.get("src_id", -1) for it in items],
            "stereo_group_keys": [it["stereo_group_key"] for it in items],
            "targets": {
                "y_cls": y_cls,
                "y_cls_mask": torch.isfinite(y_cls),
                "y_reg": y_reg,
                "y_reg_mask": torch.isfinite(y_reg),
                "assay_ids": assay_ids,
            },
        }

        if self.mode == "llm_full" and self.tokenizer is not None:
            pad_id = getattr(self.tokenizer, "pad_token_id", None)
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if isinstance(pad_id, (list, tuple)):
                pad_id = pad_id[0] if pad_id else 0
            if isinstance(eos_id, (list, tuple)):
                eos_id = eos_id[0] if eos_id else None
            if pad_id is None:
                pad_id = eos_id if eos_id is not None else 0

            s1_seqs: List[List[int]] = []
            s2_seqs: List[List[int]] = []
            t_seqs: List[List[int]] = []
            t_wts: List[List[float]] = []
            prompt_ends_tag: List[bool] = []
            prompt_seqs: List[List[int]] = []
            full_seqs: List[List[int]] = []
            label_seqs: List[List[int]] = []
            prompt_last_idx: List[int] = []
            prefix_reserve = 36  # headroom for up to 2K+2=34 chemical+support tokens

            for it in items:
                a_txt = str(it.get("assay_text") or "").strip()
                q_txt = str(it.get("question_text") or it.get("prompt_text") or "").strip()
                t_txt = str(it.get("target_text") or "").strip()
                is_verif = it["benchmark"] in VERIFIABLE_GRPO_BENCHMARKS and "<answer>" not in t_txt

                s1_ids = self._encode_text(f"Bioassay: {a_txt}\n") if a_txt else []
                s2_suffix = "\nAnswer: <answer>" if is_verif else "\nAnswer: "
                s2_ids = self._encode_text(q_txt.rstrip() + s2_suffix) or [1]
                prompt_ends_tag.append(bool(is_verif))

                if self.include_targets_in_lm and t_txt:
                    if is_verif:
                        ans_ids = self._encode_text(t_txt)
                        close_ids = self._encode_text("</answer>")
                        t_ids = ans_ids + close_ids + ([int(eos_id)] if eos_id is not None else [])
                        # Weight actual answer token(s) 1.0 and boilerplate </answer><eos> 0.1!
                        w_ids = [1.0] * len(ans_ids) + [0.1] * (len(t_ids) - len(ans_ids))
                    else:
                        t_ids = self._encode_text(t_txt) + ([int(eos_id)] if eos_id is not None else [])
                        w_ids = [1.0] * len(t_ids)
                else:
                    t_ids = []
                    w_ids = []

                # Truncate ONLY Span 1 using a shared fixed cap `span1_cap` (identical to stage1_pretrain.py!)
                # Reserve `s1_need = min(len(s1_ids), span1_cap)` BEFORE trimming `s2_ids` so long SMILES
                # NEVER shrink Span 1 below Stage-1 `span1_cap` (exact Stage-1/2 parity & zero length leak!).
                budget_text = max(48, self.max_seq_len - prefix_reserve)
                span1_cap = max(64, int(self.max_seq_len) - 192)
                s1_need = min(len(s1_ids), span1_cap) if s1_ids else 0
                if len(s2_ids) + len(t_ids) + s1_need > budget_text:
                    max_s2 = max(16, budget_text - len(t_ids) - s1_need)
                    s2_ids = s2_ids[-max_s2:]  # keep question + "\nAnswer: <answer>" tail!
                max_s1 = min(span1_cap, max(s1_need, budget_text - len(s2_ids) - len(t_ids)))
                if len(s1_ids) > max_s1:
                    h_keep = max(8, int(max_s1 * 0.75))
                    t_keep = max(0, max_s1 - h_keep)
                    s1_ids = s1_ids[:h_keep] + (s1_ids[-t_keep:] if t_keep > 0 else [])

                p_ids = s1_ids + s2_ids
                seq = p_ids + t_ids
                lbl = [-100] * len(p_ids) + t_ids

                s1_seqs.append(s1_ids)
                s2_seqs.append(s2_ids)
                t_seqs.append(t_ids)
                t_wts.append(w_ids)
                prompt_seqs.append(p_ids)
                full_seqs.append(seq)
                label_seqs.append(lbl)
                prompt_last_idx.append(max(len(p_ids) - 1, 0))

            max_s1 = max(max((len(s) for s in s1_seqs), default=0), 1)
            max_s2 = max(max((len(s) for s in s2_seqs), default=0), 1)
            max_t = max((len(s) for s in t_seqs), default=0)
            max_full = max(max(len(s) for s in full_seqs), 1)
            max_prompt = max(max(len(s) for s in prompt_seqs), 1)

            span1_ids = torch.full((B, max_s1), int(pad_id), dtype=torch.long)
            span1_lens = torch.tensor([len(s) for s in s1_seqs], dtype=torch.long)
            span2_ids = torch.full((B, max_s2), int(pad_id), dtype=torch.long)
            span2_lens = torch.tensor([len(s) for s in s2_seqs], dtype=torch.long)
            input_ids = torch.full((B, max_full), int(pad_id), dtype=torch.long)
            attention_mask = torch.zeros((B, max_full), dtype=torch.long)
            labels = torch.full((B, max_full), -100, dtype=torch.long)
            prompt_input_ids = torch.full((B, max_prompt), int(pad_id), dtype=torch.long)
            prompt_attention_mask = torch.zeros((B, max_prompt), dtype=torch.long)

            for b in range(B):
                if s1_seqs[b]:
                    span1_ids[b, : len(s1_seqs[b])] = torch.tensor(s1_seqs[b], dtype=torch.long)
                if s2_seqs[b]:
                    span2_ids[b, : len(s2_seqs[b])] = torch.tensor(s2_seqs[b], dtype=torch.long)
                Lf = len(full_seqs[b])
                Lp = len(prompt_seqs[b])
                input_ids[b, :Lf] = torch.tensor(full_seqs[b], dtype=torch.long)
                attention_mask[b, :Lf] = 1
                labels[b, :Lf] = torch.tensor(label_seqs[b], dtype=torch.long)
                prompt_input_ids[b, :Lp] = torch.tensor(prompt_seqs[b], dtype=torch.long)
                prompt_attention_mask[b, :Lp] = 1

            batch["span1_ids"] = span1_ids
            batch["span1_lens"] = span1_lens
            batch["span2_ids"] = span2_ids
            batch["span2_lens"] = span2_lens
            batch["prompt_ends_with_answer_tag"] = prompt_ends_tag
            if max_t > 0:
                t_span_ids = torch.full((B, max_t), int(pad_id), dtype=torch.long)
                t_span_lens = torch.tensor([len(s) for s in t_seqs], dtype=torch.long)
                t_span_weights = torch.zeros((B, max_t), dtype=torch.float32)
                for b in range(B):
                    if t_seqs[b]:
                        t_span_ids[b, : len(t_seqs[b])] = torch.tensor(t_seqs[b], dtype=torch.long)
                        t_span_weights[b, : len(t_wts[b])] = torch.tensor(t_wts[b], dtype=torch.float32)
                batch["target_span_ids"] = t_span_ids
                batch["target_span_lens"] = t_span_lens
                batch["target_span_weights"] = t_span_weights
            else:
                batch["target_span_ids"] = None
                batch["target_span_lens"] = None
                batch["target_span_weights"] = None

            batch["input_ids"] = input_ids
            batch["attention_mask"] = attention_mask
            batch["labels"] = labels
            batch["prompt_last_idx"] = torch.tensor(prompt_last_idx, dtype=torch.long)
            batch["prompt_input_ids"] = prompt_input_ids
            batch["prompt_attention_mask"] = prompt_attention_mask

        return batch


class AssayAwareBalancedBatchSampler(Sampler[List[int]]):
    """Yields benchmark-pure batches with smoothly interleaved Bresenham scheduling
    (65% fsmol_zeroshot, 20% fsmol_stereo_cliff, 15% chidek_optical).

    For `fsmol_zeroshot`, packs `batch_size // 2` DISTINCT ChEMBL assays (1 active + 1 inactive
    each!) per micro-batch (e.g. 4 distinct assays at bs=8 -> 16 distinct assays per grad_accum=4
    step!), supplying BOTH within-assay (pos, neg) ranking pairs AND rich cross-assay InfoNCE diversity!
    """

    DEFAULT_BM_WEIGHTS: Dict[str, float] = {
        "fsmol_zeroshot": 0.65,
        "fsmol_stereo_cliff": 0.20,
        "chidek_optical": 0.15,
        "pharm_instruct": 0.10,
    }

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        batch_size: int,
        num_batches: int,
        seed: int = 42,
        benchmark_weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.batch_size = int(batch_size)
        self.num_batches = int(num_batches)
        self.seed = int(seed)
        self.by_bm: Dict[str, List[int]] = defaultdict(list)
        self.fsmol_by_assay_pos: Dict[str, List[int]] = defaultdict(list)
        self.fsmol_by_assay_neg: Dict[str, List[int]] = defaultdict(list)
        self.stereo_by_assay: Dict[str, List[int]] = defaultdict(list)

        for idx, rec in enumerate(records):
            bm = canonical_benchmark(rec.get("benchmark", ""))
            self.by_bm[bm].append(idx)
            if bm == "fsmol_zeroshot":
                aid = str((rec.get("metadata") or {}).get("assay_chembl_id") or "")
                if int(rec.get("target_value", 0)) == 1:
                    self.fsmol_by_assay_pos[aid].append(idx)
                else:
                    self.fsmol_by_assay_neg[aid].append(idx)
            elif bm == "fsmol_stereo_cliff":
                aid = str((rec.get("metadata") or {}).get("assay_chembl_id") or "")
                self.stereo_by_assay[aid].append(idx)

        self.bms = sorted(self.by_bm.keys())
        self.valid_fsmol_assays = sorted(
            aid for aid in self.fsmol_by_assay_pos if self.fsmol_by_assay_neg.get(aid)
        )
        self.valid_stereo_assays = sorted(self.stereo_by_assay.keys())
        w_map = benchmark_weights or self.DEFAULT_BM_WEIGHTS
        raw_w = [max(float(w_map.get(bm, 0.25)), 1e-3) for bm in self.bms]
        tot_w = sum(raw_w)
        self.bm_probs = [w / tot_w for w in raw_w]

        # Smooth error-diffusion (Bresenham) interleaving across every 20 batches (eliminates sawtooth!)
        cycle_len = 20
        counts = [max(1, int(round(p * cycle_len))) for p in self.bm_probs]
        tot_c = sum(counts)
        acc = [0.0 for _ in self.bms]
        sched: List[str] = []
        for _ in range(tot_c):
            for i in range(len(self.bms)):
                acc[i] += float(counts[i]) / float(tot_c)
            pick = max(range(len(self.bms)), key=lambda i: acc[i])
            sched.append(self.bms[pick])
            acc[pick] -= 1.0
        self._bm_schedule = sched

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed)
        for step in range(self.num_batches):
            bm = self._bm_schedule[step % len(self._bm_schedule)]
            if bm == "fsmol_zeroshot" and self.valid_fsmol_assays and self.batch_size >= 2:
                batch: List[int] = []
                # Pack `batch_size // 2` DISTINCT assays (1 active + 1 inactive per assay)!
                # At bs=8 -> 4 distinct assays/micro-batch (16 distinct assays/opt-step!)
                n_assays = max(1, self.batch_size // 2)
                if len(self.valid_fsmol_assays) >= n_assays:
                    chosen_aids = rng.sample(self.valid_fsmol_assays, n_assays)
                else:
                    chosen_aids = [rng.choice(self.valid_fsmol_assays) for _ in range(n_assays)]
                for aid in chosen_aids:
                    batch.append(rng.choice(self.fsmol_by_assay_pos[aid]))
                    batch.append(rng.choice(self.fsmol_by_assay_neg[aid]))
                while len(batch) < self.batch_size:
                    batch.append(rng.choice(self.by_bm[bm]))
                yield batch[: self.batch_size]
            elif bm == "fsmol_stereo_cliff" and len(self.valid_stereo_assays) >= 2:
                # Sample DISTINCT assays uniformly (directly optimizes per-assay `macro_acc` AND gives
                # distinct assays for MolPO `assay_shuffle` counterfactuals!)
                n_s = min(self.batch_size, len(self.valid_stereo_assays))
                chosen_s = rng.sample(self.valid_stereo_assays, n_s)
                batch = [rng.choice(self.stereo_by_assay[aid]) for aid in chosen_s]
                pool = self.by_bm[bm]
                while len(batch) < self.batch_size:
                    batch.append(rng.choice(pool))
                yield batch[: self.batch_size]
            else:
                pool = self.by_bm[bm]
                if len(pool) >= self.batch_size:
                    yield rng.sample(pool, self.batch_size)
                else:
                    yield [rng.choice(pool) for _ in range(self.batch_size)]


class CrossAssayInfoNCEQueue:
    """256-entry detached FIFO queue providing cross-assay contrastive InfoNCE loss for `fsmol_zeroshot`.

    Contrasts every active `(mol_i, assay_i)` against:
      1. `mol -> assay`: ALL distinct `assay_j != assay_i` in batch + queue (forces `z_assay` to separate targets!)
      2. `assay -> mol`: in-assay inactives + cross-assay molecules in batch + queue!
    """

    def __init__(self, max_size: int = 256) -> None:
        self.max_size = int(max_size)
        self.q_assay: Optional[torch.Tensor] = None  # (Q, D) CPU fp32
        self.q_chem: Optional[torch.Tensor] = None  # (Q, D) CPU fp32
        self.q_aid: Optional[torch.Tensor] = None  # (Q,) CPU long
        self.q_y: Optional[torch.Tensor] = None  # (Q,) CPU fp32
        self.q_tid: Optional[torch.Tensor] = None  # (Q,) CPU long (0 = unknown)
        self.q_mid: Optional[torch.Tensor] = None  # (Q,) CPU long (0 = unknown)

    def compute_loss(
        self,
        z_assay: torch.Tensor,
        z_chem: torch.Tensor,
        assay_ids: torch.Tensor,
        y_cls: torch.Tensor,
        scale: torch.Tensor,
        *,
        target_ids: Optional[torch.Tensor] = None,
        mol_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        device = z_assay.device
        za = z_assay.float()
        zc = z_chem.float()
        aids = assay_ids.to(device=device, dtype=torch.long)
        ys = y_cls.to(device=device, dtype=torch.float32)
        tids = target_ids.to(device=device, dtype=torch.long) if target_ids is not None else torch.zeros_like(aids)
        mids = mol_ids.to(device=device, dtype=torch.long) if mol_ids is not None else torch.zeros_like(aids)
        sc = scale.float().clamp(2.0, 25.0)

        if self.q_assay is not None and self.q_chem is not None and self.q_aid is not None and self.q_y is not None:
            # Flip queue newest-first so deduplication selects the FRESHEST queue entry per assay,
            # and keep in-batch za/zc attached so repulsive InfoNCE gradients update in-batch negatives too!
            k_assay = torch.cat([za, self.q_assay.flip(0).to(device)], dim=0)
            k_chem = torch.cat([zc, self.q_chem.flip(0).to(device)], dim=0)
            k_aid = torch.cat([aids, self.q_aid.flip(0).to(device)], dim=0)
            k_y = torch.cat([ys, self.q_y.flip(0).to(device)], dim=0)
            k_tid = (
                torch.cat([tids, self.q_tid.flip(0).to(device)], dim=0)
                if self.q_tid is not None
                else torch.zeros_like(k_aid)
            )
            k_mid = (
                torch.cat([mids, self.q_mid.flip(0).to(device)], dim=0)
                if self.q_mid is not None
                else torch.zeros_like(k_aid)
            )
        else:
            k_assay = za
            k_chem = zc
            k_aid = aids
            k_y = ys
            k_tid = tids
            k_mid = mids

        pos_idx = torch.nonzero(ys > 0.5, as_tuple=False).reshape(-1)
        if pos_idx.numel() == 0:
            return za.sum() * 0.0

        # Deduplicate distinct assay vectors in the bank so no repeated assay dominates InfoNCE
        aid_list = k_aid.tolist()
        seen_a: Dict[int, int] = {}
        for j, av in enumerate(aid_list):
            if av not in seen_a:
                seen_a[av] = j
        uniq_idx = torch.tensor(list(seen_a.values()), device=device, dtype=torch.long)
        bank_assay = k_assay[uniq_idx]  # (U, D)
        bank_aid = k_aid[uniq_idx]  # (U,)
        bank_tid = k_tid[uniq_idx]  # (U,)

        losses_m2a: List[torch.Tensor] = []
        losses_a2m: List[torch.Tensor] = []
        for idx_t in pos_idx:
            i = int(idx_t.item())
            ai = aids[i]
            ti = tids[i]
            mi = mids[i]
            pos_logit = sc * (zc[i] * za[i]).sum()

            # 1. Mol -> Assay contrast across distinct assays != ai (excluding same protein target!)
            neg_a_mask = bank_aid != ai
            if int(ti.item()) != 0:
                neg_a_mask = neg_a_mask & ((bank_tid == 0) | (bank_tid != ti))
            if bool(neg_a_mask.any().item()):
                neg_a_logits = sc * torch.matmul(bank_assay[neg_a_mask], zc[i])
                all_l = torch.cat([pos_logit.unsqueeze(0), neg_a_logits], dim=0)
                losses_m2a.append(-F.log_softmax(all_l, dim=0)[0])

            # 2. Assay -> Mol contrast against in-assay inactives + cross-assay molecules (excluding same mol_id!)
            neg_m_mask = ((k_aid == ai) & (k_y < 0.5)) | (k_aid != ai)
            if int(mi.item()) != 0:
                neg_m_mask = neg_m_mask & ((k_mid == 0) | (k_mid != mi))
            if bool(neg_m_mask.any().item()):
                neg_m_logits = sc * torch.matmul(k_chem[neg_m_mask], za[i])
                all_m = torch.cat([pos_logit.unsqueeze(0), neg_m_logits], dim=0)
                losses_a2m.append(-F.log_softmax(all_m, dim=0)[0])

        terms: List[torch.Tensor] = []
        if losses_m2a:
            terms.append(torch.stack(losses_m2a).mean())
        if losses_a2m:
            terms.append(torch.stack(losses_a2m).mean())
        if not terms:
            return za.sum() * 0.0
        return sum(terms) / float(len(terms))

    @torch.no_grad()
    def enqueue(
        self,
        z_assay: torch.Tensor,
        z_chem: torch.Tensor,
        assay_ids: torch.Tensor,
        y_cls: torch.Tensor,
        *,
        target_ids: Optional[torch.Tensor] = None,
        mol_ids: Optional[torch.Tensor] = None,
    ) -> None:
        if not (torch.isfinite(z_assay).all() and torch.isfinite(z_chem).all()):
            return
        za_c = z_assay.detach().cpu().float()
        zc_c = z_chem.detach().cpu().float()
        aid_c = assay_ids.detach().cpu().long()
        y_c = y_cls.detach().cpu().float()
        tid_c = target_ids.detach().cpu().long() if target_ids is not None else torch.zeros_like(aid_c)
        mid_c = mol_ids.detach().cpu().long() if mol_ids is not None else torch.zeros_like(aid_c)
        if self.q_assay is None:
            self.q_assay = za_c[-self.max_size :]
            self.q_chem = zc_c[-self.max_size :]
            self.q_aid = aid_c[-self.max_size :]
            self.q_y = y_c[-self.max_size :]
            self.q_tid = tid_c[-self.max_size :]
            self.q_mid = mid_c[-self.max_size :]
        else:
            assert self.q_chem is not None and self.q_aid is not None and self.q_y is not None
            self.q_assay = torch.cat([self.q_assay, za_c], dim=0)[-self.max_size :]
            self.q_chem = torch.cat([self.q_chem, zc_c], dim=0)[-self.max_size :]
            self.q_aid = torch.cat([self.q_aid, aid_c], dim=0)[-self.max_size :]
            self.q_y = torch.cat([self.q_y, y_c], dim=0)[-self.max_size :]
            q_tid_prev = self.q_tid if self.q_tid is not None else torch.zeros_like(self.q_aid[: len(self.q_aid) - len(aid_c)])
            q_mid_prev = self.q_mid if self.q_mid is not None else torch.zeros_like(self.q_aid[: len(self.q_aid) - len(aid_c)])
            self.q_tid = torch.cat([q_tid_prev, tid_c], dim=0)[-self.max_size :]
            self.q_mid = torch.cat([q_mid_prev, mid_c], dim=0)[-self.max_size :]


# ---------------------------------------------------------------------------
# Counterfactual Selection & Stage-3 Physics-Verified GRPO / RLVR
# ---------------------------------------------------------------------------

def _make_assay_shuffle_batch(batch: Dict[str, Any], generator: Optional[torch.Generator] = None) -> Optional[Dict[str, Any]]:
    """Derange assay text (Span 1), target ESM-2 embeddings, AND support context across
    distinct assays within a batch while keeping query molecules untouched!"""
    aids = batch.get("assay_chembl_ids") or []
    B = len(aids)
    if B < 2 or len(set(aids)) < 2:
        return None
    perm = make_derangement(B, generator=generator)
    # Guarantee every row maps to a DIFFERENT assay_chembl_id
    for i in range(B):
        if aids[perm[i]] == aids[i]:
            for off in range(1, B):
                cand = (perm[i] + off) % B
                if aids[cand] != aids[i]:
                    perm[i] = cand
                    break
    perm_t = torch.tensor(perm, dtype=torch.long)
    out = dict(batch)
    out["assay_texts"] = [batch["assay_texts"][j] for j in perm]
    out["assay_chembl_ids"] = [aids[j] for j in perm]
    if batch.get("target_chembl_ids") is not None:
        out["target_chembl_ids"] = [batch["target_chembl_ids"][j] for j in perm]
    if batch.get("target_esm2") is not None:
        out["target_esm2"] = batch["target_esm2"][perm_t]
    if batch.get("has_target_esm2") is not None:
        out["has_target_esm2"] = batch["has_target_esm2"][perm_t]
    if batch.get("assay_bow") is not None:
        out["assay_bow"] = batch["assay_bow"][perm_t]
    if batch.get("assay_bio") is not None:
        out["assay_bio"] = batch["assay_bio"][perm_t]
    if batch.get("has_assay_bio") is not None:
        out["has_assay_bio"] = batch["has_assay_bio"][perm_t]
    if batch.get("support_mols") is not None:
        out["support_mols"] = [batch["support_mols"][j] for j in perm]
    if batch.get("support_labels") is not None:
        out["support_labels"] = [batch["support_labels"][j] for j in perm]
    if batch.get("support_pacts") is not None:
        out["support_pacts"] = [batch["support_pacts"][j] for j in perm]
    if batch.get("span1_ids") is not None:
        out["span1_ids"] = batch["span1_ids"][perm_t]
    if batch.get("span1_lens") is not None:
        out["span1_lens"] = batch["span1_lens"][perm_t]
    return out


def _choose_counterfactual_kwargs(batch: Dict[str, Any], cf_tick: int) -> Tuple[Dict[str, Any], bool]:
    """Returns `(model_cf_kwargs, use_assay_shuffle_batch)` with non-dead tick alternation."""
    bms = set(batch["benchmarks"])
    has_pairs = any(m is not None for m in (batch.get("mol_b") or []))
    distinct_assays = len(set(batch.get("assay_chembl_ids") or [])) >= 2
    if bms <= {"chidek_optical"}:
        return {"perturb_mode": "none", "mirror_flip": True, "swap_pairs": False}, False
    if bms <= {"fsmol_stereo_cliff"} and has_pairs:
        if distinct_assays and (cf_tick % 2 == 1):
            return {"perturb_mode": "none", "mirror_flip": False, "swap_pairs": False}, True
        return {"perturb_mode": "none", "mirror_flip": False, "swap_pairs": True}, False
    # fsmol_zeroshot: alternate assay_shuffle (forces assay dependence!) and real-molecule shuffle
    # (live gradient to packer without OOD random_gaussian scale inflation!).
    if distinct_assays and (cf_tick % 2 == 0):
        return {"perturb_mode": "none", "mirror_flip": False, "swap_pairs": False}, True
    return {"perturb_mode": "shuffle", "mirror_flip": False, "swap_pairs": False}, False


_ANSWER_TAG_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_OPTICAL_RE = re.compile(
    r"(?P<pos>\b(?:plus|positive|dextro)\b|(?<![A-Za-z0-9])\+(?![A-Za-z0-9]))"
    r"|(?P<neg>\b(?:minus|negative|levo)\b|(?<![A-Za-z0-9])-(?![A-Za-z0-9]))",
    re.IGNORECASE,
)


def parse_generated_answer(text: str, benchmark: str) -> Tuple[Optional[str], bool]:
    bm = canonical_benchmark(benchmark)
    tag_matches = list(_ANSWER_TAG_RE.finditer(text or ""))
    has_tag = len(tag_matches) > 0
    raw = (tag_matches[-1].group(1) if has_tag else (text or "")).strip()
    low = raw.lower()

    if bm == "fsmol_zeroshot":
        if re.search(r"\binactive\b", low):
            return "Inactive", has_tag
        if re.search(r"\bactive\b", low):
            return "Active", has_tag
        if low in ("0", "no", "false"):
            return "Inactive", has_tag
        if low in ("1", "yes", "true"):
            return "Active", has_tag
        return None, has_tag

    if bm == "fsmol_stereo_cliff":
        iso_m = list(re.finditer(r"\b(?:isomer|stereoisomer|enantiomer|compound)\s*([ab])\b", raw, flags=re.IGNORECASE))
        if iso_m:
            return iso_m[-1].group(1).upper(), has_tag
        ab_m = list(re.finditer(r"(?<![A-Za-z])([AB])(?![A-Za-z])", raw))
        if ab_m:
            return ab_m[-1].group(1), has_tag
        return None, has_tag

    if bm == "chidek_optical":
        m = list(_OPTICAL_RE.finditer(raw))
        if m:
            return ("+" if m[-1].group("pos") is not None else "-"), has_tag
        return None, has_tag

    return (raw if raw else None), has_tag


def _canonical_target_answer(target_text: str, benchmark: str, y_cls: Optional[float] = None) -> Optional[str]:
    bm = canonical_benchmark(benchmark)
    parsed, _ = parse_generated_answer(target_text, bm)
    if parsed is not None:
        return parsed
    if y_cls is not None and math.isfinite(float(y_cls)):
        yi = int(round(float(y_cls)))
        if bm == "fsmol_zeroshot":
            return "Active" if yi == 1 else "Inactive"
        if bm == "fsmol_stereo_cliff":
            return "A" if yi == 1 else "B"
        if bm == "chidek_optical":
            return "+" if yi == 1 else "-"
    return None


def compute_verifiable_reward(
    generated_text: str,
    target_text: str,
    benchmark: str,
    y_cls: Optional[float] = None,
    counterfactual_generated_text: Optional[str] = None,
) -> Dict[str, float]:
    """Compute exact physics-verifiable RLVR reward (accuracy + format + flip consistency)."""
    bm = canonical_benchmark(benchmark)
    pred, has_tag = parse_generated_answer(generated_text, bm)
    gold = _canonical_target_answer(target_text, bm, y_cls=y_cls)
    acc_r = 1.0 if (pred is not None and gold is not None and pred == gold) else 0.0
    fmt_r = 0.2 if has_tag else 0.0
    cons_r = 0.0
    if counterfactual_generated_text is not None and bm in ("fsmol_stereo_cliff", "chidek_optical"):
        pred_cf, _ = parse_generated_answer(counterfactual_generated_text, bm)
        opp_gold = (
            ("B" if gold == "A" else ("A" if gold == "B" else None))
            if bm == "fsmol_stereo_cliff"
            else ("-" if gold == "+" else ("+" if gold == "-" else None))
        )
        if pred is not None and pred_cf is not None:
            if gold is not None and opp_gold is not None and pred == gold and pred_cf == opp_gold:
                # Exact both-correct chiral/swap flip!
                cons_r = 0.5
            elif pred == pred_cf:
                # Failed to flip under mirror/swap -> penalize invariant collapse
                cons_r = -0.25
            else:
                # Both clean and counterfactual wrong -> never reward a wrong clean rollout!
                cons_r = 0.0
    return {
        "total": float(acc_r + fmt_r + cons_r),
        "accuracy": float(acc_r),
        "format": float(fmt_r),
        "consistency": float(cons_r),
    }


def grpo_step(
    model: QuantumVisionLLM,
    ref_trainable_state: Dict[str, torch.Tensor],
    batch: Dict[str, Any],
    optimizer: torch.optim.Optimizer,
    *,
    group_size: int = 4,
    max_new_tokens: int = 24,
    temperature: float = 0.8,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    max_grad_norm: float = 1.0,
    ref_param_refs: Optional[Dict[str, torch.nn.Parameter]] = None,
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
    scaler: Optional[Any] = None,
    anchor_batch: Optional[Dict[str, Any]] = None,
    sft_anchor_weight: float = 0.3,
) -> Dict[str, float]:
    """Execute one checkpoint-safe Physics-Verified GRPO step with frozen-ref KL + SFT anchor."""
    assert model.mode == "llm_full" and model.llm is not None and model.tokenizer is not None
    device = next(model.heads.parameters()).device
    B = len(batch["benchmarks"])
    G = max(int(group_size), 2)

    pad_id = getattr(model.tokenizer, "pad_token_id", None)
    eos_id = getattr(model.tokenizer, "eos_token_id", None)
    if isinstance(pad_id, (list, tuple)):
        pad_id = pad_id[0] if pad_id else 0
    if isinstance(eos_id, (list, tuple)):
        eos_id = eos_id[0] if eos_id else None
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0

    was_training = model.training
    model.eval()
    with torch.no_grad():
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            gen_texts, gen_ids = model.generate_text(
                batch,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=G,
                return_ids=True,
            )
            bms_set = set(batch["benchmarks"])
            has_pairs = any(m is not None for m in (batch.get("mol_b") or []))
            cf_texts: Optional[List[str]] = None
            if bms_set <= {"chidek_optical"}:
                cf_texts = model.generate_text(batch, max_new_tokens=max_new_tokens, mirror_flip=True, do_sample=False)  # type: ignore[assignment]
            elif bms_set <= {"fsmol_stereo_cliff"} and has_pairs:
                cf_texts = model.generate_text(batch, max_new_tokens=max_new_tokens, swap_pairs=True, do_sample=False)  # type: ignore[assignment]

    if gen_ids.ndim == 1:
        gen_ids = gen_ids.unsqueeze(0)
    if gen_ids.shape[1] == 0:
        gen_ids = torch.full((B * G, 1), pad_id, device=device, dtype=torch.long)

    comp_mask = torch.ones_like(gen_ids, dtype=torch.float32)
    if eos_id is not None:
        comp_mask = ((gen_ids == eos_id).cumsum(dim=1) <= 1).float()
    if pad_id is not None and pad_id != eos_id:
        comp_mask = comp_mask * (gen_ids != pad_id).float()
    comp_mask[:, 0] = 1.0

    rewards = torch.zeros((B, G), device=device, dtype=torch.float32)
    acc_list: List[float] = []
    cons_list: List[float] = []
    y_cls_t = batch.get("targets", {}).get("y_cls")
    for b in range(B):
        bm = batch["benchmarks"][b]
        tgt_txt = batch["target_texts"][b]
        yc = float(y_cls_t[b].item()) if y_cls_t is not None else None
        cf_txt = cf_texts[b] if cf_texts is not None else None
        for g in range(G):
            idx = b * G + g
            r = compute_verifiable_reward(gen_texts[idx], tgt_txt, bm, y_cls=yc, counterfactual_generated_text=cf_txt)
            rewards[b, g] = r["total"]
            acc_list.append(r["accuracy"])
            cons_list.append(r["consistency"])

    advantages = ((rewards - rewards.mean(dim=1, keepdim=True)) / (rewards.std(dim=1, unbiased=False, keepdim=True) + 1e-6)).reshape(B * G)

    mol_a_exp = [m for m in batch["mol_a"] for _ in range(G)]
    mol_b_raw = batch.get("mol_b")
    mol_b_exp = [m for m in mol_b_raw for _ in range(G)] if mol_b_raw is not None else None
    p_ids_exp = batch["prompt_input_ids"].to(device).repeat_interleave(G, dim=0)
    p_mask_exp = batch["prompt_attention_mask"].to(device).repeat_interleave(G, dim=0)
    span_kw: Dict[str, Any] = {}
    if batch.get("span1_ids") is not None and batch.get("span2_ids") is not None:
        span_kw["span1_ids"] = batch["span1_ids"].to(device).repeat_interleave(G, dim=0)
        span_kw["span1_lens"] = batch["span1_lens"].to(device).repeat_interleave(G, dim=0)
        span_kw["span2_ids"] = batch["span2_ids"].to(device).repeat_interleave(G, dim=0)
        span_kw["span2_lens"] = batch["span2_lens"].to(device).repeat_interleave(G, dim=0)
    if batch.get("support_mols") is not None:
        span_kw["support_mols"] = [s for s in batch["support_mols"] for _ in range(G)]
        span_kw["support_labels"] = [s for s in (batch.get("support_labels") or [[] for _ in range(B)]) for _ in range(G)]
        span_kw["support_pacts"] = [s for s in (batch.get("support_pacts") or [[] for _ in range(B)]) for _ in range(G)]

    if ref_param_refs is None:
        ref_param_refs = {n: p for n, p in model.named_parameters() if n in ref_trainable_state}

    # Freeze ONLY nn.Dropout submodules (keeping model.train() so HF GradientCheckpointingLayer stays ON!)
    # Guarantees deterministic step-0 PPO ratio == 1.0 WITHOUT disabling gradient checkpointing!
    def _set_dropouts_eval(mod: nn.Module) -> List[nn.Module]:
        toggled: List[nn.Module] = []
        for sub in mod.modules():
            if isinstance(sub, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)) and sub.training:
                sub.eval()
                toggled.append(sub)
        return toggled

    def _slice_span_kw(s_i: int, e_i: int) -> Dict[str, Any]:
        sub_kw: Dict[str, Any] = {}
        for k, v in span_kw.items():
            sub_kw[k] = v[s_i:e_i]
        return sub_kw

    chunk_sz = max(1, B)
    with torch.no_grad():
        old_chunks: List[torch.Tensor] = []
        for s_i in range(0, B * G, chunk_sz):
            e_i = min(s_i + chunk_sz, B * G)
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                old_chunks.append(
                    model.compute_completion_logprobs(
                        mol_a_exp[s_i:e_i],
                        mol_b_exp[s_i:e_i] if mol_b_exp is not None else None,
                        p_ids_exp[s_i:e_i],
                        p_mask_exp[s_i:e_i],
                        gen_ids[s_i:e_i],
                        comp_mask[s_i:e_i],
                        **_slice_span_kw(s_i, e_i),
                    ).detach()
                )
            model.clear_bridge_context()
        old_logp = torch.cat(old_chunks, dim=0)

        saved_cur = {n: p.detach().clone() for n, p in ref_param_refs.items()}
        for n, p in ref_param_refs.items():
            p.copy_(ref_trainable_state[n].to(device=p.device, dtype=p.dtype))
        try:
            ref_chunks: List[torch.Tensor] = []
            for s_i in range(0, B * G, chunk_sz):
                e_i = min(s_i + chunk_sz, B * G)
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    ref_chunks.append(
                        model.compute_completion_logprobs(
                            mol_a_exp[s_i:e_i],
                            mol_b_exp[s_i:e_i] if mol_b_exp is not None else None,
                            p_ids_exp[s_i:e_i],
                            p_mask_exp[s_i:e_i],
                            gen_ids[s_i:e_i],
                            comp_mask[s_i:e_i],
                            **_slice_span_kw(s_i, e_i),
                        ).detach()
                    )
                model.clear_bridge_context()
            ref_logp = torch.cat(ref_chunks, dim=0)
        finally:
            for n, p in ref_param_refs.items():
                p.copy_(saved_cur[n])
            del saved_cur

    # Keep model.train() active for HF gradient checkpointing while freezing ONLY dropout layers!
    model.train()
    disabled_drops = _set_dropouts_eval(model)
    optimizer.zero_grad(set_to_none=True)
    total_comp_tokens = comp_mask.sum().clamp_min(1.0)
    grpo_loss_val = 0.0
    mean_kl_val = 0.0
    try:
        # Chunk B*G into micro-batches of size <= B so Stage-3 peak VRAM matches Stage 2!
        for s_i in range(0, B * G, chunk_sz):
            e_i = min(s_i + chunk_sz, B * G)
            cm_c = comp_mask[s_i:e_i]
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                new_logp_c = model.compute_completion_logprobs(
                    mol_a_exp[s_i:e_i],
                    mol_b_exp[s_i:e_i] if mol_b_exp is not None else None,
                    p_ids_exp[s_i:e_i],
                    p_mask_exp[s_i:e_i],
                    gen_ids[s_i:e_i],
                    cm_c,
                    **_slice_span_kw(s_i, e_i),
                )
                log_ratio = (new_logp_c - old_logp[s_i:e_i]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv_c = advantages[s_i:e_i].unsqueeze(1)
                surr1 = ratio * adv_c
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_c
                pg_loss = -torch.min(surr1, surr2)
                kl_diff = (ref_logp[s_i:e_i] - new_logp_c).clamp(-10.0, 10.0)
                kl_pen = torch.exp(kl_diff) - kl_diff - 1.0
                token_loss = (pg_loss + kl_beta * kl_pen) * cm_c
                grpo_chunk_loss = token_loss.sum() / total_comp_tokens
                grpo_loss_val += float(grpo_chunk_loss.detach().item())
                mean_kl_val += float(((kl_pen * cm_c).sum() / total_comp_tokens).detach().item())
            if torch.isfinite(grpo_chunk_loss):
                if scaler is not None:
                    scaler.scale(grpo_chunk_loss).backward()
                else:
                    grpo_chunk_loss.backward()
            model.clear_bridge_context()
            del new_logp_c, log_ratio, ratio, surr1, surr2, pg_loss, kl_diff, kl_pen, token_loss, grpo_chunk_loss
    finally:
        for sub in disabled_drops:
            sub.train()

    # Pass 2: decoupled SFT anchor backward (mathematically identical gradients, ~50% lower activation peak!)
    model.train()
    total_loss_val = grpo_loss_val
    if anchor_batch is not None and sft_anchor_weight > 0.0:
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            a_out = model(anchor_batch, lm_loss_weight=0.5, task_loss_weight=1.0)
            a_loss = a_out["loss"]
        if a_loss is not None and torch.isfinite(a_loss):
            scaled_a = float(sft_anchor_weight) * a_loss
            total_loss_val += float(scaled_a.detach().item())
            if scaler is not None:
                scaler.scale(scaled_a).backward()
            else:
                scaled_a.backward()
        model.clear_bridge_context()

    if scaler is not None:
        scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_grad_norm)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    if not was_training:
        model.eval()

    return {
        "grpo_loss": grpo_loss_val,
        "total_loss": total_loss_val,
        "mean_reward": float(rewards.mean().item()),
        "mean_acc": float(np.mean(acc_list)) if acc_list else 0.0,
        "mean_cons": float(np.mean(cons_list)) if cons_list else 0.0,
        "mean_kl": mean_kl_val,
    }


# ---------------------------------------------------------------------------
# Fast Validation Scorer (Tracks Official FS-Mol ΔAUPRC + Stereo Cliff Acc!)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_validation_score(
    model: QuantumVisionLLM,
    val_records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    *,
    batch_size: int = 16,
    max_seq_len: int = 512,
    prompt_mode: str = "with_smiles",
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
    seed: int = 42,
    max_val_per_benchmark: int = 2048,
    eval_gen_samples: int = 0,
    gen_max_new_tokens: int = 24,
    gen_weight: float = 0.30,
) -> Dict[str, float]:
    """Evaluate validation split across ALL 40 FS-Mol val assays (no 12-assay truncation!)
    with pharmacology-prioritized weighting (70% FS-Mol AUROC+ΔAUPRC, 15% stereo_cliff, 15% chidek)."""
    if not val_records:
        return {"val_score": 0.0}

    by_bm_recs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_records:
        by_bm_recs[canonical_benchmark(r.get("benchmark", ""))].append(r)

    selected_recs: List[Dict[str, Any]] = []
    for bm_k in sorted(by_bm_recs.keys()):
        recs_k = by_bm_recs[bm_k]
        if max_val_per_benchmark > 0 and len(recs_k) > max_val_per_benchmark:
            if bm_k == "fsmol_zeroshot":
                # v6.2: Per-assay balanced cap (<=64 mols/assay) so ALL 40/40 official val assays
                # are scored cleanly on every periodic check (fixes greedy 12-assay truncation!).
                by_a: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for r in recs_k:
                    aid = str((r.get("metadata") or {}).get("assay_chembl_id") or "")
                    by_a[aid].append(r)
                per_assay_cap = max(8, min(64, max(max_val_per_benchmark, 2560) // max(len(by_a), 1)))
                picked: List[Dict[str, Any]] = []
                for aid in sorted(by_a.keys()):
                    arows = by_a[aid]
                    if len(arows) <= per_assay_cap:
                        picked.extend(arows)
                    else:
                        pos_r = [x for x in arows if int(x.get("target_value", 0)) == 1]
                        neg_r = [x for x in arows if int(x.get("target_value", 0)) != 1]
                        n_pos = max(1, min(len(pos_r), int(round(per_assay_cap * len(pos_r) / len(arows)))))
                        n_neg = max(1, min(len(neg_r), per_assay_cap - n_pos))
                        sp = max(1, len(pos_r) // max(n_pos, 1))
                        sn = max(1, len(neg_r) // max(n_neg, 1))
                        picked.extend(pos_r[::sp][:n_pos])
                        picked.extend(neg_r[::sn][:n_neg])
                selected_recs.extend(picked)
            else:
                step_s = max(1, len(recs_k) // max_val_per_benchmark)
                selected_recs.extend(recs_k[::step_s][:max_val_per_benchmark])
        else:
            selected_recs.extend(recs_k)

    # Evaluate BOTH with_smiles and blind when prompt_mode == "mixed" so blind physics is always monitored!
    eval_modes = ["with_smiles", "blind"] if prompt_mode == "mixed" else [prompt_mode]
    collator = QuantumBatchCollator(
        mode=model.mode, tokenizer=model.tokenizer, max_seq_len=max_seq_len, include_targets_in_lm=False
    )
    model.eval()
    mode_metrics: Dict[str, Dict[str, float]] = {}

    for pm in eval_modes:
        ds = QuantumMolDataset(selected_recs, cache, prompt_mode=pm, seed=seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collator)
        fsmol_by_assay: Dict[str, Tuple[List[int], List[float]]] = defaultdict(lambda: ([], []))
        stereo_correct: List[float] = []
        chidek_correct: List[float] = []
        try:
            for batch in loader:
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    out = model(batch, perturb_mode="none")
                model.clear_bridge_context()
                targets = batch["targets"]
                for bm, bpred in out["preds_by_benchmark"].items():
                    idxs = bpred["indices"]
                    if bm == "fsmol_zeroshot":
                        probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                        ys = targets["y_cls"][idxs].numpy()
                        for loc, i in enumerate(idxs):
                            aid = batch["assay_chembl_ids"][i]
                            fsmol_by_assay[aid][0].append(int(round(float(ys[loc]))))
                            fsmol_by_assay[aid][1].append(float(probs[loc]))
                    elif bm == "fsmol_stereo_cliff":
                        probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                        ys = targets["y_cls"][idxs].numpy()
                        for loc in range(len(idxs)):
                            yp = 1 if float(probs[loc]) > 0.5 + 1e-7 else 0
                            stereo_correct.append(1.0 if yp == int(round(float(ys[loc]))) else 0.0)
                    elif bm == "chidek_optical":
                        probs = torch.sigmoid(bpred["logits"]).cpu().numpy()
                        ys = targets["y_cls"][idxs].numpy()
                        for loc in range(len(idxs)):
                            yp = 1 if float(probs[loc]) > 0.5 + 1e-7 else 0
                            chidek_correct.append(1.0 if yp == int(round(float(ys[loc]))) else 0.0)
        finally:
            model.clear_bridge_context()

        mm: Dict[str, float] = {}
        if fsmol_by_assay:
            daps = [safe_delta_auprc(ys, ps) for ys, ps in fsmol_by_assay.values() if len(set(ys)) >= 2]
            aucs = [safe_auroc(ys, ps) for ys, ps in fsmol_by_assay.values() if len(set(ys)) >= 2]
            mm["fsmol_delta_auprc"] = float(np.mean(daps)) if daps else 0.0
            mm["fsmol_auroc"] = float(np.mean(aucs)) if aucs else 0.5
        if stereo_correct:
            mm["stereo_cliff_acc"] = float(np.mean(stereo_correct))
        if chidek_correct:
            mm["chidek_acc"] = float(np.mean(chidek_correct))
        mode_metrics[pm] = mm

    metrics: Dict[str, float] = {}
    for pm, mm in mode_metrics.items():
        for k, v in mm.items():
            metrics[f"val_{pm}_{k}"] = v
    # Average across evaluated prompt modes for balanced checkpoint selection
    weighted_num = 0.0
    weighted_den = 0.0
    if any("fsmol_auroc" in mm for mm in mode_metrics.values()):
        avg_dap = float(np.mean([mm["fsmol_delta_auprc"] for mm in mode_metrics.values() if "fsmol_delta_auprc" in mm]))
        avg_auc = float(np.mean([mm["fsmol_auroc"] for mm in mode_metrics.values() if "fsmol_auroc" in mm]))
        metrics["val_fsmol_delta_auprc"] = avg_dap
        metrics["val_fsmol_auroc"] = avg_auc
        fs_term = 0.5 * (2.0 * (avg_auc - 0.5)) + 0.5 * (2.0 * avg_dap)
        weighted_num += 0.70 * fs_term
        weighted_den += 0.70
    if any("stereo_cliff_acc" in mm for mm in mode_metrics.values()):
        avg_sc = float(np.mean([mm["stereo_cliff_acc"] for mm in mode_metrics.values() if "stereo_cliff_acc" in mm]))
        metrics["val_stereo_cliff_acc"] = avg_sc
        weighted_num += 0.15 * (2.0 * (avg_sc - 0.5))
        weighted_den += 0.15
    if any("chidek_acc" in mm for mm in mode_metrics.values()):
        avg_ch = float(np.mean([mm["chidek_acc"] for mm in mode_metrics.values() if "chidek_acc" in mm]))
        metrics["val_chidek_acc"] = avg_ch
        weighted_num += 0.15 * (2.0 * (avg_ch - 0.5))
        weighted_den += 0.15

    # Optional stratified generation accuracy check (used by Stage-2 & Stage-3 checkpoint selection!)
    if eval_gen_samples > 0 and model.mode == "llm_full" and model.llm is not None and model.tokenizer is not None:
        gen_recs: List[Dict[str, Any]] = []
        verif_bms = [k for k in sorted(by_bm_recs.keys()) if k in VERIFIABLE_GRPO_BENCHMARKS]
        per_bm_g = max(4, eval_gen_samples // max(len(verif_bms), 1))
        for bm_k in verif_bms:
            rk = by_bm_recs[bm_k]
            if bm_k == "fsmol_zeroshot":
                # Stratified 1 Active + 1 Inactive per distinct val assay (never class-imbalanced!)
                by_a_g: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = defaultdict(lambda: ([], []))
                for r in rk:
                    aid_g = str((r.get("metadata") or {}).get("assay_chembl_id") or "")
                    if int(r.get("target_value", 0)) == 1:
                        by_a_g[aid_g][0].append(r)
                    else:
                        by_a_g[aid_g][1].append(r)
                picked_g: List[Dict[str, Any]] = []
                for aid_g in sorted(a for a, (ps, ns) in by_a_g.items() if ps and ns):
                    picked_g.append(by_a_g[aid_g][0][0])
                    picked_g.append(by_a_g[aid_g][1][0])
                    if len(picked_g) >= per_bm_g:
                        break
                gen_recs.extend(picked_g[:per_bm_g] if picked_g else rk[:per_bm_g])
            elif bm_k in ("fsmol_stereo_cliff", "chidek_optical"):
                # Keep matched pairs intact, prioritizing enantiomers first then diastereomers!
                by_p_g: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for r in rk:
                    pid_g = str((r.get("metadata") or {}).get("pair_id") or r.get("task_id"))
                    by_p_g[pid_g].append(r)
                en_pids = sorted(
                    pid for pid, grp in by_p_g.items()
                    if len(grp) == 2 and (grp[0].get("metadata") or {}).get("subset") == "enantiomer"
                )
                oth_pids = sorted(pid for pid, grp in by_p_g.items() if len(grp) == 2 and pid not in en_pids)
                picked_p: List[Dict[str, Any]] = []
                for pid in en_pids + oth_pids:
                    if len(picked_p) + 2 > per_bm_g:
                        break
                    picked_p.extend(by_p_g[pid])
                gen_recs.extend(picked_p if picked_p else rk[: (per_bm_g // 2) * 2])
            else:
                st_g = max(1, len(rk) // per_bm_g)
                gen_recs.extend(rk[::st_g][:per_bm_g])
        if gen_recs:
            gen_pm = "with_smiles" if (prompt_mode == "with_smiles" or getattr(model, "arm", "") == "smiles_only") else "blind"
            ds_g = QuantumMolDataset(gen_recs, cache, prompt_mode=gen_pm, seed=seed)
            is_large_llm = (model.d_hidden >= 4096) or (model.llm is not None and model._is_moe_model(model.llm))
            gen_bs = min(batch_size, 2 if is_large_llm else 4)
            loader_g = DataLoader(ds_g, batch_size=max(1, gen_bs), shuffle=False, num_workers=0, collate_fn=collator)
            gen_ok: List[float] = []
            gen_parsed: List[float] = []
            for gb in loader_g:
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    g_txts = model.generate_text(gb, max_new_tokens=gen_max_new_tokens, do_sample=False)
                y_cls_t = gb["targets"]["y_cls"]
                for i in range(len(gb["benchmarks"])):
                    yc = float(y_cls_t[i].item()) if math.isfinite(float(y_cls_t[i].item())) else None
                    gold = _canonical_target_answer(gb["target_texts"][i], gb["benchmarks"][i], y_cls=yc)
                    pred, _ = parse_generated_answer(str(g_txts[i]), gb["benchmarks"][i])
                    gen_parsed.append(1.0 if pred is not None else 0.0)
                    gen_ok.append(1.0 if (gold is not None and pred == gold) else 0.0)
            val_gen = float(np.mean(gen_ok)) if gen_ok else 0.0
            val_gen_pr = float(np.mean(gen_parsed)) if gen_parsed else 0.0
            metrics["val_gen_acc"] = val_gen
            metrics["val_gen_parse_rate"] = val_gen_pr
            gw = max(0.0, float(gen_weight))
            weighted_num += gw * (2.0 * (val_gen - 0.5))
            weighted_den += gw

    metrics["val_score"] = float(weighted_num / weighted_den) if weighted_den > 0.0 else 0.0
    return metrics


# ---------------------------------------------------------------------------
# Main 3-Stage Training Orchestrator
# ---------------------------------------------------------------------------

def _is_gate_param(name: str) -> bool:
    low = name.lower()
    # Keep bilinear_scale / reg_scale at 1x LR (never 10x!) so logits never saturate prematurely!
    return any(
        tok in low
        for tok in (
            "gamma_attn",
            "gamma_ffn",
            "eta_",
            "beta_aux",
            "prefix_scale",
        )
    )


def _is_no_weight_decay_param(name: str, param: nn.Parameter) -> bool:
    if param.ndim <= 1 or _is_gate_param(name):
        return True
    low = name.lower()
    return any(
        tok in low
        for tok in (
            "bias",
            "norm",
            "hc_stream_scale",
            "log_vars",
            "slot_",
            "ext_token_bias",
            "bilinear_scale",
            "reg_scale",
        )
    )


def build_optimizer_and_scheduler(
    model: QuantumVisionLLM,
    *,
    lr: float,
    llm_lr: float,
    weight_decay: float,
    max_steps: int,
    packer_lr_scale: float = 1.0,
    gate_lr_scale: float = 1.5,
    stage1_warm_keys: Optional[set[str]] = None,
    stage1_lr_scale: float = 0.15,
    stage1_freeze_steps: int = 0,
    res_gate_lr_scale: float = 1.0,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    gate_params: List[nn.Parameter] = []
    res_gate_params: List[nn.Parameter] = []
    chem_decay: List[nn.Parameter] = []
    chem_nodecay: List[nn.Parameter] = []
    packer_decay: List[nn.Parameter] = []
    packer_nodecay: List[nn.Parameter] = []
    stage1_decay: List[nn.Parameter] = []
    stage1_nodecay: List[nn.Parameter] = []
    llm_decay: List[nn.Parameter] = []
    llm_nodecay: List[nn.Parameter] = []

    warm_set = stage1_warm_keys or set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = _is_no_weight_decay_param(name, p)
        if warm_set and name in warm_set and (stage1_lr_scale < 0.999 or stage1_freeze_steps > 0):
            # Protect Stage-1 converged dual-encoder / packer / ESM-2 / chiral weights with warmup freeze + gentle LR!
            (stage1_nodecay if no_wd else stage1_decay).append(p)
            continue
        if "llm_res_gate" in name and res_gate_lr_scale < 0.999:
            res_gate_params.append(p)
            continue
        if _is_gate_param(name):
            gate_params.append(p)
            continue
        if name.startswith("llm."):
            (llm_nodecay if no_wd else llm_decay).append(p)
        elif name.startswith("packer.") and packer_lr_scale < 0.999:
            (packer_nodecay if no_wd else packer_decay).append(p)
        else:
            (chem_nodecay if no_wd else chem_decay).append(p)

    groups: List[Dict[str, Any]] = []
    group_is_s1: List[bool] = []
    if chem_decay:
        groups.append({"params": chem_decay, "lr": lr, "weight_decay": weight_decay})
        group_is_s1.append(False)
    if chem_nodecay:
        groups.append({"params": chem_nodecay, "lr": lr, "weight_decay": 0.0})
        group_is_s1.append(False)
    if gate_params:
        # Gentle 1.5x gate LR (1.0x in Stage 3) so q/k/v/o_proj align first without slamming gates shut!
        groups.append({"params": gate_params, "lr": lr * gate_lr_scale, "weight_decay": 0.0})
        group_is_s1.append(False)
    if res_gate_params:
        groups.append({"params": res_gate_params, "lr": lr * res_gate_lr_scale, "weight_decay": 0.0})
        group_is_s1.append(False)
    if packer_decay:
        groups.append({"params": packer_decay, "lr": lr * packer_lr_scale, "weight_decay": weight_decay})
        group_is_s1.append(False)
    if packer_nodecay:
        groups.append({"params": packer_nodecay, "lr": lr * packer_lr_scale, "weight_decay": 0.0})
        group_is_s1.append(False)
    if stage1_decay:
        groups.append({"params": stage1_decay, "lr": lr * stage1_lr_scale, "weight_decay": weight_decay})
        group_is_s1.append(True)
    if stage1_nodecay:
        groups.append({"params": stage1_nodecay, "lr": lr * stage1_lr_scale, "weight_decay": 0.0})
        group_is_s1.append(True)
    if llm_decay:
        groups.append({"params": llm_decay, "lr": llm_lr, "weight_decay": weight_decay})
        group_is_s1.append(False)
    if llm_nodecay:
        groups.append({"params": llm_nodecay, "lr": llm_lr, "weight_decay": 0.0})
        group_is_s1.append(False)

    opt = torch.optim.AdamW(groups)
    # 5% warmup (capped at 200 steps -> 200 steps at 4,000 steps; scales down cleanly for short runs)
    warmup = max(1, min(200, max(1, max_steps // 20)))
    freeze_s1 = max(0, int(stage1_freeze_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    def _s1_lr_lambda(step: int) -> float:
        if step < freeze_s1:
            return 0.0
        post_step = step - freeze_s1
        rem = max(1, max_steps - freeze_s1)
        post_warm = max(1, min(50, max(1, rem // 10)))
        if post_step < post_warm:
            return float(post_step + 1) / float(post_warm)
        prog = float(post_step - post_warm) / float(max(1, rem - post_warm))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    lambdas = [(_s1_lr_lambda if (is_s1 and freeze_s1 > 0) else _lr_lambda) for is_s1 in group_is_s1]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambdas)
    return opt, sched


def train_main(args: argparse.Namespace) -> Path:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    state_dir = out_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)

    stage = int(args.stage)
    mode = "fast_probe" if stage == 1 else "llm_full"
    benchmarks = parse_benchmark_list(args.benchmarks)
    device, eff_dtype, dtype_amp, use_amp, use_scaler = resolve_device_and_dtype(args.device, args.dtype)
    amp_device = "cuda" if device.type == "cuda" else "cpu"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if (use_scaler and device.type == "cuda") else None

    cache = FeatureCacheStore()
    cdir_p = Path(args.cache_dir) if args.cache_dir else None
    has_pooled_on_disk = bool(cdir_p is not None and cdir_p.exists() and any(cdir_p.rglob("*_pooled*.pt")))
    cache.load_molecules_jsonl(
        Path(args.data_dir), benchmarks, skip_fsmol_coords_if_indexed=has_pooled_on_disk
    )
    cache.load_cache_dir(
        cdir_p,
        benchmarks,
        arm=args.arm,
        disable_pubchemdeberta=bool(getattr(args, "no_pubchemdeberta", False)),
    )
    fdims = cache.infer_feature_dims()

    train_records = load_task_records(Path(args.data_dir), benchmarks, split="train")
    val_records = load_task_records(Path(args.data_dir), benchmarks, split="val")
    if not train_records:
        raise RuntimeError(f"No training records found under {args.data_dir} for benchmarks={benchmarks}")

    head_v = int(getattr(args, "head_version", 6))
    cfg = ModelConfig(
        mode=mode,
        arm=args.arm,
        bridge=args.bridge,
        llm_name=args.llm_name,
        dtype=eff_dtype,
        load_in_4bit=bool(args.load_in_4bit and device.type == "cuda"),
        use_pareto_fusion=not bool(args.no_pareto_fusion),
        use_extensive_stream=not bool(args.no_extensive_stream),
        use_uncertainty_weighting=bool(args.use_uncertainty_weighting),
        head_version=head_v,
        feature_dims=fdims,
    )
    model = QuantumVisionLLM(cfg).to(device)

    stage1_warm_keys: set[str] = set()
    eff_stage1_lr_scale = float(getattr(args, "stage1_lr_scale", 0.15))
    raw_freeze_steps = int(getattr(args, "stage1_freeze_steps", -1))
    eff_stage1_freeze_steps: Optional[int] = None
    stage1_warm_active = False

    # Peek resumable checkpoint metadata FIRST so standalone `--resume-training` always rebuilds
    # identical optimizer param groups even if `--init-from-stage1` was omitted on restart!
    rt_ckpt: Optional[Dict[str, Any]] = None
    if getattr(args, "resume_training", None) and Path(args.resume_training).exists():
        rt_ckpt = torch.load(args.resume_training, map_location="cpu", weights_only=False)
        saved_warm = rt_ckpt.get("stage1_warm_keys")
        if isinstance(saved_warm, list) and saved_warm:
            stage1_warm_keys = {str(k) for k in saved_warm}
            stage1_warm_active = True
            if rt_ckpt.get("stage1_lr_scale") is not None:
                eff_stage1_lr_scale = float(rt_ckpt["stage1_lr_scale"])
            # Default missing key in legacy v4 latest.pt to 0 so resuming v4 never adds a retroactive freeze!
            eff_stage1_freeze_steps = int(rt_ckpt.get("stage1_freeze_steps", 0))

    def _non_llm_state_shapes(m: nn.Module) -> Dict[str, Tuple[int, ...]]:
        """Collect non-LLM parameter/buffer shapes without ever calling `m.llm.state_dict()`
        (avoids walking 35B params / 38 GiB CPU PLE / bitsandbytes 4-bit quant_state on warm-start!)."""
        shapes: Dict[str, Tuple[int, ...]] = {}
        for cname, child in m.named_children():
            if cname == "llm":
                continue
            for k, v in child.state_dict().items():
                shapes[f"{cname}.{k}"] = tuple(v.shape)
        for pname, p in m.named_parameters(recurse=False):
            shapes[pname] = tuple(p.shape)
        return shapes

    if getattr(args, "init_from_stage1", None):
        from quvis_pharm.distill import resolve_checkpoint_path

        s1_path = resolve_checkpoint_path(args.init_from_stage1, cache_dir=args.cache_dir)
        s1_ckpt = torch.load(s1_path, map_location="cpu", weights_only=False)
        s1_state_raw = s1_ckpt.get("model_state") or {}
        cur_shapes = _non_llm_state_shapes(model)
        loadable_prefixes = ("packer.", "target_esm2_proj.", "eta_esm2", "heads.")
        s1_matched = {
            k: v
            for k, v in s1_state_raw.items()
            if (k.startswith(loadable_prefixes) or k == "eta_esm2")
            and k in cur_shapes
            and cur_shapes[k] == tuple(v.shape)
        }
        _, unexpected_s1 = model.load_state_dict(s1_matched, strict=False)
        # Protect ONLY parameters actually trained in Stage 1 (recorded in `trained_keys`) so
        # untrained Stage-2-only packer paths (`diff_projs`, `ext_level_projs`, `aux_proj_*`,
        # `slot_a/b_embed`) stay at full 1.0x LR for Chem-DeepStack alignment!
        _s2_only_tokens = (
            "fsmol_cls.", "fsmol_reg.", "stereo_cliff_cls.", "chidek_cls.", "llm_res_gate",
            "diff_projs.", "global_pair_proj.", "ext_pair_", "ext_elec_pair_", "ext_unimol_pair",
            "chiral_frame_proj.", "chiral_frame_pair", "ext_level_projs.", "ext_token_bias",
            "slot_a_embed", "slot_b_embed", "aux_proj_l0_odd.", "aux_proj_l1.", "aux_proj_l2.",
            "eta_ax", "eta_odd_pair",
            "pool_mv_", "pool_level_projs.", "dual_to_level_", "chiral_kv_",
        )
        s1_trained = s1_ckpt.get("trained_keys")
        if not stage1_warm_keys:
            if isinstance(s1_trained, list) and s1_trained:
                stage1_warm_keys = {str(k) for k in s1_trained if str(k) in s1_matched and not any(tok in str(k) for tok in ("fsmol_cls.", "fsmol_reg.", "stereo_cliff_cls.", "chidek_cls.", "llm_res_gate"))}
            else:
                stage1_warm_keys = {
                    k for k in s1_matched if not any(tok in k for tok in _s2_only_tokens)
                }
        stage1_warm_active = bool(stage1_warm_keys)
        # Zero LLM residual gates so Step 0 of Stage 2 matches Stage 1 bit-for-bit!
        # Keep chidek_llm_res_gate frozen at 0.0 (no assay text -> pure 0o optical rotation!).
        # In v6.2 (head_version >= 6), also freeze cliff_llm_res_gate at 0.0 to prevent Stage-2
        # regression on unseen stereo-cliff assays!
        with torch.no_grad():
            if model.packer.has_chem:
                if hasattr(model.heads, "fsmol_llm_res_gate"):
                    model.heads.fsmol_llm_res_gate.fill_(0.0)
                if hasattr(model.heads, "cliff_llm_res_gate"):
                    model.heads.cliff_llm_res_gate.fill_(0.0)
                    if cfg.head_version >= 6:
                        model.heads.cliff_llm_res_gate.requires_grad_(False)
                if hasattr(model.heads, "chidek_llm_res_gate"):
                    model.heads.chidek_llm_res_gate.fill_(0.0)
                    model.heads.chidek_llm_res_gate.requires_grad_(False)
        s1_d = s1_ckpt.get("d_hidden")
        if s1_d is not None and int(s1_d) != int(model.d_hidden):
            logger.warning(
                "Stage-1 checkpoint d_hidden=%s != Stage-2 d_hidden=%d; loaded %d/%d shape-matched tensors (packer + d_atom heads).",
                s1_d,
                model.d_hidden,
                len(s1_matched),
                len(s1_state_raw),
            )
        else:
            logger.info(
                "Warm-started Stage 2 from Stage-1 dual encoder %s (%d/%d tensors loaded, %d protected at %.2fx LR, %d unexpected; LLM residual gates zeroed).",
                s1_path,
                len(s1_matched),
                len(s1_state_raw),
                len(stage1_warm_keys),
                eff_stage1_lr_scale,
                len(unexpected_s1),
            )
    elif args.init_packer_from:
        from quvis_pharm.distill import resolve_checkpoint_path

        init_path = resolve_checkpoint_path(args.init_packer_from, cache_dir=args.cache_dir)
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        cur_shapes = _non_llm_state_shapes(model)
        packer_state = {
            k: v
            for k, v in (init_ckpt.get("model_state") or {}).items()
            if k.startswith("packer.") and k in cur_shapes and cur_shapes[k] == tuple(v.shape)
        }
        missing, unexpected = model.load_state_dict(packer_state, strict=False)
        logger.info(
            "Initialized packer from %s (%d/%d shape-matched tensors loaded, %d unexpected).",
            init_path,
            len(packer_state),
            sum(1 for k in (init_ckpt.get("model_state") or {}) if k.startswith("packer.")),
            len(unexpected),
        )

    teacher_targets_map: Optional[Any] = None
    distill_meta: Optional[Dict[str, Any]] = None
    if getattr(args, "distill_targets", None):
        from quvis_pharm.distill import load_teacher_targets

        dt_path = Path(args.distill_targets)
        teacher_targets_map, distill_meta = load_teacher_targets(dt_path)
        logger.info(
            "Loaded %d offline teacher distillation targets from %s (teacher=%s, w_kl=%.2f, w_pair=%.2f, w_repr=%.2f, T=%.1f).",
            len(teacher_targets_map),
            dt_path,
            distill_meta.get("teacher_llm_name", "?"),
            float(args.distill_weight),
            float(getattr(args, "distill_pair_rank_weight", 0.5)),
            float(args.distill_repr_weight),
            float(args.distill_temp),
        )

    if args.resume:
        res_ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(res_ckpt["model_state"], strict=False)
        logger.info("Resumed trainable weights from %s.", args.resume)

    atomic_write_json(
        out_dir / "config.json",
        {
            "stage": stage,
            "mode": mode,
            "arm": args.arm,
            "bridge": args.bridge,
            "llm_name": args.llm_name,
            "benchmarks": benchmarks,
            "seed": args.seed,
            "max_steps": args.max_steps,
            "init_from_stage1": str(args.init_from_stage1) if getattr(args, "init_from_stage1", None) else None,
            "stage1_lr_scale": float(getattr(args, "stage1_lr_scale", 0.15)) if stage1_warm_keys else None,
            "distillation": (
                {
                    "distill_targets": str(args.distill_targets),
                    "distill_weight": float(args.distill_weight),
                    "distill_repr_weight": float(args.distill_repr_weight),
                    "distill_temp": float(args.distill_temp),
                    "init_packer_from": str(args.init_packer_from) if args.init_packer_from else None,
                    "teacher_meta": distill_meta,
                }
                if teacher_targets_map is not None
                else None
            ),
            "model_config": cfg.to_dict(),
        },
    )

    # If resuming a Stage-1-warm-started run without re-passing --init-from-stage1, keep frozen gates frozen
    # (ONLY when chem is enabled; `smiles_only` needs live LLM readout gates!)
    if stage == 2 and model.packer.has_chem and stage1_warm_active and hasattr(model.heads, "chidek_llm_res_gate"):
        model.heads.chidek_llm_res_gate.requires_grad_(False)
    if stage == 2 and model.packer.has_chem and cfg.head_version >= 6 and hasattr(model.heads, "cliff_llm_res_gate"):
        with torch.no_grad():
            model.heads.cliff_llm_res_gate.fill_(0.0)
        model.heads.cliff_llm_res_gate.requires_grad_(False)
    if stage == 2 and stage1_warm_active and eff_stage1_freeze_steps is None:
        eff_stage1_freeze_steps = (
            max(0, raw_freeze_steps)
            if raw_freeze_steps >= 0
            else min(200, max(1, int(args.max_steps) // 6))
        )
        if eff_stage1_freeze_steps > 0:
            logger.info(
                "Stage-2 Warmup Freeze active: protecting %d Stage-1 params at lr=0.0 for Steps 1..%d while Chem-DeepStack + LoRA + <answer> align.",
                len(stage1_warm_keys),
                eff_stage1_freeze_steps,
            )
    resolved_freeze_steps = int(eff_stage1_freeze_steps or 0)

    # Stage-aware optimizer scales:
    # - Stage 2 warm-started from Stage 1: freeze Stage-1 params for `eff_stage1_freeze_steps`
    #   (lr=0.0), then unfreeze at gentle 0.15x LR; keep LoRA gentle (<= 2e-5 so Span-1 h_assay
    #   doesn't drift before Chem-DeepStack warms up!), and gently open fsmol/cliff residual gates (0.5x LR).
    packer_lr_scale = 0.60 if (stage == 2 and args.init_packer_from and not stage1_warm_active) else 1.0
    gate_lr_scale = 1.0 if stage == 3 else 1.5
    eff_lr = args.grpo_lr if stage == 3 else args.lr
    eff_llm_lr = (
        args.grpo_llm_lr
        if stage == 3
        else (min(float(args.llm_lr), 2e-5) if (stage == 2 and stage1_warm_active) else args.llm_lr)
    )
    eff_infonce_weight = (
        min(float(args.infonce_weight), 0.10) if (stage == 2 and stage1_warm_active) else float(args.infonce_weight)
    )
    opt, sched = build_optimizer_and_scheduler(
        model,
        lr=eff_lr,
        llm_lr=eff_llm_lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        packer_lr_scale=packer_lr_scale,
        gate_lr_scale=gate_lr_scale,
        stage1_warm_keys=stage1_warm_keys if (stage == 2 and stage1_warm_active) else None,
        stage1_lr_scale=eff_stage1_lr_scale,
        stage1_freeze_steps=resolved_freeze_steps if (stage == 2 and stage1_warm_active) else 0,
        res_gate_lr_scale=0.50 if (stage == 2 and stage1_warm_active) else 1.0,
    )

    def _save_ckpt(path: Path, step: int, best_score: float, *, include_opt: bool = False) -> None:
        payload: Dict[str, Any] = {
            "stage": stage,
            "seed": args.seed,
            "step": step,
            "best_step": step,
            "best_score": best_score,
            "benchmarks": benchmarks,
            "stage1_warm_keys": sorted(stage1_warm_keys) if stage1_warm_active else [],
            "stage1_lr_scale": float(eff_stage1_lr_scale) if stage1_warm_active else 1.0,
            "stage1_freeze_steps": resolved_freeze_steps if stage1_warm_active else 0,
            "model_config": cfg.to_dict(),
            "model_state": model.trainable_state_dict(),
        }
        if include_opt:
            payload["optimizer_state"] = opt.state_dict()
            payload["scheduler_state"] = sched.state_dict()
        atomic_torch_save(path, payload)

    def _mark_completed(final_best_score: float) -> None:
        atomic_write_json(
            out_dir / "completed.json",
            {
                "stage": stage,
                "seed": args.seed,
                "max_steps": int(args.max_steps),
                "best_score": float(final_best_score),
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )

    # Optional mid-stage resumable training state restoration (for Colab disconnect resilience!)
    start_step = 1
    resumed_best_score = -1e9
    if rt_ckpt is not None:
        model.load_trainable_state_dict(rt_ckpt["model_state"], strict=False)
        try:
            if "optimizer_state" in rt_ckpt:
                opt.load_state_dict(rt_ckpt["optimizer_state"])
            if "scheduler_state" in rt_ckpt:
                sched.load_state_dict(rt_ckpt["scheduler_state"])
        except Exception as opt_err:
            logger.warning("Could not restore optimizer/scheduler state cleanly (%s); continuing with model weights.", opt_err)
        start_step = int(rt_ckpt.get("step", rt_ckpt.get("best_step", 0))) + 1
        resumed_best_score = float(rt_ckpt.get("best_score", -1e9))
        logger.info("Resumed mid-stage training from %s at step %d (best_score=%.4f).", args.resume_training, start_step, resumed_best_score)

    # ---- Stage 3: Physics-Verified GRPO / RLVR ----
    if stage == 3:
        verifiable = [r for r in train_records if canonical_benchmark(r["benchmark"]) in VERIFIABLE_GRPO_BENCHMARKS]
        if not verifiable:
            raise RuntimeError("Stage 3 GRPO requires at least one verifiable pharmacology benchmark.")
        ref_state = {k: v.detach().cpu().clone() for k, v in model.trainable_state_dict().items()}
        ref_refs = {n: p for n, p in model.named_parameters() if n in ref_state}
        ds_grpo = QuantumMolDataset(verifiable, cache, prompt_mode=args.prompt_mode, seed=args.seed)
        ds_anc = QuantumMolDataset(train_records, cache, prompt_mode=args.prompt_mode, seed=args.seed + 7)
        coll = QuantumBatchCollator(mode="llm_full", tokenizer=model.tokenizer, max_seq_len=args.max_seq_len, include_targets_in_lm=True)
        sampler_g = AssayAwareBalancedBatchSampler(verifiable, args.batch_size, args.max_steps, seed=args.seed)
        sampler_a = AssayAwareBalancedBatchSampler(train_records, args.batch_size, args.max_steps, seed=args.seed + 11)
        loader_g = iter(DataLoader(ds_grpo, batch_sampler=sampler_g, num_workers=0, collate_fn=coll))
        loader_a = iter(DataLoader(ds_anc, batch_sampler=sampler_a, num_workers=0, collate_fn=coll))

        best_path = state_dir / "best.pt"
        val_bs = max(2, int(args.val_batch_size) if args.val_batch_size > 0 else args.batch_size)
        if start_step == 1 or not best_path.exists():
            # Evaluate Step-0 (Stage-2 baseline) FIRST and save as initial best.pt so GRPO can NEVER regress Stage 2!
            val_m0 = evaluate_validation_score(
                model, val_records, cache, batch_size=val_bs, max_seq_len=args.max_seq_len,
                prompt_mode=args.prompt_mode, amp_device=amp_device, dtype_amp=dtype_amp, use_amp=use_amp, seed=args.seed,
                eval_gen_samples=60, gen_max_new_tokens=args.grpo_max_new_tokens,
            )
            best_score = float(val_m0["val_score"])
            _save_ckpt(best_path, 0, best_score)
            logger.info("[Stage3-Val step 0 (Stage-2 baseline)] %s", json.dumps({k: round(v, 4) for k, v in val_m0.items()}))
        else:
            best_score = resumed_best_score
            for _ in range(start_step - 1):
                next(loader_g)
                if args.grpo_sft_anchor_weight > 0:
                    next(loader_a)

        for step in range(start_step, args.max_steps + 1):
            batch_g = next(loader_g)
            batch_a = next(loader_a) if args.grpo_sft_anchor_weight > 0 else None
            st = grpo_step(
                model,
                ref_state,
                batch_g,
                opt,
                group_size=args.grpo_group_size,
                max_new_tokens=args.grpo_max_new_tokens,
                temperature=args.grpo_temperature,
                clip_eps=args.grpo_clip_eps,
                kl_beta=args.grpo_kl_beta,
                ref_param_refs=ref_refs,
                amp_device=amp_device,
                dtype_amp=dtype_amp,
                use_amp=use_amp,
                scaler=scaler,
                anchor_batch=batch_a,
                sft_anchor_weight=args.grpo_sft_anchor_weight,
            )
            sched.step()
            if step % max(1, args.log_every) == 0 or step == args.max_steps:
                logger.info(
                    "[Stage3-GRPO step %d/%d] loss=%.4f reward=%.3f acc=%.3f cons=%.3f kl=%.4f",
                    step, args.max_steps, st["grpo_loss"], st["mean_reward"], st["mean_acc"], st["mean_cons"], st["mean_kl"],
                )
            if step % max(1, args.eval_every) == 0 or step == args.max_steps:
                val_m = evaluate_validation_score(
                    model, val_records, cache, batch_size=val_bs, max_seq_len=args.max_seq_len,
                    prompt_mode=args.prompt_mode, amp_device=amp_device, dtype_amp=dtype_amp, use_amp=use_amp, seed=args.seed,
                    eval_gen_samples=60, gen_max_new_tokens=args.grpo_max_new_tokens,
                )
                logger.info("[Stage3-Val step %d] %s", step, json.dumps({k: round(v, 4) for k, v in val_m.items()}))
                if val_m["val_score"] > best_score:
                    best_score = val_m["val_score"]
                    _save_ckpt(best_path, step, best_score)
                _save_ckpt(state_dir / "latest.pt", step, best_score, include_opt=True)
        _save_ckpt(state_dir / "latest.pt", args.max_steps, best_score, include_opt=True)
        _mark_completed(best_score)
        return best_path

    # ---- Stage 1 (`fast_probe`) & Stage 2 (`llm_full` + Cross-Assay InfoNCE Queue + MolPO) ----
    total_micro = args.max_steps * max(1, args.grad_accum)
    ds_train = QuantumMolDataset(train_records, cache, prompt_mode=args.prompt_mode, seed=args.seed)
    collator = QuantumBatchCollator(
        mode=mode, tokenizer=model.tokenizer, max_seq_len=args.max_seq_len, include_targets_in_lm=(mode == "llm_full")
    )
    sampler = AssayAwareBalancedBatchSampler(train_records, args.batch_size, total_micro, seed=args.seed)
    all_batch_indices = list(sampler)
    grad_accum = max(1, int(args.grad_accum))
    skip_micro = (start_step - 1) * grad_accum
    rem_batches = all_batch_indices[skip_micro:]
    loader = iter(DataLoader(ds_train, batch_sampler=rem_batches, num_workers=0, collate_fn=collator, worker_init_fn=_worker_init_fn))

    best_score = resumed_best_score if start_step > 1 else -1e9
    best_path = state_dir / "best.pt"
    val_bs = max(2, int(args.val_batch_size) if args.val_batch_size > 0 else args.batch_size)
    t0 = time.time()
    cf_gen = torch.Generator(device="cpu").manual_seed(args.seed + 999)
    infonce_queue = CrossAssayInfoNCEQueue(max_size=int(args.infonce_queue_size)) if eff_infonce_weight > 0.0 else None

    # Diagnostic Step-0 reference log when Stage 2 warm-starts from Stage 1:
    # NEVER save untrained Step-0 LLM/bridge as Stage-2 best.pt (Stage 2 must select a trained
    # checkpoint with aligned Chem-DeepStack + <answer> generation!).
    raw_val_gen = int(getattr(args, "val_gen_samples", -1))
    eff_s2_val_gen = max(0, raw_val_gen) if raw_val_gen >= 0 else (32 if (stage == 2 and mode == "llm_full") else 0)
    if stage == 2 and stage1_warm_keys and start_step == 1:
        val_m0 = evaluate_validation_score(
            model, val_records, cache, batch_size=val_bs, max_seq_len=args.max_seq_len,
            prompt_mode=args.prompt_mode, amp_device=amp_device, dtype_amp=dtype_amp, use_amp=use_amp, seed=args.seed,
            eval_gen_samples=eff_s2_val_gen, gen_max_new_tokens=12, gen_weight=0.15,
        )
        logger.info("[Stage2-Val step 0 (Stage-1 diagnostic reference — NOT saved as best.pt)] %s", json.dumps({k: round(v, 4) for k, v in val_m0.items()}))

    for step in range(start_step, args.max_steps + 1):
        # Advance dynamic prompt_mode epoch every 250 steps so mixed with_smiles/blind re-samples cleanly!
        ds_train.set_epoch(step // 250)
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_cf_val = 0.0
        step_nce_val = 0.0
        step_kd_val = 0.0
        cf_tick = step // max(1, args.cf_every)
        # Rotate which micro-batch gets MolPO so every benchmark gets equal counterfactual coverage
        cf_micro_slot = max(cf_tick - 1, 0) % grad_accum
        for micro in range(grad_accum):
            batch = next(loader)
            do_cf_now = (
                args.counterfactual_weight > 0.0
                and args.arm != "smiles_only"
                and (step % max(1, args.cf_every) == 0)
                and (micro == cf_micro_slot)
                and any(b != "pharm_instruct" for b in batch["benchmarks"])
            )
            cf_kw: Dict[str, Any] = {}
            cf_batch_obj: Dict[str, Any] = batch
            s_cf_detached: Optional[torch.Tensor] = None
            cf_gen_state: Optional[torch.Tensor] = None

            # Pass 0 (no_grad): compute corrupted score s_cf (task-only; supports assay_shuffle / random_gaussian / swap / mirror!)
            if do_cf_now:
                cf_kw, use_assay_shuf = _choose_counterfactual_kwargs(batch, cf_tick)
                cf_gen_state = cf_gen.get_state()
                if use_assay_shuf:
                    shuf_b = _make_assay_shuffle_batch(batch, generator=cf_gen)
                    if shuf_b is not None:
                        cf_batch_obj = shuf_b
                    else:
                        cf_kw = {"perturb_mode": "random_gaussian", "mirror_flip": False, "swap_pairs": False}
                with torch.no_grad():
                    with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                        out_cf_ng = model(
                            cf_batch_obj,
                            lm_loss_weight=0.0,
                            task_loss_weight=1.0,
                            generator=cf_gen,
                            **cf_kw,
                        )
                    s_cf_detached = out_cf_ng["score_per_sample"].detach().float()
                model.clear_bridge_context()

            # Pass 1: clean forward + Cross-Assay InfoNCE Queue + decoupled MolPO pull-up
            g_vec: Optional[torch.Tensor] = None
            pass1_ok = False
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                out = model(batch, lm_loss_weight=args.lm_loss_weight, task_loss_weight=1.0)
                loss = out["loss"]
                loss_pass1 = (loss / float(grad_accum)) if (loss is not None and torch.isfinite(loss)) else None

                # Cross-assay contrastive InfoNCE on fsmol_zeroshot (pushes z_assay apart across 256+ distinct assays!)
                fs_pred = out["preds_by_benchmark"].get("fsmol_zeroshot")
                if (
                    infonce_queue is not None
                    and fs_pred is not None
                    and fs_pred.get("z_assay") is not None
                    and fs_pred.get("z_chem") is not None
                    and loss_pass1 is not None
                ):
                    fs_idx = torch.tensor(fs_pred["indices"], device=device, dtype=torch.long)
                    fs_aids = batch["targets"]["assay_ids"].to(device)[fs_idx]
                    fs_y = batch["targets"]["y_cls"].to(device)[fs_idx]
                    t_cids = batch.get("target_chembl_ids") or []
                    m_cids = batch.get("mol_ids") or []
                    fs_tids = torch.tensor(
                        [_assay_id_to_int(str(t_cids[i])) if i < len(t_cids) else 0 for i in fs_pred["indices"]],
                        device=device,
                        dtype=torch.long,
                    )
                    fs_mids = torch.tensor(
                        [_assay_id_to_int(str(m_cids[i][0])) if (i < len(m_cids) and m_cids[i]) else 0 for i in fs_pred["indices"]],
                        device=device,
                        dtype=torch.long,
                    )
                    nce_loss = infonce_queue.compute_loss(
                        fs_pred["z_assay"],
                        fs_pred["z_chem"],
                        fs_aids,
                        fs_y,
                        fs_pred["bilinear_scale"],
                        target_ids=fs_tids,
                        mol_ids=fs_mids,
                    )
                    if torch.isfinite(nce_loss):
                        step_nce_val += float(nce_loss.detach().item()) / float(grad_accum)
                        loss_pass1 = loss_pass1 + (eff_infonce_weight * nce_loss) / float(grad_accum)
                        infonce_queue.enqueue(
                            fs_pred["z_assay"], fs_pred["z_chem"], fs_aids, fs_y,
                            target_ids=fs_tids, mol_ids=fs_mids,
                        )

                # Offline Teacher-to-Student Distillation (soft logit KL + within-assay pair-rank KL + optional repr align)
                pair_rank_w = float(getattr(args, "distill_pair_rank_weight", 0.5))
                if (
                    teacher_targets_map is not None
                    and (float(args.distill_weight) > 0.0 or pair_rank_w > 0.0 or float(args.distill_repr_weight) > 0.0)
                    and loss_pass1 is not None
                ):
                    from quvis_pharm.distill import compute_distillation_loss

                    eff_dw = float(args.distill_weight)
                    d_kl, d_repr = compute_distillation_loss(
                        out["preds_by_benchmark"],
                        batch,
                        teacher_targets_map,
                        temperature=float(args.distill_temp),
                        point_weight=(eff_dw if eff_dw > 0.0 else 0.0),
                        pair_rank_weight=(eff_dw * pair_rank_w if eff_dw > 0.0 else pair_rank_w),
                        device=device,
                    )
                    kd_total: Optional[torch.Tensor] = None
                    if d_kl is not None and torch.isfinite(d_kl) and (eff_dw > 0.0 or pair_rank_w > 0.0):
                        kd_total = d_kl
                    if d_repr is not None and torch.isfinite(d_repr) and float(args.distill_repr_weight) > 0.0:
                        term_r = float(args.distill_repr_weight) * d_repr
                        kd_total = term_r if kd_total is None else (kd_total + term_r)
                    if kd_total is not None and torch.isfinite(kd_total):
                        step_kd_val += float(kd_total.detach().item()) / float(grad_accum)
                        loss_pass1 = loss_pass1 + kd_total / float(grad_accum)

                if do_cf_now and s_cf_detached is not None and loss_pass1 is not None:
                    # MolPO fires on 1 of grad_accum micro-batches every cf_every steps -> use full weight
                    # (no double-division by grad_accum!) so effective step-averaged MolPO ratio stays ~0.06-0.25!
                    cf_scalar, g_vec = compute_counterfactual_margin_weights(
                        s_clean=out["score_per_sample"],
                        s_corrupted=s_cf_detached,
                        margin=0.35,
                        weight=float(args.counterfactual_weight),
                    )
                    step_cf_val = float(cf_scalar.item())
                    loss_pass1 = loss_pass1 - (g_vec.to(device=device) * out["score_per_sample"]).sum()
            if loss_pass1 is not None and torch.isfinite(loss_pass1):
                if scaler is not None:
                    scaler.scale(loss_pass1).backward()
                else:
                    loss_pass1.backward()
                step_loss_val += float(loss.detach().item()) / float(grad_accum)
                pass1_ok = True
            model.clear_bridge_context()

            # Pass 2: decoupled MolPO push-down on corrupted score s_cf (+g * s_cf) ONLY when Pass 1 succeeded!
            if pass1_ok and do_cf_now and g_vec is not None and bool((g_vec > 1e-6).any().item()):
                if cf_gen_state is not None:
                    cf_gen.set_state(cf_gen_state)
                    if cf_batch_obj is not batch:
                        shuf_b2 = _make_assay_shuffle_batch(batch, generator=cf_gen)
                        if shuf_b2 is not None:
                            cf_batch_obj = shuf_b2
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    out_cf = model(
                        cf_batch_obj,
                        lm_loss_weight=0.0,
                        task_loss_weight=1.0,
                        generator=cf_gen,
                        **cf_kw,
                    )
                    loss_pass2 = (g_vec.to(device=device) * out_cf["score_per_sample"]).sum()
                if torch.isfinite(loss_pass2):
                    if scaler is not None:
                        scaler.scale(loss_pass2).backward()
                    else:
                        loss_pass2.backward()
                model.clear_bridge_context()

        if scaler is not None:
            scaler.unscale_(opt)
        # Strictly null out gradients on warmup-frozen Stage-1 groups (lr <= 0.0) BEFORE clipping & AdamW.step()
        # so frozen Stage-1 grads NEVER over-clip active Chem-DeepStack/LoRA updates OR pollute AdamW moments!
        for grp in opt.param_groups:
            if float(grp.get("lr", 0.0)) <= 0.0:
                for p in grp["params"]:
                    p.grad = None
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()

        if step % max(1, args.log_every) == 0 or step == args.max_steps:
            kd_str = f" kd={step_kd_val:.4f}" if teacher_targets_map is not None else ""
            logger.info(
                "[Stage%d step %d/%d | %.1fs] loss=%.4f nce=%.4f cf=%.4f%s lr=%.2e",
                stage, step, args.max_steps, time.time() - t0, step_loss_val, step_nce_val, step_cf_val, kd_str, opt.param_groups[0]["lr"],
            )
        if step % max(1, args.eval_every) == 0 or step == args.max_steps:
            # Release backward .grad tensors before validation + autoregressive generation (critical for 35B VRAM!)
            opt.zero_grad(set_to_none=True)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_m = evaluate_validation_score(
                model, val_records, cache, batch_size=val_bs, max_seq_len=args.max_seq_len,
                prompt_mode=args.prompt_mode, amp_device=amp_device, dtype_amp=dtype_amp, use_amp=use_amp, seed=args.seed,
                eval_gen_samples=eff_s2_val_gen, gen_max_new_tokens=12, gen_weight=0.15,
            )
            logger.info("[Stage%d-Val step %d] %s", stage, step, json.dumps({k: round(v, 4) for k, v in val_m.items()}))
            if val_m["val_score"] >= best_score or not best_path.exists():
                best_score = val_m["val_score"]
                _save_ckpt(best_path, step, best_score)
            # Save resumable latest.pt every eval_every steps so Colab disconnects never lose training progress!
            _save_ckpt(state_dir / "latest.pt", step, best_score, include_opt=True)

    if not best_path.exists():
        _save_ckpt(best_path, min(args.max_steps, max(start_step - 1, 0)), best_score)
    _save_ckpt(state_dir / "latest.pt", args.max_steps, best_score, include_opt=True)
    _mark_completed(best_score)
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train QuVis-Pharm (Stage 1 / 2 / 3).")
    p.add_argument("--stage", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--arm", choices=VALID_ARMS, default="quantum_vision")
    p.add_argument("--bridge", choices=VALID_BRIDGES, default="chem_deepstack")
    p.add_argument("--llm-name", type=str, default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--benchmarks", nargs="+", default=["all"])
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--init-packer-from", type=str, default=None)
    p.add_argument("--init-from-stage1", type=str, default=None, help="Warm-start Stage 2 with ALL converged Stage-1 dual-encoder weights (packer + ESM-2 + heads) & zeroed LLM residual gates.")
    p.add_argument("--stage1-lr-scale", type=float, default=0.15, help="Protected LR multiplier for Stage-1 warm-started weights during Stage 2.")
    p.add_argument("--stage1-freeze-steps", type=int, default=-1, help="Steps to freeze Stage-1 warm-started params at lr=0.0 while Chem-DeepStack+LoRA align (-1 = auto min(200, max_steps//6)).")
    p.add_argument("--val-gen-samples", type=int, default=-1, help="Stratified blind generation samples evaluated during Stage-2 validation (-1 = auto 32 for Stage 2).")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--resume-training", type=str, default=None, help="Auto-resume mid-stage checkpoint (weights + opt + sched + step).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-mode", choices=("with_smiles", "blind", "mixed"), default="mixed")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-batch-size", type=int, default=0, help="Validation batch size (0 = match --batch-size).")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--llm-lr", type=float, default=5e-5)
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--grpo-llm-lr", type=float, default=3e-6)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lm-loss-weight", type=float, default=0.4)
    p.add_argument("--infonce-weight", type=float, default=0.50)
    p.add_argument("--infonce-queue-size", type=int, default=256)
    p.add_argument("--distill-targets", type=str, default=None, help="Path to offline teacher_targets.pt or oof_teacher_targets_v6.pt.")
    p.add_argument("--distill-weight", type=float, default=0.50, help="Weight on temperature-scaled teacher KL + regression distillation.")
    p.add_argument("--distill-pair-rank-weight", type=float, default=0.50, help="Weight on within-assay pairwise ranking probability KL (O(D)-invariant OOF ensemble distillation!).")
    p.add_argument("--distill-repr-weight", type=float, default=0.0, help="Weight on 256-d cross-modal (z_assay, z_chem) distillation (0.0 for OOF ensembles).")
    p.add_argument("--distill-temp", type=float, default=2.0, help="Temperature T for binary KL soft-logit distillation.")
    p.add_argument("--head-version", type=int, default=6, help="Readout head version (6 = v6.2 parity-split dual encoder + 4-stream assay).")
    p.add_argument("--no-pubchemdeberta", action="store_true", help="Ablation flag: disable PubChemDeBERTa stream (clean 3-stream assay).")
    p.add_argument("--counterfactual-weight", type=float, default=0.25)
    p.add_argument("--cf-every", type=int, default=4)
    p.add_argument("--grpo-group-size", type=int, default=4)
    p.add_argument("--grpo-max-new-tokens", type=int, default=24)
    p.add_argument("--grpo-temperature", type=float, default=0.7)
    p.add_argument("--grpo-clip-eps", type=float, default=0.2)
    p.add_argument("--grpo-kl-beta", type=float, default=0.20)
    p.add_argument("--grpo-sft-anchor-weight", type=float, default=0.30)
    p.add_argument("--no-pareto-fusion", action="store_true")
    p.add_argument("--no-extensive-stream", action="store_true")
    p.add_argument("--use-uncertainty-weighting", action="store_true", help="Enable Kendall-Gal uncertainty weighting (disabled by default in v3).")
    p.add_argument("--no-uncertainty-weighting", action="store_true", help="Deprecated alias (already disabled by default).")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--dtype", type=str, default="bf16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--eval-every", type=int, default=100)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    train_main(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
