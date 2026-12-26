"""Deterministic, zero-leakage dataset downloaders & builders for QuVis-Pharm.

Focuses strictly on scientifically irreducible Physics + Language pharmacology benchmarks
using real experimental ChEMBL / FS-Mol bioassays and experimental chiroptical data:

  1. `fsmol_zeroshot`     : Official FS-Mol (`microsoft/FS-Mol`) + CLAMP (`ml-jku/clamp`)
                            zero-shot bioactivity benchmark (`4,938` train / `40` valid /
                            `157` completely unseen test ChEMBL assays) paired with rich
                            natural-language ChEMBL assay descriptions and strictly
                            non-isomeric SMILES + 3D ETKDGv3 conformers.
  2. `fsmol_stereo_cliff` : Flagship Chiral Pharmacology benchmark extracted directly from
                            official FS-Mol splits (or assay-grouped 5-fold CV over all
                            `2,161` stereoisomer cliff groups across `725` assays): matched
                            stereoisomer pairs sharing identical non-isomeric 2D topology
                            tested in the exact same ChEMBL assay with opposite active vs.
                            inactive outcomes (eutomer vs. distomer). Exact enantiomer
                            pairs are built as exact 3D mirror images (z -> -z, 0.0 A
                            isometry error) so E(3)-invariant encoders & 2D fingerprints
                            are mathematically forced to 50.0% (0.0% flip consistency).
  3. `chidek_optical`     : Pure real experimental 589 nm optical rotation sign (+ vs -)
                            from ChiDeK (zero synthetic RDKit biaryls mixed in), testing
                            quantum-electronic chirality beyond deterministic CIP rules.
  4. `pharm_instruct`     : Physics-grounded chiral pharmacology CoT strictly drawn from
                            train-split FS-Mol stereoisomer cliffs + classic chiral drug
                            pharmacology rationales (zero valid/test assay leakage).

CLI Usage:
  python -m quvis_pharm.datasets --out-dir data/processed --benchmarks all --seed 42
  python -m quvis_pharm.datasets --self-test
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import logging
import math
import os
import pickle
import shutil
import subprocess
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger("quvis_pharm.datasets")

SCHEMA_VERSION = "1.1.0"

# Live-verified ungated public URLs
CLAMP_FSMOL_URL = "https://cloud.ml.jku.at/s/dCjrt9c4arbz6rF/download"
CHIDEK_REPO_URL = "https://github.com/Meteor-han/ChiDeK.git"
CHIDEK_RAW_BASE = "https://raw.githubusercontent.com/Meteor-han/ChiDeK/main/data"

ALL_BENCHMARKS: Tuple[str, ...] = (
    "fsmol_zeroshot",
    "fsmol_stereo_cliff",
    "chidek_optical",
)

EXTENDED_BENCHMARKS: Tuple[str, ...] = ALL_BENCHMARKS + ("pharm_instruct",)

BENCHMARK_ALIASES: Dict[str, str] = {
    "fsmol": "fsmol_zeroshot",
    "fs_mol": "fsmol_zeroshot",
    "assay_zeroshot": "fsmol_zeroshot",
    "stereo_cliff": "fsmol_stereo_cliff",
    "enantiomer_cliff": "fsmol_stereo_cliff",
    "chiral_cliff": "fsmol_stereo_cliff",
    "chidek": "chidek_optical",
    "optical_rotation": "chidek_optical",
    "chiral_axial": "chidek_optical",
    "instruct": "pharm_instruct",
    "chem_instruct": "pharm_instruct",
}


# ---------------------------------------------------------------------------
# Deterministic Hashing, IO & Validation Helpers
# ---------------------------------------------------------------------------

def sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deterministic_hash_key(group_id: str, seed: int) -> str:
    return sha256_str(f"seed={seed}|group={group_id}")


def deterministic_int_seed(tag: str, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
    return val if val > 0 else 1


def deterministic_group_split(
    group_ids: Iterable[str],
    seed: int = 42,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Dict[str, str]:
    train_r, val_r, test_r = ratios
    if abs((train_r + val_r + test_r) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    unique_groups = sorted(set(group_ids), key=lambda g: deterministic_hash_key(g, seed))
    n = len(unique_groups)
    if n == 0:
        return {}
    if n == 1:
        return {unique_groups[0]: "train"}
    if n == 2:
        return {unique_groups[0]: "train", unique_groups[1]: "test"}
    n_val = max(1, int(round(n * val_r)))
    n_test = max(1, int(round(n * test_r)))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        rem = n - n_train
        n_val = max(1, rem // 2)
        n_test = rem - n_val
    mapping: Dict[str, str] = {}
    for idx, gid in enumerate(unique_groups):
        if idx < n_train:
            mapping[gid] = "train"
        elif idx < n_train + n_val:
            mapping[gid] = "val"
        else:
            mapping[gid] = "test"
    return mapping


def deterministic_kfold_group_split(
    group_ids: Iterable[str],
    *,
    fold: int = 0,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, str]:
    """Deterministic zero-overlap assay-grouped K-fold split (1 test, 1 val, K-2 train)."""
    if not (0 <= fold < n_folds):
        raise ValueError(f"fold must be in [0, {n_folds - 1}], got {fold}")
    unique_groups = sorted(set(group_ids), key=lambda g: deterministic_hash_key(g, seed))
    val_fold = (fold + 1) % n_folds
    mapping: Dict[str, str] = {}
    for idx, gid in enumerate(unique_groups):
        bucket = idx % n_folds
        if bucket == fold:
            mapping[gid] = "test"
        elif bucket == val_fold:
            mapping[gid] = "val"
        else:
            mapping[gid] = "train"
    return mapping


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, sort_keys=False) + "\n")
    os.replace(tmp_path, path)
    return sha256_file(path)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def download_file(
    url: str,
    dest: Path,
    *,
    min_bytes: int = 32,
    retries: int = 3,
    timeout: int = 120,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        logger.info("Using cached download: %s (%d bytes)", dest, dest.stat().st_size)
        return dest

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        tmp_path = dest.with_suffix(dest.suffix + f".part.{os.getpid()}")
        try:
            logger.info("Downloading [%d/%d] %s -> %s", attempt, retries, url, dest)
            req = urllib.request.Request(
                url, headers={"User-Agent": "QuVis-Pharm-DataPipeline/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1 << 20)
            size = tmp_path.stat().st_size
            if size < min_bytes:
                raise IOError(f"Downloaded file too small ({size} < {min_bytes} bytes)")
            os.replace(tmp_path, dest)
            logger.info("Downloaded %s (%d bytes)", dest.name, size)
            return dest
        except Exception as exc:
            last_err = exc
            tmp_path.unlink(missing_ok=True)
            logger.warning("Download attempt %d failed for %s: %s", attempt, url, exc)
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def git_clone_shallow(repo_url: str, dest: Path, timeout: int = 180) -> bool:
    if (dest / ".git").exists():
        logger.info("Using cached git repo: %s", dest)
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dest.parent / f".{dest.name}.clone.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        res = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(tmp_dir)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0 and (tmp_dir / ".git").exists():
            os.replace(tmp_dir, dest)
            return True
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False


# ---------------------------------------------------------------------------
# RDKit Chemistry & Deterministic 3D Geometry Utilities
# ---------------------------------------------------------------------------

def _import_rdkit():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    return Chem, AllChem, MurckoScaffold


def canonical_non_isomeric_smiles(mol: Any) -> str:
    Chem, _, _ = _import_rdkit()
    m_copy = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m_copy)
    m_no_h = Chem.RemoveHs(m_copy)
    smi = Chem.MolToSmiles(m_no_h, isomericSmiles=False, canonical=True)
    if any(ch in smi for ch in ("@", "/", "\\")):
        # Defensive round-trip strip
        m2 = Chem.MolFromSmiles(smi)
        if m2 is not None:
            Chem.RemoveStereochemistry(m2)
            smi = Chem.MolToSmiles(m2, isomericSmiles=False, canonical=True)
    return smi


def canonical_isomeric_smiles(mol: Any) -> str:
    Chem, _, _ = _import_rdkit()
    m_no_h = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(m_no_h, isomericSmiles=True, canonical=True)


def murcko_scaffold_or_smiles(mol: Any) -> str:
    Chem, _, MurckoScaffold = _import_rdkit()
    try:
        m_no_h = Chem.RemoveHs(Chem.Mol(mol))
        Chem.RemoveStereochemistry(m_no_h)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m_no_h, includeChirality=False)
        if scaf:
            return scaf
    except Exception:
        pass
    return canonical_non_isomeric_smiles(mol)


def mirror_mol_z(mol: Any) -> Any:
    """Create exact isometric 3D mirror image by reflecting (x, y, z) -> (x, y, -z)."""
    Chem, _, _ = _import_rdkit()
    from rdkit.Geometry import Point3D

    mir = Chem.Mol(mol)
    conf = mir.GetConformer()
    for i in range(mir.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(float(p.x), float(p.y), -float(p.z)))
    Chem.AssignStereochemistryFrom3D(mir, replaceExistingTags=True)
    return mir


def max_pairwise_distance_diff(coords_a: Sequence[Sequence[float]], coords_b: Sequence[Sequence[float]]) -> float:
    a = np.asarray(coords_a, dtype=np.float64)
    b = np.asarray(coords_b, dtype=np.float64)
    if a.shape != b.shape or a.shape[0] == 0:
        return float("inf")
    da = np.linalg.norm(a[:, None, :] - a[None, :, :], axis=-1)
    db = np.linalg.norm(b[:, None, :] - b[None, :, :], axis=-1)
    return float(np.max(np.abs(da - db)))


def embed_3d_deterministic(
    mol: Any,
    *,
    seed: int = 42,
    optimize: bool = True,
    max_attempts: int = 200,
) -> Optional[Any]:
    """Deterministic ETKDGv3 + MMFF94/UFF 3D conformer generation preserving input stereochemistry."""
    Chem, AllChem, _ = _import_rdkit()
    try:
        m = Chem.AddHs(Chem.Mol(mol))
        params = AllChem.ETKDGv3()
        params.randomSeed = int(seed) & 0x7FFFFFFF
        params.useRandomCoords = False
        params.maxIterations = int(max_attempts)
        status = AllChem.EmbedMolecule(m, params)
        if status != 0:
            params.useRandomCoords = True
            status = AllChem.EmbedMolecule(m, params)
        if status != 0 or m.GetNumConformers() == 0:
            return None
        if optimize:
            try:
                if AllChem.MMFFHasAllMoleculeParams(m):
                    AllChem.MMFFOptimizeMolecule(m, maxIters=200)
                else:
                    AllChem.UFFOptimizeMolecule(m, maxIters=200)
            except Exception:
                pass
        return m
    except Exception:
        return None


def extract_mol_record(
    mol: Any,
    *,
    mol_id: str,
    benchmark: str,
    group_id: str,
    split: str,
    smiles: str,
    canonical_smi: str,
    isomeric_smi: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    conf = mol.GetConformer()
    atomic_nums: List[int] = []
    coords: List[List[float]] = []
    for idx in range(mol.GetNumAtoms()):
        atom = mol.GetAtomWithIdx(idx)
        pos = conf.GetAtomPosition(idx)
        atomic_nums.append(int(atom.GetAtomicNum()))
        coords.append([round(float(pos.x), 6), round(float(pos.y), 6), round(float(pos.z), 6)])
    total_charge = int(sum(int(a.GetFormalCharge()) for a in mol.GetAtoms()))
    return {
        "schema_version": SCHEMA_VERSION,
        "mol_id": mol_id,
        "benchmark": benchmark,
        "group_id": group_id,
        "split": split,
        "smiles": smiles,
        "canonical_smiles": canonical_smi,
        "isomeric_smiles": isomeric_smi,
        "atomic_numbers": atomic_nums,
        "coords": coords,
        "num_atoms": len(atomic_nums),
        "total_charge": total_charge,
        "metadata": metadata or {},
    }


def numeric_nm_to_pact(val_nm: Any) -> Optional[float]:
    """Convert numeric activity (nM IC50/Ki/EC50) to pAct = 9 - log10(nM) in [3, 11]."""
    try:
        v = float(val_nm)
        if not math.isfinite(v) or v <= 0.0:
            return None
        pact = 9.0 - math.log10(v)
        return float(max(3.0, min(11.0, pact)))
    except Exception:
        return None


def format_assay_description(row: Dict[str, Any]) -> str:
    """Format a rich, deterministic natural-language ChEMBL assay description."""
    parts: List[str] = []
    desc = str(row.get("description") or "").strip()
    atype = str(row.get("assay_type_description") or "").strip()
    bao = str(row.get("bao_label") or "").strip()
    org = str(row.get("assay_organism") or "").strip()
    cell = str(row.get("assay_cell_type") or "").strip()
    tissue = str(row.get("assay_tissue") or "").strip()
    target_id = str(row.get("target_chembl_id") or "").strip()
    conf = str(row.get("confidence_description") or "").strip()

    def _clean(x: str) -> str:
        return "" if x.lower() in ("nan", "none", "null", "[]", "") else x

    desc = _clean(desc)
    atype = _clean(atype)
    bao = _clean(bao)
    org = _clean(org)
    cell = _clean(cell)
    tissue = _clean(tissue)
    target_id = _clean(target_id)
    conf = _clean(conf)

    if atype:
        parts.append(f"Assay Type: {atype}")
    if bao:
        parts.append(f"Format: {bao}")
    if org:
        parts.append(f"Organism: {org}")
    if tissue:
        parts.append(f"Tissue: {tissue}")
    if cell:
        parts.append(f"Cell Type: {cell}")
    if target_id:
        parts.append(f"Target: {target_id}")
    if conf:
        parts.append(f"Confidence: {conf}")
    header = " | ".join(parts)
    if desc and header:
        # Put structured ChEMBL metadata FIRST so target/assay-type/organism are never truncated
        return f"[{header}] {desc}"
    return desc or header or "Unspecified ChEMBL bioassay."


def _validate_zero_leakage(
    molecules: Sequence[Dict[str, Any]],
    tasks_by_split: Dict[str, List[Dict[str, Any]]],
    *,
    forbid_stereo_smiles: bool = True,
) -> Dict[str, Any]:
    groups_by_split: Dict[str, Set[str]] = {s: set() for s in ("train", "val", "test")}
    for s in ("train", "val", "test"):
        for t in tasks_by_split.get(s, []):
            groups_by_split[s].add(str(t["group_id"]))
            if forbid_stereo_smiles:
                p_ws = str(t.get("prompt_with_smiles", ""))
                ni = str(t.get("metadata", {}).get("non_isomeric_smiles", ""))
                if any(ch in ni for ch in ("@", "/", "\\")):
                    raise AssertionError(f"Stereochemical leak in non_isomeric_smiles: {ni!r}")
                # Check the SMILES substring inside prompt_with_smiles if formatted with "(non-isomeric SMILES: ...)"
                if "(non-isomeric SMILES: " in p_ws:
                    seg = p_ws.split("(non-isomeric SMILES: ", 1)[1].split(")", 1)[0]
                    if any(ch in seg for ch in ("@", "/", "\\")):
                        raise AssertionError(f"Stereochemical leak in prompt SMILES: {seg!r}")

    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = groups_by_split[s1] & groups_by_split[s2]
        if overlap:
            raise AssertionError(
                f"Zero-leakage violation between {s1} and {s2}: {len(overlap)} shared groups (e.g. {list(overlap)[:3]})"
            )

    return {
        "num_molecules": len(molecules),
        "num_tasks": {s: len(tasks_by_split.get(s, [])) for s in ("train", "val", "test")},
        "num_groups": {s: len(groups_by_split[s]) for s in ("train", "val", "test")},
        "zero_group_overlap_verified": True,
        "forbid_stereo_smiles_verified": bool(forbid_stereo_smiles),
    }


def write_benchmark_bundle(
    out_dir: Path,
    benchmark: str,
    molecules: Sequence[Dict[str, Any]],
    tasks_by_split: Dict[str, List[Dict[str, Any]]],
    *,
    forbid_stereo_smiles: bool = True,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    val_report = _validate_zero_leakage(
        molecules, tasks_by_split, forbid_stereo_smiles=forbid_stereo_smiles
    )
    bm_dir = Path(out_dir) / benchmark
    bm_dir.mkdir(parents=True, exist_ok=True)
    mols_sha = write_jsonl(bm_dir / "molecules.jsonl", molecules)
    split_shas: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        split_shas[sp] = write_jsonl(bm_dir / f"tasks_{sp}.jsonl", tasks_by_split.get(sp, []))

    meta = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": benchmark,
        "validation": val_report,
        "checksums": {"molecules.jsonl": mols_sha, **{f"tasks_{k}.jsonl": v for k, v in split_shas.items()}},
        **(extra_meta or {}),
    }
    (bm_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    logger.info(
        "[%s] Built %d molecules | tasks train=%d val=%d test=%d | groups train=%d val=%d test=%d",
        benchmark,
        len(molecules),
        val_report["num_tasks"]["train"],
        val_report["num_tasks"]["val"],
        val_report["num_tasks"]["test"],
        val_report["num_groups"]["train"],
        val_report["num_groups"]["val"],
        val_report["num_groups"]["test"],
    )
    return meta


# ---------------------------------------------------------------------------
# Live Download & Loader for Official CLAMP / FS-Mol Parquet Bundle
# ---------------------------------------------------------------------------

def ensure_fsmol_files(cache_dir: Path) -> Path:
    """Download and unzip CLAMP's official preprocessed FS-Mol bundle (6.47 MB)."""
    fsmol_dir = Path(cache_dir) / "fsmol"
    expected = ("activity.parquet", "assay_names.parquet", "compound_smiles.parquet")

    def _find_dir(root: Path) -> Optional[Path]:
        if all((root / f).exists() for f in expected):
            return root
        for sub in root.rglob("activity.parquet"):
            cand = sub.parent
            if all((cand / f).exists() for f in expected):
                return cand
        return None

    found = _find_dir(fsmol_dir)
    if found is not None:
        return found

    fsmol_dir.mkdir(parents=True, exist_ok=True)
    zip_path = fsmol_dir / "fsmol.zip"
    download_file(CLAMP_FSMOL_URL, zip_path, min_bytes=1_000_000)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(fsmol_dir)
    found = _find_dir(fsmol_dir)
    if found is None:
        raise FileNotFoundError(f"Expected FS-Mol parquet files inside {fsmol_dir} after unzipping.")
    return found


def _load_fsmol_tables(cache_dir: Path):
    import pandas as pd

    data_dir = ensure_fsmol_files(cache_dir)
    act = pd.read_parquet(data_dir / "activity.parquet")
    assays = pd.read_parquet(data_dir / "assay_names.parquet")
    c_smi = pd.read_parquet(data_dir / "compound_smiles.parquet")
    return act, assays, c_smi


def _build_assay_lookup(assays_df: Any) -> Dict[int, Dict[str, Any]]:
    lookup: Dict[int, Dict[str, Any]] = {}
    for row_idx, row in enumerate(assays_df.to_dict(orient="records")):
        aid = int(row.get("AID", row_idx))
        split_raw = str(row.get("split", "train")).strip().lower()
        split = "val" if split_raw == "valid" else split_raw
        lookup[aid] = {
            "assay_idx": aid,
            "chembl_id": str(row.get("CHEMBL_ID") or row.get("assay_chembl_id") or f"ASSAY_{aid}"),
            "target_chembl_id": str(row.get("target_chembl_id") or ""),
            "split": split,
            "assay_text": format_assay_description(row),
            "raw_description": str(row.get("description") or ""),
            "assay_type": str(row.get("assay_type_description") or ""),
            "organism": str(row.get("assay_organism") or ""),
        }
    return lookup


def _embed_fsmol_compound_worker(
    item: Tuple[int, str, int, int, bool]
) -> Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    """Top-level multiprocessing worker for deterministic RDKit 3D embedding of ChEMBL compounds."""
    cid, raw_smi, max_heavy_atoms, seed, optimize_3d = item
    Chem, _, _ = _import_rdkit()
    m = Chem.MolFromSmiles(raw_smi)
    if m is None or m.GetNumHeavyAtoms() > max_heavy_atoms or m.GetNumHeavyAtoms() < 2:
        return None
    non_iso = canonical_non_isomeric_smiles(m)
    iso = canonical_isomeric_smiles(m)
    centers = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
    m3d = embed_3d_deterministic(
        m, seed=deterministic_int_seed(f"fsmol_cid:{cid}:{iso}", seed), optimize=optimize_3d
    )
    if m3d is None:
        return None
    scaf = murcko_scaffold_or_smiles(m)
    mol_id = f"fsmol__cid_{cid:06d}"
    rec = extract_mol_record(
        m3d,
        mol_id=mol_id,
        benchmark="fsmol_zeroshot",
        group_id=f"scaf::{scaf}",
        split="shared",
        smiles=non_iso,
        canonical_smi=non_iso,
        isomeric_smi=iso,
        metadata={
            "compound_idx": cid,
            "scaffold": scaf,
            "is_chiral": len(centers) > 0,
            "num_stereocenters": len(centers),
            "cip_centers": [c[1] for c in centers],
        },
    )
    cmeta = {
        "mol_id": mol_id,
        "non_iso": non_iso,
        "iso": iso,
        "is_chiral": len(centers) > 0,
        "num_stereocenters": len(centers),
    }
    return cid, rec, cmeta


# ---------------------------------------------------------------------------
# Benchmark 1: fsmol_zeroshot (Official FS-Mol + CLAMP Assay-Text Zero-Shot)
# ---------------------------------------------------------------------------

def build_fsmol_zeroshot(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_train_assays: int = 300,
    max_val_assays: int = 40,
    max_test_assays: int = 157,
    max_mols_per_train_assay: int = 32,
    max_mols_per_val_assay: int = 32,
    max_mols_per_test_assay: int = 48,
    max_heavy_atoms: int = 60,
    optimize_3d: bool = True,
) -> Dict[str, Any]:
    """Build official zero-shot FS-Mol assay-text bioactivity benchmark.

    Strictly preserves official FS-Mol assay splits (`train` / `val` / `test`, zero assay
    overlap). When caps are set (`> 0`), deterministically prioritizes stereoisomer-rich
    assays and preserves all `is_cliff == True` & stereoisomer-pair rows within selected
    assays before balanced active/inactive fill. Set any cap to `0` for uncapped full data.
    """
    Chem, _, _ = _import_rdkit()
    act, assays_df, c_smi = _load_fsmol_tables(cache_dir)
    assay_info = _build_assay_lookup(assays_df)
    smiles_arr = c_smi["CanonicalSMILES"].astype(str).tolist()

    # Pre-group activity rows by (split, assay_idx)
    rows_by_split_assay: Dict[str, Dict[int, List[Tuple[int, int, Optional[float], bool]]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
        "test": defaultdict(list),
    }
    for row in act.itertuples(index=False):
        aid = int(row.assay_idx)
        ainfo = assay_info.get(aid)
        if ainfo is None:
            continue
        sp = ainfo["split"]
        if sp not in rows_by_split_assay:
            continue
        cid = int(row.compound_idx)
        y = int(row.activity)
        pact = numeric_nm_to_pact(getattr(row, "activity_numeric", None))
        is_cliff = bool(getattr(row, "is_cliff", False) is True)
        rows_by_split_assay[sp][aid].append((cid, y, pact, is_cliff))

    split_assay_caps = {
        "train": int(max_train_assays),
        "val": int(max_val_assays),
        "test": int(max_test_assays),
    }
    split_mol_caps = {
        "train": int(max_mols_per_train_assay),
        "val": int(max_mols_per_val_assay),
        "test": int(max_mols_per_test_assay),
    }

    # Select assays per split deterministically (prioritize chiral-containing assays for train)
    selected_rows: Dict[str, List[Tuple[int, int, int, Optional[float], bool]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for sp in ("train", "val", "test"):
        a_map = rows_by_split_assay[sp]
        aids = list(a_map.keys())
        if sp == "train" and split_assay_caps[sp] > 0 and len(aids) > split_assay_caps[sp]:
            # Score assays by presence of chiral compounds so chiral pharmacology is well-represented
            def _assay_sort_key(aid_val: int) -> Tuple[int, str]:
                chiral_cnt = sum(1 for cid, _, _, _ in a_map[aid_val] if "@" in smiles_arr[cid])
                has_chiral = 0 if chiral_cnt >= 4 else 1
                return (has_chiral, deterministic_hash_key(f"fsmol_assay:{aid_val}", seed))

            aids = sorted(aids, key=_assay_sort_key)[: split_assay_caps[sp]]
        else:
            aids = sorted(aids, key=lambda x: deterministic_hash_key(f"fsmol_assay:{x}", seed))
            if split_assay_caps[sp] > 0:
                aids = aids[: split_assay_caps[sp]]

        mcap = split_mol_caps[sp]
        for aid in aids:
            items = a_map[aid]
            if mcap > 0 and len(items) > mcap:
                # Preserve cliffs & chiral compounds first, then balanced active/inactive
                pos_items = [x for x in items if x[1] == 1]
                neg_items = [x for x in items if x[1] == 0]
                key_fn = lambda x: (
                    0 if x[3] else (1 if "@" in smiles_arr[x[0]] else 2),
                    deterministic_hash_key(f"{aid}:{x[0]}", seed),
                )
                pos_items.sort(key=key_fn)
                neg_items.sort(key=key_fn)
                half = max(1, mcap // 2)
                take_pos = pos_items[:half]
                take_neg = neg_items[: mcap - len(take_pos)]
                if len(take_pos) + len(take_neg) < mcap:
                    rem = pos_items[len(take_pos) :] + neg_items[len(take_neg) :]
                    take_pos.extend(rem[: mcap - len(take_pos) - len(take_neg)])
                chosen = take_pos + take_neg
            else:
                chosen = list(items)
            # Deterministically shuffle within-assay order so actives never precede inactives
            # (eliminates sklearn average_precision_score tie-order inflation on constant outputs!)
            chosen.sort(key=lambda x: deterministic_hash_key(f"order:{sp}:{aid}:{x[0]}", seed))
            for cid, y, pact, is_cliff in chosen:
                selected_rows[sp].append((aid, cid, y, pact, is_cliff))

    # Deduplicate compounds across selected rows and embed deterministically in 3D
    cid_to_meta: Dict[int, Dict[str, Any]] = {}
    unique_cids = sorted({cid for sp_rows in selected_rows.values() for _, cid, _, _, _ in sp_rows})
    n_workers = min(os.cpu_count() or 1, 8) if len(unique_cids) >= 200 else 1
    logger.info(
        "[fsmol_zeroshot] Embedding %d unique ChEMBL compounds in 3D (workers=%d)...",
        len(unique_cids),
        n_workers,
    )

    embedded_mols: Dict[int, Dict[str, Any]] = {}
    skipped_mols = 0
    work_items = [(cid, smiles_arr[cid], max_heavy_atoms, seed, optimize_3d) for cid in unique_cids]

    def _consume_result(idx_i: int, res: Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]]) -> None:
        nonlocal skipped_mols
        if idx_i > 0 and idx_i % 2000 == 0:
            logger.info("[fsmol_zeroshot] Embedded %d / %d compounds...", idx_i, len(unique_cids))
        if res is None:
            skipped_mols += 1
            return
        cid_r, rec_r, cmeta_r = res
        embedded_mols[cid_r] = rec_r
        cid_to_meta[cid_r] = cmeta_r

    if n_workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for idx_i, res in enumerate(pool.map(_embed_fsmol_compound_worker, work_items, chunksize=32)):
                    _consume_result(idx_i, res)
        except Exception as mp_err:
            logger.warning("[fsmol_zeroshot] Parallel embedding unavailable (%s); falling back to serial.", mp_err)
            embedded_mols.clear()
            cid_to_meta.clear()
            skipped_mols = 0
            for idx_i, item in enumerate(work_items):
                _consume_result(idx_i, _embed_fsmol_compound_worker(item))
    else:
        for idx_i, item in enumerate(work_items):
            _consume_result(idx_i, _embed_fsmol_compound_worker(item))

    # Emit tasks grouped strictly by official FS-Mol assay split (group_id = assay_id)
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    used_cids: Set[int] = set()
    for sp in ("train", "val", "test"):
        for aid, cid, y, pact, is_cliff in selected_rows[sp]:
            cmeta = cid_to_meta.get(cid)
            if cmeta is None:
                continue
            used_cids.add(cid)
            ainfo = assay_info[aid]
            gid = f"assay::{ainfo['chembl_id']}"
            tid = f"task__fsmol__{ainfo['chembl_id']}__cid_{cid:06d}"
            assay_txt = ainfo["assay_text"]
            non_iso = cmeta["non_iso"]
            tasks_by_split[sp].append(
                {
                    "task_id": tid,
                    "benchmark": "fsmol_zeroshot",
                    "split": sp,
                    "group_id": gid,
                    "task_type": "binary_cls",
                    "mol_ids": [cmeta["mol_id"]],
                    "assay_text": assay_txt,
                    "prompt_with_smiles": (
                        f"Bioassay: {assay_txt}\n"
                        f"Compound (non-isomeric SMILES: {non_iso}). "
                        f"Using both the biological assay description and the 3D quantum/chiral molecular embeddings, "
                        f"predict whether this compound is Active or Inactive in this assay. Answer Active or Inactive."
                    ),
                    "prompt_blind": (
                        f"Bioassay: {assay_txt}\n"
                        f"Using both the biological assay description and the 3D quantum/chiral molecular embeddings, "
                        f"predict whether this compound is Active or Inactive in this assay. Answer Active or Inactive."
                    ),
                    "target_value": int(y),
                    "target_text": "Active" if int(y) == 1 else "Inactive",
                    "metadata": {
                        "assay_id": aid,
                        "assay_chembl_id": ainfo["chembl_id"],
                        "target_chembl_id": ainfo["target_chembl_id"],
                        "compound_idx": cid,
                        "pact": round(pact, 5) if pact is not None else None,
                        "is_cliff": bool(is_cliff),
                        "non_isomeric_smiles": non_iso,
                        "isomeric_smiles": cmeta["iso"],
                        "is_chiral": cmeta["is_chiral"],
                        "num_stereocenters": cmeta["num_stereocenters"],
                        "stereo_group_key": f"{ainfo['chembl_id']}::{non_iso}",
                    },
                }
            )

    molecules = [embedded_mols[cid] for cid in sorted(used_cids)]
    return write_benchmark_bundle(
        out_dir,
        "fsmol_zeroshot",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={
            "source_url": CLAMP_FSMOL_URL,
            "skipped_compounds": skipped_mols,
            "caps": {
                "train_assays": max_train_assays,
                "val_assays": max_val_assays,
                "test_assays": max_test_assays,
                "mols_per_train_assay": max_mols_per_train_assay,
                "mols_per_val_assay": max_mols_per_val_assay,
                "mols_per_test_assay": max_mols_per_test_assay,
            },
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 2: fsmol_stereo_cliff (Zero-Shot Enantiomer & Diastereomer Cliffs)
# ---------------------------------------------------------------------------

def build_fsmol_stereo_cliff(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    cv_fold: Optional[int] = None,
    n_folds: int = 5,
    max_train_pairs: int = 0,
    max_heavy_atoms: int = 60,
    optimize_3d: bool = True,
) -> Dict[str, Any]:
    """Build real experimental matched stereoisomer & enantiomer activity-cliff benchmark.

    Every pair `(eutomer, distomer)` shares the EXACT same non-isomeric 2D graph and the
    EXACT same ChEMBL bioassay, with opposite binary activity (`1` vs `0`).
    For exact enantiomer pairs (every CIP stereocenter inverted), the partner 3D conformer
    is constructed as an EXACT isometric 3D mirror image (`z -> -z`, `0.0 A` pairwise distance
    error) whenever RDKit confirms exact CIP flip — eliminating conformer noise so E(3)
    encoders (`Uni-Mol2`, `MACE l=0`) are mathematically guaranteed 50.0% (0.0% MCR).

    Split mode:
      - `cv_fold=None` (default): 100% official `FS-Mol` split (zero unseen-assay leakage).
      - `cv_fold in 0..4`: assay-grouped 5-fold CV over all ~725 stereoisomer-cliff assays.
    """
    Chem, _, _ = _import_rdkit()
    act, assays_df, c_smi = _load_fsmol_tables(cache_dir)
    assay_info = _build_assay_lookup(assays_df)
    smiles_arr = c_smi["CanonicalSMILES"].astype(str).tolist()

    # Filter strictly to chiral compounds (`@`) first for speed
    chiral_cids = {idx for idx, s in enumerate(smiles_arr) if "@" in s}
    act_chiral = act[act["compound_idx"].isin(chiral_cids)]

    # Canonicalize chiral compounds once
    comp_parsed: Dict[int, Dict[str, Any]] = {}
    for cid in sorted(act_chiral["compound_idx"].unique().tolist()):
        s = smiles_arr[int(cid)]
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumHeavyAtoms() > max_heavy_atoms or m.GetNumHeavyAtoms() < 3:
            continue
        centers = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
        if not centers:
            continue
        comp_parsed[int(cid)] = {
            "mol": m,
            "non_iso": canonical_non_isomeric_smiles(m),
            "iso": canonical_isomeric_smiles(m),
            "cips": tuple(c[1] for c in centers),
            "center_atoms": tuple(c[0] for c in centers),
            "n_centers": len(centers),
        }

    # Group by (assay_idx, non_isomeric_smiles)
    by_assay_ni: Dict[Tuple[int, str], Dict[str, Tuple[int, int, Optional[float]]]] = defaultdict(dict)
    for row in act_chiral.itertuples(index=False):
        cid = int(row.compound_idx)
        if cid not in comp_parsed:
            continue
        aid = int(row.assay_idx)
        if aid not in assay_info:
            continue
        p = comp_parsed[cid]
        pact = numeric_nm_to_pact(getattr(row, "activity_numeric", None))
        by_assay_ni[(aid, p["non_iso"])][p["iso"]] = (cid, int(row.activity), pact)

    # Extract active-vs-inactive matched stereoisomer cliff pairs (one best pair per assay+scaffold group)
    raw_pairs: List[Dict[str, Any]] = []
    for (aid, non_iso), iso_map in sorted(by_assay_ni.items()):
        if len(iso_map) < 2:
            continue
        actives = [(cid, iso, pact) for iso, (cid, y, pact) in iso_map.items() if y == 1]
        inactives = [(cid, iso, pact) for iso, (cid, y, pact) in iso_map.items() if y == 0]
        if not actives or not inactives:
            continue

        # Prefer exact enantiomer pair if present, else strongest delta_pact diastereomer pair
        best_pair: Optional[Tuple[int, float, Tuple[int, str, Optional[float]], Tuple[int, str, Optional[float]], str]] = None
        for a_it in actives:
            pa = comp_parsed[a_it[0]]
            for b_it in inactives:
                pb = comp_parsed[b_it[0]]
                is_enant = (
                    pa["n_centers"] > 0
                    and pa["n_centers"] == pb["n_centers"]
                    and all((x == "R" and y == "S") or (x == "S" and y == "R") for x, y in zip(pa["cips"], pb["cips"]))
                )
                rel = "enantiomer" if is_enant else "diastereomer"
                dp = (a_it[2] - b_it[2]) if (a_it[2] is not None and b_it[2] is not None) else 0.0
                rank_key = (1 if is_enant else 0, dp)
                if best_pair is None or rank_key > (best_pair[0], best_pair[1]):
                    best_pair = (rank_key[0], rank_key[1], a_it, b_it, rel)
        if best_pair is not None:
            _, dp, act_it, inact_it, rel = best_pair
            raw_pairs.append(
                {
                    "assay_idx": aid,
                    "assay_chembl_id": assay_info[aid]["chembl_id"],
                    "target_chembl_id": assay_info[aid]["target_chembl_id"],
                    "assay_text": assay_info[aid]["assay_text"],
                    "official_split": assay_info[aid]["split"],
                    "non_iso": non_iso,
                    "eutomer_cid": act_it[0],
                    "eutomer_iso": act_it[1],
                    "eutomer_pact": act_it[2],
                    "distomer_cid": inact_it[0],
                    "distomer_iso": inact_it[1],
                    "distomer_pact": inact_it[2],
                    "delta_pact": dp,
                    "stereo_relation": rel,
                }
            )

    # Determine zero-leakage assay split
    if cv_fold is not None:
        cv_map = deterministic_kfold_group_split(
            [f"assay::{p['assay_chembl_id']}" for p in raw_pairs],
            fold=int(cv_fold),
            n_folds=int(n_folds),
            seed=seed,
        )
        for p in raw_pairs:
            p["split"] = cv_map[f"assay::{p['assay_chembl_id']}"]
    else:
        for p in raw_pairs:
            p["split"] = p["official_split"]

    # Optional train pair cap (never caps val or test!)
    if max_train_pairs > 0:
        train_p = [p for p in raw_pairs if p["split"] == "train"]
        other_p = [p for p in raw_pairs if p["split"] != "train"]
        train_p.sort(
            key=lambda p: (
                0 if p["stereo_relation"] == "enantiomer" else 1,
                deterministic_hash_key(f"{p['assay_idx']}:{p['non_iso']}", seed),
            )
        )
        raw_pairs = train_p[:max_train_pairs] + other_p

    logger.info(
        "[fsmol_stereo_cliff] Building 3D conformers for %d real stereoisomer cliff pairs (cv_fold=%s)...",
        len(raw_pairs),
        cv_fold,
    )

    molecules: List[Dict[str, Any]] = []
    seen_mol_ids: Set[str] = set()
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    n_exact_mirror_built = 0
    max_mirror_iso_err = 0.0
    counts_by_rel: Dict[str, Dict[str, int]] = {
        "train": {"enantiomer": 0, "diastereomer": 0},
        "val": {"enantiomer": 0, "diastereomer": 0},
        "test": {"enantiomer": 0, "diastereomer": 0},
    }

    for p_idx, p in enumerate(raw_pairs):
        sp = p["split"]
        if sp not in tasks_by_split:
            continue
        cid_e = p["eutomer_cid"]
        cid_d = p["distomer_cid"]
        m_e_2d = comp_parsed[cid_e]["mol"]
        m_d_2d = comp_parsed[cid_d]["mol"]

        m_e_3d = embed_3d_deterministic(
            m_e_2d, seed=deterministic_int_seed(f"cliff_e:{p_idx}:{cid_e}", seed), optimize=optimize_3d
        )
        if m_e_3d is None:
            continue

        # For exact enantiomers, construct exact z -> -z isometric mirror whenever CIP matches!
        exact_mirror_used = False
        m_d_3d = None
        if p["stereo_relation"] == "enantiomer":
            cand_mir = mirror_mol_z(m_e_3d)
            c_e_3d = Chem.FindMolChiralCenters(m_e_3d, includeUnassigned=False, useLegacyImplementation=False)
            c_d_3d = Chem.FindMolChiralCenters(cand_mir, includeUnassigned=False, useLegacyImplementation=False)
            if (
                len(c_e_3d) == len(c_d_3d) > 0
                and all((a[1] == "R" and b[1] == "S") or (a[1] == "S" and b[1] == "R") for a, b in zip(c_e_3d, c_d_3d))
            ):
                m_d_3d = cand_mir
                exact_mirror_used = True
                n_exact_mirror_built += 1

        if m_d_3d is None:
            m_d_3d = embed_3d_deterministic(
                m_d_2d, seed=deterministic_int_seed(f"cliff_d:{p_idx}:{cid_d}", seed), optimize=optimize_3d
            )
        if m_d_3d is None:
            continue

        gid = f"assay::{p['assay_chembl_id']}"
        pair_id = f"cliff_pair__{p['assay_chembl_id']}__{p_idx:05d}"
        mid_e = f"stereo_cliff__{p_idx:05d}__eutomer"
        mid_d = f"stereo_cliff__{p_idx:05d}__distomer"

        rec_e = extract_mol_record(
            m_e_3d,
            mol_id=mid_e,
            benchmark="fsmol_stereo_cliff",
            group_id=gid,
            split=sp,
            smiles=p["non_iso"],
            canonical_smi=p["non_iso"],
            isomeric_smi=p["eutomer_iso"],
            metadata={
                "role": "eutomer",
                "compound_idx": cid_e,
                "assay_chembl_id": p["assay_chembl_id"],
                "stereo_relation": p["stereo_relation"],
                "exact_mirror_pair": exact_mirror_used,
                "mirror_partner_id": mid_d,
            },
        )
        rec_d = extract_mol_record(
            m_d_3d,
            mol_id=mid_d,
            benchmark="fsmol_stereo_cliff",
            group_id=gid,
            split=sp,
            smiles=p["non_iso"],
            canonical_smi=p["non_iso"],
            isomeric_smi=p["distomer_iso"],
            metadata={
                "role": "distomer",
                "compound_idx": cid_d,
                "assay_chembl_id": p["assay_chembl_id"],
                "stereo_relation": p["stereo_relation"],
                "exact_mirror_pair": exact_mirror_used,
                "mirror_partner_id": mid_e,
            },
        )
        if exact_mirror_used:
            iso_err = max_pairwise_distance_diff(rec_e["coords"], rec_d["coords"])
            if iso_err > max_mirror_iso_err:
                max_mirror_iso_err = iso_err

        for r in (rec_e, rec_d):
            if r["mol_id"] not in seen_mol_ids:
                seen_mol_ids.add(r["mol_id"])
                molecules.append(r)

        counts_by_rel[sp][p["stereo_relation"]] += 1

        # Emit BOTH ordered directions (eutomer=A, distomer=B) and (distomer=A, eutomer=B)
        # so the task is strictly 50/50 balanced and swap/mirror consistency is exact!
        orderings = (
            ("ab", mid_e, mid_d, 1, "A", +abs(p["delta_pact"])),
            ("ba", mid_d, mid_e, 0, "B", -abs(p["delta_pact"])),
        )
        for tag_ord, m_a, m_b, y_val, ans_txt, signed_dp in orderings:
            tid = f"task__{pair_id}__{tag_ord}"
            partner_tid = f"task__{pair_id}__{'ba' if tag_ord == 'ab' else 'ab'}"
            tasks_by_split[sp].append(
                {
                    "task_id": tid,
                    "benchmark": "fsmol_stereo_cliff",
                    "split": sp,
                    "group_id": gid,
                    "task_type": "pair_cls",
                    "mol_ids": [m_a, m_b],
                    "assay_text": p["assay_text"],
                    "prompt_with_smiles": (
                        f"Bioassay: {p['assay_text']}\n"
                        f"Stereoisomers A and B share identical 2D connectivity (non-isomeric SMILES: {p['non_iso']}) "
                        f"but differ in 3D stereochemistry ({p['stereo_relation']} pair). "
                        f"Which stereoisomer (A or B) is the active eutomer in this assay? Answer A or B."
                    ),
                    "prompt_blind": (
                        f"Bioassay: {p['assay_text']}\n"
                        f"Stereoisomers A and B share identical 2D connectivity and differ only in 3D stereochemistry "
                        f"({p['stereo_relation']} pair). Based on their 3D quantum/chiral embeddings and the assay description, "
                        f"which stereoisomer (A or B) is the active eutomer? Answer A or B."
                    ),
                    "target_value": int(y_val),
                    "target_text": ans_txt,
                    "metadata": {
                        "pair_id": pair_id,
                        "mirror_partner_task_id": partner_tid,
                        "subset": p["stereo_relation"],
                        "stereo_relation": p["stereo_relation"],
                        "exact_mirror_pair": exact_mirror_used,
                        "assay_id": p["assay_idx"],
                        "assay_chembl_id": p["assay_chembl_id"],
                        "target_chembl_id": p["target_chembl_id"],
                        "non_isomeric_smiles": p["non_iso"],
                        "delta_pact": round(float(signed_dp), 5),
                    },
                }
            )

    return write_benchmark_bundle(
        out_dir,
        "fsmol_stereo_cliff",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={
            "source_url": CLAMP_FSMOL_URL,
            "cv_fold": cv_fold,
            "n_folds": n_folds if cv_fold is not None else None,
            "exact_mirror_enantiomer_pairs": n_exact_mirror_built,
            "max_mirror_isometry_error_angstrom": round(max_mirror_iso_err, 8),
            "counts_by_relation": counts_by_rel,
        },
    )


# ---------------------------------------------------------------------------
# Benchmark 3: chidek_optical (Pure Real Experimental 589 nm Optical Rotation)
# ---------------------------------------------------------------------------

def _ensure_chidek_data(cache_dir: Path) -> Path:
    repo_dir = Path(cache_dir) / "ChiDeK"
    data_dir = repo_dir / "data"
    if (data_dir / "hct_ecd_axial.pkl").exists() and (data_dir / "optical_rotation_589nm.csv").exists():
        return data_dir
    if git_clone_shallow(CHIDEK_REPO_URL, repo_dir) and (data_dir / "hct_ecd_axial.pkl").exists():
        return data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("hct_ecd_axial.pkl", "optical_rotation_589nm.csv"):
        download_file(f"{CHIDEK_RAW_BASE}/{fname}", data_dir / fname, min_bytes=128)
    return data_dir


def build_chidek_optical(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build pure real experimental 589 nm optical rotation sign benchmark from ChiDeK.

    Contains ZERO synthetic RDKit biaryls: every entry is an experimental chiroptical
    measurement testing true quantum-electronic chirality beyond deterministic CIP rules.
    """
    Chem, _, _ = _import_rdkit()
    data_dir = _ensure_chidek_data(cache_dir)
    pkl_path = data_dir / "hct_ecd_axial.pkl"
    or_path = data_dir / "optical_rotation_589nm.csv"

    id2or: Dict[int, float] = {}
    with open(or_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                k = int(row["id"])
                v = float(row["OR_589nm"])
                if math.isfinite(v) and abs(v) > 1e-9:
                    id2or[k] = v
            except Exception:
                continue

    try:
        import sys as _sys
        import pandas as pd

        # Shim legacy numpy.core / numpy._core module alias across NumPy 1.x / 2.x pickles
        if hasattr(np, "_core") and "numpy.core" not in _sys.modules:
            _sys.modules["numpy.core"] = np._core  # type: ignore[attr-defined]
        df_or = pd.read_pickle(pkl_path)
        rows = [(i, r) for i, (_, r) in enumerate(df_or.iterrows())]
    except Exception as pkl_err:
        logger.warning("[chidek_optical] pd.read_pickle failed (%s); trying raw pickle.load.", pkl_err)
        with open(pkl_path, "rb") as f:
            raw_obj = pickle.load(f)
        if hasattr(raw_obj, "iterrows"):
            rows = [(i, r) for i, (_, r) in enumerate(raw_obj.iterrows())]
        else:
            rows = list(enumerate(raw_obj))

    parsed_entries: List[Dict[str, Any]] = []
    seen: Set[Tuple[int, bool]] = set()
    parse_errors = 0
    for _, row in rows:
        try:
            raw_id = str(row["id"])
            suffix = raw_id.split("_")[-1]
            is_neg = "-" in suffix
            parent_num = abs(int(suffix))
            if parent_num not in id2or or (parent_num, is_neg) in seen:
                continue
            mol = row["rdkit_mol"]
            if mol is None or mol.GetNumConformers() == 0:
                continue
            if any(a.GetNumImplicitHs() > 0 for a in mol.GetAtoms()):
                mol = Chem.AddHs(mol, addCoords=True)
            base_or = id2or[parent_num]
            signed_or = -base_or if is_neg else base_or
            or_sign = "+" if signed_or > 0 else "-"
            non_iso = canonical_non_isomeric_smiles(mol)
            iso = canonical_isomeric_smiles(mol)
            seen.add((parent_num, is_neg))
            parsed_entries.append(
                {
                    "raw_id": raw_id,
                    "parent_num": parent_num,
                    "is_neg": is_neg,
                    "mol": mol,
                    "signed_or": signed_or,
                    "label_int": 1 if signed_or > 0 else 0,
                    "or_sign": or_sign,
                    "non_iso": non_iso,
                    "iso": iso,
                    "group_id": f"chidek_parent_{parent_num}",
                }
            )
        except Exception:
            parse_errors += 1
            continue

    if not parsed_entries:
        raise RuntimeError(
            f"[chidek_optical] Loaded 0 valid molecules from {pkl_path} "
            f"(raw rows={len(rows)}, parse_errors={parse_errors}, id2or={len(id2or)}). "
            "Check pandas/numpy/rdkit pickle compatibility."
        )

    split_map = deterministic_group_split([e["group_id"] for e in parsed_entries], seed=seed, ratios=(0.8, 0.1, 0.1))
    by_parent: Dict[int, Dict[bool, str]] = defaultdict(dict)
    for e in parsed_entries:
        tag = "neg" if e["is_neg"] else "pos"
        e["mol_id"] = f"chidek_optical__{e['parent_num']:04d}__{tag}"
        e["task_id"] = f"task__{e['mol_id']}"
        by_parent[e["parent_num"]][e["is_neg"]] = e["mol_id"]

    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for e in parsed_entries:
        sp = split_map[e["group_id"]]
        partner_mid = by_parent[e["parent_num"]].get(not e["is_neg"])
        partner_tid = f"task__{partner_mid}" if partner_mid else None
        pair_id = f"chidek_pair_{e['parent_num']:04d}"
        molecules.append(
            extract_mol_record(
                e["mol"],
                mol_id=e["mol_id"],
                benchmark="chidek_optical",
                group_id=e["group_id"],
                split=sp,
                smiles=e["non_iso"],
                canonical_smi=e["non_iso"],
                isomeric_smi=e["iso"],
                metadata={
                    "subset": "chidek_optical",
                    "optical_rotation_589nm": e["signed_or"],
                    "optical_rotation_sign": e["or_sign"],
                    "mirror_partner_id": partner_mid,
                },
            )
        )
        tasks_by_split[sp].append(
            {
                "task_id": e["task_id"],
                "benchmark": "chidek_optical",
                "split": sp,
                "group_id": e["group_id"],
                "task_type": "binary_cls",
                "mol_ids": [e["mol_id"]],
                "assay_text": "",
                "prompt_with_smiles": (
                    f"Predict the experimental 589 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
                    f"of this chiral molecule (non-isomeric SMILES: {e['non_iso']}). Answer + or -."
                ),
                "prompt_blind": (
                    "Predict the experimental 589 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
                    "of the chiral molecule encoded by its 3D quantum/chiral embeddings. Answer + or -."
                ),
                "target_value": e["label_int"],
                "target_text": e["or_sign"],
                "metadata": {
                    "pair_id": pair_id,
                    "subset": "chidek_optical",
                    "optical_rotation_589nm": e["signed_or"],
                    "optical_rotation_sign": e["or_sign"],
                    "non_isomeric_smiles": e["non_iso"],
                    "mirror_partner_id": partner_mid,
                    "mirror_partner_task_id": partner_tid,
                },
            }
        )

    return write_benchmark_bundle(
        out_dir,
        "chidek_optical",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={"source_repo": CHIDEK_REPO_URL, "real_experimental_only": True},
    )


# ---------------------------------------------------------------------------
# Benchmark 4: pharm_instruct (Physics-Grounded Chiral Pharmacology CoT)
# ---------------------------------------------------------------------------

_CURATED_PHARM_COT: Tuple[Tuple[str, str, str, str], ...] = (
    (
        "CC(C)NCC(O)COc1cccc2ccccc12",
        "Beta-adrenergic receptor antagonist binding assay (Homo sapiens).",
        "Explain why (S)-propranolol is roughly 100-fold more potent than (R)-propranolol at beta-adrenergic receptors.",
        "<think>In the beta-adrenergic orthosteric pocket, the beta-hydroxyl group of (S)-propranolol forms a directional "
        "hydrogen bond with Asn312 while its secondary amine engages Asp113 and the naphthalene ring packs into the hydrophobic "
        "cleft. Inverting the stereocenter to (R)-propranolol breaks this three-point chiral pharmacophore fit.</think>"
        "<answer>Active (eutomer: S-enantiomer)</answer>",
    ),
    (
        "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
        "Cyclooxygenase-2 (COX-2) inhibition assay (Homo sapiens).",
        "Analyze stereoselective COX inhibition between the (S) and (R) enantiomers of naproxen.",
        "<think>(S)-Naproxen aligns its alpha-methyl group into a complementary hydrophobic sub-pocket of the COX active site "
        "while positioning the carboxylate for salt-bridge formation with Arg120; the (R)-enantiomer clashes sterically and is "
        "dramatically weaker as a COX inhibitor.</think><answer>Active (eutomer: S-enantiomer)</answer>",
    ),
    (
        "CNC1(c2ccccc2Cl)CCCCC1=O",
        "NMDA receptor ion channel antagonist affinity assay (Homo sapiens).",
        "Compare the NMDA receptor affinity of (S)-ketamine (esketamine) versus (R)-ketamine.",
        "<think>(S)-Ketamine exhibits roughly 3- to 4-fold higher affinity at the phencyclidine site within the NMDA receptor "
        "channel pore because its 3D cyclohexanone and ortho-chlorophenyl spatial orientation optimizes hydrophobic and H-bond "
        "contacts inside the chiral transmembrane pore.</think><answer>Active (eutomer: S-enantiomer)</answer>",
    ),
    (
        "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1",
        "Beta-2 adrenergic receptor agonist functional cAMP assay (Homo sapiens).",
        "Explain the stereoselective pharmacology of (R)-albuterol (levalbuterol) versus (S)-albuterol.",
        "<think>(R)-Albuterol carries the same 3D spatial orientation at the beta-OH carbon as endogenous norepinephrine, "
        "engaging Ser203/Ser207 and Asn293 to trigger beta-2 agonist signaling, whereas (S)-albuterol has ~100x lower affinity "
        "and lacks bronchodilator efficacy.</think><answer>Active (eutomer: R-enantiomer)</answer>",
    ),
)


def build_pharm_instruct(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    max_train_cliff_cots: int = 200,
) -> Dict[str, Any]:
    """Build zero-leakage chiral pharmacology CoT dataset strictly from curated classics + train cliffs."""
    del cache_dir
    Chem, _, _ = _import_rdkit()
    molecules: List[Dict[str, Any]] = []
    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}

    # 1. Curated chiral pharmacology rationales (strictly placed in train to preserve zero-shot test purity)
    for idx, (smi, assay_txt, q, ans) in enumerate(_CURATED_PHARM_COT):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        m3d = embed_3d_deterministic(m, seed=deterministic_int_seed(f"pharm_cot:{idx}", seed))
        if m3d is None:
            continue
        non_iso = canonical_non_isomeric_smiles(m)
        iso = canonical_isomeric_smiles(m)
        mid = f"pharm_instruct__classic_{idx:04d}"
        gid = f"instruct_classic::{idx}"
        molecules.append(
            extract_mol_record(
                m3d,
                mol_id=mid,
                benchmark="pharm_instruct",
                group_id=gid,
                split="train",
                smiles=non_iso,
                canonical_smi=non_iso,
                isomeric_smi=iso,
                metadata={"source": "curated_chiral_pharmacology"},
            )
        )
        tasks_by_split["train"].append(
            {
                "task_id": f"task__{mid}",
                "benchmark": "pharm_instruct",
                "split": "train",
                "group_id": gid,
                "task_type": "instruction_cot",
                "mol_ids": [mid],
                "assay_text": assay_txt,
                "prompt_with_smiles": f"Bioassay: {assay_txt}\nCompound (non-isomeric SMILES: {non_iso}). {q}",
                "prompt_blind": f"Bioassay: {assay_txt}\nUsing the 3D molecular embeddings: {q}",
                "target_value": None,
                "target_text": ans,
                "metadata": {"non_isomeric_smiles": non_iso, "source": "curated_chiral_pharmacology"},
            }
        )

    # 2. Auto-synthesize physics-grounded CoTs strictly from TRAIN-split `fsmol_stereo_cliff` (zero val/test overlap!)
    cliff_dir = Path(out_dir) / "fsmol_stereo_cliff"
    if (cliff_dir / "tasks_train.jsonl").exists() and (cliff_dir / "molecules.jsonl").exists():
        train_cliffs = read_jsonl(cliff_dir / "tasks_train.jsonl")[:max_train_cliff_cots]
        cliff_mols = {r["mol_id"]: r for r in read_jsonl(cliff_dir / "molecules.jsonl")}
        seen_m: Set[str] = {r["mol_id"] for r in molecules}
        for idx, t in enumerate(train_cliffs):
            m_ids = t["mol_ids"]
            if not all(mid in cliff_mols for mid in m_ids):
                continue
            for mid in m_ids:
                if mid not in seen_m:
                    seen_m.add(mid)
                    rec_copy = dict(cliff_mols[mid])
                    rec_copy["benchmark"] = "pharm_instruct"
                    molecules.append(rec_copy)
            ans_letter = t["target_text"]
            rel = t["metadata"].get("stereo_relation", "stereoisomer")
            dp = abs(float(t["metadata"].get("delta_pact", 0.0)))
            assay_txt = t.get("assay_text", "")
            cot = (
                f"<think>Both compounds share identical 2D connectivity ({t['metadata']['non_isomeric_smiles']}) "
                f"and form a matched {rel} pair tested in the same ChEMBL bioassay. "
                f"Evaluating the parity-odd 3D chiral frame orientation and local electrostatic distribution "
                f"against the target pocket requirements identifies stereoisomer {ans_letter} as the active eutomer"
                f"{f' (potency shift ~{dp:.2f} log units)' if dp > 0.1 else ''}.</think>"
                f"<answer>{ans_letter}</answer>"
            )
            tasks_by_split["train"].append(
                {
                    "task_id": f"task__pharm_instruct__cliff_{idx:05d}",
                    "benchmark": "pharm_instruct",
                    "split": "train",
                    "group_id": f"instruct_train__{t['group_id']}",
                    "task_type": "instruction_cot",
                    "mol_ids": m_ids,
                    "assay_text": assay_txt,
                    "prompt_with_smiles": t["prompt_with_smiles"],
                    "prompt_blind": t["prompt_blind"],
                    "target_value": None,
                    "target_text": cot,
                    "metadata": {"non_isomeric_smiles": t["metadata"]["non_isomeric_smiles"], "source": "fsmol_train_cliff"},
                }
            )

    return write_benchmark_bundle(
        out_dir,
        "pharm_instruct",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={"strictly_train_only": True},
    )


# ---------------------------------------------------------------------------
# Orchestrator, Loader & Offline Self-Test
# ---------------------------------------------------------------------------

def resolve_benchmark_list(spec: Sequence[str]) -> List[str]:
    names: List[str] = []
    for item in spec:
        for tok in item.split(","):
            tok = tok.strip().lower()
            if not tok:
                continue
            if tok == "all":
                for b in ALL_BENCHMARKS:
                    if b not in names:
                        names.append(b)
            elif tok == "all_ext":
                for b in EXTENDED_BENCHMARKS:
                    if b not in names:
                        names.append(b)
            else:
                resolved = BENCHMARK_ALIASES.get(tok, tok)
                if resolved not in EXTENDED_BENCHMARKS:
                    raise ValueError(f"Unknown benchmark {tok!r}; choose from {EXTENDED_BENCHMARKS}")
                if resolved not in names:
                    names.append(resolved)
    return names or list(ALL_BENCHMARKS)


def build_benchmarks(
    out_dir: Path,
    benchmarks: Sequence[str],
    *,
    cache_dir: Optional[Path] = None,
    seed: int = 42,
    max_train_assays: int = 300,
    max_val_assays: int = 40,
    max_test_assays: int = 157,
    max_mols_per_train_assay: int = 32,
    max_mols_per_val_assay: int = 32,
    max_mols_per_test_assay: int = 48,
    stereo_cv_fold: Optional[int] = None,
    max_train_stereo_pairs: int = 0,
    optimize_3d: bool = True,
) -> Dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    raw_cache = Path(cache_dir) if cache_dir is not None else (out_path / "_raw_cache")
    raw_cache.mkdir(parents=True, exist_ok=True)

    resolved = resolve_benchmark_list(benchmarks)
    # Build fsmol_stereo_cliff before pharm_instruct so CoT can pull train cliffs cleanly
    if "pharm_instruct" in resolved and "fsmol_stereo_cliff" in resolved:
        resolved = [b for b in resolved if b != "pharm_instruct"] + ["pharm_instruct"]

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "benchmarks": {},
    }
    for bm in resolved:
        if bm == "fsmol_zeroshot":
            meta = build_fsmol_zeroshot(
                out_path,
                raw_cache,
                seed=seed,
                max_train_assays=max_train_assays,
                max_val_assays=max_val_assays,
                max_test_assays=max_test_assays,
                max_mols_per_train_assay=max_mols_per_train_assay,
                max_mols_per_val_assay=max_mols_per_val_assay,
                max_mols_per_test_assay=max_mols_per_test_assay,
                optimize_3d=optimize_3d,
            )
        elif bm == "fsmol_stereo_cliff":
            meta = build_fsmol_stereo_cliff(
                out_path,
                raw_cache,
                seed=seed,
                cv_fold=stereo_cv_fold,
                max_train_pairs=max_train_stereo_pairs,
                optimize_3d=optimize_3d,
            )
        elif bm == "chidek_optical":
            meta = build_chidek_optical(out_path, raw_cache, seed=seed)
        elif bm == "pharm_instruct":
            meta = build_pharm_instruct(out_path, raw_cache, seed=seed)
        else:
            raise ValueError(f"Unsupported benchmark {bm!r}")
        manifest["benchmarks"][bm] = meta

    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_benchmark(data_dir: Path, benchmark: str, split: str = "test") -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    bm_dir = Path(data_dir) / benchmark
    mols = {r["mol_id"]: r for r in read_jsonl(bm_dir / "molecules.jsonl")}
    tasks = read_jsonl(bm_dir / f"tasks_{split}.jsonl")
    return mols, tasks


def run_self_test() -> None:
    """Fast offline self-test verifying exact 3D mirror isometry, zero stereo leakage, and zero group overlap."""
    Chem, _, _ = _import_rdkit()
    m_r = embed_3d_deterministic(Chem.MolFromSmiles("C[C@H](O)F"), seed=42)
    assert m_r is not None
    m_s = mirror_mol_z(m_r)
    c_r = Chem.FindMolChiralCenters(m_r, includeUnassigned=False, useLegacyImplementation=False)
    c_s = Chem.FindMolChiralCenters(m_s, includeUnassigned=False, useLegacyImplementation=False)
    assert len(c_r) == 1 and len(c_s) == 1 and c_r[0][1] != c_s[0][1], f"Expected opposite CIP: {c_r} vs {c_s}"

    rec_r = extract_mol_record(
        m_r, mol_id="m_r", benchmark="test", group_id="assay::1", split="test",
        smiles=canonical_non_isomeric_smiles(m_r), canonical_smi=canonical_non_isomeric_smiles(m_r),
        isomeric_smi=canonical_isomeric_smiles(m_r),
    )
    rec_s = extract_mol_record(
        m_s, mol_id="m_s", benchmark="test", group_id="assay::1", split="test",
        smiles=canonical_non_isomeric_smiles(m_s), canonical_smi=canonical_non_isomeric_smiles(m_s),
        isomeric_smi=canonical_isomeric_smiles(m_s),
    )
    iso_err = max_pairwise_distance_diff(rec_r["coords"], rec_s["coords"])
    assert iso_err < 1e-5, f"Mirror isometry error too large: {iso_err}"
    assert "@" not in rec_r["canonical_smiles"]

    # Verify zero-overlap assay k-fold split
    gids = [f"assay::{i}" for i in range(25)]
    kmap = deterministic_kfold_group_split(gids, fold=0, n_folds=5, seed=42)
    assert set(kmap.values()) == {"train", "val", "test"}

    with tempfile.TemporaryDirectory() as tmp:
        meta = build_pharm_instruct(Path(tmp), Path(tmp), seed=42)
        assert meta["validation"]["zero_group_overlap_verified"] is True
        assert meta["validation"]["num_tasks"]["train"] >= 4

    print(f"[datasets self-test PASS] mirror_isometry_err={iso_err:.2e} A, zero-leakage & k-fold checks OK.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build zero-leakage QuVis-Pharm datasets.")
    p.add_argument("--out-dir", type=str, default="data/processed")
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--benchmarks", nargs="+", default=["all"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-assays", type=int, default=300)
    p.add_argument("--max-val-assays", type=int, default=40)
    p.add_argument("--max-test-assays", type=int, default=157)
    p.add_argument("--max-mols-per-train-assay", type=int, default=32)
    p.add_argument("--max-mols-per-val-assay", type=int, default=32)
    p.add_argument("--max-mols-per-test-assay", type=int, default=48)
    p.add_argument("--stereo-cv-fold", type=int, default=None, help="Optional 0..4 assay-grouped 5-fold CV fold for fsmol_stereo_cliff.")
    p.add_argument("--max-train-stereo-pairs", type=int, default=0, help="Optional cap on train stereo cliff pairs (0 = all).")
    p.add_argument("--no-optimize-3d", action="store_true")
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    build_benchmarks(
        out_dir=Path(args.out_dir),
        benchmarks=args.benchmarks,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        seed=args.seed,
        max_train_assays=args.max_train_assays,
        max_val_assays=args.max_val_assays,
        max_test_assays=args.max_test_assays,
        max_mols_per_train_assay=args.max_mols_per_train_assay,
        max_mols_per_val_assay=args.max_mols_per_val_assay,
        max_mols_per_test_assay=args.max_mols_per_test_assay,
        stereo_cv_fold=args.stereo_cv_fold,
        max_train_stereo_pairs=args.max_train_stereo_pairs,
        optimize_3d=not args.no_optimize_3d,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
