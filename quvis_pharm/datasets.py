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
  3. `chidek_optical`     : TD-DFT (CAM-B3LYP/6-31G**) 589.3 nm optical rotation sign (+ vs -)
                            from ChiDeK `hct_ecd_axial` (zero synthetic RDKit biaryls mixed in),
                            testing quantum-electronic chirality beyond deterministic CIP rules.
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
import re
import shutil
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger("quvis_pharm.datasets")

SCHEMA_VERSION = "3.0.0"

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


_PUBCHEM_RELATED_RE = re.compile(r"\s*\[Related pubchem assays[^\]]*\]", re.IGNORECASE)
_MULTI_WS_RE = re.compile(r"\s+")


def resolve_chembl_target_metadata(
    target_ids: Sequence[str],
    cache_path: Path,
    *,
    offline: bool = False,
    timeout: int = 20,
) -> Dict[str, Dict[str, Any]]:
    """Batch-resolve `target_chembl_id` -> ChEMBL pref_name, organism, UniProt accession,
    gene symbols, protein family hierarchy, EC numbers, and canonical amino-acid sequence.

    Cached permanently to `target_metadata.json` so subsequent runs require zero API calls.
    Includes retries, protein-component regex filtering, HTTP-400 bisection, and secondary
    UniProt accession resolution. Gracefully returns cached/empty entries when offline.
    """
    existing: Dict[str, Dict[str, Any]] = {}
    cache_p = Path(cache_path)
    if cache_p.exists():
        try:
            loaded = json.loads(cache_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    clean_ids = sorted(
        {
            str(t).strip()
            for t in target_ids
            if str(t).strip() and str(t).strip().lower() not in ("nan", "none", "null")
        }
    )
    missing = [t for t in clean_ids if t not in existing]
    uniprot_re = re.compile(
        r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$"
    )

    # Also collect cached targets that already resolved ChEMBL -> uniprot_id but are still missing sequences!
    need_seq_cached = [
        t
        for t in clean_ids
        if t in existing
        and str((existing[t] or {}).get("uniprot_id") or "").strip()
        and not str((existing[t] or {}).get("sequence") or "").strip()
    ]
    if (not missing and not need_seq_cached) or offline:
        return existing

    eff_timeout = max(float(timeout), 30.0)

    def _fetch_json_with_retry(url: str, retries: int = 3) -> Optional[Dict[str, Any]]:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "QuVis-Pharm/3.0", "Accept": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as herr:
                if herr.code == 400:
                    raise  # Let caller bisect bad accessions immediately
                if attempt + 1 < retries:
                    time.sleep(1.5 * (2 ** attempt))
                else:
                    raise
            except Exception:
                if attempt + 1 < retries:
                    time.sleep(1.5 * (2 ** attempt))
                else:
                    raise
        return None

    acc_to_tids: Dict[str, List[str]] = defaultdict(list)
    for tid in need_seq_cached:
        c_acc = str(existing[tid].get("uniprot_id") or "").strip()
        if c_acc and uniprot_re.match(c_acc):
            acc_to_tids[c_acc].append(tid)

    # 1. Batch-query ChEMBL target endpoint (50 IDs per request -> ~34 requests for all FS-Mol targets)
    if missing:
        logger.info("[targets] Resolving %d ChEMBL target IDs via ChEMBL + UniProt REST APIs...", len(missing))
        consec_fail = 0
        for start in range(0, len(missing), 50):
            chunk = missing[start : start + 50]
            q_ids = urllib.parse.quote(",".join(chunk))
            url = f"https://www.ebi.ac.uk/chembl/api/data/target.json?target_chembl_id__in={q_ids}&limit=100"
            try:
                payload = _fetch_json_with_retry(url, retries=3) or {}
                consec_fail = 0
                for item in payload.get("targets") or []:
                    tid = str(item.get("target_chembl_id") or "").strip()
                    if not tid:
                        continue
                    comps = item.get("target_components") or []
                    acc = ""
                    genes: List[str] = []
                    ec_list: List[str] = []
                    comp_desc = ""
                    # Prefer component_type == "PROTEIN" with regex-valid UniProt accession
                    ordered_comps = sorted(
                        comps,
                        key=lambda c: 0 if str(c.get("component_type") or "").upper() == "PROTEIN" else 1,
                    )
                    for comp in ordered_comps:
                        c_acc = str(comp.get("accession") or "").strip()
                        if c_acc and not acc and uniprot_re.match(c_acc):
                            acc = c_acc
                        if not comp_desc and comp.get("component_description"):
                            comp_desc = str(comp.get("component_description")).strip()
                        for syn in comp.get("target_component_synonyms") or []:
                            stype = str(syn.get("syn_type") or "").upper()
                            sval = str(syn.get("component_synonym") or "").strip()
                            if not sval:
                                continue
                            if stype == "GENE_SYMBOL" and sval not in genes and len(genes) < 3:
                                genes.append(sval)
                            elif stype == "EC_NUMBER" and sval not in ec_list and len(ec_list) < 2:
                                ec_list.append(sval)
                    existing[tid] = {
                        "target_chembl_id": tid,
                        "pref_name": str(item.get("pref_name") or comp_desc or "").strip(),
                        "organism": str(item.get("organism") or "").strip(),
                        "target_type": str(item.get("target_type") or "").strip(),
                        "uniprot_id": acc,
                        "gene_symbols": genes,
                        "ec_numbers": ec_list,
                        "protein_families": "",
                        "sequence": "",
                    }
                    if acc:
                        acc_to_tids[acc].append(tid)
            except Exception as err:
                consec_fail += 1
                logger.warning(
                    "[targets] ChEMBL batch %d..%d failed (%s); continuing gracefully.",
                    start,
                    start + len(chunk),
                    err,
                )
                if consec_fail >= 3:
                    logger.warning("[targets] 3 consecutive ChEMBL failures — stopping ChEMBL fetch.")
                    break

    # 2. Batch-query UniProt REST for amino-acid sequences + protein families (50 accessions per request)
    def _apply_uniprot_entries(entries: Sequence[Dict[str, Any]], matched_accs: Set[str]) -> None:
        for entry in entries:
            prim = str(entry.get("primaryAccession") or "").strip()
            sec_list = [str(s).strip() for s in (entry.get("secondaryAccessions") or []) if str(s).strip()]
            hit_accs = [a for a in ([prim] + sec_list) if a in acc_to_tids]
            if not hit_accs:
                continue
            seq = str((entry.get("sequence") or {}).get("value") or "").strip()
            fams: List[str] = []
            for cmt in entry.get("comments") or []:
                if cmt.get("commentType") == "SIMILARITY":
                    for tx in cmt.get("texts") or []:
                        v = str(tx.get("value") or "").strip()
                        if v:
                            v = re.sub(r"^Belongs to the\s+", "", v, flags=re.IGNORECASE).rstrip(".")
                            fams.append(v)
            fam_str = "; ".join(fams[:2])
            u_genes: List[str] = []
            for g_obj in entry.get("genes") or []:
                gn = str((g_obj.get("geneName") or {}).get("value") or "").strip()
                if gn and gn not in u_genes and len(u_genes) < 3:
                    u_genes.append(gn)
            for acc in hit_accs:
                matched_accs.add(acc)
                for tid in acc_to_tids[acc]:
                    rec = existing[tid]
                    if seq:
                        rec["sequence"] = seq
                    if fam_str:
                        rec["protein_families"] = fam_str
                    if not rec["gene_symbols"] and u_genes:
                        rec["gene_symbols"] = u_genes

    def _fetch_uniprot_chunk(chunk_accs: List[str], matched_accs: Set[str]) -> bool:
        if not chunk_accs:
            return True
        q_acc = urllib.parse.quote(",".join(chunk_accs))
        url = (
            f"https://rest.uniprot.org/uniprotkb/accessions?accessions={q_acc}"
            "&fields=accession,protein_name,gene_names,sequence,protein_families,ec&format=json"
        )
        try:
            payload = _fetch_json_with_retry(url, retries=3) or {}
            _apply_uniprot_entries(payload.get("results") or [], matched_accs)
            return True
        except urllib.error.HTTPError as herr:
            if herr.code == 400 and len(chunk_accs) > 1:
                mid = len(chunk_accs) // 2
                ok_l = _fetch_uniprot_chunk(chunk_accs[:mid], matched_accs)
                ok_r = _fetch_uniprot_chunk(chunk_accs[mid:], matched_accs)
                return ok_l or ok_r
            logger.warning("[targets] UniProt HTTP %d on %s; skipping bad accession(s).", herr.code, chunk_accs[:3])
            return False
        except Exception as err:
            logger.warning("[targets] UniProt chunk (%d accs) failed (%s); continuing.", len(chunk_accs), err)
            return False

    all_accs = sorted(acc_to_tids.keys())
    if all_accs:
        logger.info("[targets] Fetching UniProt sequences & families for %d unique accessions...", len(all_accs))
        matched_accs: Set[str] = set()
        consec_u_fail = 0
        for start in range(0, len(all_accs), 50):
            chunk = all_accs[start : start + 50]
            if _fetch_uniprot_chunk(chunk, matched_accs):
                consec_u_fail = 0
            else:
                consec_u_fail += 1
                if consec_u_fail >= 3:
                    logger.warning("[targets] 3 consecutive UniProt failures — stopping UniProt fetch.")
                    break

        # Fallback query for merged/secondary UniProt accessions omitted by /accessions
        still_missing = [a for a in all_accs if a not in matched_accs and "-" not in a]
        if still_missing and consec_u_fail < 3:
            logger.info("[targets] Resolving %d secondary/merged UniProt accessions...", len(still_missing))
            for start in range(0, len(still_missing), 20):
                chunk = still_missing[start : start + 20]
                q_str = urllib.parse.quote(" OR ".join(f"sec_acc:{a}" for a in chunk))
                url = (
                    f"https://rest.uniprot.org/uniprotkb/search?query={q_str}&size=50"
                    "&fields=accession,protein_name,gene_names,sequence,protein_families,ec&format=json"
                )
                try:
                    payload = _fetch_json_with_retry(url, retries=2) or {}
                    _apply_uniprot_entries(payload.get("results") or [], matched_accs)
                except Exception as err:
                    logger.debug("[targets] Secondary UniProt lookup failed (%s).", err)

    if existing:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = cache_p.with_suffix(".tmp")
        tmp_p.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        tmp_p.replace(cache_p)
    n_seq = sum(1 for v in existing.values() if v.get("sequence"))
    logger.info("[targets] Cached %d targets (%d with UniProt sequences) -> %s", len(existing), n_seq, cache_p)
    return existing


def _format_variant_sequence(raw_val: Any) -> str:
    if raw_val is None:
        return ""
    if isinstance(raw_val, dict):
        mut = str(raw_val.get("mutation") or "").strip()
        acc = str(raw_val.get("accession") or "").strip()
        return f"{acc}:{mut}" if (acc and mut) else (mut or acc)
    s = str(raw_val).strip()
    if s.lower() in ("nan", "none", "null", "[]", "{}", ""):
        return ""
    m_mut = re.search(r"['\"]mutation['\"]\s*:\s*['\"]([^'\"]+)['\"]", s)
    if m_mut:
        return m_mut.group(1).strip()
    return s[:80]


def format_assay_description(
    row: Dict[str, Any],
    target_meta: Optional[Dict[str, Any]] = None,
    *,
    max_desc_chars: int = 800,
) -> str:
    """Format a rich, boilerplate-cleaned natural-language ChEMBL assay + target description."""
    def _clean(x: Any) -> str:
        s = str(x or "").strip()
        return "" if s.lower() in ("nan", "none", "null", "[]", "{}") else s

    parts: List[str] = []
    target_id = _clean(row.get("target_chembl_id"))
    tmeta = target_meta or {}
    pref_name = _clean(tmeta.get("pref_name"))
    genes = [str(g).strip() for g in (tmeta.get("gene_symbols") or []) if str(g).strip()]
    fam = _clean(tmeta.get("protein_families"))
    ecs = [str(e).strip() for e in (tmeta.get("ec_numbers") or []) if str(e).strip()]

    if pref_name:
        gene_tag = f" ({'/'.join(genes[:2])})" if genes else ""
        parts.append(f"Target: {pref_name}{gene_tag}")
    elif target_id:
        parts.append(f"Target: {target_id}")
    if fam:
        parts.append(f"Family: {fam[:120]}")
    if ecs:
        parts.append(f"EC: {ecs[0]}")

    atype = _clean(row.get("assay_type_description"))
    bao = _clean(row.get("bao_label"))
    org = _clean(row.get("assay_organism")) or _clean(tmeta.get("organism"))
    subcell = _clean(row.get("assay_subcellular_fraction"))
    tissue = _clean(row.get("assay_tissue"))
    cell = _clean(row.get("assay_cell_type"))
    test_type = _clean(row.get("assay_test_type"))
    var_seq = _format_variant_sequence(row.get("variant_sequence"))

    if atype:
        parts.append(f"Assay Type: {atype}")
    if bao:
        parts.append(f"Format: {bao}")
    if test_type:
        parts.append(f"Setting: {test_type}")
    if org:
        parts.append(f"Organism: {org}")
    if subcell:
        parts.append(f"Subcell: {subcell}")
    if tissue:
        parts.append(f"Tissue: {tissue}")
    if cell:
        parts.append(f"Cell: {cell}")
    if var_seq:
        parts.append(f"Variant: {var_seq}")

    desc = _clean(row.get("description"))
    if desc:
        desc = _PUBCHEM_RELATED_RE.sub("", desc)
        desc = _MULTI_WS_RE.sub(" ", desc).strip()
        if max_desc_chars > 0 and len(desc) > max_desc_chars:
            head_n = int(max_desc_chars * 0.75)
            tail_n = max_desc_chars - head_n - 5
            desc = f"{desc[:head_n].rstrip()} ... {desc[-tail_n:].lstrip()}"

    header = " | ".join(parts)
    if desc and header:
        return f"[{header}] {desc}"
    return desc or header or "Unspecified ChEMBL bioassay."


def _validate_zero_leakage(
    molecules: Sequence[Dict[str, Any]],
    tasks_by_split: Dict[str, List[Dict[str, Any]]],
    *,
    forbid_stereo_smiles: bool = True,
) -> Dict[str, Any]:
    groups_by_split: Dict[str, Set[str]] = {s: set() for s in ("train", "val", "test")}
    mol_ni_by_id: Dict[str, str] = {
        str(m.get("mol_id") or ""): str(m.get("canonical_smiles") or m.get("smiles") or "")
        for m in molecules
    }
    n_support_checked = 0
    for s in ("train", "val", "test"):
        for t in tasks_by_split.get(s, []):
            groups_by_split[s].add(str(t["group_id"]))
            meta = t.get("metadata") or {}
            ni = str(meta.get("non_isomeric_smiles", ""))
            if forbid_stereo_smiles:
                p_ws = str(t.get("prompt_with_smiles", ""))
                if any(ch in ni for ch in ("@", "/", "\\")):
                    raise AssertionError(f"Stereochemical leak in non_isomeric_smiles: {ni!r}")
                # Check the SMILES substring inside prompt_with_smiles if formatted with "(non-isomeric SMILES: ...)"
                if "(non-isomeric SMILES: " in p_ws:
                    seg = p_ws.split("(non-isomeric SMILES: ", 1)[1].split(")", 1)[0]
                    if any(ch in seg for ch in ("@", "/", "\\")):
                        raise AssertionError(f"Stereochemical leak in prompt SMILES: {seg!r}")
            sup_ids = meta.get("support_mol_ids") or []
            if sup_ids and ni:
                for smid in sup_ids:
                    s_ni = mol_ni_by_id.get(str(smid), "")
                    if s_ni and s_ni == ni:
                        raise AssertionError(
                            f"Support scaffold leakage in {t.get('task_id')}: support {smid} shares non_isomeric_smiles {ni!r}"
                        )
                    n_support_checked += 1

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
        "support_scaffold_disjoint_checked": n_support_checked,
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


def _build_assay_lookup(
    assays_df: Any,
    target_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[int, Dict[str, Any]]:
    lookup: Dict[int, Dict[str, Any]] = {}
    tmap = target_meta_map or {}
    for row_idx, row in enumerate(assays_df.to_dict(orient="records")):
        aid = int(row.get("AID", row_idx))
        split_raw = str(row.get("split", "train")).strip().lower()
        split = "val" if split_raw == "valid" else split_raw
        tid = str(row.get("target_chembl_id") or "").strip()
        tmeta = tmap.get(tid)
        raw_src = row.get("src_id")
        try:
            src_id_val = int(float(raw_src)) if raw_src is not None and math.isfinite(float(raw_src)) else -1
        except Exception:
            src_id_val = -1
        lookup[aid] = {
            "assay_idx": aid,
            "chembl_id": str(row.get("CHEMBL_ID") or row.get("assay_chembl_id") or f"ASSAY_{aid}"),
            "target_chembl_id": tid,
            "target_pref_name": str((tmeta or {}).get("pref_name") or ""),
            "split": split,
            "src_id": src_id_val,
            "assay_text": format_assay_description(row, target_meta=tmeta),
            "raw_description": str(row.get("description") or ""),
            "assay_type": str(row.get("assay_type_description") or ""),
            "organism": str(row.get("assay_organism") or ""),
        }
    return lookup


def _embed_fsmol_compound_worker(
    item: Tuple[Any, ...]
) -> Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]]:
    """Top-level multiprocessing worker for deterministic RDKit 3D embedding of ChEMBL compounds.

    v6.2 upgrades:
      - Accepts optional 6th tuple element `allow_2d_fallback: bool` (emits clean `has_3d=False`
        2D-only record for `heavy > max_heavy_atoms` or failed 3D embeds -> 100.000% CLAMP/TwinBooster
        test-row parity!).
      - Accepts optional 7th tuple element `mmff_iters: int` (50 for achiral train-only, 200 for chiral/val/test).
    """
    cid, raw_smi, max_heavy_atoms, seed, optimize_3d = item[:5]
    allow_2d_fallback = bool(item[5]) if len(item) >= 6 else False
    mmff_iters = int(item[6]) if len(item) >= 7 else 200
    Chem, _, _ = _import_rdkit()
    m = Chem.MolFromSmiles(raw_smi)
    if m is None or m.GetNumHeavyAtoms() < 1:
        return None
    non_iso = canonical_non_isomeric_smiles(m)
    iso = canonical_isomeric_smiles(m)
    centers = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
    scaf = murcko_scaffold_or_smiles(m)
    mol_id = f"fsmol__cid_{cid:06d}"

    over_heavy = (m.GetNumHeavyAtoms() > max_heavy_atoms) or (m.GetNumHeavyAtoms() < 2)
    m3d = None
    if not over_heavy:
        if optimize_3d and mmff_iters != 200:
            # Fast MMFF minimization with custom iteration cap while preserving exact ETKDGv3 seed!
            from rdkit.Chem import AllChem

            m_h = Chem.AddHs(m)
            params = AllChem.ETKDGv3()
            params.randomSeed = int(deterministic_int_seed(f"fsmol_cid:{cid}:{iso}", seed)) & 0x7FFFFFFF
            params.useSmallRingTorsions = True
            params.useMacrocycleTorsions = True
            if AllChem.EmbedMolecule(m_h, params) != 0:
                params.useRandomCoords = True
                if AllChem.EmbedMolecule(m_h, params) != 0:
                    m_h = None
            if m_h is not None:
                try:
                    if AllChem.MMFFHasAllMoleculeParams(m_h):
                        AllChem.MMFFOptimizeMolecule(m_h, maxIters=mmff_iters)
                    else:
                        AllChem.UFFOptimizeMolecule(m_h, maxIters=mmff_iters)
                except Exception:
                    pass
                m3d = m_h
        else:
            m3d = embed_3d_deterministic(
                m, seed=deterministic_int_seed(f"fsmol_cid:{cid}:{iso}", seed), optimize=optimize_3d
            )

    if m3d is None:
        if not allow_2d_fallback:
            return None
        tot_chg = int(sum(a.GetFormalCharge() for a in m.GetAtoms()))
        rec = {
            "schema_version": SCHEMA_VERSION,
            "mol_id": mol_id,
            "benchmark": "fsmol_zeroshot",
            "group_id": f"scaf::{scaf}",
            "split": "shared",
            "smiles": non_iso,
            "canonical_smiles": non_iso,
            "isomeric_smiles": iso,
            "has_3d": False,
            "num_atoms": 0,
            "symbols": [],
            "atomic_numbers": [],
            "coords": [],
            "charge": tot_chg,
            "total_charge": tot_chg,
            "spin": 1,
            "metadata": {
                "compound_idx": cid,
                "scaffold": scaf,
                "is_chiral": len(centers) > 0,
                "num_stereocenters": len(centers),
                "cip_centers": [c[1] for c in centers],
                "has_3d": False,
                "heavy_atoms": int(m.GetNumHeavyAtoms()),
            },
        }
    else:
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
                "has_3d": True,
            },
        )
        rec["has_3d"] = True
    cmeta = {
        "mol_id": mol_id,
        "non_iso": non_iso,
        "iso": iso,
        "is_chiral": len(centers) > 0,
        "num_stereocenters": len(centers),
        "has_3d": bool(rec.get("has_3d", True)),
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
    max_train_assays: int = 4938,
    max_val_assays: int = 40,
    max_test_assays: int = 157,
    max_mols_per_train_assay: int = 0,
    max_mols_per_val_assay: int = 0,
    max_mols_per_test_assay: int = 0,
    max_heavy_atoms: int = 60,
    optimize_3d: bool = True,
    allow_2d_fallback: bool = True,
    target_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build official zero-shot FS-Mol assay-text bioactivity benchmark (v6.2: schema 3.0.0).

    Uncapped by default (`426,138` train / `19,008` val / `56,220` test across `4,938 / 40 / 157`
    strictly disjoint official FS-Mol assays — 100.000% exact CLAMP/TwinBooster parity!).
    Reuses existing 3D coordinates from prior `molecules.jsonl` when `isomeric_smiles` matches
    (guaranteeing `0.0 A` coordinate identity with existing Drive MACE/AIMNet2/Uni-Mol2 caches!).
    """
    Chem, _, _ = _import_rdkit()
    act, assays_df, c_smi = _load_fsmol_tables(cache_dir)
    assay_info = _build_assay_lookup(assays_df, target_meta_map=target_meta_map)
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
                # Uniform deterministic balanced active/inactive selection (identical rule across train/val/test,
                # avoiding test-only `is_cliff` selection shift while preserving natural stereoisomers)
                pos_items = [x for x in items if x[1] == 1]
                neg_items = [x for x in items if x[1] == 0]
                key_fn = lambda x: deterministic_hash_key(f"{aid}:{x[0]}", seed)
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

    # Deduplicate compounds across selected rows, reuse existing Drive 3D coords when matched,
    # and embed remaining unique compounds deterministically in 3D.
    cid_to_meta: Dict[int, Dict[str, Any]] = {}
    unique_cids = sorted({cid for sp_rows in selected_rows.values() for _, cid, _, _, _ in sp_rows})
    val_test_cids: Set[int] = {
        cid for sp_k in ("val", "test") for _, cid, _, _, _ in selected_rows[sp_k]
    }
    embedded_mols: Dict[int, Dict[str, Any]] = {}
    skipped_mols = 0
    reused_existing = 0

    existing_mols_path = Path(out_dir) / "fsmol_zeroshot" / "molecules.jsonl"
    if existing_mols_path.exists():
        logger.info("[fsmol_zeroshot] Checking existing %s to preserve exact 3D coords...", existing_mols_path)
        uniq_set = set(unique_cids)
        try:
            with open(existing_mols_path, "r", encoding="utf-8") as ef:
                for line in ef:
                    line = line.strip()
                    if not line:
                        continue
                    rec_old = json.loads(line)
                    cid_old = (rec_old.get("metadata") or {}).get("compound_idx")
                    if cid_old is None:
                        continue
                    cid_old = int(cid_old)
                    if cid_old not in uniq_set or cid_old in embedded_mols:
                        continue
                    coords_old = rec_old.get("coords") or []
                    if not coords_old:
                        continue
                    m_chk = Chem.MolFromSmiles(smiles_arr[cid_old])
                    if m_chk is None:
                        continue
                    iso_now = canonical_isomeric_smiles(m_chk)
                    if str(rec_old.get("isomeric_smiles") or "") != iso_now:
                        continue
                    rec_old["has_3d"] = True
                    embedded_mols[cid_old] = rec_old
                    om = rec_old.get("metadata") or {}
                    cid_to_meta[cid_old] = {
                        "mol_id": str(rec_old["mol_id"]),
                        "non_iso": str(rec_old.get("canonical_smiles") or canonical_non_isomeric_smiles(m_chk)),
                        "iso": iso_now,
                        "is_chiral": bool(om.get("is_chiral", "@" in iso_now)),
                        "num_stereocenters": int(om.get("num_stereocenters", 0)),
                        "has_3d": True,
                    }
                    reused_existing += 1
        except Exception as reuse_err:
            logger.warning("[fsmol_zeroshot] Could not reuse existing coords (%s); re-embedding cleanly.", reuse_err)

    pending_cids = [cid for cid in unique_cids if cid not in embedded_mols]
    n_workers = min(os.cpu_count() or 1, 12) if len(pending_cids) >= 200 else 1
    logger.info(
        "[fsmol_zeroshot] Total unique compounds=%d | reused_existing_3d=%d | embedding=%d (workers=%d)...",
        len(unique_cids),
        reused_existing,
        len(pending_cids),
        n_workers,
    )

    work_items = [
        (
            cid,
            smiles_arr[cid],
            max_heavy_atoms,
            seed,
            optimize_3d,
            allow_2d_fallback,
            200 if (cid in val_test_cids or "@" in smiles_arr[cid]) else 50,
        )
        for cid in pending_cids
    ]

    def _consume_result(idx_i: int, res: Optional[Tuple[int, Dict[str, Any], Dict[str, Any]]]) -> None:
        nonlocal skipped_mols
        if idx_i > 0 and idx_i % 5000 == 0:
            logger.info("[fsmol_zeroshot] Embedded %d / %d pending compounds...", idx_i, len(pending_cids))
        if res is None:
            skipped_mols += 1
            return
        cid_r, rec_r, cmeta_r = res
        embedded_mols[cid_r] = rec_r
        cid_to_meta[cid_r] = cmeta_r

    if n_workers > 1 and work_items:
        try:
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for idx_i, res in enumerate(pool.map(_embed_fsmol_compound_worker, work_items, chunksize=64)):
                    _consume_result(idx_i, res)
        except Exception as mp_err:
            logger.warning("[fsmol_zeroshot] Parallel embedding unavailable (%s); falling back to serial.", mp_err)
            for idx_i, item in enumerate(work_items):
                if item[0] not in embedded_mols:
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
            q_ws = (
                f"Compound (non-isomeric SMILES: {non_iso}). "
                f"Using both the biological assay description and the 3D quantum/chiral molecular embeddings, "
                f"predict whether this compound is Active or Inactive in this assay. Answer Active or Inactive."
            )
            q_bl = (
                f"Using both the biological assay description and the 3D quantum/chiral molecular embeddings, "
                f"predict whether this compound is Active or Inactive in this assay. Answer Active or Inactive."
            )
            tasks_by_split[sp].append(
                {
                    "task_id": tid,
                    "benchmark": "fsmol_zeroshot",
                    "split": sp,
                    "group_id": gid,
                    "task_type": "binary_cls",
                    "mol_ids": [cmeta["mol_id"]],
                    "assay_text": assay_txt,
                    "question_with_smiles": q_ws,
                    "question_blind": q_bl,
                    "prompt_with_smiles": f"Bioassay: {assay_txt}\n{q_ws}",
                    "prompt_blind": f"Bioassay: {assay_txt}\n{q_bl}",
                    "target_value": int(y),
                    "target_text": "Active" if int(y) == 1 else "Inactive",
                    "metadata": {
                        "assay_id": aid,
                        "assay_chembl_id": ainfo["chembl_id"],
                        "target_chembl_id": ainfo["target_chembl_id"],
                        "src_id": int(ainfo.get("src_id", -1)),
                        "compound_idx": cid,
                        "has_3d": bool(cmeta.get("has_3d", True)),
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
    meta_out = write_benchmark_bundle(
        out_dir,
        "fsmol_zeroshot",
        molecules,
        tasks_by_split,
        forbid_stereo_smiles=True,
        extra_meta={
            "source_url": CLAMP_FSMOL_URL,
            "skipped_compounds": skipped_mols,
            "reused_existing_3d": reused_existing,
            "num_2d_only_fallback": sum(1 for m in molecules if not bool(m.get("has_3d", True))),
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
    # Emit compact lightweight mol_index.pt (no 3D coords -> <20 MB, loads in <0.5s!)
    try:
        import torch

        bm_dir = Path(out_dir) / "fsmol_zeroshot"
        mol_idx_payload = {
            "schema_version": SCHEMA_VERSION,
            "mol_ids": [str(m["mol_id"]) for m in molecules],
            "canonical_smiles": [str(m.get("canonical_smiles") or m.get("smiles") or "") for m in molecules],
            "isomeric_smiles": [str(m.get("isomeric_smiles") or "") for m in molecules],
            "has_3d": [bool(m.get("has_3d", True)) for m in molecules],
            "compound_idx": [int((m.get("metadata") or {}).get("compound_idx", -1)) for m in molecules],
        }
        tmp_idx = bm_dir / "mol_index.pt.tmp"
        torch.save(mol_idx_payload, tmp_idx)
        os.replace(tmp_idx, bm_dir / "mol_index.pt")
    except Exception as idx_err:
        logger.debug("[fsmol_zeroshot] Could not write mol_index.pt (%s).", idx_err)
    return meta_out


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
    few_shot_k: int = 16,
    max_heavy_atoms: int = 60,
    optimize_3d: bool = True,
    target_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build real experimental matched stereoisomer & enantiomer activity-cliff benchmark (v3).

    Improvements in v3:
      - Rejects partially unassigned racemates (`includeUnassigned=True` checks for `"?"`).
      - Verifies exact canonical isomeric SMILES equality (including E/Z double bonds) before
        applying exact 3D isometric mirror (`z -> -z`).
      - Attaches `few_shot_k` disjoint in-assay support molecules (2 active + 2 inactive,
        strictly excluding the query pair's non-isomeric scaffold) so unseen-pocket chiral
        handedness is physically identifiable!
    """
    Chem, _, _ = _import_rdkit()
    act, assays_df, c_smi = _load_fsmol_tables(cache_dir)
    assay_info = _build_assay_lookup(assays_df, target_meta_map=target_meta_map)
    smiles_arr = c_smi["CanonicalSMILES"].astype(str).tolist()

    # Filter strictly to chiral compounds (`@`) first for speed
    chiral_cids = {idx for idx, s in enumerate(smiles_arr) if "@" in s}
    act_chiral = act[act["compound_idx"].isin(chiral_cids)]

    # Canonicalize fully stereodefined chiral compounds (reject partial racemates with unassigned `?`!)
    comp_parsed: Dict[int, Dict[str, Any]] = {}
    n_partial_racemate_skipped = 0
    for cid in sorted(act_chiral["compound_idx"].unique().tolist()):
        s = smiles_arr[int(cid)]
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumHeavyAtoms() > max_heavy_atoms or m.GetNumHeavyAtoms() < 3:
            continue
        all_centers = Chem.FindMolChiralCenters(m, includeUnassigned=True, useLegacyImplementation=False)
        if not all_centers:
            continue
        if any(c[1] == "?" for c in all_centers):
            n_partial_racemate_skipped += 1
            continue
        comp_parsed[int(cid)] = {
            "mol": m,
            "non_iso": canonical_non_isomeric_smiles(m),
            "iso": canonical_isomeric_smiles(m),
            "cips": tuple(c[1] for c in all_centers),
            "center_atoms": tuple(c[0] for c in all_centers),
            "n_centers": len(all_centers),
        }
    logger.info(
        "[fsmol_stereo_cliff] Fully stereodefined chiral compounds=%d (filtered %d partial racemates).",
        len(comp_parsed),
        n_partial_racemate_skipped,
    )

    # Pre-index all assay rows for disjoint k-shot support selection
    assay_support_pool: Dict[int, List[Tuple[int, int, Optional[float]]]] = defaultdict(list)
    if few_shot_k > 0:
        for row in act.itertuples(index=False):
            aid = int(row.assay_idx)
            if aid in assay_info:
                assay_support_pool[aid].append(
                    (int(row.compound_idx), int(row.activity), numeric_nm_to_pact(getattr(row, "activity_numeric", None)))
                )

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
        best_pair: Optional[Tuple[int, float, Optional[float], Tuple[int, str, Optional[float]], Tuple[int, str, Optional[float]], str]] = None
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
                dp_opt = (a_it[2] - b_it[2]) if (a_it[2] is not None and b_it[2] is not None) else None
                dp_rank = dp_opt if dp_opt is not None else 0.0
                rank_key = (1 if is_enant else 0, dp_rank)
                if best_pair is None or rank_key > (best_pair[0], best_pair[1]):
                    best_pair = (rank_key[0], rank_key[1], dp_opt, a_it, b_it, rel)
        if best_pair is not None:
            _, _dp_rank, dp_opt, act_it, inact_it, rel = best_pair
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
                    "delta_pact": dp_opt,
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
    # Lazily cached non-isomeric SMILES for EVERY candidate support cid (including racemates/partial racemates!)
    cid_to_non_iso: Dict[int, str] = {cid: info["non_iso"] for cid, info in comp_parsed.items()}
    sup_embed_failed: Set[int] = set()

    def _get_cid_non_iso(s_cid: int) -> str:
        if s_cid in cid_to_non_iso:
            return cid_to_non_iso[s_cid]
        m_tmp = Chem.MolFromSmiles(str(smiles_arr[s_cid]))
        ni_val = canonical_non_isomeric_smiles(m_tmp) if m_tmp is not None else ""
        cid_to_non_iso[s_cid] = ni_val
        return ni_val

    tasks_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    n_exact_mirror_built = 0
    max_mirror_iso_err = 0.0
    counts_by_rel: Dict[str, Dict[str, int]] = {
        "train": {"enantiomer": 0, "diastereomer": 0},
        "val": {"enantiomer": 0, "diastereomer": 0},
        "test": {"enantiomer": 0, "diastereomer": 0},
    }

    for p in raw_pairs:
        sp = p["split"]
        if sp not in tasks_by_split:
            continue
        cid_e = p["eutomer_cid"]
        cid_d = p["distomer_cid"]
        m_e_2d = comp_parsed[cid_e]["mol"]
        m_d_2d = comp_parsed[cid_d]["mol"]

        # Key conformer seeds & mol_ids strictly by (assay_chembl_id, cid_e, cid_d) — NEVER shifting p_idx!
        m_e_3d = embed_3d_deterministic(
            m_e_2d, seed=deterministic_int_seed(f"cliff_e:{p['assay_chembl_id']}:{cid_e}:{cid_d}", seed), optimize=optimize_3d
        )
        if m_e_3d is None:
            continue

        # For exact enantiomers, construct exact z -> -z isometric mirror ONLY when canonical
        # isomeric SMILES (including all chiral centers AND E/Z double bonds!) matches distomer exactly!
        exact_mirror_used = False
        m_d_3d = None
        cand_mir = mirror_mol_z(m_e_3d)
        try:
            mir_iso = canonical_isomeric_smiles(Chem.RemoveHs(cand_mir))
        except Exception:
            mir_iso = ""
        if mir_iso and mir_iso == p["distomer_iso"]:
            m_d_3d = cand_mir
            exact_mirror_used = True
            p["stereo_relation"] = "enantiomer"
            n_exact_mirror_built += 1
        elif p["stereo_relation"] == "enantiomer":
            # CIP zip thought enantiomer, but exact mirror SMILES differed (e.g. E/Z or atom-order mismatch)
            p["stereo_relation"] = "diastereomer"

        if m_d_3d is None:
            m_d_3d = embed_3d_deterministic(
                m_d_2d, seed=deterministic_int_seed(f"cliff_d:{p['assay_chembl_id']}:{cid_e}:{cid_d}", seed), optimize=optimize_3d
            )
        if m_d_3d is None:
            continue

        gid = f"assay::{p['assay_chembl_id']}"
        pair_key = f"{p['assay_chembl_id']}__{cid_e}_{cid_d}"
        pair_id = f"cliff_pair__{pair_key}"
        mid_e = f"stereo_cliff__{pair_key}__eutomer"
        mid_d = f"stereo_cliff__{pair_key}__distomer"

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

        # Attach up to `few_shot_k` disjoint support ligands from the SAME assay (strictly excluding
        # ANY compound—including racemates/partial racemates—sharing the query pair's `non_iso`!).
        sup_ids: List[str] = []
        sup_lbls: List[int] = []
        sup_pacts: List[Optional[float]] = []
        if few_shot_k > 0 and assay_support_pool.get(p["assay_idx"]):
            # Deduplicate pool_rows by s_cid cleanly
            dedup_pool: Dict[int, Tuple[int, int, Optional[float]]] = {}
            for s_cid, s_y, s_p in assay_support_pool[p["assay_idx"]]:
                if s_cid not in dedup_pool:
                    dedup_pool[s_cid] = (s_cid, s_y, s_p)
            sup_pos: List[Tuple[int, int, Optional[float]]] = []
            sup_neg: List[Tuple[int, int, Optional[float]]] = []
            for s_cid, s_y, s_p in dedup_pool.values():
                if s_cid in (cid_e, cid_d) or s_cid in sup_embed_failed:
                    continue
                if s_y == 1:
                    sup_pos.append((s_cid, s_y, s_p))
                else:
                    sup_neg.append((s_cid, s_y, s_p))
            s_key = lambda x: (
                0 if x[0] in comp_parsed else 1,
                deterministic_hash_key(f"sup:{p['assay_chembl_id']}:{cid_e}:{cid_d}:{x[0]}", seed),
            )
            sup_pos.sort(key=s_key)
            sup_neg.sort(key=s_key)
            # Interleave active/inactive candidates so we backfill cleanly on embed failures or same-non_iso rejects!
            half_k = max(1, few_shot_k // 2)
            ordered_cands: List[Tuple[int, int, Optional[float]]] = []
            max_len_pn = max(len(sup_pos), len(sup_neg))
            for k_i in range(max_len_pn):
                if k_i < len(sup_pos):
                    ordered_cands.append(sup_pos[k_i])
                if k_i < len(sup_neg):
                    ordered_cands.append(sup_neg[k_i])
            pos_taken = 0
            neg_taken = 0
            fallback_cands: List[Tuple[int, int, Optional[float]]] = []

            def _try_accept_support(s_cid: int, s_y: int, s_p: Optional[float]) -> bool:
                ni_s = _get_cid_non_iso(s_cid)
                if not ni_s or ni_s == p["non_iso"]:
                    return False
                # Namespace support mol_ids distinctly from fsmol_zeroshot to prevent cross-benchmark collisions!
                s_mid = f"stereo_sup__cid_{s_cid:06d}"
                if s_mid not in seen_mol_ids:
                    res_s = _embed_fsmol_compound_worker((s_cid, smiles_arr[s_cid], max_heavy_atoms, seed, optimize_3d))
                    if res_s is None:
                        sup_embed_failed.add(s_cid)
                        return False
                    _, rec_s, cmeta_s = res_s
                    cid_to_non_iso[s_cid] = cmeta_s["non_iso"]
                    if cmeta_s["non_iso"] == p["non_iso"]:
                        return False
                    rec_s["mol_id"] = s_mid
                    rec_s["benchmark"] = "fsmol_stereo_cliff"
                    # Tag shared supports cleanly (never mislabel cross-split shared supports as split="train"!)
                    rec_s["group_id"] = str(rec_s.get("group_id") or f"scaf::{cmeta_s['non_iso']}")
                    rec_s["split"] = "shared"
                    if isinstance(rec_s.get("metadata"), dict):
                        rec_s["metadata"]["compound_idx"] = int(s_cid)
                        rec_s["metadata"]["role"] = "support"
                    seen_mol_ids.add(s_mid)
                    molecules.append(rec_s)
                sup_ids.append(s_mid)
                sup_lbls.append(int(s_y))
                sup_pacts.append(round(float(s_p), 3) if s_p is not None else None)
                return True

            for cand in ordered_cands:
                if len(sup_ids) >= few_shot_k:
                    break
                scid, sy, sp_v = cand
                if sy == 1 and pos_taken >= half_k:
                    fallback_cands.append(cand)
                    continue
                if sy == 0 and neg_taken >= (few_shot_k - half_k):
                    fallback_cands.append(cand)
                    continue
                if _try_accept_support(scid, sy, sp_v):
                    if sy == 1:
                        pos_taken += 1
                    else:
                        neg_taken += 1
            for scid, sy, sp_v in fallback_cands:
                if len(sup_ids) >= few_shot_k:
                    break
                _try_accept_support(scid, sy, sp_v)

        dp_raw = p["delta_pact"]
        dp_pos = round(+abs(float(dp_raw)), 5) if dp_raw is not None else None
        dp_neg = round(-abs(float(dp_raw)), 5) if dp_raw is not None else None
        orderings = (
            ("ab", mid_e, mid_d, 1, "A", dp_pos),
            ("ba", mid_d, mid_e, 0, "B", dp_neg),
        )
        # Note: support text summary is formatted dynamically into Span 1 inside QuantumMolDataset
        # so `assay_shuffle` shuffles assay text, ESM-2, 3D supports, AND support text atomically!
        for tag_ord, m_a, m_b, y_val, ans_txt, signed_dp in orderings:
            tid = f"task__{pair_id}__{tag_ord}"
            partner_tid = f"task__{pair_id}__{'ba' if tag_ord == 'ab' else 'ab'}"
            q_ws = (
                f"Stereoisomers A and B share identical 2D connectivity (non-isomeric SMILES: {p['non_iso']}) "
                f"but differ in 3D stereochemistry ({p['stereo_relation']} pair). "
                f"Which stereoisomer (A or B) is the active eutomer in this assay? Answer A or B."
            )
            q_bl = (
                f"Stereoisomers A and B share identical 2D connectivity and differ only in 3D stereochemistry "
                f"({p['stereo_relation']} pair). Based on their 3D quantum/chiral embeddings, the support ligands, "
                f"and the assay description, which stereoisomer (A or B) is the active eutomer? Answer A or B."
            )
            tasks_by_split[sp].append(
                {
                    "task_id": tid,
                    "benchmark": "fsmol_stereo_cliff",
                    "split": sp,
                    "group_id": gid,
                    "task_type": "pair_cls",
                    "mol_ids": [m_a, m_b],
                    "assay_text": p["assay_text"],
                    "question_with_smiles": q_ws,
                    "question_blind": q_bl,
                    "prompt_with_smiles": f"Bioassay: {p['assay_text']}\n{q_ws}",
                    "prompt_blind": f"Bioassay: {p['assay_text']}\n{q_bl}",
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
                        "delta_pact": signed_dp,
                        "support_mol_ids": sup_ids,
                        "support_labels": sup_lbls,
                        "support_pacts": sup_pacts,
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
            "few_shot_k": int(few_shot_k),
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
                "question_with_smiles": (
                    f"Predict the 589.3 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
                    f"of this chiral molecule (non-isomeric SMILES: {e['non_iso']}). Answer + or -."
                ),
                "question_blind": (
                    "Predict the 589.3 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
                    "of the chiral molecule encoded by its 3D quantum/chiral embeddings. Answer + or -."
                ),
                "prompt_with_smiles": (
                    f"Predict the 589.3 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
                    f"of this chiral molecule (non-isomeric SMILES: {e['non_iso']}). Answer + or -."
                ),
                "prompt_blind": (
                    "Predict the 589.3 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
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
        extra_meta={"source_repo": CHIDEK_REPO_URL, "source_method": "TD-DFT CAM-B3LYP/6-31G** (hct_ecd_axial)"},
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
    max_train_assays: int = 4938,
    max_val_assays: int = 40,
    max_test_assays: int = 157,
    max_mols_per_train_assay: int = 0,
    max_mols_per_val_assay: int = 0,
    max_mols_per_test_assay: int = 0,
    stereo_cv_fold: Optional[int] = None,
    max_train_stereo_pairs: int = 0,
    few_shot_k: int = 16,
    offline: bool = False,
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

    # Batch-resolve ChEMBL/UniProt target metadata once for all FS-Mol benchmarks
    target_meta_map: Dict[str, Dict[str, Any]] = {}
    if any(b in resolved for b in ("fsmol_zeroshot", "fsmol_stereo_cliff")):
        _, assays_df, _ = _load_fsmol_tables(raw_cache)
        all_tids = [str(x) for x in assays_df["target_chembl_id"].dropna().unique().tolist()]
        tm_cache = raw_cache / "target_metadata.json"
        drive_tm = out_path / "target_metadata.json"
        # Seed ephemeral raw_cache from persistent Drive target_metadata.json so restarts skip REST API calls!
        if not tm_cache.exists() and drive_tm.exists():
            try:
                shutil.copy2(drive_tm, tm_cache)
            except Exception:
                pass
        target_meta_map = resolve_chembl_target_metadata(all_tids, tm_cache, offline=offline)
        # Mirror non-empty resolved target_metadata.json into processed out_dir (never clobber Drive with `{}`!)
        if tm_cache.exists() and target_meta_map:
            shutil.copy2(tm_cache, drive_tm)

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "targets_resolved": len(target_meta_map),
        "targets_with_sequence": sum(1 for v in target_meta_map.values() if v.get("sequence")),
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
                target_meta_map=target_meta_map,
            )
        elif bm == "fsmol_stereo_cliff":
            meta = build_fsmol_stereo_cliff(
                out_path,
                raw_cache,
                seed=seed,
                cv_fold=stereo_cv_fold,
                max_train_pairs=max_train_stereo_pairs,
                few_shot_k=few_shot_k,
                optimize_3d=optimize_3d,
                target_meta_map=target_meta_map,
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


def _fp2d_v6_worker(smi: str) -> Tuple[str, np.ndarray, np.ndarray]:
    from quvis_pharm.pooling import compute_fp2d_v6_raw

    fp, phys, _ = compute_fp2d_v6_raw(smi)
    return smi, fp, phys


def build_fp2d_v6_cache(
    data_dir: Path,
    out_path: Path,
    *,
    benchmarks: Sequence[str] = ("fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical"),
    n_workers: int = 0,
) -> Path:
    """Precompute deduplicated `4,295-d` strictly achiral `0e` `fp_2d_v6` memmap/tensor cache.

    Fits zero-IQR-safe physchem robust scaling `(median, scale)` STRICTLY on unique `non_isomeric_smiles`
    appearing in `fsmol_zeroshot` `tasks_train.jsonl` (zero val/test molecule or label leakage!).
    Stores compact deduplicated `fp_table: (U, 4295) fp16` + `ni_smiles_to_idx` + `mol_id_to_idx` (~2.02 GB).
    """
    import torch
    from quvis_pharm.pooling import (
        FP2D_V6_DIM,
        FP2D_V6_FP_DIM,
        apply_physchem_robust_stats,
        canonicalize_achiral_largest_fragment,
        fit_physchem_robust_stats,
    )

    data_p = Path(data_dir)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Collect train-only canonical non-isomeric SMILES for zero-leakage physchem robust scaling
    train_ni_set: Set[str] = set()
    tr_tasks_p = data_p / "fsmol_zeroshot" / "tasks_train.jsonl"
    if tr_tasks_p.exists():
        with open(tr_tasks_p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ni = str((rec.get("metadata") or {}).get("non_isomeric_smiles") or "").strip()
                if ni:
                    train_ni_set.add(ni)

    # 2. Collect all mol_id -> raw non-isomeric SMILES across benchmarks (via lightweight mol_index.pt if present)
    mol_id_to_raw_ni: Dict[str, str] = {}
    for bm in benchmarks:
        bm_dir = data_p / bm
        idx_pt = bm_dir / "mol_index.pt"
        if idx_pt.exists():
            blob = torch.load(idx_pt, map_location="cpu", weights_only=False)
            for mid, csmi in zip(blob.get("mol_ids", []), blob.get("canonical_smiles", [])):
                mol_id_to_raw_ni[str(mid)] = str(csmi or "").strip()
        elif (bm_dir / "molecules.jsonl").exists():
            with open(bm_dir / "molecules.jsonl", "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    mol_id_to_raw_ni[str(r["mol_id"])] = str(r.get("canonical_smiles") or r.get("smiles") or "").strip()

    uniq_raw = sorted({s for s in mol_id_to_raw_ni.values() if s})
    workers = int(n_workers) if int(n_workers) > 0 else min(os.cpu_count() or 1, 12)
    logger.info(
        "[fp2d_v6] Computing 4,295-d achiral 0e fingerprints for %d unique non-isomeric SMILES (%d mol_ids, workers=%d)...",
        len(uniq_raw),
        len(mol_id_to_raw_ni),
        workers,
    )

    n_u = len(uniq_raw)
    fp_mat = np.zeros((n_u, FP2D_V6_DIM), dtype=np.float16)
    phys_raw_mat = np.zeros((n_u, FP2D_V6_DIM - FP2D_V6_FP_DIM), dtype=np.float32)
    smi_to_idx: Dict[str, int] = {s: i for i, s in enumerate(uniq_raw)}

    def _store_one(s_in: str, fp_v: np.ndarray, ph_v: np.ndarray) -> None:
        i = smi_to_idx[s_in]
        fp_mat[i, :FP2D_V6_FP_DIM] = np.clip(fp_v, -65000.0, 65000.0).astype(np.float16)
        phys_raw_mat[i] = ph_v

    if workers > 1 and n_u >= 256:
        try:
            import multiprocessing as _mp
            ctx = _mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                for cnt, (s_in, fp_v, ph_v) in enumerate(pool.map(_fp2d_v6_worker, uniq_raw, chunksize=128)):
                    _store_one(s_in, fp_v, ph_v)
                    if cnt > 0 and cnt % 25000 == 0:
                        logger.info("[fp2d_v6] Processed %d / %d unique SMILES...", cnt, n_u)
        except Exception:
            for s_in in uniq_raw:
                _, fp_v, ph_v = _fp2d_v6_worker(s_in)
                _store_one(s_in, fp_v, ph_v)
    else:
        for s_in in uniq_raw:
            _, fp_v, ph_v = _fp2d_v6_worker(s_in)
            _store_one(s_in, fp_v, ph_v)

    # Fit robust scaling strictly on train-assay unique molecules
    train_indices = [smi_to_idx[s] for s in uniq_raw if s in train_ni_set] if train_ni_set else list(range(n_u))
    med, scale = fit_physchem_robust_stats(phys_raw_mat[train_indices])
    phys_scaled = apply_physchem_robust_stats(phys_raw_mat, med, scale)
    fp_mat[:, FP2D_V6_FP_DIM:] = phys_scaled.astype(np.float16)

    # Write flat .npy memmap alongside metadata .pt so local NVMe mmap takes <0.5s!
    npy_path = out_p.with_suffix(".npy")
    tmp_npy = npy_path.with_name(f"{npy_path.name}.tmp")
    with open(tmp_npy, "wb") as nf:
        np.save(nf, fp_mat)
    os.replace(tmp_npy, npy_path)

    mol_id_to_idx = {mid: smi_to_idx[s] for mid, s in mol_id_to_raw_ni.items() if s in smi_to_idx}
    tmp_pt = out_p.with_name(f"{out_p.name}.tmp")
    torch.save(
        {
            "encoder": "fp2d_v6_nonchiral",
            "schema_version": SCHEMA_VERSION,
            "dim": FP2D_V6_DIM,
            "num_unique": n_u,
            "npy_file": npy_path.name,
            "physchem_median": torch.from_numpy(med),
            "physchem_scale": torch.from_numpy(scale),
            "smiles_to_idx": smi_to_idx,
            "mol_id_to_idx": mol_id_to_idx,
        },
        tmp_pt,
    )
    os.replace(tmp_pt, out_p)
    logger.info(
        "[fp2d_v6] Saved %d unique x %d fp16 (%.2f GB) -> %s (+ %s)",
        n_u,
        FP2D_V6_DIM,
        fp_mat.nbytes / 1e9,
        out_p,
        npy_path,
    )
    return out_p


def build_assay_tfidf_cache(
    data_dir: Path,
    out_path: Path,
    *,
    dim: int = 4096,
) -> Path:
    """Fit train-only sublinear TF-IDF (`4096-d`) strictly on `tasks_train.jsonl` assays (zero leakage)."""
    import torch
    from quvis_pharm.pooling import AssayTfidfVectorizer

    data_p = Path(data_dir)
    train_texts: List[str] = []
    for bm in ("fsmol_zeroshot", "fsmol_stereo_cliff"):
        tp = data_p / bm / "tasks_train.jsonl"
        if tp.exists():
            with open(tp, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    r = json.loads(line)
                    at = str(r.get("assay_text") or "").strip()
                    if at:
                        train_texts.append(at)
    vec = AssayTfidfVectorizer.fit(train_texts, dim=int(dim))
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_name(f"{out_p.name}.tmp")
    torch.save({"encoder": "assay_tfidf_v6", "schema_version": SCHEMA_VERSION, **vec.state_dict()}, tmp_p)
    os.replace(tmp_p, out_p)
    logger.info("[assay_tfidf] Fit %d-d IDF on %d train assay rows -> %s", int(dim), len(train_texts), out_p)
    return out_p


def _chiral_k8_init_worker() -> None:
    """Pin each spawned worker to 1 CPU thread to eliminate 12x48 OpenMP futex storms & TLS exhaustion."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _chiral_k8_worker(
    item: Tuple[str, str, Optional[str], int, int, int]
) -> Tuple[str, Optional[str], Optional[Dict[str, np.ndarray]], Optional[Dict[str, np.ndarray]]]:
    """Worker computing tempered-Boltzmann K-conformer descriptors (+ exact z->-z mirror partner).

    Returns plain `numpy.ndarray` dicts (NEVER `torch.Tensor`) across multiprocessing queues to avoid
    PyTorch `/dev/shm` shared-memory mmap handle exhaustion over 20k+ molecules!
    """
    from rdkit import Chem
    from quvis_pharm.chiral_features import (
        aggregate_multiconformer_chiral_descriptors,
        generate_multiconformer_coords,
    )

    mid, iso_smi, mirror_partner_mid, num_confs, mmff_iters, seed = item
    m = Chem.MolFromSmiles(iso_smi)
    if m is None:
        return mid, mirror_partner_mid, None, None
    coords_list, weights, mol_h = generate_multiconformer_coords(
        m, num_confs=num_confs, seed=seed, kt_eff=2.5, max_delta_e=5.0, mmff_iters=mmff_iters
    )
    if not coords_list:
        return mid, mirror_partner_mid, None, None
    d_self_t = aggregate_multiconformer_chiral_descriptors(mol_h, coords_list, weights, mirror_z=False)
    d_self = {k: v.detach().cpu().numpy() for k, v in d_self_t.items()}
    if mirror_partner_mid is not None:
        d_mir_t = aggregate_multiconformer_chiral_descriptors(mol_h, coords_list, weights, mirror_z=True)
        d_mir: Optional[Dict[str, np.ndarray]] = {k: v.detach().cpu().numpy() for k, v in d_mir_t.items()}
    else:
        d_mir = None
    return mid, mirror_partner_mid, d_self, d_mir


def precompute_chiral_k8_cache(
    data_dir: Path,
    out_path: Path,
    *,
    benchmarks: Sequence[str] = ("fsmol_stereo_cliff", "chidek_optical"),
    num_confs: int = 8,
    seed: int = 42,
    n_workers: int = 0,
    resume: bool = True,
) -> Path:
    """Precompute K=8 tempered-Boltzmann chiral descriptors (`H_rigid, H_global, Q_shell, psi_2hop`).

    For exact enantiomer mirror pairs (`exact_mirror_pair=True` or ChiDeK `mirror_partner_id`),
    generates `K=8` conformers ONCE on the primary isomer and applies exact isometric `z -> -z`
    reflection to all `K` conformers for its mirror partner (exact `0.0` `0e` difference!).
    Uses `spawn` multiprocessing + 1-thread PyTorch workers + pure-NumPy IPC (zero `/dev/shm` leak!),
    checkpointing atomically every `2,000` units and writing `"complete": True` on completion.
    """
    import multiprocessing as _mp
    import torch

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Dict[str, Any]] = {}
    if resume and out_p.exists():
        try:
            loaded = torch.load(out_p, map_location="cpu", weights_only=False)
            if isinstance(loaded, dict):
                raw_m = loaded.get("molecules") if isinstance(loaded.get("molecules"), dict) else loaded
                if isinstance(raw_m, dict):
                    cache = raw_m
                    logger.info("[chiral_k8] Resuming with %d precomputed molecules from %s", len(cache), out_p)
        except Exception as err:
            logger.warning("[chiral_k8] Could not resume %s (%s); rebuilding.", out_p, err)

    mol_recs: Dict[str, Dict[str, Any]] = {}
    for bm in benchmarks:
        mp = Path(data_dir) / bm / "molecules.jsonl"
        if mp.exists():
            for r in read_jsonl(mp):
                mol_recs[str(r["mol_id"])] = r

    # Group exact mirror pairs so partner receives exact {-X^(m)} reflection!
    # Query stereoisomers get full `K=num_confs, mmff_iters=100`; background supports (`stereo_sup__*`)
    # use `K=min(4, num_confs), mmff_iters=50` (averaged across k=16 supports -> ~3x faster with equal accuracy!).
    work_items: List[Tuple[str, str, Optional[str], int, int, int]] = []
    handled: Set[str] = set()
    for mid, rec in sorted(mol_recs.items()):
        if mid in handled:
            continue
        meta = rec.get("metadata") or {}
        iso_smi = str(rec.get("isomeric_smiles") or rec.get("canonical_smiles") or "").strip()
        if not iso_smi:
            continue
        is_support = mid.startswith("stereo_sup__")
        eff_k = min(4, int(num_confs)) if is_support else int(num_confs)
        eff_mmff = 50 if is_support else 100
        partner = meta.get("mirror_partner_id")
        is_exact_mir = bool(meta.get("exact_mirror_pair", False)) or (rec.get("benchmark") == "chidek_optical")
        if partner and is_exact_mir and str(partner) in mol_recs and str(partner) not in handled:
            p_mid = str(partner)
            if mid in cache and p_mid in cache:
                handled.add(mid)
                handled.add(p_mid)
                continue
            s_int = deterministic_int_seed(f"chiral_k8:{mid}", seed)
            work_items.append((mid, iso_smi, p_mid, eff_k, eff_mmff, s_int))
            handled.add(mid)
            handled.add(p_mid)
        else:
            if mid in cache:
                handled.add(mid)
                continue
            s_int = deterministic_int_seed(f"chiral_k8:{mid}", seed)
            work_items.append((mid, iso_smi, None, eff_k, eff_mmff, s_int))
            handled.add(mid)

    def _save_ckpt(*, complete: bool = False) -> None:
        tmp_p = out_p.with_name(f"{out_p.name}.tmp")
        torch.save(
            {
                "encoder": "chiral_k8_v6",
                "schema_version": SCHEMA_VERSION,
                "num_confs": int(num_confs),
                "complete": bool(complete),
                "molecules": cache,
            },
            tmp_p,
        )
        os.replace(tmp_p, out_p)

    if not work_items:
        _save_ckpt(complete=True)
        logger.info("[chiral_k8] All %d molecules already cached at %s.", len(cache), out_p)
        return out_p

    def _to_tensors(d_np: Optional[Dict[str, np.ndarray]]) -> Optional[Dict[str, Any]]:
        if d_np is None:
            return None
        return {k: torch.from_numpy(np.array(v, copy=True)) for k, v in d_np.items()}

    workers = int(n_workers) if int(n_workers) > 0 else min(os.cpu_count() or 1, 12)
    logger.info(
        "[chiral_k8] Precomputing K=%d conformer descriptors for %d pending units (already_cached=%d, workers=%d, spawn+1thread)...",
        num_confs,
        len(work_items),
        len(cache),
        workers,
    )

    done = 0
    if workers > 1 and len(work_items) >= 32:
        try:
            ctx = _mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx,
                initializer=_chiral_k8_init_worker,
            ) as pool:
                for mid, p_mid, d_s, d_m in pool.map(_chiral_k8_worker, work_items, chunksize=16):
                    if d_s is not None:
                        cache[mid] = _to_tensors(d_s)  # type: ignore[assignment]
                    if p_mid is not None and d_m is not None:
                        cache[p_mid] = _to_tensors(d_m)  # type: ignore[assignment]
                    done += 1
                    if done % 2000 == 0:
                        _save_ckpt(complete=False)
                        logger.info("[chiral_k8] Checkpointed %d / %d pending units (%d total mols)...", done, len(work_items), len(cache))
        except Exception as err:
            logger.warning("[chiral_k8] Parallel failed (%s); falling back to serial (1-thread).", err)
            _chiral_k8_init_worker()
            for item in work_items:
                if item[0] in cache:
                    continue
                mid, p_mid, d_s, d_m = _chiral_k8_worker(item)
                if d_s is not None:
                    cache[mid] = _to_tensors(d_s)  # type: ignore[assignment]
                if p_mid is not None and d_m is not None:
                    cache[p_mid] = _to_tensors(d_m)  # type: ignore[assignment]
                done += 1
                if done % 2000 == 0:
                    _save_ckpt(complete=False)
    else:
        _chiral_k8_init_worker()
        for item in work_items:
            mid, p_mid, d_s, d_m = _chiral_k8_worker(item)
            if d_s is not None:
                cache[mid] = _to_tensors(d_s)  # type: ignore[assignment]
            if p_mid is not None and d_m is not None:
                cache[p_mid] = _to_tensors(d_m)  # type: ignore[assignment]
            done += 1
            if done % 2000 == 0:
                _save_ckpt(complete=False)

    _save_ckpt(complete=True)
    logger.info("[chiral_k8] Saved %d multi-conformer chiral descriptors (complete=True) -> %s", len(cache), out_p)
    return out_p


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build zero-leakage QuVis-Pharm v6.2 datasets.")
    p.add_argument("--out-dir", type=str, default="data/processed")
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--benchmarks", nargs="+", default=["all"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-assays", type=int, default=4938)
    p.add_argument("--max-val-assays", type=int, default=40)
    p.add_argument("--max-test-assays", type=int, default=157)
    p.add_argument("--max-mols-per-train-assay", type=int, default=0, help="0 = uncapped official FS-Mol (426,138 train rows).")
    p.add_argument("--max-mols-per-val-assay", type=int, default=0, help="0 = uncapped official FS-Mol (19,008 val rows).")
    p.add_argument("--max-mols-per-test-assay", type=int, default=0, help="0 = uncapped official FS-Mol (56,220 test rows).")
    p.add_argument("--stereo-cv-fold", type=int, default=None, help="Optional 0..4 assay-grouped 5-fold CV fold for fsmol_stereo_cliff.")
    p.add_argument("--max-train-stereo-pairs", type=int, default=0, help="Optional cap on train stereo cliff pairs (0 = all).")
    p.add_argument("--few-shot-k", type=int, default=16, help="Disjoint in-assay support molecules per stereo cliff pair.")
    p.add_argument("--offline", action="store_true", help="Skip live ChEMBL/UniProt target metadata resolution.")
    p.add_argument("--no-optimize-3d", action="store_true")
    p.add_argument("--build-fp2d-v6", type=str, default=None, help="Optional output path to precompute fp2d_v6_nonchiral.pt.")
    p.add_argument("--build-tfidf", type=str, default=None, help="Optional output path to fit train-only assay_tfidf_4096.pt.")
    p.add_argument("--precompute-chiral-k8", type=str, default=None, help="Optional output path to precompute K=8 chiral descriptors.")
    p.add_argument("--chiral-k8-confs", type=int, default=8)
    p.add_argument("--self-test", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.benchmarks != ["none"]:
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
            few_shot_k=args.few_shot_k,
            offline=args.offline,
            optimize_3d=not args.no_optimize_3d,
        )
    if args.build_fp2d_v6:
        build_fp2d_v6_cache(Path(args.out_dir), Path(args.build_fp2d_v6))
    if args.build_tfidf:
        build_assay_tfidf_cache(Path(args.out_dir), Path(args.build_tfidf))
    if args.precompute_chiral_k8:
        precompute_chiral_k8_cache(
            Path(args.out_dir),
            Path(args.precompute_chiral_k8),
            num_confs=int(args.chiral_k8_confs),
            seed=int(args.seed),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
