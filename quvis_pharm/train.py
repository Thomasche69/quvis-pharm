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
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, Sampler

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
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=False)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".tmp")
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
    for enc in needed:
        if enc == "mace" and "mace" in low:
            return True
        if enc == "aimnet2" and ("aimnet" in low or "aim" in low):
            return True
        if enc == "pet_rho" and ("pet" in low or "rho" in low):
            return True
        if enc == "unimol2" and "unimol" in low:
            return True
    return False


class FeatureCacheStore:
    """In-memory store merging molecules.jsonl geometry with cached encoder `.pt` tensors."""

    def __init__(self) -> None:
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.raw_mol_meta: Dict[str, Dict[str, Any]] = {}

    def _ensure(self, mol_id: str) -> Dict[str, Any]:
        if mol_id not in self.entries:
            self.entries[mol_id] = {"mol_id": mol_id}
        return self.entries[mol_id]

    def load_molecules_jsonl(self, data_dir: Path, benchmarks: Sequence[str]) -> int:
        loaded = 0
        seen_paths: set[Path] = set()
        for raw_bm in benchmarks:
            for dname in dict.fromkeys((raw_bm, canonical_benchmark(raw_bm))):
                p = Path(data_dir) / dname / "molecules.jsonl"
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
                            e["z"] = torch.tensor(rec["atomic_numbers"], dtype=torch.long)
                            e["pos"] = torch.tensor(rec["coords"], dtype=torch.float32)
                            e["canonical_smiles"] = rec.get("canonical_smiles") or rec.get("smiles") or ""
                            e["smiles"] = rec.get("smiles") or e["canonical_smiles"]
                            self.raw_mol_meta[mid] = rec
                            loaded += 1
                    break
        return loaded

    def load_cache_dir(self, cache_dir: Optional[Path], benchmarks: Sequence[str], *, arm: str = "quantum_vision") -> int:
        if cache_dir is None or not Path(cache_dir).exists():
            return 0
        needed = _needed_encoders_for_arm(arm)
        if not needed:
            return 0
        cdir = Path(cache_dir)
        bm_tokens = {canonical_benchmark(b) for b in benchmarks} | {b.lower() for b in benchmarks}
        merged_count = 0

        for pt_path in sorted(cdir.rglob("*.pt")):
            if not _file_matches_encoder(pt_path.name, needed):
                continue
            low = pt_path.name.lower()
            if bm_tokens and not any(tok in low for tok in bm_tokens) and "all" not in low and "merged" not in low:
                # Still load if file contains matching mol_ids
                pass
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
                            # AIMNet2 physical dipole takes precedence over rough PET-rho dipole sum
                            if dst_k == "dipole" or dst_k not in e:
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
        return self.entries.get(str(mol_id), {"mol_id": str(mol_id)})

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
        )
        for e in self.entries.values():
            if isinstance(e.get("unimol_atom"), torch.Tensor) and not fdims.has_unimol:
                fdims.unimol_atom = int(e["unimol_atom"].shape[-1])
                fdims.has_unimol = True
            if isinstance(e.get("unimol_mol"), torch.Tensor):
                fdims.unimol_mol = int(e["unimol_mol"].shape[-1])
                fdims.has_unimol = True
            if isinstance(e.get("mace_l0"), torch.Tensor) and not fdims.has_mace_l0:
                fdims.mace_l0 = int(e["mace_l0"].shape[-1])
                fdims.has_mace_l0 = True
            if isinstance(e.get("mace_l1"), torch.Tensor) and not fdims.has_mace_l1:
                fdims.mace_l1 = int(e["mace_l1"].shape[1])
                fdims.has_mace_l1 = True
            if isinstance(e.get("mace_l2"), torch.Tensor) and not fdims.has_mace_l2:
                fdims.mace_l2 = int(e["mace_l2"].shape[1])
                fdims.has_mace_l2 = True
            if isinstance(e.get("mace_l0_final"), torch.Tensor) and not fdims.has_mace_final:
                fdims.mace_l0_final = int(e["mace_l0_final"].shape[-1])
                fdims.has_mace_final = True
            if isinstance(e.get("rho_l0"), torch.Tensor) and not fdims.has_rho_l0:
                fdims.rho_l0 = int(e["rho_l0"].shape[-1])
                fdims.has_rho_l0 = True
            if isinstance(e.get("rho_l1"), torch.Tensor) and not fdims.has_rho_l1:
                fdims.rho_l1 = int(e["rho_l1"].shape[1])
                fdims.has_rho_l1 = True
            if isinstance(e.get("rho_l2"), torch.Tensor) and not fdims.has_rho_l2:
                fdims.rho_l2 = int(e["rho_l2"].shape[1])
                fdims.has_rho_l2 = True
            if isinstance(e.get("aim"), torch.Tensor) and not fdims.has_aimnet:
                fdims.aimnet_aim = int(e["aim"].shape[-1])
                fdims.has_aimnet = True
            if isinstance(e.get("dipole"), torch.Tensor):
                fdims.has_dipole = True
            if isinstance(e.get("mace_forces_norm"), torch.Tensor):
                fdims.has_forces = True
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
                        rec["benchmark"] = canonical_benchmark(rec.get("benchmark", raw_bm))
                        records.append(rec)
                break
    return records


def _assay_id_to_int(assay_str: str) -> int:
    if not assay_str:
        return 0
    h = hashlib.blake2b(assay_str.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, "little") & 0x7FFFFFFF


class QuantumMolDataset(Dataset):
    """Dataset yielding pharmacology task records + cached molecular feature dicts."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        cache: FeatureCacheStore,
        *,
        prompt_mode: str = "with_smiles",
        mol_id_override: Optional[Sequence[List[str]]] = None,
        assay_text_override: Optional[Sequence[str]] = None,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.cache = cache
        self.prompt_mode = prompt_mode
        self.mol_id_override = list(mol_id_override) if mol_id_override is not None else None
        self.assay_text_override = list(assay_text_override) if assay_text_override is not None else None
        self.seed = int(seed)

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
            rng = random.Random(self.seed + idx * 7919)
            resolved_pm = "with_smiles" if rng.random() < 0.7 else "blind"
        else:
            resolved_pm = self.prompt_mode

        orig_assay_txt = str(rec.get("assay_text") or "")
        assay_txt = (
            str(self.assay_text_override[idx])
            if self.assay_text_override is not None
            else orig_assay_txt
        )

        prompt_raw = (
            str(rec.get("prompt_blind") or rec.get("prompt") or "")
            if resolved_pm == "blind"
            else str(rec.get("prompt_with_smiles") or rec.get("prompt") or "")
        )
        if self.assay_text_override is not None and orig_assay_txt and orig_assay_txt in prompt_raw:
            prompt_text = prompt_raw.replace(orig_assay_txt, assay_txt, 1)
        else:
            prompt_text = prompt_raw

        non_iso = "" if resolved_pm == "blind" else str(meta.get("non_isomeric_smiles") or mol_a.get("canonical_smiles") or "")
        target_text = str(rec.get("target_text") or "")

        tv = rec.get("target_value")
        y_cls = float(tv) if tv is not None and math.isfinite(float(tv)) else float("nan")
        if bm == "fsmol_zeroshot":
            raw_pact = meta.get("pact")
            # Standardize pAct around medicinal-chemistry center 6.5 (std ~1.2)
            y_reg = (float(raw_pact) - 6.5) / 1.2 if (raw_pact is not None and math.isfinite(float(raw_pact))) else float("nan")
        elif bm == "fsmol_stereo_cliff":
            raw_dp = meta.get("delta_pact")
            y_reg = float(raw_dp) if (raw_dp is not None and math.isfinite(float(raw_dp))) else float("nan")
        else:
            y_reg = float("nan")

        assay_chembl_id = str(meta.get("assay_chembl_id") or "")
        return {
            "task_id": str(rec.get("task_id", f"idx_{idx}")),
            "benchmark": bm,
            "mol_ids": mol_ids,
            "mol_a": mol_a,
            "mol_b": mol_b,
            "smiles": non_iso,
            "assay_text": assay_txt,
            "assay_chembl_id": assay_chembl_id,
            "assay_id_int": _assay_id_to_int(assay_chembl_id),
            "prompt_text": prompt_text,
            "target_text": target_text,
            "pair_id": str(meta.get("pair_id") or ""),
            "subset": str(meta.get("subset") or meta.get("stereo_relation") or ""),
            "is_cliff": bool(meta.get("is_cliff", False)),
            "stereo_group_key": str(meta.get("stereo_group_key") or ""),
            "y_cls": y_cls,
            "y_reg": y_reg,
        }


class QuantumBatchCollator:
    """Collates mixed-benchmark pharmacology batches cleanly for `fast_probe` or `llm_full`."""

    def __init__(
        self,
        *,
        mode: str = "fast_probe",
        tokenizer: Optional[Any] = None,
        max_seq_len: int = 384,
        include_targets_in_lm: bool = True,
    ) -> None:
        self.mode = mode
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.include_targets_in_lm = bool(include_targets_in_lm)

    def _encode_text(self, text: str) -> List[int]:
        assert self.tokenizer is not None
        out = self.tokenizer.encode(text, add_special_tokens=False)
        return list(out) if out else [1]

    def __call__(self, items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        B = len(items)
        y_cls = torch.tensor([float(it["y_cls"]) for it in items], dtype=torch.float32)
        y_reg = torch.tensor([float(it["y_reg"]) for it in items], dtype=torch.float32)
        assay_ids = torch.tensor([int(it["assay_id_int"]) for it in items], dtype=torch.long)

        batch: Dict[str, Any] = {
            "task_ids": [it["task_id"] for it in items],
            "benchmarks": [it["benchmark"] for it in items],
            "mol_ids": [it["mol_ids"] for it in items],
            "mol_a": [it["mol_a"] for it in items],
            "mol_b": [it["mol_b"] for it in items],
            "smiles": [it["smiles"] for it in items],
            "assay_texts": [it["assay_text"] for it in items],
            "assay_chembl_ids": [it["assay_chembl_id"] for it in items],
            "prompt_texts": [it["prompt_text"] for it in items],
            "target_texts": [it["target_text"] for it in items],
            "pair_ids": [it["pair_id"] for it in items],
            "subsets": [it["subset"] for it in items],
            "is_cliffs": [it["is_cliff"] for it in items],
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

            prompt_seqs: List[List[int]] = []
            full_seqs: List[List[int]] = []
            label_seqs: List[List[int]] = []
            prompt_last_idx: List[int] = []

            for it in items:
                p_txt = it["prompt_text"].rstrip() + "\nAnswer: "
                p_ids = self._encode_text(p_txt)
                t_txt = it["target_text"].strip()
                if self.include_targets_in_lm and t_txt:
                    if it["benchmark"] in VERIFIABLE_GRPO_BENCHMARKS and "<answer>" not in t_txt:
                        t_txt_fmt = f"<answer>{t_txt}</answer>"
                    else:
                        t_txt_fmt = t_txt
                    t_ids = self._encode_text(t_txt_fmt)
                    if eos_id is not None:
                        t_ids = t_ids + [int(eos_id)]
                else:
                    t_ids = []

                max_p = max(16, self.max_seq_len - len(t_ids))
                if len(p_ids) > max_p:
                    p_ids = p_ids[:max_p]
                seq = (p_ids + t_ids)[: self.max_seq_len]
                lbl = ([-100] * len(p_ids) + t_ids)[: self.max_seq_len]

                prompt_seqs.append(p_ids)
                full_seqs.append(seq)
                label_seqs.append(lbl)
                prompt_last_idx.append(max(len(p_ids) - 1, 0))

            max_full = max(max(len(s) for s in full_seqs), 1)
            max_prompt = max(max(len(s) for s in prompt_seqs), 1)
            input_ids = torch.full((B, max_full), int(pad_id), dtype=torch.long)
            attention_mask = torch.zeros((B, max_full), dtype=torch.long)
            labels = torch.full((B, max_full), -100, dtype=torch.long)
            prompt_input_ids = torch.full((B, max_prompt), int(pad_id), dtype=torch.long)
            prompt_attention_mask = torch.zeros((B, max_prompt), dtype=torch.long)

            for b in range(B):
                Lf = len(full_seqs[b])
                Lp = len(prompt_seqs[b])
                input_ids[b, :Lf] = torch.tensor(full_seqs[b], dtype=torch.long)
                attention_mask[b, :Lf] = 1
                labels[b, :Lf] = torch.tensor(label_seqs[b], dtype=torch.long)
                prompt_input_ids[b, :Lp] = torch.tensor(prompt_seqs[b], dtype=torch.long)
                prompt_attention_mask[b, :Lp] = 1

            batch["input_ids"] = input_ids
            batch["attention_mask"] = attention_mask
            batch["labels"] = labels
            batch["prompt_last_idx"] = torch.tensor(prompt_last_idx, dtype=torch.long)
            batch["prompt_input_ids"] = prompt_input_ids
            batch["prompt_attention_mask"] = prompt_attention_mask

        return batch


class AssayAwareBalancedBatchSampler(Sampler[List[int]]):
    """Yields benchmark-pure batches with pharmacology-weighted sampling (60% fsmol_zeroshot,
    25% fsmol_stereo_cliff, 15% chidek_optical). For `fsmol_zeroshot`, packs up to 4 actives
    + 4 inactives from the SAME ChEMBL assay per batch (up to 16 within-assay ΔAUPRC ranking
    pairs per micro-batch instead of 2!).
    """

    DEFAULT_BM_WEIGHTS: Dict[str, float] = {
        "fsmol_zeroshot": 0.60,
        "fsmol_stereo_cliff": 0.25,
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

        for idx, rec in enumerate(records):
            bm = canonical_benchmark(rec.get("benchmark", ""))
            self.by_bm[bm].append(idx)
            if bm == "fsmol_zeroshot":
                aid = str((rec.get("metadata") or {}).get("assay_chembl_id") or "")
                if int(rec.get("target_value", 0)) == 1:
                    self.fsmol_by_assay_pos[aid].append(idx)
                else:
                    self.fsmol_by_assay_neg[aid].append(idx)

        self.bms = sorted(self.by_bm.keys())
        self.valid_fsmol_assays = sorted(
            aid for aid in self.fsmol_by_assay_pos if self.fsmol_by_assay_neg.get(aid)
        )
        w_map = benchmark_weights or self.DEFAULT_BM_WEIGHTS
        raw_w = [max(float(w_map.get(bm, 0.25)), 1e-3) for bm in self.bms]
        tot_w = sum(raw_w)
        self.bm_probs = [w / tot_w for w in raw_w]

        # Build deterministic weighted schedule cycle (exact proportions over every 20 batches)
        cycle_len = 20
        counts = [max(1, int(round(p * cycle_len))) for p in self.bm_probs]
        sched: List[str] = []
        # Interleave smoothly across benchmarks
        rem = list(counts)
        while sum(rem) > 0:
            for i, bm in enumerate(self.bms):
                if rem[i] > 0:
                    sched.append(bm)
                    rem[i] -= 1
        self._bm_schedule = sched

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        rng = random.Random(self.seed)
        for step in range(self.num_batches):
            bm = self._bm_schedule[step % len(self._bm_schedule)]
            if bm == "fsmol_zeroshot" and self.valid_fsmol_assays and self.batch_size >= 4:
                batch: List[int] = []
                # Pack up to 8 molecules (4 pos + 4 neg) per assay -> 16 within-assay ranking pairs!
                per_assay = min(self.batch_size, 8)
                n_pos_per = max(1, per_assay // 2)
                n_neg_per = max(1, per_assay - n_pos_per)
                n_assays = max(1, self.batch_size // per_assay)
                for _ in range(n_assays):
                    aid = rng.choice(self.valid_fsmol_assays)
                    pos_pool = self.fsmol_by_assay_pos[aid]
                    neg_pool = self.fsmol_by_assay_neg[aid]
                    pos_pick = rng.sample(pos_pool, n_pos_per) if len(pos_pool) >= n_pos_per else [rng.choice(pos_pool) for _ in range(n_pos_per)]
                    neg_pick = rng.sample(neg_pool, n_neg_per) if len(neg_pool) >= n_neg_per else [rng.choice(neg_pool) for _ in range(n_neg_per)]
                    batch.extend(pos_pick)
                    batch.extend(neg_pick)
                while len(batch) < self.batch_size:
                    batch.append(rng.choice(self.by_bm[bm]))
                yield batch[: self.batch_size]
            else:
                pool = self.by_bm[bm]
                yield [rng.choice(pool) for _ in range(self.batch_size)]


# ---------------------------------------------------------------------------
# Counterfactual Selection & Stage-3 Physics-Verified GRPO / RLVR
# ---------------------------------------------------------------------------

def _choose_counterfactual_kwargs(batch: Dict[str, Any], step: int) -> Dict[str, Any]:
    bms = set(batch["benchmarks"])
    has_pairs = any(m is not None for m in (batch.get("mol_b") or []))
    if bms <= {"chidek_optical"}:
        return {"perturb_mode": "none", "mirror_flip": True, "swap_pairs": False}
    if bms <= {"fsmol_stereo_cliff"} and has_pairs:
        # Strictly swap_pairs=True: exact opposite-label counterfactual for BOTH enantiomers
        # AND diastereomers! (mirror_flip on diastereomers maps (R,R;R,S)->(S,S;S,R) with unknown label.)
        return {"perturb_mode": "none", "mirror_flip": False, "swap_pairs": True}
    # For single-assay fsmol_zeroshot batches (4 pos + 4 neg from same assay), use pure zero/Gaussian
    # negatives instead of within-batch shuffle (which would map active->active ~43% of the time!).
    return {"perturb_mode": "zero" if (step % 2 == 0) else "random_gaussian", "mirror_flip": False, "swap_pairs": False}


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

    if ref_param_refs is None:
        ref_param_refs = {n: p for n, p in model.named_parameters() if n in ref_trainable_state}

    with torch.no_grad():
        with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
            old_logp = model.compute_completion_logprobs(
                mol_a_exp, mol_b_exp, p_ids_exp, p_mask_exp, gen_ids, comp_mask
            ).detach()
        model.clear_bridge_context()

        saved_cur = {n: p.detach().clone() for n, p in ref_param_refs.items()}
        for n, p in ref_param_refs.items():
            p.copy_(ref_trainable_state[n].to(device=p.device, dtype=p.dtype))
        try:
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                ref_logp = model.compute_completion_logprobs(
                    mol_a_exp, mol_b_exp, p_ids_exp, p_mask_exp, gen_ids, comp_mask
                ).detach()
            model.clear_bridge_context()
        finally:
            for n, p in ref_param_refs.items():
                p.copy_(saved_cur[n])

    model.train()
    optimizer.zero_grad(set_to_none=True)
    # Pass 1: GRPO policy + KL backward (freed BEFORE anchor forward to halve Stage-3 peak VRAM!)
    with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
        new_logp = model.compute_completion_logprobs(
            mol_a_exp, mol_b_exp, p_ids_exp, p_mask_exp, gen_ids, comp_mask
        )
        log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv = advantages.unsqueeze(1)
        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        pg_loss = -torch.min(surr1, surr2)
        kl_diff = (ref_logp - new_logp).clamp(-10.0, 10.0)
        kl_pen = torch.exp(kl_diff) - kl_diff - 1.0
        token_loss = (pg_loss + kl_beta * kl_pen) * comp_mask
        grpo_loss = token_loss.sum() / comp_mask.sum().clamp_min(1.0)
        grpo_loss_val = float(grpo_loss.detach().item())
        mean_kl_val = float(((kl_pen * comp_mask).sum() / comp_mask.sum().clamp_min(1.0)).detach().item())

    if scaler is not None:
        scaler.scale(grpo_loss).backward()
    else:
        grpo_loss.backward()
    model.clear_bridge_context()
    del new_logp, log_ratio, ratio, surr1, surr2, pg_loss, kl_diff, kl_pen, token_loss, grpo_loss

    # Pass 2: decoupled SFT anchor backward (mathematically identical gradients, ~50% lower activation peak!)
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
    max_seq_len: int = 384,
    prompt_mode: str = "with_smiles",
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
    seed: int = 42,
    max_val_per_benchmark: int = 384,
    eval_gen_samples: int = 0,
    gen_max_new_tokens: int = 24,
) -> Dict[str, float]:
    if not val_records:
        return {"val_score": 0.0}

    # Deterministically cap huge val splits (e.g. fsmol_zeroshot) by assay so mid-training eval stays fast
    by_bm_recs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in val_records:
        by_bm_recs[canonical_benchmark(r.get("benchmark", ""))].append(r)

    selected_recs: List[Dict[str, Any]] = []
    for bm_k in sorted(by_bm_recs.keys()):
        recs_k = by_bm_recs[bm_k]
        if max_val_per_benchmark > 0 and len(recs_k) > max_val_per_benchmark:
            if bm_k == "fsmol_zeroshot":
                # Keep whole assays (deterministically sorted) so per-assay ΔAUPRC stays unbiased
                by_a: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
                for r in recs_k:
                    aid = str((r.get("metadata") or {}).get("assay_chembl_id") or "")
                    by_a[aid].append(r)
                picked: List[Dict[str, Any]] = []
                for aid in sorted(by_a.keys()):
                    if len(picked) + len(by_a[aid]) <= max_val_per_benchmark or not picked:
                        picked.extend(by_a[aid])
                    if len(picked) >= max_val_per_benchmark:
                        break
                selected_recs.extend(picked)
            else:
                step_s = max(1, len(recs_k) // max_val_per_benchmark)
                selected_recs.extend(recs_k[::step_s][:max_val_per_benchmark])
        else:
            selected_recs.extend(recs_k)

    ds = QuantumMolDataset(selected_recs, cache, prompt_mode=prompt_mode, seed=seed)
    collator = QuantumBatchCollator(
        mode=model.mode, tokenizer=model.tokenizer, max_seq_len=max_seq_len, include_targets_in_lm=False
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collator)

    model.eval()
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

    metrics: Dict[str, float] = {}
    # Chance-calibrated [0, 1] score terms (0.0 at random chance, 1.0 at perfect) so ΔAUPRC & Accs balance!
    score_terms: List[float] = []
    if fsmol_by_assay:
        daps = [safe_delta_auprc(ys, ps) for ys, ps in fsmol_by_assay.values() if len(set(ys)) >= 2]
        val_dap = float(np.mean(daps)) if daps else 0.0
        metrics["val_fsmol_delta_auprc"] = val_dap
        score_terms.append(2.0 * val_dap)
    if stereo_correct:
        val_sc = float(np.mean(stereo_correct))
        metrics["val_stereo_cliff_acc"] = val_sc
        score_terms.append(2.0 * (val_sc - 0.5))
    if chidek_correct:
        val_ch = float(np.mean(chidek_correct))
        metrics["val_chidek_acc"] = val_ch
        score_terms.append(2.0 * (val_ch - 0.5))

    # Optional stratified generation accuracy check (used by Stage-3 GRPO checkpoint selection!)
    if eval_gen_samples > 0 and model.mode == "llm_full" and model.llm is not None and model.tokenizer is not None:
        gen_recs: List[Dict[str, Any]] = []
        verif_bms = [k for k in sorted(by_bm_recs.keys()) if k in VERIFIABLE_GRPO_BENCHMARKS]
        per_bm_g = max(2, eval_gen_samples // max(len(verif_bms), 1))
        for bm_k in verif_bms:
            rk = by_bm_recs[bm_k]
            st_g = max(1, len(rk) // per_bm_g)
            gen_recs.extend(rk[::st_g][:per_bm_g])
        if gen_recs:
            ds_g = QuantumMolDataset(gen_recs, cache, prompt_mode=prompt_mode, seed=seed)
            loader_g = DataLoader(ds_g, batch_size=min(batch_size, 4), shuffle=False, num_workers=0, collate_fn=collator)
            gen_ok: List[float] = []
            for gb in loader_g:
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    g_txts = model.generate_text(gb, max_new_tokens=gen_max_new_tokens, do_sample=False)
                y_cls_t = gb["targets"]["y_cls"]
                for i in range(len(gb["benchmarks"])):
                    yc = float(y_cls_t[i].item()) if math.isfinite(float(y_cls_t[i].item())) else None
                    gold = _canonical_target_answer(gb["target_texts"][i], gb["benchmarks"][i], y_cls=yc)
                    pred, _ = parse_generated_answer(str(g_txts[i]), gb["benchmarks"][i])
                    gen_ok.append(1.0 if (gold is not None and pred == gold) else 0.0)
            val_gen = float(np.mean(gen_ok)) if gen_ok else 0.0
            metrics["val_gen_acc"] = val_gen
            score_terms.append(2.0 * (val_gen - 0.5))

    metrics["val_score"] = float(np.mean(score_terms)) if score_terms else 0.0
    return metrics


# ---------------------------------------------------------------------------
# Main 3-Stage Training Orchestrator
# ---------------------------------------------------------------------------

def _is_gate_param(name: str) -> bool:
    low = name.lower()
    return any(
        tok in low
        for tok in (
            "gamma_attn",
            "gamma_ffn",
            "eta_",
            "beta_aux",
            "prefix_scale",
            "bilinear_scale",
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
    gate_lr_scale: float = 10.0,
) -> Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]:
    gate_params: List[nn.Parameter] = []
    chem_decay: List[nn.Parameter] = []
    chem_nodecay: List[nn.Parameter] = []
    packer_decay: List[nn.Parameter] = []
    packer_nodecay: List[nn.Parameter] = []
    llm_decay: List[nn.Parameter] = []
    llm_nodecay: List[nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_gate_param(name):
            gate_params.append(p)
            continue
        no_wd = _is_no_weight_decay_param(name, p)
        if name.startswith("llm."):
            (llm_nodecay if no_wd else llm_decay).append(p)
        elif name.startswith("packer.") and packer_lr_scale < 0.999:
            (packer_nodecay if no_wd else packer_decay).append(p)
        else:
            (chem_nodecay if no_wd else chem_decay).append(p)

    groups: List[Dict[str, Any]] = []
    if chem_decay:
        groups.append({"params": chem_decay, "lr": lr, "weight_decay": weight_decay})
    if chem_nodecay:
        groups.append({"params": chem_nodecay, "lr": lr, "weight_decay": 0.0})
    if gate_params:
        # 10x LR on scalar DeepStack / Pareto / bilinear gates so layers 7/19/31 open rapidly!
        groups.append({"params": gate_params, "lr": lr * gate_lr_scale, "weight_decay": 0.0})
    if packer_decay:
        groups.append({"params": packer_decay, "lr": lr * packer_lr_scale, "weight_decay": weight_decay})
    if packer_nodecay:
        groups.append({"params": packer_nodecay, "lr": lr * packer_lr_scale, "weight_decay": 0.0})
    if llm_decay:
        groups.append({"params": llm_decay, "lr": llm_lr, "weight_decay": weight_decay})
    if llm_nodecay:
        groups.append({"params": llm_nodecay, "lr": llm_lr, "weight_decay": 0.0})

    opt = torch.optim.AdamW(groups)
    warmup = max(1, min(30, max_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, max_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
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
    cache.load_molecules_jsonl(Path(args.data_dir), benchmarks)
    cache.load_cache_dir(Path(args.cache_dir) if args.cache_dir else None, benchmarks, arm=args.arm)
    fdims = cache.infer_feature_dims()

    train_records = load_task_records(Path(args.data_dir), benchmarks, split="train")
    val_records = load_task_records(Path(args.data_dir), benchmarks, split="val")
    if not train_records:
        raise RuntimeError(f"No training records found under {args.data_dir} for benchmarks={benchmarks}")

    cfg = ModelConfig(
        mode=mode,
        arm=args.arm,
        bridge=args.bridge,
        llm_name=args.llm_name,
        dtype=eff_dtype,
        load_in_4bit=bool(args.load_in_4bit and device.type == "cuda"),
        use_pareto_fusion=not bool(args.no_pareto_fusion),
        use_extensive_stream=not bool(args.no_extensive_stream),
        use_uncertainty_weighting=not bool(args.no_uncertainty_weighting),
        feature_dims=fdims,
    )
    model = QuantumVisionLLM(cfg).to(device)

    if args.init_packer_from:
        init_ckpt = torch.load(args.init_packer_from, map_location="cpu", weights_only=False)
        packer_state = {
            k: v for k, v in (init_ckpt.get("model_state") or {}).items() if k.startswith("packer.")
        }
        missing, unexpected = model.load_state_dict(packer_state, strict=False)
        logger.info("Initialized packer from %s (%d tensors loaded, %d unexpected).", args.init_packer_from, len(packer_state), len(unexpected))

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
            "model_config": cfg.to_dict(),
        },
    )

    # Allow pre-aligned Stage-1 packer to adapt actively to Qwen4 biomedical assay representations in Stage 2
    packer_lr_scale = 0.60 if (stage == 2 and args.init_packer_from) else 1.0
    opt, sched = build_optimizer_and_scheduler(
        model,
        lr=args.lr,
        llm_lr=args.llm_lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        packer_lr_scale=packer_lr_scale,
    )

    def _save_ckpt(path: Path, step: int, best_score: float) -> None:
        atomic_torch_save(
            path,
            {
                "stage": stage,
                "seed": args.seed,
                "best_step": step,
                "best_score": best_score,
                "benchmarks": benchmarks,
                "model_config": cfg.to_dict(),
                "model_state": model.trainable_state_dict(),
            },
        )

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

        best_score = -1e9
        best_path = state_dir / "best.pt"
        for step in range(1, args.max_steps + 1):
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
                val_pm = "blind" if args.prompt_mode == "blind" else "with_smiles"
                val_m = evaluate_validation_score(
                    model, val_records, cache, batch_size=max(4, args.batch_size), max_seq_len=args.max_seq_len,
                    prompt_mode=val_pm, amp_device=amp_device, dtype_amp=dtype_amp, use_amp=use_amp, seed=args.seed,
                    eval_gen_samples=36, gen_max_new_tokens=args.grpo_max_new_tokens,
                )
                logger.info("[Stage3-Val step %d] %s", step, json.dumps({k: round(v, 4) for k, v in val_m.items()}))
                if val_m["val_score"] >= best_score or not best_path.exists():
                    best_score = val_m["val_score"]
                    _save_ckpt(best_path, step, best_score)
        _save_ckpt(state_dir / "latest.pt", args.max_steps, best_score)
        return best_path

    # ---- Stage 1 (`fast_probe`) & Stage 2 (`llm_full` + MolPO) ----
    total_micro = args.max_steps * max(1, args.grad_accum)
    ds_train = QuantumMolDataset(train_records, cache, prompt_mode=args.prompt_mode, seed=args.seed)
    collator = QuantumBatchCollator(
        mode=mode, tokenizer=model.tokenizer, max_seq_len=args.max_seq_len, include_targets_in_lm=(mode == "llm_full")
    )
    sampler = AssayAwareBalancedBatchSampler(train_records, args.batch_size, total_micro, seed=args.seed)
    loader = iter(DataLoader(ds_train, batch_sampler=sampler, num_workers=0, collate_fn=collator, worker_init_fn=_worker_init_fn))

    best_score = -1e9
    best_path = state_dir / "best.pt"
    t0 = time.time()
    cf_gen = torch.Generator(device="cpu").manual_seed(args.seed + 999)

    grad_accum = max(1, int(args.grad_accum))
    for step in range(1, args.max_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_cf_val = 0.0
        # Rotate which micro-batch gets MolPO so every benchmark gets equal counterfactual coverage
        cf_micro_slot = ((step // max(1, args.cf_every)) - 1) % grad_accum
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
            s_cf_detached: Optional[torch.Tensor] = None
            cf_gen_state: Optional[torch.Tensor] = None

            # Pass 0 (no_grad): compute corrupted score s_cf with IDENTICAL lm_loss_weight
            if do_cf_now:
                cf_kw = _choose_counterfactual_kwargs(batch, step)
                cf_gen_state = cf_gen.get_state()
                with torch.no_grad():
                    with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                        out_cf_ng = model(
                            batch,
                            lm_loss_weight=args.lm_loss_weight,
                            task_loss_weight=1.0,
                            generator=cf_gen,
                            **cf_kw,
                        )
                    s_cf_detached = out_cf_ng["score_per_sample"].detach().float()
                model.clear_bridge_context()

            # Pass 1: clean forward + decoupled MolPO pull-up on s_clean (-g * s_clean)
            g_vec: Optional[torch.Tensor] = None
            with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                out = model(batch, lm_loss_weight=args.lm_loss_weight, task_loss_weight=1.0)
                loss = out["loss"]
                loss_pass1 = (loss / float(grad_accum)) if (loss is not None and torch.isfinite(loss)) else None
                if do_cf_now and s_cf_detached is not None and loss_pass1 is not None:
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
            model.clear_bridge_context()

            # Pass 2: decoupled MolPO push-down on corrupted score s_cf (+g * s_cf) with bit-exact generator state
            if do_cf_now and g_vec is not None and bool((g_vec > 1e-6).any().item()):
                if cf_gen_state is not None:
                    cf_gen.set_state(cf_gen_state)
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    out_cf = model(
                        batch,
                        lm_loss_weight=args.lm_loss_weight,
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
        nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.max_grad_norm)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()

        if step % max(1, args.log_every) == 0 or step == args.max_steps:
            logger.info(
                "[Stage%d step %d/%d | %.1fs] loss=%.4f cf=%.4f lr=%.2e",
                stage, step, args.max_steps, time.time() - t0, step_loss_val, step_cf_val, opt.param_groups[0]["lr"],
            )
        if step % max(1, args.eval_every) == 0 or step == args.max_steps:
            val_pm = "blind" if args.prompt_mode == "blind" else "with_smiles"
            val_m = evaluate_validation_score(
                model, val_records, cache, batch_size=max(8, args.batch_size), max_seq_len=args.max_seq_len,
                prompt_mode=val_pm, amp_device=amp_device, dtype_amp=dtype_amp, use_amp=use_amp, seed=args.seed,
            )
            logger.info("[Stage%d-Val step %d] %s", stage, step, json.dumps({k: round(v, 4) for k, v in val_m.items()}))
            if val_m["val_score"] >= best_score or not best_path.exists():
                best_score = val_m["val_score"]
                _save_ckpt(best_path, step, best_score)

    _save_ckpt(state_dir / "latest.pt", args.max_steps, best_score)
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
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-mode", choices=("with_smiles", "blind", "mixed"), default="mixed")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--llm-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--lm-loss-weight", type=float, default=0.5)
    p.add_argument("--counterfactual-weight", type=float, default=0.25)
    p.add_argument("--cf-every", type=int, default=2)
    p.add_argument("--grpo-group-size", type=int, default=4)
    p.add_argument("--grpo-max-new-tokens", type=int, default=24)
    p.add_argument("--grpo-temperature", type=float, default=1.0)
    p.add_argument("--grpo-clip-eps", type=float, default=0.2)
    p.add_argument("--grpo-kl-beta", type=float, default=0.04)
    p.add_argument("--grpo-sft-anchor-weight", type=float, default=0.30)
    p.add_argument("--no-pareto-fusion", action="store_true")
    p.add_argument("--no-extensive-stream", action="store_true")
    p.add_argument("--no-uncertainty-weighting", action="store_true")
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
