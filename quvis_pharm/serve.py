"""Goal C: Unified Two-Tier Chiral Medicinal Chemistry Serving Engines & CLI/UI.

Provides portable inference engines across NVIDIA CUDA, Apple Silicon Mac Studio (MPS + CPU),
and CPU-only machines:

- **Bundle Resolver (`resolve_model_bundle`):** One-command download/discovery from Hugging Face Hub
  (`Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b`) or a local Colab/Drive run directory.
- **Tier 1 (`QuVisScreenEngine`):** Ultra-fast zero-shot virtual screening (`n_a = 1` to `100,000`
  compounds safe via fold-disjoint Inductive `RefLib-Z`) using the 5-fold Stage-1 neural dual
  encoder + Stage-1B Residual LightGBM + Woodbury Ridge-CCA (`0.208–0.210` FS-Mol ΔAUPRC).
- **Tier 2 Chiral (`QuVisChiralEngine`):** Trained 5-fold (`68.2%` enantiomer acc) + warm-start
  (`64.1%` stereo cliff, `78.3%` optical rotation) 3D `SE(3)` stereoisomer comparator & 589 nm
  optical rotation analyzer with live `P = -I` **3D Mirror-Flip Trust Badge** and optional live
  MACE-OFF 3D equivariant feature extraction.
- **Tier 2 LLM (`QuVisStage2LLMEngine`):** Lazy-loaded Stage-2 `Qwen3.5-9B`/`4B` + `ChemDeepStack`
  for sharper quantitative potency (`0.718` pAct MAE), diastereomer/chiral reranking (`0.655`
  AUROC), 589 nm optical rotation (`78.3%` acc), and natural-language medicinal-chemistry reasoning.
- **Unified Auto-Router & Autonomous Daemon (`quvis_pharm.router.QuVisRouter`):** Single smart
  entrypoint (`route`, `daemon`, `ui`) routing each query to its strongest specialist or cascading
  Stage-1B Top-K hits directly into Stage-2 `Qwen3.5-9B`.

CLI Usage:
  python -m quvis_pharm.serve route --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b \\
      --assay "Inhibition of human BACE1..." --smiles "CC(O)c1ccccc1" "COc1ccc(CC)cc1"
  python -m quvis_pharm.serve daemon --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b --port 8765
  python -m quvis_pharm.serve screen --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b ...
  python -m quvis_pharm.serve compare --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b ...
  python -m quvis_pharm.serve optical --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b --smiles "..."
  python -m quvis_pharm.serve ui --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import math
import os
import sys
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from quvis_pharm.chiral_features import (
    aggregate_multiconformer_chiral_descriptors,
    generate_multiconformer_coords,
)
from quvis_pharm.local_chiral_v2 import LocalChiral3DMatcherV2
from quvis_pharm.model import ModelConfig, QuantumVisionLLM
from quvis_pharm.pooling import (
    FP2D_V6_DIM,
    AssayTfidfVectorizer,
    apply_physchem_robust_stats,
    compute_fp2d_v6_raw,
)
from quvis_pharm.stage1_pretrain import STAGE1_18_SCALAR_NAMES, Stage1DualEncoderModel

logger = logging.getLogger("quvis_pharm.serve")

DEFAULT_HF_REPO = "Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b"

CHIRAL_CHANNEL_NAMES: Tuple[str, ...] = (
    "m_odd_1hop_tetrahedral",
    "m_odd_2hop_torsion_atropisomer",
    "m_odd_shell_3d_pharmacophore",
    "m_even_pharma_rigid_diastereomer",
    "m_even_pharma_global_diastereomer",
    "m_even_local_env_ez",
)

# Standard patterns downloaded from an isolated QuVis-Pharm v6.2 Hugging Face repo
_HF_ALLOW_PATTERNS: Tuple[str, ...] = (
    "stage1_v6_5fold/**",
    "stage1b_bundle.pt",
    "quvis_pharm_stage1_warmstart.pt",
    "quvis_pharm_stage2_trainable.pt",
    "assay_tfidf_4096.pt",
    "fp2d_v6_physchem_stats.pt",
    "metrics_*.json",
    "summary.json",
    "summary.md",
    "symmetry_proof.json",
    "README.md",
)


# ---------------------------------------------------------------------------
# Portable Device & Dtype Resolution (CUDA / Apple Silicon Mac Studio MPS / CPU)
# ---------------------------------------------------------------------------

def _mps_is_available() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def _mps_supports_bf16() -> bool:
    if not _mps_is_available():
        return False
    try:
        x = torch.ones((2, 2), device="mps", dtype=torch.bfloat16)
        _ = (x @ x.T).sum().item()
        return True
    except Exception:
        return False


def resolve_serve_device(
    device_pref: str = "auto",
    *,
    workload: str = "tier1",
    requested_dtype: str = "auto",
) -> Tuple[torch.device, str]:
    """Resolve optimal device and dtype for serving across CUDA, Mac Studio MPS, and CPU.

    - `workload="tier1"` (Stage-1 / Stage-1B / Chiral, ~15–30M params):
      Uses `cuda` on NVIDIA GPUs, and fast `cpu` `fp32` on macOS when `device_pref="auto"`
      (sub-50 ms latency, zero MPS float64/kernel quirks, safe alongside LightGBM).
      Explicit `device_pref="mps"` is honored.
    - `workload="stage2_llm"` (Stage-2 `Qwen3.5-9B` / `4B` + `ChemDeepStack`):
      Uses `cuda` (`bf16` / `fp16`) on NVIDIA GPUs and Apple Silicon `mps` (`bf16` ~18 GB unified
      memory, falling back to `fp16`) on Mac Studio when `device_pref="auto"`.
    """
    pref = (device_pref or "auto").strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif workload == "stage2_llm" and _mps_is_available():
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    elif pref.startswith("cuda"):
        if torch.cuda.is_available():
            device = torch.device(pref)
        else:
            logger.warning("Requested device %r but CUDA is unavailable; falling back to CPU.", pref)
            device = torch.device("cpu")
    elif pref == "mps":
        if _mps_is_available():
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            device = torch.device("mps")
        else:
            logger.warning("Requested device 'mps' but MPS is unavailable; falling back to CPU.", )
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    req = (requested_dtype or "auto").strip().lower()
    if workload == "tier1":
        return device, "fp32"

    # Stage-2 LLM dtype resolution
    if device.type == "cuda":
        if req in ("bf16", "bfloat16"):
            return device, ("bf16" if torch.cuda.is_bf16_supported() else "fp16")
        if req in ("fp16", "float16"):
            return device, "fp16"
        if req in ("fp32", "float32"):
            return device, "fp32"
        return device, ("bf16" if torch.cuda.is_bf16_supported() else "fp16")

    if device.type == "mps":
        if req in ("fp32", "float32"):
            return device, "fp32"
        if req in ("fp16", "float16"):
            return device, "fp16"
        # Default / bf16: prefer bf16 on modern Apple Silicon PyTorch (~18 GB for 9B, exact training match)
        if _mps_supports_bf16():
            return device, "bf16"
        return device, "fp16"

    # CPU fallback
    if req in ("bf16", "bfloat16"):
        return device, "bf16"
    return device, "fp32"


# ---------------------------------------------------------------------------
# Hugging Face & Local Bundle Discovery
# ---------------------------------------------------------------------------

@dataclass
class ResolvedModelBundle:
    """Resolved file paths for all QuVis-Pharm v6.2 specialists (HF snapshot or local run dir)."""

    root_dir: Optional[Path] = None
    hf_repo: Optional[str] = None
    stage1_dir: Optional[Path] = None
    stage1b_bundle: Optional[Path] = None
    stage1_warmstart: Optional[Path] = None
    stage2_checkpoint: Optional[Path] = None
    stage3_checkpoint: Optional[Path] = None
    tfidf_path: Optional[Path] = None
    fp2d_meta_path: Optional[Path] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "root_dir": str(self.root_dir) if self.root_dir else None,
            "hf_repo": self.hf_repo,
            "has_stage1_5fold": bool(self.stage1_dir and self.stage1_dir.exists()),
            "has_stage1b_bundle": bool(self.stage1b_bundle and self.stage1b_bundle.exists()),
            "has_stage1_warmstart": bool(self.stage1_warmstart and self.stage1_warmstart.exists()),
            "has_stage2_llm": bool(self.stage2_checkpoint and self.stage2_checkpoint.exists()),
            "has_stage3_grpo": bool(self.stage3_checkpoint and self.stage3_checkpoint.exists()),
            "has_tfidf": bool(self.tfidf_path and self.tfidf_path.exists()),
            "has_fp2d_stats": bool(self.fp2d_meta_path and self.fp2d_meta_path.exists()),
        }


def _first_existing(candidates: Sequence[Optional[Path]]) -> Optional[Path]:
    for c in candidates:
        if c is not None and c.exists():
            return c
    return None


def resolve_model_bundle(
    *,
    bundle_dir: Optional[Union[str, Path]] = None,
    hf_repo: Optional[str] = None,
    stage1_dir: Optional[Union[str, Path]] = None,
    stage1b_bundle: Optional[Union[str, Path]] = None,
    stage1_warmstart: Optional[Union[str, Path]] = None,
    stage2_checkpoint: Optional[Union[str, Path]] = None,
    tfidf_path: Optional[Union[str, Path]] = None,
    fp2d_meta_path: Optional[Union[str, Path]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
) -> ResolvedModelBundle:
    """Discover or download QuVis-Pharm v6.2 checkpoints from HF Hub or a local run directory.

    Supports both:
      1. Flat Hugging Face repo snapshots published by Cell 8 (`stage1_v6_5fold/`, `stage1b_bundle.pt`,
         `quvis_pharm_stage1_warmstart.pt`, `quvis_pharm_stage2_trainable.pt`, `assay_tfidf_4096.pt`,
         `fp2d_v6_physchem_stats.pt`).
      2. Colab / Google Drive run directories (`.../quantum_vision_s42/` or `.../runs/g4_.../`).
    """
    root: Optional[Path] = Path(bundle_dir).expanduser() if bundle_dir else None
    resolved_repo: Optional[str] = hf_repo.strip() if (hf_repo and hf_repo.strip()) else None

    if root is None and resolved_repo is not None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required to download --hf-repo bundles. "
                "Install it with: pip install huggingface_hub"
            ) from exc

        hf_tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        logger.info("Resolving QuVis-Pharm bundle from Hugging Face Hub: %s ...", resolved_repo)
        snap = snapshot_download(
            repo_id=resolved_repo,
            allow_patterns=list(_HF_ALLOW_PATTERNS),
            cache_dir=str(cache_dir) if cache_dir else None,
            token=hf_tok,
            local_files_only=bool(local_files_only),
        )
        root = Path(snap)

    # Support pointing `bundle_dir` at either the HF snapshot, `quantum_vision_s42/`, or parent run dir
    arm_root = root
    if root is not None and root.exists():
        if not (root / "stage1_v6_5fold").exists() and not (root / "stage1b_bundle.pt").exists():
            arm_candidates = sorted(root.glob("quantum_vision_s*"))
            if arm_candidates:
                arm_root = arm_candidates[0]

    def _p(x: Optional[Union[str, Path]]) -> Optional[Path]:
        return Path(x).expanduser() if x else None

    res_s1 = _first_existing([
        _p(stage1_dir),
        (arm_root / "stage1_v6_5fold") if arm_root else None,
        (root / "stage1_v6_5fold") if root else None,
    ])
    res_s1b = _first_existing([
        _p(stage1b_bundle),
        (arm_root / "stage1b_bundle.pt") if arm_root else None,
        (arm_root / "stage1b_lgbm" / "stage1b_bundle.pt") if arm_root else None,
        (root / "stage1b_bundle.pt") if root else None,
    ])
    res_ws = _first_existing([
        _p(stage1_warmstart),
        (arm_root / "quvis_pharm_stage1_warmstart.pt") if arm_root else None,
        (arm_root / "stage1_warmstart" / "state" / "best.pt") if arm_root else None,
        (root / "quvis_pharm_stage1_warmstart.pt") if root else None,
    ])
    res_s2 = _first_existing([
        _p(stage2_checkpoint),
        (arm_root / "quvis_pharm_stage2_trainable.pt") if arm_root else None,
        (arm_root / "stage2_sft" / "state" / "best.pt") if arm_root else None,
        (root / "quvis_pharm_stage2_trainable.pt") if root else None,
    ])
    res_s3 = _first_existing([
        (arm_root / "quvis_pharm_stage3_trainable.pt") if arm_root else None,
        (arm_root / "stage3_grpo" / "state" / "best.pt") if arm_root else None,
        (root / "quvis_pharm_stage3_trainable.pt") if root else None,
    ])
    res_tfidf = _first_existing([
        _p(tfidf_path),
        (root / "assay_tfidf_4096.pt") if root else None,
        (arm_root / "assay_tfidf_4096.pt") if arm_root else None,
        (root.parent.parent / "data" / "cache" / "assay_tfidf_4096.pt") if (root and root.parent.parent.exists()) else None,
    ])
    res_fp2d = _first_existing([
        _p(fp2d_meta_path),
        (root / "fp2d_v6_physchem_stats.pt") if root else None,
        (arm_root / "fp2d_v6_physchem_stats.pt") if arm_root else None,
        (root / "fp2d_v6_nonchiral.pt") if root else None,
        (root.parent.parent / "data" / "cache" / "fp2d_v6_nonchiral.pt") if (root and root.parent.parent.exists()) else None,
    ])

    return ResolvedModelBundle(
        root_dir=root,
        hf_repo=resolved_repo,
        stage1_dir=res_s1,
        stage1b_bundle=res_s1b,
        stage1_warmstart=res_ws,
        stage2_checkpoint=res_s2,
        stage3_checkpoint=res_s3,
        tfidf_path=res_tfidf,
        fp2d_meta_path=res_fp2d,
    )


# ---------------------------------------------------------------------------
# Optional Lazy Live Encoders (MACE-OFF 3D Equivariant + Multi-Stream Assay)
# ---------------------------------------------------------------------------

class LiveMace3DEncoder:
    """Optional lazy single-molecule MACE-OFF equivariant 3D encoder with LRU cache.

    Enables full 3D quantum `mace_l0`/`mace_l1`/`mace_l2` features at serving time (required for
    live 589 nm optical rotation `chidek_optical` and the extra +8–9% MACE stereo-cliff boost).
    Automatically runs MACE on CPU `float32` on Apple Silicon MPS (since MACE checkpoints use
    float64 weights) and CUDA on NVIDIA GPUs. Cleanly reports unavailable if `mace-torch` is not installed.
    """

    def __init__(
        self,
        *,
        model_variant: str = "off23_large",
        device_pref: str = "auto",
        max_cache_items: int = 512,
    ) -> None:
        self.model_variant = model_variant
        self.device_pref = device_pref
        self.max_cache_items = int(max_cache_items)
        self._calc: Optional[Any] = None
        self._model: Optional[torch.nn.Module] = None
        self._layout: Optional[Dict[str, Any]] = None
        self._dev: str = "cpu"
        self._load_error: Optional[str] = None
        self._cache: OrderedDict[str, Dict[str, torch.Tensor]] = OrderedDict()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False
        try:
            import mace.calculators as mace_calcs
            from quvis_pharm.encoders import _parse_mace_irrep_layout

            pref = (self.device_pref or "auto").strip().lower()
            if pref.startswith("cuda") and torch.cuda.is_available():
                self._dev = "cuda"
            elif pref == "auto" and torch.cuda.is_available():
                self._dev = "cuda"
            else:
                # MACE checkpoints contain float64 weights -> CPU float32 on Mac Studio MPS / CPU!
                self._dev = "cpu"

            v = self.model_variant.lower().strip()
            size = "large" if "large" in v else ("medium" if "medium" in v else "small")
            self._calc = mace_calcs.mace_off(model=size, device=self._dev, default_dtype="float32")
            self._model = self._calc.models[0]
            self._model.eval()
            self._layout = _parse_mace_irrep_layout(self._model)
            logger.info("Loaded live MACE-OFF (%s) on %s for 3D equivariant serving.", size, self._dev)
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.info("Live MACE-OFF unavailable (%s); continuing with pure 3D geometry + 2D.", self._load_error)
            return False

    @staticmethod
    def _geom_cache_key(mol_dict: Dict[str, Any]) -> str:
        z_arr = mol_dict["z"].detach().cpu().numpy().astype(np.int64, copy=False)
        pos_arr = mol_dict["pos"].detach().cpu().numpy().astype(np.float32, copy=False)
        h = hashlib.blake2b(digest_size=16)
        h.update(z_arr.tobytes())
        h.update(pos_arr.tobytes())
        return h.hexdigest()

    @torch.no_grad()
    def enrich_mol_dict(self, mol_dict: Dict[str, Any], *, mirror_z: bool = False) -> bool:
        """Attach `mace_l0`, `mace_l1`, `mace_l2`, `mace_l0_final`, `energy`, `forces_norm` in-place."""
        if "mace_l1" in mol_dict and mol_dict["mace_l1"] is not None:
            return True
        if "z" not in mol_dict or "pos" not in mol_dict:
            return False
        ckey = self._geom_cache_key(mol_dict)
        if ckey in self._cache:
            cached = self._cache[ckey]
            self._cache.move_to_end(ckey)
            for k, v in cached.items():
                mol_dict[k] = v.clone()
            return True

        if not self._ensure_loaded():
            return False
        assert self._calc is not None and self._model is not None and self._layout is not None

        smi = str(mol_dict.get("smiles") or mol_dict.get("mol_id") or ckey[:10])
        try:
            from ase import Atoms
            from quvis_pharm.encoders import _slice_mace_node_feats

            z_arr = mol_dict["z"].detach().cpu().numpy().astype(np.int64)
            pos_arr = mol_dict["pos"].detach().cpu().numpy().astype(np.float32)
            atoms = Atoms(numbers=z_arr.tolist(), positions=pos_arr)
            single_b = self._calc._atoms_to_batch(atoms)
            if hasattr(single_b, "to"):
                single_b = single_b.to(self._dev)
            raw_dict = single_b.to_dict() if hasattr(single_b, "to_dict") else dict(single_b)
            batch_dict = {
                k: (
                    v.float().to(self._dev)
                    if isinstance(v, torch.Tensor) and v.is_floating_point()
                    else (v.to(self._dev) if isinstance(v, torch.Tensor) else v)
                )
                for k, v in raw_dict.items()
            }
            out = self._model(batch_dict, training=False, compute_force=False)
            nf = out["node_feats"].detach()
            h_l0, h_l1, h_l2, h_final = _slice_mace_node_feats(nf, self._layout)
            e_t = out.get("energy")
            e_val = e_t.detach().float().reshape(()).cpu() if (e_t is not None and e_t.numel() > 0) else torch.tensor(0.0)
            feats: Dict[str, torch.Tensor] = {
                "mace_l0": h_l0.detach().cpu().to(torch.float32),
                "mace_l1": h_l1.detach().cpu().to(torch.float32),
                "mace_l2": h_l2.detach().cpu().to(torch.float32),
                "mace_l0_final": h_final.detach().cpu().to(torch.float32),
                "energy": e_val,
                "forces_norm": torch.zeros((len(z_arr),), dtype=torch.float32),
            }
            for k, v in feats.items():
                mol_dict[k] = v.clone()
            self._cache[ckey] = feats
            while len(self._cache) > self.max_cache_items:
                self._cache.popitem(last=False)
            return True
        except Exception as exc:
            logger.warning("Live MACE extraction failed for %r (%s); skipping MACE enrichment.", smi, exc)
            return False


class AssayStreamEncoderCache:
    """Lazy multi-stream assay text / target protein embedding cache for Stage-1B & Stage-2.

    Supports:
      - `bio` (`mschuh/PubChemDeBERTa`, 768-d, fast even on Apple Silicon CPU/MPS)
      - `esm` (`facebook/esm2_t33_650M_UR50D`, 1280-d, when a protein `target_sequence` is supplied)
      - `llm` (Span-1 `Bioassay: ...` hidden-state mean pool, optionally reusing an already-loaded
        Stage-2 LLM backbone so zero duplicate RAM is consumed!)
    All optional encoders fail gracefully if offline/uninstalled; Stage-1B degrades smoothly via its
    trained 4-stream bounded-simplex dropout masks.
    """

    def __init__(
        self,
        *,
        enable_pubchemdeberta: bool = False,
        enable_esm2: bool = False,
        device_pref: str = "auto",
        max_cache_items: int = 512,
    ) -> None:
        self.enable_pubchemdeberta = bool(enable_pubchemdeberta)
        self.enable_esm2 = bool(enable_esm2)
        self.device_pref = device_pref
        self.max_cache_items = int(max_cache_items)
        self._bio_tok: Optional[Any] = None
        self._bio_model: Optional[torch.nn.Module] = None
        self._bio_err: Optional[str] = None
        self._esm_tok: Optional[Any] = None
        self._esm_model: Optional[torch.nn.Module] = None
        self._esm_err: Optional[str] = None
        self._bio_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._esm_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._llm_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _put_lru(self, store: OrderedDict[str, np.ndarray], key: str, val: np.ndarray) -> None:
        store[key] = val
        store.move_to_end(key)
        while len(store) > self.max_cache_items:
            store.popitem(last=False)

    @torch.no_grad()
    def encode_bio(self, assay_text: str) -> Optional[np.ndarray]:
        txt = (assay_text or "").strip()
        if not txt or not self.enable_pubchemdeberta:
            return None
        if txt in self._bio_cache:
            self._bio_cache.move_to_end(txt)
            return self._bio_cache[txt]
        if self._bio_err is not None:
            return None
        try:
            if self._bio_model is None:
                from transformers import AutoModel, AutoTokenizer

                dev, _ = resolve_serve_device(self.device_pref, workload="tier1")
                self._bio_tok = AutoTokenizer.from_pretrained("mschuh/PubChemDeBERTa")
                self._bio_model = AutoModel.from_pretrained("mschuh/PubChemDeBERTa").to(dev).eval()
                logger.info("Loaded live PubChemDeBERTa assay encoder on %s.", dev)
            dev = next(self._bio_model.parameters()).device
            enc = self._bio_tok(txt, truncation=True, max_length=256, return_tensors="pt").to(dev)
            out = self._bio_model(**enc)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = ((out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)).squeeze(0)
            arr = vec.detach().cpu().numpy().astype(np.float32)
            self._put_lru(self._bio_cache, txt, arr)
            return arr
        except Exception as exc:
            self._bio_err = f"{type(exc).__name__}: {exc}"
            logger.info("Live PubChemDeBERTa unavailable (%s); continuing without bio stream.", self._bio_err)
            return None

    @torch.no_grad()
    def encode_esm2(self, target_sequence: Optional[str]) -> Optional[np.ndarray]:
        seq = (target_sequence or "").strip().upper()
        if not seq or not self.enable_esm2:
            return None
        if seq in self._esm_cache:
            self._esm_cache.move_to_end(seq)
            return self._esm_cache[seq]
        if self._esm_err is not None:
            return None
        try:
            if self._esm_model is None:
                from transformers import AutoModel, AutoTokenizer

                dev, _ = resolve_serve_device(self.device_pref, workload="tier1")
                self._esm_tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
                self._esm_model = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D").to(dev).eval()
                logger.info("Loaded live ESM-2 target encoder on %s.", dev)
            dev = next(self._esm_model.parameters()).device
            enc = self._esm_tok(seq[:1022], truncation=True, max_length=1024, return_tensors="pt").to(dev)
            out = self._esm_model(**enc)
            hs = out.last_hidden_state.float()
            # Mean-pool residue tokens (skip BOS/EOS when length >= 3)
            vec = hs[0, 1:-1].mean(dim=0) if hs.shape[1] >= 3 else hs[0].mean(dim=0)
            arr = vec.detach().cpu().numpy().astype(np.float32)
            self._put_lru(self._esm_cache, seq, arr)
            return arr
        except Exception as exc:
            self._esm_err = f"{type(exc).__name__}: {exc}"
            logger.info("Live ESM-2 unavailable (%s); continuing without ESM-2 stream.", self._esm_err)
            return None

    @torch.no_grad()
    def encode_llm_from_loaded_stage2(
        self, assay_text: str, stage2_engine: Optional["QuVisStage2LLMEngine"]
    ) -> Optional[np.ndarray]:
        """Extract Span-1 LLM assay embedding ONLY if Stage-2 LLM is already resident in memory."""
        txt = (assay_text or "").strip()
        if not txt or stage2_engine is None or not stage2_engine.is_loaded:
            return None
        if txt in self._llm_cache:
            self._llm_cache.move_to_end(txt)
            return self._llm_cache[txt]
        arr = stage2_engine.encode_assay_span1(txt)
        if arr is not None:
            self._put_lru(self._llm_cache, txt, arr)
        return arr


# ---------------------------------------------------------------------------
# RDKit 3D / Stereoisomer Helpers
# ---------------------------------------------------------------------------

def enumerate_stereoisomers_smiles(smiles: str, max_isomers: int = 8) -> List[str]:
    """Enumerate fully-defined 3D stereoisomers from a racemic or partially specified SMILES."""
    from rdkit import Chem
    try:
        from rdkit.Chem.rdEnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions
    except ImportError:
        from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    opts = StereoEnumerationOptions(tryEmbedding=False, unique=True, maxIsomers=int(max_isomers))
    isomers = list(EnumerateStereoisomers(mol, options=opts))
    if not isomers:
        return [Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)]
    return [Chem.MolToSmiles(m, canonical=True, isomericSmiles=True) for m in isomers]


def classify_stereoisomer_pair(smiles_a: str, smiles_b: str, sdf_a: Optional[str] = None) -> Tuple[str, bool]:
    """Rigorously classify `(smiles_a, smiles_b)` as enantiomer / diastereomer / racemic_vs_defined / identical / distinct_connectivity."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    m_a = Chem.MolFromSmiles(smiles_a)
    m_b = Chem.MolFromSmiles(smiles_b)
    if m_a is None or m_b is None:
        return "invalid_smiles", False
    can_a = Chem.MolToSmiles(m_a, isomericSmiles=False, canonical=True)
    can_b = Chem.MolToSmiles(m_b, isomericSmiles=False, canonical=True)
    iso_a = Chem.MolToSmiles(m_a, isomericSmiles=True, canonical=True)
    iso_b = Chem.MolToSmiles(m_b, isomericSmiles=True, canonical=True)
    if can_a != can_b:
        return "distinct_connectivity", False
    if iso_a == iso_b:
        return "identical", False

    # Reject partially unassigned/racemic vs defined pairs (never confuse with true stereoisomers)
    ch_a = Chem.FindMolChiralCenters(m_a, includeUnassigned=True, useLegacyImplementation=False)
    ch_b = Chem.FindMolChiralCenters(m_b, includeUnassigned=True, useLegacyImplementation=False)
    un_a = sum(1 for _, tag in ch_a if tag == "?")
    un_b = sum(1 for _, tag in ch_b if tag == "?")
    if (un_a > 0) != (un_b > 0) or (un_a != un_b):
        return "racemic_vs_defined", False

    if sdf_a:
        m_mir = Chem.MolFromMolBlock(sdf_a, removeHs=False)
        if m_mir is not None and m_mir.GetNumConformers() > 0:
            c_mir = m_mir.GetConformer(0)
            for idx_m in range(m_mir.GetNumAtoms()):
                pt = c_mir.GetAtomPosition(idx_m)
                c_mir.SetAtomPosition(idx_m, Point3D(float(pt.x), float(pt.y), float(-pt.z)))
            Chem.AssignStereochemistryFrom3D(m_mir, replaceExistingTags=True)
            iso_mir = Chem.MolToSmiles(Chem.RemoveHs(m_mir), isomericSmiles=True, canonical=True)
            if iso_mir == iso_b:
                return "enantiomer", True
            return "diastereomer", False

    # Fast exact 2D tetrahedral inversion check when `sdf_a` is not provided (e.g., auto-routing):
    # Invert all CW/CCW tetrahedral chiral tags on `m_a` while preserving E/Z double-bond stereochemistry!
    m_inv = Chem.Mol(m_a)
    n_inverted = 0
    for atom in m_inv.GetAtoms():
        ct = atom.GetChiralTag()
        if ct == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW:
            atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW)
            n_inverted += 1
        elif ct == Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW:
            atom.SetChiralTag(Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW)
            n_inverted += 1
    if n_inverted > 0:
        iso_inv = Chem.MolToSmiles(m_inv, isomericSmiles=True, canonical=True)
        if iso_inv == iso_b:
            return "enantiomer", True
    return "diastereomer", False


def build_chiral_mol_dict_from_smiles(
    smiles: str,
    *,
    num_confs: int = 8,
    seed: int = 42,
    mirror_z: bool = False,
    physchem_median: Optional[np.ndarray] = None,
    physchem_scale: Optional[np.ndarray] = None,
    live_mace: Optional[LiveMace3DEncoder] = None,
) -> Tuple[Dict[str, Any], str]:
    """Generate deterministic `K`-conformer 3D coordinates + K=8 chiral descriptors + SDF block."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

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

    # Build SDF block from primary conformer for 3Dmol.js display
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

    # Empty `mol_id` disables training-only id()-keyed static caches inside LocalChiral3DMatcherV2
    # so long-running daemons never accumulate unbounded tensor entries or suffer id()-reuse collisions!
    mol_dict: Dict[str, Any] = {
        "mol_id": "",
        "smiles": smiles,
        "canonical_smiles": non_iso,
        "z": torch.from_numpy(z_arr),
        "pos": torch.from_numpy(pos0),
        "fp_2d": torch.from_numpy(fp_full),
        "chiral_k8": desc,
        **desc,
    }
    if live_mace is not None:
        live_mace.enrich_mol_dict(mol_dict, mirror_z=mirror_z)
    return mol_dict, sdf_block


def _load_stage1_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[Stage1DualEncoderModel, Dict[str, torch.Tensor]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ck["model_config"])
    d_h = int(ck.get("d_hidden") or 256)
    m = Stage1DualEncoderModel(cfg, d_hidden=d_h)
    m.load_state_dict(ck["model_state"], strict=False)
    m.to(device).eval()
    rl_raw = ck.get("reflib") or {}
    rl = {k: v.to(device) for k, v in rl_raw.items() if isinstance(v, torch.Tensor)}
    return m, rl


def _load_tfidf_and_fp2d_stats(
    tfidf_path: Optional[Path],
    fp2d_meta_path: Optional[Path],
) -> Tuple[Optional[AssayTfidfVectorizer], Optional[np.ndarray], Optional[np.ndarray]]:
    tfidf: Optional[AssayTfidfVectorizer] = None
    p_med: Optional[np.ndarray] = None
    p_scale: Optional[np.ndarray] = None
    if tfidf_path and Path(tfidf_path).exists():
        blob = torch.load(tfidf_path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "idf" in blob:
            tfidf = AssayTfidfVectorizer.from_state_dict(blob)
    if fp2d_meta_path and Path(fp2d_meta_path).exists():
        blob = torch.load(fp2d_meta_path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict):
            raw_med = blob.get("physchem_median")
            raw_scl = blob.get("physchem_scale")
            if isinstance(raw_med, torch.Tensor):
                p_med = raw_med.detach().cpu().numpy().astype(np.float32)
            elif isinstance(raw_med, np.ndarray):
                p_med = raw_med.astype(np.float32)
            if isinstance(raw_scl, torch.Tensor):
                p_scale = raw_scl.detach().cpu().numpy().astype(np.float32)
            elif isinstance(raw_scl, np.ndarray):
                p_scale = raw_scl.astype(np.float32)
    return tfidf, p_med, p_scale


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
        self.device, _ = resolve_serve_device(device_pref, workload="tier1")
        self.fold_models: List[Stage1DualEncoderModel] = []
        self.fold_reflibs: List[Dict[str, torch.Tensor]] = []
        self.lgb_rank_models: List[Any] = []
        self.lgb_bce_models: List[Any] = []
        self.outer_cca: List[Dict[str, Any]] = []
        self.calibration: Dict[str, float] = {
            "w_rank": 0.0,
            "w_bce": 0.0,
            "beta_cal": 1.0,
            "b_cal": 0.0,
            "gamma_chiral": 0.0,
        }
        self.tfidf, self.physchem_median, self.physchem_scale = _load_tfidf_and_fp2d_stats(
            tfidf_path, fp2d_meta_path
        )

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
                m, rl = _load_stage1_checkpoint(cp, self.device)
                self.fold_models.append(m)
                self.fold_reflibs.append(rl)

        if stage1b_bundle and Path(stage1b_bundle).exists():
            import lightgbm as lgb

            # On macOS (Apple Silicon), LightGBM's libomp collides with PyTorch's bundled libomp
            # during parallel tree parsing (`LGBM_BoosterLoadModelFromString` on >=50 trees).
            # Pinning LightGBM to 1 thread BEFORE constructing Booster avoids SIGSEGV with zero env vars!
            if sys.platform == "darwin":
                try:
                    lgb.basic._LIB.LGBM_SetMaxThreads(1)
                except Exception:
                    pass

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

    @property
    def has_stage1b(self) -> bool:
        return bool(self.fold_models and self.outer_cca and self.lgb_rank_models and self.lgb_bce_models)

    def _featurize_smiles_2d(self, smiles_list: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        N = len(smiles_list)
        fp_dim = int(self.fold_models[0].cfg.feature_dims.fp2d_dim) if self.fold_models else FP2D_V6_DIM
        X_fp = np.zeros((N, fp_dim), dtype=np.float32)
        has_2d = np.zeros((N,), dtype=np.float32)
        for i, smi in enumerate(smiles_list):
            fp_r, phys_r, canon_ni = compute_fp2d_v6_raw(smi)
            if not canon_ni:
                continue  # Invalid SMILES MUST remain has_2d=0.0 (never shift zeros by physchem_median!)
            if self.physchem_median is not None and self.physchem_scale is not None:
                phys_s = apply_physchem_robust_stats(phys_r[None, :], self.physchem_median, self.physchem_scale)[0]
            else:
                phys_s = np.clip(phys_r, -10.0, 10.0)
            vec = np.concatenate([fp_r, phys_s], axis=0)
            n_c = min(len(vec), fp_dim)
            X_fp[i, :n_c] = vec[:n_c]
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
        chunk_size: int = 2048,
    ) -> List[Dict[str, Any]]:
        """Score & rank `1..100,000` compounds against `assay_text` (`n_a = 1` safe via `RefLib-Z`!)."""
        N = len(smiles_list)
        if N == 0:
            return []
        if not self.fold_models:
            _, has_2d = self._featurize_smiles_2d(smiles_list)
            rows = []
            for i, smi in enumerate(smiles_list):
                rows.append(
                    {
                        "rank": i + 1,
                        "smiles": smi,
                        "valid_smiles": bool(has_2d[i] > 0.5),
                        "activity_prob": 0.5,
                        "logit": 0.0,
                        "reflib_zscore": 0.0,
                        "reflib_percentile": 50.0,
                        "pred_pact": 6.5,
                        "mode": "untrained_fallback",
                    }
                )
            return rows

        # Process large virtual screening libraries in memory-safe chunks (prevents multi-GB allocation on 100k SMILES)
        step = max(1, int(chunk_size))
        all_logits = np.zeros((N,), dtype=np.float32)
        all_refz = np.zeros((N,), dtype=np.float32)
        all_pct = np.full((N,), 0.5, dtype=np.float32)
        all_pact = np.full((N,), 6.5, dtype=np.float32)
        all_valid = np.zeros((N,), dtype=bool)

        bow_dim = int(self.fold_models[0].cfg.feature_dims.assay_bow_dim)
        if self.tfidf is not None and self.tfidf.dim == bow_dim:
            h_bow = torch.from_numpy(self.tfidf.transform(assay_text)).unsqueeze(0).to(self.device)
        else:
            from quvis_pharm.baselines import compute_hashed_assay_bow

            h_bow = torch.from_numpy(compute_hashed_assay_bow(assay_text, dim=bow_dim)).unsqueeze(0).to(self.device)
        has_bow_f = 1.0 if float(h_bow.detach().abs().max().item()) > 0.0 else 0.0

        w_r = float(self.calibration.get("w_rank", 0.0))
        w_b = float(self.calibration.get("w_bce", 0.0))
        beta_c = float(self.calibration.get("beta_cal", 1.0))
        b_c = float(self.calibration.get("b_cal", 0.0))

        for start in range(0, N, step):
            end = min(N, start + step)
            sub_smis = smiles_list[start:end]
            B_c = len(sub_smis)
            X_fp, has_2d = self._featurize_smiles_2d(sub_smis)
            all_valid[start:end] = has_2d > 0.5

            fp_t = torch.from_numpy(X_fp).to(self.device)
            h2_t = torch.from_numpy(has_2d).to(self.device)
            z_m0e = torch.zeros((B_c, 960), device=self.device)
            z_m0o = torch.zeros((B_c, 64), device=self.device)
            z_mmeta = torch.zeros((B_c, 2), device=self.device)
            z_eh = torch.zeros((B_c, 16), device=self.device)
            z_a0e = torch.zeros((B_c, 512), device=self.device)
            z_asc = torch.zeros((B_c, 7), device=self.device)
            z_0 = torch.zeros((B_c,), device=self.device)

            fold_logits: List[np.ndarray] = []
            fold_refz: List[np.ndarray] = []
            fold_pct: List[np.ndarray] = []
            fold_pact: List[np.ndarray] = []

            for k, m in enumerate(self.fold_models):
                uni_d = int(getattr(m.packer, "v6_unimol_pool_dim", 0) or m.cfg.feature_dims.unimol_pool_dim or 1536)
                z_uni = torch.zeros((B_c, uni_d), device=self.device)
                dual = m.packer.forward_pooled_tensors(
                    fp2d=fp_t, has_2d=h2_t,
                    mace_0e=z_m0e, mace_meta_0e=z_mmeta, elem_hist=z_eh, has_mace=z_0, mace_0o=z_m0o,
                    aim_0e=z_a0e, aim_scalars=z_asc, has_aim=z_0,
                    unimol_0e=z_uni, has_unimol=z_0,
                    mirror_flip=False, is_zeroed=False, apply_3d_dropout=False, device=self.device,
                )
                if h_llm_vec is not None:
                    raw_l = np.asarray(h_llm_vec, dtype=np.float32).reshape(-1)
                    h_llm_np = np.zeros((1, m.d_hidden), dtype=np.float32)
                    n_l = min(len(raw_l), m.d_hidden)
                    h_llm_np[0, :n_l] = raw_l[:n_l]
                    h_llm = torch.from_numpy(h_llm_np).to(self.device)
                    has_llm_f = 1.0 if float(np.linalg.norm(h_llm_np)) > 1e-6 else 0.0
                else:
                    h_llm = torch.zeros((1, m.d_hidden), device=self.device)
                    has_llm_f = 0.0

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

                za = as_u["z_a_0e"]
                zc = dual["z_c_0e"]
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
                c_llm = (zc @ as_u["u_llm"].T).squeeze(-1) * has_c * has_llm_f
                c_bio = (zc @ as_u["u_bio"].T).squeeze(-1) * has_c * has_bio_f
                c_bow = (zc @ as_u["u_bow"].T).squeeze(-1) * has_c * has_bow_f
                c_esm = (zc @ as_u["u_esm"].T).squeeze(-1) * has_c * has_esm_f

                s_stack = torch.stack([c_llm, c_bio, c_bow, c_esm], dim=-1)
                s_mask = torch.stack(
                    [
                        torch.full_like(has_c, has_llm_f),
                        torch.full_like(has_c, has_bio_f),
                        torch.full_like(has_c, has_bow_f),
                        torch.full_like(has_c, has_esm_f),
                    ],
                    dim=-1,
                )
                s_cnt = s_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
                s_mean = (s_stack * s_mask).sum(dim=-1, keepdim=True) / s_cnt
                stream_std = (
                    torch.sqrt((((s_stack - s_mean).pow(2) * s_mask).sum(dim=-1) / s_cnt.squeeze(-1)).clamp_min(0.0))
                    * has_c
                )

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
                        u3_ref = (
                            rl["u_3d"][r_h3 > 0.5]
                            if (r_h3 is not None and bool((r_h3 > 0.5).any().item()))
                            else rl["u_3d"]
                        )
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

                dr_np = np.zeros((B_c,), dtype=np.float32)
                db_np = np.zeros((B_c,), dtype=np.float32)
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

                    dc_proj = int(proj_k["Wc"].shape[0])
                    fp_for_cca = np.zeros((B_c, dc_proj), dtype=np.float32)
                    nc_fp = min(X_fp.shape[1], dc_proj)
                    fp_for_cca[:, :nc_fp] = X_fp[:, :nc_fp]
                    row_fp_idx = np.where(has_2d > 0.5, np.arange(B_c, dtype=np.int64), -1)
                    X_cca = score_rows_with_cca_projector(
                        proj=proj_k,
                        row_fp_idx=row_fp_idx,
                        row_u_idx=np.zeros((B_c,), dtype=np.int64),
                        fp_table=fp_for_cca,
                        assay_streams_info={"streams": streams_1},
                        is_zeroed=False,
                    )
                    X84 = np.concatenate([X18, X_cca], axis=1)
                    n_lgb_t = 1 if sys.platform == "darwin" else -1
                    dr_np = self.lgb_rank_models[k].predict(X84, raw_score=True, num_threads=n_lgb_t).astype(np.float32)
                    db_np = self.lgb_bce_models[k].predict(X84, raw_score=True, num_threads=n_lgb_t).astype(np.float32)

                cal_logit = np.where(has_2d > 0.5, beta_c * (s_0e_np + w_r * dr_np + w_b * db_np) + b_c, 0.0)
                fold_logits.append(cal_logit)
                fold_refz.append(s_refz)
                fold_pct.append(pct)
                fold_pact.append(np.where(has_2d > 0.5, pact.cpu().numpy() * 1.2 + 6.5, 6.5))

            all_logits[start:end] = np.mean(np.stack(fold_logits, axis=0), axis=0)
            all_refz[start:end] = np.mean(np.stack(fold_refz, axis=0), axis=0)
            all_pct[start:end] = np.mean(np.stack(fold_pct, axis=0), axis=0)
            all_pact[start:end] = np.mean(np.stack(fold_pact, axis=0), axis=0)

        probs = 1.0 / (1.0 + np.exp(-np.clip(all_logits, -30.0, 30.0)))
        # Valid SMILES ranked first by descending logit; invalid SMILES placed safely at the bottom
        sort_keys = np.where(all_valid, all_logits, -1e9)
        order = np.argsort(-sort_keys)
        results: List[Dict[str, Any]] = []
        for rank_i, idx in enumerate(order.tolist(), start=1):
            is_v = bool(all_valid[idx])
            results.append(
                {
                    "rank": rank_i,
                    "smiles": str(smiles_list[idx]),
                    "valid_smiles": is_v,
                    "activity_prob": round(float(probs[idx]), 4) if is_v else 0.5,
                    "logit": round(float(all_logits[idx]), 4) if is_v else 0.0,
                    "reflib_zscore": round(float(all_refz[idx]), 3) if is_v else 0.0,
                    "reflib_percentile": round(float(all_pct[idx]) * 100.0, 1) if is_v else 50.0,
                    "pred_pact": round(float(all_pact[idx]), 2) if is_v else 6.5,
                }
            )
        return results


# ---------------------------------------------------------------------------
# Tier 2 Chiral: Trained 5-Fold + Warm-Start 3D SE(3) Stereoisomer & Optical Engine
# ---------------------------------------------------------------------------

class QuVisChiralEngine:
    """Tier-2 3D `SE(3)` chiral stereoisomer & 589 nm optical comparator with live Mirror-Flip Trust Badge.

    When trained Stage-1 checkpoints (`stage1_dir` 5-fold and/or `stage1_warmstart`) are mounted:
      - Routes exact enantiomers to the trained 5-fold specialist (`68.2%` enantiomer acc, `100%` MCR).
      - Routes diastereomers to the trained warm-start + 5-fold ensemble (`64.1%` stereo cliff acc).
      - Predicts 589.3 nm optical rotation (`+`/`-`) via the trained `chidek_optical` head (`78.3%` acc)
        when MACE 3D equivariant irreps are present (via `live_mace` or precomputed fields).
    When no checkpoints are supplied, operates cleanly as a zero-checkpoint 3D `SE(3)` geometric diagnostic.
    """

    def __init__(
        self,
        *,
        stage1_dir: Optional[Path] = None,
        stage1_warmstart: Optional[Path] = None,
        tfidf_path: Optional[Path] = None,
        fp2d_meta_path: Optional[Path] = None,
        shared_fold_models: Optional[Sequence[Stage1DualEncoderModel]] = None,
        live_mace: Optional[LiveMace3DEncoder] = None,
        device_pref: str = "auto",
    ) -> None:
        self.device, _ = resolve_serve_device(device_pref, workload="tier1")
        self.matcher = LocalChiral3DMatcherV2().to(self.device).eval()
        self.live_mace = live_mace
        self.tfidf, self.physchem_median, self.physchem_scale = _load_tfidf_and_fp2d_stats(
            tfidf_path, fp2d_meta_path
        )

        self.fold_models: List[Stage1DualEncoderModel] = []
        if shared_fold_models is not None:
            self.fold_models = list(shared_fold_models)
            if self.fold_models:
                self.device = next(self.fold_models[0].parameters()).device
                self.matcher = self.matcher.to(self.device)
        elif stage1_dir and Path(stage1_dir).exists():
            s1p = Path(stage1_dir)
            ckpt_paths = [s1p] if s1p.is_file() else (
                sorted(s1p.glob("fold_*/state/best.pt"))
                or ([s1p / "state" / "best.pt"] if (s1p / "state" / "best.pt").exists() else [])
            )
            for cp in ckpt_paths:
                m, _ = _load_stage1_checkpoint(cp, self.device)
                self.fold_models.append(m)

        self.warmstart_model: Optional[Stage1DualEncoderModel] = None
        if stage1_warmstart and Path(stage1_warmstart).exists():
            self.warmstart_model, _ = _load_stage1_checkpoint(Path(stage1_warmstart), self.device)

    @property
    def has_trained_models(self) -> bool:
        return bool(self.fold_models or self.warmstart_model is not None)

    def _encode_bow(self, assay_text: str, bow_dim: int) -> torch.Tensor:
        if self.tfidf is not None and self.tfidf.dim == bow_dim:
            return torch.from_numpy(self.tfidf.transform(assay_text)).unsqueeze(0).to(self.device)
        from quvis_pharm.baselines import compute_hashed_assay_bow

        return torch.from_numpy(compute_hashed_assay_bow(assay_text, dim=bow_dim)).unsqueeze(0).to(self.device)

    def _prepare_assay_tensors(
        self,
        m: Stage1DualEncoderModel,
        assay_text: str,
        *,
        h_llm_vec: Optional[np.ndarray] = None,
        h_bio_vec: Optional[np.ndarray] = None,
        h_esm_vec: Optional[np.ndarray] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if h_llm_vec is not None:
            raw_l = np.asarray(h_llm_vec, dtype=np.float32).reshape(-1)
            h_llm_np = np.zeros((1, m.d_hidden), dtype=np.float32)
            n_l = min(len(raw_l), m.d_hidden)
            h_llm_np[0, :n_l] = raw_l[:n_l]
            h_llm = torch.from_numpy(h_llm_np).to(self.device)
        else:
            h_llm = torch.zeros((1, m.d_hidden), device=self.device)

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
        h_bow = self._encode_bow(assay_text, int(m.cfg.feature_dims.assay_bow_dim))
        return {
            "h_assay": h_llm,
            "assay_bio": h_bio,
            "has_assay_bio": has_bio,
            "assay_bow": h_bow,
            "target_esm2": h_esm,
            "has_target_esm2": has_esm,
        }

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
        h_llm_vec: Optional[np.ndarray] = None,
        h_bio_vec: Optional[np.ndarray] = None,
        h_esm_vec: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Compare stereoisomer pair `(A, B)` strictly from 3D `SE(3)` geometry + live mirror-flip audit!"""
        if not smiles_b:
            iso_list = enumerate_stereoisomers_smiles(smiles_a, max_isomers=4)
            if len(iso_list) < 2:
                return {
                    "error": "No distinct stereoisomers found for input SMILES (molecule appears achiral).",
                    "smiles_a": smiles_a,
                }
            smiles_a, smiles_b = iso_list[0], iso_list[1]

        mol_a, sdf_a = build_chiral_mol_dict_from_smiles(
            smiles_a,
            num_confs=num_confs,
            seed=seed,
            mirror_z=False,
            physchem_median=self.physchem_median,
            physchem_scale=self.physchem_scale,
            live_mace=self.live_mace,
        )
        relation, is_exact_enantiomer = classify_stereoisomer_pair(smiles_a, smiles_b, sdf_a=sdf_a)
        if is_exact_enantiomer:
            mol_b, sdf_b = build_chiral_mol_dict_from_smiles(
                smiles_a,
                num_confs=num_confs,
                seed=seed,
                mirror_z=True,
                physchem_median=self.physchem_median,
                physchem_scale=self.physchem_scale,
                live_mace=self.live_mace,
            )
            mol_b["smiles"] = smiles_b
        else:
            mol_b, sdf_b = build_chiral_mol_dict_from_smiles(
                smiles_b,
                num_confs=num_confs,
                seed=seed + 17,
                mirror_z=False,
                physchem_median=self.physchem_median,
                physchem_scale=self.physchem_scale,
                live_mace=self.live_mace,
            )

        sup_mols: List[Dict[str, Any]] = []
        sup_lbls: List[int] = []
        for si, (s_smi, s_y) in enumerate(support_smiles):
            try:
                sm, _ = build_chiral_mol_dict_from_smiles(
                    s_smi,
                    num_confs=max(4, num_confs // 2),
                    seed=seed + 100 + si,
                    physchem_median=self.physchem_median,
                    physchem_scale=self.physchem_scale,
                    live_mace=self.live_mace,
                )
                sup_mols.append(sm)
                sup_lbls.append(1 if int(s_y) > 0 else 0)
            except Exception:
                continue

        # Select trained specialist models:
        #   - Exact enantiomers -> 5-fold Stage-1 ensemble (68.2% enantiomer acc) if available
        #   - Diastereomers     -> warm-start (64.1% stereo cliff) + 5-fold blend if available
        selected_models: List[Stage1DualEncoderModel] = []
        specialist_used = "untrained_local_chiral_3d"
        if is_exact_enantiomer and self.fold_models:
            selected_models = list(self.fold_models)
            specialist_used = f"stage1_5fold_enantiomer_specialist ({len(selected_models)} folds)"
        elif (not is_exact_enantiomer) and self.warmstart_model is not None:
            selected_models = [self.warmstart_model] + list(self.fold_models)
            specialist_used = f"stage1_warmstart_plus_5fold_diastereomer ({len(selected_models)} models)"
        elif self.fold_models:
            selected_models = list(self.fold_models)
            specialist_used = f"stage1_5fold_chiral ({len(selected_models)} folds)"
        elif self.warmstart_model is not None:
            selected_models = [self.warmstart_model]
            specialist_used = "stage1_warmstart_chiral"

        # Always compute unsigned 3D geometric divergence diagnostics (pair-swap & parity EVEN magnitudes;
        # NEVER negate or sum these into a signed eutomer prediction!)
        q_a = mol_a["q_shell"].float().numpy()
        q_b = mol_b["q_shell"].float().numpy()
        h_ra = mol_a["h_rigid"].float().numpy()
        h_rb = mol_b["h_rigid"].float().numpy()
        geom_div_q = float(np.linalg.norm(q_a - q_b) / (np.linalg.norm(q_a) + np.linalg.norm(q_b) + 1e-6))
        geom_div_h = float(np.linalg.norm(h_ra - h_rb) / (np.linalg.norm(h_ra) + np.linalg.norm(h_rb) + 1e-6))

        # 6-channel SE(3) attribution (strictly from real signed LocalChiral3DMatcherV2 when supports exist!)
        if sup_mols:
            matchers = [
                m.packer.local_chiral_v2
                for m in selected_models
                if getattr(m.packer, "local_chiral_v2", None) is not None
            ] or [self.matcher]
            ch_c_list, ch_m_list, ch_s_list = [], [], []
            for mt in matchers:
                ch_c_list.append(
                    mt.forward_pair(
                        mol_a, mol_b, sup_mols, sup_lbls, [None] * len(sup_lbls), device=self.device, mirror_flip=False
                    ).cpu().numpy()
                )
                ch_m_list.append(
                    mt.forward_pair(
                        mol_a, mol_b, sup_mols, sup_lbls, [None] * len(sup_lbls), device=self.device, mirror_flip=True
                    ).cpu().numpy()
                )
                ch_s_list.append(
                    mt.forward_pair(
                        mol_b, mol_a, sup_mols, sup_lbls, [None] * len(sup_lbls), device=self.device, mirror_flip=False
                    ).cpu().numpy()
                )
            ch_clean = np.mean(np.stack(ch_c_list, axis=0), axis=0)
            ch_mirror = np.mean(np.stack(ch_m_list, axis=0), axis=0)
            ch_swap = np.mean(np.stack(ch_s_list, axis=0), axis=0)
        else:
            ch_clean = np.zeros((6,), dtype=np.float32)
            ch_mirror = np.zeros((6,), dtype=np.float32)
            ch_swap = np.zeros((6,), dtype=np.float32)

        delta_pact_est: Optional[float] = None
        trained_executed = False
        has_signed_context = bool(sup_mols or (("mace_l1" in mol_a) and (h_llm_vec is not None)))
        if selected_models and has_signed_context:
            trained_executed = True
            lg_c, lg_m, lg_s, dp_c = [], [], [], []
            sup_m_arg = [sup_mols] if sup_mols else None
            sup_l_arg = [sup_lbls] if sup_mols else None
            sup_p_arg = [[None] * len(sup_lbls)] if sup_mols else None
            for m in selected_models:
                a_kw = self._prepare_assay_tensors(
                    m, assay_text, h_llm_vec=h_llm_vec, h_bio_vec=h_bio_vec, h_esm_vec=h_esm_vec
                )
                o_c = m.forward_benchmark(
                    "fsmol_stereo_cliff",
                    mol_a=[mol_a],
                    mol_b=[mol_b],
                    support_mols=sup_m_arg,
                    support_labels=sup_l_arg,
                    support_pacts=sup_p_arg,
                    mirror_flip=False,
                    swap_pairs=False,
                    **a_kw,
                )
                o_m = m.forward_benchmark(
                    "fsmol_stereo_cliff",
                    mol_a=[mol_a],
                    mol_b=[mol_b],
                    support_mols=sup_m_arg,
                    support_labels=sup_l_arg,
                    support_pacts=sup_p_arg,
                    mirror_flip=True,
                    swap_pairs=False,
                    **a_kw,
                )
                o_s = m.forward_benchmark(
                    "fsmol_stereo_cliff",
                    mol_a=[mol_a],
                    mol_b=[mol_b],
                    support_mols=sup_m_arg,
                    support_labels=sup_l_arg,
                    support_pacts=sup_p_arg,
                    mirror_flip=False,
                    swap_pairs=True,
                    **a_kw,
                )
                lg_c.append(float(o_c["logits"][0].item()))
                lg_m.append(float(o_m["logits"][0].item()))
                lg_s.append(float(o_s["logits"][0].item()))
                if "delta_pact" in o_c:
                    dp_c.append(float(o_c["delta_pact"][0].item()) * 1.5)
            score_clean = float(np.mean(lg_c))
            score_mirror = float(np.mean(lg_m))
            score_swap = float(np.mean(lg_s))
            if dp_c:
                delta_pact_est = round(float(np.mean(dp_c)), 3)
            swap_antisym_err = max(abs(score_clean + score_swap), float(np.max(np.abs(ch_clean + ch_swap))))
            prob_a_gt_b = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score_clean)))))
        elif sup_mols:
            # Untrained LocalChiral3DMatcherV2 signed 6-channel diagnostic with real supports
            specialist_used = "untrained_local_chiral_3d"
            score_clean = float(np.sum(ch_clean))
            score_mirror = float(np.sum(ch_mirror))
            score_swap = float(np.sum(ch_swap))
            swap_antisym_err = float(np.max(np.abs(ch_clean + ch_swap)))
            prob_a_gt_b = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score_clean)))))
        else:
            # Honest zero-support mode: enantiomer eutomer sign is physically unidentifiable without
            # in-assay support ligands (or MACE+LLM assay conditioning). Never fabricate a preferred isomer!
            specialist_used = "geometric_3d_descriptor_audit_needs_supports"
            score_clean = 0.0
            score_mirror = 0.0
            score_swap = 0.0
            swap_antisym_err = 0.0
            prob_a_gt_b = 0.5

        odd_mag = float(np.max(np.abs(ch_clean[:3])))
        even_mag = float(np.max(np.abs(ch_clean[3:])))
        mirror_flipped_channels = (odd_mag > 1e-4) and (float(np.dot(ch_clean[:3], ch_mirror[:3])) < 0.0)
        mirror_flipped_logit = (abs(score_clean) > 1e-4) and (score_clean * score_mirror < 0.0)
        if not sup_mols and not trained_executed:
            trust_badge = "NEEDS_SUPPORTS_FOR_EUTOMER_SIGN"
        elif mirror_flipped_channels or mirror_flipped_logit:
            trust_badge = "VERIFIED_3D_SE3_CHIRAL"
        elif even_mag > 1e-4:
            trust_badge = "VERIFIED_3D_DIASTEREOMER_SHAPE"
        else:
            trust_badge = "NO_SUPPORT_OR_ACHIRAL_SIGNAL"

        preferred = "A" if score_clean > 1e-6 else ("B" if score_clean < -1e-6 else "TIE_NEED_SUPPORTS")
        out_cmp: Dict[str, Any] = {
            "smiles_a": smiles_a,
            "smiles_b": smiles_b,
            "relation": relation,
            "assay_text": assay_text,
            "n_supports": len(sup_mols),
            "specialist_used": specialist_used,
            "trained_models_loaded": len(selected_models) if trained_executed else 0,
            "has_live_mace": bool("mace_l1" in mol_a),
            "preferred_eutomer": preferred,
            "prob_a_gt_b": round(prob_a_gt_b, 4),
            "delta_pact_est": delta_pact_est,
            "score_clean": round(score_clean, 4),
            "score_mirror_P_neg_I": round(score_mirror, 4),
            "swap_antisymmetry_error": round(swap_antisym_err, 6),
            "mirror_flip_trust_badge": trust_badge,
            "geometric_chirality_divergence_q_shell": round(geom_div_q, 5),
            "geometric_diastereomer_divergence_h_rigid": round(geom_div_h, 5),
            "channels_clean": {name: round(float(v), 5) for name, v in zip(CHIRAL_CHANNEL_NAMES, ch_clean)},
            "channels_mirror": {name: round(float(v), 5) for name, v in zip(CHIRAL_CHANNEL_NAMES, ch_mirror)},
            "sdf_a": sdf_a,
            "sdf_b": sdf_b,
        }
        if not sup_mols and not trained_executed:
            out_cmp["warning"] = (
                "No in-assay support ligands provided: 3D chiral divergence was verified geometrically, "
                "but assigning which enantiomer is the active eutomer requires at least 1 active/inactive support ligand."
            )
        return out_cmp

    @torch.no_grad()
    def predict_optical_rotation(
        self,
        smiles: str,
        *,
        num_confs: int = 8,
        seed: int = 42,
        mol_dict_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Predict 589.3 nm optical rotation sign (`+`/`-`) with live `P = -I` parity verification.

        Requires equivariant MACE 3D irreps (`mace_l0`/`mace_l1`/`mace_l2`) attached via `live_mace`
        or `mol_dict_override` because the `chidek_optical` head reads strictly `0o` pseudoscalars
        computed by `ChiralSE3Scalarizer`. Never fabricates a confident sign when MACE irreps are absent.
        """
        if mol_dict_override is not None:
            mol_d = mol_dict_override
            sdf_str = ""
        else:
            mol_d, sdf_str = build_chiral_mol_dict_from_smiles(
                smiles,
                num_confs=num_confs,
                seed=seed,
                mirror_z=False,
                physchem_median=self.physchem_median,
                physchem_scale=self.physchem_scale,
                live_mace=self.live_mace,
            )

        has_mace = bool(mol_d.get("mace_l1") is not None and mol_d.get("mace_l0") is not None)
        q_shell_norm = float(torch.linalg.vector_norm(mol_d["q_shell"].float()).item()) if "q_shell" in mol_d else 0.0

        # Prefer warm-start (78.3% ChiDeK) + 5-fold (76.7%) ensemble
        models: List[Stage1DualEncoderModel] = []
        if self.warmstart_model is not None:
            models.append(self.warmstart_model)
        models.extend(self.fold_models)

        if not models or not has_mace:
            reason = (
                "No trained Stage-1/Warm-Start checkpoints loaded."
                if not models
                else "Live MACE-OFF 3D equivariant irreps unavailable (install mace-torch and pass --enable-live-mace)."
            )
            return {
                "smiles": smiles,
                "predicted_sign": "UNAVAILABLE",
                "predicted_sign_mirror_P_neg_I": "UNAVAILABLE",
                "prob_plus": 0.5,
                "logit_clean": 0.0,
                "logit_mirror_P_neg_I": 0.0,
                "parity_antisymmetry_error": 0.0,
                "mirror_flip_trust_badge": "NEEDS_MACE_3D_IRREPS" if models else "NO_TRAINED_CHECKPOINT",
                "has_live_mace": has_mace,
                "geometric_chirality_norm_q_shell": round(q_shell_norm, 5),
                "warning": reason,
                "sdf": sdf_str,
            }

        lg_clean: List[float] = []
        lg_mirror: List[float] = []
        for m in models:
            h_zero = torch.zeros((1, m.d_hidden), device=self.device)
            o_c = m.forward_benchmark("chidek_optical", mol_a=[mol_d], h_assay=h_zero, mirror_flip=False)
            o_m = m.forward_benchmark("chidek_optical", mol_a=[mol_d], h_assay=h_zero, mirror_flip=True)
            lg_clean.append(float(o_c["logits"][0].item()))
            lg_mirror.append(float(o_m["logits"][0].item()))

        mean_c = float(np.mean(lg_clean))
        mean_m = float(np.mean(lg_mirror))
        prob_plus = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, mean_c)))))
        sign_c = "+" if mean_c >= 0.0 else "-"
        sign_m = "+" if mean_m >= 0.0 else "-"
        parity_err = abs(mean_c + mean_m)
        flipped = (abs(mean_c) > 1e-4) and (sign_c != sign_m)
        badge = "VERIFIED_3D_QUANTUM_OPTICAL" if flipped else "LOW_OPTICAL_SIGNAL"
        return {
            "smiles": smiles,
            "predicted_sign": sign_c,
            "predicted_sign_mirror_P_neg_I": sign_m,
            "prob_plus": round(prob_plus, 4),
            "logit_clean": round(mean_c, 4),
            "logit_mirror_P_neg_I": round(mean_m, 4),
            "parity_antisymmetry_error": round(parity_err, 6),
            "mirror_flip_trust_badge": badge,
            "has_live_mace": True,
            "specialist_used": f"stage1_warmstart_plus_5fold_optical ({len(models)} models)",
            "geometric_chirality_norm_q_shell": round(q_shell_norm, 5),
            "sdf": sdf_str,
        }


# ---------------------------------------------------------------------------
# Tier 2 LLM: Lazy-Loaded Stage-2 Qwen3.5-9B / 4B + ChemDeepStack Engine
# ---------------------------------------------------------------------------

class QuVisStage2LLMEngine:
    """Lazy-loaded Stage-2 `Qwen3.5-9B`/`4B` + `ChemDeepStack` serving engine.

    Designed for Mac Studio Unified Memory (`mps` `bf16`, ~18 GB for 9B) and NVIDIA GPUs (`cuda`
    `bf16`/`4bit`). Stays completely unloaded (0 GB RAM) until a routed call requests potency
    refinement (`0.718` pAct MAE), Top-K cascade reranking, stereo/optical reranking, or
    natural-language explanation. Call `unload()` anytime to release memory back to macOS/CUDA.
    """

    def __init__(
        self,
        *,
        checkpoint_path: Optional[Path] = None,
        tfidf_path: Optional[Path] = None,
        fp2d_meta_path: Optional[Path] = None,
        live_mace: Optional[LiveMace3DEncoder] = None,
        device_pref: str = "auto",
        dtype_pref: str = "auto",
        load_in_4bit: bool = False,
        max_seq_len: int = 512,
        model_override: Optional[Any] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.device, self.eff_dtype = resolve_serve_device(
            device_pref, workload="stage2_llm", requested_dtype=dtype_pref
        )
        self.load_in_4bit = bool(load_in_4bit and self.device.type == "cuda")
        self.max_seq_len = int(max_seq_len)
        self.live_mace = live_mace
        self.tfidf, self.physchem_median, self.physchem_scale = _load_tfidf_and_fp2d_stats(
            tfidf_path, fp2d_meta_path
        )
        self._model: Optional[Any] = model_override
        self._ckpt_meta: Dict[str, Any] = {}
        self._load_error: Optional[str] = None

    @property
    def is_available(self) -> bool:
        return bool(self._model is not None or (self.checkpoint_path is not None and self.checkpoint_path.exists()))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def preload(self) -> bool:
        """Load Stage-2 checkpoint + base Qwen backbone into memory once."""
        if self._model is not None:
            return True
        if self.checkpoint_path is None or not self.checkpoint_path.exists():
            self._load_error = f"Stage-2 checkpoint not found: {self.checkpoint_path}"
            return False
        try:
            from quvis_pharm.eval_suite import load_model_from_checkpoint

            logger.info(
                "Loading Stage-2 Qwen+ChemDeepStack from %s onto %s (dtype=%s, 4bit=%s)...",
                self.checkpoint_path,
                self.device,
                self.eff_dtype,
                self.load_in_4bit,
            )
            model, ckpt = load_model_from_checkpoint(
                self.checkpoint_path,
                self.device,
                eff_dtype=self.eff_dtype,
                load_in_4bit=self.load_in_4bit,
            )
            self._model = model
            self._ckpt_meta = {
                "llm_name": model.cfg.llm_name,
                "bridge": model.cfg.bridge,
                "step": ckpt.get("step"),
                "device": str(self.device),
                "dtype": self.eff_dtype,
            }
            self._load_error = None
            return True
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to load Stage-2 LLM (%s).", self._load_error)
            return False

    def unload(self) -> None:
        """Release Stage-2 LLM weights from CUDA / Apple Silicon Unified Memory."""
        if self._model is not None:
            del self._model
            self._model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if _mps_is_available() and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                try:
                    torch.mps.empty_cache()
                except Exception:
                    pass
            logger.info("Unloaded Stage-2 LLM weights and freed accelerator cache.")

    def _encode_text(self, text: str) -> List[int]:
        assert self._model is not None
        tok = self._model.tokenizer
        if tok is None:
            return [1]
        ids = tok.encode(text, add_special_tokens=False)
        return list(ids) if ids else [1]

    def _build_batch(
        self,
        *,
        benchmark: str,
        mol_a_list: List[Dict[str, Any]],
        mol_b_list: Optional[List[Optional[Dict[str, Any]]]] = None,
        assay_texts: Sequence[str],
        question_texts: Sequence[str],
        support_mols_list: Optional[List[List[Dict[str, Any]]]] = None,
        support_labels_list: Optional[List[List[int]]] = None,
        h_bio_vec: Optional[np.ndarray] = None,
        h_esm_vec: Optional[np.ndarray] = None,
        is_verifiable: bool = True,
        max_seq_len_override: Optional[int] = None,
    ) -> Dict[str, Any]:
        assert self._model is not None
        B = len(mol_a_list)
        tok = self._model.tokenizer
        pad_id = getattr(tok, "pad_token_id", None) if tok is not None else 0
        eos_id = getattr(tok, "eos_token_id", None) if tok is not None else None
        if isinstance(pad_id, (list, tuple)):
            pad_id = pad_id[0] if pad_id else 0
        if isinstance(eos_id, (list, tuple)):
            eos_id = eos_id[0] if eos_id else None
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        eff_max_len = int(max_seq_len_override or self.max_seq_len)
        prefix_reserve = 36
        budget_text = max(48, eff_max_len - prefix_reserve)
        span1_cap = max(64, eff_max_len - 192)

        s1_seqs, s2_seqs, p_seqs, p_last, ends_tag = [], [], [], [], []
        for i in range(B):
            a_txt = (assay_texts[i] or "").strip()
            q_txt = (question_texts[i] or "").strip()
            s1_ids = self._encode_text(f"Bioassay: {a_txt}\n") if a_txt else []
            s2_suffix = "\nAnswer: <answer>" if is_verifiable else "\nAnswer: "
            s2_ids = self._encode_text(q_txt.rstrip() + s2_suffix) or [1]
            s1_need = min(len(s1_ids), span1_cap) if s1_ids else 0
            if len(s2_ids) + s1_need > budget_text:
                max_s2 = max(16, budget_text - s1_need)
                if is_verifiable:
                    s2_ids = s2_ids[-max_s2:]
                else:
                    # Preserve BOTH front context_summary (Tier-1 evidence!) AND trailing Question + "\nAnswer: "
                    h_k = max(8, int(max_s2 * 0.65))
                    t_k = max(1, max_s2 - h_k)
                    s2_ids = s2_ids[:h_k] + s2_ids[-t_k:]
            max_s1 = min(span1_cap, max(s1_need, budget_text - len(s2_ids)))
            if len(s1_ids) > max_s1:
                h_keep = max(8, int(max_s1 * 0.75))
                t_keep = max(0, max_s1 - h_keep)
                s1_ids = s1_ids[:h_keep] + (s1_ids[-t_keep:] if t_keep > 0 else [])
            p_ids = s1_ids + s2_ids
            s1_seqs.append(s1_ids)
            s2_seqs.append(s2_ids)
            p_seqs.append(p_ids)
            p_last.append(max(len(p_ids) - 1, 0))
            ends_tag.append(bool(is_verifiable))

        max_s1 = max(max((len(s) for s in s1_seqs), default=0), 1)
        max_s2 = max(max((len(s) for s in s2_seqs), default=0), 1)
        max_p = max(max((len(s) for s in p_seqs), default=0), 1)

        span1_ids = torch.full((B, max_s1), int(pad_id), dtype=torch.long)
        span1_lens = torch.tensor([len(s) for s in s1_seqs], dtype=torch.long)
        span2_ids = torch.full((B, max_s2), int(pad_id), dtype=torch.long)
        span2_lens = torch.tensor([len(s) for s in s2_seqs], dtype=torch.long)
        input_ids = torch.full((B, max_p), int(pad_id), dtype=torch.long)
        attn_mask = torch.zeros((B, max_p), dtype=torch.long)
        for i in range(B):
            if s1_seqs[i]:
                span1_ids[i, : len(s1_seqs[i])] = torch.tensor(s1_seqs[i], dtype=torch.long)
            if s2_seqs[i]:
                span2_ids[i, : len(s2_seqs[i])] = torch.tensor(s2_seqs[i], dtype=torch.long)
            input_ids[i, : len(p_seqs[i])] = torch.tensor(p_seqs[i], dtype=torch.long)
            attn_mask[i, : len(p_seqs[i])] = 1

        # Assay BoW + optional bio / ESM-2 streams
        bow_dim = int(self._model.cfg.feature_dims.assay_bow_dim)
        bow_rows = []
        for a_txt in assay_texts:
            if self.tfidf is not None and self.tfidf.dim == bow_dim:
                bow_rows.append(self.tfidf.transform(a_txt))
            else:
                from quvis_pharm.baselines import compute_hashed_assay_bow

                bow_rows.append(compute_hashed_assay_bow(a_txt, dim=bow_dim))
        assay_bow = torch.from_numpy(np.stack(bow_rows, axis=0)).float()

        batch: Dict[str, Any] = {
            "mol_a": mol_a_list,
            "mol_b": mol_b_list,
            "benchmarks": [benchmark] * B,
            "smiles": [str(m.get("canonical_smiles") or m.get("smiles") or "") for m in mol_a_list],
            "assay_texts": list(assay_texts),
            "span1_ids": span1_ids,
            "span1_lens": span1_lens,
            "span2_ids": span2_ids,
            "span2_lens": span2_lens,
            "input_ids": input_ids,
            "attention_mask": attn_mask,
            "prompt_input_ids": input_ids,
            "prompt_attention_mask": attn_mask,
            "prompt_last_idx": torch.tensor(p_last, dtype=torch.long),
            "prompt_ends_with_answer_tag": ends_tag,
            "assay_bow": assay_bow,
        }
        if support_mols_list is not None:
            batch["support_mols"] = support_mols_list
            batch["support_labels"] = support_labels_list or [[] for _ in range(B)]
            batch["support_pacts"] = [[None] * len(sl) for sl in batch["support_labels"]]
        if h_bio_vec is not None:
            bio_t = torch.from_numpy(np.asarray(h_bio_vec, dtype=np.float32)).reshape(1, -1).expand(B, -1).clone()
            batch["assay_bio"] = bio_t
            batch["has_assay_bio"] = torch.ones((B,), dtype=torch.bool)
        if h_esm_vec is not None:
            esm_t = torch.from_numpy(np.asarray(h_esm_vec, dtype=np.float32)).reshape(1, -1).expand(B, -1).clone()
            batch["target_esm2"] = esm_t
            batch["has_target_esm2"] = torch.ones((B,), dtype=torch.bool)
        return batch

    @torch.no_grad()
    def encode_assay_span1(self, assay_text: str) -> Optional[np.ndarray]:
        """Extract frozen base-LLM Span-1 mean-pooled embedding (LoRA adapters disabled to match Stage-1 training!)."""
        if self._model is None or getattr(self._model, "llm", None) is None:
            return None
        from contextlib import nullcontext

        try:
            ids = self._encode_text(f"Bioassay: {assay_text.strip()}\n")
            span1_cap = max(64, self.max_seq_len - 192)
            if len(ids) > span1_cap:
                h_k = max(8, int(span1_cap * 0.75))
                ids = ids[:h_k] + ids[-(span1_cap - h_k) :]
            dev = next(self._model.heads.parameters()).device
            inp = torch.tensor([ids], dtype=torch.long, device=dev)
            mask = torch.ones_like(inp)
            self._model.clear_bridge_context()
            backbone, _ = self._model._get_backbone_and_lm_head()
            target_mod = backbone if backbone is not None else self._model.llm
            llm_obj = self._model.llm
            ctx = llm_obj.disable_adapter() if hasattr(llm_obj, "disable_adapter") else nullcontext()
            with ctx:
                out = target_mod(input_ids=inp, attention_mask=mask, use_cache=False, output_hidden_states=False)
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            return hs[0].float().mean(dim=0).detach().cpu().numpy().astype(np.float32)
        except Exception as exc:
            logger.debug("Span-1 extraction from Stage-2 LLM skipped (%s).", exc)
            return None

    @torch.no_grad()
    def score_potency(
        self,
        assay_text: str,
        smiles_list: Sequence[str],
        *,
        prompt_mode: str = "with_smiles",
        num_confs: int = 4,
        seed: int = 42,
        h_bio_vec: Optional[np.ndarray] = None,
        h_esm_vec: Optional[np.ndarray] = None,
        generate_rationale: bool = False,
        max_new_tokens: int = 64,
        microbatch_size: int = 8,
    ) -> List[Dict[str, Any]]:
        """Score small finalist set with Stage-2 `Qwen3.5-9B` (`0.718` pAct MAE) in OOM-safe microbatches."""
        if not smiles_list:
            return []
        if not self.preload():
            raise RuntimeError(f"Stage-2 LLM unavailable: {self._load_error}")
        assert self._model is not None

        rows: List[Dict[str, Any]] = []
        mb = max(1, int(microbatch_size))
        for start in range(0, len(smiles_list), mb):
            sub_smis = smiles_list[start : start + mb]
            mol_dicts: List[Dict[str, Any]] = []
            q_texts: List[str] = []
            for loc_idx, smi in enumerate(sub_smis):
                md, _ = build_chiral_mol_dict_from_smiles(
                    smi,
                    num_confs=num_confs,
                    seed=seed + start + loc_idx,
                    physchem_median=self.physchem_median,
                    physchem_scale=self.physchem_scale,
                    live_mace=self.live_mace,
                )
                mol_dicts.append(md)
                non_iso = str(md.get("canonical_smiles") or smi)
                if prompt_mode == "blind":
                    q_texts.append(
                        "Using both the biological assay description and the 3D quantum/chiral molecular embeddings, "
                        "predict whether this compound is Active or Inactive in this assay. Answer Active or Inactive."
                    )
                else:
                    q_texts.append(
                        f"Compound (non-isomeric SMILES: {non_iso}). "
                        f"Using both the biological assay description and the 3D quantum/chiral molecular embeddings, "
                        f"predict whether this compound is Active or Inactive in this assay. Answer Active or Inactive."
                    )

            batch = self._build_batch(
                benchmark="fsmol_zeroshot",
                mol_a_list=mol_dicts,
                assay_texts=[assay_text] * len(mol_dicts),
                question_texts=q_texts,
                h_bio_vec=h_bio_vec,
                h_esm_vec=h_esm_vec,
                is_verifiable=True,
            )
            try:
                out = self._model(batch, perturb_mode="none", mirror_flip=False)
                bpred = out["preds_by_benchmark"]["fsmol_zeroshot"]
                logits_np = bpred["logits"].detach().float().cpu().numpy()
                pacts_np = bpred["pact"].detach().float().cpu().numpy() * 1.2 + 6.5
                probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -30.0, 30.0)))

                gen_texts: Optional[List[str]] = None
                if generate_rationale and hasattr(self._model, "generate_text"):
                    gen_texts = list(
                        self._model.generate_text(
                            batch, max_new_tokens=int(max_new_tokens), do_sample=False
                        )
                    )
            finally:
                if hasattr(self._model, "clear_bridge_context"):
                    self._model.clear_bridge_context()

            for loc_idx, smi in enumerate(sub_smis):
                row: Dict[str, Any] = {
                    "smiles": str(smi),
                    "stage2_activity_prob": round(float(probs_np[loc_idx]), 4),
                    "stage2_logit": round(float(logits_np[loc_idx]), 4),
                    "stage2_pred_pact": round(float(pacts_np[loc_idx]), 2),
                    "stage2_pred_label": "Active" if float(logits_np[loc_idx]) >= 0.0 else "Inactive",
                }
                if gen_texts is not None and loc_idx < len(gen_texts):
                    row["stage2_generation"] = str(gen_texts[loc_idx]).strip()
                rows.append(row)
        return rows

    @torch.no_grad()
    def compare_stereoisomers(
        self,
        smiles_a: str,
        smiles_b: str,
        *,
        assay_text: str = "",
        support_smiles: Sequence[Tuple[str, int]] = (),
        num_confs: int = 8,
        seed: int = 42,
        h_bio_vec: Optional[np.ndarray] = None,
        h_esm_vec: Optional[np.ndarray] = None,
        generate_rationale: bool = False,
        max_new_tokens: int = 64,
    ) -> Dict[str, Any]:
        """Score stereoisomer pair `(A, B)` with Stage-2 `Qwen3.5-9B` (`0.655` AUROC) + live `P = -I` audit."""
        if not self.preload():
            raise RuntimeError(f"Stage-2 LLM unavailable: {self._load_error}")
        assert self._model is not None

        mol_a, sdf_a = build_chiral_mol_dict_from_smiles(
            smiles_a,
            num_confs=num_confs,
            seed=seed,
            mirror_z=False,
            physchem_median=self.physchem_median,
            physchem_scale=self.physchem_scale,
            live_mace=self.live_mace,
        )
        relation, is_en = classify_stereoisomer_pair(smiles_a, smiles_b, sdf_a=sdf_a)
        mol_b, _ = build_chiral_mol_dict_from_smiles(
            smiles_a if is_en else smiles_b,
            num_confs=num_confs,
            seed=seed if is_en else seed + 17,
            mirror_z=is_en,
            physchem_median=self.physchem_median,
            physchem_scale=self.physchem_scale,
            live_mace=self.live_mace,
        )
        mol_b["smiles"] = smiles_b

        sup_mols, sup_lbls = [], []
        for si, (s_smi, s_y) in enumerate(support_smiles):
            try:
                sm, _ = build_chiral_mol_dict_from_smiles(
                    s_smi,
                    num_confs=max(4, num_confs // 2),
                    seed=seed + 100 + si,
                    physchem_median=self.physchem_median,
                    physchem_scale=self.physchem_scale,
                    live_mace=self.live_mace,
                )
                sup_mols.append(sm)
                sup_lbls.append(1 if int(s_y) > 0 else 0)
            except Exception:
                continue

        # Match training Span-1 support suffix (`| Support ligands (K): ...`) when supports exist
        eff_assay = assay_text.strip()
        if sup_lbls:
            n_pos = sum(1 for y in sup_lbls if y > 0)
            n_neg = len(sup_lbls) - n_pos
            sup_note = f"Support ligands ({len(sup_lbls)}): {n_pos} active, {n_neg} inactive."
            eff_assay = f"{eff_assay} | {sup_note}" if eff_assay else sup_note

        non_iso = str(mol_a.get("canonical_smiles") or smiles_a)
        q_txt = (
            f"Stereoisomers A and B share identical 2D connectivity (non-isomeric SMILES: {non_iso}) "
            f"but differ in 3D stereochemistry ({relation} pair). "
            f"Which stereoisomer (A or B) is the active eutomer in this assay? Answer A or B."
        )
        batch = self._build_batch(
            benchmark="fsmol_stereo_cliff",
            mol_a_list=[mol_a],
            mol_b_list=[mol_b],
            assay_texts=[eff_assay],
            question_texts=[q_txt],
            support_mols_list=[sup_mols] if sup_mols else None,
            support_labels_list=[sup_lbls] if sup_mols else None,
            h_bio_vec=h_bio_vec,
            h_esm_vec=h_esm_vec,
            is_verifiable=True,
        )
        try:
            o_c = self._model(batch, perturb_mode="none", mirror_flip=False, swap_pairs=False)
            o_m = self._model(batch, perturb_mode="none", mirror_flip=True, swap_pairs=False)
            o_s = self._model(batch, perturb_mode="none", mirror_flip=False, swap_pairs=True)
            bc = o_c["preds_by_benchmark"]["fsmol_stereo_cliff"]
            bm = o_m["preds_by_benchmark"]["fsmol_stereo_cliff"]
            bs = o_s["preds_by_benchmark"]["fsmol_stereo_cliff"]
            lg_c = float(bc["logits"][0].item())
            lg_m = float(bm["logits"][0].item())
            lg_s = float(bs["logits"][0].item())
            dp_est = round(float(bc["delta_pact"][0].item()) * 1.5, 3) if "delta_pact" in bc else None
            gen_txt = None
            if generate_rationale and hasattr(self._model, "generate_text"):
                gen_list = self._model.generate_text(batch, max_new_tokens=int(max_new_tokens), do_sample=False)
                gen_txt = str(gen_list[0]).strip() if gen_list else None
        finally:
            if hasattr(self._model, "clear_bridge_context"):
                self._model.clear_bridge_context()

        prob_a = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg_c)))))
        out: Dict[str, Any] = {
            "specialist_used": "stage2_qwen_chem_deepstack",
            "relation": relation,
            "preferred_eutomer": "A" if lg_c > 1e-6 else ("B" if lg_c < -1e-6 else "TIE"),
            "prob_a_gt_b": round(prob_a, 4),
            "delta_pact_est": dp_est,
            "score_clean": round(lg_c, 4),
            "score_mirror_P_neg_I": round(lg_m, 4),
            "swap_antisymmetry_error": round(abs(lg_c + lg_s), 6),
            "mirror_flipped": bool(abs(lg_c) > 1e-4 and (lg_c * lg_m < 0.0)),
        }
        if gen_txt is not None:
            out["stage2_generation"] = gen_txt
        return out

    @torch.no_grad()
    def predict_optical_rotation(
        self,
        smiles: str,
        *,
        num_confs: int = 8,
        seed: int = 42,
        mol_dict_override: Optional[Dict[str, Any]] = None,
        generate_rationale: bool = False,
        max_new_tokens: int = 32,
    ) -> Dict[str, Any]:
        """Predict 589.3 nm optical rotation sign (`+`/`-`) with Stage-2 `Qwen3.5-9B` (`78.3%` Acc)."""
        # Build molecule & check MACE irreps FIRST so we NEVER load an 18 GB LLM just to return UNAVAILABLE!
        if mol_dict_override is not None:
            mol_d = mol_dict_override
        else:
            mol_d, _ = build_chiral_mol_dict_from_smiles(
                smiles,
                num_confs=num_confs,
                seed=seed,
                mirror_z=False,
                physchem_median=self.physchem_median,
                physchem_scale=self.physchem_scale,
                live_mace=self.live_mace,
            )

        has_mace = bool(mol_d.get("mace_l1") is not None and mol_d.get("mace_l0") is not None)
        if not has_mace:
            return {
                "smiles": smiles,
                "predicted_sign": "UNAVAILABLE",
                "predicted_sign_mirror_P_neg_I": "UNAVAILABLE",
                "prob_plus": 0.5,
                "logit_clean": 0.0,
                "logit_mirror_P_neg_I": 0.0,
                "parity_antisymmetry_error": 0.0,
                "mirror_flip_trust_badge": "NEEDS_MACE_3D_IRREPS",
                "has_live_mace": False,
                "specialist_used": "stage2_qwen_chem_deepstack",
                "warning": "Live MACE-OFF 3D equivariant irreps unavailable (install mace-torch and pass --enable-live-mace).",
            }

        if not self.preload():
            raise RuntimeError(f"Stage-2 LLM unavailable: {self._load_error}")
        assert self._model is not None

        non_iso = str(mol_d.get("canonical_smiles") or smiles)
        q_txt = (
            f"Predict the 589.3 nm optical rotation sign (+ dextrorotatory or - levorotatory) "
            f"of this chiral molecule (non-isomeric SMILES: {non_iso}). Answer + or -."
        )
        batch = self._build_batch(
            benchmark="chidek_optical",
            mol_a_list=[mol_d],
            assay_texts=[""],
            question_texts=[q_txt],
            is_verifiable=True,
        )
        try:
            o_c = self._model(batch, perturb_mode="none", mirror_flip=False)
            o_m = self._model(batch, perturb_mode="none", mirror_flip=True)
            lg_c = float(o_c["preds_by_benchmark"]["chidek_optical"]["logits"][0].item())
            lg_m = float(o_m["preds_by_benchmark"]["chidek_optical"]["logits"][0].item())
            gen_txt = None
            if generate_rationale and hasattr(self._model, "generate_text"):
                gen_list = self._model.generate_text(batch, max_new_tokens=int(max_new_tokens), do_sample=False)
                gen_txt = str(gen_list[0]).strip() if gen_list else None
        finally:
            if hasattr(self._model, "clear_bridge_context"):
                self._model.clear_bridge_context()

        prob_plus = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg_c)))))
        sign_c = "+" if lg_c >= 0.0 else "-"
        sign_m = "+" if lg_m >= 0.0 else "-"
        out: Dict[str, Any] = {
            "smiles": smiles,
            "predicted_sign": sign_c,
            "predicted_sign_mirror_P_neg_I": sign_m,
            "prob_plus": round(prob_plus, 4),
            "logit_clean": round(lg_c, 4),
            "logit_mirror_P_neg_I": round(lg_m, 4),
            "parity_antisymmetry_error": round(abs(lg_c + lg_m), 6),
            "mirror_flip_trust_badge": "VERIFIED_3D_QUANTUM_OPTICAL" if (abs(lg_c) > 1e-4 and sign_c != sign_m) else "LOW_OPTICAL_SIGNAL",
            "has_live_mace": True,
            "specialist_used": "stage2_qwen_chem_deepstack",
        }
        if gen_txt is not None:
            out["stage2_generation"] = gen_txt
        return out

    @torch.no_grad()
    def explain(
        self,
        question: str,
        *,
        assay_text: str = "",
        smiles_a: Optional[str] = None,
        smiles_b: Optional[str] = None,
        support_smiles: Sequence[Tuple[str, int]] = (),
        context_summary: str = "",
        num_confs: int = 4,
        seed: int = 42,
        max_new_tokens: int = 256,
    ) -> Dict[str, Any]:
        """Free-form natural-language medicinal-chemistry Q&A grounded in 3D `ChemDeepStack` tokens."""
        if not self.preload():
            raise RuntimeError(f"Stage-2 LLM unavailable: {self._load_error}")
        assert self._model is not None

        # Promote smiles_b if smiles_a omitted
        if not smiles_a and smiles_b:
            smiles_a, smiles_b = smiles_b, None

        has_real_mol = bool(smiles_a)
        if smiles_a:
            mol_a, _ = build_chiral_mol_dict_from_smiles(
                smiles_a,
                num_confs=num_confs,
                seed=seed,
                physchem_median=self.physchem_median,
                physchem_scale=self.physchem_scale,
                live_mace=self.live_mace,
            )
        else:
            mol_a = {"mol_id": "", "smiles": "", "canonical_smiles": ""}

        mol_b_list: Optional[List[Optional[Dict[str, Any]]]] = None
        if smiles_b:
            mol_b, _ = build_chiral_mol_dict_from_smiles(
                smiles_b,
                num_confs=num_confs,
                seed=seed + 17,
                physchem_median=self.physchem_median,
                physchem_scale=self.physchem_scale,
                live_mace=self.live_mace,
            )
            mol_b_list = [mol_b]

        sup_mols, sup_lbls = [], []
        for si, (s_smi, s_y) in enumerate(support_smiles):
            try:
                sm, _ = build_chiral_mol_dict_from_smiles(
                    s_smi,
                    num_confs=max(4, num_confs // 2),
                    seed=seed + 100 + si,
                    physchem_median=self.physchem_median,
                    physchem_scale=self.physchem_scale,
                    live_mace=self.live_mace,
                )
                sup_mols.append(sm)
                sup_lbls.append(1 if int(s_y) > 0 else 0)
            except Exception:
                continue

        q_full = question.strip()
        if context_summary.strip():
            q_full = f"{context_summary.strip()}\n\nQuestion: {q_full}"

        batch = self._build_batch(
            benchmark="pharm_instruct",
            mol_a_list=[mol_a],
            mol_b_list=mol_b_list,
            assay_texts=[assay_text],
            question_texts=[q_full],
            support_mols_list=[sup_mols] if sup_mols else None,
            support_labels_list=[sup_lbls] if sup_mols else None,
            is_verifiable=False,
            max_seq_len_override=max(self.max_seq_len, 1024),
        )
        try:
            if not hasattr(self._model, "generate_text"):
                raise RuntimeError("Loaded Stage-2 model does not implement generate_text().")
            # Strictly zero out ChemDeepStack tokens when no real molecule was provided (zero phantom 1-atom injection!)
            gen_list = self._model.generate_text(
                batch,
                perturb_mode=("none" if has_real_mol else "zero"),
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
            )
            answer_txt = str(gen_list[0]).strip() if gen_list else ""
        finally:
            if hasattr(self._model, "clear_bridge_context"):
                self._model.clear_bridge_context()

        return {
            "question": question,
            "assay_text": assay_text,
            "smiles_a": smiles_a,
            "smiles_b": smiles_b,
            "answer": answer_txt,
            "used_chem_tokens": has_real_mol,
            "specialist_used": "stage2_qwen_chem_deepstack",
            "device": str(self.device),
            "dtype": self.eff_dtype,
        }


# ---------------------------------------------------------------------------
# Interactive Gradio 3D Web App (with Unified Auto-Router & 3Dmol.js viewer!)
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
    hf_repo: Optional[str] = None,
    bundle_dir: Optional[Path] = None,
    stage1_dir: Optional[Path] = None,
    stage1b_bundle: Optional[Path] = None,
    stage1_warmstart: Optional[Path] = None,
    stage2_checkpoint: Optional[Path] = None,
    tfidf_path: Optional[Path] = None,
    fp2d_meta_path: Optional[Path] = None,
    enable_stage2_llm: bool = False,
    enable_live_mace: bool = False,
    enable_pubchemdeberta: bool = False,
    enable_esm2: bool = False,
    device_pref: str = "auto",
    stage2_dtype: str = "auto",
    load_in_4bit: bool = False,
    local_files_only: bool = False,
    host: str = "127.0.0.1",
    port: int = 7860,
    share: bool = False,
) -> None:
    import gradio as gr
    from quvis_pharm.router import QuVisRouter

    bundle = resolve_model_bundle(
        bundle_dir=bundle_dir,
        hf_repo=hf_repo,
        stage1_dir=stage1_dir,
        stage1b_bundle=stage1b_bundle,
        stage1_warmstart=stage1_warmstart,
        stage2_checkpoint=stage2_checkpoint,
        tfidf_path=tfidf_path,
        fp2d_meta_path=fp2d_meta_path,
        local_files_only=local_files_only,
    )
    router = QuVisRouter(
        bundle=bundle,
        enable_stage2_llm=enable_stage2_llm,
        enable_live_mace=enable_live_mace,
        enable_pubchemdeberta=enable_pubchemdeberta,
        enable_esm2=enable_esm2,
        device_pref=device_pref,
        stage2_dtype=stage2_dtype,
        load_in_4bit=load_in_4bit,
    )

    def _run_route(task_mode: str, assay_txt: str, smiles_multiline: str, question_txt: str, cascade_k: int):
        try:
            smis = [s.strip() for s in (smiles_multiline or "").splitlines() if s.strip()]
            req: Dict[str, Any] = {
                "task": task_mode,
                "assay_text": assay_txt or "",
                "smiles": smis,
                "question": question_txt or "",
                "cascade_top_k": int(cascade_k),
                "include_sdf": False,
            }
            out = router.route(req)
            return json.dumps(out, indent=2)
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"}, indent=2)

    def _run_screen(assay_txt: str, smiles_multiline: str, cascade_k: int):
        try:
            smis = [s.strip() for s in (smiles_multiline or "").splitlines() if s.strip()]
            if int(cascade_k) > 0 and router.enable_stage2_llm:
                out = router.cascade_screen(assay_txt, smis, top_k=int(cascade_k))
                res = out["ranked"]
            else:
                out = router.screen(assay_txt, smis)
                res = out["ranked"]
            return [
                [
                    r["rank"],
                    r["smiles"],
                    r["activity_prob"],
                    r["reflib_zscore"],
                    r["reflib_percentile"],
                    r.get("stage2_pred_pact", r["pred_pact"]),
                ]
                for r in res
            ]
        except Exception as exc:
            return [[0, f"ERROR: {exc}", 0.0, 0.0, 0.0, 0.0]]

    def _run_compare(smi_a: str, smi_b: str, sup_text: str, assay_txt: str):
        try:
            sups: List[Tuple[str, int]] = []
            for line in (sup_text or "").splitlines():
                parts = [p.strip() for p in line.split(",") if p.strip()]
                if len(parts) >= 2:
                    sups.append((parts[0], int(parts[1])))
            out = router.compare(
                smi_a,
                smi_b.strip() or None,
                support_smiles=sups,
                assay_text=assay_txt,
                include_sdf=True,
            )
            res = out["result"]
            html_3d = _render_3dmol_html(res.pop("sdf_a", ""), res.pop("sdf_b", "")) if "sdf_a" in res else ""
            return res.get("mirror_flip_trust_badge", "N/A"), json.dumps(out, indent=2), html_3d
        except Exception as exc:
            return "ERROR", json.dumps({"error": str(exc)}, indent=2), ""

    def _run_optical(smi: str):
        try:
            out = router.optical(smi, include_sdf=True)
            res = out["result"]
            html_3d = _render_3dmol_html(res.pop("sdf", "")) if res.get("sdf") else ""
            return res.get("mirror_flip_trust_badge", "N/A"), json.dumps(out, indent=2), html_3d
        except Exception as exc:
            return "ERROR", json.dumps({"error": str(exc)}, indent=2), ""

    with gr.Blocks(title="QuVis-Pharm v6.2 — Unified Routed Chiral Med-Chem Suite") as demo:
        gr.Markdown("# QuVis-Pharm v6.2 — Unified Auto-Routed Virtual Screening, 3D Chirality & Qwen3.5-9B")
        with gr.Tab("Unified Auto-Router (Stage-1B + Chiral + Qwen3.5-9B Cascade)"):
            task_dd = gr.Dropdown(
                choices=["auto", "screen", "cascade", "potency", "compare", "optical", "explain"],
                value="auto",
                label="Routing Mode",
            )
            r_assay = gr.Textbox(label="Biological Assay Description", lines=2, placeholder="Inhibition of human BACE1...")
            r_smiles = gr.Textbox(label="SMILES (1 per line; 2 stereoisomers auto-trigger Chiral Compare)", lines=5)
            r_q = gr.Textbox(label="Optional Medicinal-Chemistry Question (routes to Stage-2 Qwen3.5-9B)", lines=2)
            r_k = gr.Slider(minimum=0, maximum=25, value=5 if enable_stage2_llm else 0, step=1, label="Cascade Top-K into Stage-2 Qwen (0 = Stage-1B only)")
            btn_rt = gr.Button("Run QuVisRouter", variant="primary")
            out_rt = gr.Code(label="Unified Routed JSON Output", language="json")
            btn_rt.click(_run_route, inputs=[task_dd, r_assay, r_smiles, r_q, r_k], outputs=[out_rt])

        with gr.Tab("Tier 1: Zero-Shot Virtual Screening (QuVis-Screen)"):
            assay_in = gr.Textbox(label="Biological Assay Description", lines=3, placeholder="Inhibition of human BACE1...")
            smi_in = gr.Textbox(label="Candidate SMILES (one per line; n=1 to 10,000+ safe via RefLib-Z)", lines=6)
            ck_in = gr.Slider(minimum=0, maximum=20, value=0, step=1, label="Optional Top-K Stage-2 Potency Refinement (0.718 MAE)")
            btn_sc = gr.Button("Rank Compounds", variant="primary")
            out_tbl = gr.Dataframe(
                headers=["Rank", "SMILES", "Activity Prob", "RefLib Z-Score", "RefLib %ile", "Pred pAct"],
                interactive=False,
            )
            btn_sc.click(_run_screen, inputs=[assay_in, smi_in, ck_in], outputs=[out_tbl])

        with gr.Tab("Tier 2: 3D Chiral (R)/(S) Eutomer Comparator & Mirror-Flip Trust Badge"):
            with gr.Row():
                sa_in = gr.Textbox(label="Stereoisomer A SMILES (or racemic SMILES to auto-enumerate)")
                sb_in = gr.Textbox(label="Stereoisomer B SMILES (optional)")
            sup_in = gr.Textbox(label="In-Assay Support Ligands (optional, one per line: SMILES,1 or SMILES,0)", lines=4)
            assay_ch = gr.Textbox(label="Assay Context (optional)", lines=2)
            btn_ch = gr.Button("Compare 3D Handedness + Live Mirror-Flip Audit", variant="primary")
            badge_out = gr.Textbox(label="Live 3D Mirror-Flip Trust Badge", interactive=False)
            json_out = gr.Code(label="Trained Specialist + 6-Channel SE(3) Attribution", language="json")
            html_out = gr.HTML(label="3D Conformers (Left: Isomer A | Right: Isomer B)")
            btn_ch.click(_run_compare, inputs=[sa_in, sb_in, sup_in, assay_ch], outputs=[badge_out, json_out, html_out])

        with gr.Tab("589 nm Optical Rotation (ChiDeK)"):
            opt_smi = gr.Textbox(label="Chiral Molecule SMILES")
            btn_opt = gr.Button("Predict 589 nm Sign (+ / -) + P = -I Parity Proof", variant="primary")
            opt_badge = gr.Textbox(label="Optical Parity Trust Badge", interactive=False)
            opt_json = gr.Code(label="Optical Rotation Result", language="json")
            opt_html = gr.HTML(label="3D Conformer")
            btn_opt.click(_run_optical, inputs=[opt_smi], outputs=[opt_badge, opt_json, opt_html])

    demo.launch(server_name=host, server_port=int(port), share=bool(share))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _add_bundle_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hf-repo", type=str, default=None, help=f"Hugging Face repo ID (e.g. {DEFAULT_HF_REPO}).")
    parser.add_argument("--bundle-dir", type=str, default=None, help="Local HF snapshot or Colab run directory.")
    parser.add_argument("--stage1-dir", type=str, default=None)
    parser.add_argument("--stage1b-bundle", type=str, default=None)
    parser.add_argument("--stage1-warmstart", type=str, default=None)
    parser.add_argument("--stage2-checkpoint", type=str, default=None)
    parser.add_argument("--tfidf", type=str, default=None)
    parser.add_argument("--fp2d-meta", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--stage2-dtype", type=str, default="auto", help="auto | bf16 | fp16 | fp32")
    parser.add_argument("--load-in-4bit", action="store_true", help="CUDA-only 4-bit Stage-2 loading (ignored on MPS/CPU).")
    parser.add_argument("--with-stage2", action="store_true", help="Enable lazy Stage-2 Qwen3.5-9B/4B routing & cascade.")
    parser.add_argument("--enable-live-mace", action="store_true", help="Enable lazy live MACE-OFF 3D equivariant extraction.")
    parser.add_argument("--enable-pubchemdeberta", action="store_true", help="Enable live PubChemDeBERTa assay stream.")
    parser.add_argument("--enable-esm2", action="store_true", help="Enable live ESM-2 protein sequence stream.")
    parser.add_argument("--local-files-only", action="store_true", help="Offline mode: do not contact Hugging Face Hub.")


def _bundle_from_args(args: argparse.Namespace) -> ResolvedModelBundle:
    return resolve_model_bundle(
        bundle_dir=getattr(args, "bundle_dir", None),
        hf_repo=getattr(args, "hf_repo", None),
        stage1_dir=getattr(args, "stage1_dir", None),
        stage1b_bundle=getattr(args, "stage1b_bundle", None),
        stage1_warmstart=getattr(args, "stage1_warmstart", None),
        stage2_checkpoint=getattr(args, "stage2_checkpoint", None),
        tfidf_path=getattr(args, "tfidf", None),
        fp2d_meta_path=getattr(args, "fp2d_meta", None),
        local_files_only=bool(getattr(args, "local_files_only", False)),
    )


def _load_smiles_list(smiles_arg: Optional[Sequence[str]], smiles_file: Optional[str]) -> List[str]:
    smis: List[str] = list(smiles_arg or [])
    if smiles_file:
        p_f = Path(smiles_file)
        if p_f.suffix.lower() == ".csv":
            with open(p_f, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    val = row.get("smiles") or row.get("SMILES") or next(iter(row.values()), "")
                    if val:
                        smis.append(str(val).strip())
        else:
            smis.extend([ln.strip() for ln in p_f.read_text(encoding="utf-8").splitlines() if ln.strip()])
    return smis


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="QuVis-Pharm v6.2 Unified Router, CLI, Autonomous Daemon & Gradio 3D App.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_rt = sub.add_parser("route", help="Unified auto-router (JSON-in/JSON-out; ideal for autonomous agents on Mac Studio).")
    _add_bundle_args(p_rt)
    p_rt.add_argument("--task", type=str, default="auto", choices=["auto", "screen", "cascade", "potency", "compare", "optical", "explain"])
    p_rt.add_argument("--json-in", type=str, default=None, help="Path to JSON request file, or '-' to read JSON from stdin.")
    p_rt.add_argument("--assay", type=str, default="")
    p_rt.add_argument("--target-sequence", type=str, default=None)
    p_rt.add_argument("--smiles", nargs="*", default=None)
    p_rt.add_argument("--smiles-file", type=str, default=None)
    p_rt.add_argument("--smiles-a", type=str, default=None)
    p_rt.add_argument("--smiles-b", type=str, default=None)
    p_rt.add_argument("--support", nargs="*", default=[], help="Support pairs formatted as SMILES:1 or SMILES:0")
    p_rt.add_argument("--question", type=str, default="")
    p_rt.add_argument("--cascade-top-k", type=int, default=0, help="Refine Top-K hits with Stage-2 Qwen3.5-9B (requires --with-stage2).")
    p_rt.add_argument("--generate-rationale", action="store_true")
    p_rt.add_argument("--num-confs", type=int, default=8)
    p_rt.add_argument("--out", type=str, default=None)

    p_dm = sub.add_parser("daemon", help="Run persistent local HTTP JSON router server (Mac Studio autonomous mode).")
    _add_bundle_args(p_dm)
    p_dm.add_argument("--host", type=str, default="127.0.0.1")
    p_dm.add_argument("--port", type=int, default=8765)
    p_dm.add_argument("--preload-stage2", action="store_true", help="Eagerly load Stage-2 Qwen3.5-9B at daemon startup.")

    p_sc = sub.add_parser("screen", help="Tier-1 zero-shot virtual screening of SMILES against a bioassay.")
    _add_bundle_args(p_sc)
    p_sc.add_argument("--assay", type=str, required=True)
    p_sc.add_argument("--target-sequence", type=str, default=None)
    p_sc.add_argument("--smiles", nargs="+", default=None)
    p_sc.add_argument("--smiles-file", type=str, default=None, help="Optional newline-separated SMILES or CSV file.")
    p_sc.add_argument("--cascade-top-k", type=int, default=0)
    p_sc.add_argument("--out", type=str, default=None)

    p_cmp = sub.add_parser("compare", help="Tier-2 3D SE(3) stereoisomer comparator + live Mirror-Flip Trust Badge.")
    _add_bundle_args(p_cmp)
    p_cmp.add_argument("--smiles-a", type=str, required=True)
    p_cmp.add_argument("--smiles-b", type=str, default=None)
    p_cmp.add_argument("--support", nargs="*", default=[], help="Support pairs formatted as SMILES:1 or SMILES:0")
    p_cmp.add_argument("--assay", type=str, default="")
    p_cmp.add_argument("--num-confs", type=int, default=8)
    p_cmp.add_argument("--out", type=str, default=None)

    p_opt = sub.add_parser("optical", help="Predict 589.3 nm optical rotation sign (+ / -) with P = -I parity verification.")
    _add_bundle_args(p_opt)
    p_opt.add_argument("--smiles", type=str, required=True)
    p_opt.add_argument("--num-confs", type=int, default=8)
    p_opt.add_argument("--out", type=str, default=None)

    p_ui = sub.add_parser("ui", help="Launch interactive Gradio 3D med-chem web app.")
    _add_bundle_args(p_ui)
    p_ui.add_argument("--host", type=str, default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true")
    return p


def _parse_support_cli(items: Sequence[str]) -> List[Tuple[str, int]]:
    sups: List[Tuple[str, int]] = []
    for s_item in items or []:
        if ":" in s_item:
            sm_p, lb_p = s_item.rsplit(":", 1)
            sups.append((sm_p.strip(), int(lb_p.strip())))
    return sups


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    bundle = _bundle_from_args(args)

    if args.cmd == "daemon":
        from quvis_pharm.router import QuVisRouter, run_http_daemon

        router = QuVisRouter(
            bundle=bundle,
            enable_stage2_llm=bool(args.with_stage2 or args.preload_stage2),
            enable_live_mace=bool(args.enable_live_mace),
            enable_pubchemdeberta=bool(args.enable_pubchemdeberta),
            enable_esm2=bool(args.enable_esm2),
            device_pref=args.device,
            stage2_dtype=args.stage2_dtype,
            load_in_4bit=bool(args.load_in_4bit),
        )
        if args.preload_stage2:
            router.preload_stage2()
        run_http_daemon(router, host=args.host, port=int(args.port))
        return 0

    if args.cmd == "route":
        from quvis_pharm.router import QuVisRouter

        if args.json_in:
            raw = sys.stdin.read() if args.json_in == "-" else Path(args.json_in).read_text(encoding="utf-8")
            req = json.loads(raw)
        else:
            req = {
                "task": args.task,
                "assay_text": args.assay,
                "target_sequence": args.target_sequence,
                "smiles": _load_smiles_list(args.smiles, args.smiles_file),
                "smiles_a": args.smiles_a,
                "smiles_b": args.smiles_b,
                "support_smiles": _parse_support_cli(args.support),
                "question": args.question,
                "cascade_top_k": int(args.cascade_top_k),
                "generate_rationale": bool(args.generate_rationale),
                "num_confs": int(args.num_confs),
                "include_sdf": False,
            }
        router = QuVisRouter(
            bundle=bundle,
            enable_stage2_llm=bool(args.with_stage2 or req.get("use_stage2", False)),
            enable_live_mace=bool(args.enable_live_mace),
            enable_pubchemdeberta=bool(args.enable_pubchemdeberta),
            enable_esm2=bool(args.enable_esm2),
            device_pref=args.device,
            stage2_dtype=args.stage2_dtype,
            load_in_4bit=bool(args.load_in_4bit),
        )
        res = router.route(req)
        out_str = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(out_str, encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "screen":
        from quvis_pharm.router import QuVisRouter

        smis = _load_smiles_list(args.smiles, args.smiles_file)
        router = QuVisRouter(
            bundle=bundle,
            enable_stage2_llm=bool(args.with_stage2),
            enable_live_mace=bool(args.enable_live_mace),
            enable_pubchemdeberta=bool(args.enable_pubchemdeberta),
            enable_esm2=bool(args.enable_esm2),
            device_pref=args.device,
            stage2_dtype=args.stage2_dtype,
            load_in_4bit=bool(args.load_in_4bit),
        )
        if int(args.cascade_top_k) > 0:
            payload = router.cascade_screen(
                args.assay, smis, top_k=int(args.cascade_top_k), target_sequence=args.target_sequence
            )
            out_str = json.dumps(payload, indent=2)
        else:
            ranked = router.screen(args.assay, smis, target_sequence=args.target_sequence)["ranked"]
            out_str = json.dumps(ranked, indent=2)
        if args.out:
            Path(args.out).write_text(out_str, encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "compare":
        from quvis_pharm.router import QuVisRouter

        router = QuVisRouter(
            bundle=bundle,
            enable_stage2_llm=bool(args.with_stage2),
            enable_live_mace=bool(args.enable_live_mace),
            enable_pubchemdeberta=bool(args.enable_pubchemdeberta),
            enable_esm2=bool(args.enable_esm2),
            device_pref=args.device,
            stage2_dtype=args.stage2_dtype,
            load_in_4bit=bool(args.load_in_4bit),
        )
        res = router.compare(
            args.smiles_a,
            args.smiles_b,
            support_smiles=_parse_support_cli(args.support),
            assay_text=args.assay,
            num_confs=int(args.num_confs),
            include_sdf=False,
        )
        out_str = json.dumps(res["result"], indent=2)
        if args.out:
            Path(args.out).write_text(out_str, encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "optical":
        from quvis_pharm.router import QuVisRouter

        router = QuVisRouter(
            bundle=bundle,
            enable_stage2_llm=bool(args.with_stage2),
            enable_live_mace=bool(args.enable_live_mace),
            device_pref=args.device,
            stage2_dtype=args.stage2_dtype,
            load_in_4bit=bool(args.load_in_4bit),
        )
        res = router.optical(args.smiles, num_confs=int(args.num_confs), include_sdf=False)
        out_str = json.dumps(res["result"], indent=2)
        if args.out:
            Path(args.out).write_text(out_str, encoding="utf-8")
        else:
            print(out_str)
        return 0

    if args.cmd == "ui":
        launch_gradio_ui(
            hf_repo=args.hf_repo,
            bundle_dir=Path(args.bundle_dir) if args.bundle_dir else None,
            stage1_dir=Path(args.stage1_dir) if args.stage1_dir else None,
            stage1b_bundle=Path(args.stage1b_bundle) if args.stage1b_bundle else None,
            stage1_warmstart=Path(args.stage1_warmstart) if args.stage1_warmstart else None,
            stage2_checkpoint=Path(args.stage2_checkpoint) if args.stage2_checkpoint else None,
            tfidf_path=Path(args.tfidf) if args.tfidf else None,
            fp2d_meta_path=Path(args.fp2d_meta) if args.fp2d_meta else None,
            enable_stage2_llm=bool(args.with_stage2),
            enable_live_mace=bool(args.enable_live_mace),
            enable_pubchemdeberta=bool(args.enable_pubchemdeberta),
            enable_esm2=bool(args.enable_esm2),
            device_pref=args.device,
            stage2_dtype=args.stage2_dtype,
            load_in_4bit=bool(args.load_in_4bit),
            local_files_only=bool(args.local_files_only),
            host=args.host,
            port=int(args.port),
            share=bool(args.share),
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
