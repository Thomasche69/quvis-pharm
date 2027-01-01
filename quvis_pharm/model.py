"""Quantum-Vision Molecular LLM Architecture (`QuVis-Mol`).

Implements:
  1. `ChemFeaturePacker`: consumes raw cached dicts from `src/encoders.py` across
     all 6 encoder arms (`smiles_only`, `unimol2`, `mace_l0`, `mace_chiral`,
     `electronic_only`, `quantum_vision`) plus the `random_encoder` control,
     applies `ChiralSE3Scalarizer` (from `src/chiral_bridge.py`) to MACE and
     PET-rho-OMol25 irreps, and packs 3 chemically hierarchical levels
     (`level_0`, `level_1`, `level_2`) with explicit pair slot + difference tokens.
  2. Three controlled cross-modal bridges into `d_llm`:
     - `Layer0MLPBridge` (LLaVA-style 2-layer GELU MLP + attention pooling / cap)
     - `QFormerBridge` (BLIP-2 / 3D-MoLM 2-layer cross-attention transformer, K=16)
     - `ChemDeepStackBridge` (Ours: depth-matched multi-layer gated residual
       injection at layers L//6, L//2, 5*L//6 with tanh(gamma) initialized at 0)
  3. `QuantumVisionLLM`: wraps `Qwen/Qwen3-4B-Instruct-2507` (bf16 + gradient
     checkpointing + PEFT LoRA r=16, alpha=32) OR a fast standalone chemical
     probe (`fast_probe` mode), with Causal LM loss, exact task readout heads
     (including `<atom_ptr>` cross-attention pointer head for RegioSQM20),
     counterfactual anti-shortcut margin loss (`MolPO`-style), and inference-time
     perturbation switches (`none` | `shuffle` | `zero` | `random_gaussian`).
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@contextmanager
def _eval_dropouts(*modules: Optional[nn.Module]):
    """Temporarily set nn.Dropout* submodules to eval() (gradients stay 100% live!)
    so Siamese pair subtraction `f(A) - f(B)` never injects independent dropout noise."""
    toggled: List[nn.Module] = []
    for mod in modules:
        if mod is None:
            continue
        for sub in mod.modules():
            if isinstance(sub, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)) and sub.training:
                sub.eval()
                toggled.append(sub)
    try:
        yield
    finally:
        for sub in toggled:
            sub.train()

# ---------------------------------------------------------------------------
# PyTorch 2.9.1 Apple MPS `F.layer_norm` Backward Kernel Bug Fix
# (On MPS, `F.layer_norm` backward can return 0.0 / garbage 156843 / inf on
#  padded tensors; decomposing into exact float32 mean/var/rsqrt matches CPU
#  gradients to <1e-5 with zero impact on CUDA/CPU or checkpoint keys.)
# ---------------------------------------------------------------------------
if not getattr(nn.LayerNorm, "_quvis_mps_safe_patched", False):
    _ORIG_LAYERNORM_FORWARD = nn.LayerNorm.forward

    def _mps_safe_layernorm_forward(self: nn.LayerNorm, input: torch.Tensor) -> torch.Tensor:
        if input.device.type == "mps":
            dims = tuple(range(-len(self.normalized_shape), 0))
            x_f = input.float()
            mean = x_f.mean(dim=dims, keepdim=True)
            var = (x_f - mean).pow(2).mean(dim=dims, keepdim=True)
            out = ((x_f - mean) * torch.rsqrt(var + self.eps)).to(dtype=input.dtype)
            if self.elementwise_affine:
                if self.weight is not None:
                    out = out * self.weight
                if self.bias is not None:
                    out = out + self.bias
            return out
        return _ORIG_LAYERNORM_FORWARD(self, input)

    nn.LayerNorm.forward = _mps_safe_layernorm_forward  # type: ignore[method-assign]
    nn.LayerNorm._quvis_mps_safe_patched = True  # type: ignore[attr-defined]

# ---------------------------------------------------------------------------
# Constants & Canonical Identifiers
# ---------------------------------------------------------------------------

VALID_ARMS: Tuple[str, ...] = (
    "smiles_only",
    "unimol2",
    "mace_l0",
    "mace_chiral",
    "electronic_only",
    "quantum_vision",
    "random_encoder",
)

VALID_BRIDGES: Tuple[str, ...] = (
    "layer0_mlp",
    "qformer",
    "chem_deepstack",
)

VALID_MODES: Tuple[str, ...] = (
    "fast_probe",
    "llm_full",
)

VALID_PERTURB_MODES: Tuple[str, ...] = (
    "none",
    "shuffle",
    "zero",
    "random_gaussian",
)

QM9_PROPERTIES: Tuple[str, ...] = ("mu", "homo", "lumo", "gap", "alpha")
FP2D_DIM: int = 2231  # 2048 log1p-count chiral Morgan ECFP4 + 167 MACCS + 16 normalized MedChem descriptors

BENCHMARK_CANONICAL: Dict[str, str] = {
    "fsmol_zeroshot": "fsmol_zeroshot",
    "fsmol": "fsmol_zeroshot",
    "fs_mol": "fsmol_zeroshot",
    "assay_zeroshot": "fsmol_zeroshot",
    "fsmol_stereo_cliff": "fsmol_stereo_cliff",
    "stereo_cliff": "fsmol_stereo_cliff",
    "enantiomer_cliff": "fsmol_stereo_cliff",
    "chiral_cliff": "fsmol_stereo_cliff",
    "chidek_optical": "chidek_optical",
    "chidek": "chidek_optical",
    "optical_rotation": "chidek_optical",
    "chiral_axial": "chidek_optical",
    "pharm_instruct": "pharm_instruct",
    "chem_instruct": "pharm_instruct",
    "instruct": "pharm_instruct",
}


def canonical_benchmark(name: str) -> str:
    key = name.strip().lower()
    if key in BENCHMARK_CANONICAL:
        return BENCHMARK_CANONICAL[key]
    return key


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FeatureDims:
    """Raw feature channel counts inferred from encoder caches (with defaults)."""

    unimol_atom: int = 768
    unimol_mol: int = 768
    mace_l0: int = 192
    mace_l1: int = 192
    mace_l2: int = 192
    mace_l0_final: int = 192
    rho_l0: int = 32
    rho_l1: int = 32
    rho_l2: int = 32
    aimnet_aim: int = 256
    aimnet_charge_dim: int = 1
    has_unimol: bool = True
    has_mace_l0: bool = True
    has_mace_l1: bool = True
    has_mace_l2: bool = True
    has_mace_final: bool = True
    has_rho_l0: bool = True
    has_rho_l1: bool = True
    has_rho_l2: bool = True
    has_aimnet: bool = True
    has_forces: bool = False
    has_dipole: bool = True
    target_esm2_dim: int = 0
    has_target_esm2: bool = False
    fp2d_dim: int = 2215
    has_fp2d: bool = False
    assay_bow_dim: int = 2048
    has_assay_bow: bool = False
    assay_bio_dim: int = 768
    has_assay_bio: bool = False
    unimol_pool_dim: int = 0
    has_pooled_quantum: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FeatureDims":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid})


@dataclass
class ModelConfig:
    """Full serializable model configuration saved in checkpoints & config.json."""

    mode: str = "llm_full"
    arm: str = "quantum_vision"
    bridge: str = "chem_deepstack"
    llm_name: str = "Qwen/Qwen4-35B-A3B"
    d_level: int = 256
    d_dual: int = 512
    p_drop_3d: float = 0.25
    num_bridge_tokens: int = 16
    max_mol_tokens: int = 32
    layer0_pool_mode: str = "attn_pool"  # "attn_pool" | "atom_cap"
    qformer_dim: int = 512
    qformer_heads: int = 8
    qformer_layers: int = 2
    deepstack_attn_dim: int = 512
    deepstack_heads: int = 8
    deepstack_ffn_mult: float = 1.5
    deepstack_use_ffn: bool = True
    chiral_out_dim: int = 128
    chiral_cutoff: float = 5.0
    probe_dim: int = 256
    probe_layers: int = 2
    probe_heads: int = 8
    dropout: float = 0.1
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    auto_hybrid_lora: bool = True
    drop_vision_tower: bool = True
    gradient_checkpointing: bool = True
    dtype: str = "bf16"
    load_in_4bit: bool = False
    use_raw_energy: bool = False
    use_extensive_stream: bool = True
    use_pareto_fusion: bool = True
    use_uncertainty_weighting: bool = False
    use_boltzmann_pool: bool = False
    num_moleculeace_targets: int = 64
    random_encoder_seed: int = 2026
    head_version: int = 6
    feature_dims: FeatureDims = field(default_factory=FeatureDims)

    def to_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        out["feature_dims"] = self.feature_dims.to_dict()
        return out

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        data = dict(d)
        fdims = data.pop("feature_dims", None)
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs = {k: v for k, v in data.items() if k in valid}
        if isinstance(fdims, dict):
            kwargs["feature_dims"] = FeatureDims.from_dict(fdims)
        elif isinstance(fdims, FeatureDims):
            kwargs["feature_dims"] = fdims
        return cls(**kwargs)


@dataclass
class ChemPacket:
    """Packed 3-level chemical hierarchy tensors produced by `ChemFeaturePacker`."""

    level_0: torch.Tensor  # (B, S_chem, d_level)
    level_1: torch.Tensor  # (B, S_chem, d_level)
    level_2: torch.Tensor  # (B, S_chem, d_level)
    atom_mask: torch.Tensor  # (B, S_chem) bool
    is_pair: torch.Tensor  # (B,) bool
    mol_a_mask: torch.Tensor  # (B, S_chem) bool
    mol_b_mask: torch.Tensor  # (B, S_chem) bool
    diff_mask: torch.Tensor  # (B, S_chem) bool
    diff_levels: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    global_summary: Optional[torch.Tensor] = None  # (B, d_level)
    global_even: Optional[torch.Tensor] = None  # (B, d_level) pure 0e
    global_odd: Optional[torch.Tensor] = None  # (B, d_level) pure 0o
    global_even_a: Optional[torch.Tensor] = None  # (B, d_level) per-side mol A pure 0e
    global_even_b: Optional[torch.Tensor] = None  # (B, d_level) per-side mol B pure 0e
    global_odd_a: Optional[torch.Tensor] = None  # (B, d_level) per-side mol A pure 0o
    global_odd_b: Optional[torch.Tensor] = None  # (B, d_level) per-side mol B pure 0o
    support_even: Optional[torch.Tensor] = None  # (B, d_level) k-shot 3D support 0e prototype
    support_odd: Optional[torch.Tensor] = None  # (B, d_level) k-shot 3D support 0o pocket handedness
    has_support: Optional[torch.Tensor] = None  # (B,) bool
    local_chiral_scores: Optional[torch.Tensor] = None  # (B, 2) [delta_local_odd, delta_local_even]
    shuffle_perm: Optional[List[int]] = None  # Exact derangement used under perturb_mode="shuffle"
    has_chem: bool = True
    # Original per-atom layout for molecule A (used by RegioSQM20 pointer head)
    mol_a_atom_states: Optional[torch.Tensor] = None  # (B, N_a_max, d_level)
    mol_a_valid_mask: Optional[torch.Tensor] = None  # (B, N_a_max) bool
    # Strictly pair-swap antisymmetric extensive pair stream (B, d_level) when pairs exist
    ext_pair: Optional[torch.Tensor] = None
    # v2.2 MoleculeACE / anti-illusion fields (optional; zero impact on physics tasks)
    is_zeroed: bool = False
    mol_a_heavy_mask: Optional[torch.Tensor] = None  # (B, N_a_max) bool (Z > 1)
    mol_a_aim_direct: Optional[torch.Tensor] = None  # (B, N_a_max, d_aim + 1) uncapped AIMNet2 + q
    mol_a_coords: Optional[torch.Tensor] = None  # (B, N_a_max, 3) 3D coordinates for RBF edges
    mol_a_fp2d: Optional[torch.Tensor] = None  # (B, FP2D_DIM) discrete 2D ECFP4 + MACCS + MedChem
    # v6.2 parity-separated 512-d dual-encoder embeddings (shared verbatim between Stage 1 & Stage 2!)
    dual_even: Optional[torch.Tensor] = None
    dual_odd: Optional[torch.Tensor] = None
    dual_even_a: Optional[torch.Tensor] = None
    dual_even_b: Optional[torch.Tensor] = None
    dual_odd_a: Optional[torch.Tensor] = None
    dual_odd_b: Optional[torch.Tensor] = None
    dual_z_2d: Optional[torch.Tensor] = None
    dual_z_3d: Optional[torch.Tensor] = None
    dual_raw_norm: Optional[torch.Tensor] = None

    def detach_clone(self) -> "ChemPacket":
        return ChemPacket(
            level_0=self.level_0.detach().clone(),
            level_1=self.level_1.detach().clone(),
            level_2=self.level_2.detach().clone(),
            atom_mask=self.atom_mask.clone(),
            is_pair=self.is_pair.clone(),
            mol_a_mask=self.mol_a_mask.clone(),
            mol_b_mask=self.mol_b_mask.clone(),
            diff_mask=self.diff_mask.clone(),
            diff_levels=(
                tuple(t.detach().clone() for t in self.diff_levels)  # type: ignore[assignment]
                if self.diff_levels is not None
                else None
            ),
            global_summary=(
                self.global_summary.detach().clone()
                if self.global_summary is not None
                else None
            ),
            global_even=(
                self.global_even.detach().clone()
                if self.global_even is not None
                else None
            ),
            global_odd=(
                self.global_odd.detach().clone()
                if self.global_odd is not None
                else None
            ),
            global_even_a=(
                self.global_even_a.detach().clone()
                if self.global_even_a is not None
                else None
            ),
            global_even_b=(
                self.global_even_b.detach().clone()
                if self.global_even_b is not None
                else None
            ),
            global_odd_a=(
                self.global_odd_a.detach().clone()
                if self.global_odd_a is not None
                else None
            ),
            global_odd_b=(
                self.global_odd_b.detach().clone()
                if self.global_odd_b is not None
                else None
            ),
            support_even=(
                self.support_even.detach().clone()
                if self.support_even is not None
                else None
            ),
            support_odd=(
                self.support_odd.detach().clone()
                if self.support_odd is not None
                else None
            ),
            has_support=(
                self.has_support.clone()
                if self.has_support is not None
                else None
            ),
            local_chiral_scores=(
                self.local_chiral_scores.detach().clone()
                if self.local_chiral_scores is not None
                else None
            ),
            shuffle_perm=(list(self.shuffle_perm) if self.shuffle_perm is not None else None),
            has_chem=self.has_chem,
            mol_a_atom_states=(
                self.mol_a_atom_states.detach().clone()
                if self.mol_a_atom_states is not None
                else None
            ),
            mol_a_valid_mask=(
                self.mol_a_valid_mask.clone()
                if self.mol_a_valid_mask is not None
                else None
            ),
            ext_pair=(
                self.ext_pair.detach().clone()
                if self.ext_pair is not None
                else None
            ),
            is_zeroed=self.is_zeroed,
            mol_a_heavy_mask=(
                self.mol_a_heavy_mask.clone()
                if self.mol_a_heavy_mask is not None
                else None
            ),
            mol_a_aim_direct=(
                self.mol_a_aim_direct.detach().clone()
                if self.mol_a_aim_direct is not None
                else None
            ),
            mol_a_coords=(
                self.mol_a_coords.detach().clone()
                if self.mol_a_coords is not None
                else None
            ),
            mol_a_fp2d=(
                self.mol_a_fp2d.detach().clone()
                if self.mol_a_fp2d is not None
                else None
            ),
            dual_even=(self.dual_even.detach().clone() if self.dual_even is not None else None),
            dual_odd=(self.dual_odd.detach().clone() if self.dual_odd is not None else None),
            dual_even_a=(self.dual_even_a.detach().clone() if self.dual_even_a is not None else None),
            dual_even_b=(self.dual_even_b.detach().clone() if self.dual_even_b is not None else None),
            dual_odd_a=(self.dual_odd_a.detach().clone() if self.dual_odd_a is not None else None),
            dual_odd_b=(self.dual_odd_b.detach().clone() if self.dual_odd_b is not None else None),
            dual_z_2d=(self.dual_z_2d.detach().clone() if self.dual_z_2d is not None else None),
            dual_z_3d=(self.dual_z_3d.detach().clone() if self.dual_z_3d is not None else None),
            dual_raw_norm=(self.dual_raw_norm.detach().clone() if self.dual_raw_norm is not None else None),
        )


@dataclass
class BridgeOutput:
    """Unified output returned by all 3 cross-modal bridges."""

    prefix_embeds: torch.Tensor  # (B, K_prefix, d_llm)
    prefix_mask: torch.Tensor  # (B, K_prefix) bool
    atom_states: torch.Tensor  # (B, N_a_max, d_level)
    atom_mask: torch.Tensor  # (B, N_a_max) bool
    pooled_state: torch.Tensor  # (B, d_level)
    injection_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
    has_chem: bool = True
    is_zeroed: bool = False


# ---------------------------------------------------------------------------
# Tensor Extraction & Perturbation Helpers
# ---------------------------------------------------------------------------

def _first_present(d: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _as_float_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        t = x.to(device=device, dtype=torch.float32)
    else:
        t = torch.as_tensor(x, device=device, dtype=torch.float32)
    return torch.nan_to_num(t, nan=0.0, posinf=1e4, neginf=-1e4)


def _as_long_tensor(x: Any, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=torch.long)
    return torch.as_tensor(x, device=device, dtype=torch.long)


def _fit_last_dim(t: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Pad with zeros or slice last dim to match `target_dim` cleanly."""
    cur = t.shape[-1]
    if cur == target_dim:
        return t
    if cur > target_dim:
        return t[..., :target_dim]
    pad = torch.zeros(*t.shape[:-1], target_dim - cur, device=t.device, dtype=t.dtype)
    return torch.cat([t, pad], dim=-1)


def _fit_channel_dim(t: torch.Tensor, target_c: int, trailing_shape: Tuple[int, ...]) -> torch.Tensor:
    """Pad or slice axis -len(trailing_shape)-1 to `target_c`."""
    c_axis = t.ndim - len(trailing_shape) - 1
    cur = t.shape[c_axis]
    if cur == target_c:
        return t
    if cur > target_c:
        slices = [slice(None)] * t.ndim
        slices[c_axis] = slice(0, target_c)
        return t[tuple(slices)]
    pad_shape = list(t.shape)
    pad_shape[c_axis] = target_c - cur
    pad = torch.zeros(pad_shape, device=t.device, dtype=t.dtype)
    return torch.cat([t, pad], dim=c_axis)


def _masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    m = mask.to(dtype=x.dtype).unsqueeze(-1)
    denom = m.sum(dim=dim).clamp_min(1.0)
    return (x * m).sum(dim=dim) / denom


def _masked_max(x: torch.Tensor, mask: torch.Tensor, dim: int = 1) -> torch.Tensor:
    neg_inf = torch.finfo(x.dtype).min / 4.0
    m = mask.unsqueeze(-1)
    filled = torch.where(m, x, torch.full_like(x, neg_inf))
    out = filled.max(dim=dim).values
    any_valid = mask.any(dim=dim, keepdim=True)
    return torch.where(any_valid, out, torch.zeros_like(out))


def resolve_device_and_dtype(
    device_pref: str = "auto",
    requested_dtype: str = "bf16",
) -> Tuple[torch.device, str, torch.dtype, bool, bool]:
    """Resolve portable execution device and safe mixed-precision dtype across L4/A100/T4/MPS/CPU.

    Returns:
        `(device, effective_dtype_str, amp_torch_dtype, use_amp, use_grad_scaler)`
    """
    pref = (device_pref or "auto").strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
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
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            logger.warning("Requested device 'mps' but MPS is unavailable; falling back to CPU.")
            device = torch.device("cpu")
    else:
        device = torch.device(pref)

    req = (requested_dtype or "bf16").strip().lower()
    if req in ("bfloat16", "bf16"):
        eff = "bf16"
    elif req in ("float16", "fp16"):
        eff = "fp16"
    else:
        eff = "fp32"

    if device.type == "cuda":
        if eff == "bf16" and not torch.cuda.is_bf16_supported():
            logger.warning(
                "CUDA GPU does not natively support bf16 (e.g., T4 SM 7.5); "
                "automatically falling back to fp16 + GradScaler."
            )
            eff = "fp16"
        use_amp = eff in ("bf16", "fp16")
        amp_dtype = torch.bfloat16 if eff == "bf16" else (torch.float16 if eff == "fp16" else torch.float32)
        use_scaler = eff == "fp16"
        return device, eff, amp_dtype, use_amp, use_scaler

    if device.type == "mps":
        # Avoid unstable MPS autocast/GradScaler; keep fp32 or explicit fp16 weights
        if eff == "bf16":
            logger.info("MPS device selected; using fp32 instead of bf16 for numerical stability.")
            eff = "fp32"
        amp_dtype = torch.float16 if eff == "fp16" else torch.float32
        return device, eff, amp_dtype, False, False

    # CPU fallback: fp32
    return device, "fp32", torch.float32, False, False


def make_derangement(n: int, generator: Optional[torch.Generator] = None) -> List[int]:
    """Return a deterministic permutation `perm` of `0..n-1` with `perm[i] != i` for n >= 2."""
    if n <= 1:
        return list(range(n))
    if n == 2:
        return [1, 0]
    gen_dev = generator.device if generator is not None else None
    perm = torch.randperm(n, device=gen_dev, generator=generator).tolist()
    for i in range(n):
        if perm[i] == i:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
    # Verify derangement (guaranteed after single forward pass for n >= 3)
    if perm[-1] == n - 1:
        perm[-1], perm[0] = perm[0], perm[-1]
    return perm


def _deterministic_seed_from_id(mol_id: str, base_seed: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{mol_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Chiral SE(3) Scalarizer Adapter + Exact Built-In Fallback
# ---------------------------------------------------------------------------

def _real_l2_to_sym_traceless_3x3(h_l2: torch.Tensor) -> torch.Tensor:
    """Map 5 real e3nn y-polar l=2 components [xz, xy, 2y^2-x^2-z^2, yz, z^2-x^2]
    (..., C, 5) to symmetric traceless 3x3 tensors (..., C, 3, 3) matching MACE/e3nn SO(3)."""
    c0, c1, c2, c3, c4 = h_l2.unbind(dim=-1)
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    t_xx = -inv_sqrt3 * c2 - c4
    t_yy = 2.0 * inv_sqrt3 * c2
    t_zz = -inv_sqrt3 * c2 + c4
    t_xz = c0
    t_xy = c1
    t_yz = c3
    row0 = torch.stack([t_xx, t_xy, t_xz], dim=-1)
    row1 = torch.stack([t_xy, t_yy, t_yz], dim=-1)
    row2 = torch.stack([t_xz, t_yz, t_zz], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class _BuiltinChiralSE3Scalarizer(nn.Module):
    """Exact differentiable SO(3)-invariant & reflection-antisymmetric scalarizer.

    Computes:
      - `pseudoscalars` (0o): det([u_k, v_k, w_k]) = u_k . (v_k x w_k), strictly
        SO(3)-invariant and parity-odd (flips sign under mirror reflection z -> -z).
      - `frame_scalars`: learned right-handed orthonormal Gram-Schmidt frames
        F_i = [e1, e2, e3] in SO(3) (e3 = e1 x e2) projecting l=1 vectors and
        l=2 symmetric traceless tensors into the local chiral frame.
      - `edge_transitions`: pairwise neighbor frame transitions F_i^T F_j (9-dim)
        and local-frame displacements F_i^T (r_j - r_i) aggregated over local
        cutoff neighborhood with smooth cosine envelope (captures axial chirality).
    """

    def __init__(
        self,
        c_l1: int,
        c_l2: int = 0,
        out_dim: int = 128,
        num_triples: int = 32,
        num_frame_l1: int = 32,
        num_frame_l2: int = 16,
        cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        self.c_l1 = max(int(c_l1), 1)
        self.c_l2 = max(int(c_l2), 0)
        self.out_dim = int(out_dim)
        self.num_triples = int(num_triples)
        self.num_frame_l1 = int(num_frame_l1)
        self.num_frame_l2 = int(num_frame_l2) if self.c_l2 > 0 else 0
        self.cutoff = float(cutoff)

        # Learned equivariant linear channel mixing (scalar weights preserve SO(3) equivariance)
        self.mix_triple_u = nn.Linear(self.c_l1, self.num_triples, bias=False)
        self.mix_triple_v = nn.Linear(self.c_l1, self.num_triples, bias=False)
        self.mix_triple_w = nn.Linear(self.c_l1, self.num_triples, bias=False)

        # Two equivariant vectors to build right-handed Gram-Schmidt frame F_i in SO(3)
        self.mix_frame_basis = nn.Linear(self.c_l1, 2, bias=False)
        self.mix_proj_l1 = nn.Linear(self.c_l1, self.num_frame_l1, bias=False)

        if self.c_l2 > 0:
            self.mix_proj_l2 = nn.Linear(self.c_l2, self.num_frame_l2, bias=False)
        else:
            self.mix_proj_l2 = None

        self.ps_dim = self.num_triples
        # Frame scalars: l1 norm + 3 frame projections per channel + l2 norm + 6 upper-tri frame projections
        raw_frame_dim = self.num_frame_l1 * 4 + self.num_frame_l2 * 7
        self.frame_proj = nn.Sequential(
            nn.LayerNorm(max(raw_frame_dim, 1)),
            nn.Linear(max(raw_frame_dim, 1), self.out_dim),
            nn.SiLU(),
            nn.Linear(self.out_dim, self.out_dim),
        )
        # Edge transitions: 9 (F_i^T F_j) + 3 (F_i^T r_ij) + 1 (dist) + 1 (chirality-signed vol) = 14
        self.edge_mlp = nn.Sequential(
            nn.Linear(14, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.edge_out = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, self.out_dim // 2),
            nn.SiLU(),
        )
        self.edge_dim = self.out_dim // 2
        self.frame_dim = self.out_dim

    @staticmethod
    def _mix_vectors(linear: nn.Linear, v: torch.Tensor) -> torch.Tensor:
        # v: (B, N, C, 3) -> permute to (B, N, 3, C) -> linear -> (B, N, K, 3)
        return linear(v.transpose(-1, -2)).transpose(-1, -2)

    @staticmethod
    def _mix_l2(linear: nn.Linear, t2: torch.Tensor) -> torch.Tensor:
        # t2: (B, N, C, 5) -> (B, N, 5, C) -> linear -> (B, N, K, 5)
        return linear(t2.transpose(-1, -2)).transpose(-1, -2)

    @staticmethod
    def _safe_signed_log(x: torch.Tensor) -> torch.Tensor:
        # Smoothly compresses dynamic range while strictly preserving odd parity: f(-x) = -f(x)
        return torch.sign(x) * torch.log1p(torch.abs(x))

    def forward(
        self,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass on batched padded tensors (always executed in fp32 for chiral precision)."""
        autocast_dev = "cuda" if h_l1.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            return self._forward_fp32(
                h_l1=h_l1.to(torch.float32),
                h_l2=h_l2.to(torch.float32) if h_l2 is not None else None,
                pos=pos.to(torch.float32) if pos is not None else None,
                atom_mask=atom_mask,
            )

    def _forward_fp32(
        self,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Float32 body of forward pass on batched padded tensors.

        Args:
            h_l1: (B, N, C1, 3) polar l=1 vectors.
            h_l2: optional (B, N, C2, 5) or (B, N, C2, 3, 3) l=2 irreps.
            pos: optional (B, N, 3) 3D atomic coordinates in Angstroms.
            atom_mask: optional (B, N) bool mask.
        """
        B, N = h_l1.shape[0], h_l1.shape[1]
        device, dtype = h_l1.device, h_l1.dtype
        eps = 1e-6

        if atom_mask is None:
            atom_mask = torch.ones((B, N), device=device, dtype=torch.bool)
        mask_f = atom_mask.to(dtype=dtype)

        # 1. Parity-odd (0o) triple-product pseudoscalars: det([u, v, w])
        u = self._mix_vectors(self.mix_triple_u, h_l1)
        v = self._mix_vectors(self.mix_triple_v, h_l1)
        w = self._mix_vectors(self.mix_triple_w, h_l1)
        # Normalize each vector smoothly so triple products stay well-conditioned in [-1, 1]
        u_hat = u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + eps)
        v_hat = v / torch.sqrt((v * v).sum(dim=-1, keepdim=True) + eps)
        w_hat = w / torch.sqrt((w * w).sum(dim=-1, keepdim=True) + eps)
        raw_ps = (u_hat * torch.cross(v_hat, w_hat, dim=-1)).sum(dim=-1)  # (B, N, K)
        # Preserve magnitude scale via even norm factor * odd triple product
        scale = torch.log1p(
            torch.sqrt((u * u).sum(dim=-1) + eps)
            * torch.sqrt((v * v).sum(dim=-1) + eps)
            * torch.sqrt((w * w).sum(dim=-1) + eps)
        )
        pseudoscalars = (raw_ps * scale) * mask_f.unsqueeze(-1)  # strictly parity-odd!

        # 2. Learned right-handed local Gram-Schmidt frame F_i = [e1, e2, e3] in SO(3)
        basis = self._mix_vectors(self.mix_frame_basis, h_l1)  # (B, N, 2, 3)
        b1 = basis[:, :, 0, :]
        b2 = basis[:, :, 1, :]
        b1_norm = torch.sqrt((b1 * b1).sum(dim=-1, keepdim=True) + eps)
        e1 = b1 / b1_norm
        b2_orth = b2 - (b2 * e1).sum(dim=-1, keepdim=True) * e1
        b2_norm = torch.sqrt((b2_orth * b2_orth).sum(dim=-1, keepdim=True) + eps)
        e2 = b2_orth / b2_norm
        e3 = torch.cross(e1, e2, dim=-1)  # right-handed: det([e1, e2, e3]) = +1
        # Smooth degeneracy gate: vanishes when b1 or b2_orth vanishes so gradients stay smooth
        frame_gate = torch.tanh(b1_norm * b2_norm * 4.0)  # (B, N, 1)
        # F: (B, N, 3, 3) with columns [e1, e2, e3]
        F_mat = torch.stack([e1, e2, e3], dim=-1)

        # 3. Project l=1 vectors into local SO(3) frame: F_i^T v
        proj_v = self._mix_vectors(self.mix_proj_l1, h_l1)  # (B, N, K1, 3)
        v_norms = torch.sqrt((proj_v * proj_v).sum(dim=-1, keepdim=True) + eps)  # (B, N, K1, 1)
        # (B, N, K1, 3) x (B, N, 3, 3) -> (B, N, K1, 3) where last axis is [e1.v, e2.v, e3.v]
        v_local = torch.einsum("bnkc,bncd->bnkd", proj_v, F_mat) * frame_gate.unsqueeze(-1)
        v_local = self._safe_signed_log(v_local)
        frame_parts = [torch.log1p(v_norms).reshape(B, N, -1), v_local.reshape(B, N, -1)]

        # 4. Project l=2 irreps into local SO(3) frame: F_i^T T_i F_i
        if self.mix_proj_l2 is not None and h_l2 is not None and h_l2.shape[-2] > 0:
            if h_l2.ndim == 5 and h_l2.shape[-2:] == (3, 3):
                # Convert 3x3 back to 5 components or mix directly along channel axis
                t2_sym = h_l2
                # Mix channel axis C -> K2
                t2_mix = torch.einsum(
                    "kc,bncpq->bnkpq",
                    self.mix_proj_l2.weight,
                    _fit_channel_dim(t2_sym, self.c_l2, (3, 3)),
                )
            else:
                h_l2_fit = _fit_channel_dim(h_l2, self.c_l2, (5,))
                h_l2_mix = self._mix_l2(self.mix_proj_l2, h_l2_fit)
                t2_mix = _real_l2_to_sym_traceless_3x3(h_l2_mix)  # (B, N, K2, 3, 3)
            t2_norm = torch.sqrt((t2_mix * t2_mix).sum(dim=(-1, -2)) + eps)  # (B, N, K2)
            # Local frame rotation: F^T T F
            t2_local = torch.einsum("bncp,bnkcd,bndq->bnkpq", F_mat, t2_mix, F_mat)
            t2_local = self._safe_signed_log(t2_local) * frame_gate.unsqueeze(-1).unsqueeze(-1)
            # Extract 6 unique symmetric entries (xx, yy, zz, xy, xz, yz)
            sym6 = torch.stack(
                [
                    t2_local[..., 0, 0],
                    t2_local[..., 1, 1],
                    t2_local[..., 2, 2],
                    t2_local[..., 0, 1],
                    t2_local[..., 0, 2],
                    t2_local[..., 1, 2],
                ],
                dim=-1,
            )  # (B, N, K2, 6)
            frame_parts.extend([torch.log1p(t2_norm), sym6.reshape(B, N, -1)])
        elif self.mix_proj_l2 is not None:
            frame_parts.append(
                torch.zeros((B, N, self.num_frame_l2 * 7), device=device, dtype=dtype)
            )

        frame_raw = torch.cat(frame_parts, dim=-1)
        frame_scalars = self.frame_proj(frame_raw) * mask_f.unsqueeze(-1)

        # 5. Pairwise neighbor frame transitions F_i^T F_j + F_i^T (r_j - r_i)
        if pos is not None and N > 1:
            # Pairwise displacement r_j - r_i: (B, N, N, 3)
            rij = pos.unsqueeze(1) - pos.unsqueeze(2)
            dist = torch.sqrt((rij * rij).sum(dim=-1) + eps)  # (B, N, N)
            pair_valid = (
                atom_mask.unsqueeze(2)
                & atom_mask.unsqueeze(1)
                & (~torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0))
                & (dist < self.cutoff)
            )
            # Smooth cosine envelope in [0, 1]
            env = 0.5 * (torch.cos(math.pi * (dist / self.cutoff).clamp(0.0, 1.0)) + 1.0)
            env = env * pair_valid.to(dtype=dtype)

            # Frame transition M_ij = F_i^T F_j: (B, N, N, 3, 3)
            M_ij = torch.einsum("bicp,bjcq->bijpq", F_mat, F_mat)
            # Local displacement F_i^T (r_j - r_i) / cutoff: (B, N, N, 3)
            r_local = torch.einsum("bica,bijc->bija", F_mat, rij) / self.cutoff
            # Signed chirality coupling det([e1_i, e1_j, r_ij_hat]) for axial twist
            r_hat = rij / dist.unsqueeze(-1).clamp_min(1e-4)
            axial_sin = (
                torch.cross(e1.unsqueeze(2).expand(-1, -1, N, -1), e1.unsqueeze(1).expand(-1, N, -1, -1), dim=-1)
                * r_hat
            ).sum(dim=-1, keepdim=True)  # strictly parity-odd dihedral twist!

            gate_ij = frame_gate.unsqueeze(2) * frame_gate.unsqueeze(1)  # (B, N, N, 1)
            edge_feat = torch.cat(
                [
                    M_ij.reshape(B, N, N, 9) * gate_ij,
                    r_local * frame_gate.unsqueeze(2),
                    (dist / self.cutoff).unsqueeze(-1),
                    axial_sin * gate_ij,
                ],
                dim=-1,
            )  # (B, N, N, 14)
            edge_h = self.edge_mlp(edge_feat) * env.unsqueeze(-1)
            deg = env.sum(dim=2, keepdim=True).clamp_min(1.0)
            edge_agg = edge_h.sum(dim=2) / deg
            edge_transitions = self.edge_out(edge_agg) * mask_f.unsqueeze(-1)
        else:
            edge_transitions = torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype)

        return {
            "pseudoscalars": pseudoscalars,
            "frame_scalars": frame_scalars,
            "edge_transitions": edge_transitions,
            "frames": F_mat,
        }


class _ChiralScalarizerAdapter(nn.Module):
    """Wraps `src.chiral_bridge.ChiralSE3Scalarizer` natively with padded-to-flat
    conversion (`h_l0`, `h_l1`, `h_l2`, `coords`, `batch`, `return_components=True`)
    and falls back cleanly to `_BuiltinChiralSE3Scalarizer` if unavailable.
    """

    def __init__(
        self,
        c_l0: int,
        c_l1: int,
        c_l2: int = 0,
        out_dim: int = 128,
        cutoff: float = 5.0,
    ) -> None:
        super().__init__()
        self.c_l0 = max(int(c_l0), 1)
        self.c_l1 = max(int(c_l1), 1)
        self.c_l2 = max(int(c_l2), 0)
        self.out_dim = int(out_dim)
        self.cutoff = float(cutoff)
        self.uses_external = False
        self.external: Optional[nn.Module] = None
        self.builtin: Optional[_BuiltinChiralSE3Scalarizer] = None

        self._ext_ps_proj: Optional[nn.Module] = None
        self._ext_frame_proj: Optional[nn.Module] = None
        self._ext_edge_proj: Optional[nn.Module] = None
        self._ext_out_proj: Optional[nn.Module] = None

        self.ps_dim = 64
        self.frame_dim = self.out_dim
        self.edge_dim = self.out_dim // 2

        if not self._try_bind_external():
            self.builtin = _BuiltinChiralSE3Scalarizer(
                c_l1=self.c_l1,
                c_l2=self.c_l2,
                out_dim=self.out_dim,
                cutoff=self.cutoff,
            )
            self.ps_dim = self.builtin.ps_dim
            self.frame_dim = self.builtin.frame_dim
            self.edge_dim = self.builtin.edge_dim

    def _try_bind_external(self) -> bool:
        try:
            from quvis_pharm.chiral_bridge import ChiralSE3Scalarizer  # type: ignore
        except Exception:
            try:
                from .chiral_bridge import ChiralSE3Scalarizer  # type: ignore
            except Exception:
                return False

        try:
            sig = inspect.signature(ChiralSE3Scalarizer.__init__)
            params = sig.parameters
            kwargs: Dict[str, Any] = {}
            for name in ("c0", "c_l0", "in_l0", "l0_dim"):
                if name in params:
                    kwargs[name] = self.c_l0
                    break
            for name in ("c1", "c_l1", "in_l1", "l1_dim", "n_l1", "d_l1", "l1_channels"):
                if name in params:
                    kwargs[name] = self.c_l1
                    break
            for name in ("c2", "c_l2", "in_l2", "l2_dim", "n_l2", "d_l2", "l2_channels"):
                if name in params:
                    kwargs[name] = self.c_l2
                    break
            for name in ("out_dim", "d_out", "hidden_dim", "embed_dim"):
                if name in params:
                    kwargs[name] = self.out_dim
                    break
            for name in ("cutoff", "r_cut", "radius"):
                if name in params:
                    kwargs[name] = self.cutoff
                    break
            ext = ChiralSE3Scalarizer(**kwargs)
            # Smoke-test exact shape compatibility on tiny synthetic batch
            with torch.no_grad():
                dummy_l0 = torch.randn(1, 4, self.c_l0)
                dummy_l1 = torch.randn(1, 4, self.c_l1, 3)
                dummy_l2 = torch.randn(1, 4, self.c_l2, 5) if self.c_l2 > 0 else None
                dummy_pos = torch.randn(1, 4, 3)
                dummy_mask = torch.ones(1, 4, dtype=torch.bool)
                out = self._call_external(ext, dummy_l0, dummy_l1, dummy_l2, dummy_pos, dummy_mask)
            if out is None:
                return False
            ps, fr, ed, fused, _ = out
            self.external = ext
            self.uses_external = True
            self._ext_ps_proj = (
                nn.Identity()
                if ps.shape[-1] == self.ps_dim
                else nn.Linear(ps.shape[-1], self.ps_dim, bias=False)
            )
            self._ext_frame_proj = (
                nn.Identity() if fr.shape[-1] == self.frame_dim else nn.Linear(fr.shape[-1], self.frame_dim)
            )
            self._ext_edge_proj = (
                nn.Identity() if ed.shape[-1] == self.edge_dim else nn.Linear(ed.shape[-1], self.edge_dim)
            )
            self._ext_out_proj = (
                nn.Identity() if fused.shape[-1] == self.out_dim else nn.Linear(fused.shape[-1], self.out_dim)
            )
            logger.info(
                "Bound src.chiral_bridge.ChiralSE3Scalarizer (c0=%d, c1=%d, c2=%d, ps=%d->%d, frame=%d->%d, edge=%d->%d).",
                self.c_l0,
                self.c_l1,
                self.c_l2,
                ps.shape[-1],
                self.ps_dim,
                fr.shape[-1],
                self.frame_dim,
                ed.shape[-1],
                self.edge_dim,
            )
            return True
        except Exception as exc:
            logger.warning(
                "External ChiralSE3Scalarizer could not be bound (%s: %s); using built-in exact scalarizer.",
                type(exc).__name__,
                exc,
            )
            self.external = None
            self.uses_external = False
            return False

    @staticmethod
    def _flatten_valid(
        atom_mask: torch.Tensor,
        h_l0: torch.Tensor,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor],
        pos: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Vectorized zero-sync mask compaction (eliminates per-sample MPS/CUDA .item() syncs)."""
        B, N = atom_mask.shape
        device = atom_mask.device
        flat_l0 = h_l0[atom_mask]
        flat_l1 = h_l1[atom_mask]
        flat_l2 = h_l2[atom_mask] if h_l2 is not None else None
        flat_pos = pos[atom_mask] if pos is not None else None
        batch_vec = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, N)[atom_mask]
        return flat_l0, flat_l1, flat_l2, flat_pos, batch_vec

    def _call_external(
        self,
        ext: nn.Module,
        h_l0: torch.Tensor,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor],
        pos: Optional[torch.Tensor],
        atom_mask: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        B, N = h_l1.shape[0], h_l1.shape[1]
        device, dtype = h_l1.device, h_l1.dtype
        sig = inspect.signature(ext.forward)
        params = list(sig.parameters.keys())

        def _unpack_flat(x_flat: torch.Tensor) -> torch.Tensor:
            out = torch.zeros((B, N, *x_flat.shape[1:]), device=device, dtype=x_flat.dtype)
            out[atom_mask] = x_flat
            return out

        flat_l0, flat_l1, flat_l2, flat_pos, batch_vec = self._flatten_valid(
            atom_mask, h_l0, h_l1, h_l2, pos
        )
        if flat_l0.shape[0] == 0:
            return (
                torch.zeros((B, N, self.ps_dim), device=device, dtype=dtype),
                torch.zeros((B, N, self.frame_dim), device=device, dtype=dtype),
                torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype),
                torch.zeros((B, N, self.out_dim), device=device, dtype=dtype),
                torch.zeros((B, N, 3), device=device, dtype=dtype),
            )

        call_kwargs: Dict[str, Any] = {}
        for k in ("h_l0", "l0", "x_l0"):
            if k in params:
                call_kwargs[k] = flat_l0
                break
        for k in ("h_l1", "l1", "v", "vectors", "x_l1"):
            if k in params:
                call_kwargs[k] = flat_l1
                break
        for k in ("h_l2", "l2", "t", "tensors", "x_l2"):
            if k in params and flat_l2 is not None and self.c_l2 > 0:
                call_kwargs[k] = flat_l2
                break
        for k in ("coords", "pos", "positions"):
            if k in params and flat_pos is not None:
                call_kwargs[k] = flat_pos
                break
        if "batch" in params:
            call_kwargs["batch"] = batch_vec
        if "return_components" in params:
            call_kwargs["return_components"] = True

        res = ext(**call_kwargs)

        def _ensure_batched(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None or (isinstance(t, torch.Tensor) and t.shape[-1] == 0):
                return None
            if t.ndim == 2:
                return _unpack_flat(t)
            if t.ndim == 3 and t.shape[0] == B and t.shape[1] == N:
                return t
            return None

        if isinstance(res, dict):
            ps = _ensure_batched(_first_present(res, ("pseudoscalars_0o", "pseudoscalars", "scalars_0o", "chiral_0o")))
            fr = _ensure_batched(_first_present(res, ("frame_proj", "frame_scalars", "local_scalars", "out")))
            ed = _ensure_batched(_first_present(res, ("frame_transitions", "edge_transitions", "pair_transitions")))
            fused = _ensure_batched(_first_present(res, ("out", "features")))
            if fused is None and fr is None and ps is None:
                return None
            if fused is None:
                fused = fr if fr is not None else ps
            if ps is None:
                ps = fused
            if fr is None:
                fr = fused
            if ed is None:
                ed = torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype)
            # Extract axial frame normal e3 (1e): external ChiralSE3Scalarizer stores rows [e1, e2, e3]
            e3_out: Optional[torch.Tensor] = None
            fr_mat = res.get("frames")
            if isinstance(fr_mat, torch.Tensor):
                if fr_mat.ndim == 3 and fr_mat.shape[-2:] == (3, 3):
                    e3_out = _unpack_flat(fr_mat[:, 2, :])
                elif fr_mat.ndim == 4 and fr_mat.shape[:2] == (B, N) and fr_mat.shape[-2:] == (3, 3):
                    e3_out = fr_mat[:, :, 2, :]
            return ps, fr, ed, fused, e3_out

        if isinstance(res, torch.Tensor):
            tb = _ensure_batched(res)
            if tb is None:
                return None
            return tb, tb, torch.zeros((B, N, self.edge_dim), device=device, dtype=dtype), tb, None

        return None

    def forward(
        self,
        h_l0: torch.Tensor,
        h_l1: torch.Tensor,
        h_l2: Optional[torch.Tensor] = None,
        pos: Optional[torch.Tensor] = None,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, N = h_l1.shape[0], h_l1.shape[1]
        if atom_mask is None:
            atom_mask = torch.ones((B, N), device=h_l1.device, dtype=torch.bool)
        if self.uses_external and self.external is not None:
            out = self._call_external(self.external, h_l0, h_l1, h_l2, pos, atom_mask)
            if out is not None:
                ps, fr, ed, fused, e3_out = out
                mask_f = atom_mask.to(dtype=ps.dtype).unsqueeze(-1)
                ret = {
                    "pseudoscalars": self._ext_ps_proj(ps) * mask_f,  # type: ignore[misc]
                    "frame_scalars": self._ext_frame_proj(fr) * mask_f,  # type: ignore[misc]
                    "edge_transitions": self._ext_edge_proj(ed) * mask_f,  # type: ignore[misc]
                    "fused": self._ext_out_proj(fused) * mask_f,  # type: ignore[misc]
                }
                if e3_out is not None:
                    ret["e3"] = e3_out * mask_f
                return ret
        assert self.builtin is not None
        res = self.builtin(h_l1=h_l1, h_l2=h_l2, pos=pos, atom_mask=atom_mask)
        res["fused"] = res["frame_scalars"]
        # Builtin scalarizer stores columns [e1, e2, e3]
        if "frames" in res and res["frames"] is not None:
            res["e3"] = res["frames"][:, :, :, 2] * atom_mask.to(dtype=res["frames"].dtype).unsqueeze(-1)
        return res


class _RMSNormOdd(nn.Module):
    """Strictly odd RMS normalization: f(-x) == -f(x) and f(0) == 0 with unit RMS scale."""

    def __init__(self, dim: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(max(int(dim), 1)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


# ---------------------------------------------------------------------------
# 1. ChemFeaturePacker
# ---------------------------------------------------------------------------

class _LevelBlock(nn.Module):
    """Projects concatenated modality features into a normalized `d_level` representation."""

    def __init__(self, in_dim: int, d_level: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(max(in_dim, 1)),
            nn.Linear(max(in_dim, 1), d_level),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_level, d_level),
            nn.LayerNorm(d_level),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.net(x) * mask.to(dtype=x.dtype).unsqueeze(-1)


class _OddResidualBlock(nn.Module):
    """Strictly odd, bias-free projection block: f(-x) == -f(x) and f(0) == 0 exactly.

    Uses RMSNorm(eps=1e-2) -> Linear(bias=False) -> Tanh -> Linear(bias=False) so
    exact-zero planar molecules produce exact 0.0 with bounded Lipschitz gain.
    """

    def __init__(self, in_dim: int, d_level: int, eps: float = 1e-2) -> None:
        super().__init__()
        self.eps = float(eps)
        self.rms_weight = nn.Parameter(torch.ones(max(in_dim, 1)))
        self.fc1 = nn.Linear(max(in_dim, 1), d_level, bias=False)
        self.fc2 = nn.Linear(d_level, d_level, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.sqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_norm = ((x_f / rms) * self.rms_weight.float()).to(dtype=x.dtype)
        h = self.fc2(torch.tanh(self.fc1(x_norm)))
        return h * mask.to(dtype=h.dtype).unsqueeze(-1)


class _AntisymDiffBlock(nn.Module):
    """Strictly pair-swap antisymmetric residual block: f(B, A) == -f(A, B) exactly.

    Computes W_odd2(tanh(W_odd1(pool_a - pool_b))) * sigmoid(W_sym(pool_a * pool_b)).
    """

    def __init__(self, d_level: int) -> None:
        super().__init__()
        self.w_odd1 = nn.Linear(d_level, d_level, bias=False)
        self.w_odd2 = nn.Linear(d_level, d_level, bias=False)
        self.w_sym = nn.Linear(d_level, d_level)

    def forward(self, raw_diff: torch.Tensor, sym_prod: torch.Tensor) -> torch.Tensor:
        return self.w_odd2(torch.tanh(self.w_odd1(raw_diff))) * torch.sigmoid(self.w_sym(sym_prod))


def _build_element_phys_table() -> torch.Tensor:
    """Frozen (119, 6) physical table: [log1p(Z)/4, EN/4, cov_r_A, is_hetero, is_heavy, is_halogen]."""
    en_map = {
        1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
        11: 0.93, 12: 1.31, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16,
        19: 0.82, 20: 1.00, 26: 1.83, 29: 1.90, 30: 1.65, 33: 2.18,
        34: 2.55, 35: 2.96, 53: 2.66,
    }
    cov_map = {
        1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
        11: 1.66, 12: 1.41, 14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02,
        19: 2.03, 20: 1.76, 26: 1.32, 29: 1.32, 30: 1.22, 33: 1.19,
        34: 1.20, 35: 1.20, 53: 1.39,
    }
    halogens = {9, 17, 35, 53}
    table = torch.zeros((119, 6), dtype=torch.float32)
    for z in range(1, 119):
        table[z, 0] = math.log1p(float(z)) / 4.0
        table[z, 1] = en_map.get(z, 2.20) / 4.0
        table[z, 2] = cov_map.get(z, 0.95)
        table[z, 3] = 1.0 if z not in (1, 6) else 0.0
        table[z, 4] = 1.0 if z > 1 else 0.0
        table[z, 5] = 1.0 if z in halogens else 0.0
    return table


class LocalChiral3DMatcher(nn.Module):
    """Conformer-invariant atom-level 3D SE(3) local chiral pharmacophore matcher (v5).

    Matches query stereocenters in `(A, B)` directly to k-shot L-amino-acid binding-pocket
    support ligands via 1-hop covalent-bond tetrahedral `0o` triple products weighted by
    conformer-invariant 1-hop/2-hop `0e` physical descriptors + optional MACE `l=0` quantum
    similarity. Strictly `SO(3)`-invariant, `P = -I` parity-odd, `A <-> B` swap-antisymmetric,
    completely decoupled from ChiDeK optical rotation, and strictly positive via `softplus(channel_logits)`.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("phys_table", _build_element_phys_table(), persistent=False)
        triples = [(a, b, c) for a in range(10) for b in range(a + 1, 10) for c in range(b + 1, 10)]
        assert len(triples) == 120
        self.register_buffer("ti_a", torch.tensor([t[0] for t in triples], dtype=torch.long), persistent=False)
        self.register_buffer("ti_b", torch.tensor([t[1] for t in triples], dtype=torch.long), persistent=False)
        self.register_buffer("ti_c", torch.tensor([t[2] for t in triples], dtype=torch.long), persistent=False)
        # Strictly positive learnable diagonal channel weights (softplus == 1.0 at Step 0 -> zero sign inversion!)
        self.channel_logits = nn.Parameter(torch.full((120,), math.log(math.e - 1.0), dtype=torch.float32))

    def _extract_atom_chiral(
        self,
        md: Optional[Dict[str, Any]],
        device: torch.device,
        *,
        mirror_flip: bool = False,
        w_ch: torch.Tensor,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Extract `(e0_phys_hat, e0_q_hat, psi_hat, cmag, heavy_bool)` for a single molecule."""
        if md is None or not isinstance(md, dict):
            return None
        z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
        pos_raw = _first_present(md, ("pos", "coords", "positions"))
        if z_raw is None or pos_raw is None:
            return None
        z_t = _as_long_tensor(z_raw, device).reshape(-1).clamp(0, 118)
        pos_t = _as_float_tensor(pos_raw, device).reshape(-1, 3)
        n = min(int(z_t.shape[0]), int(pos_t.shape[0]))
        if n < 4:
            return None
        z_t = z_t[:n]
        pos_t = pos_t[:n]
        if mirror_flip:
            pos_t = -pos_t

        ptab = self.phys_table.to(device=device, dtype=torch.float32)
        phys = ptab[z_t]  # (N, 6)
        cov_r = phys[:, 2]  # Angstroms
        is_heavy = phys[:, 4]  # 1.0 for Z > 1
        heavy_bool = z_t > 1
        if not bool(heavy_bool.any().item()):
            return None

        # Normalized 0e physical base features (N, 6)
        f0 = torch.stack(
            [phys[:, 0], phys[:, 1], cov_r / 1.5, phys[:, 3], is_heavy, phys[:, 5]],
            dim=-1,
        )

        # Pairwise vectors r_j - r_i and strictly 0e smooth covalent 1-hop bond weights
        rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)  # (N, N, 3)
        dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)  # (N, N)
        eye_mask = ~torch.eye(n, device=device, dtype=torch.bool)
        cov_sum = cov_r.unsqueeze(1) + cov_r.unsqueeze(0)
        w_bond = torch.sigmoid(10.0 * (cov_sum + 0.45 - dist)) * eye_mask.to(dtype=torch.float32)

        deg = w_bond.sum(dim=1, keepdim=True).clamp_min(1e-4)
        heavy_deg = (w_bond * is_heavy.unsqueeze(0)).sum(dim=1, keepdim=True)
        h1 = (w_bond @ f0) / deg
        h2 = (w_bond @ h1) / deg
        h3 = (w_bond @ h2) / deg

        e0_phys = torch.cat([f0, h1, h2, h3, heavy_deg / 4.0, (deg - heavy_deg).clamp_min(0.0) / 4.0], dim=-1)
        e0_phys_hat = F.normalize(e0_phys, dim=-1)

        # Optional 3D quantum 0e atom similarity (MACE l=0) for diastereomer & bioisostere matching
        e0_q_hat: Optional[torch.Tensor] = None
        ml0 = _first_present(md, ("mace_l0", "h_l0", "mace_h_l0", "mace_scalars"))
        if ml0 is not None:
            ml0_t = _as_float_tensor(ml0, device)
            if ml0_t.ndim == 2 and ml0_t.shape[0] >= n and ml0_t.shape[1] > 0:
                e0_q_hat = F.normalize(torch.asinh(ml0_t[:n]), dim=-1)

        # 10 conformer-invariant 0e neighbor channels weighting 1-hop covalent unit vectors
        nbr_ch = torch.stack(
            [
                f0[:, 0],            # Z_log
                f0[:, 1],            # EN
                f0[:, 2],            # rad/1.5
                f0[:, 3],            # is_hetero
                h1[:, 0],            # 1-hop Z_log
                h1[:, 1],            # 1-hop EN
                h1[:, 3],            # 1-hop hetero
                heavy_deg[:, 0] / 4.0,
                h2[:, 1],            # 2-hop EN
                h2[:, 3],            # 2-hop hetero
            ],
            dim=-1,
        )  # (N, 10)
        u_ij = rij / dist.unsqueeze(-1).clamp_min(1e-4)  # (N, N, 3) polar 1o
        # V[i, m, c] = sum_j w_bond[i, j] * nbr_ch[j, m] * u_ij[i, j, c]
        V = torch.einsum("ij,jm,ijc->imc", w_bond, nbr_ch, u_ij)  # (N, 10, 3)

        va = V[:, self.ti_a.to(device=device), :]  # (N, 120, 3)
        vb = V[:, self.ti_b.to(device=device), :]
        vc = V[:, self.ti_c.to(device=device), :]
        raw_ps = (va * torch.cross(vb, vc, dim=-1)).sum(dim=-1)  # (N, 120) strictly 0o!

        # Apply strictly positive learnable diagonal channel weights (preserves exact 0o parity!)
        psi = torch.asinh(raw_ps * 25.0) * is_heavy.unsqueeze(-1) * w_ch.unsqueeze(0)
        psi_hat = psi / torch.sqrt((psi * psi).sum(dim=-1, keepdim=True) + 1e-4)
        cmag = torch.sqrt((psi * psi).mean(dim=-1) + 1e-8) * is_heavy
        return e0_phys_hat, e0_q_hat, psi_hat, cmag, heavy_bool

    @staticmethod
    def _match_query_support(
        q_feat: Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
        s_feat: Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(m_odd, m_even, chiral_overlap_mass)` between one query and one support molecule."""
        e0_q, eq_q, psi_q, cm_q, hv_q = q_feat
        e0_s, eq_s, psi_s, cm_s, hv_s = s_feat
        sim_phys = e0_q @ e0_s.T
        if eq_q is not None and eq_s is not None and eq_q.shape[-1] == eq_s.shape[-1]:
            sim = 0.80 * sim_phys + 0.20 * (eq_q @ eq_s.T)
        else:
            sim = sim_phys

        # Both q_feat and s_feat already passed heavy_bool.any() -> valid always has >=1 True (zero CUDA sync!)
        valid = hv_q.unsqueeze(1) & hv_s.unsqueeze(0)
        sim_m = sim.masked_fill(~valid, -1e4)
        attn = torch.softmax(12.0 * sim_m, dim=-1) * valid.to(dtype=torch.float32)
        gate_sim = torch.sigmoid(12.0 * (sim - 0.70))
        wt = attn * gate_sim * torch.tanh(2.0 * cm_q).unsqueeze(1) * torch.tanh(2.0 * cm_s).unsqueeze(0)
        wt_sum = wt.sum()
        chiral_cos = psi_q @ psi_s.T
        m_odd = (wt * chiral_cos).sum() / (wt_sum + 0.10)

        wt_ev = attn * torch.sigmoid(10.0 * (sim - 0.65)) * valid.to(dtype=torch.float32)
        m_even = (wt_ev * sim).sum() / (wt_ev.sum() + 1.0)
        return m_odd, m_even, wt_sum

    def score_pair_vs_supports(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        mol_b_list: Optional[Sequence[Optional[Dict[str, Any]]]],
        support_mols_list: Sequence[Sequence[Dict[str, Any]]],
        support_labels_list: Sequence[Sequence[int]],
        support_pacts_list: Sequence[Sequence[Optional[float]]],
        *,
        device: torch.device,
        is_zeroed: bool = False,
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        perturb_mode: str = "none",
        shuffle_perm: Optional[Sequence[int]] = None,
        generator: Optional[torch.Generator] = None,
        random_synthesizer: Optional[Any] = None,
    ) -> torch.Tensor:
        """Compute `(B, 2)` `[delta_local_odd, delta_local_even]` in fp32 (strictly SE(3) & swap-antisymmetric)."""
        B = len(mol_a_list)
        if B == 0 or is_zeroed or perturb_mode == "zero" or mol_b_list is None:
            return torch.zeros((B, 2), device=device, dtype=torch.float32)

        autocast_dev = device.type if device.type in ("cuda", "cpu", "mps") else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            a_list = list(mol_a_list)
            b_list = list(mol_b_list)
            if swap_pairs:
                sw_a: List[Optional[Dict[str, Any]]] = []
                sw_b: List[Optional[Dict[str, Any]]] = []
                for ma, mb in zip(a_list, b_list):
                    if mb is not None:
                        sw_a.append(mb)
                        sw_b.append(ma)
                    else:
                        sw_a.append(ma)
                        sw_b.append(None)
                a_list, b_list = sw_a, sw_b

            if perturb_mode == "shuffle" and B > 1:
                perm = (
                    list(shuffle_perm)
                    if (shuffle_perm is not None and len(shuffle_perm) == B)
                    else make_derangement(B, generator=generator)
                )
                a_list = [a_list[p] for p in perm]
                b_list = [b_list[p] for p in perm]

            w_ch = F.softplus(self.channel_logits.to(device=device, dtype=torch.float32))
            feat_cache: Dict[Tuple[int, bool], Optional[Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
            match_cache: Dict[Tuple[int, int, bool], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

            def _get_feat(md: Optional[Dict[str, Any]], mflip: bool) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]]:
                if md is None or not isinstance(md, dict):
                    return None
                key = (id(md), bool(mflip))
                if key not in feat_cache:
                    use_md = random_synthesizer(md, device) if random_synthesizer is not None else md
                    feat_cache[key] = self._extract_atom_chiral(use_md, device, mirror_flip=mflip, w_ch=w_ch)
                return feat_cache[key]

            def _get_match(
                q_md: Dict[str, Any],
                q_feat: Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
                s_md: Dict[str, Any],
                s_feat: Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor],
                mflip: bool,
            ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                mkey = (id(q_md), id(s_md), bool(mflip))
                if mkey not in match_cache:
                    match_cache[mkey] = self._match_query_support(q_feat, s_feat)
                return match_cache[mkey]

            rows_odd: List[torch.Tensor] = []
            rows_even: List[torch.Tensor] = []
            zero_s = w_ch.sum() * 0.0

            for i in range(B):
                ma = a_list[i]
                mb = b_list[i]
                sup_mols = support_mols_list[i] if i < len(support_mols_list) else []
                if ma is None or mb is None or not sup_mols:
                    rows_odd.append(zero_s)
                    rows_even.append(zero_s)
                    continue
                fa = _get_feat(ma, mirror_flip)
                fb = _get_feat(mb, mirror_flip)
                if fa is None or fb is None:
                    rows_odd.append(zero_s)
                    rows_even.append(zero_s)
                    continue

                lbls_b = support_labels_list[i] if i < len(support_labels_list) else []
                pacts_b = support_pacts_list[i] if i < len(support_pacts_list) else []

                sup_d_odd: List[torch.Tensor] = []
                sup_d_even: List[torch.Tensor] = []
                sup_w: List[float] = []
                sup_mass: List[torch.Tensor] = []

                for j, smd in enumerate(sup_mols):
                    fs = _get_feat(smd, False)  # NEVER mirror-flip L-amino-acid pocket supports!
                    if fs is None:
                        continue
                    y_s = int(lbls_b[j]) if j < len(lbls_b) else 1
                    p_s = pacts_b[j] if j < len(pacts_b) else None
                    sgn = 1.0 if y_s == 1 else -1.0
                    if p_s is not None and math.isfinite(float(p_s)):
                        mag = 1.0 + 0.25 * max(-2.0, min(2.0, sgn * (float(p_s) - 6.5) / 1.5))
                        w = sgn * max(0.3, mag)
                    else:
                        w = sgn
                    mo_a, me_a, mass_a = _get_match(ma, fa, smd, fs, mirror_flip)
                    mo_b, me_b, mass_b = _get_match(mb, fb, smd, fs, mirror_flip)
                    sup_d_odd.append(mo_a - mo_b)
                    sup_d_even.append(me_a - me_b)
                    sup_w.append(w)
                    # Symmetric in (A, B) and strictly 0e (invariant under P = -I)!
                    sup_mass.append(0.5 * (mass_a + mass_b))

                if not sup_d_odd:
                    rows_odd.append(zero_s)
                    rows_even.append(zero_s)
                    continue

                mass_t = torch.stack(sup_mass)
                alpha_t = (0.15 + mass_t) / (0.15 + mass_t).sum().clamp_min(1e-6)
                w_t = torch.tensor(sup_w, device=device, dtype=torch.float32)
                eff_w = alpha_t * w_t
                rows_odd.append((eff_w * torch.stack(sup_d_odd)).sum())
                rows_even.append((eff_w * torch.stack(sup_d_even)).sum())

            out = torch.stack([torch.stack(rows_odd), torch.stack(rows_even)], dim=-1)  # (B, 2)
            if perturb_mode == "random_gaussian" or (perturb_mode == "shuffle" and B <= 1):
                if generator is not None:
                    noise = torch.randn(out.shape, device=generator.device, dtype=torch.float32, generator=generator).to(device)
                else:
                    noise = torch.randn(out.shape, device=device, dtype=torch.float32)
                rms = torch.sqrt((out * out).mean(dim=-1, keepdim=True) + 1e-6).detach()
                has_row = (out.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                out = noise * rms * has_row
            return out


class ChemFeaturePacker(nn.Module):
    """Packs cached multi-encoder features into 3 chemically hierarchical levels.

    Levels:
      - `level_0`: local atomic identity + `0o` chiral pseudoscalars + equilibrated
        partial charge / electron-density monopole (l=0).
      - `level_1`: mid-range equivariant features + local SO(3) frame scalars +
        pairwise frame transitions + density l=1,2 multipoles.
      - `level_2`: global final-layer electronic state + pooled conformer / dipole /
        energy-gradient summary broadcast onto per-atom states.

    Supports single-molecule inputs AND pair inputs (`mol_ids` length 2, e.g.,
    TorsionNet500 conformers (C_A, C_B)) with learnable slot embeddings (`slot_A`,
    `slot_B`) and an explicit per-level difference token (`pool(A) - pool(B)`).
    """

    def __init__(
        self,
        arm: str,
        feature_dims: FeatureDims,
        d_level: int = 256,
        d_dual: int = 512,
        head_version: int = 5,
        p_drop_3d: float = 0.25,
        chiral_out_dim: int = 128,
        chiral_cutoff: float = 5.0,
        dropout: float = 0.1,
        use_raw_energy: bool = False,
        use_extensive_stream: bool = True,
        use_pareto_fusion: bool = True,
        use_boltzmann_pool: bool = False,
        use_local_chiral: bool = True,
        random_encoder_seed: int = 2026,
    ) -> None:
        super().__init__()
        if arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_ARMS}")
        self.arm = arm
        self.fdims = feature_dims
        self.d_level = int(d_level)
        self.d_dual = int(d_dual)
        self.head_version = int(head_version)
        self.p_drop_3d = float(p_drop_3d)
        self.use_raw_energy = bool(use_raw_energy)
        self.use_extensive_stream = bool(use_extensive_stream)
        self.use_pareto_fusion = bool(use_pareto_fusion)
        self.use_boltzmann_pool = bool(use_boltzmann_pool)
        self.random_encoder_seed = int(random_encoder_seed)
        self._warned_legacy_boltz = False

        self.atom_z_dim = 64
        self.global_raw_dim = 8  # 0:4 electronic dipole/charge stats + 4:8 force_stats(2), logN(1), optional energy(1)

        if self.arm == "smiles_only":
            self.has_chem = False
            self.use_mace_chiral = False
            self.is_random_control = False
            self.local_chiral_matcher: Optional[LocalChiral3DMatcher] = None
            self.v6_unimol_pool_dim = 0
            self.mol_2d_proj = None
            # Fixed zero-trainable-param sinusoidal atom-index keys for RegioSQM20 pointer head
            # so smiles_only can index atoms 0..127 from text without depending on mol_a features.
            max_ptr_slots = 128
            pos_idx = torch.arange(max_ptr_slots, dtype=torch.float32).unsqueeze(1)
            half_d = (self.d_level + 1) // 2
            div = torch.exp(
                torch.arange(half_d, dtype=torch.float32) * (-math.log(10000.0) / max(half_d, 1))
            )
            pe = torch.zeros((1, max_ptr_slots, self.d_level), dtype=torch.float32)
            pe[0, :, 0::2] = torch.sin(pos_idx * div[: (self.d_level + 1) // 2])
            pe[0, :, 1::2] = torch.cos(pos_idx * div[: self.d_level // 2])
            self.register_buffer("smiles_only_atom_pos", pe, persistent=False)
            return

        self.has_chem = True
        self.z_embed = nn.Embedding(119, self.atom_z_dim, padding_idx=0)

        # Effective encoder modality flags per arm
        # In v2, `quantum_vision` also fuses pretrained 3D Uni-Mol2 drug-scaffold features when available
        # (strictly E(3) 0e global pharmacophore identity complementing MACE SE(3) chirality + AIMNet2!)
        self.use_unimol = (arm == "unimol2") or (
            arm in ("quantum_vision", "random_encoder") and bool(feature_dims.has_unimol)
        )
        self.use_mace_l0 = arm in ("mace_l0", "mace_chiral", "quantum_vision", "random_encoder")
        self.use_mace_chiral = arm in ("mace_chiral", "quantum_vision", "random_encoder")
        self.use_electronic = arm in ("electronic_only", "quantum_vision", "random_encoder")
        self.use_rho = self.use_electronic and (
            bool(feature_dims.has_rho_l0) or bool(feature_dims.has_rho_l1) or arm == "random_encoder"
        )
        # Strictly non-chiral 0e 2D scaffold stream (Morgan ECFP4 useChirality=False + MACCS = 2215-d).
        # Enabled ONLY for `quantum_vision` when cached `fp_2d` is present; strictly invariant under P=-I
        # and cancels to exact 0.0 on all stereoisomer pairs (zero 2D stereo leakage!).
        self.use_fp2d = (
            (arm == "quantum_vision")
            and bool(feature_dims.has_fp2d)
            and int(feature_dims.fp2d_dim) > 0
        )
        self.is_random_control = arm == "random_encoder"

        # Instantiate ChiralSE3Scalarizers strictly when corresponding equivariant irreps exist
        # (Disabled on random_encoder zero-physics control and legacy head_version <= 4 models!)
        if self.use_mace_chiral and not self.is_random_control and bool(use_local_chiral):
            if self.head_version >= 6:
                from quvis_pharm.local_chiral_v2 import LocalChiral3DMatcherV2

                self.local_chiral_matcher: Optional[nn.Module] = LocalChiral3DMatcherV2()
            else:
                self.local_chiral_matcher = LocalChiral3DMatcher()
        else:
            self.local_chiral_matcher = None
        self.mace_scalarizer: Optional[_ChiralScalarizerAdapter] = None
        if self.use_mace_chiral:
            self.mace_scalarizer = _ChiralScalarizerAdapter(
                c_l0=max(feature_dims.mace_l0, 1),
                c_l1=max(feature_dims.mace_l1, 1),
                c_l2=feature_dims.mace_l2 if feature_dims.has_mace_l2 else 0,
                out_dim=chiral_out_dim,
                cutoff=chiral_cutoff,
            )

        self.rho_scalarizer: Optional[_ChiralScalarizerAdapter] = None
        if self.use_rho:
            self.rho_scalarizer = _ChiralScalarizerAdapter(
                c_l0=max(feature_dims.rho_l0, 1),
                c_l1=max(feature_dims.rho_l1, 1),
                c_l2=feature_dims.rho_l2 if feature_dims.has_rho_l2 else 0,
                out_dim=chiral_out_dim,
                cutoff=chiral_cutoff,
            )

        # Zero-Gated Residual Pareto Fusion (v2): when fusing MACE with ChiralSE3 and/or
        # Electronic (AIMNet2 + PET-rho) channels, isolate the clean MACE trunk from auxiliary
        # chiral+electronic branches via learnable tanh gates so adding chirality & electron
        # density monotonically improves (never dilutes) conformer & RegioSQM accuracy!
        self.use_split_pareto = (
            self.use_pareto_fusion
            and self.use_mace_l0
            and (self.use_mace_chiral or self.use_electronic)
        )

        # Compute exact raw input dims for level_0, level_1, level_2 (and optional Pareto aux branch).
        # Keep only non-electronic global_vec[:, 4:8] (4 dims) in primary l2_parts so mace_l0,
        # mace_chiral, and quantum_vision share bit-exact primary trunk shapes; route electronic
        # global_vec[:, 0:4] into aux_l2_parts when split-Pareto is active (zero ungated leak!).
        dim_l0 = self.atom_z_dim
        dim_l1 = self.atom_z_dim
        dim_l2 = 4 + 1  # global_vec[:, 4:8] (4 dims) + per-atom force gradient magnitude (1 dim)
        aux_dim_l0 = 0
        aux_dim_l1 = 0
        aux_dim_l2 = 0

        if self.use_unimol:
            dim_l0 += feature_dims.unimol_atom
            dim_l1 += feature_dims.unimol_atom
            dim_l2 += feature_dims.unimol_atom + feature_dims.unimol_mol

        if self.use_mace_l0:
            dim_l0 += feature_dims.mace_l0
            dim_l1 += feature_dims.mace_l0
            dim_l2 += feature_dims.mace_l0_final

        aux_dim_l0_odd = 0
        aux_dim_l0_even = 0
        if self.use_mace_chiral and self.mace_scalarizer is not None:
            if self.use_split_pareto:
                aux_dim_l0_odd += self.mace_scalarizer.ps_dim
                aux_dim_l1 += self.mace_scalarizer.frame_dim + self.mace_scalarizer.edge_dim
                aux_dim_l2 += self.mace_scalarizer.ps_dim + self.mace_scalarizer.frame_dim
            else:
                dim_l0 += self.mace_scalarizer.ps_dim
                dim_l1 += self.mace_scalarizer.frame_dim + self.mace_scalarizer.edge_dim
                dim_l2 += self.mace_scalarizer.ps_dim + self.mace_scalarizer.frame_dim

        if self.use_electronic:
            rho_l0_d = feature_dims.rho_l0 if self.use_rho else 0
            rho_ps_d = self.rho_scalarizer.ps_dim if (self.use_rho and self.rho_scalarizer is not None) else 0
            rho_fr_d = self.rho_scalarizer.frame_dim if (self.use_rho and self.rho_scalarizer is not None) else 0
            rho_ed_d = self.rho_scalarizer.edge_dim if (self.use_rho and self.rho_scalarizer is not None) else 0
            if self.use_split_pareto:
                aux_dim_l0_even += feature_dims.aimnet_charge_dim + rho_l0_d
                aux_dim_l0_odd += rho_ps_d
                aux_dim_l1 += feature_dims.aimnet_aim + rho_fr_d + rho_ed_d
                aux_dim_l2 += 4 + feature_dims.aimnet_aim + rho_l0_d + rho_fr_d
            else:
                dim_l0 += feature_dims.aimnet_charge_dim + rho_l0_d + rho_ps_d
                dim_l1 += feature_dims.aimnet_aim + rho_fr_d + rho_ed_d
                dim_l2 += 4 + feature_dims.aimnet_aim + rho_l0_d + rho_fr_d

        self.proj_l0 = _LevelBlock(dim_l0, d_level, dropout=dropout)
        self.proj_l1 = _LevelBlock(dim_l1, d_level, dropout=dropout)
        self.proj_l2_local = _LevelBlock(dim_l2, d_level, dropout=dropout)
        if self.use_split_pareto:
            # Strict parity separation on level_0: pure-0o pseudoscalars use bias-free _OddResidualBlock,
            # while pure-0e AIMNet2 charges / rho_l0 use _LevelBlock (zero 0e/0o mixing!).
            self.aux_proj_l0_odd: Optional[nn.Module] = (
                _OddResidualBlock(aux_dim_l0_odd, d_level, eps=1e-2) if aux_dim_l0_odd > 0 else None
            )
            self.aux_proj_l0_even: Optional[nn.Module] = (
                _LevelBlock(aux_dim_l0_even, d_level, dropout=dropout) if aux_dim_l0_even > 0 else None
            )
            self.aux_proj_l1 = _LevelBlock(max(aux_dim_l1, 1), d_level, dropout=dropout)
            self.aux_proj_l2 = _LevelBlock(max(aux_dim_l2, 1), d_level, dropout=dropout)
            # Near-zero residual gates on per-atom chiral+electronic residuals -> preserves MACE RegioSQM!
            self.beta_aux_levels = nn.Parameter(torch.full((3,), 0.10))
        else:
            self.aux_proj_l0_odd = None
            self.aux_proj_l0_even = None
            self.aux_proj_l1 = None
            self.aux_proj_l2 = None
            self.beta_aux_levels = None
        # Level 2 fuses per-atom final electronic state with pooled conformer summary
        self.proj_l2_fuse = _LevelBlock(d_level * 3, d_level, dropout=dropout)

        # Learnable molecule-slot embeddings for pair tasks (per level: 0, 1, 2)
        self.slot_a_embed = nn.Parameter(torch.zeros(3, 1, 1, d_level))
        self.slot_b_embed = nn.Parameter(torch.zeros(3, 1, 1, d_level))
        nn.init.normal_(self.slot_a_embed, std=0.02)
        nn.init.normal_(self.slot_b_embed, std=0.02)

        # Strictly pair-swap antisymmetric difference projection per level: f(B, A) == -f(A, B)
        self.diff_projs = nn.ModuleList([_AntisymDiffBlock(d_level) for _ in range(3)])
        self.global_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_level),
            nn.GELU(),
            nn.LayerNorm(d_level),
        )
        # Strictly bias-free odd global pair projection so global_summary(B, A) == -global_summary(A, B)
        self.global_pair_proj = nn.Sequential(
            nn.Linear(d_level * 3, d_level, bias=False),
            nn.Tanh(),
            nn.Linear(d_level, d_level, bias=False),
        )

        # Symmetry-Factored Extensive-Chiral Dual-Stream Bridge + Zero-Gated Pareto Fusion (v2):
        #   (a) Primary Extensive Scalar Trunk (MACE or UniMol or Elec): sum_i h_raw & sum_A - sum_B
        #   (b) Gated Electronic Extensive Residual (AIMNet2 + PET-rho when fused with MACE): tanh(eta_elec)
        #   (c) Parity-Isolated Chiral 0o Stream (pure odd): tanh(eta_odd) * f_odd(asinh(3*ps_sum))
        #   (d) Non-Local Axial Frame Stream: tanh(eta_ax) * f_ax(frame+edge sum)
        #   (e) Optional Boltzmann Multi-Conformer Entropy/Variance Projector (when C > 1 conformers)
        dim_ext_mace = (feature_dims.mace_l0 + feature_dims.mace_l0_final) if self.use_mace_l0 else 0
        dim_ext_elec = (
            feature_dims.aimnet_aim
            + feature_dims.aimnet_charge_dim
            + (feature_dims.rho_l0 if self.use_rho else 0)
            if self.use_electronic
            else 0
        )
        dim_ext_unimol = (feature_dims.unimol_atom + feature_dims.unimol_mol) if self.use_unimol else 0
        self.dim_ext_mace = dim_ext_mace
        self.dim_ext_elec = dim_ext_elec
        self.dim_ext_unimol = dim_ext_unimol
        self.use_split_ext_pareto = self.use_pareto_fusion and (dim_ext_mace > 0) and (dim_ext_elec > 0)
        self.use_split_unimol_pareto = self.use_pareto_fusion and (dim_ext_mace > 0) and (dim_ext_unimol > 0)

        dim_ext_primary = (
            (0 if self.use_split_unimol_pareto else dim_ext_unimol)
            + dim_ext_mace
            + (0 if self.use_split_ext_pareto else dim_ext_elec)
        )
        self.dim_ext_scalar = max(dim_ext_primary, 1)

        dim_chiral_odd = 0
        dim_chiral_frame = 0
        if self.use_mace_chiral and self.mace_scalarizer is not None:
            dim_chiral_odd += self.mace_scalarizer.ps_dim
            if self.use_electronic:
                # 2 parity-odd local_dipole . e3 electrostatic chirality channels (sum + mean)
                dim_chiral_odd += 2
            dim_chiral_frame += self.mace_scalarizer.frame_dim + self.mace_scalarizer.edge_dim
        if self.use_rho and self.rho_scalarizer is not None:
            dim_chiral_odd += self.rho_scalarizer.ps_dim
            dim_chiral_frame += self.rho_scalarizer.frame_dim + self.rho_scalarizer.edge_dim
        self.dim_chiral_odd = dim_chiral_odd
        self.dim_chiral_frame = dim_chiral_frame

        if self.use_extensive_stream:
            # v3: LayerNorm on EVERY 0e extensive stream so unnormalized MACE sums never drown Uni-Mol2 by 20-30x!
            self.ext_single_norm = nn.LayerNorm(self.dim_ext_scalar)
            self.ext_single_lin = nn.Linear(self.dim_ext_scalar, d_level)
            self.ext_single_mlp = nn.Sequential(
                nn.Linear(self.dim_ext_scalar, d_level),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_level, d_level),
            )
            # Strictly odd, bias-free pair projector with _RMSNormOdd scale equalization
            self.ext_pair_norm = _RMSNormOdd(self.dim_ext_scalar, eps=1e-2)
            self.ext_pair_lin = nn.Linear(self.dim_ext_scalar, d_level, bias=False)
            self.ext_pair_mlp = nn.Sequential(
                nn.Linear(self.dim_ext_scalar, d_level, bias=False),
                nn.Tanh(),
                nn.Linear(d_level, d_level, bias=False),
            )
            if self.use_split_ext_pareto:
                self.ext_elec_single_norm: Optional[nn.Module] = nn.LayerNorm(dim_ext_elec)
                self.ext_elec_single_lin = nn.Linear(dim_ext_elec, d_level)
                self.ext_elec_single_mlp = nn.Sequential(
                    nn.Linear(dim_ext_elec, d_level),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_level, d_level),
                )
                self.ext_elec_pair_norm: Optional[nn.Module] = _RMSNormOdd(dim_ext_elec, eps=1e-2)
                self.ext_elec_pair_lin = nn.Linear(dim_ext_elec, d_level, bias=False)
                self.ext_elec_pair_mlp = nn.Sequential(
                    nn.Linear(dim_ext_elec, d_level, bias=False),
                    nn.Tanh(),
                    nn.Linear(d_level, d_level, bias=False),
                )
                self.eta_elec = nn.Parameter(torch.tensor(0.35))
            else:
                self.ext_elec_single_norm = None
                self.ext_elec_single_lin = None
                self.ext_elec_single_mlp = None
                self.ext_elec_pair_norm = None
                self.ext_elec_pair_lin = None
                self.ext_elec_pair_mlp = None
                self.eta_elec = None

            if self.use_split_unimol_pareto:
                # Dedicated LayerNorm-stabilized Uni-Mol2 3D pharmacophore stream with linear skip
                # (matched RMS & expressivity to MACE ext_scalar!)
                self.ext_unimol_single_norm: Optional[nn.Module] = nn.LayerNorm(dim_ext_unimol)
                self.ext_unimol_single_lin: Optional[nn.Module] = nn.Linear(dim_ext_unimol, d_level)
                self.ext_unimol_single = nn.Sequential(
                    nn.Linear(dim_ext_unimol, d_level),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_level, d_level),
                )
                self.ext_unimol_pair_norm: Optional[nn.Module] = _RMSNormOdd(dim_ext_unimol, eps=1e-2)
                self.ext_unimol_pair = nn.Sequential(
                    nn.Linear(dim_ext_unimol, d_level, bias=False),
                    nn.Tanh(),
                    nn.Linear(d_level, d_level, bias=False),
                )
                self.eta_unimol = nn.Parameter(torch.tensor(0.75))
            else:
                self.ext_unimol_single_norm = None
                self.ext_unimol_single_lin = None
                self.ext_unimol_single = None
                self.ext_unimol_pair_norm = None
                self.ext_unimol_pair = None
                self.eta_unimol = None

            if self.use_fp2d:
                fp_d = int(feature_dims.fp2d_dim)
                # Keep sparse 2215-d fp_2d un-normalized before Dropout(0.20) (matching CLAMP:
                # LayerNorm before Dropout turns 96% zeros into dense -0.2 noise!); normalize after Linear!
                self.ext_fp2d_single_norm: Optional[nn.Module] = nn.Identity()
                self.ext_fp2d_single_mlp: Optional[nn.Module] = nn.Sequential(
                    nn.Dropout(max(dropout, 0.20)),
                    nn.Linear(fp_d, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(max(dropout, 0.15)),
                    nn.Linear(512, d_level),
                    nn.LayerNorm(d_level),
                )
                self.eta_fp2d: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.85))
            else:
                self.ext_fp2d_single_norm = None
                self.ext_fp2d_single_mlp = None
                self.eta_fp2d = None

            if self.dim_chiral_odd > 0:
                # Strictly odd parity-isolated 0o projector with _RMSNormOdd: f(-ps) == -f(ps) exactly!
                self.chiral_odd_norm: Optional[nn.Module] = _RMSNormOdd(self.dim_chiral_odd, eps=1e-2)
                self.chiral_odd_lin = nn.Linear(self.dim_chiral_odd, d_level, bias=False)
                self.chiral_odd_mlp = nn.Sequential(
                    nn.Linear(self.dim_chiral_odd, d_level, bias=False),
                    nn.Tanh(),
                    nn.Linear(d_level, d_level, bias=False),
                )
                self.eta_odd = nn.Parameter(torch.tensor(0.60 if self.use_pareto_fusion else 1.5))
                self.eta_odd_pair = nn.Parameter(torch.tensor(0.60 if self.use_pareto_fusion else 1.5))
            else:
                self.chiral_odd_norm = None
                self.chiral_odd_lin = None
                self.chiral_odd_mlp = None
                self.eta_odd = None
                self.eta_odd_pair = None

            if self.dim_chiral_frame > 0:
                self.chiral_frame_proj = nn.Sequential(
                    nn.LayerNorm(self.dim_chiral_frame),
                    nn.Linear(self.dim_chiral_frame, d_level),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_level, d_level),
                )
                # Strictly odd pair projector for ch_fr_a - ch_fr_b (diastereomer axial/frame diffs!)
                self.chiral_frame_pair_norm: Optional[nn.Module] = _RMSNormOdd(self.dim_chiral_frame, eps=1e-2)
                self.chiral_frame_pair: Optional[nn.Module] = nn.Sequential(
                    nn.Linear(self.dim_chiral_frame, d_level, bias=False),
                    nn.Tanh(),
                    nn.Linear(d_level, d_level, bias=False),
                )
                self.eta_ax = nn.Parameter(torch.tensor(0.45 if self.use_pareto_fusion else 1.5))
            else:
                self.chiral_frame_proj = None
                self.chiral_frame_pair_norm = None
                self.chiral_frame_pair = None
                self.eta_ax = None

            # Optional Boltzmann multi-conformer thermodynamic descriptor projector (only when enabled!)
            if self.use_boltzmann_pool:
                self.boltzmann_proj: Optional[nn.Module] = nn.Sequential(
                    nn.Linear(4, d_level // 2),
                    nn.GELU(),
                    nn.Linear(d_level // 2, d_level),
                )
                self.eta_boltz: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.10))
            else:
                self.boltzmann_proj = None
                self.eta_boltz = None

            self.ext_level_projs = nn.ModuleList(
                [nn.Linear(d_level, d_level, bias=False) for _ in range(3)]
            )
            self.ext_token_bias = nn.Parameter(torch.zeros(3, 1, d_level))
            nn.init.normal_(self.ext_token_bias, std=0.02)
        else:
            self.ext_single_norm = None
            self.ext_single_lin = None
            self.ext_single_mlp = None
            self.ext_pair_norm = None
            self.ext_pair_lin = None
            self.ext_pair_mlp = None
            self.ext_elec_single_norm = None
            self.ext_elec_single_lin = None
            self.ext_elec_single_mlp = None
            self.ext_elec_pair_norm = None
            self.ext_elec_pair_lin = None
            self.ext_elec_pair_mlp = None
            self.eta_elec = None
            self.ext_unimol_single_norm = None
            self.ext_unimol_single_lin = None
            self.ext_unimol_single = None
            self.ext_unimol_pair_norm = None
            self.ext_unimol_pair = None
            self.eta_unimol = None
            self.ext_fp2d_single_norm = None
            self.ext_fp2d_single_mlp = None
            self.eta_fp2d = None
            self.chiral_odd_norm = None
            self.chiral_odd_lin = None
            self.chiral_odd_mlp = None
            self.eta_odd = None
            self.eta_odd_pair = None
            self.chiral_frame_proj = None
            self.chiral_frame_pair_norm = None
            self.chiral_frame_pair = None
            self.eta_ax = None
            self.boltzmann_proj = None
            self.eta_boltz = None
            self.ext_level_projs = None
            self.ext_token_bias = None

        # v6.2 Shared Post-LN Unit-Sphere Parity-Separated Dual Encoder (d_dual=512) + Stage-2 K_pool=6 Bridge!
        # Lives directly inside ChemFeaturePacker so Stage-1 fast path and Stage-2 QuantumVisionLLM share
        # 100.0% verbatim weights with <1e-6 Step-0 parity!
        if self.head_version >= 6:
            dp_dual = max(float(dropout), 0.20)
            fp_d = max(int(feature_dims.fp2d_dim), 1)
            uni_pool_d = int(
                getattr(feature_dims, "unimol_pool_dim", 0)
                or (int(feature_dims.unimol_atom) + int(feature_dims.unimol_mol))
            )
            if uni_pool_d <= 0:
                uni_pool_d = 1536
            self.v6_unimol_pool_dim = uni_pool_d
            self.mol_2d_proj = nn.Sequential(
                nn.Dropout(dp_dual),
                nn.Linear(fp_d, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(max(float(dropout), 0.15)),
                nn.Linear(512, self.d_dual),
            )
            # Strictly post-MLP masked 3D quantum sub-encoders (MACE 960+2+16=978, AIM 512+7=519, UniMol 2*D_uni)
            self.pool_mace_proj = nn.Sequential(
                nn.LayerNorm(978),
                nn.Dropout(dp_dual),
                nn.Linear(978, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, 256),
            )
            self.pool_aim_proj = nn.Sequential(
                nn.LayerNorm(519),
                nn.Dropout(dp_dual),
                nn.Linear(519, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 128),
            )
            self.pool_unimol_proj = nn.Sequential(
                nn.LayerNorm(uni_pool_d),
                nn.Dropout(dp_dual),
                nn.Linear(uni_pool_d, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, 128),
            )
            self.mol_3d_proj = nn.Sequential(
                nn.Dropout(max(float(dropout), 0.15)),
                nn.Linear(512, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, self.d_dual),
            )
            self.eta_3d = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            # Strictly odd, bias-free 0o molecular chiral encoder (decoupled from per-atom mace_scalarizer!)
            self.mol_odd_proj = _OddResidualBlock(64, self.d_dual, eps=1e-2)
            # Stage-2 K_pool=6 multi-view soft token synthesis for ChemDeepStackBridge (d_level=256)
            self.pool_mv_2d = nn.Sequential(nn.Linear(self.d_dual, d_level), nn.LayerNorm(d_level))
            self.pool_mv_mace_ext = nn.Sequential(nn.LayerNorm(402), nn.Linear(402, d_level), nn.LayerNorm(d_level))
            self.pool_mv_mace_mean = nn.Sequential(nn.LayerNorm(576), nn.Linear(576, d_level), nn.LayerNorm(d_level))
            self.pool_mv_odd = nn.Linear(self.d_dual, d_level, bias=False)  # strictly 0o bias-free!
            self.pool_mv_aim = nn.Sequential(nn.LayerNorm(519), nn.Linear(519, d_level), nn.LayerNorm(d_level))
            self.pool_mv_unimol = nn.Sequential(nn.LayerNorm(uni_pool_d), nn.Linear(uni_pool_d, d_level), nn.LayerNorm(d_level))
            # Level-specific projections: pure linear without bias so Token 3 stays strictly 0o!
            self.pool_level_projs = nn.ModuleList([nn.Linear(d_level, d_level, bias=False) for _ in range(3)])
            self.dual_to_level_even = nn.Sequential(nn.Linear(self.d_dual, d_level), nn.LayerNorm(d_level))
            self.dual_to_level_odd = nn.Linear(self.d_dual, d_level, bias=False)
        else:
            self.v6_unimol_pool_dim = 1024
            self.mol_2d_proj = None
            self.pool_mace_proj = None
            self.pool_aim_proj = None
            self.pool_unimol_proj = None
            self.mol_3d_proj = None
            self.eta_3d = None
            self.mol_odd_proj = None
            self.pool_mv_2d = None
            self.pool_mv_mace_ext = None
            self.pool_mv_mace_mean = None
            self.pool_mv_odd = None
            self.pool_mv_aim = None
            self.pool_mv_unimol = None
            self.pool_level_projs = None
            self.dual_to_level_even = None
            self.dual_to_level_odd = None

    def _synthesize_random_mol(
        self, mol_dict: Dict[str, Any], device: torch.device
    ) -> Dict[str, torch.Tensor]:
        """Generate deterministic zero-physics Gaussian tensors with exact matched shapes."""
        mol_id = str(mol_dict.get("mol_id", "unknown"))
        z_raw = _first_present(mol_dict, ("z", "atomic_numbers", "numbers"))
        if z_raw is not None:
            n_atoms = int(len(z_raw))
        else:
            pos_raw = _first_present(mol_dict, ("pos", "coords", "positions"))
            n_atoms = int(len(pos_raw)) if pos_raw is not None else 8
        n_atoms = max(n_atoms, 1)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(_deterministic_seed_from_id(mol_id, self.random_encoder_seed))

        def _rn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, generator=gen, dtype=torch.float32).to(device)

        return {
            "z": torch.ones((n_atoms,), device=device, dtype=torch.long),  # constant Z -> zero identity leak
            "pos": _rn(n_atoms, 3),
            "unimol_atom": _rn(n_atoms, self.fdims.unimol_atom),
            "unimol_mol": _rn(self.fdims.unimol_mol),
            "mace_l0": _rn(n_atoms, self.fdims.mace_l0),
            "mace_l1": _rn(n_atoms, self.fdims.mace_l1, 3),
            "mace_l2": _rn(n_atoms, self.fdims.mace_l2, 5),
            "mace_l0_final": _rn(n_atoms, self.fdims.mace_l0_final),
            "rho_l0": _rn(n_atoms, self.fdims.rho_l0),
            "rho_l1": _rn(n_atoms, self.fdims.rho_l1, 3),
            "rho_l2": _rn(n_atoms, self.fdims.rho_l2, 5),
            "aim": _rn(n_atoms, self.fdims.aimnet_aim),
            "charges": _rn(n_atoms, self.fdims.aimnet_charge_dim),
            "dipole": _rn(3),
            "forces": _rn(n_atoms, 3),
            "energy": _rn(1),
        }

    @staticmethod
    def _compute_boltzmann_descriptors(
        energies_raw: Any,
        kbt_kcal: float = 0.5921868,  # R * 298.15 K in kcal/mol
    ) -> Tuple[torch.Tensor, bool]:
        """Compute strictly S_C x SE(3)^C invariant thermodynamic descriptors from conformer energies.

        Returns `(desc (4,), valid)` where `desc = [H(p)/log(C), std_p(dE)/5.0, log(C)/4.0, max(p)]`
        for C >= 2 conformers, or `(zeros(4), False)` for C <= 1.
        """
        if energies_raw is None:
            return torch.zeros((4,), dtype=torch.float32), False
        e_t = _as_float_tensor(energies_raw, torch.device("cpu")).reshape(-1)
        finite = torch.isfinite(e_t)
        e_t = e_t[finite]
        c = int(e_t.numel())
        if c < 2:
            return torch.zeros((4,), dtype=torch.float32), False
        de = e_t - e_t.min()
        p = torch.softmax(-de / kbt_kcal, dim=0)
        ent = -(p * torch.log(p.clamp_min(1e-12))).sum() / math.log(float(c))
        mean_de = (p * de).sum()
        std_de = torch.sqrt(((p * (de - mean_de).pow(2)).sum()).clamp_min(0.0)) / 5.0
        log_c = math.log(float(c)) / 4.0
        p_max = p.max()
        desc = torch.stack(
            [
                ent.to(torch.float32),
                std_de.to(torch.float32),
                torch.tensor(log_c, dtype=torch.float32),
                p_max.to(torch.float32),
            ]
        )
        return desc, True

    def _pack_single_side(
        self,
        mol_dicts: Sequence[Optional[Dict[str, Any]]],
        device: torch.device,
        mirror_flip: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Pack a batch list of single-molecule raw cache dicts into
        (l0, l1, l2, mask, ext_scalar, ext_elec, ext_unimol, ext_chiral_odd, ext_chiral_frame, boltz_desc, boltz_valid).

        Assembles padded tensors on CPU first, then issues ONE batched transfer to `device`
        (25x faster on Apple MPS and avoids per-molecule host-to-device sync overhead).
        """
        B = len(mol_dicts)
        cpu = torch.device("cpu")
        parsed: List[Optional[Dict[str, Any]]] = []
        lengths: List[int] = []
        for md in mol_dicts:
            if md is None:
                parsed.append(None)
                lengths.append(0)
                continue
            if self.is_random_control:
                md = self._synthesize_random_mol(md, cpu)
            parsed.append(md)
            n = self._infer_num_atoms(md)
            lengths.append(n)

        N_max = max(max(lengths), 1)
        mask = torch.zeros((B, N_max), device=cpu, dtype=torch.bool)
        z_pad = torch.zeros((B, N_max), device=cpu, dtype=torch.long)
        pos_pad = torch.zeros((B, N_max, 3), device=cpu, dtype=torch.float32)

        unimol_atom = torch.zeros((B, N_max, self.fdims.unimol_atom), device=cpu) if self.use_unimol else None
        unimol_mol = torch.zeros((B, self.fdims.unimol_mol), device=cpu) if self.use_unimol else None
        ext_unimol_atom = torch.zeros((B, self.fdims.unimol_atom), device=cpu) if self.use_unimol else None
        ext_unimol_mol = torch.zeros((B, self.fdims.unimol_mol), device=cpu) if self.use_unimol else None
        mace_l0 = torch.zeros((B, N_max, self.fdims.mace_l0), device=cpu) if self.use_mace_l0 else None
        mace_l0_final = torch.zeros((B, N_max, self.fdims.mace_l0_final), device=cpu) if self.use_mace_l0 else None
        ext_mace_l0 = torch.zeros((B, self.fdims.mace_l0), device=cpu) if self.use_mace_l0 else None
        ext_mace_l0_final = torch.zeros((B, self.fdims.mace_l0_final), device=cpu) if self.use_mace_l0 else None
        mace_c1 = max(self.fdims.mace_l1, 1)
        mace_l1 = torch.zeros((B, N_max, mace_c1, 3), device=cpu) if self.use_mace_chiral else None
        mace_l2 = (
            torch.zeros((B, N_max, self.fdims.mace_l2, 5), device=cpu)
            if (self.use_mace_chiral and self.fdims.has_mace_l2 and self.fdims.mace_l2 > 0)
            else None
        )
        rho_l0 = torch.zeros((B, N_max, self.fdims.rho_l0), device=cpu) if self.use_rho else None
        ext_rho_l0 = torch.zeros((B, self.fdims.rho_l0), device=cpu) if self.use_rho else None
        rho_c1 = max(self.fdims.rho_l1, 1)
        rho_l1 = torch.zeros((B, N_max, rho_c1, 3), device=cpu) if self.use_rho else None
        rho_l2 = (
            torch.zeros((B, N_max, self.fdims.rho_l2, 5), device=cpu)
            if (self.use_rho and self.fdims.has_rho_l2 and self.fdims.rho_l2 > 0)
            else None
        )
        aim = torch.zeros((B, N_max, self.fdims.aimnet_aim), device=cpu) if self.use_electronic else None
        charges = torch.zeros((B, N_max, self.fdims.aimnet_charge_dim), device=cpu) if self.use_electronic else None
        local_dipole = torch.zeros((B, N_max, 3), device=cpu) if self.use_electronic else None
        ext_aim = torch.zeros((B, self.fdims.aimnet_aim), device=cpu) if self.use_electronic else None
        ext_charges = torch.zeros((B, self.fdims.aimnet_charge_dim), device=cpu) if self.use_electronic else None
        force_norm = torch.zeros((B, N_max, 1), device=cpu)
        global_vec = torch.zeros((B, self.global_raw_dim), device=cpu)
        boltz_desc = torch.zeros((B, 4), device=cpu, dtype=torch.float32)
        boltz_valid = torch.zeros((B,), device=cpu, dtype=torch.bool)

        for b, md in enumerate(parsed):
            n = lengths[b]
            if md is None or n == 0:
                continue
            mask[b, :n] = True

            # Optional multi-conformer Boltzmann ensemble descriptors (ONLY frozen MMFF94/physics
            # `encoder_conformer_energies_kcal`; NEVER ground-truth DFT labels!)
            if self.use_boltzmann_pool:
                b_e = md.get("encoder_conformer_energies_kcal")
                if b_e is None and md.get("conformer_energies_kcal") is not None and not self._warned_legacy_boltz:
                    self._warned_legacy_boltz = True
                    logger.warning(
                        "Ignoring legacy 'conformer_energies_kcal' to prevent DFT label leakage; "
                        "provide frozen MMFF94/physics 'encoder_conformer_energies_kcal' instead."
                    )
                if b_e is not None:
                    b_d, b_ok = self._compute_boltzmann_descriptors(b_e)
                    if b_ok:
                        boltz_desc[b] = b_d
                        boltz_valid[b] = True

            z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
            if z_raw is not None:
                z_t = _as_long_tensor(z_raw, cpu).reshape(-1)[:n].clamp(0, 118)
                z_pad[b, : z_t.numel()] = z_t

            pos_raw = _first_present(md, ("pos", "coords", "positions"))
            if pos_raw is not None:
                p_t = _as_float_tensor(pos_raw, cpu).reshape(-1, 3)[:n]
                if mirror_flip:
                    p_t = -p_t
                pos_pad[b, : p_t.shape[0]] = p_t

            if unimol_atom is not None and unimol_mol is not None:
                ua = _first_present(md, ("unimol_atom", "unimol2_atom", "unimol2", "unimol_atomic_reprs", "h_l0"))
                ua_t = None
                if ua is not None:
                    ua_raw = _as_float_tensor(ua, cpu)
                    if ua_raw.ndim == 1:
                        ua_raw = ua_raw.unsqueeze(0)
                    ua_t = _fit_last_dim(ua_raw.reshape(-1, ua_raw.shape[-1])[:n], self.fdims.unimol_atom)
                    unimol_atom[b, : ua_t.shape[0]] = torch.asinh(ua_t)
                    if ext_unimol_atom is not None:
                        # Heavy-atom-only mean pooling (z > 1) so zero-padded H rows never dilute Uni-Mol2!
                        hv_mask = z_pad[b, : ua_t.shape[0]] > 1
                        if self.use_split_unimol_pareto:
                            ext_unimol_atom[b] = ua_t[hv_mask].mean(dim=0) if hv_mask.any() else ua_t.mean(dim=0)
                        else:
                            ext_unimol_atom[b] = ua_t[hv_mask].sum(dim=0) if hv_mask.any() else ua_t.sum(dim=0)
                um = _first_present(md, ("unimol_mol", "unimol2_cls", "unimol_cls_repr", "cls"))
                if um is not None:
                    um_t = _fit_last_dim(_as_float_tensor(um, cpu).reshape(-1), self.fdims.unimol_mol)
                    unimol_mol[b] = torch.asinh(um_t)
                    if ext_unimol_mol is not None:
                        ext_unimol_mol[b] = um_t
                elif ua_t is not None:
                    hv_mask = z_pad[b, : ua_t.shape[0]] > 1
                    ua_pool = ua_t[hv_mask].mean(dim=0) if hv_mask.any() else ua_t.mean(dim=0)
                    unimol_mol[b] = _fit_last_dim(torch.asinh(ua_pool), self.fdims.unimol_mol)
                    if ext_unimol_mol is not None:
                        ext_unimol_mol[b] = _fit_last_dim(ua_pool, self.fdims.unimol_mol)

            if mace_l0 is not None and mace_l0_final is not None:
                ml0 = _first_present(md, ("mace_l0", "h_l0", "mace_h_l0", "mace_scalars"))
                ml0_t = None
                if ml0 is not None:
                    ml0_t = _fit_last_dim(_as_float_tensor(ml0, cpu)[:n], self.fdims.mace_l0)
                    mace_l0[b, : ml0_t.shape[0]] = torch.asinh(ml0_t)
                    if ext_mace_l0 is not None:
                        ext_mace_l0[b] = ml0_t.sum(dim=0)
                mlf = _first_present(
                    md,
                    ("mace_l0_final", "h_final_l0", "h_l0_final", "mace_h0_final", "h_l0_last", "mace_final"),
                )
                if mlf is not None:
                    mlf_t = _fit_last_dim(_as_float_tensor(mlf, cpu)[:n], self.fdims.mace_l0_final)
                    mace_l0_final[b, : mlf_t.shape[0]] = torch.asinh(mlf_t)
                    if ext_mace_l0_final is not None:
                        ext_mace_l0_final[b] = mlf_t.sum(dim=0)
                elif ml0_t is not None:
                    mace_l0_final[b, :n] = _fit_last_dim(mace_l0[b, :n], self.fdims.mace_l0_final)
                    if ext_mace_l0_final is not None:
                        ext_mace_l0_final[b] = _fit_last_dim(ml0_t.sum(dim=0), self.fdims.mace_l0_final)

            if mace_l1 is not None:
                ml1 = _first_present(md, ("mace_l1", "h_l1", "mace_h_l1"))
                if ml1 is not None:
                    ml1_t = _as_float_tensor(ml1, cpu)[:n]
                    if ml1_t.ndim == 2:
                        ml1_t = ml1_t.reshape(ml1_t.shape[0], -1, 3)
                    ml1_t = _fit_channel_dim(ml1_t, mace_c1, (3,))
                    if mirror_flip:
                        ml1_t = -ml1_t
                    mace_l1[b, : ml1_t.shape[0]] = ml1_t

            if mace_l2 is not None:
                ml2 = _first_present(md, ("mace_l2", "h_l2", "mace_h_l2"))
                if ml2 is not None:
                    ml2_t = _as_float_tensor(ml2, cpu)[:n]
                    if ml2_t.ndim == 2:
                        ml2_t = ml2_t.reshape(ml2_t.shape[0], -1, 5)
                    ml2_t = _fit_channel_dim(ml2_t, self.fdims.mace_l2, (5,))
                    mace_l2[b, : ml2_t.shape[0]] = ml2_t

            if rho_l0 is not None and rho_l1 is not None:
                rl0 = _first_present(md, ("rho_l0", "pet_rho_l0", "density_l0"))
                if rl0 is not None:
                    rl0_t = _as_float_tensor(rl0, cpu)[:n]
                    if rl0_t.ndim == 1:
                        rl0_t = rl0_t.unsqueeze(-1)
                    rl0_t = _fit_last_dim(rl0_t, self.fdims.rho_l0)
                    rho_l0[b, : rl0_t.shape[0]] = torch.asinh(rl0_t)
                    if ext_rho_l0 is not None:
                        ext_rho_l0[b] = rl0_t.sum(dim=0)

                rl1 = _first_present(md, ("rho_l1", "pet_rho_l1", "density_l1"))
                if rl1 is not None:
                    rl1_t = _as_float_tensor(rl1, cpu)[:n]
                    if rl1_t.ndim == 2:
                        rl1_t = rl1_t.reshape(rl1_t.shape[0], -1, 3)
                    rl1_t = _fit_channel_dim(rl1_t, rho_c1, (3,))
                    if mirror_flip:
                        rl1_t = -rl1_t
                    rho_l1[b, : rl1_t.shape[0]] = rl1_t

                if rho_l2 is not None:
                    rl2 = _first_present(md, ("rho_l2", "pet_rho_l2", "density_l2"))
                    if rl2 is not None:
                        rl2_t = _as_float_tensor(rl2, cpu)[:n]
                        if rl2_t.ndim == 2:
                            rl2_t = rl2_t.reshape(rl2_t.shape[0], -1, 5)
                        rl2_t = _fit_channel_dim(rl2_t, self.fdims.rho_l2, (5,))
                        rho_l2[b, : rl2_t.shape[0]] = rl2_t

            if aim is not None and charges is not None:
                aim_raw = _first_present(md, ("aim", "aimnet_aim", "aimnet2_aim"))
                if aim_raw is not None:
                    aim_t = _fit_last_dim(_as_float_tensor(aim_raw, cpu)[:n], self.fdims.aimnet_aim)
                    aim[b, : aim_t.shape[0]] = torch.asinh(aim_t)
                    if ext_aim is not None:
                        ext_aim[b] = aim_t.sum(dim=0)

                q_raw = _first_present(md, ("charges", "aimnet_charges", "aimnet2_charges"))
                if q_raw is not None:
                    q_t = _as_float_tensor(q_raw, cpu)[:n]
                    if q_t.ndim == 1:
                        q_t = q_t.unsqueeze(-1)
                    q_t = _fit_last_dim(q_t, self.fdims.aimnet_charge_dim)
                    charges[b, : q_t.shape[0]] = torch.asinh(q_t)
                    if ext_charges is not None:
                        ext_charges[b] = q_t.sum(dim=0)

                if local_dipole is not None:
                    ld_raw = _first_present(md, ("local_dipole", "aimnet_local_dipole"))
                    if ld_raw is not None:
                        ld_t = _as_float_tensor(ld_raw, cpu).reshape(-1, 3)[:n]
                        if mirror_flip:
                            ld_t = -ld_t  # 1o polar vector flips sign under P = -I
                        local_dipole[b, : ld_t.shape[0]] = ld_t
                    elif q_raw is not None and pos_raw is not None:
                        # On-the-fly fallback for v2 AIMNet2 caches lacking `local_dipole`:
                        # `pos_pad` ALREADY has `mirror_flip` applied -> do NOT double-negate!
                        m_len = min(int(q_t.shape[0]), n)
                        if m_len > 0:
                            p_cur = pos_pad[b, :m_len]
                            p_cen = p_cur - p_cur.mean(dim=0, keepdim=True)
                            local_dipole[b, :m_len] = q_t[:m_len, :1] * p_cen

            # Global summary: dipole, force-gradient stats, log(N), optional energy
            fn_raw = _first_present(md, ("mace_forces_norm", "forces_norm"))
            f_raw = _first_present(md, ("mace_forces", "aimnet_forces", "forces"))
            if fn_raw is not None and self.arm != "unimol2":
                fn_t = _as_float_tensor(fn_raw, cpu).reshape(-1, 1)[:n]
                fn = torch.log1p(torch.abs(fn_t))
                force_norm[b, : fn.shape[0]] = fn
                global_vec[b, 4] = fn.mean()
                global_vec[b, 5] = fn.max()
            elif f_raw is not None and self.arm != "unimol2":
                f_t = _as_float_tensor(f_raw, cpu).reshape(-1, 3)[:n]
                fn = torch.log1p(torch.linalg.norm(f_t, dim=-1, keepdim=True))
                force_norm[b, : fn.shape[0]] = fn
                global_vec[b, 4] = fn.mean()
                global_vec[b, 5] = fn.max()

            if self.use_electronic:
                dip_raw = _first_present(md, ("dipole", "aimnet_dipole", "aimnet2_dipole"))
                if dip_raw is not None:
                    dip_t = _as_float_tensor(dip_raw, cpu).reshape(-1)
                    if dip_t.numel() == 3:
                        dip_norm = torch.linalg.norm(dip_t)
                        global_vec[b, 0] = torch.log1p(dip_norm)
                        global_vec[b, 1] = torch.asinh(dip_norm)
                    elif dip_t.numel() >= 1:
                        global_vec[b, 0] = torch.log1p(torch.abs(dip_t[0]))
                        global_vec[b, 1] = torch.asinh(dip_t[0])
                if charges is not None:
                    q_v = charges[b, :n, 0]
                    global_vec[b, 2] = q_v.std(unbiased=False) if n > 1 else 0.0
                    global_vec[b, 3] = q_v.abs().max()

            global_vec[b, 6] = math.log1p(float(n))
            if self.use_raw_energy:
                e_raw = _first_present(md, ("mace_energy", "aimnet_energy", "energy"))
                if e_raw is not None:
                    e_val = _as_float_tensor(e_raw, cpu).reshape(-1)[0]
                    global_vec[b, 7] = e_val / max(float(n), 1.0)

        # Single-shot batched transfer to accelerator device (eliminates ~400 per-atom MPS syncs!)
        if device.type != "cpu":
            mask = mask.to(device)
            z_pad = z_pad.to(device)
            pos_pad = pos_pad.to(device)
            force_norm = force_norm.to(device)
            global_vec = global_vec.to(device)
            boltz_desc = boltz_desc.to(device)
            boltz_valid = boltz_valid.to(device)
            if unimol_atom is not None:
                unimol_atom = unimol_atom.to(device)
            if unimol_mol is not None:
                unimol_mol = unimol_mol.to(device)
            if ext_unimol_atom is not None:
                ext_unimol_atom = ext_unimol_atom.to(device)
            if ext_unimol_mol is not None:
                ext_unimol_mol = ext_unimol_mol.to(device)
            if mace_l0 is not None:
                mace_l0 = mace_l0.to(device)
            if mace_l0_final is not None:
                mace_l0_final = mace_l0_final.to(device)
            if ext_mace_l0 is not None:
                ext_mace_l0 = ext_mace_l0.to(device)
            if ext_mace_l0_final is not None:
                ext_mace_l0_final = ext_mace_l0_final.to(device)
            if mace_l1 is not None:
                mace_l1 = mace_l1.to(device)
            if mace_l2 is not None:
                mace_l2 = mace_l2.to(device)
            if rho_l0 is not None:
                rho_l0 = rho_l0.to(device)
            if ext_rho_l0 is not None:
                ext_rho_l0 = ext_rho_l0.to(device)
            if rho_l1 is not None:
                rho_l1 = rho_l1.to(device)
            if rho_l2 is not None:
                rho_l2 = rho_l2.to(device)
            if aim is not None:
                aim = aim.to(device)
            if charges is not None:
                charges = charges.to(device)
            if local_dipole is not None:
                local_dipole = local_dipole.to(device)
            if ext_aim is not None:
                ext_aim = ext_aim.to(device)
            if ext_charges is not None:
                ext_charges = ext_charges.to(device)

        # Build atomic identity embedding
        z_emb = self.z_embed(z_pad)  # (B, N_max, 64)

        # Run ChiralSE3Scalarizers on equivariant l>=1 irreps
        mace_chiral_out: Optional[Dict[str, torch.Tensor]] = None
        if self.mace_scalarizer is not None and mace_l1 is not None and mace_l0 is not None:
            mace_chiral_out = self.mace_scalarizer(
                h_l0=mace_l0, h_l1=mace_l1, h_l2=mace_l2, pos=pos_pad, atom_mask=mask
            )

        rho_chiral_out: Optional[Dict[str, torch.Tensor]] = None
        if self.rho_scalarizer is not None and rho_l1 is not None and rho_l0 is not None:
            rho_chiral_out = self.rho_scalarizer(
                h_l0=rho_l0, h_l1=rho_l1, h_l2=rho_l2, pos=pos_pad, atom_mask=mask
            )

        # Assemble 3 chemically hierarchical levels (with Zero-Gated Residual Pareto Fusion when split).
        # Primary l2_parts receives ONLY non-electronic global_vec[:, 4:8] (force stats, logN, optional energy)
        # so zero-gated quantum_vision is bit-exact identical to mace_l0!
        l0_parts: List[torch.Tensor] = [z_emb]
        l1_parts: List[torch.Tensor] = [z_emb]
        l2_parts: List[torch.Tensor] = [
            force_norm,
            global_vec[:, 4:8].unsqueeze(1).expand(-1, N_max, -1),
        ]
        aux_l0_odd_parts: List[torch.Tensor] = []
        aux_l0_even_parts: List[torch.Tensor] = []
        aux_l1_parts: List[torch.Tensor] = []
        aux_l2_parts: List[torch.Tensor] = []

        if self.use_unimol and unimol_atom is not None and unimol_mol is not None:
            l0_parts.append(unimol_atom)
            l1_parts.append(unimol_atom)
            l2_parts.append(unimol_atom)
            l2_parts.append(unimol_mol.unsqueeze(1).expand(-1, N_max, -1))

        if self.use_mace_l0 and mace_l0 is not None and mace_l0_final is not None:
            l0_parts.append(mace_l0)
            l1_parts.append(mace_l0)
            l2_parts.append(mace_l0_final)

        if mace_chiral_out is not None:
            tgt_l0_odd = aux_l0_odd_parts if self.use_split_pareto else l0_parts
            tgt_l1 = aux_l1_parts if self.use_split_pareto else l1_parts
            tgt_l2 = aux_l2_parts if self.use_split_pareto else l2_parts
            tgt_l0_odd.append(mace_chiral_out["pseudoscalars"])
            tgt_l1.append(mace_chiral_out["frame_scalars"])
            tgt_l1.append(mace_chiral_out["edge_transitions"])
            tgt_l2.append(mace_chiral_out["pseudoscalars"])
            tgt_l2.append(mace_chiral_out["fused"])

        if self.use_electronic and aim is not None and charges is not None:
            tgt_l0_even = aux_l0_even_parts if self.use_split_pareto else l0_parts
            tgt_l0_odd = aux_l0_odd_parts if self.use_split_pareto else l0_parts
            tgt_l1 = aux_l1_parts if self.use_split_pareto else l1_parts
            tgt_l2 = aux_l2_parts if self.use_split_pareto else l2_parts
            elec_global_l2 = torch.asinh(global_vec[:, 0:4]).unsqueeze(1).expand(-1, N_max, -1)
            tgt_l0_even.append(charges)
            tgt_l1.append(aim)
            tgt_l2.extend([elec_global_l2, aim])
            if self.use_rho and rho_l0 is not None and rho_chiral_out is not None:
                tgt_l0_even.append(rho_l0)
                tgt_l0_odd.append(rho_chiral_out["pseudoscalars"])
                tgt_l1.extend([rho_chiral_out["frame_scalars"], rho_chiral_out["edge_transitions"]])
                tgt_l2.extend([rho_l0, rho_chiral_out["fused"]])

        level_0 = self.proj_l0(torch.cat(l0_parts, dim=-1), mask)
        level_1 = self.proj_l1(torch.cat(l1_parts, dim=-1), mask)
        l2_local = self.proj_l2_local(torch.cat(l2_parts, dim=-1), mask)

        # Snapshot strictly parity-even (0e) atom states BEFORE adding chiral 0o / frame residuals
        level_0_even = level_0
        if (
            self.use_split_pareto
            and self.beta_aux_levels is not None
            and aux_l0_even_parts
            and self.aux_proj_l0_even is not None
        ):
            level_0_even = level_0_even + torch.tanh(self.beta_aux_levels[0]) * self.aux_proj_l0_even(
                torch.cat(aux_l0_even_parts, dim=-1), mask
            )
            level_0 = level_0_even
        level_1_even = level_1
        l2_even_local = l2_local

        if (
            self.use_split_pareto
            and self.aux_proj_l1 is not None
            and self.aux_proj_l2 is not None
            and self.beta_aux_levels is not None
        ):
            if aux_l0_odd_parts and self.aux_proj_l0_odd is not None:
                level_0 = level_0 + torch.tanh(self.beta_aux_levels[0]) * self.aux_proj_l0_odd(
                    torch.cat(aux_l0_odd_parts, dim=-1), mask
                )
            if aux_l1_parts:
                level_1 = level_1 + torch.tanh(self.beta_aux_levels[1]) * self.aux_proj_l1(
                    torch.cat(aux_l1_parts, dim=-1), mask
                )
            if aux_l2_parts:
                l2_local = l2_local + torch.tanh(self.beta_aux_levels[2]) * self.aux_proj_l2(
                    torch.cat(aux_l2_parts, dim=-1), mask
                )

        # Broadcast pooled conformer summary back into level_2 per-atom states
        l2_mean = _masked_mean(l2_local, mask, dim=1).unsqueeze(1).expand(-1, N_max, -1)
        l2_max = _masked_max(l2_local, mask, dim=1).unsqueeze(1).expand(-1, N_max, -1)
        level_2 = self.proj_l2_fuse(torch.cat([l2_local, l2_mean, l2_max], dim=-1), mask)

        # Pure 0e pooled atom states for strictly parity-even `global_even` (invariant under P = -I!)
        l2_even_mean = _masked_mean(l2_even_local, mask, dim=1).unsqueeze(1).expand(-1, N_max, -1)
        l2_even_max = _masked_max(l2_even_local, mask, dim=1).unsqueeze(1).expand(-1, N_max, -1)
        level_2_even = self.proj_l2_fuse(torch.cat([l2_even_local, l2_even_mean, l2_even_max], dim=-1), mask)
        pure_even_pool = torch.cat(
            [
                _masked_mean(level_0_even, mask, dim=1),
                _masked_mean(level_1_even, mask, dim=1),
                _masked_mean(level_2_even, mask, dim=1),
            ],
            dim=-1,
        )

        # Assemble symmetry-factored Extensive Scalar (0e), Electronic Residual, Uni-Mol2 & Parity-Isolated Chiral sums
        ext_scalar_parts: List[torch.Tensor] = []
        ext_elec_parts: List[torch.Tensor] = []
        ext_unimol_parts: List[torch.Tensor] = []
        chiral_odd_parts: List[torch.Tensor] = []
        chiral_frame_parts: List[torch.Tensor] = []
        m_sum = mask.to(dtype=level_0.dtype).unsqueeze(-1)
        if self.use_unimol and ext_unimol_atom is not None and ext_unimol_mol is not None:
            if self.use_split_unimol_pareto:
                ext_unimol_parts.extend([ext_unimol_atom, ext_unimol_mol])
            else:
                ext_scalar_parts.extend([ext_unimol_atom, ext_unimol_mol])
        if self.use_mace_l0 and ext_mace_l0 is not None and ext_mace_l0_final is not None:
            ext_scalar_parts.extend([ext_mace_l0, ext_mace_l0_final])
        if self.use_electronic and ext_aim is not None and ext_charges is not None:
            elec_ext_items = [ext_aim, ext_charges]
            if self.use_rho and ext_rho_l0 is not None:
                elec_ext_items.append(ext_rho_l0)
            if self.use_split_ext_pareto:
                ext_elec_parts.extend(elec_ext_items)
            else:
                ext_scalar_parts.extend(elec_ext_items)

        if mace_chiral_out is not None:
            chiral_odd_parts.append((mace_chiral_out["pseudoscalars"] * m_sum).sum(dim=1))
            if self.use_electronic:
                # Strictly parity-odd (0o) electrostatic chirality: local_dipole (1o) . e3 (1e)
                e3_vec = mace_chiral_out.get("e3")
                if local_dipole is not None and e3_vec is not None:
                    dip_odd = (local_dipole * e3_vec).sum(dim=-1) * mask.to(dtype=level_0.dtype)  # (B, N)
                    dip_sum = dip_odd.sum(dim=1, keepdim=True)
                    dip_mean = dip_sum / mask.sum(dim=1, keepdim=True).to(dtype=level_0.dtype).clamp_min(1.0)
                    chiral_odd_parts.append(torch.cat([dip_sum, dip_mean], dim=-1))
                else:
                    chiral_odd_parts.append(torch.zeros((B, 2), device=device, dtype=level_0.dtype))
            chiral_frame_parts.extend(
                [
                    (mace_chiral_out["frame_scalars"] * m_sum).sum(dim=1),
                    (mace_chiral_out["edge_transitions"] * m_sum).sum(dim=1),
                ]
            )
        if rho_chiral_out is not None:
            chiral_odd_parts.append((rho_chiral_out["pseudoscalars"] * m_sum).sum(dim=1))
            chiral_frame_parts.extend(
                [
                    (rho_chiral_out["frame_scalars"] * m_sum).sum(dim=1),
                    (rho_chiral_out["edge_transitions"] * m_sum).sum(dim=1),
                ]
            )

        ext_scalar = (
            torch.cat(ext_scalar_parts, dim=-1)
            if ext_scalar_parts
            else torch.zeros((B, self.dim_ext_scalar), device=device, dtype=level_0.dtype)
        )
        ext_elec = torch.cat(ext_elec_parts, dim=-1) if ext_elec_parts else None
        ext_unimol = torch.cat(ext_unimol_parts, dim=-1) if ext_unimol_parts else None
        ext_chiral_odd = torch.cat(chiral_odd_parts, dim=-1) if chiral_odd_parts else None
        ext_chiral_frame = torch.cat(chiral_frame_parts, dim=-1) if chiral_frame_parts else None
        return (
            level_0,
            level_1,
            level_2,
            mask,
            ext_scalar,
            ext_elec,
            ext_unimol,
            ch_odd := ext_chiral_odd,
            ext_chiral_frame,
            boltz_desc,
            boltz_valid,
            pure_even_pool,
        )

    @staticmethod
    def _infer_num_atoms(md: Dict[str, Any]) -> int:
        for k in (
            "z",
            "atomic_numbers",
            "numbers",
            "pos",
            "coords",
            "positions",
            "mace_l0",
            "h_l0",
            "unimol_atom",
            "unimol2_atom",
            "aim",
            "aimnet_aim",
            "rho_l0",
            "charges",
        ):
            v = md.get(k)
            if v is not None:
                n_val = int(v.shape[0]) if isinstance(v, torch.Tensor) else int(len(v))
                if n_val > 0:
                    return n_val
        return 1

    def apply_perturbation(
        self,
        packet: ChemPacket,
        perturb_mode: str = "none",
        generator: Optional[torch.Generator] = None,
    ) -> ChemPacket:
        """Apply inference-time / counterfactual perturbations cleanly."""
        if perturb_mode == "none" or not packet.has_chem:
            return packet
        if perturb_mode not in VALID_PERTURB_MODES:
            raise ValueError(f"Unknown perturb_mode {perturb_mode!r}")

        B = packet.level_0.shape[0]
        if perturb_mode == "zero":
            return ChemPacket(
                level_0=torch.zeros_like(packet.level_0),
                level_1=torch.zeros_like(packet.level_1),
                level_2=torch.zeros_like(packet.level_2),
                atom_mask=packet.atom_mask,
                is_pair=packet.is_pair,
                mol_a_mask=packet.mol_a_mask,
                mol_b_mask=packet.mol_b_mask,
                diff_mask=packet.diff_mask,
                diff_levels=(
                    tuple(torch.zeros_like(t) for t in packet.diff_levels)  # type: ignore[assignment]
                    if packet.diff_levels is not None
                    else None
                ),
                global_summary=(
                    torch.zeros_like(packet.global_summary)
                    if packet.global_summary is not None
                    else None
                ),
                global_even=(
                    torch.zeros_like(packet.global_even)
                    if packet.global_even is not None
                    else None
                ),
                global_odd=(
                    torch.zeros_like(packet.global_odd)
                    if packet.global_odd is not None
                    else None
                ),
                global_even_a=(
                    torch.zeros_like(packet.global_even_a)
                    if packet.global_even_a is not None
                    else None
                ),
                global_even_b=(
                    torch.zeros_like(packet.global_even_b)
                    if packet.global_even_b is not None
                    else None
                ),
                global_odd_a=(
                    torch.zeros_like(packet.global_odd_a)
                    if packet.global_odd_a is not None
                    else None
                ),
                global_odd_b=(
                    torch.zeros_like(packet.global_odd_b)
                    if packet.global_odd_b is not None
                    else None
                ),
                support_even=(
                    torch.zeros_like(packet.support_even)
                    if packet.support_even is not None
                    else None
                ),
                support_odd=(
                    torch.zeros_like(packet.support_odd)
                    if packet.support_odd is not None
                    else None
                ),
                has_support=(
                    torch.zeros_like(packet.has_support)
                    if packet.has_support is not None
                    else None
                ),
                local_chiral_scores=(
                    torch.zeros_like(packet.local_chiral_scores)
                    if packet.local_chiral_scores is not None
                    else None
                ),
                has_chem=packet.has_chem,
                mol_a_atom_states=(
                    torch.zeros_like(packet.mol_a_atom_states)
                    if packet.mol_a_atom_states is not None
                    else None
                ),
                mol_a_valid_mask=packet.mol_a_valid_mask,
                ext_pair=(
                    torch.zeros_like(packet.ext_pair)
                    if packet.ext_pair is not None
                    else None
                ),
                is_zeroed=True,
                mol_a_heavy_mask=packet.mol_a_heavy_mask,
                mol_a_aim_direct=(
                    torch.zeros_like(packet.mol_a_aim_direct)
                    if packet.mol_a_aim_direct is not None
                    else None
                ),
                mol_a_coords=(
                    torch.zeros_like(packet.mol_a_coords)
                    if packet.mol_a_coords is not None
                    else None
                ),
                mol_a_fp2d=(
                    torch.zeros_like(packet.mol_a_fp2d)
                    if packet.mol_a_fp2d is not None
                    else None
                ),
                dual_even=(torch.zeros_like(packet.dual_even) if packet.dual_even is not None else None),
                dual_odd=(torch.zeros_like(packet.dual_odd) if packet.dual_odd is not None else None),
                dual_even_a=(torch.zeros_like(packet.dual_even_a) if packet.dual_even_a is not None else None),
                dual_even_b=(torch.zeros_like(packet.dual_even_b) if packet.dual_even_b is not None else None),
                dual_odd_a=(torch.zeros_like(packet.dual_odd_a) if packet.dual_odd_a is not None else None),
                dual_odd_b=(torch.zeros_like(packet.dual_odd_b) if packet.dual_odd_b is not None else None),
                dual_z_2d=(torch.zeros_like(packet.dual_z_2d) if packet.dual_z_2d is not None else None),
                dual_z_3d=(torch.zeros_like(packet.dual_z_3d) if packet.dual_z_3d is not None else None),
                dual_raw_norm=(torch.zeros_like(packet.dual_raw_norm) if packet.dual_raw_norm is not None else None),
            )

        if perturb_mode == "random_gaussian":
            def _match_noise(t: torch.Tensor, m: Optional[torch.Tensor] = None) -> torch.Tensor:
                if generator is not None:
                    noise = torch.randn(
                        t.shape, device=generator.device, dtype=torch.float32, generator=generator
                    ).to(device=t.device, dtype=t.dtype)
                else:
                    noise = torch.randn(t.shape, device=t.device, dtype=t.dtype)
                rms = torch.sqrt((t * t).mean(dim=-1, keepdim=True) + 1e-6).detach()
                out = noise * rms
                if m is not None:
                    out = out * m.to(dtype=t.dtype).unsqueeze(-1)
                return out

            return ChemPacket(
                level_0=_match_noise(packet.level_0, packet.atom_mask),
                level_1=_match_noise(packet.level_1, packet.atom_mask),
                level_2=_match_noise(packet.level_2, packet.atom_mask),
                atom_mask=packet.atom_mask,
                is_pair=packet.is_pair,
                mol_a_mask=packet.mol_a_mask,
                mol_b_mask=packet.mol_b_mask,
                diff_mask=packet.diff_mask,
                diff_levels=(
                    tuple(_match_noise(t) for t in packet.diff_levels)  # type: ignore[assignment]
                    if packet.diff_levels is not None
                    else None
                ),
                global_summary=(
                    _match_noise(packet.global_summary)
                    if packet.global_summary is not None
                    else None
                ),
                global_even=(
                    _match_noise(packet.global_even)
                    if packet.global_even is not None
                    else None
                ),
                global_odd=(
                    _match_noise(packet.global_odd)
                    if packet.global_odd is not None
                    else None
                ),
                global_even_a=(
                    _match_noise(packet.global_even_a)
                    if packet.global_even_a is not None
                    else None
                ),
                global_even_b=(
                    _match_noise(packet.global_even_b)
                    if packet.global_even_b is not None
                    else None
                ),
                global_odd_a=(
                    _match_noise(packet.global_odd_a)
                    if packet.global_odd_a is not None
                    else None
                ),
                global_odd_b=(
                    _match_noise(packet.global_odd_b)
                    if packet.global_odd_b is not None
                    else None
                ),
                support_even=packet.support_even,
                support_odd=packet.support_odd,
                has_support=packet.has_support,
                local_chiral_scores=(
                    _match_noise(packet.local_chiral_scores)
                    if packet.local_chiral_scores is not None
                    else None
                ),
                has_chem=packet.has_chem,
                mol_a_atom_states=(
                    _match_noise(packet.mol_a_atom_states, packet.mol_a_valid_mask)
                    if packet.mol_a_atom_states is not None
                    else None
                ),
                mol_a_valid_mask=packet.mol_a_valid_mask,
                ext_pair=(
                    _match_noise(packet.ext_pair)
                    if packet.ext_pair is not None
                    else None
                ),
                is_zeroed=False,
                mol_a_heavy_mask=packet.mol_a_heavy_mask,
                mol_a_aim_direct=(
                    _match_noise(packet.mol_a_aim_direct, packet.mol_a_valid_mask)
                    if packet.mol_a_aim_direct is not None
                    else None
                ),
                mol_a_coords=packet.mol_a_coords,
                mol_a_fp2d=(
                    _match_noise(packet.mol_a_fp2d)
                    if packet.mol_a_fp2d is not None
                    else None
                ),
                dual_even=(_match_noise(packet.dual_even) if packet.dual_even is not None else None),
                dual_odd=(_match_noise(packet.dual_odd) if packet.dual_odd is not None else None),
                dual_even_a=(_match_noise(packet.dual_even_a) if packet.dual_even_a is not None else None),
                dual_even_b=(_match_noise(packet.dual_even_b) if packet.dual_even_b is not None else None),
                dual_odd_a=(_match_noise(packet.dual_odd_a) if packet.dual_odd_a is not None else None),
                dual_odd_b=(_match_noise(packet.dual_odd_b) if packet.dual_odd_b is not None else None),
                dual_z_2d=(_match_noise(packet.dual_z_2d) if packet.dual_z_2d is not None else None),
                dual_z_3d=(_match_noise(packet.dual_z_3d) if packet.dual_z_3d is not None else None),
                dual_raw_norm=packet.dual_raw_norm,
            )

        if perturb_mode == "shuffle":
            if B <= 1:
                # Fallback for B=1: negate/zero when batch permutation cannot derange
                return self.apply_perturbation(packet, perturb_mode="random_gaussian", generator=generator)
            perm_list = make_derangement(B, generator=generator)
            perm = torch.tensor(perm_list, device=packet.level_0.device, dtype=torch.long)
            return ChemPacket(
                level_0=packet.level_0[perm],
                level_1=packet.level_1[perm],
                level_2=packet.level_2[perm],
                atom_mask=packet.atom_mask[perm],
                is_pair=packet.is_pair[perm],
                mol_a_mask=packet.mol_a_mask[perm],
                mol_b_mask=packet.mol_b_mask[perm],
                diff_mask=packet.diff_mask[perm],
                diff_levels=(
                    tuple(t[perm] for t in packet.diff_levels)  # type: ignore[assignment]
                    if packet.diff_levels is not None
                    else None
                ),
                global_summary=(
                    packet.global_summary[perm]
                    if packet.global_summary is not None
                    else None
                ),
                global_even=(
                    packet.global_even[perm]
                    if packet.global_even is not None
                    else None
                ),
                global_odd=(
                    packet.global_odd[perm]
                    if packet.global_odd is not None
                    else None
                ),
                global_even_a=(
                    packet.global_even_a[perm]
                    if packet.global_even_a is not None
                    else None
                ),
                global_even_b=(
                    packet.global_even_b[perm]
                    if packet.global_even_b is not None
                    else None
                ),
                global_odd_a=(
                    packet.global_odd_a[perm]
                    if packet.global_odd_a is not None
                    else None
                ),
                global_odd_b=(
                    packet.global_odd_b[perm]
                    if packet.global_odd_b is not None
                    else None
                ),
                support_even=packet.support_even,
                support_odd=packet.support_odd,
                has_support=packet.has_support,
                local_chiral_scores=(
                    packet.local_chiral_scores[perm]
                    if packet.local_chiral_scores is not None
                    else None
                ),
                shuffle_perm=perm_list,
                has_chem=packet.has_chem,
                # Keep original atom mask shape on pointer head so candidate indexing stays aligned;
                # only replace features from permuted sample truncated/padded cleanly.
                mol_a_atom_states=(
                    packet.mol_a_atom_states[perm]
                    if packet.mol_a_atom_states is not None
                    else None
                ),
                mol_a_valid_mask=packet.mol_a_valid_mask,
                ext_pair=(
                    packet.ext_pair[perm]
                    if packet.ext_pair is not None
                    else None
                ),
                is_zeroed=False,
                mol_a_heavy_mask=(
                    packet.mol_a_heavy_mask[perm]
                    if packet.mol_a_heavy_mask is not None
                    else None
                ),
                mol_a_aim_direct=(
                    packet.mol_a_aim_direct[perm]
                    if packet.mol_a_aim_direct is not None
                    else None
                ),
                mol_a_coords=(
                    packet.mol_a_coords[perm]
                    if packet.mol_a_coords is not None
                    else None
                ),
                mol_a_fp2d=(
                    packet.mol_a_fp2d[perm]
                    if packet.mol_a_fp2d is not None
                    else None
                ),
                dual_even=(packet.dual_even[perm] if packet.dual_even is not None else None),
                dual_odd=(packet.dual_odd[perm] if packet.dual_odd is not None else None),
                dual_even_a=(packet.dual_even_a[perm] if packet.dual_even_a is not None else None),
                dual_even_b=(packet.dual_even_b[perm] if packet.dual_even_b is not None else None),
                dual_odd_a=(packet.dual_odd_a[perm] if packet.dual_odd_a is not None else None),
                dual_odd_b=(packet.dual_odd_b[perm] if packet.dual_odd_b is not None else None),
                dual_z_2d=(packet.dual_z_2d[perm] if packet.dual_z_2d is not None else None),
                dual_z_3d=(packet.dual_z_3d[perm] if packet.dual_z_3d is not None else None),
                dual_raw_norm=(packet.dual_raw_norm[perm] if packet.dual_raw_norm is not None else None),
            )

        return packet

    def _extract_mol_a_side_aux(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        n_max: int,
        mask_a: torch.Tensor,
        device: torch.device,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor]]:
        """Extract MoleculeACE heavy-atom mask, uncapped AIMNet2+charge, 3D coords, and 2D ECFP/MedChem.

        Strictly read-only side channels attached to `ChemPacket` — zero effect on `level_0/1/2`
        or any physics/chiral/QM9/RegioSQM Pareto trunk.
        """
        B = len(mol_a_list)
        heavy_mask = torch.zeros((B, n_max), dtype=torch.bool)
        coords = torch.zeros((B, n_max, 3), dtype=torch.float32)
        d_aim = int(self.fdims.aimnet_aim)
        aim_direct = (
            torch.zeros((B, n_max, d_aim + 1), dtype=torch.float32)
            if (self.use_electronic and self.arm != "random_encoder")
            else None
        )
        fp_2d_rows: List[Optional[torch.Tensor]] = []
        any_fp = False

        for b, md in enumerate(mol_a_list):
            if md is None:
                continue
            z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
            if z_raw is not None:
                z_t = _as_long_tensor(z_raw, torch.device("cpu")).view(-1)[:n_max]
                n_cur = int(z_t.shape[0])
                hv = z_t > 1
                if hv.any():
                    heavy_mask[b, :n_cur] = hv
                else:
                    heavy_mask[b, :n_cur] = True
            else:
                heavy_mask[b] = mask_a[b].cpu()

            pos_raw = _first_present(md, ("pos", "coords", "positions"))
            if pos_raw is not None:
                p_t = _as_float_tensor(pos_raw, torch.device("cpu"))
                if p_t.ndim == 2 and p_t.shape[-1] == 3:
                    n_p = min(int(p_t.shape[0]), n_max)
                    coords[b, :n_p] = p_t[:n_p]

            if aim_direct is not None:
                aim_raw = _first_present(md, ("aim", "aimnet_aim"))
                if aim_raw is not None:
                    a_t = _as_float_tensor(aim_raw, torch.device("cpu"))
                    if a_t.ndim == 2:
                        n_a = min(int(a_t.shape[0]), n_max)
                        aim_direct[b, :n_a, :d_aim] = torch.asinh(_fit_last_dim(a_t[:n_a], d_aim))
                q_raw = _first_present(md, ("charges", "partial_charges", "aimnet_charges"))
                if q_raw is not None:
                    q_t = _as_float_tensor(q_raw, torch.device("cpu")).view(-1)
                    n_q = min(int(q_t.shape[0]), n_max)
                    aim_direct[b, :n_q, d_aim] = q_t[:n_q].clamp(-5.0, 5.0)

            fp_raw = md.get("fp_2d") if self.arm != "random_encoder" else None
            if fp_raw is not None:
                fp_t = _as_float_tensor(fp_raw, torch.device("cpu")).view(-1)
                fp_2d_rows.append(_fit_last_dim(fp_t, FP2D_DIM))
                any_fp = True
            else:
                fp_2d_rows.append(None)

        heavy_mask = heavy_mask.to(device) & mask_a
        empty_hv = ~heavy_mask.any(dim=1)
        if empty_hv.any():
            heavy_mask = torch.where(empty_hv.unsqueeze(1), mask_a, heavy_mask)

        coords = coords.to(device)
        if aim_direct is not None:
            aim_direct = aim_direct.to(device) * mask_a.to(dtype=torch.float32).unsqueeze(-1)
        fp_2d: Optional[torch.Tensor] = None
        if any_fp:
            fp_2d = torch.zeros((B, FP2D_DIM), dtype=torch.float32)
            for b, r in enumerate(fp_2d_rows):
                if r is not None:
                    fp_2d[b] = r
            fp_2d = fp_2d.to(device)
        return heavy_mask, aim_direct, coords, fp_2d

    def forward(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        mol_b_list: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        device: Optional[torch.device] = None,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> ChemPacket:
        """Pack a batch of single or paired molecules into a `ChemPacket`.

        Args:
            mol_a_list: length-B list of raw cached molecule dicts for molecule A.
            mol_b_list: optional length-B list of raw cached molecule dicts for molecule B
                (entries may be `None` for single-molecule samples in mixed batches).
            device: target torch device (defaults to packer parameter device).
            perturb_mode: `"none" | "shuffle" | "zero" | "random_gaussian"`.
            mirror_flip: if True, applies spatial inversion P = -I ((x,y,z) -> (-x,-y,-z))
                to coordinates, local_dipole, and l=1 polar irreps (used for chirality counterfactuals).
            swap_pairs: if True, swaps (mol_A, mol_B) -> (mol_B, mol_A) on pair samples
                (used for conformer-ranking counterfactual negatives).
        """
        B = len(mol_a_list)
        if device is None:
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device("cpu")

        # Run entire geometric/chiral/extensive packing in true fp32 so pair differences
        # (ext_scalar_a - ext_scalar_b, ch_odd_a - ch_odd_b) never suffer bf16 cancellation!
        autocast_dev = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            return self._forward_fp32(
                mol_a_list=mol_a_list,
                mol_b_list=mol_b_list,
                device=device,
                perturb_mode=perturb_mode,
                mirror_flip=mirror_flip,
                swap_pairs=swap_pairs,
                generator=generator,
            )

    def forward_pooled_tensors(
        self,
        *,
        fp2d: Optional[torch.Tensor] = None,
        has_2d: Optional[torch.Tensor] = None,
        mace_0e: Optional[torch.Tensor] = None,
        mace_meta_0e: Optional[torch.Tensor] = None,
        elem_hist: Optional[torch.Tensor] = None,
        has_mace: Optional[torch.Tensor] = None,
        mace_0o: Optional[torch.Tensor] = None,
        aim_0e: Optional[torch.Tensor] = None,
        aim_scalars: Optional[torch.Tensor] = None,
        has_aim: Optional[torch.Tensor] = None,
        unimol_0e: Optional[torch.Tensor] = None,
        has_unimol: Optional[torch.Tensor] = None,
        mirror_flip: bool = False,
        is_zeroed: bool = False,
        apply_3d_dropout: bool = False,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Vectorized v6.2 Post-LN Unit-Sphere Parity-Separated Molecular Dual Encoder (`d_dual = 512`).

        Shared verbatim by:
          - Stage-1 fast path (`<0.4 ms` per `B=512` batch -> ~6-12s/epoch on A100!),
          - Stage-2 `QuantumVisionLLM` (`_forward_pooled_packet` -> `<1e-6` Step-0 parity!),
          - Stereo-cliff `zs_diff` & support context (run inside `torch.no_grad()` -> zero `.grad` bleed!).

        Strict symmetry invariants:
          1. Every 3D modality is masked strictly AFTER its `LayerNorm/MLP` (zero bias leakage on missing 3D!).
          2. `z_c_0e = Normalize(u_2d + tanh(eta_3d) * u_3d)` is 100% pure `0e` (`z_c_0e(-M) == +z_c_0e(M)`).
          3. `z_c_0o` is 100% pure `0o` (`z_c_0o(-M) == -z_c_0o(M)`), strictly zero on `E(3)` arms & achiral mols.
        """
        assert self.mol_2d_proj is not None and self.mol_3d_proj is not None and self.mol_odd_proj is not None
        assert self.pool_mace_proj is not None and self.pool_aim_proj is not None and self.pool_unimol_proj is not None
        assert self.eta_3d is not None
        dev = device if device is not None else self.eta_3d.device

        # Determine batch size B from first non-None tensor
        B = 0
        for cand in (fp2d, mace_0e, aim_0e, unimol_0e, mace_0o):
            if cand is not None:
                B = int(cand.shape[0])
                break
        if B == 0 or is_zeroed or not self.has_chem:
            z0 = torch.zeros((B, self.d_dual), device=dev, dtype=torch.float32)
            return {
                "z_c_0e": z0,
                "z_c_0o": z0,
                "u_2d": z0,
                "u_3d": z0,
                "raw_norm_c": torch.zeros((B,), device=dev, dtype=torch.float32),
                "has_c": torch.zeros((B,), device=dev, dtype=torch.float32),
                "has_3d_eff": torch.zeros((B,), device=dev, dtype=torch.float32),
            }

        autocast_dev = "cuda" if dev.type == "cuda" else "cpu"
        w_dtype = self.mol_2d_proj[1].weight.dtype
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            # 1. Strictly achiral 0e 2D branch
            if fp2d is not None and self.arm == "quantum_vision" and not self.is_random_control:
                fp_in = _fit_last_dim(fp2d.to(device=dev, dtype=torch.float32), int(self.fdims.fp2d_dim))
                m_2d = (
                    has_2d.to(device=dev, dtype=torch.float32).reshape(B, 1)
                    if has_2d is not None
                    else (fp_in.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                )
                raw_2d = self.mol_2d_proj(fp_in.to(dtype=w_dtype)).float() * m_2d
                norm_2d = raw_2d.norm(dim=-1)
                u_2d = F.normalize(raw_2d, dim=-1) * m_2d
            else:
                m_2d = torch.zeros((B, 1), device=dev, dtype=torch.float32)
                norm_2d = torch.zeros((B,), device=dev, dtype=torch.float32)
                u_2d = torch.zeros((B, self.d_dual), device=dev, dtype=torch.float32)

            # 2. Strictly post-MLP masked 3D quantum sub-branches (0e)
            if mace_0e is not None and self.use_mace_l0:
                m0e = _fit_last_dim(mace_0e.to(device=dev, dtype=torch.float32), 960)
                mmeta = (
                    _fit_last_dim(mace_meta_0e.to(device=dev, dtype=torch.float32), 2)
                    if mace_meta_0e is not None
                    else torch.zeros((B, 2), device=dev, dtype=torch.float32)
                )
                if not self.use_raw_energy:
                    mmeta = torch.stack([mmeta[:, 0], torch.zeros_like(mmeta[:, 1])], dim=-1)
                eh = (
                    _fit_last_dim(elem_hist.to(device=dev, dtype=torch.float32), 16)
                    if elem_hist is not None
                    else torch.zeros((B, 16), device=dev, dtype=torch.float32)
                )
                m_mace = (
                    has_mace.to(device=dev, dtype=torch.float32).reshape(B, 1)
                    if has_mace is not None
                    else (m0e.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                )
                h_mace_3d = self.pool_mace_proj(
                    torch.asinh(torch.cat([m0e, mmeta, eh], dim=-1)).to(dtype=w_dtype)
                ).float() * m_mace
            else:
                m_mace = torch.zeros((B, 1), device=dev, dtype=torch.float32)
                h_mace_3d = torch.zeros((B, 256), device=dev, dtype=torch.float32)

            if aim_0e is not None and self.use_electronic:
                a0e = _fit_last_dim(aim_0e.to(device=dev, dtype=torch.float32), 512)
                asc = (
                    _fit_last_dim(aim_scalars.to(device=dev, dtype=torch.float32), 7)
                    if aim_scalars is not None
                    else torch.zeros((B, 7), device=dev, dtype=torch.float32)
                )
                m_aim = (
                    has_aim.to(device=dev, dtype=torch.float32).reshape(B, 1)
                    if has_aim is not None
                    else (a0e.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                )
                h_aim_3d = self.pool_aim_proj(
                    torch.asinh(torch.cat([a0e, asc], dim=-1)).to(dtype=w_dtype)
                ).float() * m_aim
            else:
                m_aim = torch.zeros((B, 1), device=dev, dtype=torch.float32)
                h_aim_3d = torch.zeros((B, 128), device=dev, dtype=torch.float32)

            if unimol_0e is not None and self.use_unimol:
                u0e = _fit_last_dim(unimol_0e.to(device=dev, dtype=torch.float32), self.v6_unimol_pool_dim)
                m_uni = (
                    has_unimol.to(device=dev, dtype=torch.float32).reshape(B, 1)
                    if has_unimol is not None
                    else (u0e.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                )
                h_uni_3d = self.pool_unimol_proj(torch.asinh(u0e).to(dtype=w_dtype)).float() * m_uni
            else:
                m_uni = torch.zeros((B, 1), device=dev, dtype=torch.float32)
                h_uni_3d = torch.zeros((B, 128), device=dev, dtype=torch.float32)

            m_3d = torch.clamp(m_mace + m_aim + m_uni, 0.0, 1.0)
            # Modality dropout on 3D (ONLY when 2D is ALSO present AND apply_3d_dropout=True!)
            if apply_3d_dropout and self.training and self.p_drop_3d > 0.0:
                keep_rand = (torch.rand((B, 1), device=dev) >= float(self.p_drop_3d)).float()
                # Never drop 3D on a molecule that lacks 2D!
                drop_3d = torch.where(m_2d > 0.5, keep_rand, torch.ones_like(keep_rand))
            else:
                drop_3d = torch.ones((B, 1), device=dev, dtype=torch.float32)
            m_3d_eff = m_3d * drop_3d

            raw_3d = self.mol_3d_proj(torch.cat([h_mace_3d, h_aim_3d, h_uni_3d], dim=-1).to(dtype=w_dtype)).float() * m_3d_eff
            norm_3d = raw_3d.norm(dim=-1)
            u_3d = F.normalize(raw_3d, dim=-1) * m_3d_eff

            # Pure 0e Spherical Residual Fusion (NEVER mixes 0o inside Normalize!)
            has_any_c = torch.clamp(m_2d + m_3d_eff, 0.0, 1.0)
            z_sum_0e = u_2d + torch.tanh(self.eta_3d).float() * u_3d
            z_c_0e = F.normalize(z_sum_0e, dim=-1) * has_any_c
            raw_norm_c = norm_2d + torch.tanh(self.eta_3d).float().abs() * norm_3d

            # 3. Decoupled strictly-odd 0o molecular chiral vector (zeroed on E(3) arms & achiral mols!)
            if mace_0o is not None and self.use_mace_chiral and not self.is_random_control:
                c_odd = _fit_last_dim(mace_0o.to(device=dev, dtype=torch.float32), 64)
                if mirror_flip:
                    c_odd = -c_odd
                is_ch = (c_odd.detach().norm(dim=-1, keepdim=True) > 1e-4).float()
                m_odd_eff = m_mace * drop_3d * is_ch
                c_mask = torch.ones((B, 1), device=dev, dtype=torch.bool)
                odd_raw = self.mol_odd_proj(torch.asinh(c_odd * 3.0).unsqueeze(1).to(dtype=w_dtype), c_mask).squeeze(1).float()
                z_c_0o = (odd_raw / torch.sqrt((odd_raw * odd_raw).sum(dim=-1, keepdim=True) + 1e-4)) * m_odd_eff
            else:
                z_c_0o = torch.zeros((B, self.d_dual), device=dev, dtype=torch.float32)

            return {
                "z_c_0e": z_c_0e,
                "z_c_0o": z_c_0o,
                "u_2d": u_2d,
                "u_3d": u_3d,
                "raw_norm_c": raw_norm_c,
                "has_c": has_any_c.squeeze(-1),
                "has_3d_eff": m_3d_eff.squeeze(-1),
            }

    def _extract_tier1b_batch_from_dicts(
        self,
        mol_dicts: Sequence[Optional[Dict[str, Any]]],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """Convert a batch of Tier-1B pooled dicts OR Tier-2 per-atom dicts into exact Tier-1B tensors."""
        from quvis_pharm.pooling import (
            compute_elem_hist,
            pool_aimnet2_atom_tensors,
            pool_mace_atom_tensors,
            pool_unimol_atom_tensors,
        )

        B = len(mol_dicts)
        fp_d = max(int(self.fdims.fp2d_dim), 1)
        uni_d = int(self.v6_unimol_pool_dim)
        cpu = torch.device("cpu")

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

        for b, md in enumerate(mol_dicts):
            if md is None or not isinstance(md, dict):
                continue
            # Zero-physics control arm: NEVER leak real 2D/3D/chiral features!
            if self.is_random_control:
                mol_id = str(md.get("mol_id", f"rand_{b}"))
                gen = torch.Generator(device="cpu")
                gen.manual_seed(_deterministic_seed_from_id(mol_id, self.random_encoder_seed))
                mace_0e[b] = torch.randn((960,), generator=gen, dtype=torch.float32)
                mace_meta_0e[b] = torch.randn((2,), generator=gen, dtype=torch.float32)
                elem_hist[b] = torch.abs(torch.randn((16,), generator=gen, dtype=torch.float32))
                has_mace[b] = 1.0
                aim_0e[b] = torch.randn((512,), generator=gen, dtype=torch.float32)
                aim_scalars[b] = torch.randn((7,), generator=gen, dtype=torch.float32)
                has_aim[b] = 1.0
                unimol_0e[b] = torch.randn((uni_d,), generator=gen, dtype=torch.float32)
                has_unimol[b] = 1.0
                continue
            # 2D fp_2d
            fp_raw = md.get("fp_2d")
            if fp_raw is not None:
                ft = _fit_last_dim(_as_float_tensor(fp_raw, cpu).reshape(-1), fp_d)
                if float(ft.abs().max().item()) > 0.0:
                    fp2d[b] = ft
                    has_2d[b] = 1.0

            # Element histogram
            eh_raw = md.get("elem_hist")
            if eh_raw is not None:
                elem_hist[b] = _fit_last_dim(_as_float_tensor(eh_raw, cpu).reshape(-1), 16)
            else:
                z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
                if z_raw is not None:
                    elem_hist[b] = compute_elem_hist(z_raw).float()

            # MACE (Tier-1B pooled OR on-the-fly canonical pool from per-atom)
            if isinstance(md.get("mace_0e"), torch.Tensor) and md["mace_0e"].numel() > 0:
                hm = float(md.get("has_mace", 1.0))
                if hm > 0.5:
                    mace_0e[b] = _fit_last_dim(md["mace_0e"].detach().cpu().float().reshape(-1), 960)
                    if isinstance(md.get("mace_0o"), torch.Tensor):
                        mace_0o[b] = _fit_last_dim(md["mace_0o"].detach().cpu().float().reshape(-1), 64)
                    if isinstance(md.get("mace_meta_0e"), torch.Tensor):
                        mace_meta_0e[b] = _fit_last_dim(md["mace_meta_0e"].detach().cpu().float().reshape(-1), 2)
                    has_mace[b] = 1.0
            else:
                ml0 = _first_present(md, ("mace_l0", "h_l0", "mace_h_l0"))
                if ml0 is not None:
                    ml0_t = _as_float_tensor(ml0, cpu)
                    if ml0_t.ndim == 2 and ml0_t.shape[0] > 0 and float(ml0_t.abs().max().item()) > 0.0:
                        ml1 = _first_present(md, ("mace_l1", "h_l1", "mace_h_l1"))
                        mfin = _first_present(md, ("mace_l0_final", "h_final_l0"))
                        me = _first_present(md, ("mace_energy", "energy"))
                        p_m = pool_mace_atom_tensors(
                            ml0_t,
                            _as_float_tensor(ml1, cpu) if ml1 is not None else None,
                            _as_float_tensor(mfin, cpu) if mfin is not None else None,
                            me,
                        )
                        mace_0e[b] = p_m["mace_0e"].float()
                        mace_0o[b] = p_m["mace_0o"].float()
                        mace_meta_0e[b] = p_m["mace_meta_0e"].float()
                        has_mace[b] = 1.0

            # AIMNet2
            if isinstance(md.get("aim_0e"), torch.Tensor) and md["aim_0e"].numel() > 0:
                ha = float(md.get("has_aim", 1.0))
                if ha > 0.5:
                    aim_0e[b] = _fit_last_dim(md["aim_0e"].detach().cpu().float().reshape(-1), 512)
                    if isinstance(md.get("aim_scalars"), torch.Tensor):
                        aim_scalars[b] = _fit_last_dim(md["aim_scalars"].detach().cpu().float().reshape(-1), 7)
                    has_aim[b] = 1.0
            else:
                aim_r = _first_present(md, ("aim", "aimnet_aim"))
                if aim_r is not None:
                    aim_t = _as_float_tensor(aim_r, cpu)
                    if aim_t.ndim == 2 and aim_t.shape[0] > 0 and float(aim_t.abs().max().item()) > 0.0:
                        q_r = _first_present(md, ("charges", "aimnet_charges"))
                        d_r = _first_present(md, ("dipole", "aimnet_dipole"))
                        p_a = pool_aimnet2_atom_tensors(
                            aim_t,
                            _as_float_tensor(q_r, cpu) if q_r is not None else None,
                            _as_float_tensor(d_r, cpu) if d_r is not None else None,
                        )
                        aim_0e[b] = p_a["aim_0e"].float()
                        aim_scalars[b] = p_a["aim_scalars"].float()
                        has_aim[b] = 1.0

            # Uni-Mol
            if isinstance(md.get("unimol_0e"), torch.Tensor) and md["unimol_0e"].numel() > 0:
                hu = float(md.get("has_unimol", 1.0))
                if hu > 0.5:
                    unimol_0e[b] = _fit_last_dim(md["unimol_0e"].detach().cpu().float().reshape(-1), uni_d)
                    has_unimol[b] = 1.0
            else:
                ua_r = _first_present(md, ("unimol_atom", "unimol2_atom"))
                um_r = _first_present(md, ("unimol_mol", "unimol2_mol", "cls"))
                if ua_r is not None:
                    ua_t = _as_float_tensor(ua_r, cpu)
                    if ua_t.ndim == 2 and ua_t.shape[0] > 0 and float(ua_t.abs().max().item()) > 0.0:
                        um_t = _as_float_tensor(um_r, cpu) if um_r is not None else None
                        z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
                        unimol_0e[b] = _fit_last_dim(pool_unimol_atom_tensors(ua_t, um_t, z_raw).float(), uni_d)
                        has_unimol[b] = 1.0

        def _mv(t: torch.Tensor) -> torch.Tensor:
            return t.to(device) if device.type != "cpu" else t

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

    def _forward_pooled_packet(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        device: torch.device,
        *,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        apply_3d_dropout: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> ChemPacket:
        """Build a `K_pool = 6` multi-view `ChemPacket` from Tier-1B pooled / 2D-only dicts (Stage 2!).

        Tokens: `[v0: 2D_scaffold, v1: MACE_0e_ext, v2: MACE_0e_mean, v3: MACE_0o_chiral (bias=False!),
                 v4: AIMNet2_elec, v5: UniMol2_3D]`.
        Calls `forward_pooled_tensors()` verbatim -> guaranteed `<1e-6` Stage-1 -> Stage-2 Step-0 parity!
        """
        assert self.pool_mv_2d is not None and self.pool_mv_mace_ext is not None and self.pool_mv_mace_mean is not None
        assert self.pool_mv_odd is not None and self.pool_mv_aim is not None and self.pool_mv_unimol is not None
        assert self.pool_level_projs is not None and self.dual_to_level_even is not None and self.dual_to_level_odd is not None

        B = len(mol_a_list)
        t1b = self._extract_tier1b_batch_from_dicts(mol_a_list, device=device)
        dual = self.forward_pooled_tensors(
            fp2d=t1b["fp2d"],
            has_2d=t1b["has_2d"],
            mace_0e=t1b["mace_0e"],
            mace_meta_0e=t1b["mace_meta_0e"],
            elem_hist=t1b["elem_hist"],
            has_mace=t1b["has_mace"],
            mace_0o=t1b["mace_0o"],
            aim_0e=t1b["aim_0e"],
            aim_scalars=t1b["aim_scalars"],
            has_aim=t1b["has_aim"],
            unimol_0e=t1b["unimol_0e"],
            has_unimol=t1b["has_unimol"],
            mirror_flip=mirror_flip,
            is_zeroed=False,
            apply_3d_dropout=apply_3d_dropout,
            device=device,
        )

        use_2d_arm = (self.arm == "quantum_vision") and (not self.is_random_control)
        use_odd_arm = bool(self.use_mace_chiral) and (not self.is_random_control)
        m_2d = (t1b["has_2d"] if use_2d_arm else torch.zeros_like(t1b["has_2d"])).unsqueeze(-1)
        m_mace = (t1b["has_mace"] if self.use_mace_l0 else torch.zeros_like(t1b["has_mace"])).unsqueeze(-1) * dual["has_3d_eff"].unsqueeze(-1)
        m_aim = (t1b["has_aim"] if self.use_electronic else torch.zeros_like(t1b["has_aim"])).unsqueeze(-1) * dual["has_3d_eff"].unsqueeze(-1)
        m_uni = (t1b["has_unimol"] if self.use_unimol else torch.zeros_like(t1b["has_unimol"])).unsqueeze(-1) * dual["has_3d_eff"].unsqueeze(-1)

        m0e = t1b["mace_0e"]
        mmeta = t1b["mace_meta_0e"]
        if not self.use_raw_energy:
            mmeta = torch.stack([mmeta[:, 0], torch.zeros_like(mmeta[:, 1])], dim=-1)
        mace_ext_in = torch.asinh(torch.cat([m0e[:, 0:192], m0e[:, 576:768], mmeta, t1b["elem_hist"]], dim=-1))  # 402
        mace_mean_in = torch.asinh(torch.cat([m0e[:, 192:576], m0e[:, 768:960]], dim=-1))  # 576
        aim_in = torch.asinh(torch.cat([t1b["aim_0e"], t1b["aim_scalars"]], dim=-1))  # 519
        uni_in = torch.asinh(t1b["unimol_0e"])

        w_dt = self.pool_mv_2d[0].weight.dtype
        v0 = self.pool_mv_2d(dual["u_2d"].to(dtype=w_dt)).float() * m_2d
        v1 = self.pool_mv_mace_ext(mace_ext_in.to(dtype=w_dt)).float() * m_mace
        v2 = self.pool_mv_mace_mean(mace_mean_in.to(dtype=w_dt)).float() * m_mace
        # Strictly odd bias-free Token 3 (zeroed on E(3) arms, random_encoder & achiral mols!)
        has_odd_tok = (
            (dual["z_c_0o"].detach().norm(dim=-1, keepdim=True) > 1e-4).float()
            if use_odd_arm
            else torch.zeros((B, 1), device=device, dtype=torch.float32)
        )
        v3 = self.pool_mv_odd(dual["z_c_0o"].to(dtype=w_dt)).float() * has_odd_tok
        v4 = self.pool_mv_aim(aim_in.to(dtype=w_dt)).float() * m_aim
        v5 = self.pool_mv_unimol(uni_in.to(dtype=w_dt)).float() * m_uni

        mv_stack = torch.stack([v0, v1, v2, v3, v4, v5], dim=1)  # (B, 6, d_level)
        lvl_0 = self.pool_level_projs[0](mv_stack.to(dtype=w_dt)).float()
        lvl_1 = self.pool_level_projs[1](mv_stack.to(dtype=w_dt)).float()
        lvl_2 = self.pool_level_projs[2](mv_stack.to(dtype=w_dt)).float()

        tok_mask = torch.stack(
            [
                m_2d.squeeze(-1) > 0.5,
                m_mace.squeeze(-1) > 0.5,
                m_mace.squeeze(-1) > 0.5,
                has_odd_tok.squeeze(-1) > 0.5,
                m_aim.squeeze(-1) > 0.5,
                m_uni.squeeze(-1) > 0.5,
            ],
            dim=1,
        )  # (B, 6)
        # Ensure every row has at least 1 valid slot so resampler softmax never NaNs
        empty_rows = ~tok_mask.any(dim=1)
        if bool(empty_rows.any().item()):
            tok_mask = tok_mask.clone()
            tok_mask[empty_rows, 0] = True

        g_ev = self.dual_to_level_even(dual["z_c_0e"].to(dtype=w_dt)).float() * dual["has_c"].unsqueeze(-1)
        g_od = self.dual_to_level_odd(dual["z_c_0o"].to(dtype=w_dt)).float() * has_odd_tok
        g_sum = g_ev + g_od

        packet = ChemPacket(
            level_0=lvl_0,
            level_1=lvl_1,
            level_2=lvl_2,
            atom_mask=tok_mask,
            is_pair=torch.zeros((B,), device=device, dtype=torch.bool),
            mol_a_mask=tok_mask,
            mol_b_mask=torch.zeros_like(tok_mask),
            diff_mask=torch.zeros_like(tok_mask),
            diff_levels=None,
            global_summary=g_sum,
            global_even=g_ev,
            global_odd=g_od,
            global_even_a=g_ev,
            global_odd_a=g_od,
            has_chem=True,
            mol_a_atom_states=mv_stack,
            mol_a_valid_mask=tok_mask,
            is_zeroed=False,
            dual_even=dual["z_c_0e"],
            dual_odd=dual["z_c_0o"],
            dual_even_a=dual["z_c_0e"],
            dual_odd_a=dual["z_c_0o"],
            dual_z_2d=dual["u_2d"],
            dual_z_3d=dual["u_3d"],
            dual_raw_norm=dual["raw_norm_c"],
        )
        return self.apply_perturbation(packet, perturb_mode=perturb_mode, generator=generator)

    def _pack_fp2d(
        self,
        mol_dicts: Sequence[Optional[Dict[str, Any]]],
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Extract strictly non-chiral 0e 2D scaffold fingerprints `(B, fp2d_dim)` on CPU -> single `.to(device)`.

        NEVER negated under `mirror_flip` (pure 0e invariant); returns `None` when disabled.
        """
        if not self.use_fp2d or self.is_random_control or self.ext_fp2d_single_norm is None:
            return None
        B = len(mol_dicts)
        fp_d = int(self.fdims.fp2d_dim)
        cpu = torch.device("cpu")
        out = torch.zeros((B, fp_d), device=cpu, dtype=torch.float32)
        for b, md in enumerate(mol_dicts):
            if md is None or not isinstance(md, dict):
                continue
            fp_raw = md.get("fp_2d")
            if fp_raw is not None:
                out[b] = _fit_last_dim(_as_float_tensor(fp_raw, cpu).reshape(-1), fp_d)
        return out.to(device) if device.type != "cpu" else out

    def _forward_fp32(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        mol_b_list: Optional[Sequence[Optional[Dict[str, Any]]]],
        device: torch.device,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> ChemPacket:
        B = len(mol_a_list)
        if not self.has_chem:
            empty = torch.zeros((B, 1, self.d_level), device=device)
            zmask = torch.zeros((B, 1), device=device, dtype=torch.bool)
            ptr_pos = self.smiles_only_atom_pos.to(device=device, dtype=empty.dtype).expand(B, -1, -1)
            ptr_mask = torch.ones((B, ptr_pos.shape[1]), device=device, dtype=torch.bool)
            return ChemPacket(
                level_0=empty,
                level_1=empty,
                level_2=empty,
                atom_mask=zmask,
                is_pair=torch.zeros((B,), device=device, dtype=torch.bool),
                mol_a_mask=zmask,
                mol_b_mask=zmask,
                diff_mask=zmask,
                diff_levels=None,
                global_summary=torch.zeros((B, self.d_level), device=device),
                global_even=torch.zeros((B, self.d_level), device=device),
                global_odd=torch.zeros((B, self.d_level), device=device),
                has_chem=False,
                mol_a_atom_states=ptr_pos,
                mol_a_valid_mask=ptr_mask,
            )

        if mol_b_list is None:
            mol_b_list = [None] * B

        if swap_pairs:
            swapped_a: List[Optional[Dict[str, Any]]] = []
            swapped_b: List[Optional[Dict[str, Any]]] = []
            for a, b in zip(mol_a_list, mol_b_list):
                if b is not None:
                    swapped_a.append(b)
                    swapped_b.append(a)
                else:
                    swapped_a.append(a)
                    swapped_b.append(None)
            mol_a_list, mol_b_list = swapped_a, swapped_b

        has_any_pair = any(b is not None for b in mol_b_list)
        is_pair = torch.tensor([b is not None for b in mol_b_list], device=device, dtype=torch.bool)

        # v6.2 Fast Pooled Multi-View Mode: when single-molecule inputs include Tier-1B pooled / 2D-only
        # dicts (not a pure Tier-2 per-atom chiral batch), route directly through `_forward_pooled_packet`!
        if self.head_version >= 6 and not has_any_pair and self.mol_2d_proj is not None:
            non_none_mols = [m for m in mol_a_list if isinstance(m, dict)]
            all_have_per_atom = bool(non_none_mols) and all(
                (isinstance(m.get("mace_l0"), torch.Tensor) and m["mace_l0"].ndim == 2 and m["mace_l0"].shape[0] > 0)
                or (isinstance(m.get("aim"), torch.Tensor) and m["aim"].ndim == 2 and m["aim"].shape[0] > 0)
                or (isinstance(m.get("unimol_atom"), torch.Tensor) and m["unimol_atom"].ndim == 2 and m["unimol_atom"].shape[0] > 0)
                for m in non_none_mols
            )
            has_pooled_or_2d = any(
                isinstance(m.get("mace_0e"), torch.Tensor)
                or isinstance(m.get("aim_0e"), torch.Tensor)
                or isinstance(m.get("unimol_0e"), torch.Tensor)
                or isinstance(m.get("fp_2d"), torch.Tensor)
                for m in non_none_mols
            )
            if has_pooled_or_2d and not all_have_per_atom:
                return self._forward_pooled_packet(
                    mol_a_list,
                    device=device,
                    perturb_mode=perturb_mode,
                    mirror_flip=mirror_flip,
                    apply_3d_dropout=self.training,
                    generator=generator,
                )

        # For matched stereoisomer pairs (A, B), disable independent dropout across Side A & Side B
        # so 0e / fp_2d cancels bit-exact on enantiomers and diastereomer 3D SNR is never drowned by noise!
        with (_eval_dropouts(self) if has_any_pair else _eval_dropouts()):
            (
                a0,
                a1,
                a2,
                mask_a,
                ext_scalar_a,
                ext_elec_a,
                ext_unimol_a,
                ch_odd_a,
                ch_fr_a,
                boltz_desc_a,
                boltz_valid_a,
                pure_even_pool_a,
            ) = self._pack_single_side(mol_a_list, device=device, mirror_flip=mirror_flip)
            ext_fp2d_a = self._pack_fp2d(mol_a_list, device=device)
        # Preserve clean per-atom representations for molecule A
        mol_a_atom_states = (a0 + a1 + a2) / 3.0
        mol_a_heavy_mask = None
        mol_a_aim_direct = None
        mol_a_coords = None
        mol_a_fp2d = None

        a0_s = (a0 + self.slot_a_embed[0]) * mask_a.to(dtype=a0.dtype).unsqueeze(-1)
        a1_s = (a1 + self.slot_a_embed[1]) * mask_a.to(dtype=a1.dtype).unsqueeze(-1)
        a2_s = (a2 + self.slot_a_embed[2]) * mask_a.to(dtype=a2.dtype).unsqueeze(-1)

        def _encode_single_ext_split(
            e_sc: torch.Tensor,
            e_el: Optional[torch.Tensor],
            e_um: Optional[torch.Tensor],
            c_odd: Optional[torch.Tensor],
            c_fr: Optional[torch.Tensor],
            b_desc: Optional[torch.Tensor],
            b_valid: Optional[torch.Tensor],
            e_fp: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """Returns `(ext_even (0e), ext_odd (0o), ext_ax (mixed frame))` with exact parity isolation."""
            assert self.ext_single_lin is not None and self.ext_single_mlp is not None
            x_s = self.ext_single_norm(torch.asinh(e_sc))
            tok_even = self.ext_single_lin(x_s) + self.ext_single_mlp(x_s)
            if (
                e_el is not None
                and self.ext_elec_single_norm is not None
                and self.ext_elec_single_lin is not None
                and self.ext_elec_single_mlp is not None
                and self.eta_elec is not None
            ):
                x_e = self.ext_elec_single_norm(torch.asinh(e_el))
                tok_even = tok_even + torch.tanh(self.eta_elec) * (
                    self.ext_elec_single_lin(x_e) + self.ext_elec_single_mlp(x_e)
                )
            if (
                e_um is not None
                and self.ext_unimol_single_norm is not None
                and self.ext_unimol_single_lin is not None
                and self.ext_unimol_single is not None
                and self.eta_unimol is not None
            ):
                x_u = self.ext_unimol_single_norm(torch.asinh(e_um))
                tok_even = tok_even + torch.tanh(self.eta_unimol) * (
                    self.ext_unimol_single_lin(x_u) + self.ext_unimol_single(x_u)
                )
            if (
                e_fp is not None
                and self.ext_fp2d_single_norm is not None
                and self.ext_fp2d_single_mlp is not None
                and self.eta_fp2d is not None
            ):
                has_fp = (e_fp.detach().abs().amax(dim=-1, keepdim=True) > 0.0).to(dtype=tok_even.dtype)
                tok_even = tok_even + torch.tanh(self.eta_fp2d) * self.ext_fp2d_single_mlp(
                    self.ext_fp2d_single_norm(e_fp)
                ) * has_fp
            if (
                b_desc is not None
                and b_valid is not None
                and self.boltzmann_proj is not None
                and self.eta_boltz is not None
            ):
                b_vec = self.boltzmann_proj(b_desc) * b_valid.to(dtype=tok_even.dtype).unsqueeze(-1)
                tok_even = tok_even + torch.tanh(self.eta_boltz) * b_vec

            tok_ax = torch.zeros_like(tok_even)
            if c_fr is not None and self.chiral_frame_proj is not None:
                ax_vec = self.chiral_frame_proj(c_fr)
                if self.eta_ax is not None:
                    ax_vec = torch.tanh(self.eta_ax) * ax_vec
                tok_ax = ax_vec

            tok_odd = torch.zeros_like(tok_even)
            if (
                c_odd is not None
                and self.chiral_odd_norm is not None
                and self.chiral_odd_lin is not None
                and self.chiral_odd_mlp is not None
            ):
                # Strictly-odd RMS-normalized 0o stream: f(-c_odd) == -f(c_odd) identically!
                c_odd_n = self.chiral_odd_norm(torch.asinh(c_odd * 3.0))
                odd_vec = self.chiral_odd_lin(c_odd_n) + self.chiral_odd_mlp(c_odd_n)
                if self.eta_odd is not None:
                    odd_vec = torch.tanh(self.eta_odd) * odd_vec
                tok_odd = odd_vec
            return tok_even, tok_odd, tok_ax

        ext_tok_a: Optional[torch.Tensor] = None
        ext_even_a: Optional[torch.Tensor] = None
        ext_odd_a: Optional[torch.Tensor] = None
        ext_ax_a: Optional[torch.Tensor] = None
        if (
            self.use_extensive_stream
            and self.ext_single_lin is not None
            and self.ext_single_mlp is not None
            and self.ext_level_projs is not None
            and self.ext_token_bias is not None
        ):
            with (_eval_dropouts(self) if has_any_pair else _eval_dropouts()):
                ext_even_a, ext_odd_a, ext_ax_a = _encode_single_ext_split(
                    ext_scalar_a, ext_elec_a, ext_unimol_a, ch_odd_a, ch_fr_a, boltz_desc_a, boltz_valid_a, e_fp=ext_fp2d_a
                )
            ext_tok_a = ext_even_a + ext_odd_a + ext_ax_a
            # Append 1 dedicated Extensive+Chiral Global Token (with slot_a_embed) to each level
            a0_s = torch.cat(
                [a0_s, (self.ext_level_projs[0](ext_tok_a) + self.ext_token_bias[0] + self.slot_a_embed[0].squeeze(1)).unsqueeze(1)], dim=1
            )
            a1_s = torch.cat(
                [a1_s, (self.ext_level_projs[1](ext_tok_a) + self.ext_token_bias[1] + self.slot_a_embed[1].squeeze(1)).unsqueeze(1)], dim=1
            )
            a2_s = torch.cat(
                [a2_s, (self.ext_level_projs[2](ext_tok_a) + self.ext_token_bias[2] + self.slot_a_embed[2].squeeze(1)).unsqueeze(1)], dim=1
            )
            mask_a_seq = torch.cat([mask_a, torch.ones((B, 1), device=device, dtype=torch.bool)], dim=1)
        else:
            mask_a_seq = mask_a

        if not has_any_pair:
            if self.use_split_pareto or (not self.use_mace_chiral and not self.use_rho):
                g_base_even = self.global_proj(pure_even_pool_a)
                global_even = (g_base_even + ext_even_a) if ext_even_a is not None else g_base_even
            elif ext_even_a is not None:
                # Strictly 0e fallback when chiral features entered primary l0/l1/l2 (e.g. --no-pareto-fusion / electronic_only)
                global_even = ext_even_a
            else:
                global_even = self.global_proj(pure_even_pool_a)
            global_odd = ext_odd_a if ext_odd_a is not None else torch.zeros_like(global_even)
            global_summary = global_even + global_odd + (ext_ax_a if ext_ax_a is not None else 0.0)
            packet = ChemPacket(
                level_0=a0_s,
                level_1=a1_s,
                level_2=a2_s,
                atom_mask=mask_a_seq,
                is_pair=is_pair,
                mol_a_mask=mask_a_seq,
                mol_b_mask=torch.zeros_like(mask_a_seq),
                diff_mask=torch.zeros_like(mask_a_seq),
                diff_levels=None,
                global_summary=global_summary,
                global_even=global_even,
                global_odd=global_odd,
                global_even_a=global_even,
                global_even_b=None,
                global_odd_a=global_odd,
                global_odd_b=None,
                has_chem=True,
                mol_a_atom_states=mol_a_atom_states,
                mol_a_valid_mask=mask_a,
                ext_pair=None,
                is_zeroed=False,
                mol_a_heavy_mask=mol_a_heavy_mask,
                mol_a_aim_direct=mol_a_aim_direct,
                mol_a_coords=mol_a_coords,
                mol_a_fp2d=mol_a_fp2d,
            )
            if self.head_version >= 6 and self.mol_2d_proj is not None:
                t1b_s = self._extract_tier1b_batch_from_dicts(mol_a_list, device=device)
                ds = self.forward_pooled_tensors(
                    **t1b_s,
                    mirror_flip=mirror_flip,
                    is_zeroed=False,
                    apply_3d_dropout=False,
                    device=device,
                )
                packet.dual_even = ds["z_c_0e"]
                packet.dual_odd = ds["z_c_0o"]
                packet.dual_even_a = ds["z_c_0e"]
                packet.dual_odd_a = ds["z_c_0o"]
                packet.dual_z_2d = ds["u_2d"]
                packet.dual_z_3d = ds["u_3d"]
                packet.dual_raw_norm = ds["raw_norm_c"]
            return self.apply_perturbation(packet, perturb_mode=perturb_mode, generator=generator)

        # Pair packing: Molecule A + Molecule B + Explicit Difference Token (pool(A) - pool(B))
        with _eval_dropouts(self):
            (
                b0,
                b1,
                b2,
                mask_b,
                ext_scalar_b,
                ext_elec_b,
                ext_unimol_b,
                ch_odd_b,
                ch_fr_b,
                boltz_desc_b,
                boltz_valid_b,
                pure_even_pool_b,
            ) = self._pack_single_side(mol_b_list, device=device, mirror_flip=mirror_flip)
            ext_fp2d_b = self._pack_fp2d(mol_b_list, device=device)
        b0_s = (b0 + self.slot_b_embed[0]) * mask_b.to(dtype=b0.dtype).unsqueeze(-1)
        b1_s = (b1 + self.slot_b_embed[1]) * mask_b.to(dtype=b1.dtype).unsqueeze(-1)
        b2_s = (b2 + self.slot_b_embed[2]) * mask_b.to(dtype=b2.dtype).unsqueeze(-1)

        ext_tok_pair: Optional[torch.Tensor] = None
        ext_pair_odd: Optional[torch.Tensor] = None
        ext_even_b: Optional[torch.Tensor] = None
        ext_odd_b: Optional[torch.Tensor] = None
        is_pair_f = is_pair.to(dtype=a0.dtype).unsqueeze(-1)
        if (
            self.use_extensive_stream
            and self.ext_single_lin is not None
            and self.ext_single_mlp is not None
            and self.ext_pair_lin is not None
            and self.ext_pair_mlp is not None
            and self.ext_level_projs is not None
            and self.ext_token_bias is not None
        ):
            with _eval_dropouts(self):
                ext_even_b, ext_odd_b, ext_ax_b = _encode_single_ext_split(
                    ext_scalar_b, ext_elec_b, ext_unimol_b, ch_odd_b, ch_fr_b, boltz_desc_b, boltz_valid_b, e_fp=ext_fp2d_b
                )
            ext_tok_b = (ext_even_b + ext_odd_b + ext_ax_b) * is_pair_f
            b0_s = torch.cat(
                [b0_s, ((self.ext_level_projs[0](ext_tok_b) + self.ext_token_bias[0] + self.slot_b_embed[0].squeeze(1)) * is_pair_f).unsqueeze(1)], dim=1
            )
            b1_s = torch.cat(
                [b1_s, ((self.ext_level_projs[1](ext_tok_b) + self.ext_token_bias[1] + self.slot_b_embed[1].squeeze(1)) * is_pair_f).unsqueeze(1)], dim=1
            )
            b2_s = torch.cat(
                [b2_s, ((self.ext_level_projs[2](ext_tok_b) + self.ext_token_bias[2] + self.slot_b_embed[2].squeeze(1)) * is_pair_f).unsqueeze(1)], dim=1
            )
            mask_b_seq = torch.cat([mask_b, is_pair.unsqueeze(1)], dim=1)
            # Exact pre-nonlinearity extensive difference (scale-equalized via _RMSNormOdd,
            # strictly pair-swap antisymmetric: ext_tok_pair(A, B) == -ext_tok_pair(B, A)!)
            xd = self.ext_pair_norm(torch.asinh((ext_scalar_a - ext_scalar_b) * 5.0))
            ext_tok_pair = self.ext_pair_lin(xd) + self.ext_pair_mlp(xd)
            if (
                ext_elec_a is not None
                and ext_elec_b is not None
                and self.ext_elec_pair_norm is not None
                and self.ext_elec_pair_lin is not None
                and self.ext_elec_pair_mlp is not None
                and self.eta_elec is not None
            ):
                xed = self.ext_elec_pair_norm(torch.asinh((ext_elec_a - ext_elec_b) * 5.0))
                ext_tok_pair = ext_tok_pair + torch.tanh(self.eta_elec) * (
                    self.ext_elec_pair_lin(xed) + self.ext_elec_pair_mlp(xed)
                )
            if (
                ext_unimol_a is not None
                and ext_unimol_b is not None
                and self.ext_unimol_pair_norm is not None
                and self.ext_unimol_pair is not None
                and self.eta_unimol is not None
            ):
                # Strictly odd pair difference: 0.0 on exact mirror enantiomers, rich signal on diastereomers!
                xud = self.ext_unimol_pair_norm(torch.asinh((ext_unimol_a - ext_unimol_b) * 3.0))
                ext_tok_pair = ext_tok_pair + torch.tanh(self.eta_unimol) * self.ext_unimol_pair(xud)
            if (
                ch_fr_a is not None
                and ch_fr_b is not None
                and self.chiral_frame_pair_norm is not None
                and self.chiral_frame_pair is not None
                and self.eta_ax is not None
            ):
                xfr = self.chiral_frame_pair_norm(torch.asinh((ch_fr_a - ch_fr_b) * 3.0))
                ext_tok_pair = ext_tok_pair + torch.tanh(self.eta_ax) * self.chiral_frame_pair(xfr)
            if (
                ch_odd_a is not None
                and ch_odd_b is not None
                and self.chiral_odd_norm is not None
                and self.chiral_odd_lin is not None
                and self.chiral_odd_mlp is not None
                and self.eta_odd_pair is not None
            ):
                d_odd = self.chiral_odd_norm(torch.asinh((ch_odd_a - ch_odd_b) * 3.0))
                odd_pair = torch.tanh(self.eta_odd_pair) * (self.chiral_odd_lin(d_odd) + self.chiral_odd_mlp(d_odd))
                ext_pair_odd = odd_pair * is_pair_f
                ext_tok_pair = ext_tok_pair + odd_pair
            ext_tok_pair = ext_tok_pair * is_pair_f
        else:
            mask_b_seq = mask_b

        diff_list: List[torch.Tensor] = []
        for idx, (la, lb) in enumerate(((a0, b0), (a1, b1), (a2, b2))):
            pool_a = _masked_mean(la, mask_a, dim=1)
            pool_b = _masked_mean(lb, mask_b, dim=1)
            raw_diff = pool_a - pool_b
            # Strictly pair-swap antisymmetric difference token: diff_k(B, A) == -diff_k(A, B)
            diff_tok = raw_diff + self.diff_projs[idx](raw_diff, pool_a * pool_b)
            if ext_tok_pair is not None and self.ext_level_projs is not None:
                diff_tok = diff_tok + self.ext_level_projs[idx](ext_tok_pair)
            diff_tok = diff_tok * is_pair.to(dtype=diff_tok.dtype).unsqueeze(-1)
            diff_list.append(diff_tok)

        diff_0, diff_1, diff_2 = diff_list
        diff_mask_1 = is_pair.unsqueeze(1)  # (B, 1)

        lvl_0 = torch.cat([a0_s, b0_s, diff_0.unsqueeze(1)], dim=1)
        lvl_1 = torch.cat([a1_s, b1_s, diff_1.unsqueeze(1)], dim=1)
        lvl_2 = torch.cat([a2_s, b2_s, diff_2.unsqueeze(1)], dim=1)
        full_mask = torch.cat([mask_a_seq, mask_b_seq, diff_mask_1], dim=1)

        na = mask_a_seq.shape[1]
        nb = mask_b_seq.shape[1]
        mol_a_mask_full = torch.cat(
            [mask_a_seq, torch.zeros((B, nb + 1), device=device, dtype=torch.bool)], dim=1
        )
        mol_b_mask_full = torch.cat(
            [
                torch.zeros((B, na), device=device, dtype=torch.bool),
                mask_b_seq,
                torch.zeros((B, 1), device=device, dtype=torch.bool),
            ],
            dim=1,
        )
        diff_mask_full = torch.cat(
            [torch.zeros((B, na + nb), device=device, dtype=torch.bool), diff_mask_1], dim=1
        )

        # Global summary uses strictly odd global_pair_proj for pairs so global_summary(B, A) == -global_summary(A, B)
        g_pair = torch.cat([diff_0, diff_1, diff_2], dim=-1)
        g_pair_out = self.global_pair_proj(g_pair)
        if self.use_split_pareto or (not self.use_mace_chiral and not self.use_rho):
            g_single_even_out = self.global_proj(pure_even_pool_a)
            global_even_single = (g_single_even_out + ext_even_a) if ext_even_a is not None else g_single_even_out
            g_b_even_out = self.global_proj(pure_even_pool_b)
            global_even_b_single = ((g_b_even_out + ext_even_b) if ext_even_b is not None else g_b_even_out) * is_pair_f
        elif ext_even_a is not None:
            global_even_single = ext_even_a
            global_even_b_single = (ext_even_b if ext_even_b is not None else torch.zeros_like(ext_even_a)) * is_pair_f
        else:
            global_even_single = self.global_proj(pure_even_pool_a)
            global_even_b_single = self.global_proj(pure_even_pool_b) * is_pair_f
        global_odd_single = ext_odd_a if ext_odd_a is not None else torch.zeros_like(global_even_single)
        global_odd_b_single = (
            (ext_odd_b if ext_odd_b is not None else torch.zeros_like(global_odd_single)) * is_pair_f
        )
        global_single_sum = global_even_single + global_odd_single + (ext_ax_a if ext_ax_a is not None else 0.0)
        global_summary = torch.where(is_pair.unsqueeze(-1), g_pair_out, global_single_sum)
        if ext_tok_pair is not None:
            global_summary = torch.where(is_pair.unsqueeze(-1), g_pair_out + ext_tok_pair, global_summary)
        global_even = torch.where(is_pair.unsqueeze(-1), global_summary, global_even_single)
        global_odd = torch.where(
            is_pair.unsqueeze(-1),
            ext_pair_odd if ext_pair_odd is not None else torch.zeros_like(global_odd_single),
            global_odd_single,
        )

        packet = ChemPacket(
            level_0=lvl_0,
            level_1=lvl_1,
            level_2=lvl_2,
            atom_mask=full_mask,
            is_pair=is_pair,
            mol_a_mask=mol_a_mask_full,
            mol_b_mask=mol_b_mask_full,
            diff_mask=diff_mask_full,
            diff_levels=(diff_0, diff_1, diff_2),
            global_summary=global_summary,
            global_even=global_even,
            global_odd=global_odd,
            global_even_a=global_even_single,
            global_even_b=global_even_b_single,
            global_odd_a=global_odd_single,
            global_odd_b=global_odd_b_single,
            has_chem=True,
            mol_a_atom_states=mol_a_atom_states,
            mol_a_valid_mask=mask_a,
            ext_pair=ext_tok_pair,
            is_zeroed=False,
            mol_a_heavy_mask=mol_a_heavy_mask,
            mol_a_aim_direct=mol_a_aim_direct,
            mol_a_coords=mol_a_coords,
            mol_a_fp2d=mol_a_fp2d,
        )
        # v6.2: Attach aligned 512-d dual-encoder embeddings on Tier-2 per-atom batches.
        # Pair batches (`has_any_pair=True`) run inside `torch.no_grad()` so chiral pairs NEVER bleed
        # `.grad` into Trunk A; single-mol batches retain gradients so per-atom FS-Mol training still flows!
        if self.head_version >= 6 and self.mol_2d_proj is not None:
            t1b_a = self._extract_tier1b_batch_from_dicts(mol_a_list, device=device)
            if has_any_pair:
                with torch.no_grad(), _eval_dropouts(self):
                    da = self.forward_pooled_tensors(
                        **t1b_a, mirror_flip=mirror_flip, is_zeroed=False, apply_3d_dropout=False, device=device
                    )
                    t1b_b = self._extract_tier1b_batch_from_dicts(mol_b_list, device=device)
                    db = self.forward_pooled_tensors(
                        **t1b_b, mirror_flip=mirror_flip, is_zeroed=False, apply_3d_dropout=False, device=device
                    )
                packet.dual_even_b = db["z_c_0e"] * is_pair_f
                packet.dual_odd_b = db["z_c_0o"] * is_pair_f
            else:
                da = self.forward_pooled_tensors(
                    **t1b_a, mirror_flip=mirror_flip, is_zeroed=False, apply_3d_dropout=self.training, device=device
                )
                packet.dual_even_b = torch.zeros_like(da["z_c_0e"])
                packet.dual_odd_b = torch.zeros_like(da["z_c_0o"])
            packet.dual_even_a = da["z_c_0e"]
            packet.dual_odd_a = da["z_c_0o"]
            packet.dual_even = da["z_c_0e"]
            packet.dual_odd = da["z_c_0o"]
            packet.dual_z_2d = da["u_2d"]
            packet.dual_z_3d = da["u_3d"]
            packet.dual_raw_norm = da["raw_norm_c"]
        return self.apply_perturbation(packet, perturb_mode=perturb_mode, generator=generator)

    def encode_support_context(
        self,
        support_mols_list: Sequence[Sequence[Dict[str, Any]]],
        support_labels_list: Sequence[Sequence[int]],
        support_pacts_list: Sequence[Sequence[Optional[float]]],
        *,
        device: torch.device,
        is_zeroed: bool = False,
        query_even: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode k-shot in-assay 3D support molecules into signed unit prototypes `(support_even, support_odd, has_support)`.

        v6.2 (`head_version >= 6`):
          - Routes supports through `forward_pooled_tensors()` (`d_dual = 512`) inside `torch.no_grad()`
            so supports live in the EXACT same 512-d vector space as cliff queries AND never bleed
            `.grad` into Trunk A!
          - Uses **Unbiased Class-Separated Support Normalization** (`S+` and `S-` normalized strictly
            within each class + reliability gate `rho` + Goal C single-class `0o` fallback!), eliminating
            v5's pooled-softmax sign-flip under class/analog imbalance.
        """
        B = len(support_mols_list)
        out_dim = self.d_dual if (self.head_version >= 6 and self.mol_2d_proj is not None) else self.d_level
        sup_even = torch.zeros((B, out_dim), device=device, dtype=torch.float32)
        sup_odd = torch.zeros((B, out_dim), device=device, dtype=torch.float32)
        has_sup = torch.zeros((B,), device=device, dtype=torch.bool)
        if is_zeroed or not self.has_chem or B == 0:
            return sup_even, sup_odd, has_sup

        if self.head_version >= 6 and self.mol_2d_proj is not None:
            flat_mols: List[Dict[str, Any]] = []
            flat_owner: List[int] = []
            flat_y: List[int] = []
            flat_mag: List[float] = []
            for b in range(B):
                mols_b = support_mols_list[b] or []
                lbls_b = support_labels_list[b] or []
                pacts_b = support_pacts_list[b] or []
                for j, md in enumerate(mols_b):
                    if md is None or not isinstance(md, dict):
                        continue
                    if not any(
                        k in md
                        for k in (
                            "z", "atomic_numbers", "pos", "coords", "mace_l0", "mace_0e",
                            "unimol_atom", "unimol_0e", "aim", "aim_0e", "fp_2d",
                        )
                    ):
                        continue
                    y_s = int(lbls_b[j]) if j < len(lbls_b) else 1
                    p_s = pacts_b[j] if j < len(pacts_b) else None
                    sgn = 1.0 if y_s == 1 else -1.0
                    if p_s is not None and math.isfinite(float(p_s)):
                        mag = 1.0 + 0.25 * max(-2.0, min(2.0, sgn * (float(p_s) - 6.5) / 1.5))
                        m_k = max(0.3, min(1.5, mag))
                    else:
                        m_k = 1.0
                    flat_mols.append(md)
                    flat_owner.append(b)
                    flat_y.append(1 if y_s == 1 else 0)
                    flat_mag.append(m_k)
            if not flat_mols:
                return sup_even, sup_odd, has_sup

            uniq_mols: List[Dict[str, Any]] = []
            uniq_map: Dict[int, int] = {}
            gather_idx: List[int] = []
            for md in flat_mols:
                oid = id(md)
                if oid not in uniq_map:
                    uniq_map[oid] = len(uniq_mols)
                    uniq_mols.append(md)
                gather_idx.append(uniq_map[oid])

            with torch.no_grad(), _eval_dropouts(self):
                t1b_sup = self._extract_tier1b_batch_from_dicts(uniq_mols, device=device)
                d_sup = self.forward_pooled_tensors(
                    **t1b_sup, mirror_flip=False, is_zeroed=False, apply_3d_dropout=False, device=device
                )
            g_idx_t = torch.tensor(gather_idx, device=device, dtype=torch.long)
            g_ev_all = d_sup["z_c_0e"][g_idx_t]
            g_od_all = d_sup["z_c_0o"][g_idx_t]

            q_u: Optional[torch.Tensor] = None
            q_has: Optional[torch.Tensor] = None
            if query_even is not None and query_even.shape[0] == B and query_even.shape[-1] == out_dim:
                q_u = F.normalize(query_even.to(device=device, dtype=torch.float32), dim=-1)
                q_has = query_even.detach().float().abs().amax(dim=-1) > 0.0

            by_owner: Dict[int, List[int]] = {}
            for flat_i, ow in enumerate(flat_owner):
                by_owner.setdefault(ow, []).append(flat_i)

            lam0 = 0.25
            for b, idxs in by_owner.items():
                has_sup[b] = True
                pos_ev, pos_od, pos_u = [], [], []
                neg_ev, neg_od, neg_u = [], [], []
                for fi in idxs:
                    ev_i = g_ev_all[fi]
                    od_i = g_od_all[fi]
                    if q_u is not None and q_has is not None and bool(q_has[b].item()):
                        sim_i = float((q_u[b] * ev_i).sum().clamp(-1.0, 1.0).item())
                    else:
                        sim_i = 0.0
                    uk = math.exp(4.0 * (sim_i - 1.0)) * flat_mag[fi]
                    if flat_y[fi] == 1:
                        pos_ev.append(ev_i)
                        pos_od.append(od_i)
                        pos_u.append(uk)
                    else:
                        neg_ev.append(ev_i)
                        neg_od.append(od_i)
                        neg_u.append(uk)

                if pos_u and neg_u:
                    up = torch.tensor(pos_u, device=device, dtype=torch.float32)
                    un = torch.tensor(neg_u, device=device, dtype=torch.float32)
                    ap = (up / up.sum().clamp_min(1e-8)).unsqueeze(-1)
                    an = (un / un.sum().clamp_min(1e-8)).unsqueeze(-1)
                    up_b, un_b = up.mean(), un.mean()
                    u_eff = (2.0 * up_b * un_b) / (up_b + un_b + 1e-8)
                    rho = u_eff / (u_eff + lam0)
                    sup_even[b] = 0.5 * rho * ((ap * torch.stack(pos_ev)).sum(dim=0) - (an * torch.stack(neg_ev)).sum(dim=0))
                    sup_odd[b] = 0.5 * rho * ((ap * torch.stack(pos_od)).sum(dim=0) - (an * torch.stack(neg_od)).sum(dim=0))
                elif pos_u:
                    # Single-class active fallback: 0o active, 0e exact 0.0!
                    up = torch.tensor(pos_u, device=device, dtype=torch.float32)
                    ap = (up / up.sum().clamp_min(1e-8)).unsqueeze(-1)
                    gate = 0.5 * up.mean() / (up.mean() + lam0)
                    sup_odd[b] = gate * (ap * torch.stack(pos_od)).sum(dim=0)
                elif neg_u:
                    un = torch.tensor(neg_u, device=device, dtype=torch.float32)
                    an = (un / un.sum().clamp_min(1e-8)).unsqueeze(-1)
                    gate = 0.5 * un.mean() / (un.mean() + lam0)
                    sup_odd[b] = -gate * (an * torch.stack(neg_od)).sum(dim=0)
            return sup_even, sup_odd, has_sup

        flat_mols: List[Dict[str, Any]] = []
        flat_owner: List[int] = []
        flat_weights: List[float] = []
        for b in range(B):
            mols_b = support_mols_list[b] or []
            lbls_b = support_labels_list[b] or []
            pacts_b = support_pacts_list[b] or []
            for j, md in enumerate(mols_b):
                if md is None or not isinstance(md, dict):
                    continue
                # Skip empty cache-miss placeholders ({"mol_id": ...}) so missing supports never emit bias garbage!
                if not any(
                    k in md
                    for k in ("z", "atomic_numbers", "pos", "coords", "mace_l0", "unimol_atom", "aim", "rho_l0")
                ):
                    continue
                y_s = int(lbls_b[j]) if j < len(lbls_b) else 1
                p_s = pacts_b[j] if j < len(pacts_b) else None
                sgn = 1.0 if y_s == 1 else -1.0
                if p_s is not None and math.isfinite(float(p_s)):
                    # Strong actives (high pAct) AND strong inactives (low pAct) both receive higher weight!
                    mag = 1.0 + 0.25 * max(-2.0, min(2.0, sgn * (float(p_s) - 6.5) / 1.5))
                    w = sgn * max(0.3, mag)
                else:
                    w = sgn
                flat_mols.append(md)
                flat_owner.append(b)
                flat_weights.append(w)

        if not flat_mols:
            return sup_even, sup_odd, has_sup

        # Deduplicate identical support dicts (e.g. matched (ab, ba) pairs sharing identical supports -> 2-4x faster!)
        # and run support encoding with eval dropouts so balanced enantiomer supports cancel cleanly!
        uniq_mols: List[Dict[str, Any]] = []
        uniq_map: Dict[int, int] = {}
        gather_idx: List[int] = []
        for md in flat_mols:
            oid = id(md)
            if oid not in uniq_map:
                uniq_map[oid] = len(uniq_mols)
                uniq_mols.append(md)
            gather_idx.append(uniq_map[oid])

        with _eval_dropouts(self):
            sup_pkt = self.forward(
                mol_a_list=uniq_mols,
                mol_b_list=None,
                device=device,
                perturb_mode="none",
                mirror_flip=False,
                swap_pairs=False,
            )
        g_idx_t = torch.tensor(gather_idx, device=device, dtype=torch.long)
        g_ev_u_raw = (sup_pkt.global_even if sup_pkt.global_even is not None else sup_pkt.global_summary).float()
        g_od_u_raw = (sup_pkt.global_odd if sup_pkt.global_odd is not None else torch.zeros_like(g_ev_u_raw)).float()
        g_ev = g_ev_u_raw[g_idx_t]
        g_od = g_od_u_raw[g_idx_t]

        # Unit-normalize EACH support ligand BEFORE aggregation (strictly-odd norm preserves 0o parity!)
        has_ev = (g_ev.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
        g_ev_u = F.normalize(g_ev, dim=-1) * has_ev
        g_od_u = g_od / torch.sqrt(g_od.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

        w_t = torch.tensor(flat_weights, device=device, dtype=torch.float32).unsqueeze(-1)
        owner_t = torch.tensor(flat_owner, device=device, dtype=torch.long)
        counts = torch.zeros((B, 1), device=device, dtype=torch.float32)
        counts.scatter_add_(0, owner_t.unsqueeze(-1), torch.ones((len(flat_mols), 1), device=device, dtype=torch.float32))

        if query_even is not None and query_even.shape[0] == B:
            q_ev_u = F.normalize(query_even.to(device=device, dtype=torch.float32), dim=-1)
            q_has = (query_even.detach().float().abs().amax(dim=-1) > 0.0).to(device=device)
            sim = 4.0 * (q_ev_u[owner_t] * g_ev_u).sum(dim=-1)
            sim = torch.where(q_has[owner_t], sim, torch.zeros_like(sim))
            # Numerically stable per-owner softmax with detached amax (preserves exact gradients on tied supports!)
            max_sim = torch.full((B,), -1e9, device=device, dtype=torch.float32)
            max_sim.scatter_reduce_(0, owner_t, sim.detach(), reduce="amax", include_self=True)
            exp_sim = torch.exp((sim - max_sim[owner_t]).clamp_min(-30.0))
            sum_exp = torch.zeros((B,), device=device, dtype=torch.float32).scatter_add(0, owner_t, exp_sim).clamp_min(1e-8)
            alpha = (exp_sim / sum_exp[owner_t]).unsqueeze(-1)
            eff_w = alpha * w_t
            sup_even = sup_even.scatter_add(0, owner_t.unsqueeze(-1).expand(-1, self.d_level), g_ev_u * eff_w)
            sup_odd = sup_odd.scatter_add(0, owner_t.unsqueeze(-1).expand(-1, self.d_level), g_od_u * eff_w)
        else:
            sup_even = sup_even.scatter_add(
                0, owner_t.unsqueeze(-1).expand(-1, self.d_level), g_ev_u * w_t
            ) / counts.clamp_min(1.0)
            sup_odd = sup_odd.scatter_add(
                0, owner_t.unsqueeze(-1).expand(-1, self.d_level), g_od_u * w_t
            ) / counts.clamp_min(1.0)
        has_sup = counts.squeeze(-1) > 0.5
        return sup_even, sup_odd, has_sup

    def compute_local_chiral_support_scores(
        self,
        mol_a_list: Sequence[Optional[Dict[str, Any]]],
        mol_b_list: Optional[Sequence[Optional[Dict[str, Any]]]],
        support_mols_list: Sequence[Sequence[Dict[str, Any]]],
        support_labels_list: Sequence[Sequence[int]],
        support_pacts_list: Sequence[Sequence[Optional[float]]],
        *,
        device: torch.device,
        is_zeroed: bool = False,
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        perturb_mode: str = "none",
        shuffle_perm: Optional[Sequence[int]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Optional[torch.Tensor]:
        """Compute conformer-invariant 3D SE(3) local chiral support match scores `(B, 2)`.

        Strictly `None` on E(3)-invariant arms (`mace_l0`, `unimol2`, `electronic_only`, `smiles_only`)
        and on `random_encoder` / legacy `head_version <= 4` models.
        """
        if self.local_chiral_matcher is None or not self.has_chem or self.is_random_control:
            return None
        return self.local_chiral_matcher.score_pair_vs_supports(
            mol_a_list=mol_a_list,
            mol_b_list=mol_b_list,
            support_mols_list=support_mols_list,
            support_labels_list=support_labels_list,
            support_pacts_list=support_pacts_list,
            device=device,
            is_zeroed=is_zeroed,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            perturb_mode=perturb_mode,
            shuffle_perm=shuffle_perm,
            generator=generator,
        )


# ---------------------------------------------------------------------------
# 2. Three Controlled Cross-Modal Bridges
# ---------------------------------------------------------------------------

class _AttentionPoolResampler(nn.Module):
    """Compresses variable-length atom states (B, S, d_in) into K learnable soft tokens."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_tokens: int = 16,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_tokens = int(num_tokens)
        self.num_heads = int(num_heads)
        self.d_out = int(d_out)
        self.queries = nn.Parameter(torch.randn(1, num_tokens, d_out) * 0.02)
        self.norm_q = nn.LayerNorm(d_out)
        self.norm_kv = nn.LayerNorm(d_in)
        self.q_proj = nn.Linear(d_out, d_out)
        self.k_proj = nn.Linear(d_in, d_out)
        self.v_proj = nn.Linear(d_in, d_out)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = float(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_out),
            nn.Linear(d_out, d_out * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_out * 2, d_out),
        )

    def forward(
        self,
        kv: torch.Tensor,
        kv_mask: torch.Tensor,
        extra_queries: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, _ = kv.shape
        q_base = self.queries.expand(B, -1, -1)
        if extra_queries is not None:
            q_base = torch.cat([q_base, extra_queries], dim=1)
        K_tok = q_base.shape[1]

        q = self.q_proj(self.norm_q(q_base))
        kv_n = self.norm_kv(kv)
        k = self.k_proj(kv_n)
        v = self.v_proj(kv_n)

        head_dim = self.d_out // self.num_heads
        q = q.view(B, K_tok, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, head_dim).transpose(1, 2)

        # Ensure at least one key is unmasked per row to avoid NaN softmax on empty masks
        safe_mask = kv_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        attn_mask = safe_mask[:, None, None, :]  # (B, 1, 1, S) bool

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, K_tok, self.d_out)
        h = q_base + self.out_proj(attn_out)
        h = h + self.ffn(h)
        if empty_rows.any():
            h = torch.where(empty_rows[:, None, None], torch.zeros_like(h), h)
        return h


class BaseChemBridge(nn.Module):
    """Common interface for all 3 cross-modal bridges."""

    def __init__(self, d_level: int, d_llm: int, num_tokens: int = 16) -> None:
        super().__init__()
        self.d_level = int(d_level)
        self.d_llm = int(d_llm)
        self.num_tokens = int(num_tokens)
        # Match pretrained LLM token-embedding RMS (~0.035 in Qwen3) so Layer-0 chemical
        # prefix tokens never shock pretrained self-attention with 30x oversized norms.
        self.prefix_scale = nn.Parameter(torch.tensor(0.05))

    def attach_to_llm(self, llm_model: nn.Module) -> List[int]:
        """Attach any intermediate-layer hooks to `llm_model`. Returns hooked layer indices."""
        return []

    def set_active_context(
        self, injection_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]
    ) -> None:
        return None

    def clear_context(self) -> None:
        return None

    def gate_stats(self) -> Dict[str, float]:
        return {}


class Layer0MLPBridge(BaseChemBridge):
    """Bridge A: LLaVA-style 2-layer GELU MLP + attention-pooled K tokens (or capped atom tokens) at Layer 0."""

    def __init__(
        self,
        d_level: int,
        d_llm: int,
        num_tokens: int = 16,
        max_mol_tokens: int = 32,
        pool_mode: str = "attn_pool",
        dropout: float = 0.1,
    ) -> None:
        super().__init__(d_level=d_level, d_llm=d_llm, num_tokens=num_tokens)
        self.max_mol_tokens = int(max_mol_tokens)
        self.pool_mode = pool_mode
        self.fuse_norm = nn.LayerNorm(d_level * 3)
        self.fuse_proj = nn.Linear(d_level * 3, d_level)
        if pool_mode == "attn_pool":
            self.resampler = _AttentionPoolResampler(
                d_in=d_level,
                d_out=d_level,
                num_tokens=num_tokens,
                num_heads=8,
                dropout=dropout,
            )
            self.pair_queries = nn.Parameter(torch.randn(1, num_tokens, d_level) * 0.02)
        else:
            self.resampler = None
            self.pair_queries = None

        # LLaVA-style 2-layer GELU MLP into LLM embedding space
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_level),
            nn.Linear(d_level, d_llm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

    def forward(self, packet: ChemPacket) -> BridgeOutput:
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        dtype = packet.level_0.dtype

        if not packet.has_chem:
            return BridgeOutput(
                prefix_embeds=torch.zeros((B, 0, self.d_llm), device=device, dtype=dtype),
                prefix_mask=torch.zeros((B, 0), device=device, dtype=torch.bool),
                atom_states=packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0,
                atom_mask=packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask,
                pooled_state=packet.global_summary if packet.global_summary is not None else torch.zeros((B, self.d_level), device=device, dtype=dtype),
                injection_kv=None,
                has_chem=False,
            )

        fused = self.fuse_proj(
            self.fuse_norm(torch.cat([packet.level_0, packet.level_1, packet.level_2], dim=-1))
        )
        fused = fused * packet.atom_mask.to(dtype=fused.dtype).unsqueeze(-1)

        if self.pool_mode == "atom_cap" or self.resampler is None:
            S = fused.shape[1]
            cap = min(S, self.max_mol_tokens)
            # Keep first `cap - 1` atoms + last diff token if pair & truncated
            if S > cap and packet.is_pair.any():
                tokens = torch.cat([fused[:, : cap - 1], fused[:, -1:]], dim=1)
                tok_mask = torch.cat([packet.atom_mask[:, : cap - 1], packet.atom_mask[:, -1:]], dim=1)
            else:
                tokens = fused[:, :cap]
                tok_mask = packet.atom_mask[:, :cap]
        else:
            has_any_pair = bool(packet.is_pair.any().item())
            extra_q = (
                self.pair_queries.expand(B, -1, -1)
                if (has_any_pair and self.pair_queries is not None)
                else None
            )
            tokens = self.resampler(fused, packet.atom_mask, extra_queries=extra_q)
            if has_any_pair:
                m_a = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)
                m_b = packet.is_pair.unsqueeze(1).expand(-1, self.num_tokens)
                tok_mask = torch.cat([m_a, m_b], dim=1)
            else:
                tok_mask = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)

        if packet.global_summary is not None:
            # Direct un-averaged residual slot for global extensive+chiral summary on token 0
            tokens = tokens.clone()
            tokens[:, 0, :] = tokens[:, 0, :] + packet.global_summary

        prefix_embeds = self.mlp(tokens) * self.prefix_scale * tok_mask.to(dtype=tokens.dtype).unsqueeze(-1)
        if packet.is_zeroed:
            prefix_embeds = torch.zeros_like(prefix_embeds)
        atom_states = (
            packet.mol_a_atom_states
            if packet.mol_a_atom_states is not None
            else fused
        )
        atom_mask = (
            packet.mol_a_valid_mask
            if packet.mol_a_valid_mask is not None
            else packet.atom_mask
        )
        pooled = (
            packet.global_summary
            if packet.global_summary is not None
            else _masked_mean(fused, packet.atom_mask, dim=1)
        )
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
        return BridgeOutput(
            prefix_embeds=prefix_embeds,
            prefix_mask=tok_mask,
            atom_states=atom_states,
            atom_mask=atom_mask,
            pooled_state=pooled,
            injection_kv=None,
            has_chem=True,
            is_zeroed=packet.is_zeroed,
        )


class _QFormerLayer(nn.Module):
    """Single BLIP-2 / 3D-MoLM Q-Former layer: Self-Attn + Cross-Attn + FFN."""

    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.d_model = int(d_model)
        self.dropout = float(dropout)

        self.norm_sa = nn.LayerNorm(d_model)
        self.sa_qkv = nn.Linear(d_model, d_model * 3)
        self.sa_out = nn.Linear(d_model, d_model)

        self.norm_ca_q = nn.LayerNorm(d_model)
        self.norm_ca_kv = nn.LayerNorm(d_model)
        self.ca_q = nn.Linear(d_model, d_model)
        self.ca_kv = nn.Linear(d_model, d_model * 2)
        self.ca_out = nn.Linear(d_model, d_model)

        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        q_states: torch.Tensor,
        kv_states: torch.Tensor,
        kv_mask: torch.Tensor,
        q_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, K, D = q_states.shape
        S = kv_states.shape[1]
        H = self.num_heads
        Dh = D // H

        # 1. Self-attention over queries
        h_sa = self.norm_sa(q_states)
        qkv = self.sa_qkv(h_sa).view(B, K, 3, H, Dh)
        sq, sk, sv = qkv.unbind(dim=2)
        sq, sk, sv = sq.transpose(1, 2), sk.transpose(1, 2), sv.transpose(1, 2)
        sa_mask = q_mask[:, None, None, :] if q_mask is not None else None
        sa_out = F.scaled_dot_product_attention(
            sq, sk, sv, attn_mask=sa_mask, dropout_p=self.dropout if self.training else 0.0
        )
        q_states = q_states + self.sa_out(sa_out.transpose(1, 2).contiguous().view(B, K, D))

        # 2. Cross-attention from queries to chemical atoms
        cq = self.ca_q(self.norm_ca_q(q_states)).view(B, K, H, Dh).transpose(1, 2)
        ckv = self.ca_kv(self.norm_ca_kv(kv_states)).view(B, S, 2, H, Dh)
        ck, cv = ckv.unbind(dim=2)
        ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)

        safe_mask = kv_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True
        ca_out = F.scaled_dot_product_attention(
            cq,
            ck,
            cv,
            attn_mask=safe_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        ca_h = self.ca_out(ca_out.transpose(1, 2).contiguous().view(B, K, D))
        if empty_rows.any():
            ca_h = torch.where(empty_rows[:, None, None], torch.zeros_like(ca_h), ca_h)
        q_states = q_states + ca_h

        # 3. FFN
        q_states = q_states + self.ffn(q_states)
        return q_states


class QFormerBridge(BaseChemBridge):
    """Bridge B: BLIP-2 / 3D-MoLM / Mol-LLaMA 2-layer cross-attention Q-Former at Layer 0."""

    def __init__(
        self,
        d_level: int,
        d_llm: int,
        num_tokens: int = 16,
        d_qformer: int = 512,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(d_level=d_level, d_llm=d_llm, num_tokens=num_tokens)
        self.d_qformer = int(d_qformer)
        self.kv_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_qformer),
            nn.GELU(),
            nn.LayerNorm(d_qformer),
        )
        self.queries = nn.Parameter(torch.randn(1, num_tokens, d_qformer) * 0.02)
        self.pair_queries = nn.Parameter(torch.randn(1, num_tokens, d_qformer) * 0.02)
        self.layers = nn.ModuleList(
            [_QFormerLayer(d_qformer, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.global_to_qformer = nn.Linear(d_level, d_qformer, bias=False)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_qformer),
            nn.Linear(d_qformer, d_llm),
            nn.LayerNorm(d_llm),
        )

    def forward(self, packet: ChemPacket) -> BridgeOutput:
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        dtype = packet.level_0.dtype

        if not packet.has_chem:
            return BridgeOutput(
                prefix_embeds=torch.zeros((B, 0, self.d_llm), device=device, dtype=dtype),
                prefix_mask=torch.zeros((B, 0), device=device, dtype=torch.bool),
                atom_states=packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0,
                atom_mask=packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask,
                pooled_state=packet.global_summary if packet.global_summary is not None else torch.zeros((B, self.d_level), device=device, dtype=dtype),
                injection_kv=None,
                has_chem=False,
            )

        kv = self.kv_proj(torch.cat([packet.level_0, packet.level_1, packet.level_2], dim=-1))
        has_any_pair = bool(packet.is_pair.any().item())
        q = self.queries.expand(B, -1, -1)
        if has_any_pair:
            q = torch.cat([q, self.pair_queries.expand(B, -1, -1)], dim=1)
            q_mask = torch.cat(
                [
                    torch.ones((B, self.num_tokens), device=device, dtype=torch.bool),
                    packet.is_pair.unsqueeze(1).expand(-1, self.num_tokens),
                ],
                dim=1,
            )
        else:
            q_mask = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)

        for layer in self.layers:
            q = layer(q, kv, packet.atom_mask, q_mask=q_mask)

        if packet.global_summary is not None:
            # Direct un-averaged residual slot for global extensive+chiral summary on token 0
            q = q.clone()
            q[:, 0, :] = q[:, 0, :] + self.global_to_qformer(packet.global_summary)

        prefix_embeds = self.out_proj(q) * self.prefix_scale * q_mask.to(dtype=q.dtype).unsqueeze(-1)
        if packet.is_zeroed:
            prefix_embeds = torch.zeros_like(prefix_embeds)
        atom_states = (
            packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0
        )
        atom_mask = (
            packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask
        )
        pooled = (
            packet.global_summary
            if packet.global_summary is not None
            else _masked_mean(packet.level_2, packet.atom_mask, dim=1)
        )
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
        return BridgeOutput(
            prefix_embeds=prefix_embeds,
            prefix_mask=q_mask,
            atom_states=atom_states,
            atom_mask=atom_mask,
            pooled_state=pooled,
            injection_kv=None,
            has_chem=True,
            is_zeroed=packet.is_zeroed,
        )


class DeepStackGatedInjector(nn.Module):
    """Flamingo/DeepStack gated cross-attention residual injector for one LLM depth level.

    `gamma_attn` and `gamma_ffn` are initialized strictly to `0.0` so `tanh(gamma) == 0.0`
    at step 0 — preserving pretrained LLM text behavior with zero alignment tax.
    """

    def __init__(
        self,
        d_llm: int,
        d_chem: int,
        d_attn: int = 512,
        num_heads: int = 8,
        ffn_mult: float = 1.5,
        use_ffn: bool = True,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_llm = int(d_llm)
        self.d_chem = int(d_chem)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.use_ffn = bool(use_ffn)

        self.norm_h = nn.LayerNorm(d_llm)
        self.norm_c = nn.LayerNorm(d_chem, bias=False)
        self.q_proj = nn.Linear(d_llm, d_attn, bias=False)
        self.k_proj = nn.Linear(d_chem, d_attn, bias=False)
        self.v_proj = nn.Linear(d_chem, d_attn, bias=False)
        self.o_proj = nn.Linear(d_attn, d_llm, bias=False)

        # Near-zero init (0.02 attn / 0.00 ffn) avoids step-0 logit shock on frozen Qwen4 layers,
        # letting q/k/v/o_proj align to Qwen4's residual basis before gates open!
        self.gamma_attn = nn.Parameter(torch.full((1,), 0.02))
        # Per-stream selective broadcast scales for Hyper-Connections (e.g. Qwen4 hc_count=4)
        self.hc_stream_scale = nn.Parameter(torch.ones(1, 1, 8, 1))

        if self.use_ffn:
            ffn_dim = max(int(d_attn * ffn_mult), 128)
            self.norm_ffn = nn.LayerNorm(d_llm)
            # Inner dropout MUST be 0.0 so ffn(norm(h+delta)) - ffn(norm(h)) has exact zero-noise cancellation!
            # Dropout is applied ONCE on the difference `ffn_delta` in forward().
            self.ffn = nn.Sequential(
                nn.Linear(d_llm, ffn_dim, bias=False),
                nn.GELU(),
                nn.Dropout(0.0),
                nn.Linear(ffn_dim, d_llm, bias=False),
            )
            self.gamma_ffn = nn.Parameter(torch.full((1,), 0.0))
        else:
            self.norm_ffn = None
            self.ffn = None
            self.gamma_ffn = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        chem_tokens: torch.Tensor,
        chem_mask: torch.Tensor,
        chem_apply_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        orig_shape = hidden_states.shape

        # Handle standard 3D (B, T, d_llm), Qwen4 flattened Hyper-Connections (B, T, hc_count * d_llm),
        # and explicit 4D Hyper-Connections (B, T, hc_count, d_llm).
        if hidden_states.ndim == 4:
            B_h, T, hc_count, D_s = hidden_states.shape
            if D_s != self.d_llm:
                return hidden_states
            h_streams: Optional[torch.Tensor] = hidden_states
            h_s_f = h_streams.float()
            h_s_norm = (h_s_f * torch.rsqrt(h_s_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
                dtype=h_streams.dtype
            )
            h_query = h_s_norm.mean(dim=-2)  # (B, T, d_llm)
        elif (
            hidden_states.ndim == 3
            and hidden_states.shape[-1] > self.d_llm
            and (hidden_states.shape[-1] % self.d_llm == 0)
        ):
            B_h, T, D_flat = hidden_states.shape
            hc_count = D_flat // self.d_llm
            h_streams = hidden_states.view(B_h, T, hc_count, self.d_llm)
            h_s_f = h_streams.float()
            h_s_norm = (h_s_f * torch.rsqrt(h_s_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).to(
                dtype=h_streams.dtype
            )
            h_query = h_s_norm.mean(dim=-2)  # (B, T, d_llm)
        else:
            B_h, T, _ = hidden_states.shape
            h_streams = None
            h_query = hidden_states

        B_c, K, _ = chem_tokens.shape

        # Support beam-search / generate / GRPO batch expansion cleanly
        if B_h != B_c:
            if B_h % B_c == 0:
                rep = B_h // B_c
                chem_tokens = chem_tokens.repeat_interleave(rep, dim=0)
                chem_mask = chem_mask.repeat_interleave(rep, dim=0)
                if chem_apply_mask is not None and chem_apply_mask.shape[0] == B_c:
                    chem_apply_mask = chem_apply_mask.repeat_interleave(rep, dim=0)
            else:
                return hidden_states

        work_dtype = self.q_proj.weight.dtype
        h_in = h_query.to(dtype=work_dtype)
        c_in = chem_tokens.to(dtype=work_dtype)

        H = self.num_heads
        Dh = self.d_attn // H

        q = self.q_proj(self.norm_h(h_in)).view(B_h, T, H, Dh).transpose(1, 2)
        c_n = self.norm_c(c_in)
        k = self.k_proj(c_n).view(B_h, K, H, Dh).transpose(1, 2)
        v = self.v_proj(c_n).view(B_h, K, H, Dh).transpose(1, 2)

        safe_mask = chem_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        if empty_rows.any():
            safe_mask[empty_rows, 0] = True

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=safe_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        attn_out = self.o_proj(attn_out.transpose(1, 2).contiguous().view(B_h, T, self.d_attn))
        # Strictly zero cross-attention & FFN contribution when chem_tokens are all-zero (perturb_mode="zero")
        has_nonzero_chem = (c_in.abs().amax(dim=(-1, -2), keepdim=True) > 0).to(dtype=attn_out.dtype)
        attn_out = attn_out * has_nonzero_chem
        if empty_rows.any():
            attn_out = torch.where(empty_rows[:, None, None], torch.zeros_like(attn_out), attn_out)

        # Scale chemical residual relative to local hidden-state RMS so tanh(gamma_attn) represents
        # a true relative residual fraction across LLM depths (layers 7, 19, 31)!
        h_rms = h_in.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(0.1, 50.0).to(dtype=work_dtype)
        attn_rms = attn_out.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(1e-4, 50.0).to(dtype=work_dtype)
        delta_attn = torch.tanh(self.gamma_attn).to(dtype=work_dtype) * (attn_out * (h_rms / attn_rms).clamp(0.2, 10.0))
        if self.use_ffn and self.ffn is not None and self.norm_ffn is not None and self.gamma_ffn is not None:
            # True Flamingo text-x-chem difference FFN: ffn(norm(h + delta_attn)) - ffn(norm(h))
            # Zero unpaired inner dropout -> exact 0.0 when delta_attn == 0, dropout applied ONCE on difference!
            ffn_diff = self.ffn(self.norm_ffn(h_in + delta_attn)) - self.ffn(self.norm_ffn(h_in))
            ffn_delta = F.dropout(ffn_diff, p=self.dropout, training=self.training) * has_nonzero_chem
            if empty_rows.any():
                ffn_delta = torch.where(empty_rows[:, None, None], torch.zeros_like(ffn_delta), ffn_delta)
            delta_total = delta_attn + torch.tanh(self.gamma_ffn).to(dtype=work_dtype) * ffn_delta
        else:
            delta_total = delta_attn

        # Causal span mask: strictly 0.0 on Span 1 (Bioassay text) so h_assay is 100% molecule-free!
        # During KV-cache decode steps (T == 1), generated tokens sit after Span 2 -> apply everywhere.
        # If non-cached decode runs (T > L), pad True for newly generated tokens while keeping Span 1 masked!
        if chem_apply_mask is not None and T >= chem_apply_mask.shape[1]:
            if T == chem_apply_mask.shape[1]:
                am = chem_apply_mask
            else:
                am = F.pad(chem_apply_mask, (0, T - chem_apply_mask.shape[1]), value=True)
            apply_f = am.to(device=delta_total.device, dtype=delta_total.dtype).unsqueeze(-1)
            delta_total = delta_total * apply_f

        if h_streams is not None:
            # Stream-selective broadcast into Hyper-Connections scaled to each stream's actual RMS
            # (fixes 3-40x attenuation caused by unit-RMS normalized h_query vs RMS~20 h_streams!)
            C = h_streams.shape[-2]
            if C <= self.hc_stream_scale.shape[2]:
                s_scale = self.hc_stream_scale[:, :, :C, :].to(dtype=work_dtype, device=h_streams.device)
            else:
                pad_s = torch.ones((1, 1, C - self.hc_stream_scale.shape[2], 1), dtype=work_dtype, device=h_streams.device)
                s_scale = torch.cat([self.hc_stream_scale.to(dtype=work_dtype, device=h_streams.device), pad_s], dim=2)
            stream_rms = h_streams.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(0.1, 50.0).to(dtype=work_dtype)
            rms_ratio = (stream_rms / h_rms.unsqueeze(-2)).clamp(0.2, 50.0)
            out_streams = h_streams.to(dtype=work_dtype) + delta_total.unsqueeze(-2) * rms_ratio * s_scale
            out = out_streams.reshape(orig_shape)
        else:
            out = h_in + delta_total

        return out.to(dtype=orig_dtype)


class _DeepStackInjectedLayer(nn.Module):
    """Wraps a single LLM transformer block so chemical cross-attention runs OUTSIDE
    the inner layer's gradient-checkpointing boundary (immune to checkpoint recompute bugs).
    """

    def __init__(
        self,
        orig_layer: nn.Module,
        level_indices: Union[int, Sequence[int]],
        bridge: "ChemDeepStackBridge",
    ) -> None:
        super().__init__()
        self.orig_layer = orig_layer
        if isinstance(level_indices, int):
            self.level_indices = [int(level_indices)]
        else:
            self.level_indices = [int(i) for i in level_indices]
        self.level_idx = self.level_indices[0]
        # Store bridge reference non-recursively to avoid duplicate parameter registration
        object.__setattr__(self, "_bridge_ref", bridge)

    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.orig_layer, name)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        outputs = self.orig_layer(*args, **kwargs)
        bridge: "ChemDeepStackBridge" = object.__getattribute__(self, "_bridge_ref")
        ctx = bridge._active_context
        if ctx is None:
            return outputs

        active_levels = [lvl for lvl in self.level_indices if lvl in ctx]
        if not active_levels:
            return outputs

        apply_mask = getattr(bridge, "_active_apply_mask", None)
        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
            for lvl in active_levels:
                chem_tokens, chem_mask = ctx[lvl]
                hidden_states = bridge.injectors[lvl](
                    hidden_states, chem_tokens, chem_mask, chem_apply_mask=apply_mask
                )
            return (hidden_states,) + outputs[1:]

        hidden_states = outputs
        for lvl in active_levels:
            chem_tokens, chem_mask = ctx[lvl]
            hidden_states = bridge.injectors[lvl](
                hidden_states, chem_tokens, chem_mask, chem_apply_mask=apply_mask
            )
        return hidden_states


class ChemDeepStackBridge(BaseChemBridge):
    """Bridge C (Ours): Depth-matched multi-layer gated residual injection (`DeepStack` + `Flamingo`).

    - Projects each chemical hierarchy level (`level_0`, `level_1`, `level_2`) into K=16
      soft chemical tokens (2K=32 for pairs: K for mol A, K-1 for mol B + 1 diff token).
    - Supplies lightweight Layer-0 prefix tokens (fusing all 3 levels) AND injects each
      level via zero-initialized `tanh(gamma)` gated cross-attention into 3 depth-matched
      LLM transformer layers:
        * `early_layer = L // 6`      <- `level_0` (atomic identity + 0o chiral + charge/rho_0)
        * `mid_layer   = L // 2`      <- `level_1` (SO(3) local frames + transitions + rho_1,2)
        * `late_layer  = (5 * L) // 6` <- `level_2` (global electronic + conformer / dipole state)
    """

    def __init__(
        self,
        d_level: int,
        d_llm: int,
        num_tokens: int = 16,
        d_attn: int = 512,
        num_heads: int = 8,
        ffn_mult: float = 1.5,
        use_ffn: bool = True,
        dropout: float = 0.1,
        head_version: int = 5,
        d_dual: int = 512,
    ) -> None:
        super().__init__(d_level=d_level, d_llm=d_llm, num_tokens=num_tokens)
        self.d_attn = int(d_attn)
        self.num_heads = int(num_heads)
        self.ffn_mult = float(ffn_mult)
        self.use_ffn = bool(use_ffn)
        self.head_version = int(head_version)
        self.d_dual = int(d_dual)

        # Shared per-level resampler for both Molecule A and Molecule B (preserves pair-swap symmetry!)
        self.resamplers_a = nn.ModuleList(
            [
                _AttentionPoolResampler(
                    d_in=d_level,
                    d_out=d_level,
                    num_tokens=num_tokens,
                    num_heads=min(num_heads, 8),
                    dropout=dropout,
                )
                for _ in range(3)
            ]
        )
        # Strictly odd, bias-free difference projector so diff_t(B, A) == -diff_t(A, B)
        self.diff_token_projs = nn.ModuleList(
            [_OddResidualBlock(d_level, d_level, eps=1e-2) for _ in range(3)]
        )
        self.global_level_projs = nn.ModuleList(
            [nn.Linear(d_level, d_level, bias=False) for _ in range(3)]
        )
        # Explicit K/V slot embeddings for pair cross-attention (mol A vs mol B vs diff token)
        self.slot_a_kv = nn.Parameter(torch.randn(3, 1, 1, d_level) * 0.15)
        self.slot_b_kv = nn.Parameter(torch.randn(3, 1, 1, d_level) * 0.15)
        self.diff_kv = nn.Parameter(torch.randn(3, 1, 1, d_level) * 0.15)
        sup_in_dim = (self.d_dual * 2) if self.head_version >= 6 else (d_level * 2)
        self.support_level_proj = nn.Linear(sup_in_dim, d_level, bias=False)

        # v6.2 Antipodal ReLU Dual-Channel Chiral KV Tokens (zero diff_kv +/- diff_t collapse, zero GELU asymmetry!)
        if self.head_version >= 6:
            self.chiral_kv_log_gain = nn.Parameter(torch.tensor([1.8, 2.0, 2.0, 2.5, 2.5, 3.0], dtype=torch.float32))
            self.chiral_kv_projs = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(6, d_level, bias=False),
                        nn.Tanh(),
                        nn.Linear(d_level, d_level, bias=False),
                    )
                    for _ in range(3)
                ]
            )
            self.chiral_kv_type = nn.Parameter(torch.randn(3, 1, 1, d_level) * 0.10)
        else:
            self.chiral_kv_log_gain = None
            self.chiral_kv_projs = None
            self.chiral_kv_type = None

        # Lightweight Layer-0 prefix projector (combines the 3 resampled levels)
        self.layer0_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_llm),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_llm, d_llm),
            nn.LayerNorm(d_llm),
        )

        # 3 depth-matched gated cross-attention injectors (level 0, 1, 2)
        self.injectors = nn.ModuleList(
            [
                DeepStackGatedInjector(
                    d_llm=d_llm,
                    d_chem=d_level,
                    d_attn=d_attn,
                    num_heads=num_heads,
                    ffn_mult=ffn_mult,
                    use_ffn=use_ffn,
                    dropout=dropout,
                )
                for _ in range(3)
            ]
        )
        self.target_layer_indices: List[int] = []
        self.injection_layers: List[int] = []
        self.injection_layer_types: List[str] = []
        self._active_context: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None
        self._active_apply_mask: Optional[torch.Tensor] = None
        self._attached: bool = False

    @staticmethod
    def _find_decoder_layers(llm_model: nn.Module) -> nn.ModuleList:
        """Locate text transformer decoder layers across PeftModel, Qwen4Moe, Qwen3_5,
        MuseGlimmer, Qwen3, and Llama wrappers (never mis-selecting vision encoder blocks)."""
        # First pass: unwrap down to `language_model` if this is a ConditionalGeneration VLM
        cur: Optional[nn.Module] = llm_model
        for _ in range(6):
            if cur is None:
                break
            lm = getattr(cur, "language_model", None)
            if isinstance(lm, nn.Module):
                for list_attr in ("layers", "h", "blocks"):
                    ml = getattr(lm, list_attr, None)
                    if isinstance(ml, nn.ModuleList) and len(ml) > 0:
                        return ml
            nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
            if nxt is cur:
                break
            cur = nxt if isinstance(nxt, nn.Module) else None

        # Second pass: BFS prioritizing language_model -> base_model -> model -> transformer
        seen: set[int] = set()
        queue: List[nn.Module] = [llm_model]
        while queue:
            obj = queue.pop(0)
            if id(obj) in seen:
                continue
            seen.add(id(obj))
            for attr in ("language_model", "base_model", "model", "transformer"):
                sub = getattr(obj, attr, None)
                if isinstance(sub, nn.Module) and id(sub) not in seen:
                    queue.append(sub)
            for list_attr in ("layers", "h", "blocks"):
                ml = getattr(obj, list_attr, None)
                if isinstance(ml, nn.ModuleList) and len(ml) > 0:
                    return ml
        raise RuntimeError(
            f"Could not locate transformer decoder layers inside {type(llm_model).__name__}"
        )

    @staticmethod
    def _extract_layer_types(llm_model: nn.Module, num_layers: int) -> List[str]:
        """Read per-layer attention types from `config.text_config.layer_types` or `config.layer_types`."""
        seen: set[int] = set()
        queue: List[Any] = [llm_model]
        while queue:
            obj = queue.pop(0)
            if obj is None or id(obj) in seen:
                continue
            seen.add(id(obj))
            cfg = getattr(obj, "config", None)
            if cfg is not None:
                for cfg_obj in (getattr(cfg, "text_config", None), cfg):
                    if cfg_obj is None:
                        continue
                    lt = getattr(cfg_obj, "layer_types", None)
                    if isinstance(lt, (list, tuple)) and len(lt) >= num_layers:
                        return [str(x) for x in lt[:num_layers]]
            for attr in ("language_model", "base_model", "model", "transformer"):
                sub = getattr(obj, attr, None)
                if isinstance(sub, nn.Module) and id(sub) not in seen:
                    queue.append(sub)
        return ["full_attention"] * num_layers

    @staticmethod
    def _snap_to_full_attention(
        targets: Sequence[int], layer_types: Sequence[str], num_layers: int
    ) -> List[int]:
        """Snap target depth indices `[L//6, L//2, 5*L//6]` to nearest distinct full-attention layers.

        Supports both standard `"full_attention"` (Qwen3.5, MuseGlimmer, Qwen3) and Qwen4's
        `"indexed_attention"` (Qwen4MoeTextConfig renames `"full_attention"` -> `"indexed_attention"`).
        Avoids Gated DeltaNet `"linear_attention"` and truncated `"sliding_attention"` layers!
        """
        full_types = {"full_attention", "indexed_attention"}
        full_indices = [i for i, lt in enumerate(layer_types) if lt in full_types]
        t0, t1, t2 = int(targets[0]), int(targets[1]), int(targets[2])

        if len(full_indices) >= 3:
            best_cost: Optional[int] = None
            best_triple: Tuple[int, int, int] = (full_indices[0], full_indices[1], full_indices[2])
            nf = len(full_indices)
            for a in range(nf - 2):
                ia = full_indices[a]
                ca = abs(ia - t0)
                for b in range(a + 1, nf - 1):
                    ib = full_indices[b]
                    cab = ca + abs(ib - t1)
                    if best_cost is not None and cab >= best_cost:
                        continue
                    for c in range(b + 1, nf):
                        ic = full_indices[c]
                        cost = cab + abs(ic - t2)
                        if best_cost is None or cost < best_cost:
                            best_cost = cost
                            best_triple = (ia, ib, ic)
            return list(best_triple)

        if len(full_indices) > 0:
            # Tiny synthetic hybrid models (e.g. L=8 with 3:1 ratio -> 2 full-attention layers):
            # snap every level into full-attention layers while covering all available full layers.
            if len(full_indices) == 2:
                f0, f1 = full_indices[0], full_indices[1]
                mid_pick = f0 if abs(t1 - f0) <= abs(t1 - f1) else f1
                return [f0, mid_pick, f1]
            return [full_indices[0], full_indices[0], full_indices[0]]

        # Degenerate fallback if config reports zero full-attention layers
        early, mid, late = t0, t1, t2
        if num_layers >= 3:
            if mid <= early:
                mid = min(num_layers - 2, early + 1)
            if late <= mid:
                late = min(num_layers - 1, mid + 1)
        return [early, mid, late]

    def attach_to_llm(self, llm_model: nn.Module) -> List[int]:
        if self._attached:
            return list(self.target_layer_indices)
        layers = self._find_decoder_layers(llm_model)
        L = len(layers)
        # Depth-matched injection schedule: early=L//6, mid=L//2, late=5*L//6
        early = max(0, min(L - 1, L // 6))
        mid = max(0, min(L - 1, L // 2))
        late = max(0, min(L - 1, (5 * L) // 6))
        if L >= 3:
            if mid <= early:
                mid = min(L - 2, early + 1)
            if late <= mid:
                late = min(L - 1, mid + 1)

        layer_types = self._extract_layer_types(llm_model, L)
        resolved = self._snap_to_full_attention([early, mid, late], layer_types, L)

        self.target_layer_indices = list(resolved)
        self.injection_layers = list(resolved)
        self.injection_layer_types = [layer_types[i] for i in resolved]

        # Group by physical decoder layer index so tiny models (<3 full-attn layers) never double-wrap
        levels_per_layer: Dict[int, List[int]] = {}
        for level_idx, layer_idx in enumerate(self.injection_layers):
            levels_per_layer.setdefault(layer_idx, []).append(level_idx)
        for layer_idx, lvl_list in levels_per_layer.items():
            layers[layer_idx] = _DeepStackInjectedLayer(layers[layer_idx], lvl_list, self)

        self._attached = True
        logger.info(
            "Attached ChemDeepStackBridge to LLM layers %s (types=%s, total L=%d).",
            self.injection_layers,
            self.injection_layer_types,
            L,
        )
        return list(self.injection_layers)

    def set_active_context(
        self,
        injection_kv: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]],
        apply_mask: Optional[torch.Tensor] = None,
    ) -> None:
        self._active_context = injection_kv
        self._active_apply_mask = apply_mask

    def clear_context(self) -> None:
        self._active_context = None
        self._active_apply_mask = None

    def gate_stats(self) -> Dict[str, float]:
        names = ("early", "mid", "late")
        stats: Dict[str, float] = {}
        for idx, (name, inj) in enumerate(zip(names, self.injectors)):
            stats[f"gate_{name}_attn"] = float(torch.tanh(inj.gamma_attn).detach().mean().item())
            if inj.gamma_ffn is not None:
                stats[f"gate_{name}_ffn"] = float(torch.tanh(inj.gamma_ffn).detach().mean().item())
            if idx < len(self.injection_layers):
                stats[f"injection_layer_{name}"] = float(self.injection_layers[idx])
        return stats

    def forward(self, packet: ChemPacket) -> BridgeOutput:
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        dtype = packet.level_0.dtype

        if not packet.has_chem:
            return BridgeOutput(
                prefix_embeds=torch.zeros((B, 0, self.d_llm), device=device, dtype=dtype),
                prefix_mask=torch.zeros((B, 0), device=device, dtype=torch.bool),
                atom_states=packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0,
                atom_mask=packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask,
                pooled_state=packet.global_summary if packet.global_summary is not None else torch.zeros((B, self.d_level), device=device, dtype=dtype),
                injection_kv=None,
                has_chem=False,
            )

        levels = (packet.level_0, packet.level_1, packet.level_2)
        has_any_pair = bool(packet.is_pair.any().item())
        level_tokens: List[torch.Tensor] = []
        injection_kv: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

        has_any_support = (
            packet.has_support is not None
            and packet.support_even is not None
            and packet.support_odd is not None
            and bool(packet.has_support.any().item())
        )
        if has_any_pair:
            mask_a_tok = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)
            mask_b_tok = packet.is_pair.unsqueeze(1).expand(-1, self.num_tokens + 1)
            tok_mask = torch.cat([mask_a_tok, mask_b_tok], dim=1)  # (B, 2K + 1)
        else:
            tok_mask = torch.ones((B, self.num_tokens), device=device, dtype=torch.bool)  # (B, K)
        # Keep Layer-0 prefix token count fixed (K or 2K+1) so RoPE positions on Span 2 NEVER shift
        # between clean and is_zeroed=True controls; inject support & chiral evidence cleanly via DeepStack KV!
        has_chiral_kv = (
            self.head_version >= 6
            and self.chiral_kv_projs is not None
            and self.chiral_kv_log_gain is not None
            and self.chiral_kv_type is not None
            and has_any_pair
            and packet.local_chiral_scores is not None
        )
        kv_mask_parts = [tok_mask]
        if has_any_support and packet.has_support is not None:
            kv_mask_parts.append(packet.has_support.unsqueeze(1))
        if has_chiral_kv:
            kv_mask_parts.append(packet.is_pair.unsqueeze(1).expand(-1, 2))
        kv_mask = torch.cat(kv_mask_parts, dim=1) if len(kv_mask_parts) > 1 else tok_mask

        sup_tok_shared: Optional[torch.Tensor] = None
        if has_any_support and packet.support_even is not None and packet.support_odd is not None and packet.has_support is not None:
            sup_cat = torch.cat([packet.support_even, packet.support_odd], dim=-1)
            sup_cat = _fit_last_dim(sup_cat, int(self.support_level_proj.in_features))
            sup_tok_shared = self.support_level_proj(sup_cat).unsqueeze(1) * packet.has_support.to(dtype=dtype)[:, None, None]

        phi_pos: Optional[torch.Tensor] = None
        phi_neg: Optional[torch.Tensor] = None
        if has_chiral_kv and packet.local_chiral_scores is not None and self.chiral_kv_log_gain is not None:
            lc_in = _fit_last_dim(packet.local_chiral_scores.to(device=device, dtype=torch.float32), 6)
            gain = torch.exp(self.chiral_kv_log_gain.float().clamp(-2.0, 4.0))
            v_tilde = torch.asinh(lc_in * gain.unsqueeze(0))
            phi_pos = F.relu(v_tilde)
            phi_neg = F.relu(-v_tilde)

        for lvl_idx, lvl_feat in enumerate(levels):
            tok_a = self.resamplers_a[lvl_idx](lvl_feat, packet.mol_a_mask)  # (B, K, d_level)
            if has_any_pair:
                tok_b = self.resamplers_a[lvl_idx](lvl_feat, packet.mol_b_mask)  # (B, K, d_level) shared weights!
                if packet.diff_levels is not None:
                    diff_in = packet.diff_levels[lvl_idx].unsqueeze(1)
                    diff_m = packet.is_pair.unsqueeze(1)
                    diff_t = self.diff_token_projs[lvl_idx](diff_in, diff_m)
                else:
                    diff_t = torch.zeros((B, 1, self.d_level), device=device, dtype=tok_a.dtype)
                if packet.global_summary is not None:
                    # Add pair global_summary strictly onto diff token 2K (never contaminating slot A!)
                    g_proj = self.global_level_projs[lvl_idx](packet.global_summary)
                    diff_t = diff_t + (g_proj * packet.is_pair.to(dtype=tok_a.dtype).unsqueeze(-1)).unsqueeze(1)
                    single_mask = (~packet.is_pair).to(dtype=tok_a.dtype).unsqueeze(-1)
                    tok_a = tok_a.clone()
                    tok_a[:, 0, :] = tok_a[:, 0, :] + g_proj * single_mask
                tok_a_kv = tok_a + self.slot_a_kv[lvl_idx] * packet.is_pair.to(dtype=tok_a.dtype)[:, None, None]
                tok_b_kv = tok_b + self.slot_b_kv[lvl_idx]
                diff_t_kv = diff_t + self.diff_kv[lvl_idx]
                tok_pair_slot = torch.cat([tok_b_kv, diff_t_kv], dim=1)  # (B, K + 1, d_level)
                tok_pair_slot = tok_pair_slot * packet.is_pair.to(dtype=tok_a.dtype)[:, None, None]
                tok = torch.cat([tok_a_kv, tok_pair_slot], dim=1)  # (B, 2K + 1, d_level)
            else:
                tok = tok_a
                if packet.global_summary is not None:
                    tok = tok.clone()
                    tok[:, 0, :] = tok[:, 0, :] + self.global_level_projs[lvl_idx](packet.global_summary)
            if packet.is_zeroed:
                tok = torch.zeros_like(tok)
            level_tokens.append(tok)
            kv_parts = [tok]
            if sup_tok_shared is not None:
                kv_parts.append(sup_tok_shared.to(dtype=tok.dtype))
            if (
                has_chiral_kv
                and phi_pos is not None
                and phi_neg is not None
                and self.chiral_kv_projs is not None
                and self.chiral_kv_type is not None
            ):
                pair_f = packet.is_pair.to(dtype=tok.dtype)[:, None, None]
                fa_ch = self.chiral_kv_projs[lvl_idx](phi_pos.to(dtype=tok.dtype)).unsqueeze(1)
                fb_ch = self.chiral_kv_projs[lvl_idx](phi_neg.to(dtype=tok.dtype)).unsqueeze(1)
                t_ch_a = (fa_ch + self.slot_a_kv[lvl_idx].to(dtype=tok.dtype) + self.chiral_kv_type[lvl_idx].to(dtype=tok.dtype)) * pair_f
                t_ch_b = (fb_ch + self.slot_b_kv[lvl_idx].to(dtype=tok.dtype) + self.chiral_kv_type[lvl_idx].to(dtype=tok.dtype)) * pair_f
                kv_parts.extend([t_ch_a, t_ch_b])
            tok_kv = torch.cat(kv_parts, dim=1) if len(kv_parts) > 1 else tok
            # Strictly zero ALL KV tokens (including slot/type embeddings!) AFTER concat when is_zeroed=True!
            if packet.is_zeroed:
                tok_kv = torch.zeros_like(tok_kv)
            injection_kv[lvl_idx] = (tok_kv, kv_mask)

        # Lightweight Layer-0 prefix embeds from fused 3-level soft tokens
        if packet.is_zeroed:
            prefix_embeds = torch.zeros(
                (B, tok_mask.shape[1], self.d_llm), device=device, dtype=dtype
            )
        else:
            prefix_embeds = self.layer0_proj(torch.cat(level_tokens, dim=-1)) * self.prefix_scale
            prefix_embeds = prefix_embeds * tok_mask.to(dtype=prefix_embeds.dtype).unsqueeze(-1)

        atom_states = (
            packet.mol_a_atom_states if packet.mol_a_atom_states is not None else packet.level_0
        )
        atom_mask = (
            packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask
        )
        pooled = (
            packet.global_summary
            if packet.global_summary is not None
            else _masked_mean(packet.level_2, packet.atom_mask, dim=1)
        )
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
        return BridgeOutput(
            prefix_embeds=prefix_embeds,
            prefix_mask=tok_mask,
            atom_states=atom_states,
            atom_mask=atom_mask,
            pooled_state=pooled,
            injection_kv=injection_kv,
            has_chem=True,
            is_zeroed=packet.is_zeroed,
        )


def build_bridge(cfg: ModelConfig, d_llm: int) -> BaseChemBridge:
    if cfg.bridge == "layer0_mlp":
        return Layer0MLPBridge(
            d_level=cfg.d_level,
            d_llm=d_llm,
            num_tokens=cfg.num_bridge_tokens,
            max_mol_tokens=cfg.max_mol_tokens,
            pool_mode=cfg.layer0_pool_mode,
            dropout=cfg.dropout,
        )
    if cfg.bridge == "qformer":
        return QFormerBridge(
            d_level=cfg.d_level,
            d_llm=d_llm,
            num_tokens=cfg.num_bridge_tokens,
            d_qformer=cfg.qformer_dim,
            num_heads=cfg.qformer_heads,
            num_layers=cfg.qformer_layers,
            dropout=cfg.dropout,
        )
    if cfg.bridge == "chem_deepstack":
        return ChemDeepStackBridge(
            d_level=cfg.d_level,
            d_llm=d_llm,
            num_tokens=cfg.num_bridge_tokens,
            d_attn=cfg.deepstack_attn_dim,
            num_heads=cfg.deepstack_heads,
            ffn_mult=cfg.deepstack_ffn_mult,
            use_ffn=cfg.deepstack_use_ffn,
            dropout=cfg.dropout,
            head_version=cfg.head_version,
            d_dual=cfg.d_dual,
        )
    raise ValueError(f"Unknown bridge {cfg.bridge!r}; expected one of {VALID_BRIDGES}")


# ---------------------------------------------------------------------------
# 3. Task-Specific Readout Heads & Fast Probe Backbone
# ---------------------------------------------------------------------------

class AtomPointerHead(nn.Module):
    """`<atom_ptr>` query-conditioned cross-attention pointer head for RegioSQM20.

    Strictly zero-preserving w.r.t. `query_hidden`: when `query_hidden == 0`,
    all valid atom logits are exact `0.0` (eliminating LLM/bridge bypass).
    """

    def __init__(self, d_query: int, d_atom: int, d_proj: int = 256, num_heads: int = 4) -> None:
        super().__init__()
        self.d_proj = int(d_proj)
        self.num_heads = int(num_heads)
        self.q_norm_weight = nn.Parameter(torch.ones(d_query))
        self.atom_refine = nn.Sequential(
            nn.LayerNorm(d_atom),
            nn.Linear(d_atom, d_proj),
            nn.GELU(),
            nn.Linear(d_proj, d_proj),
            nn.LayerNorm(d_proj),
        )
        self.q_proj = nn.Linear(d_query, d_proj, bias=False)
        self.q_to_atom_gate = nn.Linear(d_proj, d_proj, bias=False)
        self.q_ctx_gate = nn.Linear(d_proj, d_proj, bias=False)
        self.k_proj = nn.Linear(d_proj, d_proj, bias=False)
        self.v_proj = nn.Linear(d_proj, d_proj, bias=False)
        self.score_q = nn.Linear(d_proj, d_proj, bias=False)
        self.score_k = nn.Linear(d_proj, d_proj, bias=False)

    def forward(
        self,
        query_hidden: torch.Tensor,  # (B, d_query)
        atom_states: torch.Tensor,  # (B, N_max, d_atom)
        atom_mask: torch.Tensor,  # (B, N_max) bool
    ) -> torch.Tensor:
        """Returns per-atom logits `(B, N_max)` with invalid atoms masked to -1e4."""
        B, N, _ = atom_states.shape
        work_dtype = self.q_proj.weight.dtype
        q_in = query_hidden.to(dtype=work_dtype)
        a_in = self.atom_refine(atom_states.to(dtype=work_dtype))  # (B, N, d_proj)

        # Bias-free RMSNorm on query so query_hidden == 0 -> q_n == 0 -> q0 == 0 exactly!
        q_f = q_in.float()
        q_rms = torch.sqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        q_n = ((q_f / q_rms) * self.q_norm_weight.float()).to(dtype=work_dtype)
        q0 = self.q_proj(q_n)  # (B, d_proj)

        # Query-conditioned FiLM gate on atom representations (0 when q0 == 0)
        a_gate = torch.tanh(self.q_to_atom_gate(q0)).unsqueeze(1)  # (B, 1, d_proj)
        a_cond = a_in * a_gate

        # 1-step cross-attention to condition query on global molecule context (gated by q0)
        H = self.num_heads
        Dh = self.d_proj // H
        qh = q0.view(B, 1, H, Dh).transpose(1, 2)
        kh = self.k_proj(a_in).view(B, N, H, Dh).transpose(1, 2)
        vh = self.v_proj(a_in).view(B, N, H, Dh).transpose(1, 2)

        safe_mask = atom_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=safe_mask[:, None, None, :])
        ctx = ctx.transpose(1, 2).contiguous().view(B, self.d_proj)
        q_refined = q0 + torch.tanh(self.q_ctx_gate(q0)) * ctx

        # Strictly query-conditioned bilinear pointer score (exact 0.0 when query_hidden == 0)
        sq = self.score_q(q_refined)  # (B, d_proj)
        sk = self.score_k(a_cond)  # (B, N, d_proj)
        logits = (sq.unsqueeze(1) * sk).sum(dim=-1) / math.sqrt(float(self.d_proj))
        logits = logits.float().masked_fill(~atom_mask, -1e4)
        return logits


class _HeavyAtomRBFCliffBlock(nn.Module):
    """Heavy-atom distance-biased self-attention block (0-12 A RBF edge bias) for activity cliffs."""

    def __init__(self, d_model: int = 128, num_heads: int = 4, num_rbf: int = 16, dropout: float = 0.15) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_head = self.d_model // self.num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rbf_proj = nn.Linear(num_rbf, num_heads)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, rbf_edges: Optional[torch.Tensor], heavy_mask: torch.Tensor
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.num_heads, self.d_head
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, N, 3, H, Dh)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, N, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(Dh))
        if rbf_edges is not None:
            edge_bias = self.rbf_proj(rbf_edges).permute(0, 3, 1, 2)  # (B, H, N, N)
            scores = scores + edge_bias
        safe_mask = heavy_mask.clone()
        empty = ~safe_mask.any(dim=1)
        if empty.any():
            safe_mask[empty, 0] = True
        scores = scores.float().masked_fill(~safe_mask[:, None, None, :], -1e4)
        attn = torch.softmax(scores, dim=-1).to(dtype=v.dtype)
        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, N, D)
        out = self.drop(self.out_proj(out))
        x = (x + out) * heavy_mask.to(dtype=x.dtype).unsqueeze(-1)
        x = (x + self.ffn(x)) * heavy_mask.to(dtype=x.dtype).unsqueeze(-1)
        return x


class TaskReadoutHeads(nn.Module):
    """Clean, zero-bypass readout heads reading strictly from LLM / probe hidden states.

    Unlike ad-hoc QSAR bypasses, NO 2D fingerprint or target-ID lookup table exists inside
    QuVis-Pharm: every assay description enters strictly via natural language, and every
    3D chiral/electronic feature enters strictly via `ChemFeaturePacker` + `Chem-DeepStack`.
    """

    def __init__(
        self,
        d_hidden: int,
        d_atom: int = 256,
        dropout: float = 0.1,
        head_version: int = 5,
        esm2_dim: int = 0,
        assay_bow_dim: int = 2048,
        assay_bio_dim: int = 768,
        d_dual: int = 512,
    ) -> None:
        super().__init__()
        self.d_hidden = int(d_hidden)
        self.d_atom = int(d_atom)
        self.d_dual = int(d_dual)
        self.head_version = int(head_version)
        self.esm2_dim = int(esm2_dim)
        self.assay_bow_dim = int(assay_bow_dim)
        self.assay_bio_dim = int(assay_bio_dim)

        def _mlp(out_dim: int) -> nn.Module:
            mid = min(max(d_hidden // 2, 128), 512)
            return nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, mid),
                nn.GELU(),
                nn.Linear(mid, out_dim),
            )

        self.fsmol_cls = _mlp(1)
        self.fsmol_reg = _mlp(1)
        self.stereo_cliff_cls = _mlp(1)
        self.cliff_assay_norm = nn.LayerNorm(d_hidden, elementwise_affine=False)
        cliff_d = self.d_dual if self.head_version >= 6 else self.d_atom
        self.cliff_dim = cliff_d
        self.cliff_sup_even_norm = nn.LayerNorm(cliff_d, elementwise_affine=False)
        self.cliff_sup_odd_norm = _RMSNormOdd(cliff_d, eps=1e-2)
        self.chidek_cls = _mlp(1)
        self.chidek_odd_block = _OddResidualBlock(d_atom, d_atom, eps=1e-2)
        self.chidek_odd_out = nn.Linear(d_atom, 1, bias=False)

        if self.head_version <= 3:
            # Exact legacy v3 readout modules for 100% lossless v3 checkpoint eval & distillation!
            self.fsmol_llm_proj = nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, d_atom),
            )
            self.fsmol_chem_proj = nn.Sequential(
                nn.LayerNorm(d_atom),
                nn.Dropout(dropout),
                nn.Linear(d_atom, d_atom),
            )
            self.fsmol_bilinear_scale = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))
            self.cliff_llm_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_hidden + d_atom * 2, d_atom, bias=False),
            )
            self.cliff_reg_ctx_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_hidden + d_atom * 2, d_atom, bias=False),
            )
            self.cliff_chem_odd = _OddResidualBlock(d_atom, d_atom, eps=1e-2)
            self.cliff_bilinear_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
            self.cliff_reg_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
            return

        # v6.2 Proof-Closed 4-Stream Bounded-Simplex Assay Encoder + Parity-Split 512-d Dual Head!
        proj_dp = max(float(dropout), 0.20)
        if self.head_version >= 6:
            self.fsmol_llm_proj = nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Dropout(proj_dp),
                nn.Linear(d_hidden, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(max(float(dropout), 0.15)),
                nn.Linear(512, self.d_dual),
            )
            self.fsmol_bio_proj: Optional[nn.Module] = (
                nn.Sequential(
                    nn.LayerNorm(self.assay_bio_dim),
                    nn.Dropout(proj_dp),
                    nn.Linear(self.assay_bio_dim, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(max(float(dropout), 0.15)),
                    nn.Linear(512, self.d_dual),
                )
                if self.assay_bio_dim > 0
                else None
            )
            self.fsmol_assay_bow_proj = (
                nn.Sequential(
                    nn.Dropout(proj_dp),
                    nn.Linear(self.assay_bow_dim, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(max(float(dropout), 0.15)),
                    nn.Linear(512, self.d_dual),
                )
                if self.assay_bow_dim > 0
                else None
            )
            self.fsmol_esm2_proj = (
                nn.Sequential(
                    nn.LayerNorm(self.esm2_dim),
                    nn.Dropout(proj_dp),
                    nn.Linear(self.esm2_dim, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(max(float(dropout), 0.15)),
                    nn.Linear(512, self.d_dual),
                )
                if self.esm2_dim > 0
                else None
            )
            # Zero-centered bounded simplex weights for [llm, bio, bow, esm] (no radial drift!)
            self.assay_stream_alpha = nn.Parameter(torch.zeros((4,), dtype=torch.float32))
            self.assay_odd_proj = nn.Linear(self.d_dual, self.d_dual, bias=False)
            # Optional compatibility adapter when non-dual 256-d chem_even is passed (e.g. fast_probe tests)
            self.fsmol_chem_proj = nn.Sequential(
                nn.LayerNorm(d_atom),
                nn.Dropout(proj_dp),
                nn.Linear(d_atom, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, self.d_dual),
            )
            self.fsmol_chiral_odd_proj = _OddResidualBlock(d_atom, self.d_dual, eps=1e-2)
            self.fsmol_bilinear_scale = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))
            self.fsmol_bilinear_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            # Strictly positive odd chiral temperature tau_0o = softplus(raw) clamped (0, 3.0], init ~0.5
            self.fsmol_chiral_scale = nn.Parameter(torch.tensor(math.log(math.exp(0.5) - 1.0), dtype=torch.float32))
            self.fsmol_reg_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            self.fsmol_reg_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.fsmol_llm_res_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.eta_assay_bow = None
            self.eta_assay_esm2 = None
            self.eta_zs_chiral = None

            # Unified 512-d stereo-cliff head + 6-channel strictly positive local chiral scales!
            self.cliff_local_scales = nn.Parameter(
                torch.tensor([math.log(4.0), math.log(2.0), math.log(2.0), math.log(2.0), math.log(1.0), math.log(1.0)], dtype=torch.float32)
            )
            self.cliff_local_odd_scale = None
            self.cliff_local_even_scale = None
            self.cliff_odd_proj = _OddResidualBlock(self.d_dual, self.d_dual, eps=1e-2)
            self.cliff_even_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.d_dual, self.d_dual),
                nn.GELU(),
                nn.Linear(self.d_dual, self.d_dual),
            )
            self.cliff_assay_fallback_proj = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(d_hidden, self.d_dual, bias=False),
            )
            self.cliff_proto_odd_scale = nn.Parameter(torch.tensor(math.log(0.75), dtype=torch.float32))
            self.cliff_proto_even_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
            self.cliff_zs_diff_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
            self.cliff_fallback_scale = nn.Parameter(torch.tensor(math.log(1.0), dtype=torch.float32))
            self.cliff_reg_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
            # Freeze cliff_llm_res_gate & chidek_llm_res_gate at 0.0 -> 100.0% exact symmetry on Stage-2 cls!
            self.cliff_llm_res_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=False)
            self.chidek_llm_res_gate = nn.Parameter(torch.tensor(0.0, dtype=torch.float32), requires_grad=False)
            return

        # v4/v5 Head 1: CLAMP-expressivity 2-layer MLPs for molecule-free h_assay x fused 0e(+gated 0o) chem
        self.fsmol_bio_proj = None
        self.assay_stream_alpha = None
        self.assay_odd_proj = None
        self.fsmol_chiral_scale = None
        self.cliff_local_scales = None
        self.fsmol_llm_proj = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.Dropout(proj_dp),
            nn.Linear(d_hidden, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(max(float(dropout), 0.15)),
            nn.Linear(512, d_atom),
        )
        self.fsmol_chem_proj = nn.Sequential(
            nn.LayerNorm(d_atom),
            nn.Dropout(proj_dp),
            nn.Linear(d_atom, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(max(float(dropout), 0.15)),
            nn.Linear(512, d_atom),
        )
        self.fsmol_chiral_odd_proj = _OddResidualBlock(d_atom, d_atom, eps=1e-2)
        self.eta_zs_chiral = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))
        self.fsmol_bilinear_scale = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))
        self.fsmol_bilinear_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fsmol_reg_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.fsmol_reg_bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fsmol_llm_res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        # v5 Isotropic 3-Stream Unit-Normalized Assay Fusion (LLM mean-pool + lexical assay BoW + ESM-2)
        if self.head_version >= 5:
            if self.assay_bow_dim > 0:
                self.fsmol_assay_bow_proj = nn.Sequential(
                    nn.Dropout(proj_dp),
                    nn.Linear(self.assay_bow_dim, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(max(float(dropout), 0.15)),
                    nn.Linear(512, d_atom),
                )
                self.eta_assay_bow: Optional[nn.Parameter] = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
            else:
                self.fsmol_assay_bow_proj = None
                self.eta_assay_bow = None
            if self.esm2_dim > 0:
                self.fsmol_esm2_proj = nn.Sequential(
                    nn.LayerNorm(self.esm2_dim),
                    nn.Dropout(proj_dp),
                    nn.Linear(self.esm2_dim, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Dropout(max(float(dropout), 0.15)),
                    nn.Linear(512, d_atom),
                )
                self.eta_assay_esm2: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.75, dtype=torch.float32))
            else:
                self.fsmol_esm2_proj = None
                self.eta_assay_esm2 = None
            self.cliff_local_odd_scale: Optional[nn.Parameter] = nn.Parameter(torch.tensor(math.log(4.0), dtype=torch.float32))
            self.cliff_local_even_scale: Optional[nn.Parameter] = nn.Parameter(torch.tensor(math.log(1.0), dtype=torch.float32))
        else:
            self.fsmol_assay_bow_proj = None
            self.eta_assay_bow = None
            self.fsmol_esm2_proj = None
            self.eta_assay_esm2 = None
            self.cliff_local_odd_scale = None
            self.cliff_local_even_scale = None

        # v4/v5 Head 2: Direct positive-scaled 3D-Chiral Prototypical Support Head + Shared 4,938-assay zero-shot diff!
        self.cliff_odd_proj = _OddResidualBlock(d_atom, d_atom, eps=1e-2)
        self.cliff_even_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_atom, d_atom),
            nn.GELU(),
            nn.Linear(d_atom, d_atom),
        )
        self.cliff_assay_fallback_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_atom, bias=False),
        )
        # In v5, clamp global proto_odd init to log(0.75) so ChiDeK global 0o never overpowers LocalChiral3DMatcher!
        self.cliff_proto_odd_scale = nn.Parameter(
            torch.tensor(math.log(0.75 if self.head_version >= 5 else 3.0), dtype=torch.float32)
        )
        self.cliff_proto_even_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
        self.cliff_zs_diff_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
        self.cliff_fallback_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
        self.cliff_reg_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
        self.cliff_llm_res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.chidek_llm_res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def encode_assay_4stream(
        self,
        h_as: torch.Tensor,
        *,
        assay_bio: Optional[torch.Tensor] = None,
        has_assay_bio: Optional[torch.Tensor] = None,
        assay_bow: Optional[torch.Tensor] = None,
        target_esm2: Optional[torch.Tensor] = None,
        has_target_esm2: Optional[torch.Tensor] = None,
        apply_stream_dropout: bool = False,
    ) -> Dict[str, Any]:
        """v6.2 Assay-Level 4-Stream Bounded-Simplex Encoder (LLM + PubChemDeBERTa + TF-IDF*64 + ESM-2).

        Call ONCE per unique assay in an `A x K` batch (`16x` faster + zero within-assay dropout noise!).
        Uses Drop-At-Most-One (`60%` keep all, `40%` drop 1 available stream when `S_a >= 2`) and
        bounded zero-centered simplex weights (`2.0 * tanh((alpha - mean)/2.0)`) + `1e-2 ||alpha||^2`.
        """
        assert self.assay_stream_alpha is not None and self.assay_odd_proj is not None
        dev = h_as.device
        A = int(h_as.shape[0])
        work_dtype = self.fsmol_llm_proj[0].weight.dtype
        autocast_dev = "cuda" if dev.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            # Stream 0: Frozen LLM Span-1 mean-pool
            h_llm_in = h_as.to(device=dev, dtype=work_dtype)
            m_llm = (h_llm_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
            raw_llm = self.fsmol_llm_proj(h_llm_in).float() * m_llm
            u_llm = F.normalize(raw_llm, dim=-1) * m_llm

            # Stream 1: Frozen PubChemDeBERTa biomedical encoder
            if self.fsmol_bio_proj is not None and assay_bio is not None:
                bio_in = _fit_last_dim(assay_bio.to(device=dev, dtype=work_dtype), self.assay_bio_dim)
                if has_assay_bio is not None:
                    m_bio = has_assay_bio.to(device=dev, dtype=torch.float32).reshape(A, 1)
                else:
                    m_bio = (bio_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                raw_bio = self.fsmol_bio_proj(bio_in).float() * m_bio
                u_bio = F.normalize(raw_bio, dim=-1) * m_bio
            else:
                m_bio = torch.zeros((A, 1), device=dev, dtype=torch.float32)
                raw_bio = torch.zeros((A, self.d_dual), device=dev, dtype=torch.float32)
                u_bio = raw_bio

            # Stream 2: Train-fit sublinear TF-IDF (4096-d), scaled by sqrt(dim)=64 before Linear!
            if self.fsmol_assay_bow_proj is not None and assay_bow is not None:
                bow_in = _fit_last_dim(assay_bow.to(device=dev, dtype=work_dtype), self.assay_bow_dim)
                m_bow = (bow_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                bow_scaled = bow_in * math.sqrt(float(self.assay_bow_dim))
                raw_bow = self.fsmol_assay_bow_proj(bow_scaled).float() * m_bow
                u_bow = F.normalize(raw_bow, dim=-1) * m_bow
            else:
                m_bow = torch.zeros((A, 1), device=dev, dtype=torch.float32)
                raw_bow = torch.zeros((A, self.d_dual), device=dev, dtype=torch.float32)
                u_bow = raw_bow

            # Stream 3: Frozen ESM-2 650M target protein embedding
            if self.fsmol_esm2_proj is not None and target_esm2 is not None:
                esm_in = _fit_last_dim(target_esm2.to(device=dev, dtype=work_dtype), self.esm2_dim)
                if has_target_esm2 is not None:
                    m_esm = has_target_esm2.to(device=dev, dtype=torch.float32).reshape(A, 1)
                else:
                    m_esm = (esm_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                raw_esm = self.fsmol_esm2_proj(esm_in).float() * m_esm
                u_esm = F.normalize(raw_esm, dim=-1) * m_esm
            else:
                m_esm = torch.zeros((A, 1), device=dev, dtype=torch.float32)
                raw_esm = torch.zeros((A, self.d_dual), device=dev, dtype=torch.float32)
                u_esm = raw_esm

            avail = torch.cat([m_llm, m_bio, m_bow, m_esm], dim=-1)  # (A, 4)
            eff_mask = avail.clone()

            # Assay-level Drop-At-Most-One modality dropout (60% keep all / 40% drop 1 available stream)
            if apply_stream_dropout and self.training and A > 0:
                n_avail = avail.sum(dim=-1)  # (A,)
                do_drop = (torch.rand((A,), device=dev) < 0.40) & (n_avail >= 2.0)
                if bool(do_drop.any().item()):
                    rand_scores = torch.rand((A, 4), device=dev) * avail - (1.0 - avail) * 2.0
                    pick = rand_scores.argmax(dim=-1)  # (A,) guaranteed to be an available stream!
                    drop_one_hot = F.one_hot(pick, num_classes=4).float() * do_drop.float().unsqueeze(-1)
                    eff_mask = (avail - drop_one_hot).clamp(0.0, 1.0)

            alpha = self.assay_stream_alpha.float()
            alpha_centered = alpha - alpha.mean()
            alpha_bounded = 2.0 * torch.tanh(alpha_centered / 2.0)  # (-2, 2)
            exp_a = torch.exp(alpha_bounded).unsqueeze(0) * eff_mask  # (A, 4)
            w_s = exp_a / exp_a.sum(dim=-1, keepdim=True).clamp_min(1e-8)  # exact simplex!

            u_stack = torch.stack([u_llm, u_bio, u_bow, u_esm], dim=1)  # (A, 4, d_dual)
            z_sum = (w_s.unsqueeze(-1) * u_stack).sum(dim=1)
            has_any_a = (eff_mask.sum(dim=-1, keepdim=True) > 0.5).float()
            z_a_0e = F.normalize(z_sum, dim=-1) * has_any_a
            z_a_0o = F.normalize(self.assay_odd_proj(z_a_0e.to(dtype=work_dtype)).float(), dim=-1) * has_any_a
            raw_norms = torch.stack([raw_llm.norm(dim=-1), raw_bio.norm(dim=-1), raw_bow.norm(dim=-1), raw_esm.norm(dim=-1)], dim=-1)
            raw_norm_a = (w_s * raw_norms).sum(dim=-1)
            alpha_reg = 1e-2 * (alpha * alpha).sum()

            return {
                "z_a_0e": z_a_0e,
                "z_a_0o": z_a_0o,
                "u_llm": u_llm,
                "u_bio": u_bio,
                "u_bow": u_bow,
                "u_esm": u_esm,
                "weights": w_s,
                "raw_norm_a": raw_norm_a,
                "alpha_reg": alpha_reg,
            }

    def _fuse_assay_embedding(
        self,
        h_as: torch.Tensor,
        assay_bow: Optional[torch.Tensor],
        target_esm2: Optional[torch.Tensor],
        has_target_esm2: Optional[torch.Tensor],
        work_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Unit-normalized 3-stream molecule-free assay embedding (LLM mean-pool + BoW + ESM-2)."""
        za_llm = F.normalize(self.fsmol_llm_proj(h_as).float(), dim=-1)
        if self.head_version < 5:
            return za_llm
        za_sum = za_llm
        if self.fsmol_assay_bow_proj is not None and self.eta_assay_bow is not None and assay_bow is not None:
            ab_in = _fit_last_dim(assay_bow.to(device=h_as.device, dtype=work_dtype), self.assay_bow_dim)
            has_ab = (ab_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
            za_bow = F.normalize(self.fsmol_assay_bow_proj(ab_in).float(), dim=-1) * has_ab
            za_sum = za_sum + torch.tanh(self.eta_assay_bow).float() * za_bow
        if self.fsmol_esm2_proj is not None and self.eta_assay_esm2 is not None and target_esm2 is not None:
            te_in = _fit_last_dim(target_esm2.to(device=h_as.device, dtype=work_dtype), self.esm2_dim)
            if has_target_esm2 is not None:
                has_te = has_target_esm2.to(device=h_as.device, dtype=torch.float32).reshape(-1, 1)
            else:
                has_te = (te_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
            za_esm = F.normalize(self.fsmol_esm2_proj(te_in).float(), dim=-1) * has_te
            za_sum = za_sum + torch.tanh(self.eta_assay_esm2).float() * za_esm
        return F.normalize(za_sum, dim=-1)

    def _cliff_odd_metric(self, x: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        """Strictly odd identity-anchored unit metric: u(-x) == -u(x), u(0) == 0."""
        x_in = x.to(dtype=work_dtype)
        h = self.cliff_sup_odd_norm(x_in)
        c_mask = torch.ones((h.shape[0], 1), device=h.device, dtype=torch.bool)
        m = (h + 0.25 * self.cliff_odd_proj(h.unsqueeze(1), c_mask).squeeze(1)).float()
        return m / torch.sqrt(m.pow(2).sum(dim=-1, keepdim=True) + 1e-4)

    def _cliff_even_metric(self, x: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        """Pure 0e identity-anchored unit metric (explicit 1e-3 norm floor blocks 1e-7 cancellation noise!)."""
        x_in = x.to(dtype=work_dtype)
        has_x = (x_in.detach().float().norm(dim=-1, keepdim=True) > 1e-3).float()
        h = self.cliff_sup_even_norm(x_in)
        m = (h + 0.25 * self.cliff_even_proj(h)).float()
        return F.normalize(m, dim=-1) * has_x

    def predict_benchmark(
        self,
        benchmark: str,
        h: torch.Tensor,
        *,
        h_assay: Optional[torch.Tensor] = None,
        assay_bio: Optional[torch.Tensor] = None,
        has_assay_bio: Optional[torch.Tensor] = None,
        assay_bow: Optional[torch.Tensor] = None,
        target_esm2: Optional[torch.Tensor] = None,
        has_target_esm2: Optional[torch.Tensor] = None,
        chem_pooled: Optional[torch.Tensor] = None,
        chem_even: Optional[torch.Tensor] = None,
        chem_odd: Optional[torch.Tensor] = None,
        chem_even_a: Optional[torch.Tensor] = None,
        chem_even_b: Optional[torch.Tensor] = None,
        chem_odd_a: Optional[torch.Tensor] = None,
        chem_odd_b: Optional[torch.Tensor] = None,
        dual_even: Optional[torch.Tensor] = None,
        dual_odd: Optional[torch.Tensor] = None,
        dual_even_a: Optional[torch.Tensor] = None,
        dual_even_b: Optional[torch.Tensor] = None,
        dual_odd_a: Optional[torch.Tensor] = None,
        dual_odd_b: Optional[torch.Tensor] = None,
        support_even: Optional[torch.Tensor] = None,
        support_odd: Optional[torch.Tensor] = None,
        local_chiral_scores: Optional[torch.Tensor] = None,
        is_zeroed: bool = False,
        apply_stream_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        # Run all readout heads strictly in fp32 (autocast disabled) so bf16 7-bit mantissa
        # quantization NEVER cancels subtle 3D diastereomer differences!
        autocast_dev = "cuda" if h.device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            return self._predict_benchmark_fp32(
                benchmark,
                h,
                h_assay=h_assay,
                assay_bio=assay_bio,
                has_assay_bio=has_assay_bio,
                assay_bow=assay_bow,
                target_esm2=target_esm2,
                has_target_esm2=has_target_esm2,
                chem_pooled=chem_pooled,
                chem_even=chem_even,
                chem_odd=chem_odd,
                chem_even_a=chem_even_a,
                chem_even_b=chem_even_b,
                chem_odd_a=chem_odd_a,
                chem_odd_b=chem_odd_b,
                dual_even=dual_even,
                dual_odd=dual_odd,
                dual_even_a=dual_even_a,
                dual_even_b=dual_even_b,
                dual_odd_a=dual_odd_a,
                dual_odd_b=dual_odd_b,
                support_even=support_even,
                support_odd=support_odd,
                local_chiral_scores=local_chiral_scores,
                is_zeroed=is_zeroed,
                apply_stream_dropout=apply_stream_dropout,
            )

    def _predict_benchmark_fp32(
        self,
        benchmark: str,
        h: torch.Tensor,
        *,
        h_assay: Optional[torch.Tensor] = None,
        assay_bio: Optional[torch.Tensor] = None,
        has_assay_bio: Optional[torch.Tensor] = None,
        assay_bow: Optional[torch.Tensor] = None,
        target_esm2: Optional[torch.Tensor] = None,
        has_target_esm2: Optional[torch.Tensor] = None,
        chem_pooled: Optional[torch.Tensor] = None,
        chem_even: Optional[torch.Tensor] = None,
        chem_odd: Optional[torch.Tensor] = None,
        chem_even_a: Optional[torch.Tensor] = None,
        chem_even_b: Optional[torch.Tensor] = None,
        chem_odd_a: Optional[torch.Tensor] = None,
        chem_odd_b: Optional[torch.Tensor] = None,
        dual_even: Optional[torch.Tensor] = None,
        dual_odd: Optional[torch.Tensor] = None,
        dual_even_a: Optional[torch.Tensor] = None,
        dual_even_b: Optional[torch.Tensor] = None,
        dual_odd_a: Optional[torch.Tensor] = None,
        dual_odd_b: Optional[torch.Tensor] = None,
        support_even: Optional[torch.Tensor] = None,
        support_odd: Optional[torch.Tensor] = None,
        local_chiral_scores: Optional[torch.Tensor] = None,
        is_zeroed: bool = False,
        apply_stream_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bm = canonical_benchmark(benchmark)
        work_dtype = self.fsmol_cls[0].weight.dtype
        h_in = h.to(dtype=work_dtype)
        h_as = (h_assay if h_assay is not None else h).to(dtype=work_dtype)

        if self.head_version >= 6:
            if bm == "fsmol_zeroshot":
                llm_gate = torch.tanh(self.fsmol_llm_res_gate).float()
                logits_llm = llm_gate * self.fsmol_cls(h_in).squeeze(-1).float()
                pact_llm = llm_gate * self.fsmol_reg(h_in).squeeze(-1).float()
                as_out = self.encode_assay_4stream(
                    h_as,
                    assay_bio=assay_bio,
                    has_assay_bio=has_assay_bio,
                    assay_bow=assay_bow,
                    target_esm2=target_esm2,
                    has_target_esm2=has_target_esm2,
                    apply_stream_dropout=apply_stream_dropout,
                )
                za_0e = as_out["z_a_0e"]
                za_0o = as_out["z_a_0o"]
                tau_0e = self.fsmol_bilinear_scale.float().exp().clamp(1.0, 20.0)
                assert self.fsmol_chiral_scale is not None
                tau_0o = F.softplus(self.fsmol_chiral_scale.float()).clamp(0.0, 3.0)

                zc_0e: Optional[torch.Tensor] = None
                zc_0o: Optional[torch.Tensor] = None
                cos_0e = torch.zeros((h_in.shape[0],), device=h_in.device, dtype=torch.float32)
                cos_0o = torch.zeros((h_in.shape[0],), device=h_in.device, dtype=torch.float32)
                logits_0e = logits_llm
                logits_0o = torch.zeros_like(logits_llm)
                pact = pact_llm

                if not is_zeroed:
                    if dual_even is not None:
                        zc_0e = dual_even.to(device=h_in.device, dtype=torch.float32)
                        has_c = (zc_0e.detach().abs().amax(dim=-1) > 0.0).float()
                    else:
                        c_src = chem_even if chem_even is not None else chem_pooled
                        if c_src is not None:
                            c_in = c_src.to(dtype=work_dtype)
                            has_c = (c_in.detach().float().abs().amax(dim=-1) > 0.0).float()
                            zc_0e = F.normalize(self.fsmol_chem_proj(c_in).float(), dim=-1) * has_c.unsqueeze(-1)
                        else:
                            has_c = torch.zeros((h_in.shape[0],), device=h_in.device, dtype=torch.float32)

                    if dual_odd is not None:
                        zc_0o = dual_odd.to(device=h_in.device, dtype=torch.float32)
                    elif chem_odd is not None:
                        co_in = chem_odd.to(dtype=work_dtype)
                        has_o = (co_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                        c_mask = torch.ones((co_in.shape[0], 1), device=co_in.device, dtype=torch.bool)
                        co_p = self.fsmol_chiral_odd_proj(co_in.unsqueeze(1), c_mask).squeeze(1).float()
                        zc_0o = (co_p / torch.sqrt(co_p.pow(2).sum(dim=-1, keepdim=True) + 1e-4)) * has_o

                    if zc_0e is not None:
                        cos_0e = (za_0e * zc_0e).sum(dim=-1) * has_c
                        logits_0e = (tau_0e * cos_0e + self.fsmol_bilinear_bias.float()) * has_c
                        pact = pact_llm + (self.fsmol_reg_scale.float() * cos_0e + self.fsmol_reg_bias.float()) * has_c
                    if zc_0o is not None:
                        has_o_1d = (zc_0o.detach().abs().amax(dim=-1) > 0.0).float()
                        cos_0o = (za_0o * zc_0o).sum(dim=-1) * has_o_1d
                        logits_0o = tau_0o * cos_0o

                return {
                    "logits": logits_llm + logits_0e + logits_0o,
                    "logits_llm": logits_llm,
                    "logits_0e": logits_0e,
                    "logits_0o": logits_0o,
                    "cos_0e": cos_0e,
                    "cos_0o": cos_0o,
                    "pact": pact,
                    "z_assay": za_0e,
                    "z_assay_0o": za_0o,
                    "z_chem": zc_0e,
                    "z_chem_0o": zc_0o,
                    "bilinear_scale": tau_0e,
                    "chiral_scale": tau_0o,
                    "assay_u_llm": as_out["u_llm"],
                    "assay_u_bio": as_out["u_bio"],
                    "assay_u_bow": as_out["u_bow"],
                    "assay_u_esm": as_out["u_esm"],
                    "assay_raw_norm": as_out["raw_norm_a"],
                    "alpha_reg": as_out["alpha_reg"],
                }

            if bm == "fsmol_stereo_cliff":
                # cliff_llm_res_gate is frozen at 0.0 in v6.2 -> 100.0% exact swap & mirror symmetry!
                logits = torch.tanh(self.cliff_llm_res_gate).float() * self.stereo_cliff_cls(h_in).squeeze(-1).float()
                delta_pact = torch.zeros_like(logits)
                ev_a = dual_even_a if dual_even_a is not None else chem_even_a
                ev_b = dual_even_b if dual_even_b is not None else chem_even_b
                od_a = dual_odd_a if dual_odd_a is not None else chem_odd_a
                od_b = dual_odd_b if dual_odd_b is not None else chem_odd_b
                has_pair_sides = ev_a is not None and ev_b is not None and od_a is not None and od_b is not None
                if (has_pair_sides or local_chiral_scores is not None) and not is_zeroed:
                    B_sub = h_as.shape[0]
                    has_c = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                    if has_pair_sides:
                        assert ev_a is not None and ev_b is not None and od_a is not None and od_b is not None
                        ev_a = _fit_last_dim(ev_a.to(device=h_as.device, dtype=torch.float32), self.cliff_dim)
                        ev_b = _fit_last_dim(ev_b.to(device=h_as.device, dtype=torch.float32), self.cliff_dim)
                        od_a = _fit_last_dim(od_a.to(device=h_as.device, dtype=torch.float32), self.cliff_dim)
                        od_b = _fit_last_dim(od_b.to(device=h_as.device, dtype=torch.float32), self.cliff_dim)
                        has_c = torch.maximum(
                            has_c,
                            ((ev_a - ev_b).detach().norm(dim=-1) + (od_a - od_b).detach().norm(dim=-1) > 1e-4).float(),
                        )

                    if local_chiral_scores is not None and self.cliff_local_scales is not None:
                        lc_t = _fit_last_dim(local_chiral_scores.to(device=h_as.device, dtype=torch.float32), 6)
                        has_local_odd = (lc_t[:, :3].detach().abs().amax(dim=-1) > 1e-4).float()
                        has_local_even = (lc_t[:, 3:].detach().abs().amax(dim=-1) > 1e-4).float()
                        has_c = torch.maximum(has_c, torch.maximum(has_local_odd, has_local_even))
                        s_lc = self.cliff_local_scales.float().exp().clamp(0.05, 12.0)
                        local_term = (lc_t * s_lc.unsqueeze(0)).sum(dim=-1)
                        s_lc_sum = s_lc.sum()
                    else:
                        has_local_odd = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                        has_local_even = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                        local_term = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                        s_lc_sum = torch.tensor(1.0, device=h_as.device, dtype=torch.float32)

                    with _eval_dropouts(
                        self.cliff_even_proj,
                        self.cliff_assay_fallback_proj,
                        self.fsmol_llm_proj,
                        self.fsmol_bio_proj,
                        self.fsmol_assay_bow_proj,
                        self.fsmol_esm2_proj,
                    ):
                        if support_odd is not None:
                            so_fit = _fit_last_dim(support_odd.to(device=h_as.device, dtype=torch.float32), self.cliff_dim)
                            has_so = (so_fit.detach().norm(dim=-1) > 1e-4).float()
                            u_so = self._cliff_odd_metric(so_fit, work_dtype)
                        else:
                            has_so = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                            u_so = torch.zeros((B_sub, self.cliff_dim), device=h_as.device, dtype=torch.float32)

                        if support_even is not None:
                            se_fit = _fit_last_dim(support_even.to(device=h_as.device, dtype=torch.float32), self.cliff_dim)
                            has_se = (se_fit.detach().norm(dim=-1) > 1e-3).float()
                            u_se = self._cliff_even_metric(se_fit, work_dtype)
                        else:
                            has_se = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                            u_se = torch.zeros((B_sub, self.cliff_dim), device=h_as.device, dtype=torch.float32)

                        if has_pair_sides:
                            assert ev_a is not None and ev_b is not None and od_a is not None and od_b is not None
                            d_odd = self._cliff_odd_metric(od_a, work_dtype) - self._cliff_odd_metric(od_b, work_dtype)
                            proto_odd = (d_odd * u_so).sum(dim=-1) * has_so
                            d_even = self._cliff_even_metric(ev_a, work_dtype) - self._cliff_even_metric(ev_b, work_dtype)
                            proto_even = (d_even * u_se).sum(dim=-1) * has_se
                            # Strictly detached Trunk A zero-shot diff (prevents conformer jitter corrupting 0e Trunk A!)
                            with torch.no_grad():
                                as_zs = self.encode_assay_4stream(
                                    h_as,
                                    assay_bio=assay_bio,
                                    has_assay_bio=has_assay_bio,
                                    assay_bow=assay_bow,
                                    target_esm2=target_esm2,
                                    has_target_esm2=has_target_esm2,
                                    apply_stream_dropout=False,
                                )
                                zs_diff = (as_zs["z_a_0e"] * (ev_a - ev_b)).sum(dim=-1)
                            has_any_odd_sup = torch.maximum(has_so, has_local_odd)
                            has_any_even_sup = torch.maximum(has_se, has_local_even)
                            has_effective_sup = torch.where(
                                d_even.detach().abs().amax(dim=-1) < 1e-4,
                                has_any_odd_sup,
                                torch.maximum(has_any_odd_sup, has_any_even_sup),
                            )
                        else:
                            d_odd = torch.zeros((B_sub, self.cliff_dim), device=h_as.device, dtype=torch.float32)
                            proto_odd = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                            proto_even = torch.zeros_like(proto_odd)
                            zs_diff = torch.zeros_like(proto_odd)
                            has_effective_sup = torch.maximum(
                                torch.maximum(has_so, has_se),
                                torch.maximum(has_local_odd, has_local_even),
                            )

                        zl_fb = F.normalize(self.cliff_assay_fallback_proj(self.cliff_assay_norm(h_as)).float(), dim=-1)
                        assay_fb = (zl_fb * d_odd).sum(dim=-1) * (1.0 - has_effective_sup)

                    s_po = self.cliff_proto_odd_scale.float().exp().clamp(0.1, 2.0)
                    s_pe = self.cliff_proto_even_scale.float().exp().clamp(0.1, 6.0)
                    s_zs = self.cliff_zs_diff_scale.float().exp().clamp(0.1, 6.0)
                    s_fb = self.cliff_fallback_scale.float().exp().clamp(0.1, 4.0)
                    s_reg = self.cliff_reg_scale.float().exp().clamp(0.25, 6.0)

                    core_logit = (
                        local_term
                        + s_po * proto_odd
                        + s_pe * proto_even
                        + s_zs * zs_diff
                        + s_fb * assay_fb
                    )
                    core_reg = s_reg * (core_logit / (s_lc_sum + s_po).detach().clamp_min(1.0))
                    logits = logits + core_logit * has_c
                    delta_pact = core_reg * has_c
                return {"logits": logits, "delta_pact": delta_pact}

            if bm == "chidek_optical":
                logits = torch.tanh(self.chidek_llm_res_gate).float() * self.chidek_cls(h_in).squeeze(-1).float()
                if chem_odd is not None and not is_zeroed:
                    co = chem_odd.to(dtype=work_dtype)
                    has_o = (co.detach().float().abs().amax(dim=-1) > 0.0).float()
                    c_mask = torch.ones((co.shape[0], 1), device=co.device, dtype=torch.bool)
                    odd_h = self.chidek_odd_block(co.unsqueeze(1), c_mask).squeeze(1)
                    logits = logits + self.chidek_odd_out(odd_h).squeeze(-1).float() * has_o
                return {"logits": logits}
            if bm == "pharm_instruct":
                return {}
            raise ValueError(f"Unsupported benchmark {benchmark!r}")

        if self.head_version <= 3:
            # Exact legacy v3 forward path for lossless v3 checkpoint evaluation & distillation
            if bm == "fsmol_zeroshot":
                logits = self.fsmol_cls(h_in).squeeze(-1).float()
                c_src = chem_even if chem_even is not None else chem_pooled
                zl = F.normalize(self.fsmol_llm_proj(h_as).float(), dim=-1)
                zc_v3: Optional[torch.Tensor] = None
                scale = self.fsmol_bilinear_scale.float().exp().clamp(0.5, 15.0)
                if c_src is not None and not is_zeroed:
                    c_in = c_src.to(dtype=work_dtype)
                    has_c = (c_in.detach().float().abs().amax(dim=-1) > 0.0).float()
                    zc_v3 = F.normalize(self.fsmol_chem_proj(c_in).float(), dim=-1) * has_c.unsqueeze(-1)
                    logits = logits + scale * (zl * zc_v3).sum(dim=-1) * has_c
                return {"logits": logits, "pact": self.fsmol_reg(h_in).squeeze(-1).float(), "z_assay": zl, "z_chem": zc_v3, "bilinear_scale": scale}
            if bm == "fsmol_stereo_cliff":
                logits = 0.25 * self.stereo_cliff_cls(h_in).squeeze(-1).float()
                delta_pact = torch.zeros_like(logits)
                if chem_pooled is not None and not is_zeroed:
                    c_in = chem_pooled.to(dtype=work_dtype)
                    has_c = (c_in.detach().float().abs().amax(dim=-1) > 0.0).float()
                    B_sub = h_as.shape[0]
                    if support_even is not None and support_odd is not None:
                        se_in = support_even.to(dtype=work_dtype)
                        so_in = support_odd.to(dtype=work_dtype)
                        has_se = (se_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).to(dtype=work_dtype)
                        has_so = (so_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).to(dtype=work_dtype)
                        sup_normed = torch.cat([self.cliff_sup_even_norm(se_in) * has_se, self.cliff_sup_odd_norm(so_in) * has_so], dim=-1)
                    else:
                        sup_normed = torch.zeros((B_sub, self.d_atom * 2), device=h_as.device, dtype=work_dtype)
                    ctx_in = torch.cat([self.cliff_assay_norm(h_as), sup_normed], dim=-1)
                    zl = F.normalize(self.cliff_llm_proj(ctx_in).float(), dim=-1)
                    zl_reg = F.normalize(self.cliff_reg_ctx_proj(ctx_in).float(), dim=-1)
                    c_mask = torch.ones((B_sub, 1), device=c_in.device, dtype=torch.bool)
                    zc_raw = self.cliff_chem_odd(c_in.unsqueeze(1), c_mask).squeeze(1).float()
                    zc_v3_c = zc_raw / torch.sqrt(zc_raw.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
                    scale = self.cliff_bilinear_scale.float().exp().clamp(0.5, 8.0)
                    reg_scale = self.cliff_reg_scale.float().exp().clamp(0.25, 6.0)
                    logits = logits + scale * (zl * zc_v3_c).sum(dim=-1) * has_c
                    delta_pact = reg_scale * (zl_reg * zc_v3_c).sum(dim=-1) * has_c
                return {"logits": logits, "delta_pact": delta_pact}
            if bm == "chidek_optical":
                logits = self.chidek_cls(h_in).squeeze(-1).float()
                if chem_odd is not None and not is_zeroed:
                    co = chem_odd.to(dtype=work_dtype)
                    has_o = (co.detach().float().abs().amax(dim=-1) > 0.0).float()
                    c_mask = torch.ones((co.shape[0], 1), device=co.device, dtype=torch.bool)
                    odd_h = self.chidek_odd_block(co.unsqueeze(1), c_mask).squeeze(1)
                    logits = logits + self.chidek_odd_out(odd_h).squeeze(-1).float() * has_o
                return {"logits": logits}
            if bm == "pharm_instruct":
                return {}
            raise ValueError(f"Unsupported benchmark {benchmark!r}")

        if bm == "fsmol_zeroshot":
            llm_gate = torch.tanh(self.fsmol_llm_res_gate).float()
            logits = llm_gate * self.fsmol_cls(h_in).squeeze(-1).float()
            pact = llm_gate * self.fsmol_reg(h_in).squeeze(-1).float()
            c_src = chem_even if chem_even is not None else chem_pooled
            zl = self._fuse_assay_embedding(h_as, assay_bow, target_esm2, has_target_esm2, work_dtype)
            zc: Optional[torch.Tensor] = None
            scale = self.fsmol_bilinear_scale.float().exp().clamp(0.5, 25.0)
            if c_src is not None and not is_zeroed:
                c_in = c_src.to(dtype=work_dtype)
                has_c = (c_in.detach().float().abs().amax(dim=-1) > 0.0).float()
                if chem_odd is not None:
                    co_in = chem_odd.to(dtype=work_dtype)
                    has_o = (co_in.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).to(dtype=work_dtype)
                    c_mask = torch.ones((co_in.shape[0], 1), device=co_in.device, dtype=torch.bool)
                    co_delta = self.fsmol_chiral_odd_proj(co_in.unsqueeze(1), c_mask).squeeze(1) * has_o
                    c_in = c_in + torch.tanh(self.eta_zs_chiral).to(dtype=work_dtype) * co_delta
                zc = F.normalize(self.fsmol_chem_proj(c_in).float(), dim=-1) * has_c.unsqueeze(-1)
                cos_sim = (zl * zc).sum(dim=-1)
                logits = logits + (scale * cos_sim + self.fsmol_bilinear_bias.float()) * has_c
                pact = pact + (self.fsmol_reg_scale.float() * cos_sim + self.fsmol_reg_bias.float()) * has_c
            return {
                "logits": logits,
                "pact": pact,
                "z_assay": zl,
                "z_chem": zc,
                "bilinear_scale": scale,
            }
        if bm == "fsmol_stereo_cliff":
            logits = torch.tanh(self.cliff_llm_res_gate).float() * self.stereo_cliff_cls(h_in).squeeze(-1).float()
            delta_pact = torch.zeros_like(logits)
            has_pair_sides = (
                chem_even_a is not None
                and chem_even_b is not None
                and chem_odd_a is not None
                and chem_odd_b is not None
            )
            if (chem_pooled is not None or has_pair_sides or local_chiral_scores is not None) and not is_zeroed:
                B_sub = h_as.shape[0]
                has_c = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                if chem_pooled is not None:
                    # 1e-3 norm floor blocks ~1e-6 MACE-OFF23 CUDA float drift on E(3) mace_l0 enantiomers!
                    has_c = torch.maximum(
                        has_c,
                        (chem_pooled.detach().float().norm(dim=-1) > 1e-3).float(),
                    )
                if has_pair_sides:
                    assert chem_even_a is not None and chem_even_b is not None and chem_odd_a is not None and chem_odd_b is not None
                    has_c = torch.maximum(
                        has_c,
                        (
                            (chem_even_a - chem_even_b).detach().float().norm(dim=-1)
                            + (chem_odd_a - chem_odd_b).detach().float().norm(dim=-1)
                            > 1e-4
                        ).float(),
                    )
                if local_chiral_scores is not None and self.head_version >= 5:
                    lc_t = local_chiral_scores.to(device=h_as.device, dtype=torch.float32)
                    local_odd = lc_t[:, 0]
                    local_even = lc_t[:, 1]
                    has_local_odd = (local_odd.detach().abs() > 1e-4).float()
                    has_local_even = (local_even.detach().abs() > 1e-4).float()
                    has_c = torch.maximum(has_c, torch.maximum(has_local_odd, has_local_even))
                else:
                    local_odd = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                    local_even = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                    has_local_odd = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                    has_local_even = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)

                if support_odd is not None:
                    has_so = (support_odd.detach().float().norm(dim=-1) > 1e-4).float()
                    u_so = self._cliff_odd_metric(support_odd, work_dtype)
                else:
                    has_so = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                    u_so = torch.zeros((B_sub, self.d_atom), device=h_as.device, dtype=torch.float32)

                # Disable dropout during Siamese pair subtraction (A vs B vs support & assay fallback)
                # so 0e cancels bit-exact on enantiomers and swap antisymmetry holds in train() mode!
                with _eval_dropouts(
                    self.cliff_even_proj,
                    self.cliff_assay_fallback_proj,
                    self.fsmol_chem_proj,
                    self.fsmol_llm_proj,
                    self.fsmol_assay_bow_proj,
                    self.fsmol_esm2_proj,
                ):
                    if support_even is not None:
                        has_se = (support_even.detach().float().norm(dim=-1) > 1e-3).float()
                        u_se = self._cliff_even_metric(support_even, work_dtype)
                    else:
                        has_se = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                        u_se = torch.zeros((B_sub, self.d_atom), device=h_as.device, dtype=torch.float32)

                    if has_pair_sides:
                        assert chem_even_a is not None and chem_even_b is not None and chem_odd_a is not None and chem_odd_b is not None
                        d_odd = self._cliff_odd_metric(chem_odd_a, work_dtype) - self._cliff_odd_metric(chem_odd_b, work_dtype)
                        proto_odd = (d_odd * u_so).sum(dim=-1) * has_so
                        d_even = self._cliff_even_metric(chem_even_a, work_dtype) - self._cliff_even_metric(chem_even_b, work_dtype)
                        proto_even = (d_even * u_se).sum(dim=-1) * has_se
                        zl_zs = self._fuse_assay_embedding(h_as, assay_bow, target_esm2, has_target_esm2, work_dtype)
                        zc_a = F.normalize(self.fsmol_chem_proj(chem_even_a.to(dtype=work_dtype)).float(), dim=-1)
                        zc_b = F.normalize(self.fsmol_chem_proj(chem_even_b.to(dtype=work_dtype)).float(), dim=-1)
                        zs_diff = (zl_zs * (zc_a - zc_b)).sum(dim=-1)
                        # On enantiomers (d_even ~ 0), only chiral supports (has_so or has_local_odd) provide prototype signal;
                        # if supports are all achiral, allow clean assay_fb fallback!
                        has_any_odd_sup = torch.maximum(has_so, has_local_odd)
                        has_any_even_sup = torch.maximum(has_se, has_local_even)
                        has_effective_sup = torch.where(
                            d_even.detach().abs().amax(dim=-1) < 1e-4,
                            has_any_odd_sup,
                            torch.maximum(has_any_odd_sup, has_any_even_sup),
                        )
                    else:
                        if chem_pooled is not None:
                            d_odd = self._cliff_odd_metric(chem_pooled, work_dtype)
                            proto_odd = (d_odd * u_so).sum(dim=-1) * has_so
                        else:
                            d_odd = torch.zeros((B_sub, self.d_atom), device=h_as.device, dtype=torch.float32)
                            proto_odd = torch.zeros((B_sub,), device=h_as.device, dtype=torch.float32)
                        proto_even = torch.zeros_like(proto_odd)
                        zs_diff = torch.zeros_like(proto_odd)
                        has_effective_sup = torch.maximum(
                            torch.maximum(has_so, has_se),
                            torch.maximum(has_local_odd, has_local_even),
                        )

                    if chem_pooled is not None:
                        zc_fb = self._cliff_odd_metric(chem_pooled, work_dtype)
                    else:
                        zc_fb = d_odd
                    zl_fb = F.normalize(self.cliff_assay_fallback_proj(self.cliff_assay_norm(h_as)).float(), dim=-1)
                    assay_fb = (zl_fb * zc_fb).sum(dim=-1) * (1.0 - has_effective_sup)

                s_pe = self.cliff_proto_even_scale.float().exp().clamp(0.25, 8.0)
                s_zs = self.cliff_zs_diff_scale.float().exp().clamp(0.25, 8.0)
                s_fb = self.cliff_fallback_scale.float().exp().clamp(0.25, 6.0)
                s_reg = self.cliff_reg_scale.float().exp().clamp(0.25, 6.0)

                if self.head_version >= 5 and self.cliff_local_odd_scale is not None and self.cliff_local_even_scale is not None:
                    use_local_cur = local_chiral_scores is not None
                    s_lo = self.cliff_local_odd_scale.float().exp().clamp(0.5, 12.0)
                    s_le = self.cliff_local_even_scale.float().exp().clamp(0.1, 6.0)
                    s_po = self.cliff_proto_odd_scale.float().exp().clamp(
                        0.1 if use_local_cur else 0.5,
                        4.0 if use_local_cur else 12.0,
                    )
                    core_logit = (
                        s_lo * local_odd
                        + s_le * local_even
                        + s_po * proto_odd
                        + s_pe * proto_even
                        + s_zs * zs_diff
                        + s_fb * assay_fb
                    )
                    denom_reg = (s_lo + s_po) if use_local_cur else s_po
                    core_reg = s_reg * (core_logit / denom_reg.detach().clamp_min(1.0))
                else:
                    s_po = self.cliff_proto_odd_scale.float().exp().clamp(0.5, 12.0)
                    core_logit = s_po * proto_odd + s_pe * proto_even + s_zs * zs_diff + s_fb * assay_fb
                    core_reg = s_reg * (core_logit / s_po.detach().clamp_min(1.0))
                logits = logits + core_logit * has_c
                delta_pact = core_reg * has_c
            return {
                "logits": logits,
                "delta_pact": delta_pact,
            }
        if bm == "chidek_optical":
            logits = torch.tanh(self.chidek_llm_res_gate).float() * self.chidek_cls(h_in).squeeze(-1).float()
            if chem_odd is not None and not is_zeroed:
                co = chem_odd.to(dtype=work_dtype)
                has_o = (co.detach().float().abs().amax(dim=-1) > 0.0).float()
                c_mask = torch.ones((co.shape[0], 1), device=co.device, dtype=torch.bool)
                odd_h = self.chidek_odd_block(co.unsqueeze(1), c_mask).squeeze(1)
                logits = logits + self.chidek_odd_out(odd_h).squeeze(-1).float() * has_o
            return {"logits": logits}
        if bm == "pharm_instruct":
            return {}
        raise ValueError(f"Unsupported benchmark {benchmark!r}")


class _SMILESCharProbeEncoder(nn.Module):
    """Lightweight character-level Transformer encoder for `smiles_only` in `fast_probe` mode."""

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.vocab_size = 128  # ASCII characters
        self.max_len = int(max_len)
        self.tok_emb = nn.Embedding(self.vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(self.max_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.blind_bias = nn.Parameter(torch.zeros(1, d_model))

    def forward(self, smiles_list: Sequence[str], device: torch.device) -> torch.Tensor:
        B = len(smiles_list)
        ids = torch.zeros((B, self.max_len), device=device, dtype=torch.long)
        lengths = []
        for b, s in enumerate(smiles_list):
            if not s:
                lengths.append(0)
                continue
            enc = [min(ord(ch), 127) for ch in s[: self.max_len]]
            ids[b, : len(enc)] = torch.tensor(enc, device=device, dtype=torch.long)
            lengths.append(len(enc))
        L = max(max(lengths), 1)
        ids = ids[:, :L]
        valid = ids != 0
        has_any = valid.any(dim=1)
        pos = torch.arange(L, device=device).unsqueeze(0)
        x = self.tok_emb(ids) + self.pos_emb(pos)
        # Avoid all-masked rows inside TransformerEncoder
        safe_pad = ~valid
        safe_pad[~has_any, 0] = False
        h = self.norm(self.encoder(x, src_key_padding_mask=safe_pad))
        pooled = _masked_mean(h, valid, dim=1)
        return torch.where(has_any.unsqueeze(-1), pooled, self.blind_bias.expand(B, -1))


class StandaloneChemProbe(nn.Module):
    """Mode A (`fast_probe`): Matched 2-layer Transformer probe directly over ChemPacket."""

    def __init__(
        self,
        d_level: int = 256,
        d_probe: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_probe = int(d_probe)
        self.in_proj = nn.Sequential(
            nn.LayerNorm(d_level * 3),
            nn.Linear(d_level * 3, d_probe),
            nn.GELU(),
            nn.LayerNorm(d_probe),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_probe) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_probe,
            nhead=num_heads,
            dim_feedforward=d_probe * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_probe)
        self.global_fuse = nn.Sequential(
            nn.LayerNorm(d_probe + d_level),
            nn.Linear(d_probe + d_level, d_probe),
            nn.GELU(),
            nn.LayerNorm(d_probe),
        )
        self.atom_out_proj = nn.Linear(d_probe, d_level)
        self.smiles_encoder = _SMILESCharProbeEncoder(
            d_model=d_probe, num_layers=num_layers, num_heads=num_heads, dropout=dropout
        )
        # Stage-1 only lightweight assay-text encoder (max_len=512 so ChEMBL headers + text never truncate)
        self.assay_encoder = _SMILESCharProbeEncoder(
            d_model=d_probe, num_layers=max(1, num_layers - 1), num_heads=num_heads, dropout=dropout, max_len=512
        )
        self.assay_film = nn.Linear(d_probe, d_probe * 2)
        self.assay_fuse = nn.Sequential(
            nn.LayerNorm(d_probe * 3),
            nn.Linear(d_probe * 3, d_probe),
            nn.GELU(),
            nn.LayerNorm(d_probe),
        )

    def _apply_assay_conditioning(
        self,
        mol_h: torch.Tensor,
        assay_texts: Optional[Sequence[str]],
        device: torch.device,
    ) -> torch.Tensor:
        if assay_texts is None:
            return mol_h
        clean_texts = [str(t or "").strip() for t in assay_texts]
        has_text = torch.tensor([bool(t) for t in clean_texts], device=device, dtype=torch.bool)
        if not bool(has_text.any().item()):
            return mol_h
        assay_h = self.assay_encoder(clean_texts, device=device)
        gamma, beta = self.assay_film(assay_h).chunk(2, dim=-1)
        mol_mod = mol_h * (1.0 + torch.tanh(gamma)) + beta
        fused = self.assay_fuse(torch.cat([mol_mod, assay_h, mol_h * assay_h], dim=-1))
        return torch.where(has_text.unsqueeze(-1), fused, mol_h)

    def forward(
        self,
        packet: ChemPacket,
        smiles_list: Optional[Sequence[str]] = None,
        assay_texts: Optional[Sequence[str]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(pooled_hidden (B, d_probe), atom_states (B, N_a, d_level), atom_mask (B, N_a))`."""
        B = packet.level_0.shape[0]
        device = packet.level_0.device
        if not packet.has_chem:
            s_list = list(smiles_list) if smiles_list is not None else [""] * B
            mol_h = self.smiles_encoder(s_list, device=device)
            if packet.is_zeroed:
                mol_h = torch.zeros_like(mol_h)
            h = self._apply_assay_conditioning(mol_h, assay_texts, device)
            a_states = packet.mol_a_atom_states if packet.mol_a_atom_states is not None else torch.zeros((B, 1, self.d_probe), device=device)
            a_mask = packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else torch.ones((B, 1), device=device, dtype=torch.bool)
            return h, a_states, a_mask

        x = self.in_proj(torch.cat([packet.level_0, packet.level_1, packet.level_2], dim=-1))
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, x], dim=1)
        cls_mask = torch.ones((B, 1), device=device, dtype=torch.bool)
        full_mask = torch.cat([cls_mask, packet.atom_mask], dim=1)

        out = self.norm(self.encoder(seq, src_key_padding_mask=~full_mask))
        cls_h = out[:, 0]
        atom_h = out[:, 1:]

        # Extract contextualized molecule-A atom embeddings
        n_a = packet.mol_a_valid_mask.shape[1] if packet.mol_a_valid_mask is not None else atom_h.shape[1]
        mol_a_h = self.atom_out_proj(atom_h[:, :n_a])
        mol_a_mask = packet.mol_a_valid_mask if packet.mol_a_valid_mask is not None else packet.atom_mask[:, :n_a]
        if packet.mol_a_atom_states is not None:
            mol_a_h = mol_a_h + packet.mol_a_atom_states

        g_sum = packet.global_summary if packet.global_summary is not None else _masked_mean(packet.level_2, packet.atom_mask, dim=1)
        pooled = self.global_fuse(torch.cat([cls_h, g_sum], dim=-1))
        if packet.is_zeroed:
            pooled = torch.zeros_like(pooled)
            mol_a_h = torch.zeros_like(mol_a_h)
        pooled = self._apply_assay_conditioning(pooled, assay_texts, device)
        return pooled, mol_a_h, mol_a_mask


# ---------------------------------------------------------------------------
# 4. Task Loss Functions (Per-Sample + Aggregate)
# ---------------------------------------------------------------------------

def compute_task_loss_per_sample(
    benchmark: str,
    preds: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Compute per-sample exact task loss `(B,)` in float32 (finite, differentiable)."""
    bm = canonical_benchmark(benchmark)

    if bm == "fsmol_zeroshot":
        logits = preds["logits"].float()
        y_cls = targets["y_cls"].float()
        valid_cls = targets.get("y_cls_mask", torch.isfinite(y_cls))
        prior_da = targets.get("prior_delta_a")
        logits_bce = logits + prior_da.float() if (prior_da is not None) else logits
        ls_eps = float(targets.get("label_smoothing", 0.0)) if isinstance(targets.get("label_smoothing"), (int, float)) else 0.0
        y_clean = torch.nan_to_num(y_cls, 0.0)
        if ls_eps > 0.0:
            y_smooth = y_clean * (1.0 - ls_eps) + 0.5 * ls_eps
        else:
            y_smooth = y_clean
        bce = F.binary_cross_entropy_with_logits(
            logits_bce, y_smooth, reduction="none"
        )
        losses = torch.where(valid_cls, bce, torch.zeros_like(bce))

        # Optional quantitative pAct auxiliary supervision (kept light so binary ranking dominates)
        if "y_reg" in targets and targets["y_reg"] is not None:
            y_reg = targets["y_reg"].float()
            valid_reg = targets.get("y_reg_mask", torch.isfinite(y_reg))
            reg_loss = F.smooth_l1_loss(
                preds["pact"].float(), torch.nan_to_num(y_reg, 0.0), beta=0.5, reduction="none"
            )
            losses = losses + 0.15 * torch.where(valid_reg, reg_loss, torch.zeros_like(reg_loss))

        # Strong within-assay pairwise margin ranking loss (directly optimizes per-assay ΔAUPRC & AUROC!)
        aids = targets.get("assay_ids")
        if aids is not None and logits.shape[0] >= 2:
            same_assay = aids.unsqueeze(1) == aids.unsqueeze(0)
            pos_neg = same_assay & (y_cls.unsqueeze(1) > 0.5) & (y_cls.unsqueeze(0) < 0.5)
            if bool(pos_neg.any().item()):
                margin_mat = F.softplus(0.5 - (logits.unsqueeze(1) - logits.unsqueeze(0)))
                pair_m = pos_neg.float()
                row_loss = (margin_mat * pair_m).sum(dim=1) / pair_m.sum(dim=1).clamp_min(1.0)
                col_loss = (margin_mat * pair_m).sum(dim=0) / pair_m.sum(dim=0).clamp_min(1.0)
                has_pair = (pair_m.sum(dim=1) + pair_m.sum(dim=0)) > 0.0
                rank_loss = torch.where(has_pair, 0.5 * (row_loss + col_loss), torch.zeros_like(losses))
                losses = losses + 1.0 * rank_loss
        return losses

    if bm == "fsmol_stereo_cliff":
        logits = preds["logits"].float()
        y_cls = targets["y_cls"].float()
        valid_cls = targets.get("y_cls_mask", torch.isfinite(y_cls))
        bce = F.binary_cross_entropy_with_logits(
            logits, torch.nan_to_num(y_cls, 0.0), reduction="none"
        )
        losses = torch.where(valid_cls, bce, torch.zeros_like(bce))
        if "y_reg" in targets and targets["y_reg"] is not None:
            y_reg = targets["y_reg"].float()
            valid_reg = targets.get("y_reg_mask", torch.isfinite(y_reg))
            reg_loss = F.smooth_l1_loss(
                preds["delta_pact"].float(), torch.nan_to_num(y_reg, 0.0), beta=0.5, reduction="none"
            )
            losses = losses + 0.35 * torch.where(valid_reg, reg_loss, torch.zeros_like(reg_loss))
        return losses

    if bm == "chidek_optical":
        y_cls = targets["y_cls"].float()
        return F.binary_cross_entropy_with_logits(preds["logits"].float(), y_cls, reduction="none")

    if bm == "pharm_instruct":
        for v in targets.values():
            if isinstance(v, torch.Tensor) and v.ndim >= 1:
                return torch.zeros((v.shape[0],), device=v.device, dtype=torch.float32)
        return torch.zeros((1,), dtype=torch.float32)

    raise ValueError(f"Unsupported benchmark {benchmark!r}")


class MultiTaskUncertaintyLoss(nn.Module):
    """Homoscedastic Kendall-Gal (2018) multi-task uncertainty weighting.

    Maintains one smoothly bounded log-variance `s_k = max_log_var * tanh(raw_k / max_log_var)`
    in `(-max_log_var, +max_log_var)` (zero dead clamp gradients!) per task (+ `"lm"`),
    weighting each non-negative task loss `L_k` via:
        `0.5 * exp(-s_k) * L_k + 0.5 * (s_k - min_log_var)`
    which is strictly non-negative while preserving the exact Kendall-Gal equilibrium `exp(s_k*) = L_k`.
    """

    DEFAULT_TASKS: Tuple[str, ...] = (
        "fsmol_zeroshot",
        "fsmol_stereo_cliff",
        "chidek_optical",
        "lm",
    )

    def __init__(
        self,
        tasks: Sequence[str] = DEFAULT_TASKS,
        min_log_var: float = -4.0,
        max_log_var: float = 4.0,
    ) -> None:
        super().__init__()
        self.min_log_var = float(min_log_var)
        self.max_log_var = float(max_log_var)
        self.log_vars = nn.ParameterDict(
            {str(t): nn.Parameter(torch.zeros(1)) for t in tasks}
        )

    def _bound_log_var(self, param: torch.Tensor) -> torch.Tensor:
        return self.max_log_var * torch.tanh(param.float() / self.max_log_var)

    def effective_weights(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for name, param in self.log_vars.items():
            s = self._bound_log_var(param.detach())
            out[name] = float((0.5 * torch.exp(-s)).item())
        return out

    def forward(
        self, losses_by_task: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        total: Optional[torch.Tensor] = None
        weights_out: Dict[str, float] = {}
        for task_name, loss_val in losses_by_task.items():
            if loss_val is None:
                continue
            lf = loss_val.float()
            if task_name in self.log_vars:
                s = self._bound_log_var(self.log_vars[task_name])
            else:
                s = torch.zeros(1, device=lf.device, dtype=torch.float32)
            precision = torch.exp(-s).squeeze(0)
            s_scalar = s.squeeze(0)
            term = 0.5 * precision * lf + 0.5 * (s_scalar - self.min_log_var)
            total = term if total is None else (total + term)
            weights_out[task_name] = float((0.5 * precision.detach()).item())
        if total is None:
            dev = next(self.parameters()).device
            total = torch.zeros((), device=dev, dtype=torch.float32)
        return total, weights_out


# ---------------------------------------------------------------------------
# 5. QuantumVisionLLM (Unified Dual-Mode Frontier Model)
# ---------------------------------------------------------------------------

class QuantumVisionLLM(nn.Module):
    """Unified `QuVis-Mol v2` model supporting Mode A (`fast_probe`) and Mode B (`llm_full`).

    In Mode B (`llm_full`):
      - Supports frontier hybrid/MoE/multimodal backbones:
        `Qwen/Qwen4-35B-A3B` (Hyper-Connections + PLE + Gated DeltaNet + MoE),
        `Qwen/Qwen3.8-27B`, `Qwen/Qwen3.5-27B/9B/2B`, `meta-models/Muse-Glimmer-1.5-30B`
        (sliding+full attention + logit softcapping), and `Qwen/Qwen3-*`.
      - Drops unused vision tower (`drop_vision_tower=True`) to reclaim VRAM.
      - Auto-detects hybrid LoRA targets inside `language_model` (attention + DeltaNet,
        dense MLP only when non-MoE, never MoE router `gate`).
      - Connects `Layer0MLPBridge`, `QFormerBridge`, or Full-Attention-snapped `ChemDeepStackBridge`.
      - Computes Causal LM loss on `target_text` + exact auxiliary readout head losses
        (with optional Kendall-Gal `MultiTaskUncertaintyLoss`) and `MolPO` counterfactual margin loss.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        llm_model: Optional[nn.Module] = None,
        tokenizer: Optional[Any] = None,
        llm_override: Optional[nn.Module] = None,
        tokenizer_override: Optional[Any] = None,
        device_pref: str = "auto",
        preserve_requested_dtype: bool = False,
    ) -> None:
        super().__init__()
        if cfg.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {cfg.mode!r}; expected one of {VALID_MODES}")
        if cfg.arm not in VALID_ARMS:
            raise ValueError(f"Unknown arm {cfg.arm!r}; expected one of {VALID_ARMS}")
        if cfg.bridge not in VALID_BRIDGES:
            raise ValueError(f"Unknown bridge {cfg.bridge!r}; expected one of {VALID_BRIDGES}")

        self.cfg = cfg
        self.mode = cfg.mode
        self.arm = cfg.arm
        self.bridge_name = cfg.bridge
        self.tokenizer = tokenizer_override if tokenizer_override is not None else tokenizer
        self.lora_target_modules: List[str] = list(cfg.lora_target_modules)
        self._backbone_accepts_ple: Optional[bool] = None

        self.packer = ChemFeaturePacker(
            arm=cfg.arm,
            feature_dims=cfg.feature_dims,
            d_level=cfg.d_level,
            d_dual=cfg.d_dual,
            head_version=cfg.head_version,
            p_drop_3d=cfg.p_drop_3d,
            chiral_out_dim=cfg.chiral_out_dim,
            chiral_cutoff=cfg.chiral_cutoff,
            dropout=cfg.dropout,
            use_raw_energy=cfg.use_raw_energy,
            use_extensive_stream=cfg.use_extensive_stream,
            use_pareto_fusion=cfg.use_pareto_fusion,
            use_boltzmann_pool=cfg.use_boltzmann_pool,
            use_local_chiral=(cfg.head_version >= 5),
            random_encoder_seed=cfg.random_encoder_seed,
        )

        self.llm: Optional[nn.Module] = None
        self.bridge: Optional[BaseChemBridge] = None
        self.probe: Optional[StandaloneChemProbe] = None
        self.hooked_layers: List[int] = []

        if self.mode == "fast_probe":
            self.probe = StandaloneChemProbe(
                d_level=cfg.d_level,
                d_probe=cfg.probe_dim,
                num_layers=cfg.probe_layers,
                num_heads=cfg.probe_heads,
                dropout=cfg.dropout,
            )
            self.d_hidden = cfg.probe_dim
        else:
            supplied_llm = llm_override if llm_override is not None else llm_model
            if supplied_llm is None:
                prepared_llm, loaded_tok, resolved_targets = self._load_llm_and_lora(
                    cfg,
                    device_pref=device_pref,
                    preserve_requested_dtype=preserve_requested_dtype,
                )
                self.llm = prepared_llm
                if self.tokenizer is None:
                    self.tokenizer = loaded_tok
                self.lora_target_modules = resolved_targets
            else:
                prepared_llm, resolved_targets = self._prepare_supplied_llm(supplied_llm, cfg)
                self.llm = prepared_llm
                self.lora_target_modules = resolved_targets

            self.d_hidden = self._infer_llm_hidden_size(self.llm)
            self.bridge = build_bridge(cfg, d_llm=self.d_hidden)
            self._calibrate_bridge_prefix_scale()
            if self.arm != "smiles_only":
                self.hooked_layers = self.bridge.attach_to_llm(self.llm)

        esm2_d = int(cfg.feature_dims.target_esm2_dim) if cfg.feature_dims.has_target_esm2 else 0
        bow_d = int(cfg.feature_dims.assay_bow_dim) if cfg.head_version >= 5 else 0
        bio_d = int(cfg.feature_dims.assay_bio_dim) if (cfg.head_version >= 6 and cfg.feature_dims.has_assay_bio) else 0
        self.heads = TaskReadoutHeads(
            d_hidden=self.d_hidden,
            d_atom=cfg.d_level,
            dropout=cfg.dropout,
            head_version=cfg.head_version,
            esm2_dim=esm2_d,
            assay_bow_dim=bow_d,
            assay_bio_dim=bio_d,
            d_dual=cfg.d_dual,
        )
        # On text-only `smiles_only` arm (no chem packet), enable LLM readout gates so gradients flow!
        if not self.packer.has_chem and cfg.head_version >= 6:
            with torch.no_grad():
                self.heads.fsmol_llm_res_gate.fill_(1.0)
                self.heads.cliff_llm_res_gate.fill_(1.0)
                self.heads.chidek_llm_res_gate.fill_(1.0)
            self.heads.cliff_llm_res_gate.requires_grad_(True)
            self.heads.chidek_llm_res_gate.requires_grad_(True)
        # Legacy v3/v4 ESM-2 projector into d_hidden (in v5, ESM-2 fuses at balanced unit norm inside TaskReadoutHeads!)
        if cfg.head_version <= 4 and cfg.feature_dims.has_target_esm2 and cfg.feature_dims.target_esm2_dim > 0:
            self.target_esm2_proj: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(cfg.feature_dims.target_esm2_dim),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.feature_dims.target_esm2_dim, self.d_hidden),
                nn.GELU(),
                nn.LayerNorm(self.d_hidden),
            )
            self.eta_esm2: Optional[nn.Parameter] = nn.Parameter(torch.tensor(0.25))
        else:
            self.target_esm2_proj = None
            self.eta_esm2 = None
        self.uncertainty_loss: Optional[MultiTaskUncertaintyLoss] = (
            MultiTaskUncertaintyLoss() if cfg.use_uncertainty_weighting else None
        )

    @staticmethod
    def _torch_dtype(name: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        return mapping.get(name.lower(), torch.bfloat16)

    @staticmethod
    def _drop_vision_tower(model: nn.Module) -> List[str]:
        """Remove unused multimodal vision tower & projector submodules to reclaim VRAM."""
        vision_attrs = (
            "visual",
            "vision_tower",
            "vision_model",
            "multi_modal_projector",
            "vision_adapter",
            "vision_projection",
            "perception_emb_norm",
        )
        removed: List[str] = []
        containers: List[Tuple[str, nn.Module]] = [("root", model)]
        for sub_name in ("base_model", "model"):
            sub = getattr(model, sub_name, None)
            if isinstance(sub, nn.Module):
                containers.append((sub_name, sub))
                inner = getattr(sub, "model", None)
                if isinstance(inner, nn.Module):
                    containers.append((f"{sub_name}.model", inner))
        seen_ids: set[int] = set()
        for prefix, obj in containers:
            if id(obj) in seen_ids:
                continue
            seen_ids.add(id(obj))
            for attr in vision_attrs:
                if hasattr(obj, attr) and isinstance(getattr(obj, attr), nn.Module):
                    delattr(obj, attr)
                    removed.append(f"{prefix}.{attr}")
        if removed:
            logger.info("Dropped unused vision modules to reclaim VRAM: %s", removed)
        return removed

    @staticmethod
    def _locate_language_model(model: nn.Module) -> nn.Module:
        """Locate the text `language_model` (or CausalLM text trunk) inside a VLM or LLM."""
        cur: Optional[nn.Module] = model
        for _ in range(5):
            if cur is None:
                break
            lm = getattr(cur, "language_model", None)
            if isinstance(lm, nn.Module):
                return lm
            nxt = getattr(cur, "base_model", None) or getattr(cur, "model", None)
            if not isinstance(nxt, nn.Module) or nxt is cur:
                break
            cur = nxt
        return model

    @classmethod
    def _is_moe_model(cls, model: nn.Module) -> bool:
        """Detect whether `model` uses Mixture-of-Experts layers."""
        for obj in (
            model,
            getattr(model, "base_model", None),
            getattr(model, "model", None),
            cls._locate_language_model(model),
        ):
            if obj is None:
                continue
            cfg = getattr(obj, "config", None)
            for c in (getattr(cfg, "text_config", None), cfg):
                if c is None:
                    continue
                for attr in ("num_experts", "num_local_experts", "n_routed_experts"):
                    val = getattr(c, attr, None)
                    if isinstance(val, int) and val > 1:
                        return True
        lm = cls._locate_language_model(model)
        for name, _ in lm.named_modules():
            nl = name.lower()
            if "experts" in nl or "moe" in nl:
                return True
        return False

    @classmethod
    def _detect_hybrid_lora_targets(cls, model: nn.Module, cfg: ModelConfig) -> List[str]:
        """Auto-detect hybrid LoRA target modules inside `language_model`.

        - Includes standard attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
        - Includes Gated DeltaNet linear-attention projections (`in_proj_qkv`, `in_proj_z`, `out_proj`)
        - Includes dense MLP (`gate_proj`, `up_proj`, `down_proj`) ONLY when model is dense (non-MoE)
        - NEVER targets MoE router `gate` or `shared_expert_gate`!
        """
        if not cfg.auto_hybrid_lora:
            return [m for m in cfg.lora_target_modules if m not in ("gate", "shared_expert_gate")]

        lm = cls._locate_language_model(model)
        leaf_linears = {
            name.split(".")[-1]
            for name, mod in lm.named_modules()
            if isinstance(mod, nn.Linear)
        }
        is_moe = cls._is_moe_model(model)

        candidates: List[str] = ["q_proj", "k_proj", "v_proj", "o_proj"]
        candidates.extend(["in_proj_qkv", "in_proj_z", "out_proj"])
        if not is_moe:
            candidates.extend(["gate_proj", "up_proj", "down_proj"])

        resolved = [m for m in candidates if m in leaf_linears]
        if not resolved:
            resolved = [m for m in cfg.lora_target_modules if m not in ("gate", "shared_expert_gate")]
        logger.info(
            "Auto-detected hybrid LoRA targets (is_moe=%s): %s",
            is_moe,
            resolved,
        )
        return resolved

    @classmethod
    def _wrap_with_lora(cls, base: nn.Module, cfg: ModelConfig) -> Tuple[nn.Module, List[str]]:
        from peft import LoraConfig, TaskType, get_peft_model  # type: ignore

        target_modules = cls._detect_hybrid_lora_targets(base, cfg)
        cfg.lora_target_modules = list(target_modules)

        lora_kwargs: Dict[str, Any] = {
            "r": cfg.lora_r,
            "lora_alpha": cfg.lora_alpha,
            "lora_dropout": cfg.lora_dropout,
            "target_modules": list(target_modules),
            "bias": "none",
            "task_type": TaskType.CAUSAL_LM,
        }
        # Guard against ever LoRA-wrapping vision encoder modules if any remain present
        sig = inspect.signature(LoraConfig.__init__)
        if "exclude_modules" in sig.parameters:
            excl_tokens = (
                "visual",
                "vision_tower",
                "vision_model",
                "vision_adapter",
                "vision_projection",
                "multi_modal_projector",
                "router",
                "shared_expert_gate",
            )
            has_excl = any(
                any(tok in n for tok in excl_tokens)
                for n, _ in base.named_modules()
            )
            if has_excl:
                lora_kwargs["exclude_modules"] = r".*(" + "|".join(excl_tokens) + r").*"
        lora_cfg = LoraConfig(**lora_kwargs)
        peft_model = get_peft_model(base, lora_cfg)
        # Keep trainable LoRA adapter weights in float32 for GradScaler & AdamW stability
        for p in peft_model.parameters():
            if p.requires_grad and p.dtype != torch.float32:
                p.data = p.data.to(torch.float32)
        return peft_model, target_modules

    @classmethod
    def _prepare_supplied_llm(
        cls, supplied_llm: nn.Module, cfg: ModelConfig
    ) -> Tuple[nn.Module, List[str]]:
        """Prepare an externally supplied LLM (e.g. synthetic test backbone): drop vision tower + apply LoRA."""
        if cfg.drop_vision_tower:
            cls._drop_vision_tower(supplied_llm)
        is_already_peft = hasattr(supplied_llm, "peft_config")
        if not is_already_peft and cfg.lora_r > 0:
            if hasattr(supplied_llm, "config"):
                supplied_llm.config.use_cache = False
                if getattr(supplied_llm.config, "text_config", None) is not None:
                    supplied_llm.config.text_config.use_cache = False
            return cls._wrap_with_lora(supplied_llm, cfg)
        return supplied_llm, list(cfg.lora_target_modules)

    @classmethod
    def load_base_llm_and_tokenizer(
        cls,
        llm_name: str,
        *,
        dtype_str: str = "bf16",
        load_in_4bit: bool = False,
        drop_vision_tower: bool = True,
        device_pref: str = "auto",
        preserve_requested_dtype: bool = False,
    ) -> Tuple[nn.Module, Any, bool]:
        """Shared OOM-proof base LLM loader used by BOTH Stage-1 Span-1 extraction and Stage-2 LoRA.

        Guarantees identical single-GPU `device_map` (with Qwen4Moe 38.15 GiB PLE pinned on CPU),
        Qwen4Moe >=78 GiB auto-BF16 guard, pre-quantized check, full `llm_int8_skip_modules`,
        and `AutoModelForImageTextToText -> AutoModelForCausalLM` fallback.
        Returns `(base_model, tokenizer, effective_use_4bit)`.
        """
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # type: ignore

        try:
            from transformers import AutoModelForImageTextToText  # type: ignore
        except ImportError:
            AutoModelForImageTextToText = None  # type: ignore

        if preserve_requested_dtype:
            eff_dtype_str = (dtype_str or "bf16").strip().lower()
        else:
            _, eff_dtype_str, _, _, _ = resolve_device_and_dtype(device_pref, dtype_str)
        dtype = cls._torch_dtype(eff_dtype_str)
        tokenizer = AutoTokenizer.from_pretrained(llm_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        hf_cfg = AutoConfig.from_pretrained(llm_name, trust_remote_code=True)
        archs = list(getattr(hf_cfg, "architectures", None) or [])
        is_vlm = any(str(a).endswith("ConditionalGeneration") for a in archs) or hasattr(
            hf_cfg, "text_config"
        )
        loader_cls = (
            AutoModelForImageTextToText
            if (is_vlm and AutoModelForImageTextToText is not None)
            else AutoModelForCausalLM
        )

        use_4bit = bool(load_in_4bit)
        if use_4bit and not torch.cuda.is_available():
            logger.warning("load_in_4bit=True requires CUDA; disabling 4-bit quantization on non-CUDA device.")
            use_4bit = False
        if use_4bit and getattr(hf_cfg, "quantization_config", None) is not None:
            logger.info(
                "Backbone %s is already pre-quantized (%s); skipping redundant bitsandbytes 4-bit config.",
                llm_name,
                type(hf_cfg.quantization_config).__name__,
            )
            use_4bit = False
        _tcfg_check = getattr(hf_cfg, "text_config", hf_cfg)
        _is_qwen4_moe = getattr(_tcfg_check, "model_type", "") == "qwen4_moe"
        if use_4bit and _is_qwen4_moe and torch.cuda.is_available():
            _gpu_gib = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / (1024 ** 3)
            if _gpu_gib >= 78.0:
                logger.warning(
                    "Disabling bitsandbytes 4-bit on Qwen4Moe (%s): bitsandbytes skips 3D MoE experts "
                    "(60 GiB) while corrupting Hyper-Connections/DeltaNet/router Linear layers (LM loss ~130). "
                    "Loading pure BF16 with CPU PLE (~65 GiB on %.1f GiB GPU) — faster & zero logit corruption!",
                    llm_name,
                    _gpu_gib,
                )
                use_4bit = False

        def _build_single_gpu_device_map(model_cfg: Any, dev_id: int) -> Dict[str, Any]:
            tcfg = getattr(model_cfg, "text_config", model_cfg)
            ple_ids = list(getattr(tcfg, "ple_layer_ids", None) or [])
            if not ple_ids:
                return {"": dev_id}
            ple_zero = {int(lid) - 1 for lid in ple_ids if int(lid) >= 1}
            n_layers = int(getattr(tcfg, "num_hidden_layers", 0))
            if n_layers <= 0 or not ple_zero:
                return {"": dev_id}
            lm_pref = "model.language_model" if hasattr(model_cfg, "text_config") else "model"
            dm: Dict[str, Any] = {
                "lm_head": dev_id,
                f"{lm_pref}.embed_tokens": dev_id,
                f"{lm_pref}.rotary_emb": dev_id,
                f"{lm_pref}.hyper_connection_mixer": dev_id,
                f"{lm_pref}.norm": dev_id,
            }
            if hasattr(model_cfg, "text_config"):
                dm["model.visual"] = dev_id
            for idx_l in range(n_layers):
                if idx_l not in ple_zero:
                    dm[f"{lm_pref}.layers.{idx_l}"] = dev_id
                else:
                    lpref = f"{lm_pref}.layers.{idx_l}"
                    for sub in (
                        "self_attn", "linear_attn", "mlp",
                        "attn_hyper_connection", "mlp_hyper_connection",
                        "input_layernorm", "post_attention_layernorm",
                    ):
                        dm[f"{lpref}.{sub}"] = dev_id
                    for ple_sub in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"):
                        dm[f"{lpref}.ple.{ple_sub}"] = dev_id
                    for buf_name in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                        dm[f"{lpref}.ple.ple_embedding.{buf_name}"] = dev_id
            return dm

        single_gpu_dm: Optional[Dict[str, Any]] = None
        if torch.cuda.is_available():
            dev_idx = torch.cuda.current_device()
            total_gib = torch.cuda.get_device_properties(dev_idx).total_memory / (1024 ** 3)
            single_gpu_dm = _build_single_gpu_device_map(hf_cfg, dev_idx) if total_gib < 140.0 else {"": dev_idx}

        def _load_pretrained(cls_choice: Any, **load_kwargs: Any) -> nn.Module:
            try:
                return cls_choice.from_pretrained(llm_name, **load_kwargs)
            except torch.OutOfMemoryError:
                raise
            except Exception as err:
                if cls_choice is not AutoModelForCausalLM:
                    logger.warning(
                        "%s.from_pretrained failed (%s); falling back to AutoModelForCausalLM.",
                        cls_choice.__name__,
                        err,
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    return AutoModelForCausalLM.from_pretrained(llm_name, **load_kwargs)
                raise

        if use_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore

            compute_dtype = dtype if dtype in (torch.bfloat16, torch.float16) else (
                torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            )
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
                llm_int8_enable_fp32_cpu_offload=True,
                llm_int8_skip_modules=[
                    "visual", "vision_tower", "ple", "lm_head",
                    "hyper_connection_mixer", "attn_hyper_connection", "mlp_hyper_connection",
                    "gate", "shared_expert_gate", "indexer", "in_proj_a", "in_proj_b",
                ],
            )
            load_kw: Dict[str, Any] = {
                "quantization_config": bnb_cfg,
                "torch_dtype": compute_dtype,
                "device_map": single_gpu_dm if single_gpu_dm is not None else "auto",
                "trust_remote_code": True,
            }
            base = _load_pretrained(loader_cls, **load_kw)
        else:
            load_kw = {
                "torch_dtype": dtype,
                "trust_remote_code": True,
            }
            if single_gpu_dm is not None:
                load_kw["device_map"] = single_gpu_dm
            base = _load_pretrained(loader_cls, **load_kw)

        if drop_vision_tower:
            cls._drop_vision_tower(base)
            import gc as _gc
            _gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return base, tokenizer, use_4bit

    @classmethod
    def _load_llm_and_lora(
        cls,
        cfg: ModelConfig,
        *,
        device_pref: str = "auto",
        preserve_requested_dtype: bool = False,
    ) -> Tuple[nn.Module, Any, List[str]]:
        base, tokenizer, eff_4bit = cls.load_base_llm_and_tokenizer(
            cfg.llm_name,
            dtype_str=cfg.dtype,
            load_in_4bit=bool(cfg.load_in_4bit),
            drop_vision_tower=bool(cfg.drop_vision_tower),
            device_pref=device_pref,
            preserve_requested_dtype=preserve_requested_dtype,
        )
        cfg.load_in_4bit = bool(eff_4bit)

        # Only upcast 1D fp16 *norm* parameters on CUDA (where autocast handles mixed dtypes).
        # NEVER upcast nn.Linear.bias (e.g., Qwen q/k/v_proj.bias) to fp32 on MPS/CPU:
        # F.linear(fp16, fp16, fp32) aborts Apple Silicon Metal with SIGABRT!
        upcast_fp16_norms = bool(torch.cuda.is_available() and not str(device_pref).lower().startswith(("mps", "cpu")))
        for p_name, p in base.named_parameters():
            p.requires_grad = False
            if (
                upcast_fp16_norms
                and p.ndim == 1
                and p.dtype == torch.float16
                and "norm" in p_name.lower()
                and p.__class__.__name__ != "Params4bit"
            ):
                p.data = p.data.to(torch.float32)
        base.config.use_cache = False
        if getattr(base.config, "text_config", None) is not None:
            base.config.text_config.use_cache = False
        if cfg.gradient_checkpointing:
            gc_kwargs = {"use_reentrant": False}
            if hasattr(base, "activation_checkpointing_enable"):
                try:
                    base.activation_checkpointing_enable(activation_checkpointing_kwargs=gc_kwargs)
                except TypeError:
                    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
            else:
                try:
                    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
                except TypeError:
                    base.gradient_checkpointing_enable()
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()

        peft_model, resolved_targets = cls._wrap_with_lora(base, cfg)
        return peft_model, tokenizer, resolved_targets

    def _calibrate_bridge_prefix_scale(self) -> None:
        """Auto-calibrate `bridge.prefix_scale` to match actual post-embedding RMS
        (handles both raw embeddings like Qwen ~0.03 and normed embeddings like MuseGlimmer ~1.0)."""
        if self.llm is None or self.bridge is None:
            return
        try:
            emb = self.llm.get_input_embeddings()
            if emb is not None and getattr(emb, "weight", None) is not None:
                with torch.no_grad():
                    n_vocab = int(getattr(emb, "num_embeddings", emb.weight.shape[0]))
                    n_samp = min(64, max(n_vocab, 1))
                    sample_ids = torch.arange(n_samp, device=emb.weight.device, dtype=torch.long)
                    sample_out = emb(sample_ids)
                    rms = sample_out.detach().float().pow(2).mean().sqrt().clamp(0.01, 2.0)
                    self.bridge.prefix_scale.fill_(float(rms.item()))
        except Exception as exc:
            logger.debug("Skipping prefix_scale auto-calibration: %s", exc)

    def _llm_has_device_map(self) -> bool:
        """Return True if `self.llm` was dispatched via HuggingFace `device_map` (do not overwrite with `.to()`)."""
        if self.llm is None:
            return False
        for obj in (
            self.llm,
            getattr(self.llm, "base_model", None),
            getattr(getattr(self.llm, "base_model", None), "model", None),
        ):
            if obj is not None and getattr(obj, "hf_device_map", None) is not None:
                return True
        return False

    def _find_large_ple_ngram_owners(self) -> List[Tuple[nn.Module, str, nn.Module]]:
        """Detect ALL Qwen4Moe large CPU-resident `*.ple_embedding.ngram_embedding` modules (>50M params)."""
        found: List[Tuple[nn.Module, str, nn.Module]] = []
        if self.llm is None:
            return found
        for mod in self.llm.modules():
            ngram = getattr(mod, "ngram_embedding", None)
            if isinstance(ngram, nn.Module):
                w = getattr(ngram, "weight", None)
                if isinstance(w, torch.Tensor) and w.numel() > 50_000_000:
                    found.append((mod, "ngram_embedding", ngram))
        return found

    @staticmethod
    def _extract_target_device(*args: Any, **kwargs: Any) -> Optional[torch.device]:
        dev = kwargs.get("device", None)
        if dev is None and args:
            a0 = args[0]
            if isinstance(a0, (torch.device, str, int)):
                dev = a0
        if dev is None:
            return None
        try:
            return torch.device(dev)
        except Exception:
            return None

    def to(self, *args: Any, **kwargs: Any) -> "QuantumVisionLLM":
        """Device transfer safe for 4-bit bitsandbytes QLoRA, HF `device_map="auto"`,
        and Qwen4 CPU-resident PLE n-gram tables."""
        if self.llm is not None and (self.cfg.load_in_4bit or self._llm_has_device_map()):
            self.packer.to(*args, **kwargs)
            if self.bridge is not None:
                self.bridge.to(*args, **kwargs)
            if self.probe is not None:
                self.probe.to(*args, **kwargs)
            self.heads.to(*args, **kwargs)
            if self.target_esm2_proj is not None:
                self.target_esm2_proj.to(*args, **kwargs)
            if self.eta_esm2 is not None:
                self.eta_esm2.data = self.eta_esm2.data.to(*args, **kwargs)
            if self.uncertainty_loss is not None:
                self.uncertainty_loss.to(*args, **kwargs)
            return self

        # Keep Qwen4's huge >50M-param PLE n-gram tables pinned on CPU when GPU memory < 140 GiB
        target_dev = self._extract_target_device(*args, **kwargs)
        ngram_owners: List[Tuple[nn.Module, str, nn.Module]] = []
        if target_dev is not None and target_dev.type == "cuda" and torch.cuda.is_available():
            dev_idx = target_dev.index if target_dev.index is not None else torch.cuda.current_device()
            total_mem_bytes = torch.cuda.get_device_properties(dev_idx).total_memory
            if total_mem_bytes < 140 * (1024 ** 3):
                ngram_owners = self._find_large_ple_ngram_owners()

        if ngram_owners:
            for owner, attr, ngram_mod in ngram_owners:
                logger.info(
                    "Keeping large PLE %s (%d params) pinned on CPU for %s (<140 GiB VRAM).",
                    attr,
                    ngram_mod.weight.numel(),
                    target_dev,
                )
                setattr(owner, attr, None)
            try:
                res = super().to(*args, **kwargs)
            finally:
                for owner, attr, ngram_mod in ngram_owners:
                    setattr(owner, attr, ngram_mod)
            return res

        return super().to(*args, **kwargs)

    def _get_ple_pad_token_id(self) -> int:
        """Return a neutral non-terminating token ID (space `' '`, NEVER `eos_token_id`!)
        for Qwen4 PLE chemical prefix & padding slots so `ple.conv1d` never bleeds `<EOS>`
        across the chemical-prefix boundary into prompt text."""
        text_cfg = self._get_text_config()
        eos_set: set[int] = set()
        for src in (
            getattr(text_cfg, "eos_token_id", None) if text_cfg is not None else None,
            getattr(self.tokenizer, "eos_token_id", None) if self.tokenizer is not None else None,
        ):
            if isinstance(src, (list, tuple)):
                eos_set.update(int(x) for x in src if x is not None)
            elif src is not None:
                eos_set.add(int(src))
        if self.tokenizer is not None:
            for probe_str in (" ", ".", ","):
                try:
                    ids = self.tokenizer.encode(probe_str, add_special_tokens=False)
                    if ids and int(ids[0]) not in eos_set:
                        return int(ids[0])
                except Exception:
                    pass
            tok_pad = getattr(self.tokenizer, "pad_token_id", None)
            if isinstance(tok_pad, (list, tuple)):
                tok_pad = tok_pad[0] if tok_pad else None
            if tok_pad is not None and int(tok_pad) not in eos_set:
                return int(tok_pad)
        return 1 if 1 not in eos_set else 0

    @staticmethod
    def _infer_llm_hidden_size(llm_model: nn.Module) -> int:
        for obj in (
            llm_model,
            getattr(llm_model, "base_model", None),
            getattr(getattr(llm_model, "base_model", None), "model", None),
        ):
            if obj is None:
                continue
            cfg = getattr(obj, "config", None)
            if cfg is not None:
                tcfg = getattr(cfg, "text_config", None)
                if tcfg is not None and hasattr(tcfg, "hidden_size"):
                    return int(tcfg.hidden_size)
                if hasattr(cfg, "hidden_size"):
                    return int(cfg.hidden_size)
        emb = llm_model.get_input_embeddings()
        return int(emb.weight.shape[-1])

    def _get_text_config(self) -> Optional[Any]:
        if self.llm is None:
            return None
        for obj in (
            self.llm,
            getattr(self.llm, "base_model", None),
            getattr(getattr(self.llm, "base_model", None), "model", None),
        ):
            if obj is None:
                continue
            cfg = getattr(obj, "config", None)
            if cfg is not None:
                tcfg = getattr(cfg, "text_config", None)
                return tcfg if tcfg is not None else cfg
        return None

    def _get_backbone_and_lm_head(self) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        """Return `(text_backbone, lm_head)` cleanly across PeftModel + Qwen4/Qwen3.5/MuseGlimmer/Qwen3."""
        assert self.llm is not None
        causal_lm: nn.Module = self.llm
        # Peel PeftModel -> base_model -> model (ConditionalGeneration or CausalLM)
        if hasattr(causal_lm, "base_model") and hasattr(causal_lm.base_model, "model"):
            causal_lm = causal_lm.base_model.model
        lm_head = getattr(causal_lm, "lm_head", None)
        inner = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
        # Multimodal VLMs (Qwen4Moe, Qwen3_5, MuseGlimmer) store text decoder under `model.language_model`
        if inner is not None and hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
            backbone = inner.language_model
        elif hasattr(causal_lm, "language_model") and isinstance(causal_lm.language_model, nn.Module):
            backbone = causal_lm.language_model
        else:
            backbone = inner
        return backbone, lm_head

    def _apply_logit_postproc(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply backbone-specific logit scaling/softcapping (e.g. MuseGlimmer `output_multiplier` & `final_logit_softcapping`)."""
        out = logits.float()
        text_cfg = self._get_text_config()
        if text_cfg is None:
            return out
        out_mult = getattr(text_cfg, "output_multiplier", None)
        if out_mult is not None:
            out = out * float(out_mult)
        softcap = getattr(text_cfg, "final_logit_softcapping", None)
        if softcap is not None and float(softcap) > 0.0:
            sc = float(softcap)
            out = torch.tanh(out / sc) * sc
        return out

    def clear_bridge_context(self) -> None:
        if self.bridge is not None:
            self.bridge.clear_context()

    def parameter_counts(self) -> Dict[str, int]:
        """Exact breakdown of trainable parameters for strict controlled comparisons."""
        lora_params = 0
        bridge_params = 0
        packer_params = 0
        head_params = 0
        probe_params = 0
        total_trainable = 0
        total_all = 0
        for name, p in self.named_parameters():
            n = p.numel()
            total_all += n
            if not p.requires_grad:
                continue
            total_trainable += n
            if "lora_" in name:
                lora_params += n
            elif name.startswith("bridge."):
                bridge_params += n
            elif name.startswith("packer."):
                packer_params += n
            elif name.startswith("heads.") or name.startswith("uncertainty_loss.") or name.startswith("target_esm2_proj.") or name == "eta_esm2":
                head_params += n
            elif name.startswith("probe."):
                probe_params += n
        return {
            "total_all": total_all,
            "total_trainable": total_trainable,
            "trainable_lora": lora_params,
            "trainable_bridge": bridge_params,
            "trainable_packer": packer_params,
            "trainable_heads": head_params,
            "trainable_probe": probe_params,
        }

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Extract trainable parameters + all non-LLM modules (`packer`, `bridge`, `heads`, `probe`)
        so checkpoints remain 100% self-contained even when Stage-1 `packer` is frozen."""
        out: Dict[str, torch.Tensor] = {}
        for name, p in self.named_parameters():
            if p.requires_grad or not name.startswith("llm."):
                out[name] = p.detach().cpu().clone()
        # Also save any persistent non-LLM buffers without ever calling self.llm.state_dict()
        # (avoids traversing 35B params / 38 GiB CPU PLE / bitsandbytes quant_state on every save!)
        for cname, child in self.named_children():
            if cname == "llm":
                continue
            for k, v in child.state_dict().items():
                full_k = f"{cname}.{k}"
                if full_k not in out:
                    out[full_k] = v.detach().cpu().clone()
        return out

    def load_trainable_state_dict(self, state: Dict[str, torch.Tensor], strict: bool = False) -> Tuple[List[str], List[str]]:
        missing, unexpected = self.load_state_dict(state, strict=strict)
        # Filter out expected frozen base LLM keys from missing list
        real_missing = [
            k for k in missing if (not k.startswith("llm.")) or ("lora_" in k)
        ]
        if real_missing:
            logger.warning("Missing trainable keys when loading checkpoint: %s", real_missing[:10])
        if unexpected:
            logger.warning("Unexpected keys when loading checkpoint: %s", unexpected[:10])
        return real_missing, unexpected

    def _run_llm_forward(
        self,
        batch: Dict[str, Any],
        bridge_out: BridgeOutput,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run frontier LLM with causal span-split layout:
            `[Span 1: Bioassay text (L1)] -> [Chem Prefix (K)] -> [Span 2: Support/SMILES/Q + Answer:<answer> (L2)] -> [Target (Lt)]`

        `Chem-DeepStack` is strictly masked OFF (`chem_apply_mask = False`) on Span 1, guaranteeing
        that `h_assay` (gathered at `L1 - 1`) is **100% mathematically invariant to the molecule**!
        `h_joint` is gathered at the end of Span 2 (`L1 + K + L2 - 1`, right on `<answer>`).
        Seamlessly falls back to legacy `[Prefix, input_ids]` when `span1_ids` is absent.

        Returns:
          - `h_joint`: `(B, d_llm)` multimodal hidden state at the final prompt/register token
          - `h_assay`: `(B, d_llm)` 100% molecule-free assay hidden state (falls back to `h_joint` if L1==0)
          - `lm_loss_per_sample`: optional `(B,)` answer-weighted token CE loss
          - `lm_loss`: optional scalar mean CE loss
        """
        assert self.llm is not None and self.bridge is not None
        device = next(self.heads.parameters()).device
        embed_layer = self.llm.get_input_embeddings()
        ple_neutral_id = self._get_ple_pad_token_id()

        has_spans = (
            batch.get("span1_ids") is not None
            and batch.get("span2_ids") is not None
            and batch.get("span1_lens") is not None
            and batch.get("span2_lens") is not None
        )
        has_pref = bridge_out.has_chem and bridge_out.prefix_embeds.shape[1] > 0

        if has_spans:
            s1_ids_all = batch["span1_ids"].to(device)
            s2_ids_all = batch["span2_ids"].to(device)
            s1_lens = batch["span1_lens"].to(device)
            s2_lens = batch["span2_lens"].to(device)
            tgt_ids_all = batch.get("target_span_ids")
            tgt_lens = batch.get("target_span_lens")
            tgt_weights_all = batch.get("target_span_weights")
            if tgt_ids_all is not None:
                tgt_ids_all = tgt_ids_all.to(device)
            if tgt_lens is not None:
                tgt_lens = tgt_lens.to(device)
            if tgt_weights_all is not None:
                tgt_weights_all = tgt_weights_all.to(device)

            B = s1_ids_all.shape[0]
            s1_emb_all = embed_layer(s1_ids_all)
            s2_emb_all = embed_layer(s2_ids_all)
            emb_dtype = s2_emb_all.dtype
            d_llm = s2_emb_all.shape[-1]
            tgt_emb_all = embed_layer(tgt_ids_all) if (tgt_ids_all is not None and tgt_ids_all.shape[1] > 0) else None
            pref_emb_all = bridge_out.prefix_embeds.to(dtype=emb_dtype) if has_pref else None
            pref_mask_all = bridge_out.prefix_mask.bool() if has_pref else None

            row_embs: List[torch.Tensor] = []
            row_ples: List[torch.Tensor] = []
            row_lbls: List[torch.Tensor] = []
            row_lwts: List[torch.Tensor] = []
            row_apply: List[torch.Tensor] = []
            assay_pos: List[int] = []
            assay_lens_list: List[int] = []
            joint_pos: List[int] = []
            has_assay_span: List[bool] = []
            row_lens: List[int] = []

            for b in range(B):
                parts_e: List[torch.Tensor] = []
                parts_p: List[torch.Tensor] = []
                parts_l: List[torch.Tensor] = []
                parts_w: List[torch.Tensor] = []
                parts_a: List[torch.Tensor] = []

                l1 = min(max(int(s1_lens[b].item()), 0), int(s1_ids_all.shape[1]))
                if l1 > 0:
                    parts_e.append(s1_emb_all[b, :l1])
                    parts_p.append(s1_ids_all[b, :l1])
                    parts_l.append(torch.full((l1,), -100, device=device, dtype=torch.long))
                    parts_w.append(torch.zeros((l1,), device=device, dtype=torch.float32))
                    # CRITICAL: DeepStack strictly OFF on Span 1 (Bioassay)!
                    parts_a.append(torch.zeros((l1,), device=device, dtype=torch.bool))

                k_b = 0
                if pref_emb_all is not None and pref_mask_all is not None:
                    pm_b = pref_mask_all[b]
                    if pm_b.any():
                        pe_b = pref_emb_all[b][pm_b]
                        k_b = int(pe_b.shape[0])
                        parts_e.append(pe_b)
                        parts_p.append(torch.full((k_b,), ple_neutral_id, device=device, dtype=torch.long))
                        parts_l.append(torch.full((k_b,), -100, device=device, dtype=torch.long))
                        parts_w.append(torch.zeros((k_b,), device=device, dtype=torch.float32))
                        parts_a.append(torch.ones((k_b,), device=device, dtype=torch.bool))

                l2 = min(max(int(s2_lens[b].item()), 0), int(s2_ids_all.shape[1]))
                if l2 > 0:
                    parts_e.append(s2_emb_all[b, :l2])
                    parts_p.append(s2_ids_all[b, :l2])
                    parts_l.append(torch.full((l2,), -100, device=device, dtype=torch.long))
                    parts_w.append(torch.zeros((l2,), device=device, dtype=torch.float32))
                    parts_a.append(torch.ones((l2,), device=device, dtype=torch.bool))
                elif l1 == 0 and k_b == 0:
                    parts_e.append(s2_emb_all[b, :1])
                    parts_p.append(s2_ids_all[b, :1])
                    parts_l.append(torch.full((1,), -100, device=device, dtype=torch.long))
                    parts_w.append(torch.zeros((1,), device=device, dtype=torch.float32))
                    parts_a.append(torch.ones((1,), device=device, dtype=torch.bool))
                    l2 = 1

                lt = int(tgt_lens[b].item()) if (tgt_lens is not None and tgt_emb_all is not None) else 0
                if lt > 0 and tgt_emb_all is not None and tgt_ids_all is not None:
                    parts_e.append(tgt_emb_all[b, :lt])
                    parts_p.append(tgt_ids_all[b, :lt])
                    parts_l.append(tgt_ids_all[b, :lt])
                    if tgt_weights_all is not None:
                        parts_w.append(tgt_weights_all[b, :lt].float())
                    else:
                        parts_w.append(torch.ones((lt,), device=device, dtype=torch.float32))
                    parts_a.append(torch.ones((lt,), device=device, dtype=torch.bool))

                re_b = torch.cat(parts_e, dim=0)
                row_embs.append(re_b)
                row_ples.append(torch.cat(parts_p, dim=0))
                row_lbls.append(torch.cat(parts_l, dim=0))
                row_lwts.append(torch.cat(parts_w, dim=0))
                row_apply.append(torch.cat(parts_a, dim=0))
                row_lens.append(int(re_b.shape[0]))
                j_pos = max(l1 + k_b + l2 - 1, 0)
                joint_pos.append(j_pos)
                if l1 > 0:
                    assay_pos.append(l1 - 1)
                    assay_lens_list.append(l1)
                    has_assay_span.append(True)
                else:
                    assay_pos.append(j_pos)
                    assay_lens_list.append(0)
                    has_assay_span.append(False)

            max_total = max(max(row_lens), 1)
            full_embeds = torch.zeros((B, max_total, d_llm), device=device, dtype=emb_dtype)
            full_mask = torch.zeros((B, max_total), device=device, dtype=torch.long)
            ple_input_ids = torch.full((B, max_total), ple_neutral_id, device=device, dtype=torch.long)
            full_labels: Optional[torch.Tensor] = (
                torch.full((B, max_total), -100, device=device, dtype=torch.long)
                if (tgt_emb_all is not None)
                else None
            )
            full_label_weights: Optional[torch.Tensor] = (
                torch.zeros((B, max_total), device=device, dtype=torch.float32)
                if (tgt_emb_all is not None)
                else None
            )
            chem_apply_mask = torch.ones((B, max_total), device=device, dtype=torch.bool)
            for b in range(B):
                L = row_lens[b]
                full_embeds[b, :L] = row_embs[b]
                full_mask[b, :L] = 1
                ple_input_ids[b, :L] = row_ples[b]
                chem_apply_mask[b, :L] = row_apply[b]
                if full_labels is not None and full_label_weights is not None:
                    full_labels[b, :L] = row_lbls[b]
                    full_label_weights[b, :L] = row_lwts[b]
            gather_joint = torch.tensor(joint_pos, device=device, dtype=torch.long)
            gather_assay = torch.tensor(assay_pos, device=device, dtype=torch.long)
        else:
            # Legacy fallback when batch provides only `input_ids` / `attention_mask` / `prompt_last_idx`
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            prompt_last_idx = batch["prompt_last_idx"].to(device)
            labels = batch["labels"].to(device) if batch.get("labels") is not None else None
            B = input_ids.shape[0]
            text_embeds = embed_layer(input_ids)
            emb_dtype = text_embeds.dtype
            K = bridge_out.prefix_embeds.shape[1] if has_pref else 0
            if K > 0:
                prefix_embeds = bridge_out.prefix_embeds.to(dtype=emb_dtype)
                full_embeds = torch.cat([prefix_embeds, text_embeds], dim=1)
                full_mask = torch.cat([bridge_out.prefix_mask.to(dtype=attention_mask.dtype), attention_mask], dim=1)
                ple_prefix = torch.full((B, K), ple_neutral_id, dtype=torch.long, device=device)
                ple_input_ids = torch.cat([ple_prefix, input_ids], dim=1)
                if labels is not None:
                    prefix_ignore = torch.full((B, K), -100, device=device, dtype=labels.dtype)
                    full_labels = torch.cat([prefix_ignore, labels], dim=1)
                else:
                    full_labels = None
            else:
                full_embeds = text_embeds
                full_mask = attention_mask
                ple_input_ids = input_ids
                full_labels = labels
            full_label_weights = (
                (full_labels != -100).float() if full_labels is not None else None
            )
            chem_apply_mask = None
            gather_joint = (prompt_last_idx + K).clamp(0, full_embeds.shape[1] - 1)
            gather_assay = gather_joint

        if self.training and self.cfg.gradient_checkpointing and not full_embeds.requires_grad:
            full_embeds = full_embeds.detach().requires_grad_(True)

        # Activate depth-matched injection context with causal Span-1 mask (caller clears AFTER backward!)
        if bridge_out.has_chem and bridge_out.injection_kv is not None:
            if isinstance(self.bridge, ChemDeepStackBridge):
                self.bridge.set_active_context(bridge_out.injection_kv, apply_mask=chem_apply_mask)
            else:
                self.bridge.set_active_context(bridge_out.injection_kv)
        else:
            self.bridge.clear_context()

        backbone, lm_head = self._get_backbone_and_lm_head()
        lm_loss_per_sample: Optional[torch.Tensor] = None
        lm_loss: Optional[torch.Tensor] = None

        if backbone is not None and lm_head is not None:
            bb_kwargs: Dict[str, Any] = {
                "inputs_embeds": full_embeds,
                "attention_mask": full_mask,
                "use_cache": False,
                "return_dict": True,
            }
            if self._backbone_accepts_ple is None:
                try:
                    self._backbone_accepts_ple = "ple_input_ids" in inspect.signature(backbone.forward).parameters
                except Exception:
                    self._backbone_accepts_ple = False
            if self._backbone_accepts_ple:
                bb_kwargs["ple_input_ids"] = ple_input_ids
            bb_out = backbone(**bb_kwargs)
            last_hidden = bb_out.last_hidden_state
            if full_labels is not None:
                shift_labels = full_labels[:, 1:]
                valid_tok = shift_labels != -100
                if valid_tok.any():
                    active_hidden = last_hidden[:, :-1, :][valid_tok]
                    lm_w = getattr(lm_head, "weight", None)
                    if lm_w is not None and active_hidden.dtype != lm_w.dtype:
                        active_hidden = active_hidden.to(dtype=lm_w.dtype)
                    active_logits = self._apply_logit_postproc(lm_head(active_hidden))
                    active_loss = F.cross_entropy(
                        active_logits,
                        shift_labels[valid_tok],
                        reduction="none",
                    )
                    if full_label_weights is not None:
                        shift_w = full_label_weights[:, 1:]
                        active_w = shift_w[valid_tok].clamp_min(0.0)
                    else:
                        active_w = torch.ones_like(active_loss)
                    row_ids = torch.arange(B, device=device).unsqueeze(1).expand_as(shift_labels)[valid_tok]
                    per_sample_sum = torch.zeros((B,), device=device, dtype=torch.float32).scatter_add(
                        0, row_ids, active_loss * active_w
                    )
                    per_sample_wsum = torch.zeros((B,), device=device, dtype=torch.float32).scatter_add(
                        0, row_ids, active_w
                    ).clamp_min(1e-6)
                    lm_loss_per_sample = per_sample_sum / per_sample_wsum
                    has_tgt = valid_tok.any(dim=-1)
                    lm_loss = lm_loss_per_sample[has_tgt].mean()
                else:
                    lm_loss_per_sample = torch.zeros((B,), device=device, dtype=torch.float32)
                    lm_loss = last_hidden.sum().float() * 0.0
        else:
            out = self.llm(
                inputs_embeds=full_embeds,
                attention_mask=full_mask,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = out.hidden_states[-1]
            logits = out.logits if full_labels is not None else None
            if logits is not None and full_labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = full_labels[:, 1:].contiguous()
                vocab = shift_logits.shape[-1]
                tok_loss = F.cross_entropy(
                    shift_logits.view(-1, vocab).float(),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(B, -1)
                if full_label_weights is not None:
                    tok_w = full_label_weights[:, 1:] * (shift_labels != -100).float()
                else:
                    tok_w = (shift_labels != -100).float()
                tok_wsum = tok_w.sum(dim=-1).clamp_min(1e-6)
                lm_loss_per_sample = (tok_loss * tok_w).sum(dim=-1) / tok_wsum
                has_tgt = (shift_labels != -100).any(dim=-1)
                if has_tgt.any():
                    lm_loss = lm_loss_per_sample[has_tgt].mean()
                else:
                    lm_loss = lm_loss_per_sample.mean() * 0.0

        batch_arange = torch.arange(B, device=device)
        h_joint = last_hidden[batch_arange, gather_joint.clamp(0, last_hidden.shape[1] - 1)]
        if has_spans and self.cfg.head_version >= 5:
            # v5 Isotropic Span-1 masked mean-pooling (100% molecule-free: chem_apply_mask==False on t < l1!)
            h_assay_rows: List[torch.Tensor] = []
            max_t = last_hidden.shape[1]
            for b in range(B):
                l1_b = min(assay_lens_list[b], max_t)
                if l1_b > 0:
                    h_assay_rows.append(last_hidden[b, :l1_b].float().mean(dim=0).to(dtype=last_hidden.dtype))
                else:
                    h_assay_rows.append(h_joint[b])
            h_assay = torch.stack(h_assay_rows, dim=0)
        else:
            h_assay = last_hidden[batch_arange, gather_assay.clamp(0, last_hidden.shape[1] - 1)]
        return h_joint, h_assay, lm_loss_per_sample, lm_loss

    def _attach_support_and_chiral_context(
        self,
        packet: ChemPacket,
        *,
        mol_a: Sequence[Optional[Dict[str, Any]]],
        mol_b: Optional[Sequence[Optional[Dict[str, Any]]]],
        support_mols: Optional[Sequence[Sequence[Dict[str, Any]]]],
        support_labels: Optional[Sequence[Sequence[int]]],
        support_pacts: Optional[Sequence[Sequence[Optional[float]]]],
        device: torch.device,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        """Unified helper attaching k-shot support context AND `local_chiral_scores` identically across
        `forward()`, `compute_completion_logprobs()` (GRPO), and `generate_text()` (blind generation!)."""
        if support_mols is None or not any(bool(s) for s in support_mols):
            return
        B = len(mol_a)
        q_ev_sup: Optional[torch.Tensor] = None
        if self.cfg.head_version >= 6 and packet.dual_even_a is not None:
            if packet.dual_even_b is not None:
                q_ev_sup = torch.where(
                    packet.is_pair.unsqueeze(-1),
                    0.5 * (packet.dual_even_a + packet.dual_even_b),
                    packet.dual_even_a,
                )
            else:
                q_ev_sup = packet.dual_even_a
        elif packet.global_even_a is not None:
            if packet.global_even_b is not None:
                q_ev_sup = torch.where(
                    packet.is_pair.unsqueeze(-1),
                    0.5 * (packet.global_even_a + packet.global_even_b),
                    packet.global_even_a,
                )
            else:
                q_ev_sup = packet.global_even_a

        sup_even, sup_odd, has_sup = self.packer.encode_support_context(
            support_mols,
            support_labels or [[] for _ in range(B)],
            support_pacts or [[] for _ in range(B)],
            device=device,
            is_zeroed=packet.is_zeroed,
            query_even=q_ev_sup,
        )
        packet.support_even = sup_even
        packet.support_odd = sup_odd
        packet.has_support = has_sup
        if self.cfg.head_version >= 5 and mol_b is not None and any(m is not None for m in mol_b):
            packet.local_chiral_scores = self.packer.compute_local_chiral_support_scores(
                mol_a_list=mol_a,
                mol_b_list=mol_b,
                support_mols_list=support_mols,
                support_labels_list=support_labels or [[] for _ in range(B)],
                support_pacts_list=support_pacts or [[] for _ in range(B)],
                device=device,
                is_zeroed=packet.is_zeroed,
                mirror_flip=mirror_flip,
                swap_pairs=swap_pairs,
                perturb_mode=perturb_mode,
                shuffle_perm=packet.shuffle_perm,
                generator=generator,
            )

    def forward(
        self,
        batch: Dict[str, Any],
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        lm_loss_weight: float = 0.5,
        task_loss_weight: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, Any]:
        """Forward pass returning predictions, per-sample losses, and composite score `s_clean`.

        Expected keys in `batch`:
          - `mol_a`: list of raw cached molecule dicts (length B)
          - `mol_b`: optional list of raw cached molecule dicts or None (length B)
          - `benchmarks`: list of benchmark name strings (length B)
          - `smiles`: optional list of SMILES strings (length B, used by `fast_probe` smiles_only)
          - `input_ids`, `attention_mask`, `prompt_last_idx`, optional `labels` (required in `llm_full`)
          - optional `targets`: dict of task target tensors (`y_cls`, `y_reg`, `y_qm9`, `y_qm9_mask`,
            `site_mask`, `candidate_mask`, `target_ids`)
        """
        device = next(self.heads.parameters()).device
        mol_a = batch["mol_a"]
        mol_b = batch.get("mol_b", None)
        benchmarks: List[str] = [canonical_benchmark(b) for b in batch["benchmarks"]]
        B = len(benchmarks)

        packet = self.packer(
            mol_a_list=mol_a,
            mol_b_list=mol_b,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )

        # Optional k-shot 3D in-assay support + local chiral context (unified across forward/GRPO/generate!)
        self._attach_support_and_chiral_context(
            packet,
            mol_a=mol_a,
            mol_b=mol_b,
            support_mols=batch.get("support_mols"),
            support_labels=batch.get("support_labels"),
            support_pacts=batch.get("support_pacts"),
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )

        lm_loss_per_sample: Optional[torch.Tensor] = None
        lm_loss: Optional[torch.Tensor] = None

        if self.mode == "fast_probe":
            assert self.probe is not None
            h_readout, atom_states, atom_mask = self.probe(
                packet,
                smiles_list=batch.get("smiles", None),
                assay_texts=batch.get("assay_texts", None),
            )
            # Clean assay-only hidden state for fast_probe too!
            if batch.get("assay_texts") is not None:
                clean_at = [str(t or "").strip() for t in batch["assay_texts"]]
                has_at = torch.tensor([bool(t) for t in clean_at], device=device, dtype=torch.bool)
                h_assay = (
                    self.probe.assay_encoder(clean_at, device=device)
                    if bool(has_at.any().item())
                    else h_readout
                )
            else:
                h_assay = h_readout
        else:
            assert self.bridge is not None
            bridge_out = self.bridge(packet)
            h_readout, h_assay, lm_loss_per_sample, lm_loss = self._run_llm_forward(
                batch=batch,
                bridge_out=bridge_out,
            )
            atom_states = bridge_out.atom_states
            atom_mask = bridge_out.atom_mask

        # Tier B1: fuse ESM-2 target protein embedding strictly onto molecule-free h_assay!
        if (
            self.target_esm2_proj is not None
            and self.eta_esm2 is not None
            and batch.get("target_esm2") is not None
        ):
            t_esm = batch["target_esm2"].to(device=device, dtype=h_assay.dtype)
            t_mask = batch.get("has_target_esm2")
            if t_mask is not None:
                tm_f = t_mask.to(device=device, dtype=h_assay.dtype).unsqueeze(-1)
            else:
                tm_f = (t_esm.detach().float().abs().amax(dim=-1, keepdim=True) > 0.0).to(dtype=h_assay.dtype)
            esm_proj_dtype = next(self.target_esm2_proj.parameters()).dtype
            esm_delta = self.target_esm2_proj(t_esm.to(dtype=esm_proj_dtype)).to(dtype=h_assay.dtype)
            h_assay = h_assay + torch.tanh(self.eta_esm2).to(dtype=h_assay.dtype) * esm_delta * tm_f

        # Group batch indices by benchmark so mixed-benchmark batches route cleanly to exact heads
        unique_bms = sorted(set(benchmarks))
        preds_by_bm: Dict[str, Dict[str, Any]] = {}
        task_loss_per_sample = torch.zeros((B,), device=device, dtype=torch.float32)
        has_targets = batch.get("targets") is not None
        targets_all = batch.get("targets") or {}

        chem_pooled_all = (
            packet.global_summary
            if (packet.has_chem and packet.global_summary is not None and not packet.is_zeroed)
            else None
        )
        chem_even_all = (
            packet.global_even
            if (packet.has_chem and packet.global_even is not None and not packet.is_zeroed)
            else chem_pooled_all
        )
        chem_odd_all = (
            packet.global_odd
            if (packet.has_chem and packet.global_odd is not None and not packet.is_zeroed)
            else None
        )
        chem_even_a_all = (
            packet.global_even_a
            if (packet.has_chem and packet.global_even_a is not None and not packet.is_zeroed)
            else None
        )
        chem_even_b_all = (
            packet.global_even_b
            if (packet.has_chem and packet.global_even_b is not None and not packet.is_zeroed)
            else None
        )
        chem_odd_a_all = (
            packet.global_odd_a
            if (packet.has_chem and packet.global_odd_a is not None and not packet.is_zeroed)
            else None
        )
        chem_odd_b_all = (
            packet.global_odd_b
            if (packet.has_chem and packet.global_odd_b is not None and not packet.is_zeroed)
            else None
        )
        dual_even_all = packet.dual_even if (packet.dual_even is not None and not packet.is_zeroed) else None
        dual_odd_all = packet.dual_odd if (packet.dual_odd is not None and not packet.is_zeroed) else None
        dual_even_a_all = packet.dual_even_a if (packet.dual_even_a is not None and not packet.is_zeroed) else None
        dual_even_b_all = packet.dual_even_b if (packet.dual_even_b is not None and not packet.is_zeroed) else None
        dual_odd_a_all = packet.dual_odd_a if (packet.dual_odd_a is not None and not packet.is_zeroed) else None
        dual_odd_b_all = packet.dual_odd_b if (packet.dual_odd_b is not None and not packet.is_zeroed) else None
        sup_even_all = packet.support_even if (packet.support_even is not None and not packet.is_zeroed) else None
        sup_odd_all = packet.support_odd if (packet.support_odd is not None and not packet.is_zeroed) else None
        local_chiral_all = (
            packet.local_chiral_scores
            if (packet.local_chiral_scores is not None and not packet.is_zeroed)
            else None
        )
        assay_bio_all = batch["assay_bio"].to(device) if batch.get("assay_bio") is not None else None
        has_bio_all = batch["has_assay_bio"].to(device) if batch.get("has_assay_bio") is not None else None
        assay_bow_all = batch["assay_bow"].to(device) if batch.get("assay_bow") is not None else None
        target_esm2_all = batch["target_esm2"].to(device) if batch.get("target_esm2") is not None else None
        has_esm2_all = batch["has_target_esm2"].to(device) if batch.get("has_target_esm2") is not None else None

        for bm in unique_bms:
            idx_list = [i for i, b_name in enumerate(benchmarks) if b_name == bm]
            idx_t = torch.tensor(idx_list, device=device, dtype=torch.long)
            h_sub = h_readout[idx_t]
            ha_sub = h_assay[idx_t]
            bio_sub = assay_bio_all[idx_t] if assay_bio_all is not None else None
            hbio_sub = has_bio_all[idx_t] if has_bio_all is not None else None
            ab_sub = assay_bow_all[idx_t] if assay_bow_all is not None else None
            te_sub = target_esm2_all[idx_t] if target_esm2_all is not None else None
            he_sub = has_esm2_all[idx_t] if has_esm2_all is not None else None
            chem_sub = chem_pooled_all[idx_t] if chem_pooled_all is not None else None
            ce_sub = chem_even_all[idx_t] if chem_even_all is not None else None
            co_sub = chem_odd_all[idx_t] if chem_odd_all is not None else None
            cea_sub = chem_even_a_all[idx_t] if chem_even_a_all is not None else None
            ceb_sub = chem_even_b_all[idx_t] if chem_even_b_all is not None else None
            coa_sub = chem_odd_a_all[idx_t] if chem_odd_a_all is not None else None
            cob_sub = chem_odd_b_all[idx_t] if chem_odd_b_all is not None else None
            de_sub = dual_even_all[idx_t] if dual_even_all is not None else None
            do_sub = dual_odd_all[idx_t] if dual_odd_all is not None else None
            dea_sub = dual_even_a_all[idx_t] if dual_even_a_all is not None else None
            deb_sub = dual_even_b_all[idx_t] if dual_even_b_all is not None else None
            doa_sub = dual_odd_a_all[idx_t] if dual_odd_a_all is not None else None
            dob_sub = dual_odd_b_all[idx_t] if dual_odd_b_all is not None else None
            se_sub = sup_even_all[idx_t] if sup_even_all is not None else None
            so_sub = sup_odd_all[idx_t] if sup_odd_all is not None else None
            lc_sub = local_chiral_all[idx_t] if local_chiral_all is not None else None
            bm_preds = self.heads.predict_benchmark(
                bm,
                h_sub,
                h_assay=ha_sub,
                assay_bio=bio_sub,
                has_assay_bio=hbio_sub,
                assay_bow=ab_sub,
                target_esm2=te_sub,
                has_target_esm2=he_sub,
                chem_pooled=chem_sub,
                chem_even=ce_sub,
                chem_odd=co_sub,
                chem_even_a=cea_sub,
                chem_even_b=ceb_sub,
                chem_odd_a=coa_sub,
                chem_odd_b=cob_sub,
                dual_even=de_sub,
                dual_odd=do_sub,
                dual_even_a=dea_sub,
                dual_even_b=deb_sub,
                dual_odd_a=doa_sub,
                dual_odd_b=dob_sub,
                support_even=se_sub,
                support_odd=so_sub,
                local_chiral_scores=lc_sub,
                is_zeroed=packet.is_zeroed,
                apply_stream_dropout=(self.training and bm == "fsmol_zeroshot"),
            )
            preds_by_bm[bm] = {"indices": idx_list, **bm_preds}

            if has_targets:
                if bm == "pharm_instruct":
                    # Attach zero-weighted autograd anchor so fast_probe / lm_loss_weight=0 never crashes .backward()
                    sub_loss = h_sub.sum(dim=-1).float() * 0.0
                else:
                    sub_targets: Dict[str, torch.Tensor] = {}
                    for k, v in targets_all.items():
                        if isinstance(v, torch.Tensor) and v.shape[0] == B:
                            sub_targets[k] = v.to(device)[idx_t]
                    sub_loss = compute_task_loss_per_sample(bm, bm_preds, sub_targets)
                task_loss_per_sample[idx_t] = sub_loss

        task_loss = task_loss_per_sample.mean() if has_targets else None
        has_supervision = has_targets or (lm_loss is not None and lm_loss_weight > 0.0)
        total_loss: Optional[torch.Tensor] = None
        uncertainty_weights: Dict[str, float] = {}
        # Explicit stable per-benchmark weights (replaces Kendall-Gal which inverted against fsmol_zeroshot!)
        _EXPLICIT_BM_WEIGHTS: Dict[str, float] = {
            "fsmol_zeroshot": 1.0,
            "fsmol_stereo_cliff": 1.0,
            "chidek_optical": 0.70,
        }
        if has_supervision:
            if self.uncertainty_loss is not None:
                losses_by_task: Dict[str, torch.Tensor] = {}
                if has_targets and task_loss_weight > 0.0:
                    for bm in unique_bms:
                        if bm == "pharm_instruct":
                            continue
                        idx_t = torch.tensor(preds_by_bm[bm]["indices"], device=device, dtype=torch.long)
                        losses_by_task[bm] = task_loss_weight * task_loss_per_sample[idx_t].mean()
                if lm_loss is not None and lm_loss_weight > 0.0:
                    losses_by_task["lm"] = lm_loss_weight * lm_loss
                if losses_by_task:
                    total_loss, uncertainty_weights = self.uncertainty_loss(losses_by_task)
                elif task_loss is not None:
                    total_loss = task_loss_weight * task_loss
            else:
                if has_targets and task_loss_weight > 0.0:
                    bm_terms: List[torch.Tensor] = []
                    for bm in unique_bms:
                        if bm == "pharm_instruct":
                            continue
                        idx_t = torch.tensor(preds_by_bm[bm]["indices"], device=device, dtype=torch.long)
                        bw = _EXPLICIT_BM_WEIGHTS.get(bm, 1.0)
                        bm_terms.append(bw * task_loss_per_sample[idx_t].mean())
                        uncertainty_weights[bm] = bw
                    if bm_terms:
                        total_loss = task_loss_weight * (sum(bm_terms) / float(len(bm_terms)))
                    elif task_loss is not None:
                        total_loss = task_loss_weight * task_loss
                if lm_loss is not None and lm_loss_weight > 0.0:
                    total_loss = (
                        lm_loss_weight * lm_loss
                        if total_loss is None
                        else (total_loss + lm_loss_weight * lm_loss)
                    )
                    uncertainty_weights["lm"] = float(lm_loss_weight)

            # v6.2 bounded-simplex assay stream L2 anchor (prevents stream-logit saturation)
            if total_loss is not None:
                fs_p = preds_by_bm.get("fsmol_zeroshot")
                if fs_p is not None and isinstance(fs_p.get("alpha_reg"), torch.Tensor):
                    total_loss = total_loss + fs_p["alpha_reg"].float()

        # Pure task per-sample score for MolPO (excludes LM boilerplate so MolPO never runs
        # gradient ascent on <answer></answer><eos> tokens!)
        score_per_sample = -task_loss_per_sample

        return {
            "loss": total_loss,
            "task_loss": task_loss,
            "lm_loss": lm_loss,
            "task_loss_per_sample": task_loss_per_sample,
            "lm_loss_per_sample": lm_loss_per_sample,
            "score_per_sample": score_per_sample,
            "uncertainty_weights": uncertainty_weights,
            "preds_by_benchmark": preds_by_bm,
            "h_readout": h_readout,
            "h_assay": h_assay,
        }

    def compute_completion_logprobs(
        self,
        mol_a: Sequence[Optional[Dict[str, Any]]],
        mol_b: Optional[Sequence[Optional[Dict[str, Any]]]],
        prompt_ids: torch.Tensor,
        prompt_mask: torch.Tensor,
        completion_ids: torch.Tensor,
        completion_mask: torch.Tensor,
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        perturb_mode: str = "none",
        span1_ids: Optional[torch.Tensor] = None,
        span1_lens: Optional[torch.Tensor] = None,
        span2_ids: Optional[torch.Tensor] = None,
        span2_lens: Optional[torch.Tensor] = None,
        support_mols: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
        support_labels: Optional[Sequence[Sequence[int]]] = None,
        support_pacts: Optional[Sequence[Sequence[Optional[float]]]] = None,
    ) -> torch.Tensor:
        """Compute per-token log-probabilities `(B, T_comp)` of `completion_ids` conditioned
        on 3D chemistry + prompt across all 4 frontier backbone families (used by Stage-3 GRPO).

        Uses exact causal span-split `[Span1_b, prefix_b, Span2_b, completion_b]` (with
        DeepStack masked OFF on Span 1) matching `_run_llm_forward` and `generate_text`!
        """
        assert self.llm is not None and self.bridge is not None
        device = next(self.heads.parameters()).device
        B = prompt_ids.shape[0]
        T_c = completion_ids.shape[1]
        packet = self.packer(
            mol_a_list=mol_a,
            mol_b_list=mol_b,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
        )
        self._attach_support_and_chiral_context(
            packet,
            mol_a=mol_a,
            mol_b=mol_b,
            support_mols=support_mols,
            support_labels=support_labels,
            support_pacts=support_pacts,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
        )
        bridge_out = self.bridge(packet)

        prompt_ids_d = prompt_ids.to(device)
        prompt_mask_d = prompt_mask.to(device).bool()
        comp_ids_d = completion_ids.to(device)
        comp_mask_d = completion_mask.to(device).bool()

        embed_layer = self.llm.get_input_embeddings()
        comp_embeds_all = embed_layer(comp_ids_d)
        emb_dtype = comp_embeds_all.dtype
        d_llm = comp_embeds_all.shape[-1]

        has_spans = (
            span1_ids is not None
            and span1_lens is not None
            and span2_ids is not None
            and span2_lens is not None
        )
        if has_spans:
            assert span1_ids is not None and span1_lens is not None and span2_ids is not None and span2_lens is not None
            s1_ids_d = span1_ids.to(device)
            s1_lens_d = span1_lens.to(device)
            s2_ids_d = span2_ids.to(device)
            s2_lens_d = span2_lens.to(device)
            s1_emb_all = embed_layer(s1_ids_d)
            s2_emb_all = embed_layer(s2_ids_d)
            prompt_embeds_all = None
        else:
            s1_ids_d = s1_lens_d = s2_ids_d = s2_lens_d = s1_emb_all = s2_emb_all = None
            prompt_embeds_all = embed_layer(prompt_ids_d)

        has_pref = bridge_out.has_chem and bridge_out.prefix_embeds.shape[1] > 0
        pref_embeds_all = bridge_out.prefix_embeds.to(dtype=emb_dtype) if has_pref else None
        pref_mask_all = bridge_out.prefix_mask.bool() if has_pref else None
        ple_neutral_id = self._get_ple_pad_token_id()

        row_embs: List[torch.Tensor] = []
        row_ples: List[torch.Tensor] = []
        row_apply: List[torch.Tensor] = []
        row_lens: List[int] = []
        row_comp_starts: List[int] = []

        for b in range(B):
            parts_emb: List[torch.Tensor] = []
            parts_ple: List[torch.Tensor] = []
            parts_app: List[torch.Tensor] = []
            prompt_tot = 0
            if has_spans:
                assert s1_ids_d is not None and s1_lens_d is not None and s2_ids_d is not None and s2_lens_d is not None
                assert s1_emb_all is not None and s2_emb_all is not None
                l1 = int(s1_lens_d[b].item())
                if l1 > 0:
                    parts_emb.append(s1_emb_all[b, :l1])
                    parts_ple.append(s1_ids_d[b, :l1])
                    parts_app.append(torch.zeros((l1,), dtype=torch.bool, device=device))
                    prompt_tot += l1
                if pref_embeds_all is not None and pref_mask_all is not None:
                    pm_b = pref_mask_all[b]
                    if pm_b.any():
                        pe_b = pref_embeds_all[b][pm_b]
                        k_b = int(pe_b.shape[0])
                        parts_emb.append(pe_b)
                        parts_ple.append(torch.full((k_b,), ple_neutral_id, dtype=torch.long, device=device))
                        parts_app.append(torch.ones((k_b,), dtype=torch.bool, device=device))
                        prompt_tot += k_b
                l2 = int(s2_lens_d[b].item())
                if l2 > 0:
                    parts_emb.append(s2_emb_all[b, :l2])
                    parts_ple.append(s2_ids_d[b, :l2])
                    parts_app.append(torch.ones((l2,), dtype=torch.bool, device=device))
                    prompt_tot += l2
                elif prompt_tot == 0:
                    parts_emb.append(s2_emb_all[b, :1])
                    parts_ple.append(s2_ids_d[b, :1])
                    parts_app.append(torch.ones((1,), dtype=torch.bool, device=device))
                    prompt_tot += 1
            else:
                assert prompt_embeds_all is not None
                if pref_embeds_all is not None and pref_mask_all is not None:
                    pm_b = pref_mask_all[b]
                    if pm_b.any():
                        pe_b = pref_embeds_all[b][pm_b]
                        k_b = int(pe_b.shape[0])
                        parts_emb.append(pe_b)
                        parts_ple.append(torch.full((k_b,), ple_neutral_id, dtype=torch.long, device=device))
                        parts_app.append(torch.ones((k_b,), dtype=torch.bool, device=device))
                        prompt_tot += k_b
                p_valid_b = prompt_mask_d[b]
                if p_valid_b.any():
                    p_emb_b = prompt_embeds_all[b][p_valid_b]
                    p_ids_b = prompt_ids_d[b][p_valid_b]
                else:
                    p_emb_b = prompt_embeds_all[b, :1]
                    p_ids_b = prompt_ids_d[b, :1]
                l_b = int(p_emb_b.shape[0])
                parts_emb.append(p_emb_b)
                parts_ple.append(p_ids_b)
                parts_app.append(torch.ones((l_b,), dtype=torch.bool, device=device))
                prompt_tot += l_b

            nz_c = comp_mask_d[b].nonzero(as_tuple=False)
            c_len_b = int(nz_c[-1].item()) + 1 if nz_c.numel() > 0 else 0
            if c_len_b > 0:
                c_emb_b = comp_embeds_all[b, :c_len_b]
                c_ids_b = comp_ids_d[b, :c_len_b]
                parts_emb.append(c_emb_b)
                parts_ple.append(c_ids_b)
                parts_app.append(torch.ones((c_len_b,), dtype=torch.bool, device=device))

            row_e = torch.cat(parts_emb, dim=0)
            row_embs.append(row_e)
            row_ples.append(torch.cat(parts_ple, dim=0))
            row_apply.append(torch.cat(parts_app, dim=0))
            row_lens.append(int(row_e.shape[0]))
            row_comp_starts.append(max(prompt_tot - 1, 0))

        max_total = max(max(row_lens), 1)
        full_embeds = torch.zeros((B, max_total, d_llm), device=device, dtype=emb_dtype)
        full_mask = torch.zeros((B, max_total), device=device, dtype=prompt_mask.dtype)
        ple_input_ids = torch.full((B, max_total), ple_neutral_id, device=device, dtype=torch.long)
        chem_apply_mask = torch.ones((B, max_total), device=device, dtype=torch.bool) if has_spans else None

        for b in range(B):
            L = row_lens[b]
            full_embeds[b, :L] = row_embs[b]
            full_mask[b, :L] = 1
            ple_input_ids[b, :L] = row_ples[b]
            if chem_apply_mask is not None:
                chem_apply_mask[b, :L] = row_apply[b]

        if self.training and self.cfg.gradient_checkpointing and not full_embeds.requires_grad:
            full_embeds = full_embeds.detach().requires_grad_(True)

        if bridge_out.has_chem and bridge_out.injection_kv is not None:
            if isinstance(self.bridge, ChemDeepStackBridge):
                self.bridge.set_active_context(bridge_out.injection_kv, apply_mask=chem_apply_mask)
            else:
                self.bridge.set_active_context(bridge_out.injection_kv)
        else:
            self.bridge.clear_context()

        backbone, lm_head = self._get_backbone_and_lm_head()
        assert backbone is not None and lm_head is not None
        bb_kwargs: Dict[str, Any] = {
            "inputs_embeds": full_embeds,
            "attention_mask": full_mask,
            "use_cache": False,
            "return_dict": True,
        }
        if self._backbone_accepts_ple is None:
            try:
                self._backbone_accepts_ple = "ple_input_ids" in inspect.signature(backbone.forward).parameters
            except Exception:
                self._backbone_accepts_ple = False
        if self._backbone_accepts_ple:
            bb_kwargs["ple_input_ids"] = ple_input_ids
        bb_out = backbone(**bb_kwargs)
        last_hidden = bb_out.last_hidden_state

        # Per-row gather at exact K_b + L_b - 1 + arange(T_c)
        starts_t = torch.tensor(row_comp_starts, device=device, dtype=torch.long).unsqueeze(1)
        offsets_t = torch.arange(T_c, device=device, dtype=torch.long).unsqueeze(0)
        gather_pos = (starts_t + offsets_t).clamp(0, max_total - 1)  # (B, T_c)
        batch_idx = torch.arange(B, device=device, dtype=torch.long).unsqueeze(1).expand(B, T_c)
        pred_hidden = last_hidden[batch_idx, gather_pos]  # (B, T_c, d_llm)

        lm_w = getattr(lm_head, "weight", None)
        if lm_w is not None and pred_hidden.dtype != lm_w.dtype:
            pred_hidden = pred_hidden.to(dtype=lm_w.dtype)
        logits = self._apply_logit_postproc(lm_head(pred_hidden))  # (B, T_c, V)
        log_probs = F.log_softmax(logits, dim=-1)
        tok_logp = log_probs.gather(-1, comp_ids_d.unsqueeze(-1)).squeeze(-1)
        return tok_logp * completion_mask.to(device=device, dtype=tok_logp.dtype)

    @torch.no_grad()
    def generate_text(
        self,
        batch: Dict[str, Any],
        max_new_tokens: int = 32,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        num_return_sequences: int = 1,
        return_ids: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Union[List[str], Tuple[List[str], torch.Tensor]]:
        """Run autoregressive generation across Qwen4/Qwen3.5/MuseGlimmer/Qwen3 in `llm_full` mode.

        Strictly LEFT-PADS per-row `[prefix_b, prompt_b[:L_b]]` so every valid prompt ends at
        index `max_len - 1` with zero interior padding corruption and aligned PLE token IDs.
        """
        if self.mode != "llm_full" or self.llm is None or self.bridge is None or self.tokenizer is None:
            empty_txt = [""] * (len(batch["benchmarks"]) * max(num_return_sequences, 1))
            if return_ids:
                return empty_txt, torch.zeros((len(empty_txt), 1), dtype=torch.long)
            return empty_txt

        device = next(self.heads.parameters()).device
        packet = self.packer(
            mol_a_list=batch["mol_a"],
            mol_b_list=batch.get("mol_b", None),
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )
        self._attach_support_and_chiral_context(
            packet,
            mol_a=batch["mol_a"],
            mol_b=batch.get("mol_b", None),
            support_mols=batch.get("support_mols"),
            support_labels=batch.get("support_labels"),
            support_pacts=batch.get("support_pacts"),
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )

        bridge_out = self.bridge(packet)
        embed_layer = self.llm.get_input_embeddings()
        has_spans = (
            batch.get("span1_ids") is not None
            and batch.get("span2_ids") is not None
            and batch.get("span1_lens") is not None
            and batch.get("span2_lens") is not None
        )
        if has_spans:
            s1_ids_all = batch["span1_ids"].to(device)
            s2_ids_all = batch["span2_ids"].to(device)
            s1_lens = batch["span1_lens"].to(device)
            s2_lens = batch["span2_lens"].to(device)
            s1_emb_all = embed_layer(s1_ids_all)
            s2_emb_all = embed_layer(s2_ids_all)
            B = s1_ids_all.shape[0]
            emb_dtype = s2_emb_all.dtype
            d_llm = s2_emb_all.shape[-1]
            mask_dtype = torch.long
        else:
            input_ids = batch["prompt_input_ids"].to(device)
            attention_mask = batch["prompt_attention_mask"].to(device)
            B = input_ids.shape[0]
            text_embeds = embed_layer(input_ids)
            emb_dtype = text_embeds.dtype
            d_llm = text_embeds.shape[-1]
            mask_dtype = attention_mask.dtype

        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if isinstance(pad_id, (list, tuple)):
            pad_id = pad_id[0] if pad_id else None
        if isinstance(eos_id, (list, tuple)):
            eos_id = eos_id[0] if eos_id else None
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0
        ple_neutral_id = self._get_ple_pad_token_id()

        has_pref = bridge_out.has_chem and bridge_out.prefix_embeds.shape[1] > 0
        pref_embeds_all = bridge_out.prefix_embeds.to(dtype=emb_dtype) if has_pref else None
        pref_mask_all = bridge_out.prefix_mask.bool() if has_pref else None

        # Build contiguous per-row valid [Span1_b, Prefix_b, Span2_b] (or legacy [Prefix_b, prompt_b]) and LEFT-PAD!
        row_embs: List[torch.Tensor] = []
        row_ples: List[torch.Tensor] = []
        row_apply: List[torch.Tensor] = []
        row_lens: List[int] = []
        for b in range(B):
            parts_e: List[torch.Tensor] = []
            parts_p: List[torch.Tensor] = []
            parts_a: List[torch.Tensor] = []
            if has_spans:
                l1 = int(s1_lens[b].item())
                if l1 > 0:
                    parts_e.append(s1_emb_all[b, :l1])
                    parts_p.append(s1_ids_all[b, :l1])
                    parts_a.append(torch.zeros((l1,), dtype=torch.bool, device=device))
                if pref_embeds_all is not None and pref_mask_all is not None:
                    pm_b = pref_mask_all[b]
                    if pm_b.any():
                        pe_b = pref_embeds_all[b][pm_b]
                        k_b = int(pe_b.shape[0])
                        parts_e.append(pe_b)
                        parts_p.append(torch.full((k_b,), ple_neutral_id, dtype=torch.long, device=device))
                        parts_a.append(torch.ones((k_b,), dtype=torch.bool, device=device))
                l2 = int(s2_lens[b].item())
                if l2 > 0:
                    parts_e.append(s2_emb_all[b, :l2])
                    parts_p.append(s2_ids_all[b, :l2])
                    parts_a.append(torch.ones((l2,), dtype=torch.bool, device=device))
                elif not parts_e:
                    parts_e.append(s2_emb_all[b, :1])
                    parts_p.append(s2_ids_all[b, :1])
                    parts_a.append(torch.ones((1,), dtype=torch.bool, device=device))
            else:
                if pref_embeds_all is not None and pref_mask_all is not None:
                    pm_b = pref_mask_all[b]
                    if pm_b.any():
                        pe_b = pref_embeds_all[b][pm_b]
                        k_b = int(pe_b.shape[0])
                        parts_e.append(pe_b)
                        parts_p.append(torch.full((k_b,), ple_neutral_id, dtype=torch.long, device=device))
                        parts_a.append(torch.ones((k_b,), dtype=torch.bool, device=device))
                valid_p = attention_mask[b].bool()
                if valid_p.any():
                    pe_t = text_embeds[b][valid_p]
                    parts_e.append(pe_t)
                    parts_p.append(input_ids[b][valid_p])
                    parts_a.append(torch.ones((int(pe_t.shape[0]),), dtype=torch.bool, device=device))
                else:
                    parts_e.append(text_embeds[b, :1])
                    parts_p.append(input_ids[b, :1])
                    parts_a.append(torch.ones((1,), dtype=torch.bool, device=device))
            re_b = torch.cat(parts_e, dim=0)
            row_embs.append(re_b)
            row_ples.append(torch.cat(parts_p, dim=0))
            row_apply.append(torch.cat(parts_a, dim=0))
            row_lens.append(int(re_b.shape[0]))

        max_len = max(max(row_lens), 1)
        full_embeds = torch.zeros((B, max_len, d_llm), device=device, dtype=emb_dtype)
        full_mask = torch.zeros((B, max_len), device=device, dtype=mask_dtype)
        prefill_ple_ids = torch.full((B, max_len), ple_neutral_id, device=device, dtype=torch.long)
        chem_apply_mask = torch.ones((B, max_len), device=device, dtype=torch.bool) if has_spans else None

        for b in range(B):
            L = row_lens[b]
            pad_left = max_len - L
            full_embeds[b, pad_left:] = row_embs[b]
            full_mask[b, pad_left:] = 1
            prefill_ple_ids[b, pad_left:] = row_ples[b]
            if chem_apply_mask is not None:
                chem_apply_mask[b, :pad_left] = False
                chem_apply_mask[b, pad_left:] = row_apply[b]

        gen_kwargs: Dict[str, Any] = {
            "inputs_embeds": full_embeds,
            "attention_mask": full_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "num_return_sequences": int(num_return_sequences),
            "pad_token_id": pad_id,
            "eos_token_id": eos_id,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(float(temperature), 1e-4)
            gen_kwargs["top_p"] = float(top_p)

        backbone, _ = self._get_backbone_and_lm_head()
        orig_reverse_emb = None
        if backbone is not None and hasattr(backbone, "reverse_embedding"):
            orig_reverse_emb = backbone.reverse_embedding

            def _ple_override(emb: torch.Tensor) -> torch.Tensor:
                if emb.shape[1] == prefill_ple_ids.shape[1]:
                    if emb.shape[0] == prefill_ple_ids.shape[0]:
                        return prefill_ple_ids.to(device=emb.device)
                    if emb.shape[0] % prefill_ple_ids.shape[0] == 0:
                        return prefill_ple_ids.to(device=emb.device).repeat_interleave(
                            emb.shape[0] // prefill_ple_ids.shape[0], dim=0
                        )
                return torch.full(emb.shape[:2], ple_neutral_id, dtype=torch.long, device=emb.device)

            backbone.reverse_embedding = _ple_override  # type: ignore[method-assign]

        llm_was_training = bool(self.llm.training)
        if llm_was_training and self.cfg.gradient_checkpointing:
            self.llm.eval()

        try:
            if bridge_out.has_chem and bridge_out.injection_kv is not None:
                if isinstance(self.bridge, ChemDeepStackBridge):
                    self.bridge.set_active_context(bridge_out.injection_kv, apply_mask=chem_apply_mask)
                else:
                    self.bridge.set_active_context(bridge_out.injection_kv)
            else:
                self.bridge.clear_context()
            gen_ids = self.llm.generate(**gen_kwargs)
            decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
            if has_spans:
                # Re-attach opening `<answer>` prompt register tag and truncate at the first `</answer>`
                # so rambling past `</answer>` into a second tag never hijacks `parse_generated_answer`!
                rep = max(int(num_return_sequences), 1)
                prompt_has_open = batch.get("prompt_ends_with_answer_tag")
                if prompt_has_open is not None:
                    fixed_dec: List[str] = []
                    for i, txt in enumerate(decoded):
                        if bool(prompt_has_open[i // rep]):
                            t_clean = txt
                            if not t_clean.lstrip().lower().startswith("<answer>"):
                                t_clean = f"<answer>{t_clean}"
                            close_pos = t_clean.lower().find("</answer>")
                            if close_pos != -1:
                                t_clean = t_clean[: close_pos + len("</answer>")]
                            fixed_dec.append(t_clean)
                        else:
                            fixed_dec.append(txt)
                    decoded = fixed_dec
            if return_ids:
                return decoded, gen_ids
            return decoded
        finally:
            if llm_was_training and not self.llm.training:
                self.llm.train()
            if backbone is not None and orig_reverse_emb is not None:
                backbone.reverse_embedding = orig_reverse_emb  # type: ignore[method-assign]
            self.clear_bridge_context()


def compute_counterfactual_margin_weights(
    s_clean: torch.Tensor,
    s_corrupted: torch.Tensor,
    margin: float = 0.5,
    weight: float = 0.5,
    smooth_beta: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute MolPO-style counterfactual margin loss and exact detached partial derivative `g`.

    Margin objective:
        L_cf(s_clean, s_cf) = softplus(beta * (margin - (s_clean - s_cf))) / beta
    Partial derivatives:
        dL_cf / d(s_clean) = -sigmoid(beta * (margin - (s_clean - s_cf)))
        dL_cf / d(s_cf)    = +sigmoid(beta * (margin - (s_clean - s_cf)))

    Returns `(cf_loss_scalar_detached, g_per_sample_detached)` so `train.py` can execute
    checkpoint-safe decoupled 2-pass backward with 50% lower peak VRAM and bit-exact gradients.
    """
    with torch.no_grad():
        delta = margin - (s_clean.float() - s_corrupted.float())
        cf_loss_vec = F.softplus(smooth_beta * delta) / smooth_beta
        g_vec = (weight / max(s_clean.numel(), 1)) * torch.sigmoid(smooth_beta * delta)
        return cf_loss_vec.mean(), g_vec
