"""Fast Stage-1 Cached-LLM-Assay Contrastive Dual-Encoder Pretraining for QuVis-Pharm v4.

Closes the Stage-2 optimization gap in ~2-3 minutes on a single GPU BEFORE Stage-2 LLM
fine-tuning starts:
  1. `extract_llm_assay_embeddings`: Runs ONE frozen `no_grad()` batched pass of the target
     frontier LLM (Qwen3.5-9B/4B/2B, Qwen4-35B-A3B, etc.) over the ~5,400 unique Span-1
     bioassay strings (`"Bioassay: {assay_text}\\n"`) — matching Stage-2 `_run_llm_forward`
     Span-1 hidden states bit-for-bit — and caches `assays_<slug>.pt` (~40 MB).
  2. `Stage1DualEncoderModel`: Instantiates the EXACT same `packer`, `target_esm2_proj`,
     `eta_esm2`, and `heads` modules (`d_hidden == d_llm`) as Stage-2 `QuantumVisionLLM`
     with `*_llm_res_gate = 0.0`, so 100% of converged Stage-1 weights transfer verbatim into
     Stage 2 with zero Step-0 regression!
  3. Trains at `batch_size = 256` for 15 epochs (~4,600 optimizer steps) across ALL 79,008
     `fsmol_zeroshot` rows + `fsmol_stereo_cliff` (direct 3D-chiral prototypical support head)
     + `chidek_optical` (strictly `0o` odd head), runs full 3-Way Anti-Illusion Test Evaluation
     (`clean`, `zero`, `shuffle`, `assay_shuffle`, `mirror`), and writes `results/stage1_dual_*.json`
     in the exact `scripts/analyze_results.py` schema.

CLI Usage:
  python -m quvis_pharm.stage1_pretrain \\
      --llm-name Qwen/Qwen3.5-9B \\
      --arm quantum_vision \\
      --benchmarks fsmol_zeroshot fsmol_stereo_cliff chidek_optical \\
      --data-dir data/processed \\
      --cache-dir data/cache \\
      --out-dir runs/exp/stage1_dual \\
      --epochs 15 --batch-size 256 --seed 42
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from quvis_pharm.baselines import compute_hashed_assay_bow
from quvis_pharm.eval_suite import (
    _build_global_assay_shuffle,
    _build_global_mol_shuffle,
    _finite_float,
    compute_benchmark_metrics,
    compute_control_drops,
    compute_mirror_sensitivity,
)
from quvis_pharm.model import (
    VALID_ARMS,
    ChemFeaturePacker,
    FeatureDims,
    ModelConfig,
    QuantumVisionLLM,
    TaskReadoutHeads,
    canonical_benchmark,
    compute_task_loss_per_sample,
    resolve_device_and_dtype,
)
from quvis_pharm.train import (
    FeatureCacheStore,
    _assay_id_to_int,
    _is_gate_param,
    _is_no_weight_decay_param,
    atomic_torch_save,
    atomic_write_json,
    load_task_records,
    parse_benchmark_list,
    safe_auroc,
    safe_delta_auprc,
    seed_everything,
)

logger = logging.getLogger("quvis_pharm.stage1")


# ---------------------------------------------------------------------------
# Exact Span-1 Bioassay String Formatting (Matches QuantumMolDataset 100%)
# ---------------------------------------------------------------------------

def llm_cache_slug(llm_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(llm_name).strip()).strip("_").lower()
    return slug or "llm"


def format_span1_assay_text(
    assay_text: str,
    support_mol_ids: Optional[Sequence[Any]] = None,
    support_labels: Optional[Sequence[Any]] = None,
    support_pacts: Optional[Sequence[Any]] = None,
) -> str:
    """Build the EXACT Span-1 `assay_text` string constructed by `QuantumMolDataset.__getitem__`."""
    a_txt = str(assay_text or "").strip()
    sup_ids = list(support_mol_ids or [])
    if sup_ids and a_txt:
        sup_lbls = [int(x) for x in (support_labels or [])]
        sup_pacts = list(support_pacts or [])
        parts_s = [
            f"S{si + 1}: {'Active' if sl == 1 else 'Inactive'}"
            + (
                f" (pAct={float(sp_v):.1f})"
                if sp_v is not None and math.isfinite(float(sp_v))
                else ""
            )
            for si, (sl, sp_v) in enumerate(zip(sup_lbls, sup_pacts))
        ]
        a_txt = f"{a_txt} | Support ligands ({len(sup_ids)}): {'; '.join(parts_s)}"
    return a_txt


def record_span1_assay_text(rec: Dict[str, Any]) -> str:
    meta = rec.get("metadata") or {}
    return format_span1_assay_text(
        str(rec.get("assay_text") or ""),
        meta.get("support_mol_ids"),
        meta.get("support_labels"),
        meta.get("support_pacts"),
    )


def _peel_text_backbone(llm_model: nn.Module) -> nn.Module:
    """Return text decoder backbone matching `QuantumVisionLLM._get_backbone_and_lm_head()`."""
    causal_lm: nn.Module = llm_model
    if hasattr(causal_lm, "base_model") and hasattr(causal_lm.base_model, "model"):
        causal_lm = causal_lm.base_model.model
    inner = getattr(causal_lm, "model", None) or getattr(causal_lm, "transformer", None)
    if inner is not None and hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
        return inner.language_model
    if hasattr(causal_lm, "language_model") and isinstance(causal_lm.language_model, nn.Module):
        return causal_lm.language_model
    return inner if inner is not None else causal_lm


def _pin_large_ple_on_cpu_if_needed(llm_model: nn.Module, device: torch.device) -> None:
    """Move `llm_model` to `device` while keeping >50M-param Qwen4 PLE n-gram tables pinned on CPU (<140 GiB)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        llm_model.to(device)
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
    ngram_owners: List[Tuple[nn.Module, str, nn.Module]] = []
    if total_mem < 140 * (1024 ** 3):
        for mod in llm_model.modules():
            ngram = getattr(mod, "ngram_embedding", None)
            if isinstance(ngram, nn.Module):
                w = getattr(ngram, "weight", None)
                if isinstance(w, torch.Tensor) and w.numel() > 50_000_000:
                    ngram_owners.append((mod, "ngram_embedding", ngram))
    if ngram_owners:
        for owner, attr, _ in ngram_owners:
            setattr(owner, attr, None)
        try:
            llm_model.to(device)
        finally:
            for owner, attr, ngram_mod in ngram_owners:
                setattr(owner, attr, ngram_mod)
    else:
        llm_model.to(device)


# ---------------------------------------------------------------------------
# Step 1A: Frozen Base LLM Span-1 Assay Embedding Extractor
# ---------------------------------------------------------------------------

def extract_llm_assay_embeddings(
    *,
    llm_name: str,
    assay_texts: Sequence[str],
    cache_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    dtype_str: str = "bf16",
    load_in_4bit: bool = False,
    batch_size: int = 32,
    max_seq_len: int = 512,
    llm_override: Optional[nn.Module] = None,
    tokenizer_override: Optional[Any] = None,
) -> Tuple[Dict[str, torch.Tensor], int]:
    """Extract & cache frozen base LLM Span-1 hidden states `h_assay` for all unique assay texts.

    Uses the EXACT same OOM-proof loader (`QuantumVisionLLM.load_base_llm_and_tokenizer`),
    fixed Span-1 cap (`max(64, max_seq_len - 192)`), neutral PLE padding, causal backbone forward,
    and per-row Span-1 mean-pooling over `[:len(ids)]` as Stage-2 `_run_llm_forward` so Stage-1
    `h_assay` lives in the exact Stage-2 hidden space (BF16 zero-overflow storage).
    """
    unique_texts = sorted({str(t).strip() for t in assay_texts if str(t or "").strip()})
    emb_map: Dict[str, torch.Tensor] = {}
    d_hidden = 0

    if cache_path is not None and cache_path.exists():
        try:
            blob = torch.load(cache_path, map_location="cpu", weights_only=False)
            if isinstance(blob, dict) and isinstance(blob.get("embeddings"), dict):
                saved_llm = str(blob.get("llm_name") or "")
                saved_msl = int(blob.get("max_seq_len") or max_seq_len)
                saved_4bit = bool(blob.get("load_in_4bit", False))
                saved_pool = str(blob.get("pooling") or "last")
                if (
                    (not saved_llm or saved_llm == llm_name)
                    and saved_msl == int(max_seq_len)
                    and saved_4bit == bool(load_in_4bit)
                    and saved_pool == "mean"
                ):
                    emb_map = {str(k): v.detach().cpu() for k, v in blob["embeddings"].items() if isinstance(v, torch.Tensor)}
                    d_hidden = int(blob.get("d_hidden") or 0)
                    if d_hidden == 0 and emb_map:
                        d_hidden = int(next(iter(emb_map.values())).numel())
                else:
                    logger.info(
                        "Assay cache %s settings mismatch (saved llm=%s msl=%d 4bit=%s pool=%s vs requested %s %d %s mean); re-extracting.",
                        cache_path, saved_llm, saved_msl, saved_4bit, saved_pool, llm_name, int(max_seq_len), bool(load_in_4bit),
                    )
        except Exception as exc:
            logger.warning("Could not read existing assay cache %s (%s); will re-extract.", cache_path, exc)

    missing = [t for t in unique_texts if t not in emb_map]
    if not missing:
        if d_hidden == 0 and emb_map:
            d_hidden = int(next(iter(emb_map.values())).numel())
        logger.info("Reusing cached Span-1 LLM assay embeddings (%d assays, d=%d) from %s.", len(emb_map), d_hidden, cache_path)
        return emb_map, d_hidden

    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_locally = False
    llm_model = llm_override
    tokenizer = tokenizer_override
    eff_4bit = bool(load_in_4bit)
    backbone = embed_layer = out = last_h = inputs_embeds = bb_kwargs = None

    try:
        if llm_model is None or tokenizer is None:
            loaded_locally = True
            logger.info("Loading frozen base LLM %s to extract %d Span-1 assay embeddings...", llm_name, len(missing))
            llm_model, tokenizer, eff_4bit = QuantumVisionLLM.load_base_llm_and_tokenizer(
                llm_name,
                dtype_str=dtype_str if dev.type == "cuda" else "fp32",
                load_in_4bit=bool(load_in_4bit and dev.type == "cuda"),
                drop_vision_tower=True,
            )
            if dev.type != "cuda":
                llm_model.to(dev)

        llm_model.eval()
        backbone = _peel_text_backbone(llm_model)
        embed_layer = llm_model.get_input_embeddings()
        d_hidden = QuantumVisionLLM._infer_llm_hidden_size(llm_model)
        accepts_ple = False
        try:
            accepts_ple = "ple_input_ids" in inspect.signature(backbone.forward).parameters
        except Exception:
            accepts_ple = False

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if isinstance(pad_id, (list, tuple)):
            pad_id = pad_id[0] if pad_id else 0
        eos_raw = getattr(tokenizer, "eos_token_id", None)
        eos_set = set(int(x) for x in eos_raw if x is not None) if isinstance(eos_raw, (list, tuple)) else ({int(eos_raw)} if eos_raw is not None else set())
        if pad_id is None:
            pad_id = next(iter(eos_set), 0)
        # Neutral non-EOS PLE padding token matching Stage-2 `_get_ple_pad_token_id()`
        ple_pad_id = 1 if 1 not in eos_set else 0
        for probe_s in (" ", ".", ","):
            try:
                p_ids = tokenizer.encode(probe_s, add_special_tokens=False)
                if p_ids and int(p_ids[0]) not in eos_set:
                    ple_pad_id = int(p_ids[0])
                    break
            except Exception:
                pass

        # Shared fixed Span-1 cap (identical to QuantumBatchCollator -> bit-exact Span-1 tokens!)
        max_s1_budget = max(64, int(max_seq_len) - 192)
        encoded_items: List[Tuple[str, List[int]]] = []
        for a_txt in missing:
            ids = tokenizer.encode(f"Bioassay: {a_txt}\n", add_special_tokens=False)
            if not ids:
                ids = [int(pad_id)]
            elif len(ids) > max_s1_budget:
                h_keep = max(8, int(max_s1_budget * 0.75))
                t_keep = max(0, max_s1_budget - h_keep)
                ids = ids[:h_keep] + (ids[-t_keep:] if t_keep > 0 else [])
            encoded_items.append((a_txt, ids))

        # Length-sort for minimal padding waste -> 3x faster extraction!
        encoded_items.sort(key=lambda x: len(x[1]))
        t0 = time.time()
        emb_dev = embed_layer.weight.device if getattr(embed_layer, "weight", None) is not None else dev

        with torch.no_grad():
            for start in range(0, len(encoded_items), max(1, int(batch_size))):
                chunk = encoded_items[start : start + max(1, int(batch_size))]
                B_c = len(chunk)
                max_l = max(len(x[1]) for x in chunk)
                input_ids = torch.full((B_c, max_l), int(pad_id), dtype=torch.long, device=emb_dev)
                ple_ids = torch.full((B_c, max_l), int(ple_pad_id), dtype=torch.long, device=emb_dev)
                attn_mask = torch.zeros((B_c, max_l), dtype=torch.long, device=emb_dev)
                for b, (_, ids) in enumerate(chunk):
                    L = len(ids)
                    t_ids = torch.tensor(ids, dtype=torch.long, device=emb_dev)
                    input_ids[b, :L] = t_ids
                    ple_ids[b, :L] = t_ids
                    attn_mask[b, :L] = 1

                inputs_embeds = embed_layer(input_ids)
                bb_kwargs = {
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": attn_mask,
                    "use_cache": False,
                    "return_dict": True,
                }
                if accepts_ple:
                    bb_kwargs["ple_input_ids"] = ple_ids
                out = backbone(**bb_kwargs)
                last_h = out.last_hidden_state
                # v5 Isotropic Span-1 per-row mean-pooling over exact valid slice `[:len(ids)]`
                # (zero `0.0 * NaN` pad hazard & bit-exact reduction order with Stage-2 `_run_llm_forward`!)
                save_dt = torch.float16 if last_h.dtype == torch.float16 else torch.bfloat16
                for b, (a_txt, ids) in enumerate(chunk):
                    emb_map[a_txt] = (
                        last_h[b, : len(ids)].float().mean(dim=0).detach().to(device="cpu", dtype=save_dt).clone()
                    )

                if (start // max(1, int(batch_size))) % 25 == 0 or (start + B_c) >= len(encoded_items):
                    logger.info(
                        "[Stage1-AssayExtract] %d/%d assays extracted (%.1fs)",
                        min(start + B_c, len(encoded_items)),
                        len(encoded_items),
                        time.time() - t0,
                    )

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_torch_save(
                cache_path,
                {
                    "llm_name": llm_name,
                    "d_hidden": int(d_hidden),
                    "max_seq_len": int(max_seq_len),
                    "load_in_4bit": bool(eff_4bit),
                    "pooling": "mean",
                    "num_assays": len(emb_map),
                    "embeddings": emb_map,
                },
            )
            logger.info("Saved %d Span-1 LLM assay embeddings (d=%d) -> %s", len(emb_map), d_hidden, cache_path)
    finally:
        # Release ALL local GPU references BEFORE gc.collect() / empty_cache() so 18-65 GB VRAM frees immediately!
        backbone = embed_layer = out = last_h = inputs_embeds = bb_kwargs = None
        if loaded_locally:
            llm_model = None
            tokenizer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    return emb_map, int(d_hidden)


# ---------------------------------------------------------------------------
# Step 1B: Exact Weight-Shared Stage-1 Dual-Encoder Container
# ---------------------------------------------------------------------------

class Stage1DualEncoderModel(nn.Module):
    """Lightweight Stage-1 model using the EXACT `packer`, `target_esm2_proj`, `eta_esm2`,
    and `heads` architecture & parameter names as Stage-2 `QuantumVisionLLM`.

    Runs in ~25 ms/batch at `batch_size = 256` with frozen cached Span-1 `h_assay` (no LLM forward!),
    keeping `*_llm_res_gate = 0.0` (frozen) so 100% of converged weights load verbatim into Stage 2.
    """

    def __init__(self, cfg: ModelConfig, d_hidden: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_hidden = int(d_hidden)
        self.packer = ChemFeaturePacker(
            arm=cfg.arm,
            feature_dims=cfg.feature_dims,
            d_level=cfg.d_level,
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
        esm2_d = int(cfg.feature_dims.target_esm2_dim) if cfg.feature_dims.has_target_esm2 else 0
        bow_d = int(cfg.feature_dims.assay_bow_dim) if cfg.head_version >= 5 else 0
        self.heads = TaskReadoutHeads(
            d_hidden=self.d_hidden,
            d_atom=cfg.d_level,
            dropout=cfg.dropout,
            head_version=cfg.head_version,
            esm2_dim=esm2_d,
            assay_bow_dim=bow_d,
        )
        # Keep LLM residual gates strictly at 0.0 and freeze unused Stage-2 LLM subheads during
        # Stage 1 (so AdamW never decays unused random weights!). If `not has_chem` (e.g. smiles_only),
        # enable LLM residual heads cleanly so standalone CLI invocation still trains!
        if self.packer.has_chem:
            with torch.no_grad():
                self.heads.fsmol_llm_res_gate.fill_(0.0)
                self.heads.cliff_llm_res_gate.fill_(0.0)
                self.heads.chidek_llm_res_gate.fill_(0.0)
            self.heads.fsmol_llm_res_gate.requires_grad_(False)
            self.heads.cliff_llm_res_gate.requires_grad_(False)
            self.heads.chidek_llm_res_gate.requires_grad_(False)
            for sub_mod in (
                self.heads.fsmol_cls,
                self.heads.fsmol_reg,
                self.heads.stereo_cliff_cls,
                self.heads.chidek_cls,
            ):
                for p in sub_mod.parameters():
                    p.requires_grad_(False)
        else:
            with torch.no_grad():
                self.heads.fsmol_llm_res_gate.fill_(1.0)
                self.heads.cliff_llm_res_gate.fill_(1.0)
                self.heads.chidek_llm_res_gate.fill_(1.0)

        # Legacy v3/v4 ESM-2 projector (in v5, ESM-2 lives cleanly at unit norm inside TaskReadoutHeads!)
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

    def forward_benchmark(
        self,
        benchmark: str,
        *,
        mol_a: Sequence[Optional[Dict[str, Any]]],
        mol_b: Optional[Sequence[Optional[Dict[str, Any]]]] = None,
        h_assay: torch.Tensor,
        assay_bow: Optional[torch.Tensor] = None,
        target_esm2: Optional[torch.Tensor] = None,
        has_target_esm2: Optional[torch.Tensor] = None,
        support_mols: Optional[Sequence[Sequence[Dict[str, Any]]]] = None,
        support_labels: Optional[Sequence[Sequence[int]]] = None,
        support_pacts: Optional[Sequence[Sequence[Optional[float]]]] = None,
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        device = next(self.heads.parameters()).device
        B = len(mol_a)
        packet = self.packer(
            mol_a_list=mol_a,
            mol_b_list=mol_b,
            device=device,
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            generator=generator,
        )

        if support_mols is not None and any(bool(s) for s in support_mols):
            q_ev_sup = (
                torch.where(
                    packet.is_pair.unsqueeze(-1),
                    0.5 * (packet.global_even_a + packet.global_even_b),
                    packet.global_even_a,
                )
                if (packet.global_even_a is not None and packet.global_even_b is not None)
                else packet.global_even_a
            )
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

        h_as = h_assay.to(device=device, dtype=torch.float32)
        if self.target_esm2_proj is not None and self.eta_esm2 is not None and target_esm2 is not None:
            t_esm = target_esm2.to(device=device, dtype=torch.float32)
            if has_target_esm2 is not None:
                tm_f = has_target_esm2.to(device=device, dtype=torch.float32).unsqueeze(-1)
            else:
                tm_f = (t_esm.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
            h_as = h_as + torch.tanh(self.eta_esm2).float() * self.target_esm2_proj(t_esm).float() * tm_f

        chem_pooled = packet.global_summary if (packet.has_chem and not packet.is_zeroed) else None
        chem_even = (
            packet.global_even
            if (packet.has_chem and packet.global_even is not None and not packet.is_zeroed)
            else chem_pooled
        )
        chem_odd = packet.global_odd if (packet.has_chem and not packet.is_zeroed) else None
        cea = packet.global_even_a if (packet.has_chem and not packet.is_zeroed) else None
        ceb = packet.global_even_b if (packet.has_chem and not packet.is_zeroed) else None
        coa = packet.global_odd_a if (packet.has_chem and not packet.is_zeroed) else None
        cob = packet.global_odd_b if (packet.has_chem and not packet.is_zeroed) else None
        se = packet.support_even if (packet.support_even is not None and not packet.is_zeroed) else None
        so = packet.support_odd if (packet.support_odd is not None and not packet.is_zeroed) else None
        lc = (
            packet.local_chiral_scores
            if (packet.local_chiral_scores is not None and not packet.is_zeroed)
            else None
        )

        return self.heads.predict_benchmark(
            benchmark,
            h_as,
            h_assay=h_as,
            assay_bow=(assay_bow.to(device) if assay_bow is not None else None),
            target_esm2=(target_esm2.to(device) if target_esm2 is not None else None),
            has_target_esm2=(has_target_esm2.to(device) if has_target_esm2 is not None else None),
            chem_pooled=chem_pooled,
            chem_even=chem_even,
            chem_odd=chem_odd,
            chem_even_a=cea,
            chem_even_b=ceb,
            chem_odd_a=coa,
            chem_odd_b=cob,
            support_even=se,
            support_odd=so,
            local_chiral_scores=lc,
            is_zeroed=packet.is_zeroed,
        )

    def transferable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Return CPU state dict matching Stage-2 `QuantumVisionLLM` keys verbatim
        (omitting Stage-2-only frozen `*_cls`/`fsmol_reg` subheads when `has_chem` is True)."""
        _skip_s2_subheads = (
            ("heads.fsmol_cls.", "heads.fsmol_reg.", "heads.stereo_cliff_cls.", "heads.chidek_cls.")
            if self.packer.has_chem
            else ()
        )
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if any(k.startswith(pref) for pref in _skip_s2_subheads):
                continue
            out[k] = v.detach().cpu().clone()
        return out


# ---------------------------------------------------------------------------
# Fast Batch Assembly, Symmetric In-Batch Contrastive Loss & Epoch Scheduling
# ---------------------------------------------------------------------------

def _assemble_stage1_batch(
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    d_hidden: int,
    *,
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
    assay_bow_dim: int = 2048,
    mol_id_override: Optional[Sequence[List[str]]] = None,
    assay_text_override: Optional[Sequence[str]] = None,
    target_id_override: Optional[Sequence[str]] = None,
    support_override: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    B = len(records)
    mol_a: List[Dict[str, Any]] = []
    mol_b: List[Optional[Dict[str, Any]]] = []
    has_any_b = False
    h_assay = torch.zeros((B, d_hidden), dtype=torch.float32)
    assay_bow = torch.zeros((B, int(assay_bow_dim)), dtype=torch.float32)
    esm_dim = int(cache.target_esm2_dim)
    target_esm2 = torch.zeros((B, esm_dim), dtype=torch.float32) if esm_dim > 0 else None
    has_esm2 = torch.zeros((B,), dtype=torch.bool) if esm_dim > 0 else None
    sup_mols: List[List[Dict[str, Any]]] = []
    sup_lbls: List[List[int]] = []
    sup_pacts: List[List[Optional[float]]] = []
    y_cls = torch.full((B,), float("nan"), dtype=torch.float32)
    y_reg = torch.full((B,), float("nan"), dtype=torch.float32)
    assay_ids = torch.zeros((B,), dtype=torch.long)
    target_ids: List[str] = []
    mol_a_ids: List[str] = []

    for i, rec in enumerate(records):
        bm = canonical_benchmark(rec.get("benchmark", ""))
        meta = rec.get("metadata") or {}
        mids = list(mol_id_override[i]) if mol_id_override is not None else list(rec.get("mol_ids") or [])
        mol_a_ids.append(str(mids[0]) if mids else "")
        ma = cache.get(str(mids[0])) if len(mids) >= 1 else {"mol_id": "missing_a"}
        mb = cache.get(str(mids[1])) if len(mids) >= 2 else None
        mol_a.append(ma)
        mol_b.append(mb)
        if mb is not None:
            has_any_b = True

        sup_src = (support_override[i] or {}) if support_override is not None else meta
        s_ids = list(sup_src.get("support_mol_ids") or [])
        s_lbls = [int(x) for x in (sup_src.get("support_labels") or [])]
        s_pacts = list(sup_src.get("support_pacts") or [])
        sup_mols.append([cache.get(str(smid)) for smid in s_ids])
        sup_lbls.append(s_lbls)
        sup_pacts.append(s_pacts)

        raw_a_txt = str(assay_text_override[i]) if assay_text_override is not None else str(rec.get("assay_text") or "")
        span1_key = format_span1_assay_text(raw_a_txt, s_ids, s_lbls, s_pacts)
        vec = assay_embs.get(span1_key)
        if vec is None and raw_a_txt.strip():
            vec = assay_embs.get(raw_a_txt.strip())
        if vec is not None:
            h_assay[i] = vec.float()[:d_hidden]
        if span1_key:
            if bow_cache is not None:
                bv = bow_cache.get(span1_key)
                if bv is None:
                    bv = torch.from_numpy(compute_hashed_assay_bow(span1_key, dim=int(assay_bow_dim)))
                    bow_cache[span1_key] = bv
                assay_bow[i] = bv
            else:
                assay_bow[i] = torch.from_numpy(compute_hashed_assay_bow(span1_key, dim=int(assay_bow_dim)))

        tid_cur = str(target_id_override[i]) if target_id_override is not None else str(meta.get("target_chembl_id") or "")
        target_ids.append(tid_cur)
        if target_esm2 is not None and has_esm2 is not None:
            tv_e = cache.get_target_esm2(tid_cur)
            if tv_e is not None:
                target_esm2[i] = tv_e[:esm_dim]
                has_esm2[i] = True

        tv = rec.get("target_value")
        if tv is not None and math.isfinite(float(tv)):
            y_cls[i] = float(tv)
        if bm == "fsmol_zeroshot":
            rp = meta.get("pact")
            if rp is not None and math.isfinite(float(rp)):
                y_reg[i] = (float(rp) - 6.5) / 1.2
        elif bm == "fsmol_stereo_cliff":
            rdp = meta.get("delta_pact")
            if rdp is not None and math.isfinite(float(rdp)):
                y_reg[i] = float(rdp) / 1.5
        assay_ids[i] = _assay_id_to_int(str(meta.get("assay_chembl_id") or ""))

    return {
        "mol_a": mol_a,
        "mol_b": mol_b if has_any_b else None,
        "mol_a_ids": mol_a_ids,
        "target_ids": target_ids,
        "h_assay": h_assay,
        "assay_bow": assay_bow,
        "target_esm2": target_esm2,
        "has_target_esm2": has_esm2,
        "support_mols": sup_mols,
        "support_labels": sup_lbls,
        "support_pacts": sup_pacts,
        "targets": {
            "y_cls": y_cls,
            "y_cls_mask": torch.isfinite(y_cls),
            "y_reg": y_reg,
            "y_reg_mask": torch.isfinite(y_reg),
            "assay_ids": assay_ids,
        },
    }


def _in_batch_cross_assay_infonce(
    z_assay: torch.Tensor,
    z_chem: torch.Tensor,
    assay_ids: torch.Tensor,
    y_cls: torch.Tensor,
    scale: torch.Tensor,
    *,
    target_ids: Optional[Sequence[str]] = None,
    mol_ids: Optional[Sequence[str]] = None,
) -> Optional[torch.Tensor]:
    """Symmetric in-batch InfoNCE deduplicated by assay, protein target, AND molecule ID
    so distinct assays on the SAME protein target never collide as false negatives!"""
    pos_mask = (y_cls > 0.5) & torch.isfinite(y_cls) & (assay_ids != 0)
    pos_idxs = pos_mask.nonzero(as_tuple=False).view(-1).tolist()
    if len(pos_idxs) < 4:
        return None
    seen_a: set[int] = set()
    seen_t: set[str] = set()
    seen_m: set[str] = set()
    keep: List[int] = []
    for idx in pos_idxs:
        aid = int(assay_ids[idx].item())
        tid = str(target_ids[idx]) if (target_ids is not None and idx < len(target_ids)) else ""
        mid = str(mol_ids[idx]) if (mol_ids is not None and idx < len(mol_ids)) else ""
        if aid in seen_a or (tid and tid in seen_t) or (mid and mid in seen_m):
            continue
        seen_a.add(aid)
        if tid:
            seen_t.add(tid)
        if mid:
            seen_m.add(mid)
        keep.append(idx)
    if len(keep) < 4:
        return None
    idx_t = torch.tensor(keep, device=z_assay.device, dtype=torch.long)
    za_u = z_assay[idx_t]
    zc_u = z_chem[idx_t]
    temp = scale.detach().float().clamp(2.0, 10.0)
    sim = (za_u @ zc_u.T) * temp  # (M, M)
    labels = torch.arange(len(keep), device=z_assay.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


def _build_epoch_paired_fsmol_batches(
    records: Sequence[Dict[str, Any]],
    batch_size: int,
    rng: np.random.Generator,
) -> List[List[int]]:
    """Build full-epoch batches visiting EVERY training row while packing `(active, inactive)` pairs
    from ~batch_size//2 distinct ChEMBL assays into every batch (powers within-assay ranking + InfoNCE!)."""
    by_assay_pos: Dict[str, List[int]] = defaultdict(list)
    by_assay_neg: Dict[str, List[int]] = defaultdict(list)
    leftovers: List[int] = []

    for idx, rec in enumerate(records):
        aid = str((rec.get("metadata") or {}).get("assay_chembl_id") or "")
        if int(rec.get("target_value", 0)) == 1:
            by_assay_pos[aid].append(idx)
        else:
            by_assay_neg[aid].append(idx)

    pairs: List[Tuple[int, int]] = []
    for aid in sorted(set(by_assay_pos.keys()) | set(by_assay_neg.keys())):
        ps = list(by_assay_pos.get(aid, []))
        ns = list(by_assay_neg.get(aid, []))
        rng.shuffle(ps)
        rng.shuffle(ns)
        n_pair = min(len(ps), len(ns))
        for k in range(n_pair):
            pairs.append((ps[k], ns[k]))
        if len(ps) > n_pair:
            if ns:
                for k in range(n_pair, len(ps)):
                    pairs.append((ps[k], ns[k % len(ns)]))
            else:
                leftovers.extend(ps[n_pair:])
        if len(ns) > n_pair:
            if ps:
                for k in range(n_pair, len(ns)):
                    pairs.append((ps[k % len(ps)], ns[k]))
            else:
                leftovers.extend(ns[n_pair:])

    rng.shuffle(pairs)
    flat: List[int] = []
    for p_i, n_i in pairs:
        flat.append(p_i)
        flat.append(n_i)
    if leftovers:
        rng.shuffle(leftovers)
        flat.extend(leftovers)

    bs = max(2, int(batch_size))
    batches: List[List[int]] = []
    for start in range(0, len(flat), bs):
        chunk = flat[start : start + bs]
        if len(chunk) >= 2:
            batches.append(chunk)
    return batches


def _build_pair_grouped_batches(
    records: Sequence[Dict[str, Any]],
    batch_size: int,
    rng: np.random.Generator,
    *,
    oversample_enantiomers: bool = False,
) -> List[List[int]]:
    """Group matched `(ab, ba)` or `(R, S)` pairs together in batches (preserves exact symmetry!)."""
    by_pair: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        pid = str((rec.get("metadata") or {}).get("pair_id") or f"row_{idx}")
        by_pair[pid].append(idx)
    groups: List[List[int]] = []
    for grp in by_pair.values():
        groups.append(grp)
        if oversample_enantiomers:
            meta0 = records[grp[0]].get("metadata") or {}
            rel = str(meta0.get("subset") or meta0.get("stereo_relation") or "").lower()
            if rel == "enantiomer":
                groups.append(grp)
    rng.shuffle(groups)
    flat = [i for grp in groups for i in grp]
    bs = max(2, int(batch_size))
    return [flat[s : s + bs] for s in range(0, len(flat), bs) if len(flat[s : s + bs]) >= 2]


# ---------------------------------------------------------------------------
# Fast Stage-1 Validation & Full 3-Way Anti-Illusion Test Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_stage1_condition(
    model: Stage1DualEncoderModel,
    benchmark: str,
    records: Sequence[Dict[str, Any]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    *,
    control: str = "clean",
    batch_size: int = 256,
    seed: int = 42,
    prompt_mode: str = "with_smiles",
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    bm = canonical_benchmark(benchmark)
    if not records:
        return {}, []

    mol_ovr: Optional[List[List[str]]] = None
    assay_ovr: Optional[List[str]] = None
    target_ovr: Optional[List[str]] = None
    sup_ovr: Optional[List[Dict[str, Any]]] = None
    perturb_mode = "none"
    mirror_flip = False

    if control == "zero":
        perturb_mode = "zero"
    elif control == "shuffle":
        mol_ovr, _ = _build_global_mol_shuffle(records, seed=seed)
    elif control == "assay_shuffle":
        assay_ovr, target_ovr, sup_ovr = _build_global_assay_shuffle(records, seed=seed)
    elif control == "mirror":
        mirror_flip = True

    model.eval()
    instances: List[Dict[str, Any]] = []
    bs = min(batch_size, 64) if bm == "fsmol_stereo_cliff" else batch_size

    for start in range(0, len(records), max(1, bs)):
        end = min(start + max(1, bs), len(records))
        sub_recs = records[start:end]
        b = _assemble_stage1_batch(
            sub_recs,
            cache,
            assay_embs,
            model.d_hidden,
            bow_cache=bow_cache,
            mol_id_override=mol_ovr[start:end] if mol_ovr is not None else None,
            assay_text_override=assay_ovr[start:end] if assay_ovr is not None else None,
            target_id_override=target_ovr[start:end] if target_ovr is not None else None,
            support_override=sup_ovr[start:end] if sup_ovr is not None else None,
        )
        preds = model.forward_benchmark(
            bm,
            mol_a=b["mol_a"],
            mol_b=b["mol_b"],
            h_assay=b["h_assay"],
            assay_bow=b["assay_bow"],
            target_esm2=b["target_esm2"],
            has_target_esm2=b["has_target_esm2"],
            support_mols=b["support_mols"],
            support_labels=b["support_labels"],
            support_pacts=b["support_pacts"],
            perturb_mode=perturb_mode,
            mirror_flip=mirror_flip,
        )
        logits = preds["logits"].detach().cpu().numpy()
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        y_cls = b["targets"]["y_cls"].numpy()
        y_reg = b["targets"]["y_reg"].numpy()

        if bm == "fsmol_zeroshot":
            pacts = preds["pact"].detach().cpu().numpy() if "pact" in preds else None
            for loc, rec in enumerate(sub_recs):
                meta = rec.get("metadata") or {}
                pr = float(probs[loc])
                yp = 1 if pr > 0.5 + 1e-7 else 0
                yt = int(round(float(y_cls[loc])))
                row: Dict[str, Any] = {
                    "sample_id": str(rec.get("task_id", f"idx_{start + loc}")),
                    "benchmark": bm,
                    "prompt_mode": prompt_mode,
                    "control": control,
                    "assay_chembl_id": str(meta.get("assay_chembl_id") or ""),
                    "is_cliff": bool(meta.get("is_cliff", False)),
                    "stereo_group_key": str(meta.get("stereo_group_key") or ""),
                    "y_true": yt,
                    "y_pred": yp,
                    "prob": round(pr, 6),
                    "correct": bool(yp == yt),
                }
                if pacts is not None and math.isfinite(float(y_reg[loc])):
                    row["pact_true"] = round(float(y_reg[loc]) * 1.2 + 6.5, 4)
                    row["pact_pred"] = round(float(pacts[loc]) * 1.2 + 6.5, 4)
                instances.append(row)

        elif bm == "fsmol_stereo_cliff":
            dp_preds = preds["delta_pact"].detach().cpu().numpy() if "delta_pact" in preds else None
            for loc, rec in enumerate(sub_recs):
                meta = rec.get("metadata") or {}
                pr = float(probs[loc])
                yp = 1 if pr > 0.5 + 1e-7 else 0
                yt = int(round(float(y_cls[loc])))
                row = {
                    "sample_id": str(rec.get("task_id", f"idx_{start + loc}")),
                    "benchmark": bm,
                    "prompt_mode": prompt_mode,
                    "control": control,
                    "pair_id": str(meta.get("pair_id") or ""),
                    "subset": str(meta.get("subset") or meta.get("stereo_relation") or ""),
                    "assay_chembl_id": str(meta.get("assay_chembl_id") or ""),
                    "y_true": yt,
                    "y_pred": yp,
                    "prob": round(pr, 6),
                    "correct": bool(yp == yt),
                }
                if dp_preds is not None and math.isfinite(float(y_reg[loc])):
                    row["delta_pact_true"] = round(float(y_reg[loc]) * 1.5, 4)
                    row["delta_pact_pred"] = round(float(dp_preds[loc]) * 1.5, 4)
                instances.append(row)

        elif bm == "chidek_optical":
            for loc, rec in enumerate(sub_recs):
                meta = rec.get("metadata") or {}
                pr = float(probs[loc])
                yp = 1 if pr > 0.5 + 1e-7 else 0
                yt = int(round(float(y_cls[loc])))
                instances.append(
                    {
                        "sample_id": str(rec.get("task_id", f"idx_{start + loc}")),
                        "benchmark": bm,
                        "prompt_mode": prompt_mode,
                        "control": control,
                        "pair_id": str(meta.get("pair_id") or ""),
                        "subset": str(meta.get("subset") or ""),
                        "y_true": yt,
                        "y_pred": yp,
                        "prob": round(pr, 6),
                        "correct": bool(yp == yt),
                    }
                )

    return compute_benchmark_metrics(bm, instances), instances


@torch.no_grad()
def evaluate_stage1_val(
    model: Stage1DualEncoderModel,
    val_by_bm: Dict[str, List[Dict[str, Any]]],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    *,
    batch_size: int = 256,
    seed: int = 42,
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    w_num = 0.0
    w_den = 0.0
    if val_by_bm.get("fsmol_zeroshot"):
        m_fs, _ = evaluate_stage1_condition(
            model, "fsmol_zeroshot", val_by_bm["fsmol_zeroshot"], cache, assay_embs,
            control="clean", batch_size=batch_size, seed=seed, bow_cache=bow_cache,
        )
        metrics["val_fsmol_delta_auprc"] = float(m_fs.get("delta_auprc", 0.0))
        metrics["val_fsmol_auroc"] = float(m_fs.get("auroc", 0.5))
        fs_term = 0.5 * (2.0 * (metrics["val_fsmol_auroc"] - 0.5)) + 0.5 * (2.0 * metrics["val_fsmol_delta_auprc"])
        w_num += 0.70 * fs_term
        w_den += 0.70
    if val_by_bm.get("fsmol_stereo_cliff"):
        m_sc, _ = evaluate_stage1_condition(
            model, "fsmol_stereo_cliff", val_by_bm["fsmol_stereo_cliff"], cache, assay_embs,
            control="clean", batch_size=batch_size, seed=seed, bow_cache=bow_cache,
        )
        metrics["val_stereo_cliff_acc"] = float(m_sc.get("acc", 0.5))
        metrics["val_stereo_enantiomer_acc"] = float(m_sc.get("enantiomer_acc", 0.5))
        sc_comb = 0.5 * metrics["val_stereo_cliff_acc"] + 0.5 * metrics["val_stereo_enantiomer_acc"]
        w_num += 0.15 * (2.0 * (sc_comb - 0.5))
        w_den += 0.15
    if val_by_bm.get("chidek_optical"):
        m_ch, _ = evaluate_stage1_condition(
            model, "chidek_optical", val_by_bm["chidek_optical"], cache, assay_embs,
            control="clean", batch_size=batch_size, seed=seed, bow_cache=bow_cache,
        )
        metrics["val_chidek_acc"] = float(m_ch.get("acc", 0.5))
        w_num += 0.15 * (2.0 * (metrics["val_chidek_acc"] - 0.5))
        w_den += 0.15
    metrics["val_score"] = float(w_num / w_den) if w_den > 0.0 else 0.0
    return metrics


@torch.no_grad()
def evaluate_stage1_test_suite(
    model: Stage1DualEncoderModel,
    data_dir: Path,
    benchmarks: Sequence[str],
    cache: FeatureCacheStore,
    assay_embs: Dict[str, torch.Tensor],
    out_dir: Path,
    *,
    seed: int = 42,
    batch_size: int = 256,
    controls: Sequence[str] = ("clean", "zero", "shuffle", "assay_shuffle", "mirror"),
    bow_cache: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    nested_summary: Dict[str, Any] = {}
    flat_metrics: Dict[str, float] = {}
    all_instances: List[Dict[str, Any]] = []
    eff_bow_cache = bow_cache if bow_cache is not None else {}

    for bm in benchmarks:
        if bm == "pharm_instruct":
            continue
        test_recs = load_task_records(data_dir, [bm], split="test")
        if not test_recs:
            continue
        bm_ctrl_metrics: Dict[str, Dict[str, float]] = {}
        clean_inst: List[Dict[str, Any]] = []
        mirror_inst: List[Dict[str, Any]] = []

        for ctrl in controls:
            if ctrl == "assay_shuffle" and bm == "chidek_optical":
                continue
            m_dict, inst_list = evaluate_stage1_condition(
                model, bm, test_recs, cache, assay_embs,
                control=ctrl, batch_size=batch_size, seed=seed, prompt_mode="with_smiles",
                bow_cache=eff_bow_cache,
            )
            bm_ctrl_metrics[ctrl] = m_dict
            if ctrl == "clean":
                clean_inst = inst_list
            elif ctrl == "mirror":
                mirror_inst = inst_list
            all_instances.extend(inst_list)
            logger.info("[Stage1-Test | %s | %s] %s", bm, ctrl, json.dumps({k: round(v, 4) for k, v in m_dict.items()}))

        clean_m = bm_ctrl_metrics.get("clean", {})
        for ctrl in ("zero", "shuffle", "assay_shuffle"):
            if ctrl in bm_ctrl_metrics and clean_m:
                bm_ctrl_metrics[f"drop_{ctrl}"] = compute_control_drops(clean_m, bm_ctrl_metrics[ctrl])
        if clean_inst and mirror_inst:
            bm_ctrl_metrics["mirror_sensitivity"] = compute_mirror_sensitivity(clean_inst, mirror_inst)

        # Stage-1 cached-LLM dual encoder is strictly prompt-SMILES-free -> identical for with_smiles & blind!
        nested_summary[bm] = {
            "with_smiles": bm_ctrl_metrics,
            "blind": bm_ctrl_metrics,
        }
        for pm in ("with_smiles", "blind"):
            for sec, d_sec in bm_ctrl_metrics.items():
                for k, v in d_sec.items():
                    if sec == "mirror_sensitivity":
                        flat_metrics[f"{bm}_{pm}_{k}"] = _finite_float(v)
                    else:
                        flat_metrics[f"{bm}_{sec}_{pm}_{k}"] = _finite_float(v)

    tag = f"stage1_dual_{model.cfg.arm}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "metrics.json", flat_metrics)
    payload = {
        "meta": {
            "run_tag": tag,
            "checkpoint": str(out_dir / "state" / "best.pt"),
            "mode": "stage1_dual",
            "arm": model.cfg.arm,
            "bridge": "cached_llm_dual",
            "llm_name": model.cfg.llm_name,
            "stage": 1,
            "use_pareto_fusion": bool(model.cfg.use_pareto_fusion),
            "use_extensive_stream": bool(model.cfg.use_extensive_stream),
            "seed": int(seed),
            "split": "test",
            "benchmarks": list(benchmarks),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "summary": nested_summary,
        "flat_metrics": flat_metrics,
        "instances": all_instances,
    }
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(res_dir / f"{tag}.json", payload)
    return payload


# ---------------------------------------------------------------------------
# Main Stage-1 Trainer
# ---------------------------------------------------------------------------

def train_stage1_dual(
    args: argparse.Namespace,
    *,
    llm_override: Optional[nn.Module] = None,
    tokenizer_override: Optional[Any] = None,
) -> Path:
    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    state_dir = out_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    benchmarks = [b for b in parse_benchmark_list(args.benchmarks) if b != "pharm_instruct"]
    device, eff_dtype, _, _, _ = resolve_device_and_dtype(args.device, args.dtype)

    # 1. Load molecular cache (3D MACE/AIMNet2/Uni-Mol2 + ESM-2 + strictly non-chiral 0e fp_2d!)
    cache = FeatureCacheStore()
    cache.load_molecules_jsonl(data_dir, benchmarks)
    cache.load_cache_dir(cache_dir, benchmarks, arm=args.arm)
    fdims = cache.infer_feature_dims()

    # 2. Load train/val/test task records & extract/load frozen Span-1 LLM assay embeddings
    train_by_bm: Dict[str, List[Dict[str, Any]]] = {}
    val_by_bm: Dict[str, List[Dict[str, Any]]] = {}
    all_assay_texts: List[str] = []
    for bm in benchmarks:
        tr = load_task_records(data_dir, [bm], split="train")
        va = load_task_records(data_dir, [bm], split="val")
        te = load_task_records(data_dir, [bm], split="test")
        if tr:
            train_by_bm[bm] = tr
        if va:
            val_by_bm[bm] = va
        for rec in tr + va + te:
            a_s = record_span1_assay_text(rec)
            if a_s:
                all_assay_texts.append(a_s)
            raw_a = str(rec.get("assay_text") or "").strip()
            if raw_a:
                all_assay_texts.append(raw_a)

    if not train_by_bm:
        raise RuntimeError(f"No training records found under {data_dir} for benchmarks={benchmarks}")

    assay_cache_path = (
        Path(args.assay_cache)
        if getattr(args, "assay_cache", None)
        else (cache_dir / f"assays_{llm_cache_slug(args.llm_name)}.pt" if cache_dir is not None else out_dir / f"assays_{llm_cache_slug(args.llm_name)}.pt")
    )
    assay_embs, d_hidden = extract_llm_assay_embeddings(
        llm_name=args.llm_name,
        assay_texts=all_assay_texts,
        cache_path=assay_cache_path,
        device=device,
        dtype_str=eff_dtype,
        load_in_4bit=bool(args.load_in_4bit and device.type == "cuda"),
        batch_size=int(args.extract_batch_size),
        max_seq_len=int(args.max_seq_len),
        llm_override=llm_override,
        tokenizer_override=tokenizer_override,
    )
    if d_hidden <= 0:
        d_hidden = 256

    # 3. Build exact weight-shared Stage1DualEncoderModel in d_llm space
    cfg = ModelConfig(
        mode="llm_full",
        arm=args.arm,
        bridge="chem_deepstack",
        llm_name=args.llm_name,
        dtype=eff_dtype,
        load_in_4bit=bool(args.load_in_4bit and device.type == "cuda"),
        use_pareto_fusion=not bool(args.no_pareto_fusion),
        use_extensive_stream=not bool(args.no_extensive_stream),
        feature_dims=fdims,
    )
    model = Stage1DualEncoderModel(cfg, d_hidden=d_hidden).to(device)

    if getattr(args, "init_packer_from", None):
        from quvis_pharm.distill import resolve_checkpoint_path

        init_p = resolve_checkpoint_path(args.init_packer_from, cache_dir=cache_dir)
        init_ckpt = torch.load(init_p, map_location="cpu", weights_only=False)
        cur_sd = model.state_dict()
        p_matched = {
            k: v for k, v in (init_ckpt.get("model_state") or {}).items()
            if k.startswith("packer.") and k in cur_sd and tuple(cur_sd[k].shape) == tuple(v.shape)
        }
        model.load_state_dict(p_matched, strict=False)
        logger.info("Initialized Stage-1 packer from %s (%d tensors loaded).", init_p, len(p_matched))

    # Gentle regularized LR group for wide assay/BoW/ESM-2 projections & cubic chiral scalarizers
    reg_decay_p: List[nn.Parameter] = []
    decay_p: List[nn.Parameter] = []
    nodecay_p: List[nn.Parameter] = []
    _wide_tokens = (
        "target_esm2_proj.",
        "fsmol_llm_proj.",
        "fsmol_esm2_proj.",
        "fsmol_assay_bow_proj.",
        "mace_scalarizer.",
        "rho_scalarizer.",
    )
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_no_weight_decay_param(name, p) or _is_gate_param(name):
            nodecay_p.append(p)
        elif any(tok in name for tok in _wide_tokens):
            reg_decay_p.append(p)
        else:
            decay_p.append(p)
    opt_groups: List[Dict[str, Any]] = []
    if decay_p:
        opt_groups.append({"params": decay_p, "lr": float(args.lr), "weight_decay": float(args.weight_decay)})
    if reg_decay_p:
        opt_groups.append({"params": reg_decay_p, "lr": float(args.lr) * 0.60, "weight_decay": max(float(args.weight_decay) * 2.0, 3e-2)})
    if nodecay_p:
        opt_groups.append({"params": nodecay_p, "lr": float(args.lr), "weight_decay": 0.0})
    opt = torch.optim.AdamW(opt_groups)

    fs_recs = train_by_bm.get("fsmol_zeroshot", [])
    sc_recs = train_by_bm.get("fsmol_stereo_cliff", [])
    ch_recs = train_by_bm.get("chidek_optical", [])

    # Estimate total optimizer steps for cosine schedule
    rng_est = np.random.default_rng(args.seed)
    steps_per_ep = max(1, len(_build_epoch_paired_fsmol_batches(fs_recs, args.batch_size, rng_est))) if fs_recs else 0
    sc_bs = min(int(args.batch_size), 32)
    ch_bs = min(int(args.batch_size), 64)
    sc_ep_batches = max(0, len(_build_pair_grouped_batches(sc_recs, sc_bs, rng_est, oversample_enantiomers=True)) * 3) if sc_recs else 0
    ch_ep_batches = max(0, len(_build_pair_grouped_batches(ch_recs, ch_bs, rng_est)) * 3) if ch_recs else 0
    total_steps = max(1, int(args.epochs) * max(1, steps_per_ep + sc_ep_batches + ch_ep_batches))
    warmup = max(1, min(200, total_steps // 20))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    best_score = -1e9
    best_path = state_dir / "best.pt"
    t_start = time.time()
    global_step = 0
    trained_keys: set[str] = set()
    bow_cache: Dict[str, torch.Tensor] = {}

    def _run_batch_step(bm: str, recs_sub: Sequence[Dict[str, Any]], *, record_grads: bool = False) -> float:
        nonlocal global_step
        b = _assemble_stage1_batch(recs_sub, cache, assay_embs, d_hidden, bow_cache=bow_cache)
        opt.zero_grad(set_to_none=True)
        preds = model.forward_benchmark(
            bm,
            mol_a=b["mol_a"],
            mol_b=b["mol_b"],
            h_assay=b["h_assay"],
            assay_bow=b["assay_bow"],
            target_esm2=b["target_esm2"],
            has_target_esm2=b["has_target_esm2"],
            support_mols=b["support_mols"],
            support_labels=b["support_labels"],
            support_pacts=b["support_pacts"],
        )
        t_dev = {k: v.to(device) for k, v in b["targets"].items()}
        loss_vec = compute_task_loss_per_sample(bm, preds, t_dev)
        loss = loss_vec.mean()

        if (
            bm == "fsmol_zeroshot"
            and float(args.infonce_weight) > 0.0
            and preds.get("z_assay") is not None
            and preds.get("z_chem") is not None
        ):
            nce = _in_batch_cross_assay_infonce(
                preds["z_assay"],
                preds["z_chem"],
                t_dev["assay_ids"],
                t_dev["y_cls"],
                preds["bilinear_scale"],
                target_ids=b.get("target_ids"),
                mol_ids=b.get("mol_a_ids"),
            )
            if nce is not None and torch.isfinite(nce):
                loss = loss + float(args.infonce_weight) * nce

        if loss.requires_grad and torch.isfinite(loss):
            loss.backward()
            # Record exact params that actually received Stage-1 gradient across all of Epoch 1
            # (catches conditional params like cliff_assay_fallback_proj / cliff_even_proj / LocalChiral3DMatcher!)
            if record_grads:
                for pname, p in model.named_parameters():
                    if p.grad is not None and float(p.grad.detach().abs().max().item()) > 0.0:
                        trained_keys.add(pname)
            nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
            opt.step()
            sched.step()
            global_step += 1
            return float(loss.detach().item())
        return 0.0

    for ep in range(1, int(args.epochs) + 1):
        rng = np.random.default_rng(args.seed + ep * 1009)
        model.train()
        fs_batches = _build_epoch_paired_fsmol_batches(fs_recs, args.batch_size, rng) if fs_recs else []
        sc_batches = (
            _build_pair_grouped_batches(sc_recs, sc_bs, rng, oversample_enantiomers=True)
            + _build_pair_grouped_batches(sc_recs, sc_bs, rng, oversample_enantiomers=True)
            + _build_pair_grouped_batches(sc_recs, sc_bs, rng, oversample_enantiomers=True)
            if sc_recs
            else []
        )
        ch_batches = (
            _build_pair_grouped_batches(ch_recs, ch_bs, rng)
            + _build_pair_grouped_batches(ch_recs, ch_bs, rng)
            + _build_pair_grouped_batches(ch_recs, ch_bs, rng)
            if ch_recs
            else []
        )

        # Interleave stereo_cliff & chidek smoothly across the epoch (no end-of-epoch forgetting!)
        schedule: List[Tuple[str, List[int]]] = []
        n_fs = len(fs_batches)
        if n_fs > 0:
            sc_every = max(1, n_fs // max(len(sc_batches), 1)) if sc_batches else n_fs + 1
            ch_every = max(1, n_fs // max(len(ch_batches), 1)) if ch_batches else n_fs + 1
            sc_i, ch_i = 0, 0
            for idx_f, fb in enumerate(fs_batches):
                schedule.append(("fsmol_zeroshot", fb))
                if sc_i < len(sc_batches) and ((idx_f + 1) % sc_every == 0):
                    schedule.append(("fsmol_stereo_cliff", sc_batches[sc_i]))
                    sc_i += 1
                if ch_i < len(ch_batches) and ((idx_f + 1) % ch_every == 0):
                    schedule.append(("chidek_optical", ch_batches[ch_i]))
                    ch_i += 1
            while sc_i < len(sc_batches):
                schedule.append(("fsmol_stereo_cliff", sc_batches[sc_i]))
                sc_i += 1
            while ch_i < len(ch_batches):
                schedule.append(("chidek_optical", ch_batches[ch_i]))
                ch_i += 1
        else:
            for sb in sc_batches:
                schedule.append(("fsmol_stereo_cliff", sb))
            for cb in ch_batches:
                schedule.append(("chidek_optical", cb))

        ep_losses: Dict[str, List[float]] = defaultdict(list)
        recs_map = {"fsmol_zeroshot": fs_recs, "fsmol_stereo_cliff": sc_recs, "chidek_optical": ch_recs}
        for bm, idxs in schedule:
            sub = [recs_map[bm][i] for i in idxs]
            lv = _run_batch_step(bm, sub, record_grads=(ep == 1))
            ep_losses[bm].append(lv)

        val_m = evaluate_stage1_val(
            model, val_by_bm, cache, assay_embs, batch_size=args.batch_size, seed=args.seed, bow_cache=bow_cache
        )
        loss_str = " ".join(f"{bm[:4]}={float(np.mean(v)):.4f}" for bm, v in sorted(ep_losses.items()) if v)
        logger.info(
            "[Stage1-Dual ep %d/%d | %.1fs | lr=%.2e] %s | %s",
            ep,
            args.epochs,
            time.time() - t_start,
            opt.param_groups[0]["lr"],
            loss_str,
            json.dumps({k: round(v, 4) for k, v in val_m.items()}),
        )

        if val_m["val_score"] >= best_score or not best_path.exists():
            best_score = float(val_m["val_score"])
            atomic_torch_save(
                best_path,
                {
                    "stage": 1,
                    "stage1_type": "dual_cached",
                    "seed": int(args.seed),
                    "epoch": int(ep),
                    "d_hidden": int(d_hidden),
                    "llm_name": args.llm_name,
                    "best_score": best_score,
                    "val_metrics": val_m,
                    "benchmarks": benchmarks,
                    "trained_keys": sorted(trained_keys),
                    "model_config": cfg.to_dict(),
                    "model_state": model.transferable_state_dict(),
                },
            )

    # 4. Reload best Stage-1 checkpoint and run full 3-Way Anti-Illusion Test Evaluation!
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state"], strict=False)
    model.to(device).eval()

    test_payload = evaluate_stage1_test_suite(
        model,
        data_dir,
        benchmarks,
        cache,
        assay_embs,
        out_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        bow_cache=bow_cache,
    )
    atomic_write_json(
        out_dir / "config.json",
        {
            "stage": 1,
            "stage1_type": "dual_cached",
            "arm": args.arm,
            "llm_name": args.llm_name,
            "d_hidden": int(d_hidden),
            "benchmarks": benchmarks,
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "infonce_weight": float(args.infonce_weight),
            "seed": int(args.seed),
            "assay_cache": str(assay_cache_path),
            "model_config": cfg.to_dict(),
        },
    )
    atomic_write_json(
        out_dir / "completed.json",
        {
            "stage": 1,
            "stage1_type": "dual_cached",
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "best_score": float(best_score),
            "test_fsmol_delta_auprc": test_payload["flat_metrics"].get("fsmol_zeroshot_clean_with_smiles_delta_auprc"),
            "test_stereo_enantiomer_acc": test_payload["flat_metrics"].get("fsmol_stereo_cliff_clean_with_smiles_enantiomer_acc"),
            "test_chidek_acc": test_payload["flat_metrics"].get("chidek_optical_clean_with_smiles_acc"),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    return best_path


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fast Stage-1 Cached-LLM-Assay Contrastive Dual-Encoder Pretraining.")
    p.add_argument("--llm-name", type=str, default="Qwen/Qwen3.5-9B")
    p.add_argument("--arm", choices=VALID_ARMS, default="quantum_vision")
    p.add_argument("--benchmarks", nargs="+", default=["all"])
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--assay-cache", type=str, default=None, help="Optional explicit path for assays_<slug>.pt cache.")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--init-packer-from", type=str, default=None, help="Optional teacher checkpoint to warm-start ChemFeaturePacker.")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--extract-batch-size", type=int, default=32)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1.5e-2)
    p.add_argument("--infonce-weight", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--no-pareto-fusion", action="store_true")
    p.add_argument("--no-extensive-stream", action="store_true")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--dtype", type=str, default="bf16")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    train_stage1_dual(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
