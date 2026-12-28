"""Offline Teacher-to-Student Distillation for QuVis-Pharm (Qwen4-35B -> Qwen3.5-9B/4B/2B).

Exports compact, strictly zero-leakage (train-split ONLY) teacher predictions and
cross-modal representations once to a ~40-60 MB `.pt` file on Google Drive:
  - `fsmol_zeroshot`: calibrated soft `logit`, `pact`, AND 256-d unit-normalized
    `(z_assay, z_chem)` contrastive embeddings (LLM-hidden-size independent!).
  - `fsmol_stereo_cliff`: **exact pair-swap-symmetrized** soft `logit` and `delta_pact`
    so zero directional bias leaks from teacher to student.
  - `chidek_optical`: **exact mirror-symmetrized (`0o`)** soft `logit` (`0.5*(clean - mirror)`).

Once cached, ANY number of compact student backbones (`Qwen/Qwen3.5-9B`, `Qwen/Qwen3.5-4B`,
`Qwen/Qwen3.5-2B`) can train in pure BF16 with ZERO teacher VRAM overhead, optionally
warm-starting their backbone-independent `ChemFeaturePacker` from the teacher checkpoint.
"""

from __future__ import annotations

import argparse
import gc
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from quvis_pharm.eval_suite import load_model_from_checkpoint
from quvis_pharm.model import QuantumVisionLLM, canonical_benchmark
from quvis_pharm.train import (
    FeatureCacheStore,
    QuantumBatchCollator,
    QuantumMolDataset,
    atomic_torch_save,
    load_task_records,
    parse_benchmark_list,
    resolve_device_and_dtype,
)

logger = logging.getLogger(__name__)

HF_CHECKPOINT_CANDIDATES: Tuple[str, ...] = (
    "quvis_pharm_stage2_trainable.pt",
    "quvis_pharm_stage3_trainable.pt",
    "best.pt",
    "state/best.pt",
)


def resolve_checkpoint_path(
    spec: Union[str, Path],
    *,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve a local `.pt` file, a local run directory, OR a HuggingFace repo ID
    (e.g. `Thomasche/quvis-pharm-v3-qwen4-35b-a3b`) into a local checkpoint Path."""
    raw = str(spec).strip()
    if not raw:
        raise ValueError("Empty checkpoint spec.")
    p = Path(raw)
    if p.is_file():
        return p
    if p.is_dir():
        for rel in (
            "state/best.pt",
            "stage2_sft/state/best.pt",
            "stage3_grpo/state/best.pt",
            "quvis_pharm_stage2_trainable.pt",
            "quvis_pharm_stage3_trainable.pt",
            "best.pt",
        ):
            cand = p / rel
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"No QuVis-Pharm checkpoint found inside directory: {p}")

    # Treat `owner/repo` (with optional `:filename`) as a Hugging Face Hub repo ID
    if "/" in raw and not raw.startswith(("/", ".", "~")):
        from huggingface_hub import hf_hub_download  # type: ignore

        repo_id = raw
        explicit_file: Optional[str] = None
        if ":" in raw:
            repo_id, explicit_file = raw.split(":", 1)
        candidates = (explicit_file,) if explicit_file else HF_CHECKPOINT_CANDIDATES
        last_err: Optional[Exception] = None
        dl_kw: Dict[str, Any] = {}
        if cache_dir is not None:
            dl_kw["cache_dir"] = str(cache_dir)
        for fname in candidates:
            if not fname:
                continue
            try:
                local_fp = hf_hub_download(repo_id=repo_id, filename=fname, **dl_kw)
                logger.info("[distill] Downloaded teacher checkpoint %s:%s -> %s", repo_id, fname, local_fp)
                return Path(local_fp)
            except Exception as err:
                last_err = err
        raise FileNotFoundError(
            f"Could not download checkpoint from HuggingFace repo '{repo_id}' "
            f"(tried {candidates}; last error: {last_err})"
        )

    raise FileNotFoundError(f"Checkpoint path does not exist: {raw}")


@torch.no_grad()
def export_teacher_targets_from_model(
    model: QuantumVisionLLM,
    *,
    data_dir: Path,
    cache: FeatureCacheStore,
    out_path: Path,
    benchmarks: Sequence[str],
    batch_size: int = 16,
    max_seq_len: int = 512,
    prompt_mode: str = "with_smiles",
    amp_device: str = "cpu",
    dtype_amp: torch.dtype = torch.float32,
    use_amp: bool = False,
    seed: int = 42,
    teacher_source: str = "",
) -> Dict[str, Any]:
    """Run a single `no_grad()` pass with a loaded teacher model over STRICTLY `split="train"`
    records and save symmetry-verified soft targets + contrastive embeddings atomically."""
    t0 = time.time()
    model.eval()
    active_bms = [canonical_benchmark(b) for b in benchmarks]
    active_bms = [b for b in active_bms if b in ("fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical")]
    targets: Dict[str, Dict[str, Any]] = {}
    counts_by_bm: Dict[str, int] = {}

    coll = QuantumBatchCollator(
        mode=model.cfg.mode,
        tokenizer=model.tokenizer,
        max_seq_len=max_seq_len,
        include_targets_in_lm=False,
    )

    for bm in active_bms:
        recs = load_task_records(data_dir, [bm], split="train")
        if not recs:
            continue
        # Strict zero-leakage invariant: NEVER export val or test records!
        for r in recs:
            sp = str(r.get("split", "train")).lower()
            if sp != "train":
                raise RuntimeError(f"Refusing to export non-train record {r.get('task_id')} (split={sp})!")

        ds = QuantumMolDataset(recs, cache, prompt_mode=prompt_mode, seed=seed)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=coll)
        bm_raw: Dict[str, Dict[str, Any]] = {}
        pair_groups: Dict[str, List[str]] = defaultdict(list)

        for batch_idx, batch in enumerate(loader):
            try:
                with torch.amp.autocast(device_type=amp_device, dtype=dtype_amp, enabled=use_amp):
                    out = model(batch, lm_loss_weight=0.0, task_loss_weight=0.0)
                    out_mir = (
                        model(batch, lm_loss_weight=0.0, task_loss_weight=0.0, mirror_flip=True)
                        if bm == "chidek_optical"
                        else None
                    )
            finally:
                model.clear_bridge_context()
            pred = out["preds_by_benchmark"].get(bm)
            if pred is None:
                continue
            pred_m = out_mir["preds_by_benchmark"].get(bm) if out_mir is not None else None
            idxs = pred["indices"]
            logits = pred["logits"].detach().float().cpu()
            logits_m = pred_m["logits"].detach().float().cpu() if pred_m is not None else None
            pact = pred.get("pact").detach().float().cpu() if pred.get("pact") is not None else None
            dpact = pred.get("delta_pact").detach().float().cpu() if pred.get("delta_pact") is not None else None
            za = pred.get("z_assay").detach().cpu().to(torch.float16) if pred.get("z_assay") is not None else None
            zc = pred.get("z_chem").detach().cpu().to(torch.float16) if pred.get("z_chem") is not None else None

            for loc, bi in enumerate(idxs):
                tid = str(batch["task_ids"][bi])
                l_val = float(logits[loc].item())
                if bm == "chidek_optical" and logits_m is not None:
                    # Exact parity-odd (0o) teacher soft label: 0.5 * (logit(x) - logit(-x))
                    l_val = 0.5 * (l_val - float(logits_m[loc].item()))
                entry: Dict[str, Any] = {
                    "benchmark": bm,
                    "logit": l_val,
                }
                if pact is not None and math.isfinite(float(pact[loc].item())):
                    entry["pact"] = float(pact[loc].item())
                if dpact is not None and math.isfinite(float(dpact[loc].item())):
                    entry["delta_pact"] = float(dpact[loc].item())
                if za is not None and torch.isfinite(za[loc]).all():
                    entry["z_assay"] = za[loc].clone()
                if zc is not None and torch.isfinite(zc[loc]).all():
                    entry["z_chem"] = zc[loc].clone()
                bm_raw[tid] = entry
                if bm == "fsmol_stereo_cliff":
                    pid = str(batch["pair_ids"][bi] or "")
                    if pid:
                        pair_groups[pid].append(tid)

            if (batch_idx + 1) % 200 == 0:
                logger.info(
                    "[distill:%s] Exported %d/%d train targets (%.1fs)",
                    bm,
                    len(bm_raw),
                    len(recs),
                    time.time() - t0,
                )

        # Symmetrize matched (ab, ba) stereo-cliff pairs so teacher soft targets are 100% swap-antisymmetric!
        if bm == "fsmol_stereo_cliff":
            for _pid, tids in pair_groups.items():
                if len(tids) == 2 and tids[0] in bm_raw and tids[1] in bm_raw:
                    e0, e1 = bm_raw[tids[0]], bm_raw[tids[1]]
                    sym_l = 0.5 * (float(e0["logit"]) - float(e1["logit"]))
                    e0["logit"] = sym_l
                    e1["logit"] = -sym_l
                    if "delta_pact" in e0 and "delta_pact" in e1:
                        sym_dp = 0.5 * (float(e0["delta_pact"]) - float(e1["delta_pact"]))
                        e0["delta_pact"] = sym_dp
                        e1["delta_pact"] = -sym_dp

        targets.update(bm_raw)
        counts_by_bm[bm] = len(bm_raw)
        logger.info("[distill:%s] Completed %d train targets (%.1fs).", bm, len(bm_raw), time.time() - t0)

    payload = {
        "meta": {
            "teacher_source": str(teacher_source),
            "teacher_llm_name": str(model.cfg.llm_name),
            "teacher_arm": str(model.cfg.arm),
            "teacher_bridge": str(model.cfg.bridge),
            "d_level": int(model.cfg.d_level),
            "split": "train",
            "prompt_mode": prompt_mode,
            "benchmarks": active_bms,
            "counts_by_benchmark": counts_by_bm,
            "total_targets": len(targets),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "targets": targets,
    }
    atomic_torch_save(out_path, payload)
    logger.info("[distill] Saved %d teacher targets -> %s (%.1fs).", len(targets), out_path, time.time() - t0)
    return payload


def export_teacher_targets(
    *,
    teacher_checkpoint: Union[str, Path],
    data_dir: Union[str, Path],
    cache_dir: Optional[Union[str, Path]],
    out_path: Union[str, Path],
    benchmarks: Sequence[str] = ("all",),
    batch_size: int = 16,
    max_seq_len: int = 512,
    prompt_mode: str = "with_smiles",
    device_pref: str = "auto",
    dtype_pref: str = "bf16",
    load_in_4bit: Optional[bool] = None,
    seed: int = 42,
    force: bool = False,
) -> Path:
    """Resolve & load a trained teacher checkpoint, export train-only soft targets, and free GPU VRAM."""
    out_p = Path(out_path)
    active_bms = parse_benchmark_list(benchmarks)
    active_bms = [b for b in active_bms if b in ("fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical")]

    if out_p.exists() and not force:
        try:
            existing = torch.load(out_p, map_location="cpu", weights_only=False)
            ex_meta = existing.get("meta") if isinstance(existing, dict) else None
            ex_tgts = existing.get("targets") if isinstance(existing, dict) else None
            if (
                isinstance(ex_meta, dict)
                and isinstance(ex_tgts, dict)
                and ex_meta.get("split") == "train"
                and str(ex_meta.get("teacher_source") or "") == str(teacher_checkpoint)
                and all(b in (ex_meta.get("counts_by_benchmark") or {}) for b in active_bms)
                and len(ex_tgts) > 0
            ):
                logger.info(
                    "[distill] Reusing existing teacher target cache (%d targets, teacher=%s): %s",
                    len(ex_tgts),
                    ex_meta.get("teacher_llm_name"),
                    out_p,
                )
                return out_p
        except Exception as err:
            logger.warning("[distill] Existing cache %s unreadable (%s); re-exporting.", out_p, err)

    ckpt_path = resolve_checkpoint_path(teacher_checkpoint, cache_dir=cache_dir)
    device, eff_dtype, dtype_amp, use_amp, _ = resolve_device_and_dtype(device_pref, dtype_pref)
    amp_device = "cuda" if device.type == "cuda" else "cpu"

    model, _ = load_model_from_checkpoint(
        ckpt_path, device=device, eff_dtype=eff_dtype, load_in_4bit=load_in_4bit
    )
    try:
        cache = FeatureCacheStore()
        cache.load_molecules_jsonl(Path(data_dir), active_bms)
        cache.load_cache_dir(Path(cache_dir) if cache_dir else None, active_bms, arm=model.cfg.arm)
        export_teacher_targets_from_model(
            model,
            data_dir=Path(data_dir),
            cache=cache,
            out_path=out_p,
            benchmarks=active_bms,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            prompt_mode=prompt_mode,
            amp_device=amp_device,
            dtype_amp=dtype_amp,
            use_amp=use_amp,
            seed=seed,
            teacher_source=str(teacher_checkpoint),
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out_p


def compute_distillation_loss(
    preds_by_benchmark: Dict[str, Dict[str, Any]],
    batch: Dict[str, Any],
    teacher_targets: Dict[str, Dict[str, Any]],
    *,
    temperature: float = 2.0,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute `(kl_reg_loss, repr_align_loss)` from cached offline teacher targets.

    - Soft binary KL at temperature `T` with exact entropy subtraction (non-negative `>= 0`).
    - Confidence-consistency weighting: samples where teacher disagrees with ground truth
      are downweighted to `0.25` so students never blindly copy teacher mistakes.
    - Continuous regression distillation (`pact` / `delta_pact`) weighted at `0.15`.
    - Cross-modal cosine alignment on `fsmol_zeroshot` `(z_assay, z_chem)` transferring the
      35B teacher's zero-shot bioassay understanding directly into compact 4B/9B students!
    """
    T = max(float(temperature), 0.5)
    task_ids = batch.get("task_ids") or []
    y_cls_all = batch["targets"]["y_cls"].to(device=device, dtype=torch.float32)
    y_cls_mask_all = batch["targets"]["y_cls_mask"].to(device=device, dtype=torch.bool)

    kl_reg_terms: List[torch.Tensor] = []
    repr_terms: List[torch.Tensor] = []

    for bm, pred in preds_by_benchmark.items():
        if bm not in ("fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical"):
            continue
        idxs: List[int] = pred.get("indices") or []
        logits_s: Optional[torch.Tensor] = pred.get("logits")
        if logits_s is None or not idxs:
            continue

        matched_loc: List[int] = []
        matched_t_logits: List[float] = []
        matched_weights: List[float] = []

        reg_loc: List[int] = []
        reg_t_vals: List[float] = []
        reg_key = "pact" if bm == "fsmol_zeroshot" else ("delta_pact" if bm == "fsmol_stereo_cliff" else None)
        s_reg: Optional[torch.Tensor] = pred.get(reg_key) if reg_key else None

        za_loc: List[int] = []
        za_t_list: List[torch.Tensor] = []
        zc_loc: List[int] = []
        zc_t_list: List[torch.Tensor] = []
        s_za: Optional[torch.Tensor] = pred.get("z_assay")
        s_zc: Optional[torch.Tensor] = pred.get("z_chem")

        for loc, bi in enumerate(idxs):
            if bi >= len(task_ids):
                continue
            t_ent = teacher_targets.get(str(task_ids[bi]))
            if not isinstance(t_ent, dict):
                continue
            tl = t_ent.get("logit")
            if tl is not None and math.isfinite(float(tl)):
                tl_f = float(tl)
                w = 1.0
                if bool(y_cls_mask_all[bi].item()):
                    yt = float(y_cls_all[bi].item()) > 0.5
                    t_pos = tl_f > 0.0
                    if t_pos != yt:
                        w = 0.25  # Don't blindly copy teacher errors
                matched_loc.append(loc)
                matched_t_logits.append(tl_f)
                matched_weights.append(w)

            if reg_key and s_reg is not None and reg_key in t_ent:
                tr = t_ent.get(reg_key)
                if tr is not None and math.isfinite(float(tr)):
                    reg_loc.append(loc)
                    reg_t_vals.append(float(tr))

            if bm == "fsmol_zeroshot":
                if s_za is not None and isinstance(t_ent.get("z_assay"), torch.Tensor):
                    tz = t_ent["z_assay"]
                    if tz.shape[-1] == s_za.shape[-1] and torch.isfinite(tz).all():
                        za_loc.append(loc)
                        za_t_list.append(tz)
                if s_zc is not None and isinstance(t_ent.get("z_chem"), torch.Tensor):
                    tzc = t_ent["z_chem"]
                    if tzc.shape[-1] == s_zc.shape[-1] and torch.isfinite(tzc).all():
                        zc_loc.append(loc)
                        zc_t_list.append(tzc)

        if matched_loc:
            loc_t = torch.tensor(matched_loc, device=device, dtype=torch.long)
            t_log = torch.tensor(matched_t_logits, device=device, dtype=torch.float32)
            w_t = torch.tensor(matched_weights, device=device, dtype=torch.float32)
            s_log = logits_s[loc_t].float()
            p_t = torch.sigmoid(t_log / T).clamp(1e-6, 1.0 - 1e-6)
            ce_st = F.binary_cross_entropy_with_logits(s_log / T, p_t, reduction="none")
            ent_t = -(p_t * torch.log(p_t) + (1.0 - p_t) * torch.log(1.0 - p_t))
            kl_vec = (ce_st - ent_t).clamp_min(0.0) * (T * T)
            bm_kl = (kl_vec * w_t).sum() / w_t.sum().clamp_min(1e-6)
            kl_reg_terms.append(bm_kl)

        if reg_loc and s_reg is not None:
            rloc_t = torch.tensor(reg_loc, device=device, dtype=torch.long)
            tr_t = torch.tensor(reg_t_vals, device=device, dtype=torch.float32)
            kl_reg_terms.append(0.15 * F.smooth_l1_loss(s_reg[rloc_t].float(), tr_t, beta=0.5))

        if za_loc and s_za is not None:
            zloc_t = torch.tensor(za_loc, device=device, dtype=torch.long)
            t_za_b = F.normalize(torch.stack(za_t_list, dim=0).to(device=device, dtype=torch.float32), dim=-1)
            s_za_b = F.normalize(s_za[zloc_t].float(), dim=-1)
            repr_terms.append((1.0 - (s_za_b * t_za_b).sum(dim=-1)).mean())

        if zc_loc and s_zc is not None:
            zcloc_t = torch.tensor(zc_loc, device=device, dtype=torch.long)
            t_zc_b = F.normalize(torch.stack(zc_t_list, dim=0).to(device=device, dtype=torch.float32), dim=-1)
            s_zc_b = F.normalize(s_zc[zcloc_t].float(), dim=-1)
            repr_terms.append(0.5 * (1.0 - (s_zc_b * t_zc_b).sum(dim=-1)).mean())

    kl_out = (sum(kl_reg_terms) / float(len(kl_reg_terms))) if kl_reg_terms else None
    repr_out = (sum(repr_terms) / float(len(repr_terms))) if repr_terms else None
    return kl_out, repr_out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export train-only QuVis-Pharm teacher soft targets for distillation.")
    p.add_argument("--teacher-checkpoint", type=str, required=True, help="Local .pt path, run dir, or HF repo ID.")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--out", type=str, required=True, help="Output path for teacher_targets.pt.")
    p.add_argument("--benchmarks", nargs="+", default=["all"])
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--prompt-mode", choices=("with_smiles", "blind"), default="with_smiles")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dtype", type=str, default="bf16")
    p.add_argument("--load-in-4bit", action="store_true", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    export_teacher_targets(
        teacher_checkpoint=args.teacher_checkpoint,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        out_path=args.out,
        benchmarks=args.benchmarks,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        prompt_mode=args.prompt_mode,
        device_pref=args.device,
        dtype_pref=args.dtype,
        load_in_4bit=args.load_in_4bit,
        seed=args.seed,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
