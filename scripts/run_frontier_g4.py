#!/usr/bin/env python3
"""End-to-End Frontier GPU Runner for QuVis-Pharm (Colab G4 96 GB / H100 / A100).

Runs:
  0. Matched `CLAMP`-style 2D baselines (`clamp_2d_nonchiral`, `clamp_2d_chiral`) on the
     EXACT same `fsmol_zeroshot` (157 unseen ChEMBL assays) and `fsmol_stereo_cliff` splits.
  1. Stage 1: `fast_probe` Zero-Gated Pareto Fusion + ChemFeaturePacker pre-alignment.
  2. Stage 2: Frontier LLM (`Qwen/Qwen4-35B-A3B` | `meta-models/Muse-Glimmer-1.5-30B` |
              `Qwen/Qwen3.8-27B`) + Causal Span-Split `Chem-DeepStack` + `ESM-2` Target
              Embeddings + `Cross-Assay InfoNCE` + `MolPO` + within-assay ΔAUPRC ranking loss.
  3. Stage 3: Physics-Verified GRPO / RLVR (accuracy + eutomer swap/mirror flip reward + SFT anchor).
  4. Eval   : Complete 3-Way Anti-Illusion Controls (`clean`, `zero`, `shuffle`,
              `assay_shuffle`, `mirror`) + optional blind generation (`--eval-generation`).
  5. Summary: Multi-seed Holm-Bonferroni tables via `scripts/analyze_results.py`.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

BACKBONE_ALIASES: Dict[str, str] = {
    "qwen4": "Qwen/Qwen4-35B-A3B",
    "qwen4-35b": "Qwen/Qwen4-35B-A3B",
    "muse-glimmer": "meta-models/Muse-Glimmer-1.5-30B",
    "muse-glimmer-30b": "meta-models/Muse-Glimmer-1.5-30B",
    "qwen3.8": "Qwen/Qwen3.8-27B",
    "qwen3.5-27b": "Qwen/Qwen3.5-27B",
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",
    "qwen3.5-8b": "Qwen/Qwen3.5-9B",  # Qwen3.5's 8B-class dense model is Qwen3.5-9B
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3-4b": "Qwen/Qwen3-4B-Instruct-2507",
}


def resolve_backbone(name: str) -> str:
    return BACKBONE_ALIASES.get(name.strip().lower(), name.strip())


def _run_cmd(cmd: List[str], dry_run: bool = False) -> None:
    print(f"[run_frontier_g4] $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True)


def run_pipeline(args: argparse.Namespace) -> None:
    py = sys.executable
    backbone_id = resolve_backbone(args.backbone)
    stages = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    use_4bit = args.quantization == "4bit"
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    if args.run_ablations:
        for extra in ("smiles_only", "unimol2", "mace_l0", "mace_chiral"):
            if extra not in arms:
                arms.append(extra)

    # 0. Matched CLAMP-style 2D baselines on the exact same test splits
    if args.run_clamp_baselines:
        for seed in seeds:
            for b_name in ("clamp_2d_nonchiral", "clamp_2d_chiral"):
                _run_cmd(
                    [
                        py, "-m", "quvis_pharm.baselines",
                        "--baseline", b_name,
                        "--data-dir", str(args.data_dir),
                        "--out-dir", str(out_root / f"baseline_{b_name}_s{seed}"),
                        "--seed", str(seed),
                    ],
                    dry_run=args.dry_run,
                )

    # 0B. Offline Teacher Distillation Cache Export (run ONCE for any number of compact students!)
    resolved_distill_targets: Optional[Path] = Path(args.distill_targets) if args.distill_targets else None
    if args.teacher_checkpoint:
        if resolved_distill_targets is None:
            t_slug = str(args.teacher_checkpoint).rstrip("/").split("/")[-1].replace(".pt", "").replace(".", "_")
            base_dir = Path(args.cache_dir) if args.cache_dir else out_root
            resolved_distill_targets = base_dir / f"teacher_targets_{t_slug}.pt"
        distill_cmd = [
            py, "-m", "quvis_pharm.distill",
            "--teacher-checkpoint", str(args.teacher_checkpoint),
            "--data-dir", str(args.data_dir),
            "--out", str(resolved_distill_targets),
            "--benchmarks", *benchmarks,
            "--batch-size", str(args.eval_batch_size),
            "--max-seq-len", str(args.max_seq_len),
            "--seed", str(seeds[0]),
            "--dtype", "bf16",
        ]
        if args.cache_dir:
            distill_cmd.extend(["--cache-dir", str(args.cache_dir)])
        _run_cmd(distill_cmd, dry_run=args.dry_run)

    for seed in seeds:
        for arm in arms:
            arm_root = out_root / f"{arm}_s{seed}"
            stage1_ckpt: Optional[Path] = None
            stage2_ckpt: Optional[Path] = None
            final_ckpt: Optional[Path] = None

            s1_dir = arm_root / "stage1_probe"
            existing_s1 = s1_dir / "state" / "best.pt"
            done_s1 = (s1_dir / "completed.json").exists() and existing_s1.exists()
            if 1 in stages:
                if done_s1 and not args.force_retrain and not args.dry_run:
                    print(f"[run_frontier_g4] Reusing completed Stage-1 checkpoint: {existing_s1}", flush=True)
                else:
                    cmd1 = [
                        py, "-m", "quvis_pharm.train",
                        "--stage", "1",
                        "--arm", arm,
                        "--bridge", args.bridge,
                        "--benchmarks", *benchmarks,
                        "--data-dir", str(args.data_dir),
                        "--out-dir", str(s1_dir),
                        "--seed", str(seed),
                        "--max-steps", str(args.max_steps_stage1),
                        "--batch-size", str(args.batch_size_stage1),
                        "--eval-every", str(args.eval_every_stage1),
                        "--dtype", "bf16",
                    ]
                    if args.cache_dir:
                        cmd1.extend(["--cache-dir", str(args.cache_dir)])
                    s1_latest = s1_dir / "state" / "latest.pt"
                    if s1_latest.exists() and not args.force_retrain and not args.dry_run:
                        cmd1.extend(["--resume-training", str(s1_latest)])
                    _run_cmd(cmd1, dry_run=args.dry_run)
                stage1_ckpt = existing_s1
                final_ckpt = stage1_ckpt

            s2_dir = arm_root / "stage2_sft"
            existing_s2 = s2_dir / "state" / "best.pt"
            done_s2 = (s2_dir / "completed.json").exists() and existing_s2.exists()
            if 2 in stages:
                if done_s2 and not args.force_retrain and not args.dry_run:
                    print(f"[run_frontier_g4] Reusing completed Stage-2 checkpoint: {existing_s2}", flush=True)
                else:
                    cmd2 = [
                        py, "-m", "quvis_pharm.train",
                        "--stage", "2",
                        "--arm", arm,
                        "--bridge", args.bridge,
                        "--llm-name", backbone_id,
                        "--benchmarks", *benchmarks,
                        "--data-dir", str(args.data_dir),
                        "--out-dir", str(s2_dir),
                        "--seed", str(seed),
                        "--max-steps", str(args.max_steps_stage2),
                        "--batch-size", str(args.batch_size_stage2),
                        "--grad-accum", str(args.grad_accum),
                        "--max-seq-len", str(args.max_seq_len),
                        "--lr", str(args.lr),
                        "--llm-lr", str(args.llm_lr),
                        "--infonce-weight", str(args.infonce_weight),
                        "--counterfactual-weight", str(args.counterfactual_weight),
                        "--cf-every", str(args.cf_every),
                        "--eval-every", str(args.eval_every_stage2),
                        "--dtype", "bf16",
                    ]
                    if use_4bit:
                        cmd2.append("--load-in-4bit")
                    if args.cache_dir:
                        cmd2.extend(["--cache-dir", str(args.cache_dir)])
                    s2_latest = s2_dir / "state" / "latest.pt"
                    if s2_latest.exists() and not args.force_retrain and not args.dry_run:
                        print(f"[run_frontier_g4] Auto-resuming incomplete Stage-2 run from: {s2_latest}", flush=True)
                        cmd2.extend(["--resume-training", str(s2_latest)])
                    elif 1 in stages and stage1_ckpt is not None:
                        cmd2.extend(["--init-packer-from", str(stage1_ckpt)])
                    elif args.init_packer_from_teacher and args.teacher_checkpoint:
                        cmd2.extend(["--init-packer-from", str(args.teacher_checkpoint)])
                    if resolved_distill_targets is not None:
                        cmd2.extend([
                            "--distill-targets", str(resolved_distill_targets),
                            "--distill-weight", str(args.distill_weight),
                            "--distill-repr-weight", str(args.distill_repr_weight),
                            "--distill-temp", str(args.distill_temp),
                        ])
                    _run_cmd(cmd2, dry_run=args.dry_run)
                stage2_ckpt = existing_s2
                final_ckpt = stage2_ckpt
            elif existing_s2.exists():
                stage2_ckpt = existing_s2

            if 3 in stages:
                s3_dir = arm_root / "stage3_grpo"
                existing_s3 = s3_dir / "state" / "best.pt"
                done_s3 = (s3_dir / "completed.json").exists() and existing_s3.exists()
                if done_s3 and not args.force_retrain and not args.dry_run:
                    print(f"[run_frontier_g4] Reusing completed Stage-3 checkpoint: {existing_s3}", flush=True)
                else:
                    cmd3 = [
                        py, "-m", "quvis_pharm.train",
                        "--stage", "3",
                        "--arm", arm,
                        "--bridge", args.bridge,
                        "--llm-name", backbone_id,
                        "--benchmarks", *benchmarks,
                        "--data-dir", str(args.data_dir),
                        "--out-dir", str(s3_dir),
                        "--seed", str(seed),
                        "--max-steps", str(args.max_steps_stage3),
                        "--batch-size", str(args.batch_size_stage3),
                        "--max-seq-len", str(args.max_seq_len),
                        "--grpo-lr", str(args.grpo_lr),
                        "--grpo-llm-lr", str(args.grpo_llm_lr),
                        "--grpo-group-size", str(args.grpo_group_size),
                        "--grpo-sft-anchor-weight", str(args.grpo_sft_anchor_weight),
                        "--eval-every", str(args.eval_every_stage3),
                        "--dtype", "bf16",
                    ]
                    if use_4bit:
                        cmd3.append("--load-in-4bit")
                    if args.cache_dir:
                        cmd3.extend(["--cache-dir", str(args.cache_dir)])
                    s3_latest = s3_dir / "state" / "latest.pt"
                    if s3_latest.exists() and not args.force_retrain and not args.dry_run:
                        cmd3.extend(["--resume-training", str(s3_latest)])
                    elif stage2_ckpt is not None:
                        cmd3.extend(["--resume", str(stage2_ckpt)])
                    _run_cmd(cmd3, dry_run=args.dry_run)
                final_ckpt = existing_s3

            if 2 in stages and 3 in stages and stage2_ckpt is not None:
                eval_s2 = [
                    py, "-m", "quvis_pharm.eval_suite",
                    "--checkpoint", str(stage2_ckpt),
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(arm_root / "stage2_eval"),
                    "--run-tag", f"{arm}_{args.bridge}_s{seed}_stage2",
                    "--benchmarks", *benchmarks,
                    "--batch-size", str(args.eval_batch_size),
                    "--max-seq-len", str(args.max_seq_len),
                    "--seed", str(seed),
                ]
                if args.cache_dir:
                    eval_s2.extend(["--cache-dir", str(args.cache_dir)])
                if use_4bit:
                    eval_s2.append("--load-in-4bit")
                if args.eval_generation:
                    eval_s2.extend(["--eval-generation", "--eval-gen-max-samples", str(args.eval_gen_max_samples)])
                _run_cmd(eval_s2, dry_run=args.dry_run)

            if final_ckpt is not None:
                eval_cmd = [
                    py, "-m", "quvis_pharm.eval_suite",
                    "--checkpoint", str(final_ckpt),
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(arm_root),
                    "--run-tag", f"{arm}_{args.bridge}_s{seed}",
                    "--benchmarks", *benchmarks,
                    "--batch-size", str(args.eval_batch_size),
                    "--max-seq-len", str(args.max_seq_len),
                    "--seed", str(seed),
                ]
                if args.cache_dir:
                    eval_cmd.extend(["--cache-dir", str(args.cache_dir)])
                if use_4bit:
                    eval_cmd.append("--load-in-4bit")
                if args.eval_generation and (2 in stages or 3 in stages):
                    eval_cmd.extend(["--eval-generation", "--eval-gen-max-samples", str(args.eval_gen_max_samples)])
                _run_cmd(eval_cmd, dry_run=args.dry_run)

    # H4 & bridge architectural ablations
    if args.run_ablations and 2 in stages:
        s0 = seeds[0]
        s1_ref = out_root / f"quantum_vision_s{s0}" / "stage1_probe" / "state" / "best.pt"
        for abl_name, abl_bridge, extra_flags in (
            ("noext_h4", args.bridge, ["--no-extensive-stream"]),
            ("bridge_qformer", "qformer", []),
            ("bridge_layer0", "layer0_mlp", []),
        ):
            abl_dir = out_root / f"ablation_{abl_name}_s{s0}"
            abl_best = abl_dir / "state" / "best.pt"
            if (abl_dir / "completed.json").exists() and abl_best.exists() and not args.force_retrain and not args.dry_run:
                print(f"[run_frontier_g4] Reusing completed ablation: {abl_best}", flush=True)
            else:
                cmd_a = [
                    py, "-m", "quvis_pharm.train",
                    "--stage", "2",
                    "--arm", "quantum_vision",
                    "--bridge", abl_bridge,
                    "--llm-name", backbone_id,
                    "--benchmarks", *benchmarks,
                    "--data-dir", str(args.data_dir),
                    "--out-dir", str(abl_dir),
                    "--seed", str(s0),
                    "--max-steps", str(args.max_steps_stage2),
                    "--batch-size", str(args.batch_size_stage2),
                    "--grad-accum", str(args.grad_accum),
                    "--max-seq-len", str(args.max_seq_len),
                    "--lr", str(args.lr),
                    "--llm-lr", str(args.llm_lr),
                    "--infonce-weight", str(args.infonce_weight),
                    "--counterfactual-weight", str(args.counterfactual_weight),
                    "--cf-every", str(args.cf_every),
                    "--eval-every", str(args.eval_every_stage2),
                    "--dtype", "bf16",
                    *extra_flags,
                ]
                if args.cache_dir:
                    cmd_a.extend(["--cache-dir", str(args.cache_dir)])
                abl_latest = abl_dir / "state" / "latest.pt"
                if abl_latest.exists() and not args.force_retrain and not args.dry_run:
                    cmd_a.extend(["--resume-training", str(abl_latest)])
                elif 1 in stages and abl_name != "noext_h4" and s1_ref.exists():
                    cmd_a.extend(["--init-packer-from", str(s1_ref)])
                if use_4bit:
                    cmd_a.append("--load-in-4bit")
                _run_cmd(cmd_a, dry_run=args.dry_run)
            eval_a = [
                py, "-m", "quvis_pharm.eval_suite",
                "--checkpoint", str(abl_dir / "state" / "best.pt"),
                "--data-dir", str(args.data_dir),
                "--out-dir", str(abl_dir),
                "--run-tag", f"ablation_{abl_name}_s{s0}",
                "--benchmarks", *benchmarks,
                "--batch-size", str(args.eval_batch_size),
                "--max-seq-len", str(args.max_seq_len),
                "--seed", str(s0),
            ]
            if args.cache_dir:
                eval_a.extend(["--cache-dir", str(args.cache_dir)])
            if use_4bit:
                eval_a.append("--load-in-4bit")
            _run_cmd(eval_a, dry_run=args.dry_run)

    # Aggregate results with Holm-Bonferroni tests
    _run_cmd(
        [
            py, str(Path(__file__).resolve().parent / "analyze_results.py"),
            "--results-dir", str(out_root),
            "--out-dir", str(out_root / "analysis"),
        ],
        dry_run=args.dry_run,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="End-to-end QuVis-Pharm frontier pipeline.")
    p.add_argument("--backbone", type=str, default="qwen4")
    p.add_argument("--quantization", choices=("bf16", "4bit"), default="bf16")
    p.add_argument("--stages", type=str, default="2")
    p.add_argument("--arms", type=str, default="quantum_vision")
    p.add_argument("--bridge", type=str, default="chem_deepstack")
    p.add_argument("--benchmarks", type=str, default="all")
    p.add_argument("--seeds", type=str, default="42")
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default=None)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--max-steps-stage1", type=int, default=800)
    p.add_argument("--max-steps-stage2", type=int, default=3200)
    p.add_argument("--max-steps-stage3", type=int, default=150)
    p.add_argument("--eval-every-stage1", type=int, default=200)
    p.add_argument("--eval-every-stage2", type=int, default=400)
    p.add_argument("--eval-every-stage3", type=int, default=50)
    p.add_argument("--batch-size-stage1", type=int, default=32)
    p.add_argument("--batch-size-stage2", type=int, default=4)
    p.add_argument("--batch-size-stage3", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--llm-lr", type=float, default=5e-5)
    p.add_argument("--grpo-lr", type=float, default=1e-5)
    p.add_argument("--grpo-llm-lr", type=float, default=3e-6)
    p.add_argument("--infonce-weight", type=float, default=0.50)
    p.add_argument("--teacher-checkpoint", type=str, default=None, help="Teacher .pt path, run dir, or HF repo ID for student distillation.")
    p.add_argument("--distill-targets", type=str, default=None, help="Optional path to pre-exported teacher_targets.pt.")
    p.add_argument("--distill-weight", type=float, default=0.50)
    p.add_argument("--distill-repr-weight", type=float, default=0.25)
    p.add_argument("--distill-temp", type=float, default=2.0)
    p.add_argument("--init-packer-from-teacher", action="store_true", help="Warm-start student ChemFeaturePacker from teacher checkpoint.")
    p.add_argument("--counterfactual-weight", type=float, default=0.25)
    p.add_argument("--cf-every", type=int, default=4)
    p.add_argument("--grpo-group-size", type=int, default=4)
    p.add_argument("--grpo-sft-anchor-weight", type=float, default=0.30)
    p.add_argument("--eval-gen-max-samples", type=int, default=160)
    p.add_argument("--run-clamp-baselines", action="store_true")
    p.add_argument("--run-ablations", action="store_true")
    p.add_argument("--eval-generation", action="store_true")
    p.add_argument("--force-retrain", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    run_pipeline(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
