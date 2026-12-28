#!/usr/bin/env python3
"""Multi-Seed Statistical Aggregator & 3-Way Anti-Illusion Report Generator for QuVis-Pharm.

Aggregates per-run JSON payloads produced by `quvis_pharm.eval_suite` and
`quvis_pharm.baselines`, computes 95% bootstrap CIs and Holm-Bonferroni paired tests
(`quantum_vision` vs every baseline arm across matched seeds), and writes `summary.json`
plus a publication-ready Markdown report (`summary.md`).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from quvis_pharm.stats import bootstrap_ci, holm, mean_ci_t, t_test_less

PRIMARY_METRICS: Dict[str, Tuple[str, bool, str]] = {
    "fsmol_zeroshot": ("delta_auprc", True, "FS-Mol ΔAUPRC ↑"),
    "fsmol_stereo_cliff": ("acc", True, "Stereo Cliff Acc ↑"),
    "chidek_optical": ("acc", True, "ChiDeK Optical Acc ↑"),
}

SECONDARY_METRICS: Dict[str, List[Tuple[str, str]]] = {
    "fsmol_zeroshot": [
        ("auroc", "AUROC ↑"),
        ("cap128_delta_auprc", "128-Cap ΔAUPRC ↑"),
        ("src7_delta_auprc", "src7 ΔAUPRC ↑"),
        ("non_src7_delta_auprc", "non-src7 ΔAUPRC ↑"),
        ("cliff_delta_auprc", "Cliff ΔAUPRC ↑"),
        ("within_assay_stereo_acc", "Within-Assay Stereo ↑"),
    ],
    "fsmol_stereo_cliff": [
        ("enantiomer_acc", "Enantiomer Acc ↑"),
        ("diastereomer_acc", "Diastereomer Acc ↑"),
        ("macro_acc", "Macro Acc ↑"),
        ("mirror_consistency_rate", "MCR ↑"),
        ("auroc", "AUROC ↑"),
    ],
    "chidek_optical": [
        ("mirror_consistency_rate", "MCR ↑"),
        ("auroc", "AUROC ↑"),
    ],
}


def _load_result_files(results_dir: Path) -> List[Dict[str, Any]]:
    payloads: List[Dict[str, Any]] = []
    for p in sorted(results_dir.rglob("*.json")):
        if p.name in ("config.json", "metrics.json", "summary.json", "manifest.json", "meta.json"):
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "meta" in data and "summary" in data:
            payloads.append(data)
    return payloads


def _extract(payload: Dict[str, Any], bm: str, pm: str, section: str, key: str) -> Optional[float]:
    bm_d = payload.get("summary", {}).get(bm, {})
    if section == "generation":
        val = bm_d.get("generation", {}).get(key)
    else:
        val = bm_d.get(pm, {}).get(section, {}).get(key)
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _summarize(xs: Sequence[float], seed: int = 2026) -> Dict[str, float]:
    vals = [float(x) for x in xs if math.isfinite(float(x))]
    n = len(vals)
    if n == 0:
        return {"n": 0.0, "mean": float("nan"), "std": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    mean = sum(vals) / n
    std = math.sqrt(sum((x - mean) ** 2 for x in vals) / max(n - 1, 1)) if n >= 2 else 0.0
    if n >= 2:
        ci_lo, ci_hi = bootstrap_ci(vals, level=0.95, n=5000, seed=seed)
        t_lo, t_hi = mean_ci_t(vals, level=0.95)
    else:
        ci_lo = ci_hi = t_lo = t_hi = mean
    return {"n": float(n), "mean": mean, "std": std, "ci_lo": ci_lo, "ci_hi": ci_hi, "t_ci_lo": t_lo, "t_ci_hi": t_hi}


def aggregate_results(
    results_dir: Path,
    *,
    reference_arm: str = "quantum_vision",
    prompt_mode: str = "with_smiles",
    seed: int = 2026,
) -> Dict[str, Any]:
    payloads = _load_result_files(results_dir)
    groups: Dict[Tuple[str, str, str, int, bool, bool], Dict[int, Dict[str, Any]]] = defaultdict(dict)
    for pl in payloads:
        meta = pl["meta"]
        key = (
            str(meta.get("mode", "")),
            str(meta.get("arm", "")),
            str(meta.get("bridge", "")),
            int(meta.get("stage", 1)),
            bool(meta.get("use_extensive_stream", True)),
            bool(meta.get("no_pubchemdeberta", False)),
        )
        groups[key][int(meta.get("seed", 0))] = pl

    aggregated: Dict[str, Any] = {}
    for (mode, arm, bridge, stage, use_ext, no_bio), by_seed in sorted(groups.items()):
        tag = f"{mode}__{arm}__{bridge}__s{stage}" + ("" if use_ext else "__noext") + ("__no_bio" if no_bio else "")
        entry: Dict[str, Any] = {
            "mode": mode,
            "arm": arm,
            "bridge": bridge,
            "stage": stage,
            "use_extensive_stream": use_ext,
            "no_pubchemdeberta": no_bio,
            "seeds": sorted(by_seed.keys()),
            "benchmarks": {},
        }
        for bm, (pkey, _hib, _disp) in PRIMARY_METRICS.items():
            clean_v = [v for s in sorted(by_seed) if (v := _extract(by_seed[s], bm, prompt_mode, "clean", pkey)) is not None]
            if not clean_v:
                continue
            bm_obj: Dict[str, Any] = {
                "primary_metric": pkey,
                "clean": _summarize(clean_v, seed=seed),
                "secondary": {},
            }
            for ctrl_sec in ("drop_zero", "drop_shuffle", "drop_assay_shuffle"):
                dv = [v for s in sorted(by_seed) if (v := _extract(by_seed[s], bm, prompt_mode, ctrl_sec, pkey)) is not None]
                bm_obj[ctrl_sec] = _summarize(dv, seed=seed) if dv else None
            mflip = [v for s in sorted(by_seed) if (v := _extract(by_seed[s], bm, prompt_mode, "mirror_sensitivity", "mirror_pred_flip_rate")) is not None]
            bm_obj["mirror_pred_flip_rate"] = _summarize(mflip, seed=seed) if mflip else None
            for sk, _sd in SECONDARY_METRICS.get(bm, []):
                sv = [v for s in sorted(by_seed) if (v := _extract(by_seed[s], bm, prompt_mode, "clean", sk)) is not None]
                if sv:
                    bm_obj["secondary"][sk] = _summarize(sv, seed=seed)
            entry["benchmarks"][bm] = bm_obj
        aggregated[tag] = entry

    # Paired Holm-Bonferroni tests vs reference arm across:
    #   (a) same (mode, bridge, stage) encoder/H4 ablations,
    #   (b) cross-bridge ablations (qformer / layer0_mlp vs chem_deepstack at same mode/stage), and
    #   (c) external baselines (e.g. CLAMP 2D dual encoders) vs the primary highest-stage reference!
    paired_tests: List[Dict[str, Any]] = []
    raw_ps: List[float] = []
    seen_pairs: set[Tuple[str, str, str]] = set()

    # Identify primary reference config (prefer stage1b_ensemble or highest stage chem_deepstack quantum_vision)
    ref_candidates = [
        k for k in groups if k[1] == reference_arm and k[4] is True and k[5] is False
    ]
    ref_candidates.sort(
        key=lambda k: (
            2 if k[0] == "stage1b_ensemble" else (1 if k[0] == "llm_full" else 0),
            1 if k[2] in ("v6_2_lgbm_cca_ensemble", "chem_deepstack") else 0,
            k[3],
        ),
        reverse=True,
    )
    primary_ref_key = ref_candidates[0] if ref_candidates else None

    def _tag_of(k: Tuple[str, str, str, int, bool, bool]) -> str:
        m_k, a_k, b_k, st_k, ext_k, nb_k = k
        return f"{m_k}__{a_k}__{b_k}__s{st_k}" + ("" if ext_k else "__noext") + ("__no_bio" if nb_k else "")

    for base_key, base_seeds in sorted(groups.items()):
        mode, arm, bridge, stage, use_ext, no_bio = base_key
        candidate_refs = [
            (mode, reference_arm, "chem_deepstack", stage, True, False),
            (mode, reference_arm, bridge, stage, True, False),
        ]
        if primary_ref_key is not None and (
            mode in ("baseline", "stage1_dual", "stage1_v6_5fold", "fast_probe")
            or no_bio
            or (mode == "llm_full" and arm == reference_arm and stage < primary_ref_key[3])
        ):
            candidate_refs.insert(0, primary_ref_key)
        ref_key = next((rk for rk in candidate_refs if rk in groups and rk != base_key), None)
        if ref_key is None:
            continue
        ref_seeds = groups[ref_key]
        common = sorted(set(base_seeds) & set(ref_seeds))
        if len(common) < 2:
            continue
        ref_tag = _tag_of(ref_key)
        base_tag = _tag_of(base_key)
        for bm, (pkey, hib, _disp) in PRIMARY_METRICS.items():
            if (bm, ref_tag, base_tag) in seen_pairs:
                continue
            diffs: List[float] = []
            for s in common:
                vr = _extract(ref_seeds[s], bm, prompt_mode, "clean", pkey)
                vb = _extract(base_seeds[s], bm, prompt_mode, "clean", pkey)
                if vr is not None and vb is not None:
                    diffs.append((vb - vr) if hib else (vr - vb))  # negative => reference is better
            if len(diffs) >= 2:
                seen_pairs.add((bm, ref_tag, base_tag))
                p_one, p_two = t_test_less(diffs)
                paired_tests.append(
                    {
                        "benchmark": bm,
                        "metric": pkey,
                        "reference": ref_tag,
                        "baseline": base_tag,
                        "n_seeds": len(diffs),
                        "mean_gain_ref_over_base": -sum(diffs) / len(diffs),
                        "p_one_sided": p_one,
                        "p_two_sided": p_two,
                    }
                )
                raw_ps.append(p_two)
    if raw_ps:
        adj = holm(raw_ps)
        for row, hp in zip(paired_tests, adj):
            row["holm_p"] = hp

    return {
        "n_result_files": len(payloads),
        "prompt_mode": prompt_mode,
        "reference_arm": reference_arm,
        "configs": aggregated,
        "paired_tests": paired_tests,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        f"# QuVis-Pharm Multi-Seed Summary (`prompt_mode={report['prompt_mode']}`)",
        "",
        f"- Result files aggregated: **{report['n_result_files']}**",
        f"- Reference arm: `{report['reference_arm']}`",
        "",
        "## Primary Zero-Shot Pharmacology & Chiral Metrics (Mean ± Std)",
        "",
        "| Config | Seeds | FS-Mol ΔAUPRC ↑ | FS-Mol AUROC ↑ | Stereo Cliff Acc ↑ | Enantiomer Acc ↑ | Stereo MCR ↑ | ChiDeK Optical Acc ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cfg_name, cfg in report["configs"].items():
        bms = cfg["benchmarks"]

        def _fmt(bm: str, sec: str = "clean", sk: Optional[str] = None) -> str:
            b = bms.get(bm)
            if not b:
                return "—"
            obj = b["secondary"].get(sk) if sk else b.get(sec)
            if not obj or not math.isfinite(obj["mean"]):
                return "—"
            return f"{obj['mean']:.4f} ± {obj['std']:.4f}"

        lines.append(
            f"| `{cfg_name}` | {len(cfg['seeds'])} | {_fmt('fsmol_zeroshot')} | "
            f"{_fmt('fsmol_zeroshot', sk='auroc')} | {_fmt('fsmol_stereo_cliff')} | "
            f"{_fmt('fsmol_stereo_cliff', sk='enantiomer_acc')} | "
            f"{_fmt('fsmol_stereo_cliff', sk='mirror_consistency_rate')} | {_fmt('chidek_optical')} |"
        )

    lines.extend(
        [
            "",
            "## 3-Way Anti-Illusion Causal Decomposition (`Δ_mol_zero` / `Δ_assay_shuffle` / `Mirror Flip`)",
            "",
            "| Config | FS-Mol `Δ_mol_zero` / `Δ_assay_shuf` | Stereo Cliff `Δ_mol_zero` / `Δ_assay_shuf` / `Mirror Flip` | ChiDeK `Δ_mol_zero` / `Mirror Flip` |",
            "|---|---:|---:|---:|",
        ]
    )
    for cfg_name, cfg in report["configs"].items():
        bms = cfg["benchmarks"]

        def _v(bm: str, key: str) -> str:
            obj = (bms.get(bm) or {}).get(key)
            if not obj or not math.isfinite(obj["mean"]):
                return "—"
            return f"{obj['mean']:+.3f}"

        lines.append(
            f"| `{cfg_name}` | {_v('fsmol_zeroshot', 'drop_zero')} / {_v('fsmol_zeroshot', 'drop_assay_shuffle')} | "
            f"{_v('fsmol_stereo_cliff', 'drop_zero')} / {_v('fsmol_stereo_cliff', 'drop_assay_shuffle')} / {_v('fsmol_stereo_cliff', 'mirror_pred_flip_rate')} | "
            f"{_v('chidek_optical', 'drop_zero')} / {_v('chidek_optical', 'mirror_pred_flip_rate')} |"
        )

    if report["paired_tests"]:
        lines.extend(
            [
                "",
                "## Holm-Bonferroni Paired Significance Tests",
                "",
                "| Benchmark | Reference vs Baseline | Gain | Seeds | Two-Sided p | Holm p |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for t in report["paired_tests"]:
            lines.append(
                f"| `{t['benchmark']}` | `{t['reference']}` vs `{t['baseline']}` | "
                f"{t['mean_gain_ref_over_base']:+.4f} | {t['n_seeds']} | {t['p_two_sided']:.4f} | {t['holm_p']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description="Aggregate QuVis-Pharm multi-seed results.")
    p.add_argument("--results-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--prompt-mode", type=str, default="with_smiles")
    p.add_argument("--reference-arm", type=str, default="quantum_vision")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = aggregate_results(Path(args.results_dir), reference_arm=args.reference_arm, prompt_mode=args.prompt_mode)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_markdown(report)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
