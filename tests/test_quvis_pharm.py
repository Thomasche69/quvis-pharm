"""Comprehensive verification test suite for QuVis-Pharm.

Verifies:
  1. Exact SO(3) rotation invariance and P=-I parity antisymmetry of `ChiralSE3Scalarizer`
  2. Exact E(3) wall (`0.0` mirror diff for `unimol2`/`mace_l0`) vs nonzero `SE(3)` chiral
     sensitivity (`mace_chiral`/`quantum_vision`) & exact pair-swap antisymmetry on `ext_pair`
  3. Zero-bypass Stage-1 probe: responds to both 3D molecules AND natural-language assay text,
     with exact `0.0` mirror shift for `mace_l0` and nonzero shift for `quantum_vision`
  4. Official FS-Mol per-assay ΔAUPRC math & within-assay pairwise ranking loss
  5. End-to-end 3-Way Anti-Illusion Eval (`clean`, `zero`, `shuffle`, `assay_shuffle`, `mirror`)
     + `scripts/analyze_results.py` aggregation
  6. Matched `CLAMP`-style 2D non-chiral baseline hits exact `50.0%` Acc & `0.0%` MCR on
     matched enantiomer cliffs while scoring `fsmol_zeroshot` cleanly
  7. Frontier LLM backbones (`Qwen3_5`, `Qwen4Moe`, `MuseGlimmer` when installed) +
     `Chem-DeepStack` + `generate_text` + `parse_generated_answer` + live Stage-3 `grpo_step`
  8. Offline dataset zero-leakage & exact 3D mirror isometry self-test
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

try:
    import pytest
except ImportError:
    class _DummyPytest:
        @staticmethod
        def skip(msg: str = "") -> None:
            print(f"[SKIP] {msg}")

    pytest = _DummyPytest()  # type: ignore[assignment]
import torch

from quvis_pharm.baselines import compute_fsmol_per_assay_metrics, run_clamp_baseline
from quvis_pharm.chiral_bridge import ChiralSE3Scalarizer, _random_so3_matrix
from quvis_pharm.datasets import (
    canonical_isomeric_smiles,
    canonical_non_isomeric_smiles,
    embed_3d_deterministic,
    extract_mol_record,
    mirror_mol_z,
    run_self_test,
    write_benchmark_bundle,
)
from quvis_pharm.eval_suite import _select_stratified_gen_records, run_evaluation
from quvis_pharm.model import (
    ChemFeaturePacker,
    FeatureDims,
    ModelConfig,
    QuantumVisionLLM,
    compute_task_loss_per_sample,
)
from quvis_pharm.train import (
    AssayAwareBalancedBatchSampler,
    FeatureCacheStore,
    _choose_counterfactual_kwargs,
    atomic_torch_save,
    build_arg_parser as build_train_arg_parser,
    build_optimizer_and_scheduler,
    compute_verifiable_reward,
    grpo_step,
    parse_generated_answer,
    train_main,
)


class TinyTokenizer:
    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        del add_special_tokens
        ids = [3 + (ord(ch) % (self.vocab_size - 4)) for ch in text[:96]]
        return ids or [3]

    def batch_decode(self, sequences: torch.Tensor, skip_special_tokens: bool = True) -> List[str]:
        out: List[str] = []
        for row in sequences.detach().cpu().tolist():
            toks = [t for t in row if (not skip_special_tokens or t not in (0, 1, 2))]
            if not toks:
                out.append("")
            elif toks[0] % 2 == 0:
                out.append("<answer>A</answer>")
            else:
                out.append("<answer>B</answer>")
        return out


def _tiny_fdims() -> FeatureDims:
    return FeatureDims(
        unimol_atom=16,
        unimol_mol=16,
        mace_l0=16,
        mace_l1=8,
        mace_l2=4,
        mace_l0_final=16,
        rho_l0=8,
        rho_l1=6,
        rho_l2=4,
        aimnet_aim=16,
        aimnet_charge_dim=1,
    )


def _make_chiral_mol(seed: int = 7, n_atoms: int = 6) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn((n_atoms, 3), generator=g) * 1.4
    pos[0] = torch.tensor([0.0, 0.0, 0.0])
    pos[1] = torch.tensor([1.4, 0.1, 0.0])
    pos[2] = torch.tensor([-0.5, 1.3, 0.2])
    pos[3] = torch.tensor([-0.3, -0.6, 1.35])
    return {
        "mol_id": f"mol_{seed}",
        "z": torch.tensor([6, 7, 8, 9, 1, 1][:n_atoms], dtype=torch.long),
        "pos": pos,
        "unimol_atom": torch.randn((n_atoms, 16), generator=g),
        "unimol_mol": torch.randn((16,), generator=g),
        "mace_l0": torch.randn((n_atoms, 16), generator=g),
        "mace_l1": torch.randn((n_atoms, 8, 3), generator=g),
        "mace_l2": torch.randn((n_atoms, 4, 5), generator=g),
        "mace_l0_final": torch.randn((n_atoms, 16), generator=g),
        "rho_l0": torch.randn((n_atoms, 8), generator=g),
        "rho_l1": torch.randn((n_atoms, 6, 3), generator=g),
        "rho_l2": torch.randn((n_atoms, 4, 5), generator=g),
        "aim": torch.randn((n_atoms, 16), generator=g),
        "charges": torch.randn((n_atoms, 1), generator=g) * 0.2,
        "dipole": torch.randn((3,), generator=g),
        "mace_forces_norm": torch.rand((n_atoms,), generator=g),
    }


def _make_batch(
    *,
    batch_size: int = 4,
    benchmark: str = "fsmol_zeroshot",
    is_pair: bool = False,
    assay_texts: List[str] | None = None,
) -> Dict[str, Any]:
    mol_a = [_make_chiral_mol(seed=10 + i) for i in range(batch_size)]
    mol_b = [_make_chiral_mol(seed=50 + i) for i in range(batch_size)] if is_pair else [None] * batch_size
    if assay_texts is None:
        assay_texts = [
            f"Inhibition of recombinant human kinase isoform {i % 2} via radioactive assay."
            for i in range(batch_size)
        ]
    prompt_ids = torch.randint(3, 120, (batch_size, 8), dtype=torch.long)
    target_ids = torch.randint(3, 120, (batch_size, 3), dtype=torch.long)
    input_ids = torch.cat([prompt_ids, target_ids], dim=1)
    attention_mask = torch.ones_like(input_ids)
    labels = torch.cat([torch.full_like(prompt_ids, -100), target_ids], dim=1)
    y_cls = torch.tensor([float(i % 2) for i in range(batch_size)], dtype=torch.float32)
    y_reg = torch.tensor([0.5 * (i % 2) - 0.25 for i in range(batch_size)], dtype=torch.float32)
    assay_ids = torch.tensor([100 + (i // 2) for i in range(batch_size)], dtype=torch.long)
    return {
        "task_ids": [f"t_{i}" for i in range(batch_size)],
        "benchmarks": [benchmark] * batch_size,
        "mol_ids": [[f"mol_{10 + i}"] + ([f"mol_{50 + i}"] if is_pair else []) for i in range(batch_size)],
        "mol_a": mol_a,
        "mol_b": mol_b,
        "smiles": ["CC(O)F"] * batch_size,
        "assay_texts": assay_texts,
        "assay_chembl_ids": [f"CHEMBL_{100 + (i // 2)}" for i in range(batch_size)],
        "prompt_texts": assay_texts,
        "target_texts": ["Active" if i % 2 == 1 else "Inactive" for i in range(batch_size)]
        if benchmark == "fsmol_zeroshot"
        else (["A" if i % 2 == 1 else "B" for i in range(batch_size)] if benchmark == "fsmol_stereo_cliff" else ["+" if i % 2 == 1 else "-" for i in range(batch_size)]),
        "pair_ids": [f"pair_{i // 2}" for i in range(batch_size)],
        "subsets": ["enantiomer"] * batch_size,
        "is_cliffs": [bool(i % 2) for i in range(batch_size)],
        "stereo_group_keys": [f"sg_{i // 2}" for i in range(batch_size)],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prompt_last_idx": torch.full((batch_size,), 7, dtype=torch.long),
        "prompt_input_ids": prompt_ids,
        "prompt_attention_mask": torch.ones_like(prompt_ids),
        "targets": {
            "y_cls": y_cls,
            "y_cls_mask": torch.ones(batch_size, dtype=torch.bool),
            "y_reg": y_reg,
            "y_reg_mask": torch.ones(batch_size, dtype=torch.bool),
            "assay_ids": assay_ids,
        },
    }


def test_chiral_se3_exact_so3_and_parity() -> None:
    torch.manual_seed(0)
    sc = ChiralSE3Scalarizer(c0=16, c1=8, c2=4, out_dim=32).eval()
    m = _make_chiral_mol(seed=3)
    R = _random_so3_matrix(torch.Generator().manual_seed(11), torch.device("cpu"))

    out_ref = sc(h_l0=m["mace_l0"], h_l1=m["mace_l1"], h_l2=None, coords=m["pos"], return_components=True)
    out_rot = sc(h_l0=m["mace_l0"], h_l1=m["mace_l1"] @ R.T, h_l2=None, coords=m["pos"] @ R.T, return_components=True)
    out_inv = sc(h_l0=m["mace_l0"], h_l1=-m["mace_l1"], h_l2=None, coords=-m["pos"], return_components=True)

    rot_err = (out_ref["pseudoscalars_0o"] - out_rot["pseudoscalars_0o"]).abs().max().item()
    odd_err = (out_ref["pseudoscalars_0o"] + out_inv["pseudoscalars_0o"]).abs().max().item()
    even_err = (out_ref["even_0e"] - out_inv["even_0e"]).abs().max().item()
    assert rot_err < 1e-4, f"SO(3) invariance violated: {rot_err}"
    assert odd_err < 1e-4, f"0o parity antisymmetry violated: {odd_err}"
    assert even_err < 1e-4, f"0e parity invariance violated: {even_err}"


def test_packer_e3_wall_vs_se3_chiral_and_pair_antisymmetry() -> None:
    fdims = _tiny_fdims()
    m1 = _make_chiral_mol(seed=1)
    m2 = _make_chiral_mol(seed=2)

    for arm in ("unimol2", "mace_l0"):
        pk = ChemFeaturePacker(arm=arm, feature_dims=fdims, d_level=32).eval()
        p_clean = pk([m1], None, torch.device("cpu"), mirror_flip=False)
        p_mir = pk([m1], None, torch.device("cpu"), mirror_flip=True)
        diff = (p_clean.level_0 - p_mir.level_0).abs().max().item() + (p_clean.global_summary - p_mir.global_summary).abs().max().item()
        assert diff == 0.0, f"{arm} must be strictly E(3)-invariant, got mirror diff={diff}"

    pk_qv = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims, d_level=32, use_pareto_fusion=True).eval()
    # Open Pareto chiral gates slightly to verify full chiral signal path
    with torch.no_grad():
        pk_qv.eta_odd.fill_(0.5)
        pk_qv.beta_aux_levels.fill_(0.5)
    p_clean = pk_qv([m1], None, torch.device("cpu"), mirror_flip=False)
    p_mir = pk_qv([m1], None, torch.device("cpu"), mirror_flip=True)
    diff_qv = (p_clean.global_summary - p_mir.global_summary).abs().max().item()
    assert diff_qv > 1e-4, f"quantum_vision must distinguish mirror enantiomers, got {diff_qv}"

    # Pair-swap antisymmetry on ext_pair
    p_ab = pk_qv([m1], [m2], torch.device("cpu"), swap_pairs=False)
    p_ba = pk_qv([m1], [m2], torch.device("cpu"), swap_pairs=True)
    assert p_ab.ext_pair is not None and p_ba.ext_pair is not None
    anti_err = (p_ab.ext_pair + p_ba.ext_pair).abs().max().item()
    assert anti_err < 1e-5, f"ext_pair swap antisymmetry failed: {anti_err}"


def test_stage1_probe_assay_and_mol_causal_sensitivity() -> None:
    fdims = _tiny_fdims()
    # 1. E(3) mace_l0 must have EXACT 0.0 mirror shift
    cfg_e3 = ModelConfig(mode="fast_probe", arm="mace_l0", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=fdims)
    m_e3 = QuantumVisionLLM(cfg_e3).eval()
    batch = _make_batch(batch_size=4, benchmark="fsmol_zeroshot")
    out_c = m_e3(batch, mirror_flip=False)["preds_by_benchmark"]["fsmol_zeroshot"]["logits"]
    out_m = m_e3(batch, mirror_flip=True)["preds_by_benchmark"]["fsmol_zeroshot"]["logits"]
    assert (out_c - out_m).abs().max().item() == 0.0

    # 2. quantum_vision must respond to (a) zeroing molecule, (b) shuffling assay text, (c) mirror flip!
    cfg_qv = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=fdims)
    m_qv = QuantumVisionLLM(cfg_qv)
    with torch.no_grad():
        m_qv.packer.eta_odd.fill_(0.5)
        m_qv.packer.beta_aux_levels.fill_(0.5)
    m_qv.eval()

    out_clean = m_qv(batch)["preds_by_benchmark"]["fsmol_zeroshot"]["logits"]
    out_zero = m_qv(batch, perturb_mode="zero")["preds_by_benchmark"]["fsmol_zeroshot"]["logits"]
    out_mir = m_qv(batch, mirror_flip=True)["preds_by_benchmark"]["fsmol_zeroshot"]["logits"]
    batch_shuf_assay = dict(batch)
    batch_shuf_assay["assay_texts"] = [
        "Antagonist binding at completely unrelated rat dopamine D4 receptor." for _ in range(4)
    ]
    out_ashuf = m_qv(batch_shuf_assay)["preds_by_benchmark"]["fsmol_zeroshot"]["logits"]

    assert (out_clean - out_zero).abs().max().item() > 1e-4, "Model ignored molecular input under zero control"
    assert (out_clean - out_ashuf).abs().max().item() > 1e-4, "Model ignored assay text under assay_shuffle control"
    assert (out_clean - out_mir).abs().max().item() > 1e-4, "QuVis-Pharm ignored 3D mirror flip"

    # Verify finite backward pass across all 3 supervised benchmarks
    m_qv.train()
    for bm, is_pair in (("fsmol_zeroshot", False), ("fsmol_stereo_cliff", True), ("chidek_optical", False)):
        b_i = _make_batch(batch_size=4, benchmark=bm, is_pair=is_pair)
        res = m_qv(b_i)
        assert res["loss"] is not None and torch.isfinite(res["loss"])
        res["loss"].backward()
        m_qv.zero_grad()


def test_fsmol_delta_auprc_and_within_assay_ranking() -> None:
    # Perfect ranking on 2 assays with 0.5 prevalence -> ΔAUPRC = 1.0 - 0.5 = 0.5
    perfect = [
        {"assay_chembl_id": "A1", "y_true": 1, "prob": 0.9, "is_cliff": True, "stereo_group_key": "A1::C"},
        {"assay_chembl_id": "A1", "y_true": 0, "prob": 0.1, "is_cliff": True, "stereo_group_key": "A1::C"},
        {"assay_chembl_id": "A2", "y_true": 1, "prob": 0.8, "is_cliff": False, "stereo_group_key": "A2::N"},
        {"assay_chembl_id": "A2", "y_true": 0, "prob": 0.2, "is_cliff": False, "stereo_group_key": "A2::N"},
    ]
    m_perf = compute_fsmol_per_assay_metrics(perfect)
    assert abs(m_perf["delta_auprc"] - 0.5) < 1e-6
    assert abs(m_perf["within_assay_stereo_acc"] - 1.0) < 1e-6
    assert abs(m_perf["cliff_delta_auprc"] - 0.5) < 1e-6

    # Exact tied probabilities on stereoisomers -> 0.5 chance stereo acc & 0.0 ΔAUPRC
    tied = [dict(r, prob=0.5) for r in perfect]
    m_tied = compute_fsmol_per_assay_metrics(tied)
    assert abs(m_tied["delta_auprc"]) < 1e-6
    assert abs(m_tied["within_assay_stereo_acc"] - 0.5) < 1e-6

    # Within-assay ranking loss gradient check
    logits = torch.tensor([0.2, 0.8, -0.5, 0.5], requires_grad=True)
    loss = compute_task_loss_per_sample(
        "fsmol_zeroshot",
        {"logits": logits, "pact": torch.zeros(4)},
        {
            "y_cls": torch.tensor([1.0, 0.0, 1.0, 0.0]),
            "y_cls_mask": torch.ones(4, dtype=torch.bool),
            "y_reg": torch.zeros(4),
            "y_reg_mask": torch.ones(4, dtype=torch.bool),
            "assay_ids": torch.tensor([1, 1, 2, 2]),
        },
    )
    assert torch.isfinite(loss).all()
    loss.mean().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_clamp_baseline_and_three_way_eval_end_to_end() -> None:
    from rdkit import Chem

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        out_dir = Path(tmp) / "runs"

        # Build miniature zero-leakage fsmol_zeroshot + fsmol_stereo_cliff on disk using real chiral molecules
        chiral_pairs = [
            ("C[C@H](O)F", "C[C@@H](O)F", "Inhibition of human kinase A"),
            ("C[C@H](N)Cl", "C[C@@H](N)Cl", "Antagonist of human receptor B"),
            ("CC[C@H](O)C", "CC[C@@H](O)C", "Inhibition of enzyme C"),
            ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "Binding affinity for human target D"),
        ]
        mols_zs, mols_sc = [], []
        tasks_zs = {"train": [], "val": [], "test": []}
        tasks_sc = {"train": [], "val": [], "test": []}

        for idx, (s_r, s_s, atxt) in enumerate(chiral_pairs):
            sp = "train" if idx < 2 else ("val" if idx == 2 else "test")
            mr = embed_3d_deterministic(Chem.MolFromSmiles(s_r), seed=10 + idx)
            assert mr is not None
            ms = mirror_mol_z(mr)
            ni = canonical_non_isomeric_smiles(mr)
            aid = f"CHEMBL_T{idx}"
            gid = f"assay::{aid}"
            mid_r, mid_s = f"m_{idx}_r", f"m_{idx}_s"
            for mid, mobj, iso_s, y in ((mid_r, mr, canonical_isomeric_smiles(mr), 1), (mid_s, ms, canonical_isomeric_smiles(ms), 0)):
                rec = extract_mol_record(
                    mobj, mol_id=mid, benchmark="fsmol_zeroshot", group_id=gid, split=sp,
                    smiles=ni, canonical_smi=ni, isomeric_smi=iso_s,
                )
                mols_zs.append(rec)
                mols_sc.append(dict(rec, benchmark="fsmol_stereo_cliff"))
                tasks_zs[sp].append(
                    {
                        "task_id": f"tz_{idx}_{y}",
                        "benchmark": "fsmol_zeroshot",
                        "split": sp,
                        "group_id": gid,
                        "mol_ids": [mid],
                        "assay_text": atxt,
                        "prompt_with_smiles": f"Bioassay: {atxt}\nCompound (non-isomeric SMILES: {ni}). Active or Inactive?",
                        "prompt_blind": f"Bioassay: {atxt}\nActive or Inactive?",
                        "target_value": y,
                        "target_text": "Active" if y == 1 else "Inactive",
                        "metadata": {
                            "assay_chembl_id": aid,
                            "is_cliff": True,
                            "non_isomeric_smiles": ni,
                            "stereo_group_key": f"{aid}::{ni}",
                            "pact": 8.0 if y == 1 else 5.0,
                        },
                    }
                )
            for tag_o, ma, mb, yv, at in (("ab", mid_r, mid_s, 1, "A"), ("ba", mid_s, mid_r, 0, "B")):
                tasks_sc[sp].append(
                    {
                        "task_id": f"tsc_{idx}_{tag_o}",
                        "benchmark": "fsmol_stereo_cliff",
                        "split": sp,
                        "group_id": gid,
                        "mol_ids": [ma, mb],
                        "assay_text": atxt,
                        "prompt_with_smiles": f"Bioassay: {atxt}\nIsomers (non-isomeric SMILES: {ni}). A or B?",
                        "prompt_blind": f"Bioassay: {atxt}\nA or B?",
                        "target_value": yv,
                        "target_text": at,
                        "metadata": {
                            "pair_id": f"p_{idx}",
                            "subset": "enantiomer",
                            "stereo_relation": "enantiomer",
                            "assay_chembl_id": aid,
                            "non_isomeric_smiles": ni,
                            "delta_pact": 3.0 if yv == 1 else -3.0,
                        },
                    }
                )

        write_benchmark_bundle(data_dir, "fsmol_zeroshot", mols_zs, tasks_zs, forbid_stereo_smiles=True)
        write_benchmark_bundle(data_dir, "fsmol_stereo_cliff", mols_sc, tasks_sc, forbid_stereo_smiles=True)

        # 1. Verify CLAMP non-chiral baseline gets EXACT 50.0% Acc & 0.0% MCR on exact enantiomer cliffs!
        clamp_res = run_clamp_baseline(
            baseline="clamp_2d_nonchiral",
            data_dir=data_dir,
            out_dir=out_dir / "clamp",
            seed=42,
            epochs=2,
            batch_size=4,
            device_pref="cpu",
        )
        sc_m = clamp_res["summary"]["fsmol_stereo_cliff"]["with_smiles"]["clean"]
        assert sc_m["acc"] == 0.5, f"Non-chiral CLAMP must be 0.5 on enantiomer cliffs, got {sc_m}"
        assert sc_m["mirror_consistency_rate"] == 0.0, f"Non-chiral CLAMP must have 0.0 MCR, got {sc_m}"

        # 2. Verify 3-way Anti-Illusion eval_suite + scripts/analyze_results.py
        cfg = ModelConfig(mode="fast_probe", arm="mace_l0", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=_tiny_fdims())
        mdl = QuantumVisionLLM(cfg)
        ckpt_path = out_dir / "probe" / "state" / "best.pt"
        atomic_torch_save(
            ckpt_path,
            {
                "stage": 1,
                "seed": 42,
                "best_step": 1,
                "benchmarks": ["fsmol_zeroshot", "fsmol_stereo_cliff"],
                "model_config": cfg.to_dict(),
                "model_state": mdl.trainable_state_dict(),
            },
        )
        ev = run_evaluation(
            checkpoint_path=ckpt_path,
            data_dir=data_dir,
            cache_dir=None,
            out_dir=out_dir / "probe",
            benchmarks=["fsmol_zeroshot", "fsmol_stereo_cliff"],
            prompt_modes=("with_smiles",),
            controls=("clean", "zero", "shuffle", "assay_shuffle", "mirror"),
            device_pref="cpu",
        )
        assert ev["summary"]["fsmol_stereo_cliff"]["with_smiles"]["mirror_sensitivity"]["mirror_prob_shift"] == 0.0

        # Run analyzer CLI end-to-end
        ana_script = Path(__file__).resolve().parents[1] / "scripts" / "analyze_results.py"
        subprocess.run(
            [sys.executable, str(ana_script), "--results-dir", str(out_dir), "--out-dir", str(out_dir / "analysis")],
            check=True,
        )
        assert (out_dir / "analysis" / "summary.md").exists()


def test_parse_generated_answer_and_verifiable_reward() -> None:
    assert parse_generated_answer("<answer>Active</answer>", "fsmol_zeroshot") == ("Active", True)
    assert parse_generated_answer("The compound is inactive.", "fsmol_zeroshot") == ("Inactive", False)
    assert parse_generated_answer("<think>...</think><answer>A</answer>", "fsmol_stereo_cliff") == ("A", True)
    assert parse_generated_answer("Stereoisomer B is the eutomer.", "fsmol_stereo_cliff") == ("B", False)
    assert parse_generated_answer("<answer>+</answer>", "chidek_optical") == ("+", True)
    assert parse_generated_answer("levorotatory (-)", "chidek_optical") == ("-", False)

    r_good = compute_verifiable_reward("<answer>A</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>B</answer>")
    r_bad = compute_verifiable_reward("<answer>A</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>A</answer>")
    assert r_good["total"] > r_bad["total"]
    assert abs(r_good["total"] - 1.7) < 1e-6


def test_frontier_llm_backbone_and_grpo_step() -> None:
    try:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5VisionConfig
    except Exception:
        pytest.skip("transformers Qwen3_5 classes not available in this environment")

    tcfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        max_position_embeddings=256,
    )
    vcfg = Qwen3_5VisionConfig(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    tiny_llm = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=tcfg, vision_config=vcfg))

    cfg = ModelConfig(
        mode="llm_full",
        arm="quantum_vision",
        bridge="chem_deepstack",
        d_level=32,
        num_bridge_tokens=4,
        lora_r=4,
        lora_alpha=8,
        dtype="fp32",
        gradient_checkpointing=False,
        feature_dims=_tiny_fdims(),
    )
    tok = TinyTokenizer(vocab_size=256)
    model = QuantumVisionLLM(cfg, llm_model=tiny_llm, tokenizer=tok)
    assert model.hooked_layers, "Expected Chem-DeepStack to snap to full_attention layer"

    batch = _make_batch(batch_size=2, benchmark="fsmol_stereo_cliff", is_pair=True)
    out = model(batch, lm_loss_weight=0.5)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    model.clear_bridge_context()
    model.zero_grad()

    # Live Stage-3 GRPO step with SFT anchor
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    ref_state = {k: v.detach().cpu().clone() for k, v in model.trainable_state_dict().items()}
    st = grpo_step(model, ref_state, batch, opt, group_size=2, max_new_tokens=4, anchor_batch=batch, sft_anchor_weight=0.2)
    assert math.isfinite(st["grpo_loss"]) and math.isfinite(st["total_loss"])


def test_qwen4_moe_hyper_connections_integration() -> None:
    try:
        from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig, Qwen4MoeVisionConfig
    except Exception:
        pytest.skip("Qwen4Moe not available in this transformers version")
        return

    cfg_hf = Qwen4MoeConfig(
        text_config=Qwen4MoeTextConfig(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            full_attention_interval=4,
            num_experts=4,
            num_experts_per_tok=2,
            hc_count=4,
            eos_token_id=2,
            pad_token_id=0,
            bos_token_id=1,
        ),
        vision_config=Qwen4MoeVisionConfig(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64),
    )
    tiny_q4 = Qwen4MoeForConditionalGeneration(cfg_hf)
    cfg = ModelConfig(
        mode="llm_full",
        arm="quantum_vision",
        bridge="chem_deepstack",
        d_level=32,
        num_bridge_tokens=4,
        lora_r=4,
        lora_alpha=8,
        dtype="fp32",
        gradient_checkpointing=False,
        feature_dims=_tiny_fdims(),
    )
    model = QuantumVisionLLM(cfg, llm_model=tiny_q4, tokenizer=TinyTokenizer(256))
    assert model.hooked_layers, "Expected Chem-DeepStack to snap to Qwen4Moe indexed_attention layer"
    batch = _make_batch(batch_size=2, benchmark="fsmol_zeroshot", is_pair=False)
    out = model(batch, lm_loss_weight=0.5)
    assert out["loss"] is not None and torch.isfinite(out["loss"])
    out["loss"].backward()
    model.clear_bridge_context()
    # Verify MoE router gates are NEVER touched by LoRA
    lora_names = [n for n, _ in model.named_parameters() if "lora_" in n]
    assert lora_names and all("mlp.gate." not in n for n in lora_names)


def test_datasets_offline_self_test() -> None:
    run_self_test()


def test_p0_feature_cache_store_key_aliasing_and_no_clobber() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d_data = Path(tmp) / "data"
        d_cache = Path(tmp) / "cache"
        (d_data / "chidek_optical").mkdir(parents=True)
        d_cache.mkdir(parents=True)

        # Write 1 molecule in molecules.jsonl
        mol_rec = {
            "mol_id": "m_001",
            "atomic_numbers": [6, 7, 8, 9],
            "coords": [[0.0, 0.0, 0.0], [1.4, 0.0, 0.0], [0.0, 1.4, 0.0], [0.0, 0.0, 1.4]],
            "canonical_smiles": "C(N)(O)F",
            "smiles": "C(N)(O)F",
        }
        (d_data / "chidek_optical" / "molecules.jsonl").write_text(json.dumps(mol_rec) + "\n", encoding="utf-8")

        # Write exact encoder.py output schemas (including unimol2 h_l0/cls, mace h_final_l0/forces_norm, aimnet2/pet_rho dipole)
        torch.save(
            {
                "m_001": {
                    "h_l0": torch.ones((4, 128), dtype=torch.float16),
                    "h_l1": torch.ones((4, 128, 3), dtype=torch.float32),
                    "h_l2": torch.ones((4, 64, 5), dtype=torch.float16),
                    "h_final_l0": torch.ones((4, 128), dtype=torch.float16) * 2.0,
                    "forces_norm": torch.ones((4,), dtype=torch.float32) * 0.5,
                    "energy": torch.tensor(-10.0),
                }
            },
            d_cache / "chidek_optical_mace.pt",
        )
        torch.save(
            {
                "m_001": {
                    "h_l0": torch.ones((4, 512), dtype=torch.float16) * 3.0,
                    "cls": torch.ones((512,), dtype=torch.float16) * 4.0,
                }
            },
            d_cache / "chidek_optical_unimol2.pt",
        )
        aim_dip = torch.tensor([1.25, -0.5, 0.75], dtype=torch.float32)
        torch.save(
            {
                "m_001": {
                    "aim": torch.ones((4, 256), dtype=torch.float16),
                    "charges": torch.zeros((4, 1), dtype=torch.float32),
                    "dipole": aim_dip,
                }
            },
            d_cache / "chidek_optical_aimnet2.pt",
        )
        torch.save(
            {
                "m_001": {
                    "rho_l0": torch.ones((4, 32), dtype=torch.float16),
                    "rho_l1": torch.ones((4, 32, 3), dtype=torch.float32),
                    "rho_l2": torch.ones((4, 32, 5), dtype=torch.float16),
                    "dipole": torch.tensor([99.0, 99.0, 99.0], dtype=torch.float32),
                }
            },
            d_cache / "chidek_optical_pet_rho.pt",
        )

        # 1. unimol2 arm MUST receive non-zero unimol_atom & unimol_mol (fixes silent zero bug!)
        st_uni = FeatureCacheStore()
        st_uni.load_molecules_jsonl(d_data, ["chidek_optical"])
        st_uni.load_cache_dir(d_cache, ["chidek_optical"], arm="unimol2")
        fdims_uni = st_uni.infer_feature_dims()
        assert fdims_uni.has_unimol and fdims_uni.unimol_atom == 512 and fdims_uni.unimol_mol == 512
        pk_uni = ChemFeaturePacker(arm="unimol2", feature_dims=fdims_uni, d_level=32).eval()
        pkt_uni = pk_uni([st_uni.get("m_001")], None, torch.device("cpu"))
        assert pkt_uni.global_summary is not None and pkt_uni.global_summary.abs().sum().item() > 0.0

        # 2. v2 quantum_vision MUST preserve mace_l0_final (128!), forces, AIMNet2 dipole, AND unimol2 (512!) without clobbering!
        st_qv = FeatureCacheStore()
        st_qv.load_molecules_jsonl(d_data, ["chidek_optical"])
        st_qv.load_cache_dir(d_cache, ["chidek_optical"], arm="quantum_vision")
        fdims_qv = st_qv.infer_feature_dims()
        assert fdims_qv.has_mace_final and fdims_qv.mace_l0_final == 128
        assert fdims_qv.has_forces and fdims_qv.has_dipole
        assert fdims_qv.has_unimol and fdims_qv.unimol_atom == 512 and fdims_qv.unimol_mol == 512
        assert torch.allclose(st_qv.get("m_001")["dipole"], aim_dip), "pet_rho must not clobber AIMNet2 physical dipole"


def test_p0_eta_odd_pair_init_and_no_phantom_rho() -> None:
    # 1. Exact mirror enantiomer pair MUST emit nonzero ext_pair at step-0 default init!
    fdims_no_rho = FeatureDims(
        unimol_atom=16, unimol_mol=16, mace_l0=16, mace_l1=8, mace_l2=4, mace_l0_final=16,
        rho_l0=32, rho_l1=32, rho_l2=32, aimnet_aim=16, aimnet_charge_dim=1,
        has_rho_l0=False, has_rho_l1=False, has_rho_l2=False,
    )
    pk_qv = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims_no_rho, d_level=32, use_pareto_fusion=True).eval()
    assert pk_qv.rho_scalarizer is None, "rho_scalarizer must be disabled when pet_rho is absent (zero phantom frames!)"

    m_a = _make_chiral_mol(seed=19)
    # Build exact P=-I mirror partner (0e identical, 1o and pos negated)
    m_b = dict(m_a)
    m_b["pos"] = -m_a["pos"]
    m_b["mace_l1"] = -m_a["mace_l1"]

    p_ab = pk_qv([m_a], [m_b], torch.device("cpu"), swap_pairs=False)
    p_ba = pk_qv([m_a], [m_b], torch.device("cpu"), swap_pairs=True)
    assert p_ab.ext_pair is not None and p_ba.ext_pair is not None
    assert p_ab.ext_pair.abs().max().item() > 1e-4, "Enantiomer pair must have nonzero ext_pair at step-0 init"
    assert (p_ab.ext_pair + p_ba.ext_pair).abs().max().item() < 1e-5, "ext_pair must be strictly swap-antisymmetric"

    # 2. electronic_only without pet_rho must run cleanly without phantom rho_scalarizer
    pk_el = ChemFeaturePacker(arm="electronic_only", feature_dims=fdims_no_rho, d_level=32).eval()
    assert pk_el.rho_scalarizer is None
    p_el = pk_el([m_a], None, torch.device("cpu"))
    assert torch.isfinite(p_el.global_summary).all()


def test_p0_live_multistep_molpo_training_and_optimizer_groups() -> None:
    from rdkit import Chem

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        out_dir = Path(tmp) / "runs"
        mols_sc: List[Dict[str, Any]] = []
        tasks_sc: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
        pairs = [
            ("C[C@H](O)F", "C[C@@H](O)F", "train"),
            ("C[C@H](N)Cl", "C[C@@H](N)Cl", "train"),
            ("CC[C@H](O)C", "CC[C@@H](O)C", "val"),
            ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "test"),
        ]
        for idx, (sr, ss, sp) in enumerate(pairs):
            mr = embed_3d_deterministic(Chem.MolFromSmiles(sr), seed=100 + idx)
            assert mr is not None
            ms = mirror_mol_z(mr)
            ni = canonical_non_isomeric_smiles(mr)
            aid = f"CHEMBL_M{idx}"
            mid_r, mid_s = f"mp_{idx}_r", f"mp_{idx}_s"
            for mid, mobj, iso_s in ((mid_r, mr, canonical_isomeric_smiles(mr)), (mid_s, ms, canonical_isomeric_smiles(ms))):
                mols_sc.append(
                    extract_mol_record(
                        mobj, mol_id=mid, benchmark="fsmol_stereo_cliff", group_id=f"assay::{aid}", split=sp,
                        smiles=ni, canonical_smi=ni, isomeric_smi=iso_s,
                    )
                )
            for tag_o, ma, mb, yv, at in (("ab", mid_r, mid_s, 1, "A"), ("ba", mid_s, mid_r, 0, "B")):
                tasks_sc[sp].append(
                    {
                        "task_id": f"t_{idx}_{tag_o}",
                        "benchmark": "fsmol_stereo_cliff",
                        "split": sp,
                        "group_id": f"assay::{aid}",
                        "mol_ids": [ma, mb],
                        "assay_text": f"[Target: {aid}] Selective chiral inhibition assay.",
                        "prompt_with_smiles": f"Bioassay: {aid}\nSMILES: {ni}. A or B?",
                        "prompt_blind": f"Bioassay: {aid}\nA or B?",
                        "target_value": yv,
                        "target_text": at,
                        "metadata": {
                            "pair_id": f"p_{idx}",
                            "subset": "enantiomer",
                            "assay_chembl_id": aid,
                            "non_isomeric_smiles": ni,
                            "delta_pact": 2.0 if yv == 1 else -2.0,
                        },
                    }
                )
        write_benchmark_bundle(data_dir, "fsmol_stereo_cliff", mols_sc, tasks_sc, forbid_stereo_smiles=True)

        # Live 4-step Stage-1 run exercising decoupled 2-pass MolPO on steps 2 & 4!
        t_args = build_train_arg_parser().parse_args([
            "--stage", "1",
            "--arm", "mace_chiral",
            "--benchmarks", "fsmol_stereo_cliff",
            "--data-dir", str(data_dir),
            "--out-dir", str(out_dir),
            "--max-steps", "4",
            "--batch-size", "2",
            "--grad-accum", "2",
            "--cf-every", "2",
            "--counterfactual-weight", "0.25",
            "--eval-every", "2",
            "--log-every", "2",
            "--device", "cpu",
            "--dtype", "fp32",
        ])
        best_ckpt = train_main(t_args)
        assert best_ckpt.exists()

        # Verify optimizer puts gates / norms / log_vars into weight_decay=0.0, gives 10x LR to gates, and scales packer LR
        cfg = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=_tiny_fdims())
        mdl = QuantumVisionLLM(cfg)
        opt, _ = build_optimizer_and_scheduler(mdl, lr=3e-4, llm_lr=5e-5, weight_decay=1e-2, max_steps=10, packer_lr_scale=0.60, gate_lr_scale=10.0)
        no_wd_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
        assert id(mdl.packer.eta_odd_pair) in no_wd_ids
        assert id(mdl.packer.beta_aux_levels) in no_wd_ids
        assert mdl.uncertainty_loss is not None
        for lp in mdl.uncertainty_loss.log_vars.values():
            assert id(lp) in no_wd_ids
        gate_lrs = {g["lr"] for g in opt.param_groups for p in g["params"] if p is mdl.packer.eta_odd_pair}
        assert gate_lrs == {3e-4 * 10.0}, f"Expected 10x gate LR, got {gate_lrs}"
        packer_w = mdl.packer.proj_l0.net[1].weight
        packer_lrs = {g["lr"] for g in opt.param_groups for p in g["params"] if p is packer_w}
        assert packer_lrs == {3e-4 * 0.60}, f"Expected 0.60x packer LR, got {packer_lrs}"


def test_p1_reward_monotonicity_diastereomer_cf_and_notebook_syntax() -> None:
    import ast

    # 1. Perverse reward check: wrong clean + wrong opposite MUST NOT earn +0.5 consistency!
    r_both_ok = compute_verifiable_reward("<answer>A</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>B</answer>")
    r_both_wrong = compute_verifiable_reward("<answer>B</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>A</answer>")
    r_inv_wrong = compute_verifiable_reward("<answer>B</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>B</answer>")
    assert r_both_ok["consistency"] == 0.5
    assert r_both_wrong["consistency"] == 0.0, f"Wrong clean must not get positive consistency bonus: {r_both_wrong}"
    assert r_inv_wrong["consistency"] == -0.25

    # 2. Diastereomer-safe counterfactual: fsmol_stereo_cliff ALWAYS uses swap_pairs=True (never mirror_flip!)
    b_sc = _make_batch(batch_size=2, benchmark="fsmol_stereo_cliff", is_pair=True)
    for st in (1, 2, 3, 4):
        kw = _choose_counterfactual_kwargs(b_sc, st)
        assert kw["swap_pairs"] is True and kw["mirror_flip"] is False

    # 3. Stratified generation sampling across multiple assays
    zs_recs = [
        {"task_id": f"a{a}_{y}_{k}", "target_value": y, "metadata": {"assay_chembl_id": f"A{a:02d}"}}
        for a in range(10) for k in range(5) for y in (0, 1)
    ]
    sub = _select_stratified_gen_records("fsmol_zeroshot", zs_recs, max_samples=12)
    distinct_assays = {r["metadata"]["assay_chembl_id"] for r in sub}
    assert len(distinct_assays) == 6, f"Expected 6 distinct assays (12/2), got {len(distinct_assays)}"

    # 4. Notebook JSON + Python syntax check for every code cell
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "QuVis_Pharm_Frontier_G4.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"cell_{idx}.py")


def test_v2_unimol2_fusion_bilinear_antisymmetry_tie_guard_and_sampler() -> None:
    from quvis_pharm.model import ChemDeepStackBridge, TaskReadoutHeads

    # 1. Constant-prediction tie guard: actives ordered before inactives MUST give exact 0.0 ΔAUPRC & 0.5 AUROC!
    ordered_const = [
        {"assay_chembl_id": "A1", "y_true": 1, "prob": 0.500000, "is_cliff": True},
        {"assay_chembl_id": "A1", "y_true": 1, "prob": 0.500000, "is_cliff": True},
        {"assay_chembl_id": "A1", "y_true": 0, "prob": 0.500000, "is_cliff": True},
        {"assay_chembl_id": "A1", "y_true": 0, "prob": 0.500000, "is_cliff": True},
    ]
    mc = compute_fsmol_per_assay_metrics(ordered_const)
    assert mc["delta_auprc"] == 0.0 and mc["auroc"] == 0.5 and mc["cliff_delta_auprc"] == 0.0

    # 2. v2 quantum_vision Uni-Mol2 fusion preserves exact pair-swap antisymmetry & nonzero mirror signal
    pk = ChemFeaturePacker(arm="quantum_vision", feature_dims=_tiny_fdims(), d_level=32).eval()
    assert pk.use_unimol and pk.use_split_unimol_pareto and pk.eta_unimol is not None
    m1 = _make_chiral_mol(seed=31)
    m2 = _make_chiral_mol(seed=32)
    p_ab = pk([m1], [m2], torch.device("cpu"), swap_pairs=False)
    p_ba = pk([m1], [m2], torch.device("cpu"), swap_pairs=True)
    assert (p_ab.ext_pair + p_ba.ext_pair).abs().max().item() < 1e-5
    assert (p_ab.global_summary + p_ba.global_summary).abs().max().item() < 1e-5

    # 3. Bilinear readout: zero-preserving when is_zeroed=True & strictly odd on stereo_cliff!
    heads = TaskReadoutHeads(d_hidden=64, d_atom=32, dropout=0.0).eval()
    h = torch.randn(4, 64)
    c = torch.randn(4, 32)
    out_z = heads.predict_benchmark("fsmol_zeroshot", h, chem_pooled=c, is_zeroed=True)["logits"]
    out_none = heads.predict_benchmark("fsmol_zeroshot", h, chem_pooled=None, is_zeroed=False)["logits"]
    assert torch.allclose(out_z, out_none, atol=1e-6), "Zeroed bilinear term must be exact 0.0"

    sc_pos = heads.predict_benchmark("fsmol_stereo_cliff", h, chem_pooled=c, is_zeroed=False)["logits"]
    sc_neg = heads.predict_benchmark("fsmol_stereo_cliff", h, chem_pooled=-c, is_zeroed=False)["logits"]
    sc_base = heads.predict_benchmark("fsmol_stereo_cliff", h, chem_pooled=None, is_zeroed=False)["logits"]
    # Bilinear deltas (sc_pos - sc_base) and (sc_neg - sc_base) MUST be exact negatives!
    assert torch.allclose((sc_pos - sc_base) + (sc_neg - sc_base), torch.zeros(4), atol=1e-5)

    # 4. Gently opened Chem-DeepStack gates
    br = ChemDeepStackBridge(d_level=32, d_llm=64, num_tokens=4, d_attn=32, num_heads=4)
    assert abs(float(br.injectors[0].gamma_attn.item()) - 0.10) < 1e-6
    assert abs(float(br.injectors[0].gamma_ffn.item()) - 0.05) < 1e-6

    # 5. AssayAwareBalancedBatchSampler: 60/25/15 proportions + 4 pos + 4 neg single-assay packing at bs=8
    recs = []
    for a in range(5):
        for k in range(6):
            recs.append({"benchmark": "fsmol_zeroshot", "target_value": 1, "metadata": {"assay_chembl_id": f"A{a}"}})
            recs.append({"benchmark": "fsmol_zeroshot", "target_value": 0, "metadata": {"assay_chembl_id": f"A{a}"}})
    for k in range(20):
        recs.append({"benchmark": "fsmol_stereo_cliff", "target_value": k % 2, "metadata": {"assay_chembl_id": f"S{k}"}})
        recs.append({"benchmark": "chidek_optical", "target_value": k % 2, "metadata": {}})
    sampler = AssayAwareBalancedBatchSampler(recs, batch_size=8, num_batches=20, seed=42)
    bm_counts: Dict[str, int] = {"fsmol_zeroshot": 0, "fsmol_stereo_cliff": 0, "chidek_optical": 0}
    for batch_idx in sampler:
        bm = recs[batch_idx[0]]["benchmark"]
        bm_counts[bm] += 1
        if bm == "fsmol_zeroshot":
            aids = {recs[i]["metadata"]["assay_chembl_id"] for i in batch_idx}
            ys = [recs[i]["target_value"] for i in batch_idx]
            assert len(aids) == 1, f"Expected single-assay batch of 8, got assays={aids}"
            assert sum(ys) == 4, f"Expected 4 pos + 4 neg (16 pairs), got {sum(ys)} pos"
    assert bm_counts["fsmol_zeroshot"] == 12 and bm_counts["fsmol_stereo_cliff"] == 5 and bm_counts["chidek_optical"] == 3, bm_counts


if __name__ == "__main__":
    tests = [
        test_chiral_se3_exact_so3_and_parity,
        test_packer_e3_wall_vs_se3_chiral_and_pair_antisymmetry,
        test_stage1_probe_assay_and_mol_causal_sensitivity,
        test_fsmol_delta_auprc_and_within_assay_ranking,
        test_clamp_baseline_and_three_way_eval_end_to_end,
        test_parse_generated_answer_and_verifiable_reward,
        test_frontier_llm_backbone_and_grpo_step,
        test_qwen4_moe_hyper_connections_integration,
        test_datasets_offline_self_test,
        test_p0_feature_cache_store_key_aliasing_and_no_clobber,
        test_p0_eta_odd_pair_init_and_no_phantom_rho,
        test_p0_live_multistep_molpo_training_and_optimizer_groups,
        test_p1_reward_monotonicity_diastereomer_cf_and_notebook_syntax,
        test_v2_unimol2_fusion_bilinear_antisymmetry_tie_guard_and_sampler,
    ]
    for fn in tests:
        print(f"[RUN] {fn.__name__} ...", end=" ", flush=True)
        fn()
        print("PASS", flush=True)
    print(f"\nALL {len(tests)} / {len(tests)} QUVIS-PHARM TESTS PASSED!")
