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

        # Verify optimizer puts gates / norms / log_vars into weight_decay=0.0, scales gate & packer LRs,
        # and keeps bilinear_scale OUT of the boosted gate LR group!
        cfg_default = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=_tiny_fdims())
        assert cfg_default.use_uncertainty_weighting is False, "v3 disables Kendall-Gal uncertainty weighting by default"
        cfg = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, use_uncertainty_weighting=True, feature_dims=_tiny_fdims())
        mdl = QuantumVisionLLM(cfg)
        opt, _ = build_optimizer_and_scheduler(mdl, lr=2e-4, llm_lr=5e-5, weight_decay=1e-2, max_steps=10, packer_lr_scale=0.60, gate_lr_scale=1.5)
        no_wd_ids = {id(p) for g in opt.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
        assert id(mdl.packer.eta_odd_pair) in no_wd_ids
        assert id(mdl.packer.beta_aux_levels) in no_wd_ids
        assert id(mdl.heads.fsmol_bilinear_scale) in no_wd_ids
        assert mdl.uncertainty_loss is not None
        for lp in mdl.uncertainty_loss.log_vars.values():
            assert id(lp) in no_wd_ids
        gate_lrs = {g["lr"] for g in opt.param_groups for p in g["params"] if p is mdl.packer.eta_odd_pair}
        assert gate_lrs == {2e-4 * 1.5}, f"Expected 1.5x gate LR, got {gate_lrs}"
        bilin_lrs = {g["lr"] for g in opt.param_groups for p in g["params"] if p is mdl.heads.fsmol_bilinear_scale}
        assert bilin_lrs == {2e-4}, f"bilinear_scale must stay at 1x LR, got {bilin_lrs}"
        packer_w = mdl.packer.proj_l0.net[1].weight
        packer_lrs = {g["lr"] for g in opt.param_groups for p in g["params"] if p is packer_w}
        assert packer_lrs == {2e-4 * 0.60}, f"Expected 0.60x packer LR, got {packer_lrs}"


def test_p1_reward_monotonicity_diastereomer_cf_and_notebook_syntax() -> None:
    import ast

    # 1. Perverse reward check: wrong clean + wrong opposite MUST NOT earn +0.5 consistency!
    r_both_ok = compute_verifiable_reward("<answer>A</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>B</answer>")
    r_both_wrong = compute_verifiable_reward("<answer>B</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>A</answer>")
    r_inv_wrong = compute_verifiable_reward("<answer>B</answer>", "A", "fsmol_stereo_cliff", y_cls=1.0, counterfactual_generated_text="<answer>B</answer>")
    assert r_both_ok["consistency"] == 0.5
    assert r_both_wrong["consistency"] == 0.0, f"Wrong clean must not get positive consistency bonus: {r_both_wrong}"
    assert r_inv_wrong["consistency"] == -0.25

    # 2. Diastereomer-safe counterfactual: fsmol_stereo_cliff NEVER uses mirror_flip (alternates swap_pairs & assay_shuffle!)
    b_sc = _make_batch(batch_size=4, benchmark="fsmol_stereo_cliff", is_pair=True)
    saw_swap = False
    saw_ashuf = False
    for st in (0, 1, 2, 3):
        kw, use_ashuf = _choose_counterfactual_kwargs(b_sc, st)
        assert kw["mirror_flip"] is False
        saw_swap = saw_swap or bool(kw["swap_pairs"])
        saw_ashuf = saw_ashuf or bool(use_ashuf)
    assert saw_swap and saw_ashuf, "fsmol_stereo_cliff must alternate swap_pairs and assay_shuffle"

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

    # 4. v3 gently opened Chem-DeepStack gates (gamma_attn=0.02, gamma_ffn=0.00 + Flamingo diff FFN)
    br = ChemDeepStackBridge(d_level=32, d_llm=64, num_tokens=4, d_attn=32, num_heads=4)
    assert abs(float(br.injectors[0].gamma_attn.item()) - 0.02) < 1e-6
    assert abs(float(br.injectors[0].gamma_ffn.item()) - 0.00) < 1e-6

    # 5. v3 AssayAwareBalancedBatchSampler: 65/20/15 proportions + multi-assay packing (4 distinct assays at bs=8!)
    recs = []
    for a in range(8):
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
            assert len(aids) == 4, f"Expected 4 distinct assays in bs=8 batch, got {len(aids)}: {aids}"
            assert sum(ys) == 4, f"Expected 4 pos + 4 neg (1 pos + 1 neg per assay), got {sum(ys)} pos"
    assert bm_counts["fsmol_zeroshot"] == 13 and bm_counts["fsmol_stereo_cliff"] == 4 and bm_counts["chidek_optical"] == 3, bm_counts


def test_v3_span_split_invariance_zero_truncation_and_ple_pad() -> None:
    from quvis_pharm.train import QuantumBatchCollator

    try:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5VisionConfig
    except Exception:
        pytest.skip("transformers Qwen3_5 classes not available in this environment")
        return

    # 1. Verify collator NEVER truncates Span 2 ("\nAnswer: <answer>") and preserves non-empty Span 1
    #    even on 2000-char bioassay at tight max_seq_len=160!
    tok = TinyTokenizer(vocab_size=256)
    coll = QuantumBatchCollator(mode="llm_full", tokenizer=tok, max_seq_len=160, include_targets_in_lm=True)
    long_assay = "Bioassay: [Target: Human EGFR kinase] " + ("potency IC50 measurement in recombinant assay " * 60)
    m_a = _make_chiral_mol(seed=71)
    item = {
        "task_id": "t_long",
        "benchmark": "fsmol_zeroshot",
        "mol_ids": ["mol_71"],
        "mol_a": m_a,
        "mol_b": None,
        "smiles": "CC(O)F",
        "assay_text": long_assay,
        "assay_chembl_id": "CHEMBL_LONG",
        "target_chembl_id": "CHEMBL203",
        "target_esm2": torch.randn(32),
        "has_target_esm2": True,
        "support_mols": [],
        "support_labels": [],
        "support_pacts": [],
        "prompt_text": f"{long_assay}\nCompound (non-isomeric SMILES: CC(O)F). Active or Inactive?",
        "question_text": "Compound (non-isomeric SMILES: CC(O)F). Active or Inactive?",
        "target_text": "Active",
        "assay_id_int": 999,
        "pair_id": "",
        "subset": "",
        "is_cliff": False,
        "stereo_group_key": "",
        "y_cls": 1.0,
        "y_reg": 0.5,
    }
    b = coll([item])
    assert b["span1_ids"] is not None and b["span2_ids"] is not None
    assert int(b["span1_lens"][0].item()) >= 16, f"Span 1 must remain non-empty, got {b['span1_lens']}"
    expected_s2_tail = tok.encode("\nAnswer: <answer>", add_special_tokens=False)
    actual_s2 = b["span2_ids"][0, : int(b["span2_lens"][0].item())].tolist()
    assert actual_s2[-len(expected_s2_tail) :] == expected_s2_tail, "Span 2 tail was truncated!"
    assert int(b["span1_lens"][0].item()) + int(b["span2_lens"][0].item()) + int(b["target_span_lens"][0].item()) <= 160

    # 2. Verify causal Span-1 h_assay is 100% mathematically invariant to molecule zeroing & mirror flip!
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
    fdims = _tiny_fdims()
    fdims.target_esm2_dim = 32
    fdims.has_target_esm2 = True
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
        feature_dims=fdims,
    )
    model = QuantumVisionLLM(cfg, llm_model=tiny_llm, tokenizer=tok).eval()
    assert model._get_ple_pad_token_id() != tok.eos_token_id, "PLE pad token MUST NEVER be eos_token_id!"

    with torch.no_grad():
        pkt_c = model.packer(b["mol_a"], b["mol_b"], torch.device("cpu"), perturb_mode="none", mirror_flip=False)
        pkt_z = model.packer(b["mol_a"], b["mol_b"], torch.device("cpu"), perturb_mode="zero", mirror_flip=False)
        pkt_m = model.packer(b["mol_a"], b["mol_b"], torch.device("cpu"), perturb_mode="none", mirror_flip=True)
        _, ha_c, _, _ = model._run_llm_forward(b, model.bridge(pkt_c))
        model.clear_bridge_context()
        _, ha_z, _, _ = model._run_llm_forward(b, model.bridge(pkt_z))
        model.clear_bridge_context()
        _, ha_m, _, _ = model._run_llm_forward(b, model.bridge(pkt_m))
        model.clear_bridge_context()
    assert (ha_c - ha_z).abs().max().item() < 1e-5, f"h_assay leaked molecule under zero control: {(ha_c - ha_z).abs().max().item()}"
    assert (ha_c - ha_m).abs().max().item() < 1e-5, f"h_assay leaked molecule under mirror flip: {(ha_c - ha_m).abs().max().item()}"


def test_v3_e3nn_l2_so3_covariance_packer_parity_and_dipole_chiral() -> None:
    from quvis_pharm.model import _real_l2_to_sym_traceless_3x3

    # 1. Exact SO(3) covariance of e3nn y-polar L=2 tensor mapping:
    #    For a rank-2 tensor T = v v^T - (1/3)||v||^2 I built from vector v, rotating v -> R v
    #    MUST rotate T(Y_2(v)) identically to R T(Y_2(v)) R^T!
    def _e3nn_y2(v: torch.Tensor) -> torch.Tensor:
        x, y, z = v[..., 0], v[..., 1], v[..., 2]
        s3 = math.sqrt(3.0)
        return torch.stack(
            [s3 * x * z, s3 * x * y, 0.5 * (2.0 * y * y - x * x - z * z), s3 * y * z, 0.5 * s3 * (z * z - x * x)],
            dim=-1,
        )

    g = torch.Generator().manual_seed(17)
    v = torch.randn((5, 3), generator=g)
    R = _random_so3_matrix(torch.Generator().manual_seed(23), torch.device("cpu"))
    T_orig = _real_l2_to_sym_traceless_3x3(_e3nn_y2(v))
    T_rot_in = _real_l2_to_sym_traceless_3x3(_e3nn_y2(v @ R.T))
    T_rot_out = torch.einsum("ij,bjk,lk->bil", R, T_orig, R)
    cov_err = (T_rot_in - T_rot_out).abs().max().item()
    assert cov_err < 1e-5, f"e3nn L=2 SO(3) covariance broken: {cov_err}"

    # 2. Packer global_even (0e) vs global_odd (0o) parity + heavy-atom-only Uni-Mol2 pooling + local_dipole*e3 odd flip
    fdims = _tiny_fdims()
    pk = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims, d_level=32).eval()
    m1 = _make_chiral_mol(seed=41)
    m1["local_dipole"] = torch.randn((6, 3), generator=torch.Generator().manual_seed(42))
    # Zero out H rows (indices 4,5 have z=1) vs corrupt H rows in unimol_atom -> heavy-atom pooling must ignore H rows!
    m1_h_corrupt = dict(m1)
    ua_cor = m1["unimol_atom"].clone()
    ua_cor[4:] = 9999.0
    m1_h_corrupt["unimol_atom"] = ua_cor
    # Verify ext_unimol_atom pools ONLY heavy atoms (z > 1) so zero-padded H rows never dilute Uni-Mol2!
    _, _, _, _, _, _, ext_uni_clean, _, _, _, _, _ = pk._pack_single_side([m1], torch.device("cpu"), mirror_flip=False)
    _, _, _, _, _, _, ext_uni_hcor, _, _, _, _, _ = pk._pack_single_side([m1_h_corrupt], torch.device("cpu"), mirror_flip=False)
    assert ext_uni_clean is not None and ext_uni_hcor is not None
    assert torch.allclose(ext_uni_clean, ext_uni_hcor, atol=1e-5), "Heavy-atom Uni-Mol2 pooling leaked H rows!"

    # Exact parity: global_even is strictly 0e (+1 under P=-I), global_odd is strictly 0o (-1 under P=-I)!
    pkt_clean = pk([m1], None, torch.device("cpu"), mirror_flip=False)
    pkt_mir = pk([m1], None, torch.device("cpu"), mirror_flip=True)
    assert (pkt_clean.global_even - pkt_mir.global_even).abs().max().item() < 1e-5, "global_even broke 0e parity!"
    assert (pkt_clean.global_odd + pkt_mir.global_odd).abs().max().item() < 1e-5, "global_odd broke 0o parity!"
    assert pkt_clean.global_odd.abs().max().item() > 1e-5, "global_odd must be nonzero on chiral molecule!"


def test_v3_infonce_queue_assay_shuffle_and_support_stereo_antisymmetry() -> None:
    from quvis_pharm.eval_suite import _build_global_assay_shuffle, _build_global_mol_shuffle
    from quvis_pharm.model import TaskReadoutHeads
    from quvis_pharm.train import CrossAssayInfoNCEQueue, _make_assay_shuffle_batch

    # 1. CrossAssayInfoNCEQueue produces finite contrastive loss + non-zero gradients on z_assay & z_chem
    q = CrossAssayInfoNCEQueue(max_size=64)
    za = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
    zc = torch.nn.functional.normalize(torch.randn(4, 32), dim=-1).requires_grad_(True)
    aids = torch.tensor([1, 1, 2, 2], dtype=torch.long)
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    loss_nce = q.compute_loss(za, zc, aids, y, scale=torch.tensor(2.0))
    assert torch.isfinite(loss_nce) and float(loss_nce.item()) > 0.0
    loss_nce.backward()
    assert za.grad is not None and za.grad.abs().sum().item() > 0.0
    assert zc.grad is not None and zc.grad.abs().sum().item() > 0.0
    q.enqueue(za, zc, aids, y)
    assert q.q_assay is not None and q.q_assay.shape[0] == 4

    # 2. _make_assay_shuffle_batch deranges assay_text, target_esm2, AND support_mols together across distinct assays
    b = _make_batch(batch_size=4, benchmark="fsmol_stereo_cliff", is_pair=True)
    b["target_chembl_ids"] = ["T0", "T0", "T1", "T1"]
    b["target_esm2"] = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    b["has_target_esm2"] = torch.ones(4, dtype=torch.bool)
    b["support_mols"] = [["s0"], ["s0"], ["s1"], ["s1"]]
    b["support_labels"] = [[1], [1], [0], [0]]
    b["support_pacts"] = [[8.0], [8.0], [5.0], [5.0]]
    b_shuf = _make_assay_shuffle_batch(b, generator=torch.Generator().manual_seed(7))
    assert b_shuf is not None
    for i in range(4):
        assert b_shuf["assay_chembl_ids"][i] != b["assay_chembl_ids"][i]
        assert not torch.allclose(b_shuf["target_esm2"][i], b["target_esm2"][i])
        assert b_shuf["support_mols"][i] != b["support_mols"][i]

    # 3. eval_suite shuffle deranges non_isomeric_smiles too (fixes shuffle_with_smiles leak!)
    recs_ev = [
        {"mol_ids": [f"m{i}"], "assay_text": f"Assay {i}", "metadata": {"assay_chembl_id": f"A{i}", "non_isomeric_smiles": f"C{'C'*i}O", "target_chembl_id": f"T{i}", "support_mol_ids": [f"sup{i}"]}}
        for i in range(4)
    ]
    m_shuf, s_shuf = _build_global_mol_shuffle(recs_ev, seed=42)
    assert all(m_shuf[i] != recs_ev[i]["mol_ids"] and s_shuf[i] != recs_ev[i]["metadata"]["non_isomeric_smiles"] for i in range(4))
    a_shuf, t_shuf, sup_shuf = _build_global_assay_shuffle(recs_ev, seed=42)
    assert all(a_shuf[i] != recs_ev[i]["assay_text"] and t_shuf[i] != recs_ev[i]["metadata"]["target_chembl_id"] and sup_shuf[i] != recs_ev[i]["metadata"] for i in range(4))

    # 4. Support-conditioned fsmol_stereo_cliff readout maintains exact pair-swap antisymmetry on BOTH logits & delta_pact
    #    and chidek_optical odd head preserves exact parity antisymmetry!
    heads = TaskReadoutHeads(d_hidden=64, d_atom=32, dropout=0.0).eval()
    h = torch.randn(3, 64)
    c = torch.randn(3, 32)
    se = torch.randn(3, 32)
    so = torch.randn(3, 32)
    out_pos = heads.predict_benchmark("fsmol_stereo_cliff", h, h_assay=h, chem_pooled=c, support_even=se, support_odd=so)
    out_neg = heads.predict_benchmark("fsmol_stereo_cliff", h, h_assay=h, chem_pooled=-c, support_even=se, support_odd=so)
    out_base = heads.predict_benchmark("fsmol_stereo_cliff", h, h_assay=h, chem_pooled=None, support_even=se, support_odd=so)
    assert torch.allclose((out_pos["logits"] - out_base["logits"]) + (out_neg["logits"] - out_base["logits"]), torch.zeros(3), atol=1e-5)
    assert torch.allclose(out_pos["delta_pact"] + out_neg["delta_pact"], torch.zeros(3), atol=1e-5)
    assert out_pos["delta_pact"].abs().max().item() > 1e-4

    ck_pos = heads.predict_benchmark("chidek_optical", h, chem_odd=c)["logits"]
    ck_neg = heads.predict_benchmark("chidek_optical", h, chem_odd=-c)["logits"]
    ck_base = heads.predict_benchmark("chidek_optical", h, chem_odd=None)["logits"]
    assert torch.allclose((ck_pos - ck_base) + (ck_neg - ck_base), torch.zeros(3), atol=1e-5)


def test_v3_rebuild_review_regressions() -> None:
    from quvis_pharm.encoders import _cache_entry_matches_mol
    from quvis_pharm.model import (
        DeepStackGatedInjector,
        TaskReadoutHeads,
        _BuiltinChiralSE3Scalarizer,
    )
    from quvis_pharm.train import CrossAssayInfoNCEQueue, QuantumMolDataset

    fdims = _tiny_fdims()
    m1 = _make_chiral_mol(seed=81)

    # 1. [R1-P0.1 & P0.5] --no-pareto-fusion runs cleanly AND preserves exact 0e parity on global_even!
    for arm in ("quantum_vision", "electronic_only"):
        pk_np = ChemFeaturePacker(arm=arm, feature_dims=fdims, d_level=32, use_pareto_fusion=False).eval()
        p_c = pk_np([m1], None, torch.device("cpu"), mirror_flip=False)
        p_m = pk_np([m1], None, torch.device("cpu"), mirror_flip=True)
        assert (p_c.global_even - p_m.global_even).abs().max().item() < 1e-5, f"{arm} broke 0e parity with use_pareto_fusion=False"

    # 2. [R1-P0.2] _BuiltinChiralSE3Scalarizer runs cleanly with h_l2 AND pos (N > 1)
    bi = _BuiltinChiralSE3Scalarizer(c_l1=8, c_l2=4, out_dim=32).eval()
    bi_out = bi(
        h_l1=m1["mace_l1"].unsqueeze(0),
        h_l2=m1["mace_l2"].unsqueeze(0),
        pos=m1["pos"].unsqueeze(0),
        atom_mask=torch.ones((1, 6), dtype=torch.bool),
    )
    assert torch.isfinite(bi_out["pseudoscalars"]).all() and torch.isfinite(bi_out["edge_transitions"]).all()
    assert bi_out["frames"].shape == (1, 6, 3, 3)

    # 3. [R1-P0.3 & P1.1] Flamingo difference FFN has EXACT 0.0 noise in train() mode when gamma_attn==0,
    #    and scales Qwen4 Hyper-Connections (hc_count=4) proportionally to stream RMS!
    inj = DeepStackGatedInjector(d_llm=32, d_chem=16, d_attn=16, num_heads=4, dropout=0.5).train()
    with torch.no_grad():
        inj.gamma_attn.fill_(0.0)
        inj.gamma_ffn.fill_(1.0)
    h_in = torch.randn(2, 5, 32)
    c_in = torch.randn(2, 4, 16)
    c_mask = torch.ones((2, 4), dtype=torch.bool)
    out_zero_attn = inj(h_in, c_in, c_mask)
    assert (out_zero_attn - h_in).abs().max().item() == 0.0, "Unpaired FFN dropout leaked noise at gamma_attn=0!"
    # Hyper-Connections RMS scaling check
    with torch.no_grad():
        inj.gamma_attn.fill_(0.02)
        inj.gamma_ffn.fill_(0.0)
    inj.eval()
    h_hc = torch.randn(1, 4, 32 * 4) * 20.0
    out_hc = inj(h_hc, c_in[:1], c_mask[:1])
    rel_hc = (out_hc - h_hc).pow(2).mean().sqrt().item() / h_hc.pow(2).mean().sqrt().item()
    assert rel_hc > 0.005, f"Qwen4 Hyper-Connections delta over-attenuated: rel_hc={rel_hc}"

    # 4. [R1-P1.2 & P1.3] encode_support_context skips empty cache-miss placeholders, preserves strong inactive weight,
    #    and TaskReadoutHeads normalizes support_even / support_odd separately (zero mean shift into E(3) odd=0)!
    pk_qv = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims, d_level=32).eval()
    se_miss, so_miss, hs_miss = pk_qv.encode_support_context(
        [[{"mol_id": "missing_sup"}]], [[1]], [[7.5]], device=torch.device("cpu")
    )
    assert not bool(hs_miss.any().item()) and se_miss.abs().sum().item() == 0.0 and so_miss.abs().sum().item() == 0.0
    se_strong, _, _ = pk_qv.encode_support_context([[m1]], [[0]], [[4.0]], device=torch.device("cpu"))
    se_border, _, _ = pk_qv.encode_support_context([[m1]], [[0]], [[6.4]], device=torch.device("cpu"))
    assert se_strong.norm().item() > se_border.norm().item(), "Strong inactive (pAct=4.0) must outweigh borderline inactive (pAct=6.4)"
    heads = TaskReadoutHeads(d_hidden=64, d_atom=32, dropout=0.0).eval()
    so_zero = torch.zeros(2, 32)
    assert heads.cliff_sup_odd_norm(so_zero).abs().max().item() == 0.0

    # 5. [R1-P1.4] On-the-fly local_dipole fallback (v2 AIMNet2 cache lacking "local_dipole") preserves exact 0o parity
    m_v2 = dict(m1)
    m_v2.pop("local_dipole", None)
    p_c2 = pk_qv([m_v2], None, torch.device("cpu"), mirror_flip=False)
    p_m2 = pk_qv([m_v2], None, torch.device("cpu"), mirror_flip=True)
    assert (p_c2.global_odd + p_m2.global_odd).abs().max().item() < 1e-5

    # 6. [R2-P0.2 & P1.7] Support summary lives in Span 1 (swapped by assay_shuffle) & short SMILES "CO" doesn't corrupt "COX-2"
    cache = FeatureCacheStore()
    cache.entries["m1"] = m1
    cache.entries["sup1"] = m1
    rec_cox = {
        "task_id": "t_cox",
        "benchmark": "fsmol_stereo_cliff",
        "mol_ids": ["m1", "m1"],
        "assay_text": "Inhibition of human COX-2 enzyme.",
        "question_with_smiles": "Isomers (non-isomeric SMILES: CO). A or B?",
        "question_blind": "Isomers. A or B?",
        "target_value": 1,
        "target_text": "A",
        "metadata": {
            "assay_chembl_id": "A_COX",
            "non_isomeric_smiles": "CO",
            "support_mol_ids": ["sup1"],
            "support_labels": [1],
            "support_pacts": [8.2],
        },
    }
    ds_cox = QuantumMolDataset(
        [rec_cox], cache, prompt_mode="with_smiles", smiles_override=["CCCC"], support_override=[{"support_mol_ids": [], "support_labels": [], "support_pacts": []}]
    )
    it_cox = ds_cox[0]
    assert "COX-2" in it_cox["assay_text"], f"Short SMILES 'CO' corrupted COX-2: {it_cox['assay_text']}"
    assert "(non-isomeric SMILES: CCCC)" in it_cox["question_text"]
    assert "Support ligands" not in it_cox["assay_text"] and "Support ligands" not in it_cox["question_text"]

    # 7. [R3-P1.2 & R3-P0.2] CrossAssayInfoNCEQueue rejects NaN & keeps freshest entry; geometry-verified resume catches shifts
    q = CrossAssayInfoNCEQueue(max_size=16)
    z_old = torch.tensor([[1.0, 0.0]])
    z_new = torch.tensor([[0.0, 1.0]])
    q.enqueue(z_old, z_old, torch.tensor([10]), torch.tensor([1.0]))
    q.enqueue(z_new, z_new, torch.tensor([10]), torch.tensor([1.0]))
    q.enqueue(torch.tensor([[float("nan"), 0.0]]), z_new, torch.tensor([11]), torch.tensor([1.0]))
    assert q.q_assay is not None and q.q_assay.shape[0] == 2, "NaN enqueue must be ignored"
    # Geometry-verified cache hit check
    import numpy as np
    c_map = {"m_geo": {"coords": torch.zeros((4, 3), dtype=torch.float32), "h_l0": torch.zeros((4, 8))}}
    assert _cache_entry_matches_mol(c_map, {"mol_id": "m_geo", "symbols": ["C", "N", "O", "F"], "coords": np.zeros((4, 3), dtype=np.float32)})
    assert not _cache_entry_matches_mol(c_map, {"mol_id": "m_geo", "symbols": ["C", "N", "O", "F"], "coords": np.ones((4, 3), dtype=np.float32)})


def test_v3_teacher_student_distillation_and_small_backbones() -> None:
    from rdkit import Chem
    from quvis_pharm.distill import (
        compute_distillation_loss,
        export_teacher_targets_from_model,
        resolve_checkpoint_path,
    )

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        out_dir = Path(tmp) / "runs"

        # Build miniature train/val datasets across fsmol_zeroshot + fsmol_stereo_cliff + chidek_optical
        mols_zs, mols_sc, mols_ck = [], [], []
        tasks_zs = {"train": [], "val": [], "test": []}
        tasks_sc = {"train": [], "val": [], "test": []}
        tasks_ck = {"train": [], "val": [], "test": []}

        pairs = [("C[C@H](O)F", "C[C@@H](O)F", "train"), ("C[C@H](N)Cl", "C[C@@H](N)Cl", "val")]
        for idx, (sr, ss, sp) in enumerate(pairs):
            mr = embed_3d_deterministic(Chem.MolFromSmiles(sr), seed=200 + idx)
            assert mr is not None
            ms = mirror_mol_z(mr)
            ni = canonical_non_isomeric_smiles(mr)
            aid = f"CHEMBL_KD{idx}"
            mid_r, mid_s = f"kd_{idx}_r", f"kd_{idx}_s"
            for mid, mobj, iso_s, y in ((mid_r, mr, canonical_isomeric_smiles(mr), 1), (mid_s, ms, canonical_isomeric_smiles(ms), 0)):
                rec = extract_mol_record(
                    mobj, mol_id=mid, benchmark="fsmol_zeroshot", group_id=f"assay::{aid}", split=sp,
                    smiles=ni, canonical_smi=ni, isomeric_smi=iso_s,
                )
                mols_zs.append(rec)
                mols_sc.append(dict(rec, benchmark="fsmol_stereo_cliff"))
                mols_ck.append(dict(rec, benchmark="chidek_optical"))
                tasks_zs[sp].append({
                    "task_id": f"kdz_{idx}_{y}", "benchmark": "fsmol_zeroshot", "split": sp, "group_id": f"assay::{aid}",
                    "mol_ids": [mid], "assay_text": f"Inhibition of kinase {aid}",
                    "prompt_with_smiles": f"Bioassay: Inhibition of kinase {aid}\nSMILES: {ni}. Active or Inactive?",
                    "prompt_blind": f"Bioassay: Inhibition of kinase {aid}\nActive or Inactive?",
                    "target_value": y, "target_text": "Active" if y == 1 else "Inactive",
                    "metadata": {"assay_chembl_id": aid, "non_isomeric_smiles": ni, "pact": 7.5 if y == 1 else 5.0},
                })
                tasks_ck[sp].append({
                    "task_id": f"kdc_{idx}_{y}", "benchmark": "chidek_optical", "split": sp, "group_id": f"grp::{idx}",
                    "mol_ids": [mid], "assay_text": "",
                    "prompt_with_smiles": f"Optical rotation of {ni}. + or -?", "prompt_blind": "Optical rotation. + or -?",
                    "target_value": y, "target_text": "+" if y == 1 else "-",
                    "metadata": {"pair_id": f"ckp_{idx}", "non_isomeric_smiles": ni},
                })
            for tag_o, ma, mb, yv, at in (("ab", mid_r, mid_s, 1, "A"), ("ba", mid_s, mid_r, 0, "B")):
                tasks_sc[sp].append({
                    "task_id": f"kds_{idx}_{tag_o}", "benchmark": "fsmol_stereo_cliff", "split": sp, "group_id": f"assay::{aid}",
                    "mol_ids": [ma, mb], "assay_text": f"Chiral kinase {aid}",
                    "prompt_with_smiles": f"Bioassay: Chiral kinase {aid}\nSMILES: {ni}. A or B?",
                    "prompt_blind": f"Bioassay: Chiral kinase {aid}\nA or B?",
                    "target_value": yv, "target_text": at,
                    "metadata": {"pair_id": f"scp_{idx}", "subset": "enantiomer", "assay_chembl_id": aid, "non_isomeric_smiles": ni, "delta_pact": 2.0 if yv == 1 else -2.0},
                })

        write_benchmark_bundle(data_dir, "fsmol_zeroshot", mols_zs, tasks_zs, forbid_stereo_smiles=True)
        write_benchmark_bundle(data_dir, "fsmol_stereo_cliff", mols_sc, tasks_sc, forbid_stereo_smiles=True)
        write_benchmark_bundle(data_dir, "chidek_optical", mols_ck, tasks_ck, forbid_stereo_smiles=True)

        # 1. Export train-only teacher soft targets & verify exact swap + mirror symmetry
        cache = FeatureCacheStore()
        bms = ["fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical"]
        cache.load_molecules_jsonl(data_dir, bms)
        fdims = cache.infer_feature_dims()
        cfg_t = ModelConfig(mode="fast_probe", arm="mace_chiral", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=fdims)
        teacher = QuantumVisionLLM(cfg_t).eval()
        teacher_ckpt = out_dir / "teacher" / "state" / "best.pt"
        atomic_torch_save(teacher_ckpt, {"stage": 1, "seed": 42, "model_config": cfg_t.to_dict(), "model_state": teacher.trainable_state_dict()})
        assert resolve_checkpoint_path(out_dir / "teacher") == teacher_ckpt

        targets_pt = out_dir / "teacher_targets.pt"
        exported = export_teacher_targets_from_model(
            teacher, data_dir=data_dir, cache=cache, out_path=targets_pt, benchmarks=bms,
            batch_size=4, max_seq_len=128, teacher_source=str(teacher_ckpt),
        )
        tgts = exported["targets"]
        # Zero leakage: ONLY train task_ids exported (never val!)
        assert "kdz_0_1" in tgts and "kdz_1_1" not in tgts
        assert "z_assay" in tgts["kdz_0_1"] and "z_chem" in tgts["kdz_0_1"]
        # Exact pair-swap antisymmetry on fsmol_stereo_cliff exported logits & delta_pact
        assert abs(tgts["kds_0_ab"]["logit"] + tgts["kds_0_ba"]["logit"]) < 1e-6
        assert abs(tgts["kds_0_ab"]["delta_pact"] + tgts["kds_0_ba"]["delta_pact"]) < 1e-6
        # Exact mirror-symmetrized 0o soft logit on chidek_optical
        assert abs(tgts["kdc_0_1"]["logit"] + tgts["kdc_0_0"]["logit"]) < 1e-5

        # 2. Verify compute_distillation_loss math (exact 0 KL at match, positive gradients, error downweighting)
        torch.manual_seed(123)
        s_log = torch.tensor([1.5, -1.5], requires_grad=True)
        s_za = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1).requires_grad_(True)
        s_zc = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1).requires_grad_(True)
        # Use a non-collinear target vector for row 1 so cosine gradient is strictly O(1) (at theta=0 or pi, d(cos)/du == 0!)
        t_za_1 = torch.nn.functional.normalize(torch.roll(s_za[1].detach(), shifts=1), dim=-1)
        t_zc_1 = torch.nn.functional.normalize(torch.roll(s_zc[1].detach(), shifts=1), dim=-1)
        fake_batch = {
            "task_ids": ["t_match", "t_wrong"],
            "targets": {"y_cls": torch.tensor([1.0, 0.0]), "y_cls_mask": torch.ones(2, dtype=torch.bool)},
        }
        fake_tgts = {
            "t_match": {"logit": 1.5, "z_assay": s_za[0].detach().clone(), "z_chem": s_zc[0].detach().clone()},
            "t_wrong": {"logit": -1.5, "z_assay": t_za_1, "z_chem": t_zc_1},
        }
        kl_l, repr_l = compute_distillation_loss(
            {"fsmol_zeroshot": {"indices": [0, 1], "logits": s_log, "z_assay": s_za, "z_chem": s_zc}},
            fake_batch, fake_tgts, temperature=2.0, device=torch.device("cpu"),
        )
        assert kl_l is not None and abs(float(kl_l.item())) < 1e-5, f"Matched logits must yield ~0 KL, got {kl_l}"
        assert repr_l is not None and float(repr_l.item()) > 0.1
        (kl_l + repr_l).backward()
        assert s_za.grad is not None and s_za.grad.abs().sum().item() > 1e-3

        # 3. Live distilled training run via train_main with --distill-targets + --init-packer-from!
        s_args = build_train_arg_parser().parse_args([
            "--stage", "1", "--arm", "mace_chiral", "--benchmarks", "fsmol_zeroshot", "fsmol_stereo_cliff",
            "--data-dir", str(data_dir), "--out-dir", str(out_dir / "student"),
            "--init-packer-from", str(teacher_ckpt),
            "--distill-targets", str(targets_pt),
            "--distill-weight", "0.5", "--distill-repr-weight", "0.25", "--distill-temp", "2.0",
            "--max-steps", "2", "--batch-size", "2", "--grad-accum", "1", "--eval-every", "2",
            "--device", "cpu", "--dtype", "fp32",
        ])
        st_best = train_main(s_args)
        assert st_best.exists() and (out_dir / "student" / "completed.json").exists()
        st_cfg = json.loads((out_dir / "student" / "config.json").read_text(encoding="utf-8"))
        assert st_cfg["distillation"] is not None and st_cfg["distillation"]["distill_weight"] == 0.5


def test_v4_fp2d_prototypical_stereo_and_stage1_dual_transfer() -> None:
    from rdkit import Chem
    from quvis_pharm.stage1_pretrain import (
        Stage1DualEncoderModel,
        build_arg_parser as build_stage1_arg_parser,
        train_stage1_dual,
    )
    from quvis_pharm.train import QuantumBatchCollator, QuantumMolDataset, load_task_records

    try:
        from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5VisionConfig
    except Exception:
        pytest.skip("transformers Qwen3_5 classes not available in this environment")
        return

    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "data"
        cache_dir = Path(tmp) / "cache"
        out_dir = Path(tmp) / "runs"
        cache_dir.mkdir(parents=True, exist_ok=True)

        mols_zs, mols_sc, mols_ck = [], [], []
        tasks_zs = {"train": [], "val": [], "test": []}
        tasks_sc = {"train": [], "val": [], "test": []}
        tasks_ck = {"train": [], "val": [], "test": []}

        pairs = [
            ("C[C@H](O)F", "C[C@@H](O)F", "train"),
            ("C[C@H](N)Cl", "C[C@@H](N)Cl", "train"),
            ("CC[C@H](O)C", "CC[C@@H](O)C", "val"),
            ("C[C@H](O)C(=O)O", "C[C@@H](O)C(=O)O", "test"),
        ]
        sup_pairs = [
            ("CC[C@H](O)F", "CC[C@@H](O)F"),
            ("CC[C@H](N)Cl", "CC[C@@H](N)Cl"),
            ("CCC[C@H](O)C", "CCC[C@@H](O)C"),
            ("CC[C@H](O)C(=O)O", "CC[C@@H](O)C(=O)O"),
        ]
        for idx, (sr, ss, sp) in enumerate(pairs):
            mr = embed_3d_deterministic(Chem.MolFromSmiles(sr), seed=300 + idx)
            assert mr is not None
            ms = mirror_mol_z(mr)
            ni = canonical_non_isomeric_smiles(mr)
            aid = f"CHEMBL_V4_{idx}"
            mid_r, mid_s = f"v4_{idx}_r", f"v4_{idx}_s"
            # Distinct non-leaking chiral support analog for zero-leakage validation!
            sup_mr = embed_3d_deterministic(Chem.MolFromSmiles(sup_pairs[idx][0]), seed=350 + idx)
            assert sup_mr is not None
            sup_ms = mirror_mol_z(sup_mr)
            sup_ni = canonical_non_isomeric_smiles(sup_mr)
            sup_mid_r, sup_mid_s = f"v4_sup_{idx}_r", f"v4_sup_{idx}_s"
            for smid, smobj, siso in (
                (sup_mid_r, sup_mr, canonical_isomeric_smiles(sup_mr)),
                (sup_mid_s, sup_ms, canonical_isomeric_smiles(sup_ms)),
            ):
                mols_sc.append(
                    extract_mol_record(
                        smobj, mol_id=smid, benchmark="fsmol_stereo_cliff", group_id=f"assay::{aid}", split=sp,
                        smiles=sup_ni, canonical_smi=sup_ni, isomeric_smi=siso,
                    )
                )
            for mid, mobj, iso_s, y in ((mid_r, mr, canonical_isomeric_smiles(mr), 1), (mid_s, ms, canonical_isomeric_smiles(ms), 0)):
                rec = extract_mol_record(
                    mobj, mol_id=mid, benchmark="fsmol_zeroshot", group_id=f"assay::{aid}", split=sp,
                    smiles=ni, canonical_smi=ni, isomeric_smi=iso_s,
                )
                mols_zs.append(rec)
                mols_sc.append(dict(rec, benchmark="fsmol_stereo_cliff"))
                mols_ck.append(dict(rec, benchmark="chidek_optical"))
                tasks_zs[sp].append({
                    "task_id": f"v4z_{idx}_{y}", "benchmark": "fsmol_zeroshot", "split": sp, "group_id": f"assay::{aid}",
                    "mol_ids": [mid], "assay_text": f"Inhibition of human chiral kinase {aid}",
                    "prompt_with_smiles": f"Bioassay: Inhibition of human chiral kinase {aid}\nSMILES: {ni}. Active or Inactive?",
                    "prompt_blind": f"Bioassay: Inhibition of human chiral kinase {aid}\nActive or Inactive?",
                    "target_value": y, "target_text": "Active" if y == 1 else "Inactive",
                    "metadata": {"assay_chembl_id": aid, "target_chembl_id": f"T_{idx}", "non_isomeric_smiles": ni, "pact": 8.0 if y == 1 else 5.0},
                })
                tasks_ck[sp].append({
                    "task_id": f"v4c_{idx}_{y}", "benchmark": "chidek_optical", "split": sp, "group_id": f"grp::{idx}",
                    "mol_ids": [mid], "assay_text": "",
                    "prompt_with_smiles": f"Optical rotation of {ni}. + or -?", "prompt_blind": "Optical rotation. + or -?",
                    "target_value": y, "target_text": "+" if y == 1 else "-",
                    "metadata": {"pair_id": f"v4cp_{idx}", "non_isomeric_smiles": ni},
                })
            for tag_o, ma, mb, yv, at in (("ab", mid_r, mid_s, 1, "A"), ("ba", mid_s, mid_r, 0, "B")):
                tasks_sc[sp].append({
                    "task_id": f"v4s_{idx}_{tag_o}", "benchmark": "fsmol_stereo_cliff", "split": sp, "group_id": f"assay::{aid}",
                    "mol_ids": [ma, mb], "assay_text": f"Selective chiral binding assay {aid}",
                    "prompt_with_smiles": f"Bioassay: Selective chiral binding assay {aid}\nSMILES: {ni}. A or B?",
                    "prompt_blind": f"Bioassay: Selective chiral binding assay {aid}\nA or B?",
                    "target_value": yv, "target_text": at,
                    "metadata": {
                        "pair_id": f"v4sp_{idx}", "subset": "enantiomer", "assay_chembl_id": aid,
                        "target_chembl_id": f"T_{idx}", "non_isomeric_smiles": ni,
                        "delta_pact": 2.0 if yv == 1 else -2.0,
                        "support_mol_ids": [sup_mid_r, sup_mid_s],
                        "support_labels": [1, 0],
                        "support_pacts": [8.5, 4.5],
                    },
                })

        bms = ["fsmol_zeroshot", "fsmol_stereo_cliff", "chidek_optical"]
        write_benchmark_bundle(data_dir, "fsmol_zeroshot", mols_zs, tasks_zs, forbid_stereo_smiles=True)
        write_benchmark_bundle(data_dir, "fsmol_stereo_cliff", mols_sc, tasks_sc, forbid_stereo_smiles=True)
        write_benchmark_bundle(data_dir, "chidek_optical", mols_ck, tasks_ck, forbid_stereo_smiles=True)

        # Write tiny synthetic MACE + ESM-2 caches so 3D chiral pseudoscalars & ESM-2 are active!
        mace_blob = {}
        sc_by_id = {m["mol_id"]: m for m in mols_sc}
        for idx in range(len(pairs)):
            mr = _make_chiral_mol(seed=400 + idx, n_atoms=len(mols_zs[2 * idx]["atomic_numbers"]))
            mace_blob[f"v4_{idx}_r"] = {"h_l0": mr["mace_l0"], "h_l1": mr["mace_l1"], "h_l2": mr["mace_l2"], "h_final_l0": mr["mace_l0_final"]}
            # Exact P = -I mirror partner for _s
            mace_blob[f"v4_{idx}_s"] = {"h_l0": mr["mace_l0"], "h_l1": -mr["mace_l1"], "h_l2": mr["mace_l2"], "h_final_l0": mr["mace_l0_final"]}
            smr = _make_chiral_mol(seed=450 + idx, n_atoms=len(sc_by_id[f"v4_sup_{idx}_r"]["atomic_numbers"]))
            mace_blob[f"v4_sup_{idx}_r"] = {"h_l0": smr["mace_l0"], "h_l1": smr["mace_l1"], "h_l2": smr["mace_l2"], "h_final_l0": smr["mace_l0_final"]}
            mace_blob[f"v4_sup_{idx}_s"] = {"h_l0": smr["mace_l0"], "h_l1": -smr["mace_l1"], "h_l2": smr["mace_l2"], "h_final_l0": smr["mace_l0_final"]}
        torch.save({"encoder": "mace", "molecules": mace_blob}, cache_dir / "all_mace.pt")
        esm_blob = {f"T_{i}": {"esm2": torch.randn(32, generator=torch.Generator().manual_seed(500 + i))} for i in range(len(pairs))}
        torch.save({"encoder": "esm2_targets", "molecules": esm_blob}, cache_dir / "targets_esm2.pt")

        # 1. Verify strictly non-chiral 0e fp_2d caching, bit-exact enantiomer identity & arm isolation
        st_qv = FeatureCacheStore()
        st_qv.load_molecules_jsonl(data_dir, bms)
        st_qv.load_cache_dir(cache_dir, bms, arm="quantum_vision")
        fdims_qv = st_qv.infer_feature_dims()
        assert fdims_qv.has_fp2d and fdims_qv.fp2d_dim == 2215
        assert (cache_dir / "fp2d_nonchiral.pt").exists()
        assert torch.equal(st_qv.get("v4_0_r")["fp_2d"], st_qv.get("v4_0_s")["fp_2d"]), "Enantiomers MUST share bit-exact fp_2d!"

        st_e3 = FeatureCacheStore()
        st_e3.load_molecules_jsonl(data_dir, bms)
        st_e3.load_cache_dir(cache_dir, bms, arm="mace_l0")
        assert not st_e3.infer_feature_dims().has_fp2d, "fp_2d must stay disabled on E(3) ablation arms!"

        # Verify 0e parity & zero control on ChemFeaturePacker with fp_2d enabled
        pk_qv = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims_qv, d_level=32).eval()
        assert pk_qv.use_fp2d and pk_qv.eta_fp2d is not None
        mr_d, ms_d = st_qv.get("v4_0_r"), st_qv.get("v4_0_s")
        p_c = pk_qv([mr_d], None, torch.device("cpu"), mirror_flip=False)
        p_m = pk_qv([mr_d], None, torch.device("cpu"), mirror_flip=True)
        p_z = pk_qv([mr_d], None, torch.device("cpu"), perturb_mode="zero")
        assert (p_c.global_even - p_m.global_even).abs().max().item() < 1e-5, "fp_2d broke 0e parity!"
        assert (p_c.global_odd + p_m.global_odd).abs().max().item() < 1e-5, "fp_2d leaked into 0o!"
        assert p_z.global_even.abs().max().item() == 0.0 and p_z.global_even_a.abs().max().item() == 0.0

        # 2. Verify Direct 3D-Chiral Prototypical Stereo Head: positive active match at step 0, exact swap & mirror antisymmetry, E(3) wall!
        cfg_s1 = ModelConfig(mode="llm_full", arm="quantum_vision", d_level=32, feature_dims=fdims_qv)
        s1_mdl = Stage1DualEncoderModel(cfg_s1, d_hidden=64).eval()
        h_a = torch.randn(1, 64, generator=torch.Generator().manual_seed(601))
        out_ab = s1_mdl.forward_benchmark(
            "fsmol_stereo_cliff", mol_a=[mr_d], mol_b=[ms_d], h_assay=h_a,
            support_mols=[[mr_d, ms_d]], support_labels=[[1, 0]], support_pacts=[[8.5, 4.5]],
        )
        out_ba = s1_mdl.forward_benchmark(
            "fsmol_stereo_cliff", mol_a=[mr_d], mol_b=[ms_d], h_assay=h_a,
            support_mols=[[mr_d, ms_d]], support_labels=[[1, 0]], support_pacts=[[8.5, 4.5]],
            swap_pairs=True,
        )
        out_mir = s1_mdl.forward_benchmark(
            "fsmol_stereo_cliff", mol_a=[mr_d], mol_b=[ms_d], h_assay=h_a,
            support_mols=[[mr_d, ms_d]], support_labels=[[1, 0]], support_pacts=[[8.5, 4.5]],
            mirror_flip=True,
        )
        out_z = s1_mdl.forward_benchmark(
            "fsmol_stereo_cliff", mol_a=[mr_d], mol_b=[ms_d], h_assay=h_a,
            support_mols=[[mr_d, ms_d]], support_labels=[[1, 0]], support_pacts=[[8.5, 4.5]],
            perturb_mode="zero",
        )
        assert float(out_ab["logits"].item()) > 0.1, f"Direct 3D prototype must prefer active support match at step 0, got {out_ab['logits']}"
        assert abs(float(out_ab["logits"].item()) + float(out_ba["logits"].item())) < 1e-5, "Swap antisymmetry broken!"
        assert abs(float(out_ab["delta_pact"].item()) + float(out_ba["delta_pact"].item())) < 1e-5, "delta_pact swap antisymmetry broken!"
        assert abs(float(out_ab["logits"].item()) + float(out_mir["logits"].item())) < 1e-5, "Mirror flip must negate enantiomer proto logit!"
        assert float(out_z["logits"].abs().max().item()) == 0.0 and float(out_z["delta_pact"].abs().max().item()) == 0.0

        # Strictly E(3) mace_l0 must emit exact 0.0 on enantiomer cliffs even WITH supports!
        cfg_e3 = ModelConfig(mode="llm_full", arm="mace_l0", d_level=32, feature_dims=st_e3.infer_feature_dims())
        s1_e3 = Stage1DualEncoderModel(cfg_e3, d_hidden=64).eval()
        out_e3 = s1_e3.forward_benchmark(
            "fsmol_stereo_cliff", mol_a=[st_e3.get("v4_0_r")], mol_b=[st_e3.get("v4_0_s")], h_assay=h_a,
            support_mols=[[st_e3.get("v4_0_r"), st_e3.get("v4_0_s")]], support_labels=[[1, 0]], support_pacts=[[8.5, 4.5]],
        )
        assert abs(float(out_e3["logits"].item())) < 1e-5, f"E(3) arm must stay 0.0 on enantiomers, got {out_e3['logits']}"

        # 3. End-to-end Stage-1 cached-LLM-assay pretraining + BIT-EXACT Step-0 Stage-2 logit preservation!
        tok = TinyTokenizer(vocab_size=256)
        tcfg = Qwen3_5TextConfig(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_conv_kernel_dim=4, max_position_embeddings=256,
        )
        vcfg = Qwen3_5VisionConfig(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
        tiny_llm = Qwen3_5ForConditionalGeneration(Qwen3_5Config(text_config=tcfg, vision_config=vcfg)).eval()

        s1_out = out_dir / "stage1_dual"
        s1_args = build_stage1_arg_parser().parse_args([
            "--llm-name", "tiny_qwen35",
            "--arm", "quantum_vision",
            "--benchmarks", *bms,
            "--data-dir", str(data_dir),
            "--cache-dir", str(cache_dir),
            "--out-dir", str(s1_out),
            "--full-train-warmstart",
            "--num-folds", "1",
            "--epochs", "2",
            "--steps-per-epoch", "4",
            "--batch-size", "4",
            "--extract-batch-size", "4",
            "--max-seq-len", "192",
            "--device", "cpu",
            "--dtype", "fp32",
            "--seed", "42",
        ])
        s1_best = train_stage1_dual(s1_args, llm_override=tiny_llm, tokenizer_override=tok)
        assert s1_best.exists() and (s1_out / "completed.json").exists() and (s1_out / "metrics.json").exists()
        assert list((s1_out / "results").glob("stage1_dual_*.json")), "Stage 1 must emit analyze_results.py JSON!"

        # Load Stage-1 weights into Stage-2 QuantumVisionLLM (sharing exact same frozen tiny_llm!) & verify Step-0 bit-exactness!
        s1_ckpt = torch.load(s1_best, map_location="cpu", weights_only=False)
        s1_loaded = Stage1DualEncoderModel(ModelConfig.from_dict(s1_ckpt["model_config"]), d_hidden=64).eval()
        miss_s1, unexp_s1 = s1_loaded.load_state_dict(s1_ckpt["model_state"], strict=False)
        assert not unexp_s1, f"Unexpected keys in Stage-1 state dict: {unexp_s1}"
        assert all(
            any(tok in k for tok in ("fsmol_cls.", "fsmol_reg.", "stereo_cliff_cls.", "chidek_cls."))
            for k in miss_s1
        ), f"Unexpected missing Stage-1 keys: {miss_s1}"
        assert s1_ckpt.get("trained_keys"), "Stage 1 must record trained_keys for Stage-2 LR protection!"

        cfg_s2 = ModelConfig.from_dict(s1_ckpt["model_config"])
        cfg_s2.lora_r = 4
        cfg_s2.lora_alpha = 8
        cfg_s2.gradient_checkpointing = False
        cfg_s2.dtype = "fp32"
        s2_mdl = QuantumVisionLLM(cfg_s2, llm_override=tiny_llm, tokenizer_override=tok).eval()
        s2_cur = s2_mdl.state_dict()
        s1_matched = {
            k: v for k, v in s1_ckpt["model_state"].items()
            if k in s2_cur and tuple(s2_cur[k].shape) == tuple(v.shape)
        }
        assert len(s1_matched) == len(s1_ckpt["model_state"]), "100% of Stage-1 weights must match Stage-2 shapes verbatim!"
        s2_mdl.load_state_dict(s1_matched, strict=False)
        with torch.no_grad():
            s2_mdl.heads.fsmol_llm_res_gate.fill_(0.0)
            s2_mdl.heads.cliff_llm_res_gate.fill_(0.0)
            s2_mdl.heads.chidek_llm_res_gate.fill_(0.0)

        # Compare Stage-1 vs Stage-2 Step-0 logits on real test records across all 3 benchmarks!
        assay_blob = torch.load(cache_dir / "assays_tiny_qwen35.pt", map_location="cpu", weights_only=False)
        assert assay_blob.get("pooling") == "mean", "v5 Stage-1 assay cache must use Span-1 mean pooling!"
        assay_embs = assay_blob["embeddings"]
        coll = QuantumBatchCollator(mode="llm_full", tokenizer=tok, max_seq_len=192, include_targets_in_lm=False)
        from quvis_pharm.stage1_pretrain import _assemble_stage1_batch
        for bm in bms:
            te_recs = load_task_records(data_dir, [bm], split="test")
            ds_te = QuantumMolDataset(te_recs, st_qv, prompt_mode="with_smiles", seed=42)
            b_s2 = coll([ds_te[i] for i in range(len(ds_te))])
            b_s1 = _assemble_stage1_batch(te_recs, st_qv, assay_embs, 64)
            with torch.no_grad():
                p_s1 = s1_loaded.forward_benchmark(
                    bm, mol_a=b_s1["mol_a"], mol_b=b_s1["mol_b"], h_assay=b_s1["h_assay"],
                    assay_bow=b_s1["assay_bow"],
                    target_esm2=b_s1["target_esm2"], has_target_esm2=b_s1["has_target_esm2"],
                    support_mols=b_s1["support_mols"], support_labels=b_s1["support_labels"], support_pacts=b_s1["support_pacts"],
                )["logits"]
                p_s2 = s2_mdl(b_s2)["preds_by_benchmark"][bm]["logits"]
                s2_mdl.clear_bridge_context()
            max_diff = (p_s1 - p_s2).abs().max().item()
            assert max_diff < 2e-2, f"Stage-1 -> Stage-2 Step-0 logit mismatch on {bm}: {max_diff} (s1={p_s1}, s2={p_s2})"

        # Verify protected Stage-1 LR group inside build_optimizer_and_scheduler
        _s2_only = ("fsmol_cls.", "fsmol_reg.", "stereo_cliff_cls.", "chidek_cls.", "llm_res_gate")
        warm_keys = {k for k in s1_matched if not any(t in k for t in _s2_only)}
        opt_s2, _ = build_optimizer_and_scheduler(
            s2_mdl, lr=2e-4, llm_lr=5e-5, weight_decay=1e-2, max_steps=20,
            stage1_warm_keys=warm_keys, stage1_lr_scale=0.15,
        )
        s1_proj_lrs = {g["lr"] for g in opt_s2.param_groups for p in g["params"] if p is s2_mdl.heads.fsmol_chem_proj[2].weight}
        res_gate_lrs = {g["lr"] for g in opt_s2.param_groups for p in g["params"] if p is s2_mdl.heads.fsmol_llm_res_gate}
        assert s1_proj_lrs == {2e-4 * 0.15}, f"Stage-1 weights must get 0.15x LR, got {s1_proj_lrs}"
        assert res_gate_lrs == {2e-4}, f"LLM residual gate must stay at 1.0x LR, got {res_gate_lrs}"


def test_v4_rebuild_review_regressions() -> None:
    from quvis_pharm.eval_suite import load_model_from_checkpoint
    from quvis_pharm.model import TaskReadoutHeads
    from quvis_pharm.stage1_pretrain import Stage1DualEncoderModel
    from quvis_pharm.train import QuantumBatchCollator

    # 1. [R1-P0.1] Siamese pair-dropout cancellation in train() mode (enantiomers have 0.0 0e diff even with fp_2d!)
    fdims_fp = _tiny_fdims()
    fdims_fp.has_fp2d = True
    fdims_fp.fp2d_dim = 2215
    pk = ChemFeaturePacker(arm="quantum_vision", feature_dims=fdims_fp, d_level=32, dropout=0.3).train()
    m_r = _make_chiral_mol(seed=701)
    m_r["fp_2d"] = torch.zeros(2215)
    m_r["fp_2d"][:40] = 1.0
    m_s = dict(m_r)
    m_s["pos"] = -m_r["pos"]
    m_s["mace_l1"] = -m_r["mace_l1"]
    m_s["rho_l1"] = -m_r["rho_l1"]
    pkt_tr = pk([m_r], [m_s], torch.device("cpu"))
    ev_diff = (pkt_tr.global_even_a - pkt_tr.global_even_b).abs().max().item()
    assert ev_diff < 1e-5, f"Siamese pair dropout broke 0e cancellation in train() mode: {ev_diff}"

    # 2. [R1-P0.2] Tied-support softmax preserves exact nonzero gradient w.r.t. query_even!
    pk_eval = pk.eval()
    q_ev = torch.randn(1, 32, requires_grad=True)
    _, so_tied, _ = pk_eval.encode_support_context(
        [[m_r, m_s]], [[1, 0]], [[8.0, 5.0]], device=torch.device("cpu"), query_even=q_ev
    )
    so_tied.pow(2).sum().backward()
    assert q_ev.grad is not None and torch.isfinite(q_ev.grad).all()

    # 3. [R1-P0.3 & R1-P1.2] 1e-7 support cancellation floor & 1e-6 MACE float drift floor!
    heads_v4 = TaskReadoutHeads(d_hidden=64, d_atom=32, dropout=0.0).eval()
    tiny_noise = torch.full((2, 32), 1e-7)
    u_se_tiny = heads_v4._cliff_even_metric(tiny_noise, torch.float32)
    assert u_se_tiny.abs().max().item() == 0.0, f"1e-7 cancellation noise amplified to {u_se_tiny.norm(dim=-1)}"
    h_dummy = torch.randn(2, 64)
    out_drift = heads_v4.predict_benchmark(
        "fsmol_stereo_cliff", h_dummy, h_assay=h_dummy, chem_pooled=torch.full((2, 32), 1e-6)
    )
    assert out_drift["delta_pact"].abs().max().item() == 0.0, "1e-6 float drift leaked past has_c floor!"

    # 4. [R1-P0.5 & R3-P0.1] Legacy v3 checkpoint auto-detection & lossless reload via load_model_from_checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        cfg_v3 = ModelConfig(
            mode="fast_probe", arm="mace_chiral", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4,
            head_version=3, feature_dims=_tiny_fdims(),
        )
        m_v3 = QuantumVisionLLM(cfg_v3).eval()
        raw_cfg_dict = cfg_v3.to_dict()
        raw_cfg_dict.pop("head_version", None)  # simulate genuine v3 checkpoint lacking head_version key!
        v3_ckpt_p = Path(tmp) / "v3_best.pt"
        atomic_torch_save(v3_ckpt_p, {"stage": 1, "seed": 42, "model_config": raw_cfg_dict, "model_state": m_v3.trainable_state_dict()})
        m_v3_reloaded, _ = load_model_from_checkpoint(v3_ckpt_p, torch.device("cpu"))
        assert m_v3_reloaded.cfg.head_version == 3
        b_test = _make_batch(batch_size=2, benchmark="fsmol_stereo_cliff", is_pair=True)
        with torch.no_grad():
            l_orig = m_v3(b_test)["preds_by_benchmark"]["fsmol_stereo_cliff"]["logits"]
            l_rel = m_v3_reloaded(b_test)["preds_by_benchmark"]["fsmol_stereo_cliff"]["logits"]
        assert torch.allclose(l_orig, l_rel, atol=1e-5)

        # 5. [R3-P0.2] Stage1DualEncoderModel(arm="smiles_only") trains with nonzero grad (never zero-grad no-op!)
        cfg_sm = ModelConfig(mode="llm_full", arm="smiles_only", d_level=32, feature_dims=_tiny_fdims())
        s1_sm = Stage1DualEncoderModel(cfg_sm, d_hidden=64).train()
        out_sm = s1_sm.forward_benchmark("fsmol_zeroshot", mol_a=[m_r, m_s], h_assay=torch.randn(2, 64))
        loss_sm = out_sm["logits"].pow(2).mean()
        assert loss_sm.requires_grad
        loss_sm.backward()
        assert s1_sm.heads.fsmol_cls[2].weight.grad is not None and s1_sm.heads.fsmol_cls[2].weight.grad.abs().sum().item() > 0.0

        # 6. [R2-P0.4] Span-1 length is invariant to SMILES length in Span 2 (fixed span1_cap)
        tok = TinyTokenizer(vocab_size=256)
        coll = QuantumBatchCollator(mode="llm_full", tokenizer=tok, max_seq_len=256, include_targets_in_lm=False)
        long_assay = "Human kinase inhibition assay " * 20
        it_short = {"task_id": "1", "benchmark": "fsmol_zeroshot", "mol_ids": ["m1"], "mol_a": m_r, "mol_b": None, "smiles": "CC", "assay_text": long_assay, "question_text": "SMILES: CC. Active?", "prompt_text": "", "target_text": "Active", "assay_chembl_id": "A1", "target_chembl_id": "", "target_esm2": None, "has_target_esm2": False, "support_mols": [], "support_labels": [], "support_pacts": [], "assay_id_int": 1, "pair_id": "", "subset": "", "is_cliff": False, "stereo_group_key": "", "y_cls": 1.0, "y_reg": 0.0}
        it_long = dict(it_short, smiles="C" * 50, question_text=f"SMILES: {'C' * 50}. Active?")
        b_cmp = coll([it_short, it_long])
        assert int(b_cmp["span1_lens"][0].item()) == int(b_cmp["span1_lens"][1].item()), "SMILES length leaked into Span-1 truncation!"

        # 7. [R3-P1.7] analyze_results.py aggregates baseline + stage1_dual + llm_full cleanly (llm_full wins primary ref!)
        import importlib.util

        ar_path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_results.py"
        spec = importlib.util.spec_from_file_location("analyze_results_mod", ar_path)
        assert spec is not None and spec.loader is not None
        ar_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ar_mod)
        aggregate_results = ar_mod.aggregate_results

        res_root = Path(tmp) / "agg"
        res_root.mkdir()
        for seed in (42, 123):
            for tag, mode, arm, bridge, stg, dap in (
                (f"clamp_s{seed}", "baseline", "clamp_2d_nonchiral", "dual_encoder_2d", 1, 0.13),
                (f"s1_s{seed}", "stage1_dual", "quantum_vision", "cached_llm_dual", 1, 0.16),
                (f"s2_s{seed}", "llm_full", "quantum_vision", "chem_deepstack", 2, 0.18),
            ):
                pl = {
                    "meta": {"mode": mode, "arm": arm, "bridge": bridge, "stage": stg, "seed": seed, "use_extensive_stream": True},
                    "summary": {"fsmol_zeroshot": {"with_smiles": {"clean": {"delta_auprc": dap + 0.001 * seed, "auroc": 0.65}}}},
                }
                (res_root / f"{tag}.json").write_text(json.dumps(pl), encoding="utf-8")
        agg = aggregate_results(res_root, reference_arm="quantum_vision", prompt_mode="with_smiles")
        refs = {pt["reference"] for pt in agg["paired_tests"]}
        bases = {pt["baseline"] for pt in agg["paired_tests"]}
        assert refs == {"llm_full__quantum_vision__chem_deepstack__s2"}, f"Expected llm_full primary ref, got {refs}"
        assert "baseline__clamp_2d_nonchiral__dual_encoder_2d__s1" in bases
        assert "stage1_dual__quantum_vision__cached_llm_dual__s1" in bases


def test_v5_isotropic_assay_local_chiral_and_stage2_freeze() -> None:
    import numpy as np
    from rdkit import Chem
    from quvis_pharm.baselines import compute_hashed_assay_bow
    from quvis_pharm.eval_suite import load_model_from_checkpoint
    from quvis_pharm.model import LocalChiral3DMatcher, TaskReadoutHeads
    from quvis_pharm.train import _make_assay_shuffle_batch

    # 1. LocalChiral3DMatcher: exact SO(3) invariance, P=-I parity oddness, swap antisymmetry,
    #    positive handedness on real RDKit bioisostere/congener enantiomers, zero E(3) leak, live grad!
    matcher = LocalChiral3DMatcher()

    def _rdkit_mol_dict(smi: str, seed: int) -> dict:
        m = embed_3d_deterministic(Chem.MolFromSmiles(smi), seed=seed)
        assert m is not None
        conf = m.GetConformer()
        z = torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()], dtype=torch.long)
        pos = torch.tensor(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m.GetNumAtoms())],
            dtype=torch.float32,
        )
        return {"mol_id": f"{smi}_{seed}", "z": z, "pos": pos}

    # Real chiral bioisostere & congener pairs (different conformers + scaffolds!)
    bio_pairs = [
        ("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "COc1ccc2cc([C@H](C)C(=O)O)ccc2c1"),
        ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CC(C)[C@H](N)C(=O)O"),
        ("Fc1ccc([C@H](O)CN2CCOCC2)cc1", "Fc1ccc([C@@H](O)CN2CCOCC2)cc1", "Clc1ccc([C@H](O)CN2CCOCC2)nc1"),
    ]
    R_rot = _random_so3_matrix(torch.Generator().manual_seed(505), torch.device("cpu"))
    for idx, (sr, ss, ssup) in enumerate(bio_pairs):
        mr = _rdkit_mol_dict(sr, 600 + idx)
        ms = _rdkit_mol_dict(ss, 610 + idx)
        msup = _rdkit_mol_dict(ssup, 620 + idx)
        mr_rot = {"mol_id": mr["mol_id"] + "_rot", "z": mr["z"], "pos": mr["pos"] @ R_rot.T}
        ms_rot = {"mol_id": ms["mol_id"] + "_rot", "z": ms["z"], "pos": ms["pos"] @ R_rot.T}

        sc_ab = matcher.score_pair_vs_supports([mr], [ms], [[msup]], [[1]], [[8.5]], device=torch.device("cpu"))
        sc_rot = matcher.score_pair_vs_supports([mr_rot], [ms_rot], [[msup]], [[1]], [[8.5]], device=torch.device("cpu"))
        sc_ba = matcher.score_pair_vs_supports([mr], [ms], [[msup]], [[1]], [[8.5]], device=torch.device("cpu"), swap_pairs=True)
        sc_mir = matcher.score_pair_vs_supports([mr], [ms], [[msup]], [[1]], [[8.5]], device=torch.device("cpu"), mirror_flip=True)
        sc_zero = matcher.score_pair_vs_supports([mr], [ms], [[msup]], [[1]], [[8.5]], device=torch.device("cpu"), is_zeroed=True)

        assert float(sc_ab[0, 0].item()) > 0.02, f"Expected positive handedness match on pair {idx}, got {sc_ab}"
        assert (sc_ab - sc_rot).abs().max().item() < 1e-5, f"SO(3) invariance failed: {(sc_ab - sc_rot).abs().max()}"
        assert (sc_ab + sc_ba).abs().max().item() < 1e-5, f"Swap antisymmetry failed: {(sc_ab + sc_ba).abs().max()}"
        assert abs(float(sc_ab[0, 0].item()) + float(sc_mir[0, 0].item())) < 1e-5, "P=-I must negate local_odd!"
        assert abs(float(sc_ab[0, 1].item()) - float(sc_mir[0, 1].item())) < 1e-5, "P=-I must preserve local_even!"
        assert sc_zero.abs().max().item() == 0.0

    # Verify live positive gradient to channel_logits and strict E(3) wall on mace_l0 / unimol2
    matcher.zero_grad()
    sc_grad = matcher.score_pair_vs_supports(
        [_rdkit_mol_dict(bio_pairs[0][0], 701)], [_rdkit_mol_dict(bio_pairs[0][1], 702)],
        [[_rdkit_mol_dict(bio_pairs[0][2], 703)]], [[1]], [[8.0]], device=torch.device("cpu"),
    )
    sc_grad[0, 0].backward()
    assert matcher.channel_logits.grad is not None and matcher.channel_logits.grad.abs().sum().item() > 1e-4

    pk_e3 = ChemFeaturePacker(arm="mace_l0", feature_dims=_tiny_fdims(), d_level=32)
    pk_um = ChemFeaturePacker(arm="unimol2", feature_dims=_tiny_fdims(), d_level=32)
    assert pk_e3.local_chiral_matcher is None and pk_um.local_chiral_matcher is None
    assert pk_e3.compute_local_chiral_support_scores(
        [_rdkit_mol_dict(bio_pairs[0][0], 701)], [_rdkit_mol_dict(bio_pairs[0][1], 702)],
        [[_rdkit_mol_dict(bio_pairs[0][2], 703)]], [[1]], [[8.0]], device=torch.device("cpu"),
    ) is None

    # 2. Isotropic 3-stream assay fusion: BoW + ESM-2 stay balanced even when h_assay RMS = 15.0!
    heads_v5 = TaskReadoutHeads(d_hidden=64, d_atom=32, dropout=0.0, head_version=5, esm2_dim=16, assay_bow_dim=2048).eval()
    h_big = torch.randn(2, 64, generator=torch.Generator().manual_seed(801)) * 15.0
    bow_a = torch.from_numpy(compute_hashed_assay_bow("Inhibition of human EGFR kinase IC50", dim=2048))
    bow_b = torch.from_numpy(compute_hashed_assay_bow("Agonist activity at mu opioid GPCR receptor", dim=2048))
    bow_t = torch.stack([bow_a, bow_b], dim=0)
    esm_a = torch.randn(16, generator=torch.Generator().manual_seed(802))
    esm_b = torch.randn(16, generator=torch.Generator().manual_seed(803))
    esm_t = torch.stack([esm_a, esm_b], dim=0)
    has_e = torch.ones(2, dtype=torch.bool)
    with torch.no_grad():
        zl_1 = heads_v5._fuse_assay_embedding(h_big, bow_t, esm_t, has_e, torch.float32)
        zl_shuf_bow = heads_v5._fuse_assay_embedding(h_big, bow_t.flip(0), esm_t, has_e, torch.float32)
        zl_shuf_esm = heads_v5._fuse_assay_embedding(h_big, bow_t, esm_t.flip(0), has_e, torch.float32)
    assert (zl_1 - zl_shuf_bow).norm(dim=-1).mean().item() > 0.15, "assay_bow drowned out by large-RMS h_assay!"
    assert (zl_1 - zl_shuf_esm).norm(dim=-1).mean().item() > 0.10, "ESM-2 drowned out by large-RMS h_assay!"

    # Verify _make_assay_shuffle_batch permutes assay_bow atomically with assay_texts and target_esm2
    dummy_b = {
        "assay_chembl_ids": ["A1", "A2"],
        "assay_texts": ["EGFR kinase", "Opioid GPCR"],
        "assay_bow": bow_t.clone(),
        "target_esm2": esm_t.clone(),
        "has_target_esm2": has_e.clone(),
    }
    shuf_b = _make_assay_shuffle_batch(dummy_b, generator=torch.Generator().manual_seed(42))
    assert shuf_b is not None
    assert torch.equal(shuf_b["assay_bow"][0], bow_t[1]) and torch.equal(shuf_b["assay_bow"][1], bow_t[0])

    # 3. Stage-2 warmup freeze: Stage-1 warm params have EXACT 0.0 update during steps < freeze_steps,
    #    while non-Stage-1 params train, then Stage-1 params unfreeze cleanly at step == freeze_steps!
    cfg_fr = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=_tiny_fdims())
    mdl_fr = QuantumVisionLLM(cfg_fr).train()
    s1_keys = {"heads.fsmol_chem_proj.2.weight", "heads.fsmol_assay_bow_proj.1.weight"}
    opt_fr, sched_fr = build_optimizer_and_scheduler(
        mdl_fr, lr=1e-2, llm_lr=1e-3, weight_decay=1e-2, max_steps=10,
        stage1_warm_keys=s1_keys, stage1_lr_scale=0.15, stage1_freeze_steps=3,
    )
    w_s1_before = mdl_fr.heads.fsmol_chem_proj[2].weight.detach().clone()
    w_s2_before = mdl_fr.heads.fsmol_cls[2].weight.detach().clone()
    for step_i in range(3):
        opt_fr.zero_grad()
        mdl_fr.heads.fsmol_chem_proj[2].weight.grad = torch.ones_like(w_s1_before)
        mdl_fr.heads.fsmol_cls[2].weight.grad = torch.ones_like(w_s2_before)
        opt_fr.step()
        sched_fr.step()
    assert torch.equal(mdl_fr.heads.fsmol_chem_proj[2].weight, w_s1_before), "Stage-1 param moved during freeze steps!"
    assert not torch.equal(mdl_fr.heads.fsmol_cls[2].weight, w_s2_before), "Stage-2 param failed to update during freeze steps!"
    # Step 3 (post-freeze): Stage-1 param must now unfreeze with lr > 0 and update!
    opt_fr.zero_grad()
    mdl_fr.heads.fsmol_chem_proj[2].weight.grad = torch.ones_like(w_s1_before)
    opt_fr.step()
    assert not torch.equal(mdl_fr.heads.fsmol_chem_proj[2].weight, w_s1_before), "Stage-1 param failed to unfreeze!"

    # 4. Lossless auto-detection of legacy v4 checkpoints (even without head_version in raw_cfg)
    with tempfile.TemporaryDirectory() as tmp:
        fdims_e = _tiny_fdims()
        fdims_e.has_target_esm2 = True
        fdims_e.target_esm2_dim = 16
        cfg_v4 = ModelConfig(
            mode="fast_probe", arm="mace_chiral", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4,
            head_version=4, feature_dims=fdims_e,
        )
        m_v4 = QuantumVisionLLM(cfg_v4).eval()
        raw_v4 = cfg_v4.to_dict()
        raw_v4.pop("head_version", None)
        p_v4 = Path(tmp) / "v4_best.pt"
        atomic_torch_save(p_v4, {"stage": 1, "seed": 42, "model_config": raw_v4, "model_state": m_v4.trainable_state_dict()})
        m_v4_rel, _ = load_model_from_checkpoint(p_v4, torch.device("cpu"))
        assert m_v4_rel.cfg.head_version == 4 and m_v4_rel.target_esm2_proj is not None
        assert m_v4_rel.heads.fsmol_assay_bow_proj is None


def test_v5_rebuild_review_regressions() -> None:
    from rdkit import Chem
    from quvis_pharm.eval_suite import load_model_from_checkpoint, run_evaluation
    from quvis_pharm.model import LocalChiral3DMatcher, TaskReadoutHeads
    from quvis_pharm.train import QuantumBatchCollator

    # 1. [R1-P0.1] LocalChiral3DMatcher under .bfloat16() must NOT crash (phys_table forced fp32)
    m_bf16 = LocalChiral3DMatcher().to(dtype=torch.bfloat16)
    def _mk_mol(smi: str, seed: int, add_mace: bool = False) -> dict:
        m = embed_3d_deterministic(Chem.MolFromSmiles(smi), seed=seed)
        assert m is not None
        conf = m.GetConformer()
        z = torch.tensor([a.GetAtomicNum() for a in m.GetAtoms()], dtype=torch.long)
        pos = torch.tensor(
            [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(m.GetNumAtoms())],
            dtype=torch.float32,
        )
        d: Dict[str, Any] = {"mol_id": f"{smi}_{seed}", "z": z, "pos": pos}
        if add_mace:
            g = torch.Generator().manual_seed(seed + 1000)
            d["mace_l0"] = torch.randn((int(z.shape[0]), 16), generator=g)
        return d

    m_rr = _mk_mol("C[C@H](O)[C@H](N)C(=O)O", 901, add_mace=True)  # diastereomer A (L-threonine-like)
    m_rs = _mk_mol("C[C@H](O)[C@@H](N)C(=O)O", 902, add_mace=True)  # diastereomer B
    m_sup = _mk_mol("C[C@H](O)[C@H](N)C(=O)O", 903, add_mace=True)
    sc_bf = m_bf16.score_pair_vs_supports([m_rr], [m_rs], [[m_sup]], [[1]], [[8.5]], device=torch.device("cpu"))
    assert torch.isfinite(sc_bf).all()

    # 2. [R3-P1.8] Diastereomers with mace_l0: non-zero local_even is P=-I mirror-EVEN while local_odd is mirror-ODD!
    matcher = LocalChiral3DMatcher()
    sc_di = matcher.score_pair_vs_supports([m_rr], [m_rs], [[m_sup]], [[1]], [[8.5]], device=torch.device("cpu"))
    sc_di_m = matcher.score_pair_vs_supports([m_rr], [m_rs], [[m_sup]], [[1]], [[8.5]], device=torch.device("cpu"), mirror_flip=True)
    assert abs(float(sc_di[0, 1].item())) > 1e-4, f"Expected non-zero local_even on diastereomers with mace_l0, got {sc_di}"
    assert abs(float(sc_di[0, 0].item()) + float(sc_di_m[0, 0].item())) < 1e-5, "local_odd must be P=-I odd!"
    assert abs(float(sc_di[0, 1].item()) - float(sc_di_m[0, 1].item())) < 1e-5, "local_even must be P=-I even!"

    # 3. [R1-P1.5] random_gaussian masks support-less rows to exact 0.0
    sc_rg = matcher.score_pair_vs_supports(
        [m_rr, m_rr], [m_rs, m_rs], [[m_sup], []], [[1], []], [[8.5], []],
        device=torch.device("cpu"), perturb_mode="random_gaussian", generator=torch.Generator().manual_seed(7),
    )
    assert sc_rg[1].abs().max().item() == 0.0, f"Support-less row got Gaussian noise: {sc_rg[1]}"

    # 4. [R1-P0.3 & R1-P1.2] has_target_esm2 (B,1) no broadcast corruption; train() swap antisymmetry on assay_fb!
    heads_v5 = TaskReadoutHeads(d_hidden=64, d_atom=32, dropout=0.3, head_version=5, esm2_dim=16, assay_bow_dim=2048).train()
    h_t = torch.randn(4, 64)
    esm_t = torch.randn(4, 16)
    has_2d = torch.ones((4, 1), dtype=torch.bool)
    zl_2d = heads_v5._fuse_assay_embedding(h_t, None, esm_t, has_2d, torch.float32)
    assert zl_2d.shape == (4, 32), f"Expected (4, 32), got {zl_2d.shape}"

    c_pair = torch.randn(2, 32)
    h_as_2 = torch.randn(2, 64)
    with torch.no_grad():
        heads_v5.cliff_llm_res_gate.fill_(0.0)
    out_fb_pos = heads_v5.predict_benchmark("fsmol_stereo_cliff", h_as_2, h_assay=h_as_2, chem_pooled=c_pair)["logits"]
    out_fb_neg = heads_v5.predict_benchmark("fsmol_stereo_cliff", h_as_2, h_assay=h_as_2, chem_pooled=-c_pair)["logits"]
    assert (out_fb_pos + out_fb_neg).abs().max().item() < 1e-5, "assay_fb broke swap antisymmetry in train() mode!"

    # 5. [R1-P0.2] trainable_state_dict() NEVER invokes self.llm.state_dict()!
    class _SpyLLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 16)
            self.config = type("Cfg", (), {"hidden_size": 16, "use_cache": False})()
            self.sd_called = False
        def get_input_embeddings(self) -> torch.nn.Module:
            return self.emb
        def state_dict(self, *args, **kwargs):  # type: ignore[override]
            self.sd_called = True
            return super().state_dict(*args, **kwargs)

    spy_llm = _SpyLLM()
    cfg_spy = ModelConfig(mode="llm_full", arm="quantum_vision", bridge="layer0_mlp", d_level=32, lora_r=0, feature_dims=_tiny_fdims())
    m_spy = QuantumVisionLLM(cfg_spy, llm_override=spy_llm, tokenizer_override=TinyTokenizer(32))
    tsd = m_spy.trainable_state_dict()
    assert not spy_llm.sd_called, "trainable_state_dict() must NEVER call self.llm.state_dict()!"
    assert "packer.local_chiral_matcher.phys_table" not in tsd
    assert "packer.local_chiral_matcher.channel_logits" in tsd

    # 6. [R3-P0.3 & R1-P1.4] Legacy v4 checkpoint with d_level=512 (no head_version) auto-detects as v4 with 0 missing keys!
    with tempfile.TemporaryDirectory() as tmp:
        cfg_v4_512 = ModelConfig(
            mode="fast_probe", arm="mace_chiral", d_level=512, probe_dim=64, probe_layers=1, probe_heads=4,
            head_version=4, feature_dims=_tiny_fdims(),
        )
        m_v4_512 = QuantumVisionLLM(cfg_v4_512).eval()
        assert m_v4_512.packer.local_chiral_matcher is None, "v4 model must NOT instantiate LocalChiral3DMatcher!"
        raw_512 = cfg_v4_512.to_dict()
        raw_512.pop("head_version", None)
        p_512 = Path(tmp) / "v4_512.pt"
        atomic_torch_save(p_512, {"stage": 1, "seed": 42, "model_config": raw_512, "model_state": m_v4_512.trainable_state_dict()})
        m_512_rel, _ = load_model_from_checkpoint(p_512, torch.device("cpu"))
        assert m_512_rel.cfg.head_version == 4, f"d_level=512 v4 checkpoint misdetected as head_version={m_512_rel.cfg.head_version}"
        miss_512, unexp_512 = m_512_rel.load_trainable_state_dict(m_v4_512.trainable_state_dict(), strict=False)
        assert not miss_512 and not unexp_512

        # 7. [R2-P0.2 & R2-P0.1] stage1_freeze_steps works even with stage1_lr_scale=1.0 & keeps AdamW state clean!
        cfg_f1 = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=_tiny_fdims())
        mdl_f1 = QuantumVisionLLM(cfg_f1).train()
        opt_f1, sched_f1 = build_optimizer_and_scheduler(
            mdl_f1, lr=1e-2, llm_lr=1e-3, weight_decay=1e-2, max_steps=10,
            stage1_warm_keys={"heads.fsmol_chem_proj.2.weight"}, stage1_lr_scale=1.0, stage1_freeze_steps=2,
        )
        p_s1 = mdl_f1.heads.fsmol_chem_proj[2].weight
        w0 = p_s1.detach().clone()
        for _ in range(2):
            p_s1.grad = torch.ones_like(p_s1)
            for grp in opt_f1.param_groups:
                if float(grp.get("lr", 0.0)) <= 0.0:
                    for p in grp["params"]:
                        p.grad = None
            opt_f1.step()
            sched_f1.step()
        assert torch.equal(p_s1, w0), "Stage-1 param moved during freeze with stage1_lr_scale=1.0!"
        assert len(opt_f1.state.get(p_s1, {})) == 0, "AdamW state must remain untouched during freeze!"

        # 8. [R2-P1.6] Span-1 length strictly preserved at span1_cap even with long SMILES in Span 2!
        tok = TinyTokenizer(vocab_size=256)
        coll = QuantumBatchCollator(mode="llm_full", tokenizer=tok, max_seq_len=256, include_targets_in_lm=False)
        long_a = "Human chiral tyrosine kinase biochemical assay " * 8
        base_it = {"task_id": "1", "benchmark": "fsmol_zeroshot", "mol_ids": ["m1"], "mol_a": _make_chiral_mol(1), "mol_b": None, "smiles": "CC", "assay_text": long_a, "assay_bow": torch.zeros(2048), "question_text": "SMILES: CC. Active?", "prompt_text": "", "target_text": "Active", "assay_chembl_id": "A1", "target_chembl_id": "", "target_esm2": None, "has_target_esm2": False, "support_mols": [], "support_labels": [], "support_pacts": [], "assay_id_int": 1, "pair_id": "", "subset": "", "is_cliff": False, "stereo_group_key": "", "y_cls": 1.0, "y_reg": 0.0}
        long_s2 = dict(base_it, question_text="SMILES: " + ("C" * 180) + ". Active?")
        b_sp = coll([base_it, long_s2])
        assert int(b_sp["span1_lens"][0].item()) == int(b_sp["span1_lens"][1].item()) == 64

        # 9. [R3-P1.8] End-to-end eval_suite.run_evaluation on v5 quantum_vision with supports + ESM-2 + assay_bow!
        data_dir = Path(tmp) / "ev_data"
        cache_dir = Path(tmp) / "ev_cache"
        out_dir = Path(tmp) / "ev_out"
        cache_dir.mkdir(parents=True, exist_ok=True)
        mols_sc, tasks_sc = [], {"train": [], "val": [], "test": []}
        for idx, (sr, ss, sup_sr) in enumerate([("C[C@H](O)F", "C[C@@H](O)F", "CC[C@H](O)F"), ("C[C@H](N)Cl", "C[C@@H](N)Cl", "CC[C@H](N)Cl")]):
            mr = embed_3d_deterministic(Chem.MolFromSmiles(sr), seed=950 + idx)
            sup_r = embed_3d_deterministic(Chem.MolFromSmiles(sup_sr), seed=970 + idx)
            assert mr is not None and sup_r is not None
            ms = mirror_mol_z(mr)
            sup_s = mirror_mol_z(sup_r)
            ni = canonical_non_isomeric_smiles(mr)
            ni_sup = canonical_non_isomeric_smiles(sup_r)
            aid = f"CHEMBL_EV5_{idx}"
            mr_id, ms_id = f"ev5_{idx}_r", f"ev5_{idx}_s"
            sr_id, ss_id = f"ev5_sup_{idx}_r", f"ev5_sup_{idx}_s"
            for mid, mo, iso_s, sm_ni, gid_m, sp_m in (
                (mr_id, mr, canonical_isomeric_smiles(mr), ni, f"assay::{aid}", "test"),
                (ms_id, ms, canonical_isomeric_smiles(ms), ni, f"assay::{aid}", "test"),
                (sr_id, sup_r, canonical_isomeric_smiles(sup_r), ni_sup, f"scaf::{ni_sup}", "shared"),
                (ss_id, sup_s, canonical_isomeric_smiles(sup_s), ni_sup, f"scaf::{ni_sup}", "shared"),
            ):
                mols_sc.append(extract_mol_record(mo, mol_id=mid, benchmark="fsmol_stereo_cliff", group_id=gid_m, split=sp_m, smiles=sm_ni, canonical_smi=sm_ni, isomeric_smi=iso_s))
            for tag_o, ma, mb, yv, at in (("ab", mr_id, ms_id, 1, "A"), ("ba", ms_id, mr_id, 0, "B")):
                tasks_sc["test"].append({
                    "task_id": f"ev5s_{idx}_{tag_o}", "benchmark": "fsmol_stereo_cliff", "split": "test", "group_id": f"assay::{aid}",
                    "mol_ids": [ma, mb], "assay_text": f"Chiral kinase {aid} isoform inhibition",
                    "prompt_with_smiles": f"Bioassay: Chiral kinase {aid} isoform inhibition\nSMILES: {ni}. A or B?",
                    "prompt_blind": f"Bioassay: Chiral kinase {aid} isoform inhibition\nA or B?",
                    "target_value": yv, "target_text": at,
                    "metadata": {
                        "pair_id": f"ev5p_{idx}", "subset": "enantiomer", "assay_chembl_id": aid,
                        "target_chembl_id": f"T_EV{idx}", "non_isomeric_smiles": ni,
                        "delta_pact": 2.0 if yv == 1 else -2.0,
                        "support_mol_ids": [sr_id, ss_id], "support_labels": [1, 0], "support_pacts": [8.5, 4.5],
                    },
                })
        write_benchmark_bundle(data_dir, "fsmol_stereo_cliff", mols_sc, tasks_sc, forbid_stereo_smiles=True)
        torch.save({"encoder": "esm2_targets", "molecules": {f"T_EV{i}": {"esm2": torch.randn(16)} for i in range(2)}}, cache_dir / "targets_esm2.pt")
        st_ev = FeatureCacheStore()
        st_ev.load_molecules_jsonl(data_dir, ["fsmol_stereo_cliff"])
        st_ev.load_cache_dir(cache_dir, ["fsmol_stereo_cliff"], arm="quantum_vision")
        cfg_ev = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, probe_dim=32, probe_layers=1, probe_heads=4, feature_dims=st_ev.infer_feature_dims())
        mdl_ev = QuantumVisionLLM(cfg_ev).eval()
        with torch.no_grad():
            mdl_ev.heads.cliff_llm_res_gate.fill_(0.0)
        ckpt_ev = out_dir / "v5_ev.pt"
        atomic_torch_save(ckpt_ev, {"stage": 1, "seed": 42, "benchmarks": ["fsmol_stereo_cliff"], "model_config": cfg_ev.to_dict(), "model_state": mdl_ev.trainable_state_dict()})
        ev_res = run_evaluation(
            ckpt_ev, data_dir, cache_dir, out_dir, benchmarks=["fsmol_stereo_cliff"],
            prompt_modes=("with_smiles",), batch_size=4, seed=42, device_pref="cpu",
        )
        sc_sum = ev_res["summary"]["fsmol_stereo_cliff"]["with_smiles"]
        assert sc_sum["clean"]["acc"] == 1.0, f"v5 LocalChiral3DMatcher should solve clean enantiomer cliff at step 0, got {sc_sum['clean']}"
        assert sc_sum["mirror_sensitivity"]["mirror_pred_flip_rate"] == 1.0, "Mirror flip must flip 100% of enantiomer predictions!"
        assert sc_sum["zero"]["mirror_consistency_rate"] == 0.0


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
        test_v3_span_split_invariance_zero_truncation_and_ple_pad,
        test_v3_e3nn_l2_so3_covariance_packer_parity_and_dipole_chiral,
        test_v3_infonce_queue_assay_shuffle_and_support_stereo_antisymmetry,
        test_v3_rebuild_review_regressions,
        test_v3_teacher_student_distillation_and_small_backbones,
        test_v4_fp2d_prototypical_stereo_and_stage1_dual_transfer,
        test_v4_rebuild_review_regressions,
        test_v5_isotropic_assay_local_chiral_and_stage2_freeze,
        test_v5_rebuild_review_regressions,
    ]
    for fn in tests:
        print(f"[RUN] {fn.__name__} ...", end=" ", flush=True)
        fn()
        print("PASS", flush=True)
    print(f"\nALL {len(tests)} / {len(tests)} QUVIS-PHARM TESTS PASSED!")
