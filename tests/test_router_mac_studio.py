"""Comprehensive verification tests for QuVisRouter, trained chiral/optical serving,
Stage-1B -> Stage-2 cascade, Apple Silicon Mac Studio device handling, and local HTTP daemon.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pytest
import torch
import lightgbm as lgb

from quvis_pharm.model import ChemFeaturePacker, FeatureDims, ModelConfig
from quvis_pharm.pooling import FP2D_V6_DIM, AssayTfidfVectorizer
from quvis_pharm.router import QuVisRouter, create_http_daemon_server
from quvis_pharm.serve import (
    LiveMace3DEncoder,
    QuVisChiralEngine,
    QuVisStage2LLMEngine,
    build_chiral_mol_dict_from_smiles,
    classify_stereoisomer_pair,
    main as serve_main,
    resolve_model_bundle,
    resolve_serve_device,
)
from quvis_pharm.stage1_pretrain import Stage1DualEncoderModel


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [3 + (ord(c) % 97) for c in text] or [1]


class _FakeStage2Model(torch.nn.Module):
    """Lightweight deterministic stand-in for `QuantumVisionLLM` preserving exact forward/generate contracts."""

    def __init__(self, bow_dim: int = 128) -> None:
        super().__init__()
        self.cfg = ModelConfig(
            mode="llm_full",
            arm="quantum_vision",
            bridge="chem_deepstack",
            llm_name="fake-qwen3.5-9b",
            feature_dims=FeatureDims(assay_bow_dim=bow_dim, fp2d_dim=FP2D_V6_DIM),
        )
        self.tokenizer = _DummyTokenizer()
        self.heads = torch.nn.Linear(4, 1)
        self.cleared_count = 0
        self.last_generate_perturb_mode: Optional[str] = None
        self.last_span2_lens: Optional[List[int]] = None

    def clear_bridge_context(self) -> None:
        self.cleared_count += 1

    def forward(
        self,
        batch: Dict[str, Any],
        perturb_mode: str = "none",
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        bm = batch["benchmarks"][0]
        B = len(batch["mol_a"])
        sign_m = -1.0 if mirror_flip else 1.0
        sign_s = -1.0 if swap_pairs else 1.0
        if bm == "fsmol_zeroshot":
            logits = torch.linspace(1.2, -0.4, steps=B, dtype=torch.float32)
            pact = torch.linspace(1.0, 0.2, steps=B, dtype=torch.float32)
            return {
                "preds_by_benchmark": {
                    "fsmol_zeroshot": {
                        "indices": list(range(B)),
                        "logits": logits,
                        "pact": pact,
                    }
                }
            }
        if bm == "fsmol_stereo_cliff":
            val = 0.85 * sign_m * sign_s
            return {
                "preds_by_benchmark": {
                    "fsmol_stereo_cliff": {
                        "indices": list(range(B)),
                        "logits": torch.full((B,), val, dtype=torch.float32),
                        "delta_pact": torch.full((B,), 0.6 * sign_m * sign_s, dtype=torch.float32),
                    }
                }
            }
        if bm == "chidek_optical":
            val = 1.15 * sign_m
            return {
                "preds_by_benchmark": {
                    "chidek_optical": {
                        "indices": list(range(B)),
                        "logits": torch.full((B,), val, dtype=torch.float32),
                    }
                }
            }
        return {"preds_by_benchmark": {}}

    def generate_text(
        self,
        batch: Dict[str, Any],
        perturb_mode: str = "none",
        max_new_tokens: int = 64,
        do_sample: bool = False,
        **kwargs: Any,
    ) -> List[str]:
        self.last_generate_perturb_mode = perturb_mode
        if batch.get("span2_lens") is not None:
            self.last_span2_lens = [int(x) for x in batch["span2_lens"].tolist()]
        B = len(batch["mol_a"])
        bm = batch["benchmarks"][0]
        if bm == "fsmol_zeroshot":
            return ["<answer>Active</answer>" for _ in range(B)]
        if bm == "fsmol_stereo_cliff":
            return ["<answer>A</answer>" for _ in range(B)]
        if bm == "chidek_optical":
            return ["<answer>+</answer>" for _ in range(B)]
        return [f"Grounded 3D explanation for {batch['smiles'][i] or 'query'}." for i in range(B)]


def _build_synthetic_bundle(root: Path, *, layout: str = "hf") -> Path:
    """Create a complete realistic v6.2 checkpoint bundle (2 folds + Stage-1B + warmstart + TF-IDF + stats)."""
    torch.manual_seed(42)
    np.random.seed(42)

    bow_dim = 128
    d_hidden = 32
    fdims = FeatureDims(
        mace_l0=16,
        mace_l1=16,
        mace_l2=16,
        mace_l0_final=16,
        aimnet_aim=16,
        unimol_atom=16,
        unimol_mol=16,
        unimol_pool_dim=32,
        fp2d_dim=FP2D_V6_DIM,
        has_fp2d=True,
        assay_bow_dim=bow_dim,
        has_assay_bow=True,
        assay_bio_dim=32,
        has_assay_bio=True,
        target_esm2_dim=32,
        has_target_esm2=True,
        has_unimol=False,
        has_mace_l0=True,
        has_mace_l1=True,
        has_mace_l2=True,
        has_mace_final=True,
        has_rho_l0=False,
        has_rho_l1=False,
        has_rho_l2=False,
        has_aimnet=False,
        has_forces=False,
        has_dipole=False,
        has_pooled_quantum=True,
    )
    cfg = ModelConfig(
        mode="llm_full",
        arm="quantum_vision",
        bridge="chem_deepstack",
        llm_name="fake-qwen3.5-9b",
        d_level=32,
        d_dual=32,
        head_version=6,
        feature_dims=fdims,
    )

    arm_root = root / "quantum_vision_s42" if layout == "colab" else root
    s1_dir = arm_root / "stage1_v6_5fold"

    for k in range(2):
        f_state = s1_dir / f"fold_{k}" / "state"
        f_state.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(100 + k)
        m = Stage1DualEncoderModel(cfg, d_hidden=d_hidden)
        with torch.no_grad():
            m.heads.chidek_llm_res_gate.zero_()
            if getattr(m.heads, "cliff_local_scales", None) is not None:
                m.heads.cliff_local_scales.fill_(1.5)
        reflib = {
            "z_c_0e": torch.nn.functional.normalize(torch.randn(64, 32), dim=-1),
            "u_2d": torch.nn.functional.normalize(torch.randn(64, 32), dim=-1),
            "u_3d": torch.nn.functional.normalize(torch.randn(64, 32), dim=-1),
            "has_3d": torch.ones(64),
        }
        torch.save(
            {
                "model_config": cfg.to_dict(),
                "d_hidden": d_hidden,
                "model_state": m.state_dict(),
                "reflib": reflib,
            },
            f_state / "best.pt",
        )

    ws_path = (
        arm_root / "stage1_warmstart" / "state" / "best.pt"
        if layout == "colab"
        else arm_root / "quvis_pharm_stage1_warmstart.pt"
    )
    ws_path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(777)
    m_ws = Stage1DualEncoderModel(cfg, d_hidden=d_hidden)
    with torch.no_grad():
        m_ws.heads.chidek_llm_res_gate.zero_()
        if getattr(m_ws.heads, "cliff_local_scales", None) is not None:
            m_ws.heads.cliff_local_scales.fill_(1.5)
    torch.save({"model_config": cfg.to_dict(), "d_hidden": d_hidden, "model_state": m_ws.state_dict()}, ws_path)

    rng = np.random.RandomState(42)
    X_tr = rng.randn(40, 84).astype(np.float32)
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 18] > 0.0).astype(np.float32)
    rank_strs, bce_strs, cca_projs = [], [], []
    for k in range(2):
        ds_r = lgb.Dataset(X_tr, label=y_tr, group=[20, 20])
        m_r = lgb.train({"objective": "lambdarank", "num_leaves": 7, "min_data_in_leaf": 2, "verbosity": -1, "num_threads": 1}, ds_r, num_boost_round=4)
        ds_b = lgb.Dataset(X_tr, label=y_tr)
        m_b = lgb.train({"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 2, "verbosity": -1, "num_threads": 1}, ds_b, num_boost_round=4)
        rank_strs.append(m_r.model_to_string())
        bce_strs.append(m_b.model_to_string())
        cca_projs.append(
            {
                "Wc": torch.randn(FP2D_V6_DIM, 64) * 0.02,
                "Wa": torch.randn(bow_dim, 64) * 0.02,
                "mu_c": torch.zeros(FP2D_V6_DIM),
                "stream_means": {"bow": torch.zeros(bow_dim)},
                "ref_vc": torch.randn(32, 64) * 0.05,
            }
        )
    s1b_path = (
        arm_root / "stage1b_lgbm" / "stage1b_bundle.pt"
        if layout == "colab"
        else arm_root / "stage1b_bundle.pt"
    )
    s1b_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "calibration": {"w_rank": 0.9, "w_bce": 0.0, "beta_cal": 0.25, "b_cal": 0.1, "gamma_chiral": 0.0},
            "lgb_rank_models": rank_strs,
            "lgb_bce_models": bce_strs,
            "outer_cca_projectors": cca_projs,
        },
        s1b_path,
    )

    s2_path = (
        arm_root / "stage2_sft" / "state" / "best.pt"
        if layout == "colab"
        else arm_root / "quvis_pharm_stage2_trainable.pt"
    )
    s2_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": cfg.to_dict(), "step": 1600}, s2_path)

    # Fit AssayTfidfVectorizer properly (classmethod returning fitted vectorizer!)
    vec = AssayTfidfVectorizer.fit(
        [
            "Inhibition of human BACE1 beta-secretase enzymatic activity FRET assay",
            "Adrenergic receptor binding chiral selectivity IC50 assay",
            "Inhibition of COX-2 cyclooxygenase activity in human cells",
        ],
        dim=bow_dim,
    )
    torch.save(vec.state_dict(), root / "assay_tfidf_4096.pt")
    # Non-zero physchem median/scale to regression-test invalid SMILES zero-leak!
    torch.save(
        {
            "physchem_median": torch.full((32,), 2.5, dtype=torch.float32),
            "physchem_scale": torch.full((32,), 0.8, dtype=torch.float32),
            "dim": FP2D_V6_DIM,
        },
        root / "fp2d_v6_physchem_stats.pt",
    )
    return root


def test_bundle_resolution_hf_and_colab_layouts(tmp_path: Path) -> None:
    hf_root = _build_synthetic_bundle(tmp_path / "hf_snap", layout="hf")
    b_hf = resolve_model_bundle(bundle_dir=hf_root)
    s_hf = b_hf.to_summary_dict()
    assert s_hf["has_stage1_5fold"] is True
    assert s_hf["has_stage1b_bundle"] is True
    assert s_hf["has_stage1_warmstart"] is True
    assert s_hf["has_stage2_llm"] is True
    assert s_hf["has_tfidf"] is True
    assert s_hf["has_fp2d_stats"] is True

    colab_root = _build_synthetic_bundle(tmp_path / "colab_run", layout="colab")
    b_col = resolve_model_bundle(bundle_dir=colab_root)
    s_col = b_col.to_summary_dict()
    assert s_col["has_stage1_5fold"] is True
    assert s_col["has_stage1b_bundle"] is True
    assert s_col["has_stage1_warmstart"] is True
    assert s_col["has_stage2_llm"] is True


def test_mac_studio_portable_device_mps_fp16_safety_and_4bit_guard() -> None:
    dev_t1, dt_t1 = resolve_serve_device("auto", workload="tier1")
    assert dt_t1 == "fp32"
    if not torch.cuda.is_available():
        assert dev_t1.type == "cpu"

    dev_s2, dt_s2 = resolve_serve_device("auto", workload="stage2_llm")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and not torch.cuda.is_available():
        assert dev_s2.type == "mps"
        assert dt_s2 in ("bf16", "fp16")
        # Live Apple Silicon Metal linear smoke test in bf16 AND fp16 with matching bias dtype (no SIGABRT!)
        for td in (torch.bfloat16, torch.float16):
            lin = torch.nn.Linear(8, 8, bias=True, device=dev_s2, dtype=td)
            x = torch.randn(2, 8, device=dev_s2, dtype=td)
            y = lin(x)
            assert y.dtype == td and torch.isfinite(y).all()

    eng = QuVisStage2LLMEngine(device_pref="cpu", load_in_4bit=True)
    assert eng.load_in_4bit is False


def test_2d_stereoisomer_classifier_and_mace_geometry_cache_key() -> None:
    # P1 #5: 2D classifier WITHOUT sdf_a MUST distinguish enantiomers, diastereomers, and racemic_vs_defined!
    rel_en, is_en = classify_stereoisomer_pair("C[C@H](O)[C@H](C)NC", "C[C@@H](O)[C@@H](C)NC")
    assert rel_en == "enantiomer" and is_en is True

    rel_di, is_di = classify_stereoisomer_pair("C[C@H](O)[C@H](C)NC", "C[C@H](O)[C@@H](C)NC")
    assert rel_di == "diastereomer" and is_di is False

    rel_rac, is_rac = classify_stereoisomer_pair("CC(O)c1ccccc1", "C[C@H](O)c1ccccc1")
    assert rel_rac == "racemic_vs_defined" and is_rac is False

    # P0 #3: LiveMace3DEncoder cache key MUST differentiate mirrored & different conformer coords of the same SMILES!
    md_a, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)[C@H](C)NC", num_confs=3, seed=42, mirror_z=False)
    md_m, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)[C@H](C)NC", num_confs=3, seed=42, mirror_z=True)
    md_s2, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)[C@H](C)NC", num_confs=3, seed=99, mirror_z=False)
    k_a = LiveMace3DEncoder._geom_cache_key(md_a)
    k_m = LiveMace3DEncoder._geom_cache_key(md_m)
    k_s2 = LiveMace3DEncoder._geom_cache_key(md_s2)
    assert k_a != k_m, "Mirror conformer collided with clean conformer in MACE cache!"
    assert k_a != k_s2, "Different conformer seed collided in MACE cache!"
    # Also confirm serving mol_dicts have empty mol_id (prevents LocalChiral3DMatcherV2 daemon cache leak!)
    assert md_a["mol_id"] == ""


def test_unified_router_all_tasks_cascade_invalid_smiles_and_memory_guards(tmp_path: Path) -> None:
    snap = _build_synthetic_bundle(tmp_path / "snap", layout="hf")
    bundle = resolve_model_bundle(bundle_dir=snap)
    fake_llm = _FakeStage2Model(bow_dim=128)

    router = QuVisRouter(
        bundle=bundle,
        enable_stage2_llm=True,
        device_pref="cpu",
        stage2_model_override=fake_llm,
    )

    # Zero duplicate RAM: screen_engine & chiral_engine share exact fold_model instances!
    assert len(router.screen_engine.fold_models) == 2
    assert len(router.chiral_engine.fold_models) == 2
    assert router.screen_engine.fold_models[0] is router.chiral_engine.fold_models[0]
    assert router.chiral_engine.warmstart_model is not None

    # P0 #4: Invalid SMILES MUST be flagged valid_smiles=False, ranked last, and skipped cleanly in cascade!
    r_inv = router.route(
        {
            "assay_text": "Inhibition of human BACE1 beta-secretase",
            "smiles": [
                "NOT_A_VALID_SMILES_XYZ",
                "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
                "CC(=O)Oc1ccccc1C(=O)O",
            ],
            "cascade_top_k": 2,
            "generate_rationale": True,
        }
    )
    assert r_inv["routing_decision"]["selected_task"] == "cascade"
    assert r_inv["routing_decision"]["cascade_applied"] is True
    assert r_inv["ranked"][-1]["smiles"] == "NOT_A_VALID_SMILES_XYZ"
    assert r_inv["ranked"][-1]["valid_smiles"] is False
    assert "stage2_pred_pact" in r_inv["ranked"][0]
    assert "stage2_pred_pact" in r_inv["ranked"][1]
    assert "stage2_pred_pact" not in r_inv["ranked"][-1]
    assert r_inv["ranked"][0]["stage2_generation"] == "<answer>Active</answer>"

    # P1 #5: Racemic + defined pair MUST NOT be hijacked from `screen` into `compare`!
    r_rac = router.route(
        {
            "assay_text": "Inhibition of BACE1",
            "smiles": ["CC(O)c1ccccc1", "C[C@H](O)c1ccccc1"],
        }
    )
    assert r_rac["routing_decision"]["selected_task"] == "screen"

    # P0 #2: Enantiomer pair WITHOUT support_smiles MUST NOT fabricate eutomer "A" or VERIFIED badge!
    r_nosup = router.route(
        {
            "assay_text": "Adrenergic receptor binding chiral selectivity",
            "smiles": ["C[C@H](O)[C@H](C)NC", "C[C@@H](O)[C@@H](C)NC"],
            "num_confs": 3,
        }
    )
    assert r_nosup["routing_decision"]["selected_task"] == "compare"
    assert "enantiomer" in r_nosup["routing_decision"]["routing_reason"]
    assert r_nosup["result"]["preferred_eutomer"] == "TIE_NEED_SUPPORTS"
    assert r_nosup["result"]["prob_a_gt_b"] == 0.5
    assert r_nosup["result"]["score_clean"] == 0.0
    assert r_nosup["result"]["mirror_flip_trust_badge"] == "NEEDS_SUPPORTS_FOR_EUTOMER_SIGN"
    assert r_nosup["result"]["trained_models_loaded"] == 0
    assert r_nosup["result"]["geometric_chirality_divergence_q_shell"] > 0.0

    # Enantiomer pair WITH supports -> trained 5-fold enantiomer specialist + verified P=-I mirror flip!
    r_en = router.route(
        {
            "assay_text": "Adrenergic receptor binding chiral selectivity",
            "smiles": ["C[C@H](O)[C@H](C)NC", "C[C@@H](O)[C@@H](C)NC"],
            "support_smiles": [("C[C@H](O)c1ccccc1", 1), ("C[C@@H](O)c1ccccc1", 0)],
            "num_confs": 3,
        }
    )
    assert r_en["routing_decision"]["selected_task"] == "compare"
    assert r_en["result"]["relation"] == "enantiomer"
    assert "stage1_5fold_enantiomer_specialist" in r_en["result"]["specialist_used"]
    assert r_en["result"]["trained_models_loaded"] == 2
    assert r_en["result"]["mirror_flip_trust_badge"] == "VERIFIED_3D_SE3_CHIRAL"
    assert r_en["result"]["swap_antisymmetry_error"] < 1e-4

    # Diastereomer pair -> warmstart+5fold AND Stage-2 corroboration!
    r_di = router.route(
        {
            "assay_text": "Adrenergic receptor binding chiral selectivity",
            "smiles": ["C[C@H](O)[C@H](C)NC", "C[C@H](O)[C@@H](C)NC"],
            "support_smiles": [("C[C@H](O)c1ccccc1", 1), ("C[C@@H](O)c1ccccc1", 0)],
            "num_confs": 3,
        }
    )
    assert r_di["routing_decision"]["selected_task"] == "compare"
    assert r_di["result"]["relation"] == "diastereomer"
    assert "stage1_warmstart_plus_5fold_diastereomer" in r_di["result"]["specialist_used"]
    assert "stage2_corroboration" in r_di["result"]
    assert r_di["routing_decision"]["cascade_applied"] is True

    # P1 #6: Molecule-free `explain` MUST pass perturb_mode="zero" (zero phantom ChemDeepStack tokens!)
    r_ex_empty = router.route({"question": "What does RefLib-Z measure?"})
    assert r_ex_empty["routing_decision"]["selected_task"] == "explain"
    assert fake_llm.last_generate_perturb_mode == "zero"
    # Verify real ChemFeaturePacker zeroes completely under perturb_mode="zero"!
    packer = ChemFeaturePacker(arm="quantum_vision", feature_dims=FeatureDims(fp2d_dim=FP2D_V6_DIM), d_level=32, d_dual=32, head_version=6)
    pkt_zero = packer(mol_a_list=[{"mol_id": "", "smiles": ""}], device=torch.device("cpu"), perturb_mode="zero")
    assert pkt_zero.is_zeroed is True
    assert float(pkt_zero.level_0.abs().max().item()) == 0.0

    # Grounded `explain` with real molecules -> perturb_mode="none" + Stage-1B & Chiral evidence!
    r_ex = router.route(
        {
            "question": "Why is isomer A preferred over isomer B on this receptor?",
            "assay_text": "Adrenergic receptor binding chiral selectivity",
            "smiles": ["C[C@H](O)[C@H](C)NC", "C[C@@H](O)[C@@H](C)NC"],
            "support_smiles": [("C[C@H](O)c1ccccc1", 1), ("C[C@@H](O)c1ccccc1", 0)],
        }
    )
    assert r_ex["routing_decision"]["selected_task"] == "explain"
    assert r_ex["routing_decision"]["cascade_applied"] is True
    assert fake_llm.last_generate_perturb_mode == "none"
    assert "tier1_screening" in r_ex["quantitative_evidence"]
    assert "tier2_chiral" in r_ex["quantitative_evidence"]
    assert "Grounded 3D explanation" in r_ex["answer"]

    # P1 #7: Server-side `enable_stage2_llm=False` guard CANNOT be bypassed by request payloads!
    router_no_s2 = QuVisRouter(bundle=bundle, enable_stage2_llm=False, device_pref="cpu")
    r_blocked = router_no_s2.route(
        {
            "task": "potency",
            "use_stage2": True,
            "assay_text": "Inhibition of BACE1",
            "smiles": ["CC(=O)Oc1ccccc1C(=O)O"],
        }
    )
    assert r_blocked["routing_decision"]["cascade_applied"] is False
    assert router_no_s2.stage2_engine.is_loaded is False

    # Unload Stage-2 frees reference cleanly
    router.unload_stage2()
    assert router.stage2_engine.is_loaded is False


def test_optical_rotation_honest_mace_guard_no_wasted_llm_load_and_exact_parity_flip(tmp_path: Path) -> None:
    snap = _build_synthetic_bundle(tmp_path / "opt_snap", layout="hf")
    bundle = resolve_model_bundle(bundle_dir=snap)

    # P1 #8: QuVisStage2LLMEngine.predict_optical_rotation without MACE MUST NOT trigger preload()!
    preload_called = False
    s2_eng = QuVisStage2LLMEngine(checkpoint_path=bundle.stage2_checkpoint, device_pref="cpu")
    orig_preload = s2_eng.preload

    def _spy_preload() -> bool:
        nonlocal preload_called
        preload_called = True
        return orig_preload()

    s2_eng.preload = _spy_preload  # type: ignore[method-assign]
    r_s2_nomace = s2_eng.predict_optical_rotation("C[C@H](O)c1ccccc1", num_confs=3)
    assert r_s2_nomace["predicted_sign"] == "UNAVAILABLE"
    assert r_s2_nomace["mirror_flip_trust_badge"] == "NEEDS_MACE_3D_IRREPS"
    assert preload_called is False, "Stage-2 LLM preload() was called even though MACE irreps were missing!"

    ch = QuVisChiralEngine(
        stage1_dir=bundle.stage1_dir,
        stage1_warmstart=bundle.stage1_warmstart,
        tfidf_path=bundle.tfidf_path,
        fp2d_meta_path=bundle.fp2d_meta_path,
        device_pref="cpu",
    )

    res_no_mace = ch.predict_optical_rotation("C[C@H](O)c1ccccc1", num_confs=3)
    assert res_no_mace["predicted_sign"] == "UNAVAILABLE"
    assert res_no_mace["mirror_flip_trust_badge"] == "NEEDS_MACE_3D_IRREPS"
    assert res_no_mace["has_live_mace"] is False

    mol_d, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)c1ccccc1", num_confs=3)
    n_atoms = int(mol_d["z"].shape[0])
    torch.manual_seed(99)
    mol_d["mace_l0"] = torch.randn(n_atoms, 16)
    mol_d["mace_l1"] = torch.randn(n_atoms, 16, 3)
    mol_d["mace_l2"] = torch.randn(n_atoms, 16, 5)
    mol_d["mace_l0_final"] = torch.randn(n_atoms, 16)
    mol_d["energy"] = torch.tensor(-12.3)
    mol_d["forces_norm"] = torch.zeros(n_atoms)

    res_mace = ch.predict_optical_rotation("C[C@H](O)c1ccccc1", mol_dict_override=mol_d)
    assert res_mace["has_live_mace"] is True
    assert res_mace["predicted_sign"] in ("+", "-")
    assert res_mace["predicted_sign_mirror_P_neg_I"] != res_mace["predicted_sign"]
    assert res_mace["parity_antisymmetry_error"] < 1e-4
    assert res_mace["mirror_flip_trust_badge"] == "VERIFIED_3D_QUANTUM_OPTICAL"


def test_autonomous_http_daemon_validation_and_cli_route(tmp_path: Path) -> None:
    snap = _build_synthetic_bundle(tmp_path / "daemon_snap", layout="hf")
    bundle = resolve_model_bundle(bundle_dir=snap)
    router = QuVisRouter(
        bundle=bundle,
        enable_stage2_llm=True,
        device_pref="cpu",
        stage2_model_override=_FakeStage2Model(bow_dim=128),
    )

    srv = create_http_daemon_server(router, host="127.0.0.1", port=0)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # GET /health
        with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["tier1_screen"]["has_stage1b_lgbm_cca"] is True

        # POST /route (string smiles normalized safely — never char-iterated into ['C','C','O']!)
        p_str = json.dumps({"assay_text": "Inhibition of BACE1", "smiles": "CCO"}).encode("utf-8")
        req_s = urllib.request.Request(f"{base}/route", data=p_str, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req_s, timeout=10) as resp:
            body_s = json.loads(resp.read().decode("utf-8"))
            assert body_s["n_compounds"] == 1
            assert body_s["ranked"][0]["smiles"] == "CCO"

        # POST /route (cascade)
        payload = json.dumps(
            {
                "assay_text": "Inhibition of BACE1",
                "smiles": ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1"],
                "cascade_top_k": 1,
            }
        ).encode("utf-8")
        req = urllib.request.Request(f"{base}/route", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["routing_decision"]["cascade_applied"] is True
            assert "stage2_pred_pact" in body["ranked"][0]

        # POST /unload_stage2
        req_u = urllib.request.Request(f"{base}/unload_stage2", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req_u, timeout=5) as resp:
            assert resp.status == 200
            u_body = json.loads(resp.read().decode("utf-8"))
            assert u_body["tier2_stage2_llm"]["loaded"] is False

        # HTTP 400 (NOT 500!) on client validation errors (empty smiles, out-of-bounds num_confs, bad JSON)
        for bad_body in (b"{bad json", json.dumps({"task": "screen", "assay_text": "BACE1", "smiles": []}).encode("utf-8"), json.dumps({"task": "compare", "smiles_a": "CCO", "num_confs": 0}).encode("utf-8")):
            req_bad = urllib.request.Request(f"{base}/route", data=bad_body, headers={"Content-Type": "application/json"}, method="POST")
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_bad, timeout=5)
            assert exc_info.value.code == 400
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)

    # CLI `route` JSON-in / JSON-out smoke check
    req_file = tmp_path / "req.json"
    out_file = tmp_path / "out.json"
    req_file.write_text(
        json.dumps(
            {
                "assay_text": "Adrenergic receptor binding",
                "smiles": ["C[C@H](O)[C@H](C)NC", "C[C@@H](O)[C@@H](C)NC"],
                "support_smiles": [["C[C@H](O)c1ccccc1", 1], ["C[C@@H](O)c1ccccc1", 0]],
                "num_confs": 3,
            }
        ),
        encoding="utf-8",
    )
    rc = serve_main(["route", "--bundle-dir", str(snap), "--device", "cpu", "--json-in", str(req_file), "--out", str(out_file)])
    assert rc == 0
    cli_res = json.loads(out_file.read_text(encoding="utf-8"))
    assert cli_res["routing_decision"]["selected_task"] == "compare"
    assert cli_res["result"]["mirror_flip_trust_badge"] == "VERIFIED_3D_SE3_CHIRAL"
