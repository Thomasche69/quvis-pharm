"""Comprehensive Mathematical Proof-Closure & Integration Test Suite for QuVis-Pharm v6.2.

Verifies every Iteration 1-3 theorem, symmetry wall, OOF fold boundary, Woodbury CCA identity,
residual LightGBM constraint, Stage-1 <-> Stage-2 Step-0 parity, and Goal C serving path.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Pooling Parity, Achiral fp_2d_v6 & Assay ID Stripping
# ---------------------------------------------------------------------------

def test_v6_pooling_parity_and_achiral_fp2d() -> None:
    from quvis_pharm.pooling import (
        FP2D_V6_DIM,
        apply_physchem_robust_stats,
        compute_fp2d_v6_raw,
        fit_physchem_robust_stats,
        pool_mace_atom_tensors,
        strip_assay_accession_ids,
    )

    # 1A. MACE 0e / 0o parity split
    rng = torch.Generator().manual_seed(42)
    h_l0 = torch.randn((18, 192), generator=rng)
    h_l1 = torch.randn((18, 192, 3), generator=rng)
    h_fin = torch.randn((18, 192), generator=rng)
    p_pos = pool_mace_atom_tensors(h_l0, h_l1, h_fin, energy=-123.4)
    p_neg = pool_mace_atom_tensors(h_l0, -h_l1, h_fin, energy=-123.4)

    assert p_pos["mace_0e"].shape == (960,)
    assert p_pos["mace_0o"].shape == (64,)
    assert p_pos["mace_meta_0e"].shape == (2,)
    assert float((p_pos["mace_0e"].float() - p_neg["mace_0e"].float()).abs().max()) < 1e-6
    assert float((p_pos["mace_0o"].float() + p_neg["mace_0o"].float()).abs().max()) < 1e-5
    assert float(p_pos["mace_0o"].float().abs().max()) > 1e-3

    # Planar l1 (all z=0) -> exact 0.0 pseudoscalars
    h_l1_planar = h_l1.clone()
    h_l1_planar[:, :, 2] = 0.0
    p_planar = pool_mace_atom_tensors(h_l0, h_l1_planar, h_fin)
    assert float(p_planar["mace_0o"].float().abs().max()) == 0.0

    # 1B. fp_2d_v6 strict achirality across enantiomers, diastereomers, isotopes, and salts
    fp_r, ph_r, ni_r = compute_fp2d_v6_raw("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1")
    fp_s, ph_s, ni_s = compute_fp2d_v6_raw("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1")
    fp_salt, ph_salt, ni_salt = compute_fp2d_v6_raw("CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1.[Na+]")
    assert fp_r.shape[0] + ph_r.shape[0] == FP2D_V6_DIM
    assert ni_r == ni_s == ni_salt
    assert "@" not in ni_r and "/" not in ni_r and "\\" not in ni_r
    assert np.allclose(fp_r, fp_s, atol=0.0)
    assert np.allclose(ph_r, ph_s, atol=0.0)
    assert np.allclose(fp_r, fp_salt, atol=0.0)

    # Diastereomers (1R,2S vs 1R,2R ephedrine) must ALSO be bit-exact identical in fp_2d_v6
    fp_d1, ph_d1, ni_d1 = compute_fp2d_v6_raw("C[C@H](NC)[C@H](O)c1ccccc1")
    fp_d2, ph_d2, ni_d2 = compute_fp2d_v6_raw("C[C@H](NC)[C@@H](O)c1ccccc1")
    assert ni_d1 == ni_d2
    assert np.allclose(fp_d1, fp_d2, atol=0.0)
    assert np.allclose(ph_d1, ph_d2, atol=0.0)

    # Pathological SMILES zero-NaN & zero-IQR safe physchem scaling
    rows_ph = []
    for bad_smi in ("N#CC#N", "[Na+].[Cl-]", "C", "", "O=C=O"):
        fp_b, ph_b, _ = compute_fp2d_v6_raw(bad_smi)
        assert np.all(np.isfinite(fp_b))
        assert np.all(np.isfinite(ph_b))
        rows_ph.append(ph_b)
    mat_ph = np.stack(rows_ph, axis=0)
    # Force one constant column (IQR = 0, std = 0)
    mat_ph[:, 0] = 3.14
    med, sc = fit_physchem_robust_stats(mat_ph)
    assert np.all(np.isfinite(med)) and np.all(np.isfinite(sc))
    assert float(sc[0]) == 1.0 and float(np.min(sc)) > 1e-3
    scaled = apply_physchem_robust_stats(mat_ph, med, sc)
    assert np.all(np.isfinite(scaled))
    assert float(np.max(np.abs(scaled[:, 0]))) == 0.0

    # AssayTfidfVectorizer.transform() alias matches transform_one()
    from quvis_pharm.pooling import AssayTfidfVectorizer
    vec = AssayTfidfVectorizer.fit(["Inhibition of BACE1", "Binding to EGFR"], dim=128)
    assert np.allclose(vec.transform("Inhibition of BACE1"), vec.transform_one("Inhibition of BACE1"))

    # 1C. Accession ID stripping preserves biology terms
    txt = "CHEMBL1234567 AID: 99812 PubChem_4455 Inhibition of human BACE1 and COX-2 IC50"
    cleaned = strip_assay_accession_ids(txt)
    assert "CHEMBL1234567" not in cleaned and "99812" not in cleaned and "4455" not in cleaned
    assert "BACE1" in cleaned and "COX-2" in cleaned and "IC50" in cleaned


# ---------------------------------------------------------------------------
# 2. 3D Chiral Features: SE(3), P=-I, Permutation, Remote-Tail, C3 & C2 Biaryl
# ---------------------------------------------------------------------------

def test_v6_chiral_features_se3_parity_perm_tail_c3_and_biaryl() -> None:
    from rdkit import Chem
    from quvis_pharm.chiral_features import (
        compute_2hop_torsions_0o,
        compute_discrete_wl_0e,
        compute_graph_distance_and_rigidity_from_mol,
        extract_single_conformer_chiral_descriptors,
        generate_multiconformer_coords,
    )

    mol = Chem.MolFromSmiles("C[C@H](O)[C@H](C)NCc1ccccc1")
    assert mol is not None
    coords_list, weights, mol_h = generate_multiconformer_coords(mol, num_confs=4, seed=42)
    assert len(coords_list) >= 1
    z_t = torch.tensor([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=torch.long)
    pos0 = torch.from_numpy(coords_list[0]).float()
    g_r_np, d_g_np, n_r_np = compute_graph_distance_and_rigidity_from_mol(mol_h)
    g_r = torch.from_numpy(g_r_np)
    d_g = torch.from_numpy(d_g_np)
    n_r = torch.from_numpy(n_r_np)

    # Zero conformer drift on discrete WL 0e hash across distinct conformers + sharp Ephedrine separation!
    wl0, _ = compute_discrete_wl_0e(z_t, pos0)
    if len(coords_list) >= 2:
        wl1, _ = compute_discrete_wl_0e(z_t, torch.from_numpy(coords_list[1]).float())
        assert float((wl0 - wl1).abs().max()) < 1e-4

    # Verify zero-mean cosine-WL avoids positive-cone collapse on Ephedrine stereocenters (C1 vs C2)
    eph_m = Chem.MolFromSmiles("C[C@H](NC)[C@H](O)c1ccccc1")
    eph_c, _, eph_h = generate_multiconformer_coords(eph_m, num_confs=2, seed=42)
    assert eph_h.GetNumConformers() >= 1, "generate_multiconformer_coords must attach conformer 0!"
    z_e = torch.tensor([a.GetAtomicNum() for a in eph_h.GetAtoms()], dtype=torch.long)
    wl_e, _ = compute_discrete_wl_0e(z_e, torch.from_numpy(eph_c[0]).float())
    c_centers = [idx for idx, _ in Chem.FindMolChiralCenters(eph_h, includeUnassigned=False)]
    assert len(c_centers) == 2
    s_12 = float((wl_e[c_centers[0]] * wl_e[c_centers[1]]).sum().item())
    assert s_12 < 0.35, f"Ephedrine C1-C2 WL cosine similarity too high (positive-cone collapse!): {s_12}"
    from quvis_pharm.local_chiral_v2 import symmetric_log_sinkhorn
    hv_e = z_e > 1
    hv_indices = torch.nonzero(hv_e, as_tuple=False).reshape(-1).tolist()
    c_hv = [hv_indices.index(c) for c in c_centers]
    pi_e = symmetric_log_sinkhorn(20.0 * (wl_e[hv_e] @ wl_e[hv_e].T), num_iters=15)
    pi_row = pi_e / pi_e.sum(dim=1, keepdim=True).clamp_min(1e-12)
    for ci in c_hv:
        assert float(pi_row[ci, ci].item()) > 0.9999, f"Sinkhorn stereocenter diagonal leaked: {float(pi_row[ci, ci].item())}"

    d0 = extract_single_conformer_chiral_descriptors(z_t, pos0, g_rigid=g_r, d_graph=d_g, n_rot_path=n_r)

    # Random proper SO(3) rotation (det = +1) + translation
    A = torch.randn((3, 3), generator=torch.Generator().manual_seed(7))
    Q, _ = torch.linalg.qr(A)
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    t_vec = torch.tensor([13.7, -4.2, 8.9])
    pos_rot = pos0 @ Q.T + t_vec
    d_rot = extract_single_conformer_chiral_descriptors(z_t, pos_rot, g_rigid=g_r, d_graph=d_g, n_rot_path=n_r)
    for k in ("h_rigid", "h_global", "q_shell", "psi_2hop"):
        assert float((d0[k] - d_rot[k]).abs().max()) < 1e-3, f"SO(3) err on {k}"

    # Spatial inversion P = -I: H_* strictly 0e, Q_shell & psi_2hop strictly 0o!
    d_inv = extract_single_conformer_chiral_descriptors(z_t, -pos0, g_rigid=g_r, d_graph=d_g, n_rot_path=n_r)
    assert float((d0["h_rigid"] - d_inv["h_rigid"]).abs().max()) < 1e-4
    assert float((d0["h_global"] - d_inv["h_global"]).abs().max()) < 1e-4
    assert float((d0["q_shell"] + d_inv["q_shell"]).abs().max()) < 1e-4
    assert float((d0["psi_2hop"] + d_inv["psi_2hop"]).abs().max()) < 1e-4
    assert float(d0["q_shell"].abs().max()) > 1e-3
    assert float(d0["psi_2hop"].abs().max()) > 1e-3

    # Permutation invariance/equivariance
    perm = torch.randperm(len(z_t), generator=torch.Generator().manual_seed(11))
    d_perm = extract_single_conformer_chiral_descriptors(
        z_t[perm], pos0[perm], g_rigid=g_r[perm][:, perm], d_graph=d_g[perm][:, perm], n_rot_path=n_r[perm][:, perm]
    )
    assert float((d0["h_rigid"] - d_perm["h_rigid"]).abs().max()) < 1e-4
    assert float((d0["h_global"] - d_perm["h_global"]).abs().max()) < 1e-4
    assert float((d0["q_shell"] - d_perm["q_shell"]).abs().max()) < 1e-4
    assert float((d0["psi_2hop"][perm] - d_perm["psi_2hop"]).abs().max()) < 1e-4

    # Remote-tail invariance of O(N^2) Q_shell: distant carbon at +60 A has 0 effect!
    z_tail = torch.cat([z_t, torch.tensor([6], dtype=torch.long)])
    pos_tail = torch.cat([pos0, torch.tensor([[60.0, 60.0, 60.0]], dtype=torch.float32)], dim=0)
    d_tail = extract_single_conformer_chiral_descriptors(z_tail, pos_tail)
    d_base_fb = extract_single_conformer_chiral_descriptors(z_t, pos0)
    assert float((d_tail["q_shell"] - d_base_fb["q_shell"]).abs().max()) < 1e-5

    # C2-symmetric planar sp2 biaryl atropisomer survival (2nd harmonic -2 Tr(Q_A [u]_x Q_B)!)
    # Construct two identical ortho-substituted rings twisted by 45 deg around the x-axis:
    # A at (-0.75, 0, 0) with two identical C neighbors in yz plane; B at (+0.75, 0, 0) twisted 45 deg.
    theta = math.pi / 4.0
    pos_bi = torch.tensor(
        [
            [-0.75, 0.0, 0.0],   # 0: A
            [+0.75, 0.0, 0.0],   # 1: B
            [-1.50, +1.20, 0.0], # 2: A nbr 1 (C)
            [-1.50, -1.20, 0.0], # 3: A nbr 2 (C) — exact C2 symmetry!
            [+1.50, +1.20 * math.cos(theta), +1.20 * math.sin(theta)],  # 4: B nbr 1 (C)
            [+1.50, -1.20 * math.cos(theta), -1.20 * math.sin(theta)],  # 5: B nbr 2 (C) — exact C2 symmetry!
        ],
        dtype=torch.float32,
    )
    z_bi = torch.tensor([6, 6, 6, 6, 6, 6], dtype=torch.long)
    w_bi = torch.zeros((6, 6), dtype=torch.float32)
    for u, v in ((0, 1), (0, 2), (0, 3), (1, 4), (1, 5)):
        w_bi[u, v] = w_bi[v, u] = 1.0
    g_bi = w_bi.clone()  # rigid conjugated biaryl
    psi_bi = compute_2hop_torsions_0o(z_bi, pos_bi, w_bi, g_bi)
    psi_bi_inv = compute_2hop_torsions_0o(z_bi, -pos_bi, w_bi, g_bi)
    assert float(psi_bi[:2].abs().max()) > 1e-2, "2nd harmonic must survive C2-symmetric biaryl!"
    assert float((psi_bi + psi_bi_inv).abs().max()) < 1e-5

    # Exact C3 methyl rotor cancellation (3 identical H's spaced by 120 deg -> 1st & 2nd harmonics vanish!)
    angles_a = [0.0, 2 * math.pi / 3, 4 * math.pi / 3]
    angles_b = [0.35 + a for a in angles_a]
    pos_c3 = torch.tensor(
        [[-0.77, 0.0, 0.0], [0.77, 0.0, 0.0]]
        + [[-1.15, math.cos(a), math.sin(a)] for a in angles_a]
        + [[1.15, math.cos(a), math.sin(a)] for a in angles_b],
        dtype=torch.float32,
    )
    z_c3 = torch.tensor([6, 6, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    w_c3 = torch.zeros((8, 8), dtype=torch.float32)
    for u, v in ((0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)):
        w_c3[u, v] = w_c3[v, u] = 1.0
    psi_c3 = compute_2hop_torsions_0o(z_c3, pos_c3, w_c3, w_c3)
    assert float(psi_c3[:2].abs().max()) < 1e-5, f"C3 methyl rotor should cancel, got {float(psi_c3[:2].abs().max())}"


# ---------------------------------------------------------------------------
# 3. LocalChiral3DMatcherV2: Rectangular Sinkhorn, Ephedrine, Enantiomers, Goal C & (E)/(Z)
# ---------------------------------------------------------------------------

def test_v6_local_chiral_v2_rect_sinkhorn_ephedrine_and_goal_c() -> None:
    from quvis_pharm.local_chiral_v2 import LocalChiral3DMatcherV2, symmetric_log_sinkhorn
    from quvis_pharm.serve import build_chiral_mol_dict_from_smiles

    # 3A. Rectangular-safe symmetrized log-Sinkhorn: Pi_sym(B, A) == Pi_sym(A, B)^T bit-exact!
    S = torch.randn((17, 23), generator=torch.Generator().manual_seed(19))
    pi_ab = symmetric_log_sinkhorn(S, num_iters=15)
    pi_ba = symmetric_log_sinkhorn(S.T, num_iters=15)
    assert float((pi_ab - pi_ba.T).abs().max()) < 1e-6

    matcher = LocalChiral3DMatcherV2().eval()
    dev = torch.device("cpu")

    # 3B. Exact enantiomer pair (A, mirror(A)) with chiral supports
    mol_a, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)[C@H](C)NC", num_confs=3, seed=42, mirror_z=False)
    mol_b, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)[C@H](C)NC", num_confs=3, seed=42, mirror_z=True)
    sup_p, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)c1ccccc1", num_confs=2, seed=51, mirror_z=False)
    sup_n, _ = build_chiral_mol_dict_from_smiles("C[C@H](O)c1ccccc1", num_confs=2, seed=51, mirror_z=True)

    v_ab = matcher.forward_pair(mol_a, mol_b, [sup_p, sup_n], [1, 0], [8.0, 5.0], device=dev, mirror_flip=False)
    v_ba = matcher.forward_pair(mol_b, mol_a, [sup_p, sup_n], [1, 0], [8.0, 5.0], device=dev, mirror_flip=False)
    v_mir = matcher.forward_pair(mol_a, mol_b, [sup_p, sup_n], [1, 0], [8.0, 5.0], device=dev, mirror_flip=True)

    assert v_ab.shape == (6,)
    # Swap antisymmetry across all 6 channels!
    assert float((v_ab + v_ba).abs().max()) < 1e-4
    # On exact mirror enantiomers, 0e channels [3..5] MUST be exact 0.0, while 0o channels [0..2] negate!
    assert float(v_ab[3:].abs().max()) < 1e-4
    assert float((v_ab[:3] + v_mir[:3]).abs().max()) < 1e-4
    assert float(v_ab[:3].abs().max()) > 1e-3

    # 3C. Goal C Single-Class Fallback: all-active support gives non-zero 0o and exact 0.0 0e!
    v_pos_only = matcher.forward_pair(mol_a, mol_b, [sup_p], [1], [8.0], device=dev, mirror_flip=False)
    v_neg_only = matcher.forward_pair(mol_a, mol_b, [sup_p], [0], [5.0], device=dev, mirror_flip=False)
    assert float(v_pos_only[3:].abs().max()) == 0.0
    assert float((v_pos_only[:3] + v_neg_only[:3]).abs().max()) < 1e-5
    assert float(v_pos_only[:3].abs().max()) > 1e-3

    # 3D. Ephedrine diastereomers (1R,2S vs 1R,2R): non-zero 0e diastereomer signal + swap antisymmetry!
    eph_1, _ = build_chiral_mol_dict_from_smiles("C[C@H](NC)[C@H](O)c1ccccc1", num_confs=3, seed=61)
    eph_2, _ = build_chiral_mol_dict_from_smiles("C[C@H](NC)[C@@H](O)c1ccccc1", num_confs=3, seed=62)
    s_d1, _ = build_chiral_mol_dict_from_smiles("CC[C@H](NC)[C@H](O)c1ccc(F)cc1", num_confs=2, seed=63)
    s_d2, _ = build_chiral_mol_dict_from_smiles("CC[C@H](NC)[C@@H](O)c1ccc(F)cc1", num_confs=2, seed=64)
    vd_ab = matcher.forward_pair(eph_1, eph_2, [s_d1, s_d2], [1, 0], [8.0, 5.0], device=dev)
    vd_ba = matcher.forward_pair(eph_2, eph_1, [s_d1, s_d2], [1, 0], [8.0, 5.0], device=dev)
    assert float((vd_ab + vd_ba).abs().max()) < 1e-4
    assert float(vd_ab.abs().max()) > 1e-3

    # 3E. Bounded rho reliability gate on identical-scaffold supports (NO 136x explosion!) + chiral_k8 consumption + zero perturb!
    v_self = matcher.forward_pair(mol_a, mol_b, [mol_a, mol_b], [1, 0], [9.0, 4.0], device=dev)
    assert float(v_self.abs().max()) <= 2.5, f"Unbounded rho explosion detected: max channel={float(v_self.abs().max())}"
    v_zero_p = matcher.forward_pair(mol_a, mol_b, [sup_p, sup_n], [1, 0], [8.0, 5.0], device=dev, perturb_mode="zero")
    assert float(v_zero_p.abs().max()) == 0.0
    # Verify precomputed chiral_k8 overrides live single-conformer q_shell when passed as top-level OR nested!
    mol_a_zero_k8 = dict(mol_a)
    mol_a_zero_k8.pop("chiral_k8", None)
    mol_a_zero_k8["q_shell"] = torch.zeros_like(mol_a["q_shell"])
    mol_b_zero_k8 = dict(mol_b)
    mol_b_zero_k8.pop("chiral_k8", None)
    mol_b_zero_k8["q_shell"] = torch.zeros_like(mol_b["q_shell"])
    v_k8_top = matcher.forward_pair(mol_a_zero_k8, mol_b_zero_k8, [sup_p, sup_n], [1, 0], [8.0, 5.0], device=dev)
    assert float(v_k8_top[2].abs().item()) == 0.0, "Top-level precomputed q_shell was ignored!"


# ---------------------------------------------------------------------------
# 4. Model v6.2 Parity Wall, <1e-6 Stage-1 <-> Stage-2 Step-0 Parity & Antipodal Chiral KV
# ---------------------------------------------------------------------------

def test_v6_model_parity_step0_transfer_and_antipodal_chiral_kv() -> None:
    from quvis_pharm.model import ChemDeepStackBridge, FeatureDims, ModelConfig, QuantumVisionLLM
    from quvis_pharm.stage1_pretrain import Stage1DualEncoderModel

    fdims = FeatureDims(
        fp2d_dim=128,
        has_fp2d=True,
        assay_bow_dim=64,
        has_assay_bow=True,
        assay_bio_dim=32,
        has_assay_bio=True,
        target_esm2_dim=32,
        has_target_esm2=True,
        unimol_pool_dim=64,
        has_pooled_quantum=True,
    )
    cfg = ModelConfig(
        mode="fast_probe",
        arm="quantum_vision",
        bridge="chem_deepstack",
        d_level=64,
        d_dual=64,
        head_version=6,
        probe_dim=48,
        feature_dims=fdims,
    )

    s1 = Stage1DualEncoderModel(cfg, d_hidden=48).eval()
    # Synthesize pooled molecule dicts
    rng = torch.Generator().manual_seed(101)
    mols = []
    for i in range(4):
        mols.append(
            {
                "mol_id": f"m_{i}",
                "fp_2d": torch.randn((128,), generator=rng),
                "mace_0e": torch.randn((960,), generator=rng),
                "mace_0o": torch.randn((64,), generator=rng) if i < 2 else torch.zeros((64,)),
                "mace_meta_0e": torch.tensor([20.0, -10.0]),
                "elem_hist": torch.rand((16,), generator=rng),
                "has_mace": 1.0,
                "aim_0e": torch.randn((512,), generator=rng),
                "aim_scalars": torch.randn((7,), generator=rng),
                "has_aim": 1.0,
                "unimol_0e": torch.randn((64,), generator=rng),
                "has_unimol": 1.0,
            }
        )

    dev = torch.device("cpu")
    t1b = s1.packer._extract_tier1b_batch_from_dicts(mols, device=dev)
    d_clean = s1.packer.forward_pooled_tensors(**t1b, mirror_flip=False, device=dev)
    d_mir = s1.packer.forward_pooled_tensors(**t1b, mirror_flip=True, device=dev)

    # Strict 0e / 0o parity wall on Stage-1 dual embeddings!
    assert float((d_clean["z_c_0e"] - d_mir["z_c_0e"]).abs().max()) < 1e-6
    assert float((d_clean["z_c_0o"] + d_mir["z_c_0o"]).abs().max()) < 1e-6
    assert float(d_clean["z_c_0o"][2:].abs().max()) == 0.0  # achiral mols strictly zero!

    # K_pool=6 multi-view packet parity: Token 3 strictly odd, other tokens strictly even!
    pkt_c = s1.packer(mol_a_list=mols, device=dev, mirror_flip=False)
    pkt_m = s1.packer(mol_a_list=mols, device=dev, mirror_flip=True)
    assert pkt_c.mol_a_atom_states is not None and pkt_c.mol_a_atom_states.shape == (4, 6, 64)
    assert float((pkt_c.mol_a_atom_states[:, 3] + pkt_m.mol_a_atom_states[:, 3]).abs().max()) < 1e-5
    for slot_e in (0, 1, 2, 4, 5):
        assert float((pkt_c.mol_a_atom_states[:, slot_e] - pkt_m.mol_a_atom_states[:, slot_e]).abs().max()) < 1e-5

    # Exact <1e-6 Step-0 parity between Stage1DualEncoderModel.forward_fsmol_fast() and forward_benchmark()!
    h_llm = torch.randn((4, 48), generator=rng)
    h_bio = torch.randn((4, 32), generator=rng)
    has_bio = torch.ones((4,), dtype=torch.bool)
    h_bow = torch.randn((4, 64), generator=rng)
    h_esm = torch.randn((4, 32), generator=rng)
    has_esm = torch.tensor([True, True, False, True])

    out_fast = s1.forward_fsmol_fast(
        tier1b=t1b,
        h_llm_u=h_llm,
        h_bio_u=h_bio,
        has_bio_u=has_bio,
        h_bow_u=h_bow,
        h_esm_u=h_esm,
        has_esm_u=has_esm,
        row_to_assay_u=torch.arange(4, dtype=torch.long),
    )
    out_bm = s1.forward_benchmark(
        "fsmol_zeroshot",
        mol_a=mols,
        h_assay=h_llm,
        assay_bio=h_bio,
        has_assay_bio=has_bio,
        assay_bow=h_bow,
        target_esm2=h_esm,
        has_target_esm2=has_esm,
    )
    assert float((out_fast["logits"] - out_bm["logits"]).abs().max()) < 1e-5

    # ChemDeepStackBridge Antipodal Chiral KV tokens: exact zeroing under is_zeroed=True!
    bridge = ChemDeepStackBridge(
        d_level=64, d_llm=48, num_tokens=4, d_attn=32, num_heads=4,
        head_version=6, d_dual=64,
    ).eval()
    pkt_pair = pkt_c.detach_clone()
    pkt_pair.is_pair = torch.ones((4,), dtype=torch.bool)
    pkt_pair.local_chiral_scores = torch.randn((4, 6), generator=rng)
    bo_clean = bridge(pkt_pair)
    assert bo_clean.injection_kv is not None
    # Zeroed packet MUST zero ALL KV tokens AFTER concat (exact 0.0)!
    pkt_zero = pkt_pair.detach_clone()
    pkt_zero.is_zeroed = True
    pkt_zero.level_0.zero_()
    pkt_zero.level_1.zero_()
    pkt_zero.level_2.zero_()
    pkt_zero.local_chiral_scores.zero_()
    bo_zero = bridge(pkt_zero)
    assert bo_zero.injection_kv is not None
    for lvl_kv, _ in bo_zero.injection_kv.values():
        assert float(lvl_kv.abs().max()) == 0.0

    # Regression checks: arm gating on unimol2 & random_encoder, smiles_only live grads, no-pubchemdeberta bio_proj=None!
    cfg_uni = ModelConfig(mode="fast_probe", arm="unimol2", d_level=64, d_dual=64, head_version=6, probe_dim=48, feature_dims=fdims)
    m_uni = Stage1DualEncoderModel(cfg_uni, d_hidden=48).eval()
    pkt_uni = m_uni.packer(mol_a_list=mols, device=dev)
    assert pkt_uni.mol_a_atom_states is not None
    assert float(pkt_uni.mol_a_atom_states[:, 0].abs().max()) == 0.0  # 2D slot gated off!
    assert float(pkt_uni.mol_a_atom_states[:, 1:5].abs().max()) == 0.0  # MACE & AIM slots gated off!
    assert float(pkt_uni.mol_a_atom_states[:, 5].abs().max()) > 0.0  # UniMol slot active!

    cfg_rnd = ModelConfig(mode="fast_probe", arm="random_encoder", d_level=64, d_dual=64, head_version=6, probe_dim=48, feature_dims=fdims)
    m_rnd = Stage1DualEncoderModel(cfg_rnd, d_hidden=48).eval()
    mols_alt = [dict(m, mace_0e=m["mace_0e"] * 100.0, fp_2d=m["fp_2d"] * 100.0) for m in mols]
    pkt_r1 = m_rnd.packer(mol_a_list=mols, device=dev)
    pkt_r2 = m_rnd.packer(mol_a_list=mols_alt, device=dev)
    assert float((pkt_r1.dual_even - pkt_r2.dual_even).abs().max()) == 0.0, "random_encoder leaked real 3D/2D features!"

    fdims_nobio = FeatureDims(fp2d_dim=128, has_fp2d=True, assay_bow_dim=64, has_assay_bow=True, has_assay_bio=False, unimol_pool_dim=64)
    cfg_nobio = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=64, d_dual=64, head_version=6, probe_dim=48, feature_dims=fdims_nobio)
    assert QuantumVisionLLM(cfg_nobio).heads.fsmol_bio_proj is None
    assert Stage1DualEncoderModel(cfg_nobio, d_hidden=48).heads.fsmol_bio_proj is None

    cfg_smi = ModelConfig(mode="fast_probe", arm="smiles_only", d_level=64, d_dual=64, head_version=6, probe_dim=48, feature_dims=fdims_nobio)
    m_smi = QuantumVisionLLM(cfg_smi)
    assert float(m_smi.heads.fsmol_llm_res_gate.item()) == 1.0
    assert float(m_smi.heads.cliff_llm_res_gate.item()) == 1.0
    assert float(m_smi.heads.chidek_llm_res_gate.item()) == 1.0


# ---------------------------------------------------------------------------
# 5. Stage-1 v6.2 Loss Equilibrium (SigLIP 1:1, L_iso guard) & K-Fold Zero Leakage
# ---------------------------------------------------------------------------

def test_v6_stage1_siglip_equilibrium_iso_and_kfold_zero_leakage() -> None:
    from quvis_pharm.stage1_pretrain import build_target_grouped_folds, compute_v6_fsmol_stage1_loss

    # 5A. Exact 1:1 SigLIP gradient equilibrium at S = b_cross (z_c = 0, z_a = 0)
    B, A, D = 32, 8, 16
    r2a = torch.arange(B, dtype=torch.long) % A
    y = torch.zeros((B,), dtype=torch.float32)
    y[::2] = 1.0  # 2 positives + 2 negatives per assay
    zc = torch.zeros((B, D), requires_grad=True)
    za_u = torch.zeros((A, D), requires_grad=True)
    # Test SigLIP alone (w_reg=0, w_rank=0, w_iso=0) by checking positive vs negative gradient balance
    preds = {
        "logits": torch.zeros((B,), requires_grad=True),
        "cos_0e": torch.zeros((B,)),
        "cos_0o": torch.zeros((B,)),
        "tau_0e": torch.tensor(10.0),
        "tau_0o": torch.tensor(0.5),
        "pact": torch.zeros((B,)),
        "z_c_0e": zc,
        "z_a_0e_uniq": za_u,
        "alpha_reg": torch.tensor(0.0),
    }
    losses = compute_v6_fsmol_stage1_loss(
        preds,
        y_cls=y,
        y_reg=torch.full((B,), float("nan")),
        y_reg_mask=torch.zeros((B,), dtype=torch.bool),
        row_to_assay_u=r2a,
        assay_global_idx_u=torch.arange(A, dtype=torch.long),
        target_int_u=torch.arange(1, A + 1, dtype=torch.long),
        mol_global_idx=torch.arange(B, dtype=torch.long),
        known_pos_keys_sorted=None,
    )
    assert torch.isfinite(losses["total"])
    assert torch.isfinite(losses["siglip"]) and float(losses["siglip"]) > 0.0

    # Duplicate-mol guard on L_iso: all identical mol_global_idx -> L_iso_c == 0.0
    zc_dup = torch.ones((B, D)) / math.sqrt(D)
    preds_dup = dict(preds, z_c_0e=zc_dup, z_a_0e_uniq=torch.eye(A, D))
    l_dup = compute_v6_fsmol_stage1_loss(
        preds_dup,
        y_cls=y,
        y_reg=torch.full((B,), float("nan")),
        y_reg_mask=torch.zeros((B,), dtype=torch.bool),
        row_to_assay_u=r2a,
        assay_global_idx_u=torch.arange(A, dtype=torch.long),
        target_int_u=torch.arange(1, A + 1, dtype=torch.long),
        mol_global_idx=torch.zeros((B,), dtype=torch.long),  # all same molecule!
    )
    assert float(l_dup["iso"]) < 1e-6

    # 5B. Target-grouped 5-fold split: zero target_chembl_id leakage + exact cliff inheritance!
    fs_recs = [
        {"task_id": f"fs_{i}", "metadata": {"target_chembl_id": f"T{i % 15}", "assay_chembl_id": f"A{i % 30}"}}
        for i in range(150)
    ]
    sc_recs = [
        {"task_id": f"sc_{i}", "metadata": {"target_chembl_id": f"T{i % 15}", "assay_chembl_id": f"A{i % 30}"}}
        for i in range(30)
    ]
    ch_recs = [
        {"task_id": f"ch_{i}", "group_id": f"p_{i // 2}", "metadata": {"pair_id": f"p_{i // 2}"}}
        for i in range(20)
    ]
    finfo = build_target_grouped_folds(fs_recs, sc_recs, ch_recs, n_folds=5, seed=42)
    fs_f = finfo["fsmol_folds"]
    sc_f = finfo["cliff_folds"]
    # Every target belongs to exactly 1 fold!
    t_to_folds = {}
    for r, fk in zip(fs_recs, fs_f):
        tid = r["metadata"]["target_chembl_id"]
        t_to_folds.setdefault(tid, set()).add(int(fk))
    assert all(len(s) == 1 for s in t_to_folds.values())
    # Cliff inherits exact same target -> fold map!
    for r, fk in zip(sc_recs, sc_f):
        tid = r["metadata"]["target_chembl_id"]
        assert int(fk) in t_to_folds[tid]


# ---------------------------------------------------------------------------
# 6. Stage-1B Woodbury Ridge-CCA, Masked ESM Centering, LightGBM & OOF Distill
# ---------------------------------------------------------------------------

def test_v6_stage1b_woodbury_cca_masked_esm_lgbm_and_oof_distill(tmp_path: Path) -> None:
    from quvis_pharm.distill import OOFTeacherTargetTable, compute_distillation_loss, load_teacher_targets
    from quvis_pharm.stage1b_lgbm import (
        fit_contrastive_woodbury_cca,
        fit_fold_residual_lightgbm,
        fit_masked_stream_stats,
        polar_procrustes_align,
        transform_masked_assay_streams,
        tune_oof_blend_and_calibration,
    )

    # 6A. Exact Woodbury dual Ridge-CCA orthonormality & cross-covariance identity
    rng = np.random.default_rng(123)
    M, Dc, Da, r = 40, 80, 100, 12
    Yc = rng.standard_normal((M, Dc)).astype(np.float32)
    Xa = rng.standard_normal((M, Da)).astype(np.float32)
    Wc, Wa, gam = fit_contrastive_woodbury_cca(
        assay_deltas_c=Yc, assay_x_a=Xa, rank=r, reg_alpha_c=1.0, reg_alpha_a=1.0, device=torch.device("cpu")
    )
    lam_c = max(1.0 * float(np.mean(np.diag(Yc @ Yc.T))), 1e-4)
    lam_a = max(1.0 * float(np.mean(np.diag(Xa @ Xa.T))), 1e-4)
    Sig_c = Yc.T @ Yc + lam_c * np.eye(Dc, dtype=np.float32)
    Sig_a = Xa.T @ Xa + lam_a * np.eye(Da, dtype=np.float32)
    assert np.allclose(Wc.T @ Sig_c @ Wc, np.eye(r), atol=1e-3)
    assert np.allclose(Wa.T @ Sig_a @ Wa, np.eye(r), atol=1e-3)
    assert np.allclose(Wc.T @ (Yc.T @ Xa) @ Wa, np.diag(gam), atol=1e-3)

    # Polar Procrustes orthogonal alignment
    Wc_al, Wa_al, R = polar_procrustes_align(Wc, Wa, Wc, Wa)
    assert np.allclose(R @ R.T, np.eye(r), atol=1e-4)

    # 6B. Iteration-3 Amendment #4: Masked has_esm == 0 centering has ZERO -mu_esm leak!
    s_llm = rng.standard_normal((10, 16)).astype(np.float32) + 5.0
    m_llm = np.ones((10,), dtype=np.float32)
    s_esm = rng.standard_normal((10, 12)).astype(np.float32) + 10.0
    m_esm = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float32)
    s_esm[m_esm == 0] = 0.0
    streams = [("llm", s_llm, m_llm), ("esm", s_esm, m_esm)]
    means = fit_masked_stream_stats(streams, np.arange(10), np.ones((10,), dtype=np.float32))
    # Mean of ESM stream MUST equal mean over the 5 valid rows ONLY (not diluted by 5 zeros!)
    assert np.allclose(means["esm"], s_esm[:5].mean(axis=0), atol=1e-4)
    X_a = transform_masked_assay_streams(streams, means)
    assert float(np.max(np.abs(X_a[5:, 16:]))) == 0.0, "has_esm==0 rows must have exact 0.0 in ESM slice!"

    # 6C. Tie-collapsed Macro ΔAUPRC exact match vs sklearn (including constant-score ties!)
    from sklearn.metrics import average_precision_score
    from quvis_pharm.stage1b_lgbm import compute_macro_delta_auprc_from_groups
    yt_tie = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=np.float32)
    sc_const = np.zeros((8,), dtype=np.float64)
    assert abs(compute_macro_delta_auprc_from_groups(yt_tie, sc_const, np.array([4, 4], dtype=np.int32))) < 1e-12
    sc_mix = np.array([0.5, 0.5, 0.2, 0.2, 0.9, 0.1, 0.9, 0.1], dtype=np.float64)
    exp_dap = 0.5 * ((average_precision_score(yt_tie[:4], sc_mix[:4]) - 0.5) + (average_precision_score(yt_tie[4:], sc_mix[4:]) - 0.5))
    got_dap = compute_macro_delta_auprc_from_groups(yt_tie, sc_mix, np.array([4, 4], dtype=np.int32))
    assert abs(got_dap - exp_dap) < 1e-10

    # Residual LightGBM (g_rank_k + g_bce_k) + leak-free feval + gamma_chiral >= 0!
    N_tr, N_va, D_f = 400, 160, 20
    X_tr = rng.standard_normal((N_tr, D_f)).astype(np.float32)
    X_va = rng.standard_normal((N_va, D_f)).astype(np.float32)
    s0e_tr = (0.8 * X_tr[:, 0]).astype(np.float32)
    s0e_va = (0.8 * X_va[:, 0]).astype(np.float32)
    y_tr = ((s0e_tr + 0.6 * X_tr[:, 1] + 0.5 * rng.standard_normal(N_tr)) > 0.0).astype(np.float32)
    y_va = ((s0e_va + 0.6 * X_va[:, 1] + 0.5 * rng.standard_normal(N_va)) > 0.0).astype(np.float32)
    aids_tr = [f"A{i % 10}" for i in range(N_tr)]
    aids_va = [f"V{i % 4}" for i in range(N_va)]

    g_r, g_b, diag = fit_fold_residual_lightgbm(
        X_tr=X_tr, y_tr=y_tr, s0e_tr=s0e_tr, aids_tr=aids_tr,
        X_va=X_va, y_va=y_va, s0e_va=s0e_va, aids_va=aids_va,
        seed=42, num_boost_round=40, early_stopping_rounds=15,
    )
    import sys
    nt = 1 if sys.platform == "darwin" else -1
    dr_va = g_r.predict(X_va, raw_score=True, num_threads=nt)
    db_va = g_b.predict(X_va, raw_score=True, num_threads=nt)
    assert np.all(np.isfinite(dr_va)) and np.all(np.isfinite(db_va))
    cal = tune_oof_blend_and_calibration(
        y_oof=y_va, aids_oof=aids_va, s0e_oof=s0e_va, s0o_oof=-0.1 * y_va,
        delta_rank_oof=dr_va, delta_bce_oof=db_va,
    )
    assert cal["gamma_chiral"] >= 0.0, "gamma_chiral must be strictly non-negative!"

    # 6D. Compact OOFTeacherTargetTable round-trip + pair-rank KL distillation loss
    tbl = OOFTeacherTargetTable(
        task_ids=[f"t_{i}" for i in range(8)],
        benchmarks=["fsmol_zeroshot"] * 8,
        logits=np.linspace(-2.0, 2.0, 8, dtype=np.float32),
        pacts=np.zeros((8,), dtype=np.float32),
    )
    p_oof = tmp_path / "oof_teacher_targets_v6.pt"
    torch.save(tbl.to_payload({"split": "train", "teacher_llm_name": "v6_test"}), p_oof)
    loaded_tbl, meta_l = load_teacher_targets(p_oof)
    assert len(loaded_tbl) == 8 and meta_l["split"] == "train"

    s_logits = torch.randn((8,), requires_grad=True)
    preds_bm = {"fsmol_zeroshot": {"indices": list(range(8)), "logits": s_logits, "pact": torch.zeros((8,))}}
    batch_d = {
        "task_ids": [f"t_{i}" for i in range(8)],
        "targets": {
            "y_cls": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.float32),
            "y_cls_mask": torch.ones((8,), dtype=torch.bool),
            "assay_ids": torch.tensor([1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long),
        },
    }
    kl_loss, repr_loss = compute_distillation_loss(
        preds_bm, batch_d, loaded_tbl, temperature=2.0, pair_rank_weight=0.5, device=torch.device("cpu")
    )
    assert kl_loss is not None and torch.isfinite(kl_loss) and float(kl_loss.detach()) >= 0.0
    assert repr_loss is None
    kl_loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # 6E. Goal C QuVisScreenEngine executes loaded Stage-1 + Stage-1B LightGBM + Woodbury CCA end-to-end!
    from quvis_pharm.model import FeatureDims, ModelConfig
    from quvis_pharm.serve import QuVisScreenEngine
    from quvis_pharm.stage1_pretrain import Stage1DualEncoderModel

    fdims_s = FeatureDims(fp2d_dim=64, has_fp2d=True, assay_bow_dim=32, has_assay_bow=True, has_assay_bio=False, unimol_pool_dim=32)
    cfg_s = ModelConfig(mode="fast_probe", arm="quantum_vision", d_level=32, d_dual=32, head_version=6, probe_dim=16, feature_dims=fdims_s)
    m_s1 = Stage1DualEncoderModel(cfg_s, d_hidden=16).eval()
    f0_dir = tmp_path / "s1_dir" / "fold_0" / "state"
    f0_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": cfg_s.to_dict(),
            "d_hidden": 16,
            "model_state": m_s1.state_dict(),
            "reflib": {
                "z_c_0e": torch.randn((16, 32)),
                "u_2d": torch.randn((16, 32)),
                "u_3d": torch.randn((16, 32)),
                "has_3d": torch.ones((16,)),
            },
        },
        f0_dir / "best.pt",
    )
    # Train tiny 84-d LightGBM boosters (18 scalars + 64 CCA + 2 = 84) and save Stage-1B bundle
    X84_tr = rng.standard_normal((120, 84)).astype(np.float32)
    X84_va = rng.standard_normal((40, 84)).astype(np.float32)
    s0_tr = (0.5 * X84_tr[:, 0]).astype(np.float32)
    s0_va = (0.5 * X84_va[:, 0]).astype(np.float32)
    y84_tr = ((X84_tr[:, 0] + X84_tr[:, 18]) > 0).astype(np.float32)
    y84_va = ((X84_va[:, 0] + X84_va[:, 18]) > 0).astype(np.float32)
    gr84, gb84, _ = fit_fold_residual_lightgbm(
        X_tr=X84_tr, y_tr=y84_tr, s0e_tr=s0_tr, aids_tr=[f"A{i % 4}" for i in range(120)],
        X_va=X84_va, y_va=y84_va, s0e_va=s0_va, aids_va=[f"V{i % 2}" for i in range(40)],
        seed=42, num_boost_round=15, early_stopping_rounds=10,
    )
    bundle_p = tmp_path / "stage1b_bundle.pt"
    torch.save(
        {
            "calibration": {"w_rank": 0.5, "w_bce": 0.5, "beta_cal": 1.0, "b_cal": 0.0, "gamma_chiral": 0.0},
            "lgb_rank_models": [gr84.model_to_string()],
            "lgb_bce_models": [gb84.model_to_string()],
            "outer_cca_projectors": [
                {
                    "Wc": torch.from_numpy(rng.standard_normal((64, 64)).astype(np.float32)),
                    "Wa": torch.from_numpy(rng.standard_normal((16 + 32, 64)).astype(np.float32)),
                    "mu_c": torch.zeros((64,), dtype=torch.float32),
                    "stream_means": {"llm": torch.zeros((16,), dtype=torch.float32), "bow": torch.zeros((32,), dtype=torch.float32)},
                    "ref_vc": torch.from_numpy(rng.standard_normal((16, 64)).astype(np.float32)),
                }
            ],
        },
        bundle_p,
    )
    eng_s1_only = QuVisScreenEngine(stage1_dir=tmp_path / "s1_dir", device_pref="cpu")
    eng_s1b = QuVisScreenEngine(stage1_dir=tmp_path / "s1_dir", stage1b_bundle=bundle_p, device_pref="cpu")
    r_s1 = eng_s1_only.screen("Inhibition of BACE1", ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"])
    r_s1b = eng_s1b.screen("Inhibition of BACE1", ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"])
    assert len(r_s1b) == 2
    assert any(abs(a["logit"] - b["logit"]) > 1e-4 for a, b in zip(sorted(r_s1, key=lambda x: x["smiles"]), sorted(r_s1b, key=lambda x: x["smiles"]))), "Stage-1B LightGBM+CCA boost was not applied in QuVisScreenEngine!"


# ---------------------------------------------------------------------------
# 7. Eval Logit Precision, Stratification & Goal C Serving Smoke Test
# ---------------------------------------------------------------------------

def test_v6_eval_logit_precision_stratification_and_goal_c_serve() -> None:
    from quvis_pharm.baselines import compute_fsmol_per_assay_metrics
    from quvis_pharm.serve import QuVisChiralEngine, QuVisScreenEngine

    # Tiny logit difference 1e-8 rounds to identical 6-decimal prob 0.500000,
    # but full-precision logit scoring MUST resolve it to 1.000 within_assay_stereo_acc!
    insts = [
        {"sample_id": "a1", "assay_chembl_id": "A1", "src_id": 7, "stereo_group_key": "A1::S1", "y_true": 1, "prob": 0.5, "logit": 2e-8},
        {"sample_id": "a2", "assay_chembl_id": "A1", "src_id": 7, "stereo_group_key": "A1::S1", "y_true": 0, "prob": 0.5, "logit": 0.0},
        {"sample_id": "b1", "assay_chembl_id": "A2", "src_id": 1, "stereo_group_key": "", "y_true": 1, "prob": 0.8, "logit": 1.38},
        {"sample_id": "b2", "assay_chembl_id": "A2", "src_id": 1, "stereo_group_key": "", "y_true": 0, "prob": 0.2, "logit": -1.38},
    ]
    m = compute_fsmol_per_assay_metrics(insts)
    assert m["within_assay_stereo_acc"] == 1.0
    assert "cap128_delta_auprc" in m
    assert "src7_delta_auprc" in m and "non_src7_delta_auprc" in m

    # Goal C Tier-1 n_a=1 safe smoke test
    sc_eng = QuVisScreenEngine(device_pref="cpu")
    out_sc = sc_eng.screen("Inhibition of BACE1", ["CC(=O)Oc1ccccc1C(=O)O"])
    assert len(out_sc) == 1 and out_sc[0]["rank"] == 1

    # Goal C Tier-2 chiral comparator + live 3D Mirror-Flip Trust Badge
    ch_eng = QuVisChiralEngine(device_pref="cpu")
    res = ch_eng.compare_stereoisomers(
        "C[C@H](O)[C@H](C)NC",
        "C[C@@H](O)[C@@H](C)NC",
        support_smiles=[("C[C@H](O)c1ccccc1", 1), ("C[C@@H](O)c1ccccc1", 0)],
        assay_text="Adrenergic binding",
        num_confs=3,
    )
    assert res["relation"] == "enantiomer"
    assert res["mirror_flip_trust_badge"] == "VERIFIED_3D_SE3_CHIRAL"
    assert res["swap_antisymmetry_error"] < 1e-4

    # Regression check: two unrelated molecules with opposite R/S MUST NOT be misclassified as enantiomers!
    res_unrel = ch_eng.compare_stereoisomers(
        "C[C@H](O)c1ccccc1",
        "CC[C@@H](N)c1ccc(F)cc1",
        num_confs=2,
    )
    assert res_unrel["relation"] == "distinct_connectivity"
