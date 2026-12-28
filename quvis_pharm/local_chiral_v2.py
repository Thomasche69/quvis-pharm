"""LocalChiral3DMatcherV2 — Diastereomer-Complete SE(3) Chiral & 3D Pharmacophore Matcher (QuVis-Pharm v6.2).

Implements every proof-closed symmetry & diastereomer equation from Iterations 1-3:
  1. Pure `0e` Rectangular-Safe Symmetrized Log-Sinkhorn Coupling (`kappa_psi = 0.0`, `kappa_0 = 30.0`,
     `T = 15`) over discrete-bond 8-hop cosine-WL `0e` atom hashes (zero conformer drift, bit-exact
     `Pi_sym(B, A) == Pi_sym(A, B)^T` even when `N_A != N_B`, exact Orbit Cancellation on meso/symmetric
     diastereomers, zero enantiomer erasure!).
  2. 6 Strictly Swap-Antisymmetric Channels `(B, 6)`:
       [0] `m_odd_1hop`          (0o): 1-hop tetrahedral triple products + shared pair denominator Z_k^(AB)
       [1] `m_odd_2hop`          (0o): smooth 1st+2nd harmonic g_rigid torsions + own 2-hop disagreement d^(2)
                                       (survives C2 planar sp2 biaryl atropisomers!)
       [2] `m_odd_shell`         (0o): O(N^2) 360-d Anchor-Centered Radial-Shell Chiral Pharmacophores
       [3] `m_even_pharma_rigid` (0e): K=8 multi-conformer rigid 3D pharmacophore distances (`3<=d_g<=5` or `n_rot<=1`)
       [4] `m_even_pharma_global`(0e): K=8 multi-conformer global 3D pharmacophore distances (`d_g>=3`)
       [5] `m_even_local`        (0e): symmetric local atom-environment match (no d^(1) gate -> survives planar (E)/(Z)
                                       alkene diastereomers; exact 0.0 on exact mirror enantiomers!)
  3. Unbiased Class-Separated Support Aggregator (`S+` and `S-` normalized independently using bit-exact
     symmetric `0e` scaffold similarity to `0.5*(e_0(A)+e_0(B))` + Goal C single-class `0o` fallback!).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from quvis_pharm.chiral_features import (
    PHARMA_HIST_DIM,
    PSI_2HOP_DIM,
    Q_SHELL_DIM,
    build_element_phys_table_v6,
    compute_discrete_wl_0e,
    extract_single_conformer_chiral_descriptors,
)

LOCAL_CHIRAL_V2_DIM = 6


def _first_present(d: Dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _as_float_tensor(val: Any, device: torch.device) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.to(device=device, dtype=torch.float32)
    return torch.as_tensor(val, device=device, dtype=torch.float32)


def _as_long_tensor(val: Any, device: torch.device) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        return val.to(device=device, dtype=torch.long)
    return torch.as_tensor(val, device=device, dtype=torch.long)


def _log_sinkhorn_rect(scores: torch.Tensor, num_iters: int = 15) -> torch.Tensor:
    """Rectangular-safe log-Sinkhorn with probability-simplex marginals `(-log N_A, -log N_B)`."""
    na, nb = int(scores.shape[0]), int(scores.shape[1])
    if na == 0 or nb == 0:
        return torch.zeros_like(scores)
    log_a = -math.log(float(na))
    log_b = -math.log(float(nb))
    log_p = scores.float()
    for _ in range(int(num_iters)):
        log_p = log_p - torch.logsumexp(log_p, dim=1, keepdim=True) + log_a
        log_p = log_p - torch.logsumexp(log_p, dim=0, keepdim=True) + log_b
    return torch.exp(log_p.clamp(-40.0, 20.0))


def symmetric_log_sinkhorn(scores_ab: torch.Tensor, num_iters: int = 15) -> torch.Tensor:
    """Bit-exact symmetrized rectangular log-Sinkhorn: `Pi_sym(B, A) == Pi_sym(A, B)^T` identically!"""
    pi_ab = _log_sinkhorn_rect(scores_ab, num_iters=num_iters)
    pi_ba = _log_sinkhorn_rect(scores_ab.T, num_iters=num_iters)
    return 0.5 * (pi_ab + pi_ba.T)


def _odd_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Strictly odd smooth cosine: `cos(-a, b) == -cos(a, b)`, `cos(0, b) == 0.0`."""
    na = torch.sqrt((a * a).sum() + eps)
    nb = torch.sqrt((b * b).sum() + eps)
    has_a = (a.detach().abs().max() > 1e-6).to(dtype=a.dtype)
    has_b = (b.detach().abs().max() > 1e-6).to(dtype=b.dtype)
    return ((a * b).sum() / (na * nb)) * has_a * has_b


def _even_cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strictly `0e` unit cosine returning `0.0` when either vector is zero."""
    na = torch.sqrt((a * a).sum() + eps)
    nb = torch.sqrt((b * b).sum() + eps)
    has_a = (a.detach().abs().max() > 1e-6).to(dtype=a.dtype)
    has_b = (b.detach().abs().max() > 1e-6).to(dtype=b.dtype)
    return ((a * b).sum() / (na * nb)) * has_a * has_b


class LocalChiral3DMatcherV2(nn.Module):
    """Proof-closed v6.2 Diastereomer-Complete `SE(3)` Chiral & 3D Pharmacophore Matcher."""

    def __init__(
        self,
        *,
        sinkhorn_kappa0: float = 30.0,
        sinkhorn_iters: int = 15,
        support_tau: float = 4.0,
        support_lambda0: float = 0.25,
    ) -> None:
        super().__init__()
        self.sinkhorn_kappa0 = float(sinkhorn_kappa0)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.support_tau = float(support_tau)
        self.support_lambda0 = float(support_lambda0)

        self.register_buffer("phys_table", build_element_phys_table_v6(), persistent=False)
        triples = [(a, b, c) for a in range(10) for b in range(a + 1, 10) for c in range(b + 1, 10)]
        assert len(triples) == 120
        self.register_buffer("ti_a", torch.tensor([t[0] for t in triples], dtype=torch.long), persistent=False)
        self.register_buffer("ti_b", torch.tensor([t[1] for t in triples], dtype=torch.long), persistent=False)
        self.register_buffer("ti_c", torch.tensor([t[2] for t in triples], dtype=torch.long), persistent=False)

        # Strictly positive learnable diagonal weights (softplus == 1.0 at Step 0 -> zero sign inversion!)
        init_sp = math.log(math.e - 1.0)
        self.channel_logits = nn.Parameter(torch.full((120,), init_sp, dtype=torch.float32))
        self.torsion_channel_logits = nn.Parameter(torch.full((PSI_2HOP_DIM,), init_sp, dtype=torch.float32))
        self.shell_channel_logits = nn.Parameter(torch.full((Q_SHELL_DIM,), init_sp, dtype=torch.float32))

    def _extract_mol_geom(
        self,
        md: Optional[Dict[str, Any]],
        device: torch.device,
        *,
        mirror_flip: bool,
        w_1hop: torch.Tensor,
        w_2hop: torch.Tensor,
        w_shell: torch.Tensor,
    ) -> Optional[Dict[str, Any]]:
        """Extract all heavy-atom & molecular `0e`/`0o` features for one molecule."""
        if md is None or not isinstance(md, dict):
            return None
        z_raw = _first_present(md, ("z", "atomic_numbers", "numbers"))
        pos_raw = _first_present(md, ("pos", "coords", "positions"))
        if z_raw is None or pos_raw is None:
            return None
        z_t = _as_long_tensor(z_raw, device).reshape(-1).clamp(0, 118)
        pos_t = _as_float_tensor(pos_raw, device).reshape(-1, 3)
        n = min(int(z_t.shape[0]), int(pos_t.shape[0]))
        if n < 3:
            return None
        z_t = z_t[:n]
        pos_t = pos_t[:n]
        if mirror_flip:
            pos_t = -pos_t

        heavy_bool = z_t > 1
        if not bool(heavy_bool.any().item()):
            return None
        hv_idx = heavy_bool.nonzero(as_tuple=False).view(-1)

        ptab = self.phys_table.to(device=device, dtype=torch.float32)
        phys = ptab[z_t]
        cov_r = phys[:, 2]
        is_heavy = phys[:, 4]
        f0 = torch.stack(
            [phys[:, 0], phys[:, 1], cov_r / 1.5, phys[:, 3], is_heavy, phys[:, 5]],
            dim=-1,
        )

        rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)
        dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)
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

        # Discrete-bond 8-hop cosine-WL 0e hash for Sinkhorn A <-> B correspondence (zero conformer drift!)
        wl_all, _ = compute_discrete_wl_0e(z_t, pos_t, num_hops=8, phys_table=ptab)
        wl_hv = wl_all[hv_idx]  # (Nh, 64)

        # Optional 3D quantum 0e atom similarity (MACE l=0) for diastereomer & (E)/(Z) matching
        e0_q_hv: Optional[torch.Tensor] = None
        ml0 = _first_present(md, ("mace_l0", "h_l0", "mace_h_l0", "mace_scalars"))
        if ml0 is not None:
            ml0_t = _as_float_tensor(ml0, device)
            if ml0_t.ndim == 2 and ml0_t.shape[0] >= n and ml0_t.shape[1] > 0:
                e0_q_hv = F.normalize(torch.asinh(ml0_t[:n][hv_idx]), dim=-1)

        # 1-hop covalent tetrahedral pseudoscalars (strictly 0o!)
        nbr_ch = torch.stack(
            [
                f0[:, 0], f0[:, 1], f0[:, 2], f0[:, 3],
                h1[:, 0], h1[:, 1], h1[:, 3],
                heavy_deg[:, 0] / 4.0,
                h2[:, 1], h2[:, 3],
            ],
            dim=-1,
        )
        u_ij = rij / dist.unsqueeze(-1).clamp_min(1e-4)
        V = torch.einsum("ij,jm,ijc->imc", w_bond, nbr_ch, u_ij)
        va = V[:, self.ti_a.to(device=device), :]
        vb = V[:, self.ti_b.to(device=device), :]
        vc = V[:, self.ti_c.to(device=device), :]
        raw_ps1 = (va * torch.cross(vb, vc, dim=-1)).sum(dim=-1)
        raw_ps1 = torch.where(raw_ps1.abs() > 1e-6, raw_ps1, torch.zeros_like(raw_ps1))
        psi1 = torch.asinh(raw_ps1 * 25.0) * is_heavy.unsqueeze(-1) * w_1hop.unsqueeze(0)
        psi1_hv = psi1[hv_idx]
        psi1_hat_hv = psi1_hv / torch.sqrt((psi1_hv * psi1_hv).sum(dim=-1, keepdim=True) + 1e-4)
        cm1_hv = torch.sqrt((psi1_hv * psi1_hv).mean(dim=-1) + 1e-8)

        # Precomputed K=8 multi-conformer descriptors if attached (nested under "chiral_k8" OR top-level keys!),
        # else compute live single-conformer descriptors!
        k8 = md.get("chiral_k8") if isinstance(md.get("chiral_k8"), dict) else md
        if (
            isinstance(k8, dict)
            and k8.get("h_rigid") is not None
            and k8.get("h_global") is not None
            and k8.get("q_shell") is not None
            and k8.get("psi_2hop") is not None
        ):
            psi2_t = _as_float_tensor(k8["psi_2hop"], device)
            if psi2_t.ndim == 2 and int(psi2_t.shape[0]) >= n:
                h_rigid = _as_float_tensor(k8["h_rigid"], device).reshape(-1)[:PHARMA_HIST_DIM]
                h_global = _as_float_tensor(k8["h_global"], device).reshape(-1)[:PHARMA_HIST_DIM]
                q_shell_raw = _as_float_tensor(k8["q_shell"], device).reshape(-1)[:Q_SHELL_DIM]
                psi2_raw_all = psi2_t[:n, :PSI_2HOP_DIM]
                if mirror_flip:
                    # Exact P = -I parity action on precomputed K=8 tensors: 0e invariant, 0o negates!
                    q_shell_raw = -q_shell_raw
                    psi2_raw_all = -psi2_raw_all
            else:
                live_d = extract_single_conformer_chiral_descriptors(z_t, pos_t)
                h_rigid = live_d["h_rigid"]
                h_global = live_d["h_global"]
                q_shell_raw = live_d["q_shell"]
                psi2_raw_all = live_d["psi_2hop"]
        else:
            live_d = extract_single_conformer_chiral_descriptors(z_t, pos_t)
            h_rigid = live_d["h_rigid"]
            h_global = live_d["h_global"]
            q_shell_raw = live_d["q_shell"]
            psi2_raw_all = live_d["psi_2hop"]

        psi2_hv = torch.asinh(psi2_raw_all[hv_idx] * 5.0) * w_2hop.unsqueeze(0)
        psi2_hat_hv = psi2_hv / torch.sqrt((psi2_hv * psi2_hv).sum(dim=-1, keepdim=True) + 1e-4)
        cm2_hv = torch.sqrt((psi2_hv * psi2_hv).mean(dim=-1) + 1e-8)
        q_shell = torch.asinh(q_shell_raw) * w_shell

        # Bit-exact 0e scaffold vector for symmetric query-support attention (fp_2d if present, else mean e0_phys)
        fp_raw = md.get("fp_2d")
        if fp_raw is not None:
            scaf_0e = F.normalize(_as_float_tensor(fp_raw, device).reshape(-1), dim=-1)
        else:
            scaf_0e = F.normalize(e0_phys_hat[hv_idx].mean(dim=0), dim=-1)

        return {
            "e0_phys_hv": e0_phys_hat[hv_idx],  # (Nh, 26)
            "e0_q_hv": e0_q_hv,                 # (Nh, C0) or None
            "wl_hv": wl_hv,                     # (Nh, 64)
            "psi1_hat_hv": psi1_hat_hv,         # (Nh, 120)
            "cm1_hv": cm1_hv,                   # (Nh,)
            "psi2_hat_hv": psi2_hat_hv,         # (Nh, 128)
            "cm2_hv": cm2_hv,                   # (Nh,)
            "h_rigid": h_rigid,                 # (252,)
            "h_global": h_global,               # (252,)
            "q_shell": q_shell,                 # (360,)
            "scaf_0e": scaf_0e,                 # (D_scaf,)
        }

    def _pair_sinkhorn_disagreement(
        self,
        fa: Dict[str, Any],
        fb: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure `0e` (`kappa_psi == 0.0`) rectangular-safe Sinkhorn coupling -> `(d1_A, d1_B, d2_A, d2_B)`."""
        s_ab = self.sinkhorn_kappa0 * (fa["wl_hv"] @ fb["wl_hv"].T)  # (Na, Nb), strictly 0e!
        pi_sym = symmetric_log_sinkhorn(s_ab, num_iters=self.sinkhorn_iters)  # Pi_sym(B,A) == Pi_sym(A,B)^T!

        row_mass = pi_sym.sum(dim=1).clamp_min(1e-8)
        col_mass = pi_sym.sum(dim=0).clamp_min(1e-8)

        # Achiral-safe 1-hop disagreement d_ij^(1) = 0.5 * ||psi1_A - psi1_B||^2 in [0, 2]
        pa1, pb1 = fa["psi1_hat_hv"], fb["psi1_hat_hv"]
        d1_mat = 0.5 * (
            (pa1 * pa1).sum(dim=-1, keepdim=True)
            + (pb1 * pb1).sum(dim=-1).unsqueeze(0)
            - 2.0 * (pa1 @ pb1.T)
        ).clamp_min(0.0)
        d1_a = (pi_sym * d1_mat).sum(dim=1) / row_mass
        d1_b = (pi_sym * d1_mat).sum(dim=0) / col_mass

        # Achiral-safe 2-hop disagreement d_ij^(2) = 0.5 * ||psi2_A - psi2_B||^2 in [0, 2] (survives C2 atropisomers!)
        pa2, pb2 = fa["psi2_hat_hv"], fb["psi2_hat_hv"]
        d2_mat = 0.5 * (
            (pa2 * pa2).sum(dim=-1, keepdim=True)
            + (pb2 * pb2).sum(dim=-1).unsqueeze(0)
            - 2.0 * (pa2 @ pb2.T)
        ).clamp_min(0.0)
        d2_a = (pi_sym * d2_mat).sum(dim=1) / row_mass
        d2_b = (pi_sym * d2_mat).sum(dim=0) / col_mass
        return d1_a, d1_b, d2_a, d2_b

    @staticmethod
    def _atom_support_terms(
        fq: Dict[str, Any],
        fs: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-heavy-atom support match terms `(num1, wt1, num2, wt2, num_ev, wt_ev)` for `(query, support)`."""
        sim_phys = fq["e0_phys_hv"] @ fs["e0_phys_hv"].T
        eq_q, eq_s = fq["e0_q_hv"], fs["e0_q_hv"]
        if eq_q is not None and eq_s is not None and eq_q.shape[-1] == eq_s.shape[-1]:
            sim = 0.80 * sim_phys + 0.20 * (eq_q @ eq_s.T)
        else:
            sim = sim_phys

        attn = torch.softmax(12.0 * sim, dim=-1)
        gate_ch = torch.sigmoid(12.0 * (sim - 0.70))
        base_wt = attn * gate_ch

        # 1-hop chiral match per query heavy atom
        wt1_mat = base_wt * torch.tanh(2.0 * fq["cm1_hv"]).unsqueeze(1) * torch.tanh(2.0 * fs["cm1_hv"]).unsqueeze(0)
        cos1 = fq["psi1_hat_hv"] @ fs["psi1_hat_hv"].T
        num1 = (wt1_mat * cos1).sum(dim=1)
        wt1 = wt1_mat.sum(dim=1)

        # 2-hop chiral match per query heavy atom (survives C2 atropisomers!)
        wt2_mat = base_wt * torch.tanh(2.0 * fq["cm2_hv"]).unsqueeze(1) * torch.tanh(2.0 * fs["cm2_hv"]).unsqueeze(0)
        cos2 = fq["psi2_hat_hv"] @ fs["psi2_hat_hv"].T
        num2 = (wt2_mat * cos2).sum(dim=1)
        wt2 = wt2_mat.sum(dim=1)

        # Planar-safe local 0e match (NO d^(1) gate -> survives (E)/(Z) alkene diastereomers!)
        wt_ev_mat = attn * torch.sigmoid(10.0 * (sim - 0.65))
        num_ev = (wt_ev_mat * sim).sum(dim=1)
        wt_ev = wt_ev_mat.sum(dim=1)
        return num1, wt1, num2, wt2, num_ev, wt_ev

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
    ) -> torch.Tensor:
        """Return strictly swap-antisymmetric 6-channel local chiral & 3D pharmacophore scores `(B, 6)`."""
        B = len(mol_a_list)
        if is_zeroed or perturb_mode == "zero" or B == 0 or mol_b_list is None:
            return torch.zeros((B, LOCAL_CHIRAL_V2_DIM), device=device, dtype=torch.float32)

        autocast_dev = "cuda" if device.type == "cuda" else "cpu"
        with torch.amp.autocast(device_type=autocast_dev, enabled=False):
            w_1hop = F.softplus(self.channel_logits.to(device=device, dtype=torch.float32))
            w_2hop = F.softplus(self.torsion_channel_logits.to(device=device, dtype=torch.float32))
            w_shell = F.softplus(self.shell_channel_logits.to(device=device, dtype=torch.float32))

            a_list: List[Optional[Dict[str, Any]]] = list(mol_a_list)
            b_list: List[Optional[Dict[str, Any]]] = list(mol_b_list)
            if swap_pairs:
                a_list, b_list = b_list, a_list
            if perturb_mode == "shuffle" and B > 1:
                if shuffle_perm is not None and len(shuffle_perm) == B:
                    perm = [int(p) for p in shuffle_perm]
                else:
                    if generator is not None:
                        perm = torch.randperm(B, generator=generator).tolist()
                    else:
                        perm = torch.randperm(B).tolist()
                    for idx_p in range(B):
                        if perm[idx_p] == idx_p:
                            j_p = (idx_p + 1) % B
                            perm[idx_p], perm[j_p] = perm[j_p], perm[idx_p]
                a_list = [a_list[p] for p in perm]
                b_list = [b_list[p] for p in perm]

            geom_cache: Dict[Tuple[int, bool], Optional[Dict[str, Any]]] = {}
            atom_match_cache: Dict[Tuple[int, int, bool], Tuple[torch.Tensor, ...]] = {}

            def _get_geom(md: Optional[Dict[str, Any]], m_flip: bool) -> Optional[Dict[str, Any]]:
                if md is None:
                    return None
                key = (id(md), bool(m_flip))
                if key not in geom_cache:
                    geom_cache[key] = self._extract_mol_geom(
                        md, device, mirror_flip=m_flip, w_1hop=w_1hop, w_2hop=w_2hop, w_shell=w_shell
                    )
                return geom_cache[key]

            def _get_atom_match(
                mq: Dict[str, Any], fq: Dict[str, Any], ms: Dict[str, Any], fs: Dict[str, Any], m_flip: bool
            ) -> Tuple[torch.Tensor, ...]:
                key = (id(mq), id(ms), bool(m_flip))
                if key not in atom_match_cache:
                    atom_match_cache[key] = self._atom_support_terms(fq, fs)
                return atom_match_cache[key]

            zero_row = (w_1hop.sum() + w_2hop.sum() + w_shell.sum()) * 0.0
            zero_6 = zero_row.expand(LOCAL_CHIRAL_V2_DIM)
            rows_out: List[torch.Tensor] = []

            for i in range(B):
                ma = a_list[i]
                mb = b_list[i]
                sup_mols = support_mols_list[i] if i < len(support_mols_list) else []
                if ma is None or mb is None or not sup_mols:
                    rows_out.append(zero_6)
                    continue
                fa = _get_geom(ma, mirror_flip)
                fb = _get_geom(mb, mirror_flip)
                if fa is None or fb is None:
                    rows_out.append(zero_6)
                    continue

                d1_a, d1_b, d2_a, d2_b = self._pair_sinkhorn_disagreement(fa, fb)

                # Symmetric 0e query average for unbiased scaffold-similarity support weighting
                # (bit-exact invariant to A <-> B swap AND P = -I mirror flip!)
                if fa["scaf_0e"].shape == fb["scaf_0e"].shape:
                    q_scaf_bar = F.normalize(0.5 * (fa["scaf_0e"] + fb["scaf_0e"]), dim=-1)
                else:
                    q_scaf_bar = None

                lbls_b = support_labels_list[i] if i < len(support_labels_list) else []
                pacts_b = support_pacts_list[i] if i < len(support_pacts_list) else []

                pos_deltas: List[torch.Tensor] = []
                pos_u: List[torch.Tensor] = []
                neg_deltas: List[torch.Tensor] = []
                neg_u: List[torch.Tensor] = []

                for j, smd in enumerate(sup_mols):
                    fs = _get_geom(smd, False)  # NEVER mirror-flip fixed L-amino-acid binding pocket!
                    if fs is None:
                        continue
                    y_s = int(lbls_b[j]) if j < len(lbls_b) else 1
                    p_s = pacts_b[j] if j < len(pacts_b) else None
                    sgn = 1.0 if y_s == 1 else -1.0
                    if p_s is not None and math.isfinite(float(p_s)):
                        mag = 1.0 + 0.25 * max(-2.0, min(2.0, sgn * (float(p_s) - 6.5) / 1.5))
                        m_k = max(0.3, min(1.5, mag))
                    else:
                        m_k = 1.0

                    # Shift similarity by -1.0 so u_k = exp(tau_sup * (sim_0e - 1.0)) * m_k is bounded in (0, 1.5]!
                    if q_scaf_bar is not None and fs["scaf_0e"].shape == q_scaf_bar.shape:
                        sim_scaf = (q_scaf_bar * fs["scaf_0e"]).sum().clamp(-1.0, 1.0)
                    else:
                        sim_scaf = zero_row
                    u_k = torch.exp(self.support_tau * (sim_scaf.detach() - 1.0)) * float(m_k)

                    n1_a, w1_a, n2_a, w2_a, nev_a, wev_a = _get_atom_match(ma, fa, smd, fs, mirror_flip)
                    n1_b, w1_b, n2_b, w2_b, nev_b, wev_b = _get_atom_match(mb, fb, smd, fs, mirror_flip)

                    # Shared pair-symmetric denominators -> exact swap & parity antisymmetry!
                    den1 = 0.5 * ((d1_a * w1_a).sum() + (d1_b * w1_b).sum()) + 0.10
                    ch0_1hop = ((d1_a * n1_a).sum() - (d1_b * n1_b).sum()) / den1

                    den2 = 0.5 * ((d2_a * w2_a).sum() + (d2_b * w2_b).sum()) + 0.10
                    ch1_2hop = ((d2_a * n2_a).sum() - (d2_b * n2_b).sum()) / den2

                    ch2_shell = _odd_cosine(fa["q_shell"], fs["q_shell"]) - _odd_cosine(fb["q_shell"], fs["q_shell"])
                    ch3_rigid = _even_cosine(fa["h_rigid"], fs["h_rigid"]) - _even_cosine(fb["h_rigid"], fs["h_rigid"])
                    ch4_global = _even_cosine(fa["h_global"], fs["h_global"]) - _even_cosine(fb["h_global"], fs["h_global"])

                    den_ev = 0.5 * (wev_a.sum() + wev_b.sum()) + 1.0
                    ch5_local = (nev_a.sum() - nev_b.sum()) / den_ev

                    delta_k = torch.stack([ch0_1hop, ch1_2hop, ch2_shell, ch3_rigid, ch4_global, ch5_local])
                    if y_s == 1:
                        pos_deltas.append(delta_k)
                        pos_u.append(u_k)
                    else:
                        neg_deltas.append(delta_k)
                        neg_u.append(u_k)

                n_pos = len(pos_deltas)
                n_neg = len(neg_deltas)
                if n_pos == 0 and n_neg == 0:
                    rows_out.append(zero_6)
                    continue

                if n_pos > 0 and n_neg > 0:
                    up_t = torch.stack(pos_u)
                    un_t = torch.stack(neg_u)
                    ap = up_t / up_t.sum().clamp_min(1e-8)
                    an = un_t / un_t.sum().clamp_min(1e-8)
                    mu_p = (ap.unsqueeze(-1) * torch.stack(pos_deltas)).sum(dim=0)
                    mu_n = (an.unsqueeze(-1) * torch.stack(neg_deltas)).sum(dim=0)
                    up_bar = up_t.mean()
                    un_bar = un_t.mean()
                    # Strictly [0, 1)-bounded harmonic reliability gate (never explodes on identical scaffolds!)
                    u_eff = (2.0 * up_bar * un_bar) / (up_bar + un_bar + 1e-8)
                    rho = u_eff / (u_eff + self.support_lambda0)
                    rows_out.append(0.5 * rho * (mu_p - mu_n))
                elif n_pos > 0:
                    # Goal C single-class fallback: 0o channels active, 0e channels strictly 0.0!
                    up_t = torch.stack(pos_u)
                    ap = up_t / up_t.sum().clamp_min(1e-8)
                    mu_p = (ap.unsqueeze(-1) * torch.stack(pos_deltas)).sum(dim=0)
                    up_bar = up_t.mean()
                    gate = 0.5 * up_bar / (up_bar + self.support_lambda0)
                    mask_odd = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
                    rows_out.append(gate * mu_p * mask_odd)
                else:
                    un_t = torch.stack(neg_u)
                    an = un_t / un_t.sum().clamp_min(1e-8)
                    mu_n = (an.unsqueeze(-1) * torch.stack(neg_deltas)).sum(dim=0)
                    un_bar = un_t.mean()
                    gate = 0.5 * un_bar / (un_bar + self.support_lambda0)
                    mask_odd = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
                    rows_out.append(-gate * mu_n * mask_odd)

            out = torch.stack(rows_out, dim=0)  # (B, 6)
            if perturb_mode == "random_gaussian" or (perturb_mode == "shuffle" and B <= 1):
                if generator is not None:
                    noise = torch.randn(out.shape, device=generator.device, dtype=torch.float32, generator=generator).to(device)
                else:
                    noise = torch.randn(out.shape, device=device, dtype=torch.float32)
                rms = torch.sqrt((out * out).mean(dim=-1, keepdim=True) + 1e-6).detach()
                has_row = (out.detach().abs().amax(dim=-1, keepdim=True) > 0.0).float()
                out = noise * rms * has_row
            return out

    def forward_pair(
        self,
        mol_a: Optional[Dict[str, Any]],
        mol_b: Optional[Dict[str, Any]],
        support_mols: Sequence[Dict[str, Any]],
        support_labels: Sequence[int],
        support_pacts: Optional[Sequence[Optional[float]]] = None,
        *,
        device: Optional[torch.device] = None,
        mirror_flip: bool = False,
        swap_pairs: bool = False,
        is_zeroed: bool = False,
        perturb_mode: str = "none",
    ) -> torch.Tensor:
        """Convenience single-pair wrapper returning the 6-channel score tensor `(6,)`."""
        dev = device if device is not None else self.channel_logits.device
        pacts = list(support_pacts) if support_pacts is not None else [None] * len(support_mols)
        return self.score_pair_vs_supports(
            [mol_a],
            [mol_b],
            [list(support_mols)],
            [list(support_labels)],
            [pacts],
            device=dev,
            is_zeroed=is_zeroed,
            mirror_flip=mirror_flip,
            swap_pairs=swap_pairs,
            perturb_mode=perturb_mode,
        )[0]
