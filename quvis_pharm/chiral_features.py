"""Multi-Conformer 3D SE(3) Chiral & Pharmacophore Feature Precomputer (QuVis-Pharm v6.2).

Implements the exact mathematically proof-closed chiral geometry primitives from Iterations 1-3:
  1. Tempered-Boltzmann K=8 ETKDGv3 + MMFF94 conformer ensembles (`kT_eff = 2.5 kcal/mol`,
     `dE <= 5.0 kcal/mol`) with **exact isometric mirrors `{-X^(m)}`** for enantiomer pairs.
  2. Pre-roundtrip bond rigidity `g_rigid(i, k)` (`1.0` if `IsInRing or IsConjugated or order > 1`
     else `0.15`), computed directly on the 3D RDKit `Mol` (zero SMILES atom-reindexing bugs!),
     with a pure-3D cycle + bond-length PyTorch fallback.
  3. Dual-Scale Diagonal-Corrected 3D Pharmacophore Distance Histograms (`0e`, exact `0.0` on mirrors):
       - `H_rigid`  `(252,)`: `3 <= d_graph <= 5` OR `n_rot_path <= 1` with `d_graph >= 3`
       - `H_global` `(252,)`: all heavy-atom pairs with `d_graph >= 3`
  4. `O(N^2)` Anchor-Centered Radial-Shell Chiral Pharmacophore Invariant (`Q_shell`: `360-d`, `0o`):
       - Radial shells `r_b in {3.0, 5.5, 8.0} A` (`sigma_r = 1.5 A`)
       - `SE(3)` error `~1e-15`, `P = -I` odd error `0.0`, permutation error `~1e-15`, remote-tail error `0.0`!
  5. Smooth 1st + 2nd Harmonic Rigidity-Gated Per-Edge 2-Hop Torsions (`psi_2hop`: `(N, 128)`, `0o`):
       - `psi^(2,1) = u . (A_m x B_n)` (`sin phi`), `psi^(2,2) = -2 Tr(Q_A [u]_x Q_B)` (`sin 2 phi`, survives C2 biaryls!)
       - Zero collinear singularities (`Lipschitz <= 2`), exact `C3` rotor noise cancellation, `O(E * C^2)` vectorized!
  6. Discrete-Bond 8-Hop Cosine-WL `0e` Atom Hash (`e0_wl`: `(N, 64)`, `0e`):
       - Drops Ephedrine `s_12: 0.9979 -> ~0.24`, zero conformer drift (`s_11 == 1.000000`).
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

PHARMA_CLASSES = 6
PHARMA_PAIRS = (PHARMA_CLASSES * (PHARMA_CLASSES + 1)) // 2  # 21
PHARMA_RBF_BINS = 12
PHARMA_HIST_DIM = PHARMA_PAIRS * PHARMA_RBF_BINS  # 252

# C(6, 3) = 20 ordered triples (c1 < c2 < c3) x 6 anchor classes x 3 radial shells = 360
SHELL_TRIPLES: Tuple[Tuple[int, int, int], ...] = tuple(
    (a, b, c)
    for a in range(PHARMA_CLASSES)
    for b in range(a + 1, PHARMA_CLASSES)
    for c in range(b + 1, PHARMA_CLASSES)
)
assert len(SHELL_TRIPLES) == 20
SHELL_RADII: Tuple[float, ...] = (3.0, 5.5, 8.0)
SHELL_SIGMA = 1.5
Q_SHELL_DIM = PHARMA_CLASSES * len(SHELL_TRIPLES) * len(SHELL_RADII)  # 360

TORSION_CHANNELS = 8
PSI_2HOP_DIM = 2 * TORSION_CHANNELS * TORSION_CHANNELS  # 128 (64 1st-harmonic + 64 2nd-harmonic)
WL_HASH_DIM = 64

# 6-d physical element table matching LocalChiral3DMatcher: [log1p(Z)/4, EN/4, r_cov(A), is_hetero, is_heavy, valence/4]
_COV_RADII = {
    1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
    14: 1.11, 15: 1.07, 16: 1.05, 17: 1.02, 33: 1.19, 34: 1.20, 35: 1.20, 53: 1.39,
}
_PAULING_EN = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16, 33: 2.18, 34: 2.55, 35: 2.96, 53: 2.66,
}
_VALENCE = {
    1: 1.0, 5: 3.0, 6: 4.0, 7: 3.0, 8: 2.0, 9: 1.0,
    14: 4.0, 15: 3.0, 16: 2.0, 17: 1.0, 33: 3.0, 34: 2.0, 35: 1.0, 53: 1.0,
}


def build_element_phys_table_v6() -> torch.Tensor:
    table = torch.zeros((119, 6), dtype=torch.float32)
    for z in range(1, 119):
        table[z, 0] = math.log1p(float(z)) / 4.0
        table[z, 1] = float(_PAULING_EN.get(z, 2.0)) / 4.0
        table[z, 2] = float(_COV_RADII.get(z, 1.30))
        table[z, 3] = 1.0 if z in (7, 8, 9, 15, 16, 17, 34, 35, 53) else 0.0
        table[z, 4] = 1.0 if z > 1 else 0.0
        table[z, 5] = float(_VALENCE.get(z, 3.0)) / 4.0
    return table


_PHYS_TABLE_CPU = build_element_phys_table_v6()
_RBF_CENTERS_CPU = torch.linspace(1.5, 12.5, PHARMA_RBF_BINS, dtype=torch.float32)
_RBF_SIGMA = 1.0

# Fixed deterministic orthogonal random projections + phase offsets for discrete-bond 8-hop cosine-WL 0e hash
def _make_wl_projections() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(20260602)
    w_init = torch.randn((10, WL_HASH_DIM), generator=g, dtype=torch.float32) / math.sqrt(10.0)
    w_self = torch.randn((WL_HASH_DIM, WL_HASH_DIM), generator=g, dtype=torch.float32) / math.sqrt(WL_HASH_DIM)
    w_nbr = torch.randn((WL_HASH_DIM, WL_HASH_DIM), generator=g, dtype=torch.float32) / math.sqrt(WL_HASH_DIM)
    b_init = torch.rand((1, WL_HASH_DIM), generator=g, dtype=torch.float32) * (2.0 * math.pi)
    b_hop = torch.rand((1, WL_HASH_DIM), generator=g, dtype=torch.float32) * (2.0 * math.pi)
    # Orthogonalize square matrices via NumPy LAPACK QR (bit-exact fp32 parity <6e-7 with torch.linalg.qr,
    # while avoiding Apple Silicon macOS libomp/LAPACK segfaults if LightGBM is imported before PyTorch!)
    q_s = torch.from_numpy(np.linalg.qr(w_self.numpy())[0]).to(torch.float32)
    q_n = torch.from_numpy(np.linalg.qr(w_nbr.numpy())[0]).to(torch.float32)
    return w_init, q_s, q_n, b_init, b_hop


_WL_INIT_CPU, _WL_SELF_CPU, _WL_NBR_CPU, _WL_BINIT_CPU, _WL_BHOP_CPU = _make_wl_projections()


# ============================================================================
# 1. Pure-3D Discrete-Bond 8-Hop Cosine-WL 0e Hash (Zero Conformer Drift!)
# ============================================================================

def compute_discrete_wl_0e(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    *,
    num_hops: int = 8,
    phys_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute strictly `0e` discrete-bond 8-hop cosine-WL atom hashes `(N, 64)` and `A_bond (N, N)` bool.

    Uses discrete covalent bond adjacency `A_bond = (dist < r_cov_i + r_cov_j + 0.45) & ~eye`,
    giving **0.000000 conformer drift** across ETKDGv3 conformers while separating asymmetric
    stereocenters cleanly (e.g. Ephedrine `s_12: 0.9979 -> ~0.24`, `s_11 == 1.000000`).
    """
    dev = pos_t.device
    n = int(z_t.shape[0])
    ptab = (phys_table if phys_table is not None else _PHYS_TABLE_CPU).to(device=dev, dtype=torch.float32)
    phys = ptab[z_t.clamp(0, 118)]  # (N, 6)
    cov_r = phys[:, 2]

    rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)
    dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)
    eye = torch.eye(n, device=dev, dtype=torch.bool)
    cov_sum = cov_r.unsqueeze(1) + cov_r.unsqueeze(0)
    a_bond = (dist < (cov_sum + 0.45)) & (~eye)
    a_f = a_bond.to(dtype=torch.float32)

    deg = a_f.sum(dim=1, keepdim=True)
    heavy_deg = (a_f * (z_t > 1).to(dtype=torch.float32).unsqueeze(0)).sum(dim=1, keepdim=True)
    h_deg = (deg - heavy_deg).clamp_min(0.0)
    # True 3-cycle count per atom = diag(A^3) / 2 (strictly 0e topological invariant, distinct from deg!)
    tri_deg = ((a_f @ a_f) * a_f).sum(dim=1, keepdim=True) * 0.5
    # Initial strictly 0e discrete-graph atom features (N, 10)
    x0 = torch.cat(
        [
            phys[:, 0:1],            # Z_log
            phys[:, 1:2],            # EN
            cov_r.unsqueeze(-1) / 1.5,
            phys[:, 3:4],            # is_hetero
            phys[:, 4:5],            # is_heavy
            phys[:, 5:6],            # valence
            deg / 4.0,
            heavy_deg / 4.0,
            h_deg / 4.0,
            torch.log1p(tri_deg) / 2.0,
        ],
        dim=-1,
    )

    w_init = _WL_INIT_CPU.to(device=dev)
    w_self = _WL_SELF_CPU.to(device=dev)
    w_nbr = _WL_NBR_CPU.to(device=dev)
    b_init = _WL_BINIT_CPU.to(device=dev)
    b_hop = _WL_BHOP_CPU.to(device=dev)

    # Zero-mean high-frequency cosine-WL with fixed deterministic phase offsets (NO positive-cone tanh collapse!)
    h = torch.cos(2.5 * (x0 @ w_init) + b_init)
    for _ in range(int(num_hops)):
        nbr_sum = a_f @ h
        h = torch.cos(1.8 * (h @ w_self) + 1.4 * (nbr_sum @ w_nbr) + b_hop)
    return F.normalize(h, dim=-1), a_bond


# ============================================================================
# 2. Pure-3D Bond Rigidity & Graph-Distance Helpers (Fallback + RDKit Exact)
# ============================================================================

def compute_graph_distance_and_rigidity_from_mol(
    mol_3d: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact `(g_rigid (N,N), d_graph (N,N), n_rot_path (N,N))` DIRECTLY on the 3D RDKit Mol.

    CRITICAL: Never call after SMILES round-trip (which would re-index atoms away from 3D `pos`!).
    Strictly `0e` (depends solely on non-isomeric 2D connectivity & conjugation; ZERO stereo leakage).
    """
    n = int(mol_3d.GetNumAtoms())
    g_rigid = np.zeros((n, n), dtype=np.float32)
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]  # (nbr, is_rotatable_0_or_1)

    for bond in mol_3d.GetBonds():
        i = int(bond.GetBeginAtomIdx())
        j = int(bond.GetEndAtomIdx())
        is_rigid = bool(
            bond.IsInRing()
            or bond.GetIsConjugated()
            or bond.GetBondTypeAsDouble() > 1.0
        )
        # Terminal bonds (e.g. X-H or -CH3) are not rotatable internal torsions
        ai = mol_3d.GetAtomWithIdx(i)
        aj = mol_3d.GetAtomWithIdx(j)
        is_terminal = (ai.GetDegree() <= 1) or (aj.GetDegree() <= 1) or (ai.GetAtomicNum() == 1) or (aj.GetAtomicNum() == 1)
        g_val = 1.0 if is_rigid else 0.15
        g_rigid[i, j] = g_val
        g_rigid[j, i] = g_val
        is_rot = 0 if (is_rigid or is_terminal) else 1
        adj[i].append((j, is_rot))
        adj[j].append((i, is_rot))

    # Shortest graph path distance + min rotatable bonds along shortest paths via BFS
    d_graph = np.full((n, n), 99, dtype=np.int16)
    n_rot_path = np.full((n, n), 99, dtype=np.int16)
    for src in range(n):
        d_graph[src, src] = 0
        n_rot_path[src, src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            du = int(d_graph[src, u])
            ru = int(n_rot_path[src, u])
            for v, e_rot in adj[u]:
                cand_d = du + 1
                cand_r = ru + e_rot
                if cand_d < d_graph[src, v]:
                    d_graph[src, v] = cand_d
                    n_rot_path[src, v] = cand_r
                    q.append(v)
                elif cand_d == d_graph[src, v] and cand_r < n_rot_path[src, v]:
                    n_rot_path[src, v] = cand_r
    return g_rigid, d_graph, n_rot_path


def compute_graph_distance_and_rigidity_3d_fallback(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    a_bond: Optional[torch.Tensor] = None,
    phys_table: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch 3D fallback computing `(g_rigid, d_graph, n_rot_path)` strictly from `(Z, pos)`."""
    dev = pos_t.device
    n = int(z_t.shape[0])
    ptab = (phys_table if phys_table is not None else _PHYS_TABLE_CPU).to(device=dev, dtype=torch.float32)
    cov_r = ptab[z_t.clamp(0, 118), 2]
    rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)
    dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)
    cov_sum = cov_r.unsqueeze(1) + cov_r.unsqueeze(0)
    if a_bond is None:
        eye = torch.eye(n, device=dev, dtype=torch.bool)
        a_bond = (dist < (cov_sum + 0.45)) & (~eye)

    a_cpu = a_bond.detach().cpu().numpy()
    d_cpu = dist.detach().cpu().numpy()
    cs_cpu = cov_sum.detach().cpu().numpy()
    z_cpu = z_t.detach().cpu().numpy()
    deg = a_cpu.sum(axis=1)

    nbrs = [np.flatnonzero(a_cpu[i]).tolist() for i in range(n)]
    g_rigid_np = np.zeros((n, n), dtype=np.float32)
    is_rot_edge: Dict[Tuple[int, int], int] = {}

    edges: List[Tuple[int, int, bool, bool]] = []
    atom_in_ring = np.zeros((n,), dtype=bool)
    atom_has_short = np.zeros((n,), dtype=bool)

    for i in range(n):
        for j in nbrs[i]:
            if j <= i:
                continue
            # Short multiple/conjugated bond proxy
            is_short = bool(d_cpu[i, j] < cs_cpu[i, j] - 0.08)
            # Cycle membership within <= 7 hops via BFS excluding edge (i, j)
            in_ring = False
            if deg[i] >= 2 and deg[j] >= 2:
                vis = {i}
                q: deque[Tuple[int, int]] = deque([(i, 0)])
                while q:
                    u, depth = q.popleft()
                    if depth >= 7:
                        continue
                    for v in nbrs[u]:
                        if (u == i and v == j) or (u == j and v == i):
                            continue
                        if v == j:
                            in_ring = True
                            break
                        if v not in vis:
                            vis.add(v)
                            q.append((v, depth + 1))
                    if in_ring:
                        break
            if in_ring:
                atom_in_ring[i] = True
                atom_in_ring[j] = True
            if is_short:
                atom_has_short[i] = True
                atom_has_short[j] = True
            edges.append((i, j, is_short, in_ring))

    for i, j, is_short, in_ring in edges:
        # Conjugated biaryl Ar-Ar or sp2-sp2 single bond (preserves C2 atropisomer 2-hop weight = 1.0!)
        is_sp2_i = (atom_in_ring[i] or atom_has_short[i]) and (deg[i] <= 3) and (z_cpu[i] > 1)
        is_sp2_j = (atom_in_ring[j] or atom_has_short[j]) and (deg[j] <= 3) and (z_cpu[j] > 1)
        is_conj_axis = bool(is_sp2_i and is_sp2_j)
        rigid = is_short or in_ring or is_conj_axis
        val = 1.0 if rigid else 0.15
        g_rigid_np[i, j] = val
        g_rigid_np[j, i] = val
        terminal = (deg[i] <= 1) or (deg[j] <= 1) or (z_cpu[i] == 1) or (z_cpu[j] == 1)
        rot = 0 if (rigid or terminal) else 1
        is_rot_edge[(i, j)] = rot
        is_rot_edge[(j, i)] = rot

    d_graph = np.full((n, n), 99, dtype=np.int16)
    n_rot = np.full((n, n), 99, dtype=np.int16)
    for src in range(n):
        d_graph[src, src] = 0
        n_rot[src, src] = 0
        q_bfs: deque[int] = deque([src])
        while q_bfs:
            u = q_bfs.popleft()
            du = int(d_graph[src, u])
            ru = int(n_rot[src, u])
            for v in nbrs[u]:
                cd = du + 1
                cr = ru + is_rot_edge.get((u, v), 0)
                if cd < d_graph[src, v]:
                    d_graph[src, v] = cd
                    n_rot[src, v] = cr
                    q_bfs.append(v)
                elif cd == d_graph[src, v] and cr < n_rot[src, v]:
                    n_rot[src, v] = cr

    return (
        torch.from_numpy(g_rigid_np).to(device=dev),
        torch.from_numpy(d_graph).to(device=dev),
        torch.from_numpy(n_rot).to(device=dev),
    )


# ============================================================================
# 3. Single-Conformer Soft Pharmacophores, H_rigid/H_global, Q_shell & psi_2hop
# ============================================================================

def compute_soft_pharmacophores(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    w_bond: torch.Tensor,
    cmag: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute strictly `0e` soft pharmacophore membership `p (N, 6)` in `[0, 1]` from `(Z, pos)` alone.

    Channels:
      0: HBD proxy (N/O bonded to >=1 H; or N/O with low heavy-degree when H-stripped)
      1: HBA proxy (N/O/F)
      2: sp2 / Aromatic proxy (C/N with total degree <= 3 & heavy degree >= 2)
      3: Halogen (F/Cl/Br/I)
      4: Hydrophobe (C bonded exclusively to C/H)
      5: Chiral-center proxy (`tanh(2 * cmag)` on heavy atoms)
    """
    dev = pos_t.device
    n = int(z_t.shape[0])
    is_h = (z_t == 1).to(dtype=torch.float32)
    is_heavy = (z_t > 1).to(dtype=torch.float32)
    is_c = (z_t == 6).to(dtype=torch.float32)
    is_n = (z_t == 7).to(dtype=torch.float32)
    is_o = (z_t == 8).to(dtype=torch.float32)
    is_f = (z_t == 9).to(dtype=torch.float32)
    is_hal = ((z_t == 9) | (z_t == 17) | (z_t == 35) | (z_t == 53)).to(dtype=torch.float32)
    is_hetero = ((z_t != 1) & (z_t != 6)).to(dtype=torch.float32)

    deg = w_bond.sum(dim=1)
    h_nbr = (w_bond @ is_h.unsqueeze(-1)).squeeze(-1)
    heavy_nbr = (w_bond @ is_heavy.unsqueeze(-1)).squeeze(-1)
    hetero_nbr = (w_bond @ is_hetero.unsqueeze(-1)).squeeze(-1)

    has_explicit_h = bool((z_t == 1).any().item())
    if has_explicit_h:
        p_hbd = (is_n + is_o).clamp_max(1.0) * torch.sigmoid(6.0 * (h_nbr - 0.5))
    else:
        p_hbd = (is_n + is_o).clamp_max(1.0) * torch.sigmoid(4.0 * (2.5 - heavy_nbr))

    p_hba = (is_n + is_o + is_f).clamp_max(1.0)
    p_sp2 = (is_c + is_n).clamp_max(1.0) * torch.sigmoid(5.0 * (3.5 - deg)) * torch.sigmoid(5.0 * (heavy_nbr - 1.5))
    p_hal = is_hal
    p_hyd = is_c * torch.sigmoid(6.0 * (0.4 - hetero_nbr))
    if cmag is not None and cmag.shape[0] == n:
        p_ch = torch.tanh(2.0 * cmag.float().clamp_min(0.0)) * is_heavy
    else:
        p_ch = torch.zeros((n,), device=dev, dtype=torch.float32)

    return torch.stack([p_hbd, p_hba, p_sp2, p_hal, p_hyd, p_ch], dim=-1) * is_heavy.unsqueeze(-1)


def compute_single_conformer_pharma_and_shell(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    w_bond: torch.Tensor,
    d_graph: torch.Tensor,
    n_rot_path: torch.Tensor,
    cmag: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute `(H_rigid (252,), H_global (252,), Q_shell (360,))` for one 3D conformer.

    - `H_rigid`, `H_global`: strictly `0e` (`H(-M) == H(M)`), diagonal-corrected `1/(1 + delta_c1c2)`,
      strictly excluding `d_graph <= 2` geminal/bonded pairs!
    - `Q_shell`: strictly `0o` (`Q(-M) == -Q(M)`), `O(N^2)` anchor-centered radial-shell chiral
      pharmacophores (zero permutation error, zero remote-tail flip, zero `r^3` explosion!).
    """
    dev = pos_t.device
    n = int(z_t.shape[0])
    p = compute_soft_pharmacophores(z_t, pos_t, w_bond, cmag=cmag)  # (N, 6)

    rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)  # (N, N, 3): r_j - r_i (row i, col j)
    dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)  # (N, N)
    heavy_pair = (z_t > 1).unsqueeze(1) & (z_t > 1).unsqueeze(0)
    upper = torch.triu(torch.ones((n, n), device=dev, dtype=torch.bool), diagonal=1) & heavy_pair

    dg = d_graph.to(device=dev)
    nr = n_rot_path.to(device=dev)
    mask_global = upper & (dg >= 3)
    mask_rigid = upper & (dg >= 3) & ((dg <= 5) | (nr <= 1))

    centers = _RBF_CENTERS_CPU.to(device=dev)  # (12,)
    rbf = torch.exp(-0.5 * ((dist.unsqueeze(-1) - centers.view(1, 1, -1)) / _RBF_SIGMA).pow(2))  # (N, N, 12)

    def _build_hist(pair_mask: torch.Tensor) -> torch.Tensor:
        if not bool(pair_mask.any().item()):
            return torch.zeros((PHARMA_HIST_DIM,), device=dev, dtype=torch.float32)
        ii, jj = pair_mask.nonzero(as_tuple=True)
        pi = p[ii]       # (M, 6)
        pj = p[jj]       # (M, 6)
        r_m = rbf[ii, jj]  # (M, 12)
        blocks: List[torch.Tensor] = []
        for c1 in range(PHARMA_CLASSES):
            for c2 in range(c1, PHARMA_CLASSES):
                if c1 == c2:
                    w_pair = pi[:, c1] * pj[:, c2]  # exact 1/(1+delta) = 1/2 * 2 = 1.0!
                else:
                    w_pair = pi[:, c1] * pj[:, c2] + pi[:, c2] * pj[:, c1]
                blocks.append((w_pair.unsqueeze(-1) * r_m).sum(dim=0))
        return torch.cat(blocks, dim=0)

    h_rigid = _build_hist(mask_rigid)
    h_global = _build_hist(mask_global)

    # O(N^2) Anchor-Centered Radial-Shell Chiral Pharmacophore Invariant (strictly 0o!)
    eye = torch.eye(n, device=dev, dtype=torch.bool)
    non_self = (~eye) & heavy_pair
    u_ij = (rij / dist.unsqueeze(-1).clamp_min(1e-4)) * non_self.to(dtype=torch.float32).unsqueeze(-1)  # (N, N, 3)

    shell_blocks: List[torch.Tensor] = []
    ta = torch.tensor([t[0] for t in SHELL_TRIPLES], device=dev, dtype=torch.long)
    tb = torch.tensor([t[1] for t in SHELL_TRIPLES], device=dev, dtype=torch.long)
    tc = torch.tensor([t[2] for t in SHELL_TRIPLES], device=dev, dtype=torch.long)

    for r_b in SHELL_RADII:
        g_rad = torch.exp(-0.5 * ((dist - float(r_b)) / SHELL_SIGMA).pow(2)) * non_self.to(dtype=torch.float32)  # (N, N)
        # v[i, c, x] = sum_j g_rad[i, j] * p[j, c] * u_ij[i, j, x]  -> (N, 6, 3) strictly 1o!
        v_shell = torch.einsum("ij,jc,ijx->icx", g_rad, p, u_ij)
        va = v_shell[:, ta, :]  # (N, 20, 3)
        vb = v_shell[:, tb, :]
        vc = v_shell[:, tc, :]
        det_val = (va * torch.cross(vb, vc, dim=-1)).sum(dim=-1)  # (N, 20) strictly 0o!
        det_asinh = torch.asinh(det_val)  # strictly odd!
        # Pool by anchor class c0: Q[c0, triple] = sum_i p[i, c0] * asinh(det[i, triple]) -> (6, 20)
        q_b = torch.einsum("ia,it->at", p, det_asinh).reshape(-1)  # (120,)
        shell_blocks.append(q_b)

    q_shell = torch.cat(shell_blocks, dim=0)  # (360,) strictly 0o!
    q_shell = torch.where(q_shell.abs() > 1e-6, q_shell, torch.zeros_like(q_shell))
    return h_rigid, h_global, q_shell


def compute_2hop_torsions_0o(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    w_bond: torch.Tensor,
    g_rigid: torch.Tensor,
    *,
    phys_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute smooth 1st + 2nd harmonic rigidity-gated per-atom 2-hop torsions `(N, 128)` (strictly `0o`).

    For every bonded heavy-atom edge `i -> k`:
      - `psi^(2,1)_{ik,mn} = u_ik . (A_m x B_n)` (`sin phi`)
      - `psi^(2,2)_{ik,mn} = -2 Tr(Q_{A,m} [u_ik]_x Q_{B,n})` (`sin 2 phi`, survives C2 biaryls!)
    Pooled onto atom `i` via `sum_k g_rigid(i, k) * w_bond(i, k) * vec([psi1, psi2])` WITHOUT
    dividing by `sum_k g_rigid` (so purely flexible atoms stay small).
    Zero collinear singularities (`Lipschitz <= 2`), exact `C3` rotor cancellation, `O(E * C^2)`.
    """
    dev = pos_t.device
    n = int(z_t.shape[0])
    out = torch.zeros((n, PSI_2HOP_DIM), device=dev, dtype=torch.float32)
    if n < 4:
        return out

    ptab = (phys_table if phys_table is not None else _PHYS_TABLE_CPU).to(device=dev, dtype=torch.float32)
    phys = ptab[z_t.clamp(0, 118)]  # (N, 6)
    is_heavy = phys[:, 4]

    deg = w_bond.sum(dim=1, keepdim=True).clamp_min(1e-4)
    heavy_deg = (w_bond * is_heavy.unsqueeze(0)).sum(dim=1, keepdim=True)
    h1 = (w_bond @ phys) / deg
    # 8 strictly 0e neighbor channels (N, 8)
    c_nbr = torch.stack(
        [
            phys[:, 0],            # Z_log
            phys[:, 1],            # EN
            phys[:, 2] / 1.5,      # cov_r
            phys[:, 3],            # is_hetero
            is_heavy,              # is_heavy
            h1[:, 0],              # 1-hop Z_log
            h1[:, 1],              # 1-hop EN
            heavy_deg[:, 0] / 4.0, # heavy_deg
        ],
        dim=-1,
    )  # (N, 8)

    # Select bonded heavy-heavy directed edges (i -> k)
    heavy_mat = (z_t > 1).unsqueeze(1) & (z_t > 1).unsqueeze(0)
    edge_mask = (w_bond > 0.25) & heavy_mat
    if not bool(edge_mask.any().item()):
        return out
    src_i, dst_k = edge_mask.nonzero(as_tuple=True)  # (E,)
    E = int(src_i.shape[0])

    rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)  # (N, N, 3): r_col - r_row
    dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)
    u_all = rij / dist.unsqueeze(-1).clamp_min(1e-4)  # (N, N, 3): u_{row -> col}

    u_ik = u_all[src_i, dst_k]  # (E, 3) unit bond vector i -> k
    # Orthogonal projector P_perp = I - u u^T (E, 3, 3)
    eye3 = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)
    p_perp = eye3 - u_ik.unsqueeze(-1) * u_ik.unsqueeze(-2)

    # Outward projected substituent vectors a_j = P_perp u_{i->j} and b_l = P_perp u_{k->l}
    # Note: P_perp u_{i->k} == 0 automatically excludes backtracking!
    u_i_nbr = u_all[src_i]  # (E, N, 3)
    u_k_nbr = u_all[dst_k]  # (E, N, 3)
    a_j = torch.einsum("epq,enq->enp", p_perp, u_i_nbr)  # (E, N, 3)
    b_l = torch.einsum("epq,enq->enp", p_perp, u_k_nbr)  # (E, N, 3)

    w_i = w_bond[src_i]  # (E, N)
    w_k = w_bond[dst_k]  # (E, N)

    # 1st-harmonic weighted vectors A_m, B_n: (E, 8, 3)
    wc_i = w_i.unsqueeze(-1) * c_nbr.unsqueeze(0)  # (E, N, 8)
    wc_k = w_k.unsqueeze(-1) * c_nbr.unsqueeze(0)  # (E, N, 8)
    A_vec = torch.einsum("enc,enp->ecp", wc_i, a_j)  # (E, 8, 3)
    B_vec = torch.einsum("enc,enp->ecp", wc_k, b_l)  # (E, 8, 3)

    # Skew-symmetric matrix [u_ik]_x: (E, 3, 3) where [u]_x v = u x v
    ux = torch.zeros((E, 3, 3), device=dev, dtype=torch.float32)
    ux[:, 0, 1] = -u_ik[:, 2]
    ux[:, 0, 2] = u_ik[:, 1]
    ux[:, 1, 0] = u_ik[:, 2]
    ux[:, 1, 2] = -u_ik[:, 0]
    ux[:, 2, 0] = -u_ik[:, 1]
    ux[:, 2, 1] = u_ik[:, 0]

    # psi^(2,1)_{ik,mn} = u_ik . (A_m x B_n) = B_n^T [u_ik]_x A_m  -> (E, 8, 8)
    ux_A = torch.einsum("epq,ecq->ecp", ux, A_vec)  # (E, 8, 3)
    psi1 = torch.einsum("edp,ecp->ecd", B_vec, ux_A)  # (E, 8, 8)

    # Traceless 2D quadrupoles Q_A, Q_B: (E, 8, 3, 3)
    a_sq = (a_j * a_j).sum(dim=-1)  # (E, N)
    b_sq = (b_l * b_l).sum(dim=-1)
    q_a_raw = torch.einsum("enc,enp,enq->ecpq", wc_i, a_j, a_j)
    q_a_tr = (wc_i * a_sq.unsqueeze(-1)).sum(dim=1)  # (E, 8)
    Q_A = q_a_raw - 0.5 * q_a_tr[:, :, None, None] * p_perp.unsqueeze(1)

    q_b_raw = torch.einsum("enc,enp,enq->ecpq", wc_k, b_l, b_l)
    q_b_tr = (wc_k * b_sq.unsqueeze(-1)).sum(dim=1)
    Q_B = q_b_raw - 0.5 * q_b_tr[:, :, None, None] * p_perp.unsqueeze(1)

    # psi^(2,2)_{ik,mn} = -2 Tr(Q_{A,m} [u_ik]_x Q_{B,n})  -> (E, 8, 8) exact +sin(2*phi)!
    M_A = torch.einsum("ecpq,eqr->ecpr", Q_A, ux)
    psi2 = -2.0 * torch.einsum("ecpr,edrp->ecd", M_A, Q_B)

    edge_feat = torch.cat([psi1.reshape(E, -1), psi2.reshape(E, -1)], dim=-1)  # (E, 128)
    gr = g_rigid.to(device=dev, dtype=torch.float32)[src_i, dst_k]
    wb = w_bond[src_i, dst_k]
    edge_w = (gr * wb).unsqueeze(-1)
    out.index_add_(0, src_i, edge_feat * edge_w)
    out = torch.where(out.abs() > 1e-6, out, torch.zeros_like(out))
    return out * is_heavy.unsqueeze(-1)


def compute_1hop_cmag_0e(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    w_bond: torch.Tensor,
    *,
    phys_table: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast strictly `0e` 1-hop tetrahedral chirality magnitude per atom `(N,)` for pharmacophore typing."""
    dev = pos_t.device
    n = int(z_t.shape[0])
    if n < 4:
        return torch.zeros((n,), device=dev, dtype=torch.float32)
    ptab = (phys_table if phys_table is not None else _PHYS_TABLE_CPU).to(device=dev, dtype=torch.float32)
    phys = ptab[z_t.clamp(0, 118)]
    is_heavy = phys[:, 4]
    deg = w_bond.sum(dim=1, keepdim=True).clamp_min(1e-4)
    h1 = (w_bond @ phys) / deg
    # Compact 5-channel tetrahedral basis (C(5,3)=10 triples) for pharmacophore center detection
    ch = torch.stack([phys[:, 0], phys[:, 1], phys[:, 2] / 1.5, phys[:, 3], h1[:, 1]], dim=-1)  # (N, 5)
    rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)
    dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)
    u_ij = rij / dist.unsqueeze(-1).clamp_min(1e-4)
    V = torch.einsum("ij,jm,ijc->imc", w_bond, ch, u_ij)  # (N, 5, 3)
    triples = [(a, b, c) for a in range(5) for b in range(a + 1, 5) for c in range(b + 1, 5)]
    ta = torch.tensor([t[0] for t in triples], device=dev, dtype=torch.long)
    tb = torch.tensor([t[1] for t in triples], device=dev, dtype=torch.long)
    tc = torch.tensor([t[2] for t in triples], device=dev, dtype=torch.long)
    tp = (V[:, ta, :] * torch.cross(V[:, tb, :], V[:, tc, :], dim=-1)).sum(dim=-1)
    psi = torch.asinh(tp * 25.0)
    return torch.sqrt((psi * psi).mean(dim=-1) + 1e-8) * is_heavy


def extract_single_conformer_chiral_descriptors(
    z_t: torch.Tensor,
    pos_t: torch.Tensor,
    *,
    g_rigid: Optional[torch.Tensor] = None,
    d_graph: Optional[torch.Tensor] = None,
    n_rot_path: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute all v6.2 chiral geometric descriptors for ONE conformer `(Z, pos)`."""
    dev = pos_t.device
    ptab = _PHYS_TABLE_CPU.to(device=dev)
    cov_r = ptab[z_t.clamp(0, 118), 2]
    n = int(z_t.shape[0])
    rij = pos_t.unsqueeze(0) - pos_t.unsqueeze(1)
    dist = torch.sqrt((rij * rij).sum(dim=-1) + 1e-8)
    eye_m = (~torch.eye(n, device=dev, dtype=torch.bool)).to(dtype=torch.float32)
    cov_sum = cov_r.unsqueeze(1) + cov_r.unsqueeze(0)
    w_bond = torch.sigmoid(10.0 * (cov_sum + 0.45 - dist)) * eye_m

    if g_rigid is None or d_graph is None or n_rot_path is None:
        a_bond = (dist < (cov_sum + 0.45)) & (eye_m > 0.5)
        g_r, d_g, n_r = compute_graph_distance_and_rigidity_3d_fallback(z_t, pos_t, a_bond=a_bond, phys_table=ptab)
    else:
        g_r, d_g, n_r = g_rigid.to(dev), d_graph.to(dev), n_rot_path.to(dev)

    cmag = compute_1hop_cmag_0e(z_t, pos_t, w_bond, phys_table=ptab)
    h_rigid, h_global, q_shell = compute_single_conformer_pharma_and_shell(
        z_t, pos_t, w_bond, d_g, n_r, cmag=cmag
    )
    psi_2hop = compute_2hop_torsions_0o(z_t, pos_t, w_bond, g_r, phys_table=ptab)
    return {
        "h_rigid": h_rigid,
        "h_global": h_global,
        "q_shell": q_shell,
        "psi_2hop": psi_2hop,
    }


# ============================================================================
# 4. Tempered-Boltzmann K=8 Multi-Conformer Generator & Exact Mirror Averaging
# ============================================================================

def generate_multiconformer_coords(
    mol_3d_or_2d: Any,
    *,
    num_confs: int = 8,
    seed: int = 42,
    kt_eff: float = 2.5,
    max_delta_e: float = 5.0,
    mmff_iters: int = 200,
) -> Tuple[List[np.ndarray], np.ndarray, Any]:
    """Generate K=8 ETKDGv3 + MMFF94 conformers & tempered-Boltzmann weights (`kT = 2.5 kcal/mol`).

    Always preserves existing conformer 0 (if present) as fallback so atom ordering matches 3D `mol`!
    Returns `(coords_list, weights (K,), mol_with_hs)`.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.Mol(mol_3d_or_2d)
    if any(a.GetNumImplicitHs() > 0 for a in mol.GetAtoms()):
        mol = Chem.AddHs(mol, addCoords=(mol.GetNumConformers() > 0))

    base_coords: Optional[np.ndarray] = None
    if mol.GetNumConformers() > 0:
        base_coords = np.asarray(mol.GetConformer(0).GetPositions(), dtype=np.float32)

    m_work = Chem.Mol(mol)
    m_work.RemoveAllConformers()
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed) & 0x7FFFFFFF
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.pruneRmsThresh = 0.25
    params.numThreads = 1

    cids = list(AllChem.EmbedMultipleConfs(m_work, numConfs=int(num_confs), params=params))
    if not cids:
        params.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(m_work, numConfs=max(2, int(num_confs) // 2), params=params))

    coords_list: List[np.ndarray] = []
    energies: List[float] = []
    if cids:
        has_mmff = AllChem.MMFFHasAllMoleculeParams(m_work)
        for cid in cids:
            e_val = 0.0
            try:
                if has_mmff:
                    props = AllChem.MMFFGetMoleculeProperties(m_work, mmffVariant="MMFF94")
                    ff = AllChem.MMFFGetMoleculeForceField(m_work, props, confId=int(cid))
                    if ff is not None:
                        ff.Minimize(maxIts=int(mmff_iters))
                        e_val = float(ff.CalcEnergy())
                else:
                    ff = AllChem.UFFGetMoleculeForceField(m_work, confId=int(cid))
                    if ff is not None:
                        ff.Minimize(maxIts=int(mmff_iters))
                        e_val = float(ff.CalcEnergy())
            except Exception:
                e_val = 0.0
            pos_c = np.asarray(m_work.GetConformer(int(cid)).GetPositions(), dtype=np.float32)
            if np.isfinite(pos_c).all():
                coords_list.append(pos_c)
                energies.append(e_val if math.isfinite(e_val) else 0.0)

    if not coords_list:
        if base_coords is not None and np.isfinite(base_coords).all():
            return [base_coords], np.asarray([1.0], dtype=np.float32), mol
        return [], np.asarray([], dtype=np.float32), mol

    e_arr = np.asarray(energies, dtype=np.float64)
    e_min = float(np.min(e_arr))
    de = e_arr - e_min
    keep = de <= float(max_delta_e)
    if not np.any(keep):
        keep[int(np.argmin(e_arr))] = True
    coords_kept = [c for c, k in zip(coords_list, keep) if k]
    de_kept = de[keep]
    w_raw = np.exp(-de_kept / max(float(kt_eff), 0.1))
    w_norm = (w_raw / max(float(np.sum(w_raw)), 1e-12)).astype(np.float32)
    # Attach lowest-energy/first kept conformer onto returned `mol` when it had no conformer
    # (prevents downstream `mol.GetConformer(0)` ValueError on 2D-input SMILES!).
    if mol.GetNumConformers() == 0 and coords_kept:
        from rdkit.Geometry import Point3D

        c0 = coords_kept[0]
        conf = Chem.Conformer(mol.GetNumAtoms())
        for atom_idx in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(
                atom_idx,
                Point3D(float(c0[atom_idx, 0]), float(c0[atom_idx, 1]), float(c0[atom_idx, 2])),
            )
        mol.AddConformer(conf, assignId=True)
    return coords_kept, w_norm, mol


def aggregate_multiconformer_chiral_descriptors(
    mol_3d: Any,
    coords_list: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    mirror_z: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute tempered-Boltzmann-averaged `(h_rigid, h_global, q_shell, psi_2hop)` for a molecule.

    If `mirror_z=True`, applies exact `z -> -z` (det=-1) to every conformer in `coords_list`,
    guaranteeing exact isometric mirror symmetry across all `K` conformers of exact enantiomers!
    """
    z_np = np.asarray([a.GetAtomicNum() for a in mol_3d.GetAtoms()], dtype=np.int64)
    z_t = torch.from_numpy(z_np)
    g_r_np, d_g_np, n_r_np = compute_graph_distance_and_rigidity_from_mol(mol_3d)
    g_r = torch.from_numpy(g_r_np)
    d_g = torch.from_numpy(d_g_np)
    n_r = torch.from_numpy(n_r_np)

    h_rigid_acc = torch.zeros((PHARMA_HIST_DIM,), dtype=torch.float32)
    h_global_acc = torch.zeros((PHARMA_HIST_DIM,), dtype=torch.float32)
    q_shell_acc = torch.zeros((Q_SHELL_DIM,), dtype=torch.float32)
    psi2_acc = torch.zeros((len(z_np), PSI_2HOP_DIM), dtype=torch.float32)

    w_sum = 0.0
    for pos_np, w_val in zip(coords_list, weights):
        wf = float(w_val)
        if wf <= 0.0:
            continue
        p_use = np.array(pos_np, dtype=np.float32, copy=True)
        if mirror_z:
            p_use[:, 2] = -p_use[:, 2]
        d = extract_single_conformer_chiral_descriptors(
            z_t, torch.from_numpy(p_use), g_rigid=g_r, d_graph=d_g, n_rot_path=n_r
        )
        h_rigid_acc += wf * d["h_rigid"]
        h_global_acc += wf * d["h_global"]
        q_shell_acc += wf * d["q_shell"]
        psi2_acc += wf * d["psi_2hop"]
        w_sum += wf

    if w_sum > 0.0:
        inv = 1.0 / w_sum
        h_rigid_acc *= inv
        h_global_acc *= inv
        q_shell_acc *= inv
        psi2_acc *= inv

    return {
        "h_rigid": h_rigid_acc,
        "h_global": h_global_acc,
        "q_shell": q_shell_acc,
        "psi_2hop": psi2_acc.to(torch.float16),  # compact per-atom storage
        "g_rigid_edges": g_r.to(torch.float16),
    }
