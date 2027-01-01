# QuVis-Pharm: Zero-Shot Chiral Pharmacology & Assay-Language Quantum-Vision LLM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Thomasche69/quvis-pharm/blob/main/notebooks/QuVis_Pharm_Frontier_G4.ipynb)

**QuVis-Pharm** adapts the `QuVis-Mol v2` symmetry-factored $SE(3)$ quantum-vision architecture (`MACE-OFF23` + `PET-ρ-OMol25` + `AIMNet2` + `ChiralSE3Scalarizer` + Zero-Gated Residual Pareto Fusion + Full-Attention-snapped `Chem-DeepStack`) to a problem where **3D quantum/chiral physics and natural-language scientific reasoning are both irreducibly required**:

> **Zero-Shot Chiral Pharmacology:** Predicting bioactivity and **eutomer vs. distomer enantiomer activity cliffs** across **completely unseen ChEMBL biological assays described in free text**.

---

## Why Neither Pure Physics Nor Pure Language Can Solve This Alone

1. **Delete the LLM (pure MLIP / per-target QSAR):** Per-target `RF + ECFP` (`MoleculeACE`) cannot zero-shot generalize to a brand-new biological assay described in natural language, and frozen MLIPs (`MACE`, `AIMNet2`) have no representation of protein isoforms, cell lines, agonist/antagonist mechanisms, or assay protocols.
2. **Delete the 3D `SE(3)` Chiral Physics Encoder (text LLM / `CLAMP` / `E(3)` 3D LLM):** On matched `(R)`/`(S)` enantiomer activity cliffs tested in the exact same assay (identical non-isomeric 2D topology and identical assay text), non-chiral 2D fingerprints (`CLAMP`), text-only LLMs (non-isomeric SMILES), and all $E(3)$-invariant 3D encoders (`Uni-Mol2`, `MACE l=0`) are **mathematically forced to `50.0%` accuracy and `0.0%` flip consistency**.

---

## Core Benchmarks (100% Real Experimental Data — Zero Synthetic RDKit Toys)

| Benchmark | Source (Live Ungated) | Official Split & Zero-Leakage Rule | Primary Metrics |
| :--- | :--- | :--- | :--- |
| **`fsmol_zeroshot`** | Official `microsoft/FS-Mol` + `ml-jku/clamp` (`501,366` measurements, `5,135` ChEMBL assays, `240,465` compounds) | Exact official `FSMOL_split` (`4,938` train / `40` val / **`157` completely unseen test assays**); zero `@`/`/`/`\` stereo leakage in prompts | Per-assay **`ΔAUPRC`** (official FS-Mol / CLAMP metric; CLAMP ref `~0.20`), `AUROC`, `Cliff ΔAUPRC`, `Within-Assay Stereo Acc` |
| **`fsmol_stereo_cliff`** | Real matched active-vs-inactive stereoisomer cliff pairs extracted from official `FS-Mol` (`2,161` cliff groups = `1,135` exact enantiomer + `1,026` diastereomer across `725` assays) | Official `FSMOL_split` (`2,058` train / `32` val / `71` test cliff groups across unseen assays) **or** 5-fold assay-grouped CV (`--stereo-cv-fold 0..4`). Exact enantiomers are built as exact $z \to -z$ 3D mirror images (`0.0 Å` isometry error) | Overall `Acc`, **`Enantiomer Acc`**, `Diastereomer Acc`, **Swap/Mirror Consistency (`MCR`)**, `AUROC`, signed `ΔpAct MAE` |
| **`chidek_optical`** | Real experimental `ChiDeK` 589 nm optical rotation (`+` vs `-`; **zero synthetic biaryls mixed in**) | Strict parent-grouped 80/10/10 split (mirror enantiomers never cross splits) | `Acc`, `AUROC`, `MCR` |
| **`pharm_instruct`** | Curated classic chiral pharmacology rationales + train-split-only FS-Mol stereoisomer cliff CoTs | Strictly `train`-only (zero leakage into `val`/`test` assays) | Causal LM NLL / Perplexity |

---

## Strict Scientific Hygiene & 3-Way Anti-Illusion Protocol

1. **Zero Bypass Crutch Heads:** Unlike ad-hoc QSAR hybrids, `QuVis-Pharm` contains **NO** 2D ECFP4/MACCS fingerprint or target-ID lookup bypass inside the neural LLM model ([quvis_pharm/model.py](quvis_pharm/model.py)). Every assay description enters strictly via natural language, and every 3D structural/chiral feature enters strictly through `ChemFeaturePacker` + `Chem-DeepStack`.
2. **Matched Head-to-Head Baselines (`quvis_pharm/baselines.py` + ablations):**
   - `clamp_2d_nonchiral` & `clamp_2d_chiral`: CLAMP-style 2D Fingerprint + Assay-Text dual encoders trained and evaluated on the **exact same splits**.
   - `smiles_only`: Text-only frontier LLM (non-isomeric SMILES + assay text).
   - `unimol2` & `mace_l0`: $E(3)$-invariant 3D + frontier LLM ceilings (`50.0%` / `0.0%` mirror sensitivity).
   - `mace_chiral`: Leave-one-encoder-out ablation isolating `PET-ρ-OMol25 + AIMNet2` electronic fusion.
   - `noext_h4`: Ablating the Extensive-Chiral Dual-Stream bridge (`H4` architectural law).
3. **Mandatory 3-Way Causal Controls (`quvis_pharm/eval_suite.py`):**
   - **`Δ_mol_zero` & `Δ_mol_shuffle`**: Zero/derange 3D molecular embeddings with assay text fixed → proves **3D physics is causally required**.
   - **`Δ_assay_shuffle`**: Derange ChEMBL assay descriptions with 3D molecules fixed → proves **natural language is causally required**.
   - **`mirror` ($P = -I$)**: Reflect 3D coordinates/irreps at inference time → measures **`mirror_pred_flip_rate`** (strictly `0.0000` for $E(3)$ baselines).

---

## Quickstart

```bash
pip install -e ".[quantum,dev]"

# 1. Run automated architecture, symmetry, ΔAUPRC, CLAMP & 3-way anti-illusion test suite
pytest -q tests/test_quvis_pharm.py

# 2. Build zero-leakage official FS-Mol + Stereoisomer Cliff + ChiDeK datasets
python -m quvis_pharm.datasets --out-dir data/processed --benchmarks all --seed 42

# 3. Run matched CLAMP-style 2D baselines on the exact same test splits
python -m quvis_pharm.baselines --baseline clamp_2d_nonchiral --data-dir data/processed --out-dir runs/clamp_nonchiral_s42 --seed 42
python -m quvis_pharm.baselines --baseline clamp_2d_chiral    --data-dir data/processed --out-dir runs/clamp_chiral_s42    --seed 42

# 4. Cache frozen quantum/electronic encoders (MACE-OFF23, AIMNet2, PET-rho-OMol25, Uni-Mol2)
python -m quvis_pharm.encoders --encoder mace_off_large --molecules data/processed/fsmol_stereo_cliff/molecules.jsonl --out data/cache/fsmol_stereo_cliff_mace.pt --device cuda
python -m quvis_pharm.encoders --encoder aimnet2        --molecules data/processed/fsmol_stereo_cliff/molecules.jsonl --out data/cache/fsmol_stereo_cliff_aimnet2.pt --device cuda

# 5. Launch full 3-stage frontier LLM pipeline (96 GB Colab G4) + ablations + Holm-Bonferroni stats
python scripts/run_frontier_g4.py \
  --backbone qwen4 \
  --quantization bf16 \
  --stages 1,2,3 \
  --benchmarks all \
  --data-dir data/processed \
  --cache-dir data/cache \
  --out-dir runs/g4_qwen4 \
  --run-clamp-baselines \
  --run-ablations \
  --eval-generation
```

Or open [`notebooks/QuVis_Pharm_Frontier_G4.ipynb`](notebooks/QuVis_Pharm_Frontier_G4.ipynb) directly on a Colab A100 / G4 runtime.

---

## Unified Specialist Router & Mac Studio Autonomous Serving (v6.2)

Pretrained v6.2 checkpoints (`Stage-1 5-Fold`, `Stage-1B LightGBM+CCA`, `Stage-1 Warm-Start`, and `Stage-2 Qwen3.5-9B + ChemDeepStack`) are published at [`Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b`](https://huggingface.co/Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b) and can be run autonomously via **`QuVisRouter`** (see [`docs/MAC_STUDIO_AUTONOMOUS.md`](docs/MAC_STUDIO_AUTONOMOUS.md)):

```bash
# Persistent local HTTP JSON daemon (Apple Silicon Mac Studio: CPU Tier-1/Chiral + lazy MPS bf16 Qwen3.5-9B)
python -m quvis_pharm.serve daemon \
  --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b \
  --with-stage2 --host 127.0.0.1 --port 8765

# One-shot auto-routed CLI (virtual screening, Top-K cascade, 3D enantiomer compare, 589 nm optical, or Q&A)
python -m quvis_pharm.serve route \
  --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b \
  --assay "Inhibition of human BACE1" \
  --smiles "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1" "CC(=O)Oc1ccccc1C(=O)O"

# Interactive Gradio 3D web app
python -m quvis_pharm.serve ui --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b
```

## License
Apache-2.0
