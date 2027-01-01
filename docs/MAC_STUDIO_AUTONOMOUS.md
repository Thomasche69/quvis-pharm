# QuVis-Pharm v6.2 — Unified Specialist Router & Mac Studio Autonomous Deployment

QuVis-Pharm v6.2 ships a **Unified Auto-Router (`QuVisRouter`)** that pulls all trained specialists from Hugging Face Hub (`Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b`) and routes every medicinal-chemistry query to its strongest model — or cascades them — with zero retraining.

## Architecture & Specialist Routing

```mermaid
flowchart TD
    Q["Autonomous Agent / CLI / HTTP / Gradio Query"] --> R{"QuVisRouter (Auto-Classifier)"}

    R -->|"1. Virtual Screening (N = 1..100,000)"| S1B["Stage-1B Ensemble (CPU fp32)<br/>0.208–0.210 ΔAUPRC | ms/mol"]
    S1B -->|"Optional Cascade: Top-K hits"| S2["Lazy Stage-2 Qwen3.5-9B (MPS bf16)<br/>0.718 pAct MAE + NL Reasoning"]

    R -->|"2. Potency Refinement / Free-Text Q&A"| S2

    R -->|"3. Stereoisomer (R)/(S) Comparison"| C{"Exact 3D Relation"}
    C -->|"Exact Enantiomer (0o)"| S1C["Trained 5-Fold Stage-1 Chiral<br/>68.2% Enant Acc | 100% MCR"]
    C -->|"Diastereomer / Assay Rerank"| S2C["Warm-Start + 5-Fold + Stage-2 Qwen<br/>64.1% Acc | 0.655 AUROC"]

    R -->|"4. 589.3 nm Optical Rotation (+/-)"| OPT["Stage-2 Qwen / Warm-Start + Live MACE<br/>78.3% Acc | 0.859 AUROC | 100% Flip"]

    S1C --> B["Live 3D Mirror-Flip Trust Badge (P = -I)"]
    S2C --> B
    OPT --> B
    S1B --> OUT["Structured JSON Response + routing_decision"]
    S2 --> OUT
    B --> OUT
```

## Apple Silicon Mac Studio Memory & Hardware Strategy

| Component | Device (`--device auto`) | Dtype | Memory Footprint | Startup |
|---|---|---|---|---|
| **Tier-1 Stage-1B** (5-Fold + LightGBM + CCA) | Apple Silicon CPU (`num_threads=1` safe) | `fp32` | `~0.6 GB` | `<2 s` |
| **Tier-2 Trained 3D Chiral** (5-Fold shared + Warm-Start) | Apple Silicon CPU | `fp32` | `+0.15 GB` | `<1 s` |
| **Optional Live MACE-OFF** (`--enable-live-mace`) | Apple Silicon CPU (`float32` safe) | `fp32` | `+0.4 GB` | Lazy (`~3 s`) |
| **Tier-2 Stage-2 `Qwen3.5-9B`** (`--with-stage2`) | Apple Silicon **MPS** (Metal GPU) | `bf16` | `~18–20 GB` Unified RAM | Lazy (0 GB until called; `POST /unload_stage2` frees RAM!) |

> **Zero wasted RAM:** Stage-2 `Qwen3.5-9B` stays unloaded (`0 GB`) until a routed query requests `cascade`, `potency`, `explain`, or diastereomer corroboration — and any autonomous workflow can call `POST /unload_stage2` (or `router.unload_stage2()`) to reclaim Unified Memory immediately.

---

## Mac Studio Setup (5 Minutes)

```bash
git clone https://github.com/Thomasche69/quvis-pharm.git
cd quvis-pharm

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch rdkit numpy scipy scikit-learn lightgbm huggingface_hub transformers peft accelerate

# Optional: live 3D quantum irreps (needed for live 589 nm optical rotation + MACE stereo boost)
pip install mace-torch ase

# Optional: Gradio 3D interactive web app
pip install gradio
```

---

## Autonomous Usage Modes

### 1. Persistent Local HTTP JSON Daemon (Best for Autonomous Agents on Mac Studio)
Keeps Stage-1B + Trained Chiral warm in memory (and caches Stage-2 `Qwen3.5-9B` in Unified Memory across calls, with zero reload latency):

```bash
python -m quvis_pharm.serve daemon \
  --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b \
  --with-stage2 \
  --enable-live-mace \
  --host 127.0.0.1 \
  --port 8765
```

Call it from any autonomous agent, script, or workflow:

```bash
# Health check
curl -s http://127.0.0.1:8765/health | jq .

# Auto-routed Cascade Screening (Stage-1B ranks all -> Stage-2 refines Top-5 pAct!)
curl -s -X POST http://127.0.0.1:8765/route \
  -H "Content-Type: application/json" \
  -d '{
    "task": "auto",
    "assay_text": "Inhibition of human beta-secretase 1 (BACE1) enzymatic activity",
    "smiles": [
      "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1",
      "COc1ccc2nc(S(=O)Cc3ncc(C)c(OC)c3C)[nH]c2c1",
      "CC(=O)Oc1ccccc1C(=O)O"
    ],
    "cascade_top_k": 2
  }' | jq .

# Auto-routed 3D Enantiomer Comparison (2 stereoisomers auto-detected -> Trained 5-Fold + Mirror-Flip Badge!)
curl -s -X POST http://127.0.0.1:8765/route \
  -H "Content-Type: application/json" \
  -d '{
    "assay_text": "Adrenergic receptor binding chiral selectivity",
    "smiles": ["C[C@H](O)[C@H](C)NC", "C[C@@H](O)[C@@H](C)NC"],
    "support_smiles": [["C[C@H](O)c1ccccc1", 1], ["C[C@@H](O)c1ccccc1", 0]]
  }' | jq .

# Free Stage-2 Qwen3.5-9B ~18 GB Unified Memory when idle
curl -s -X POST http://127.0.0.1:8765/unload_stage2 | jq .
```

### 2. One-Shot CLI (`route` / `screen` / `compare` / `optical`)
```bash
# Auto-route enantiomer comparison with in-assay support ligands -> Trained 5-Fold + Mirror-Flip Badge
python -m quvis_pharm.serve route \
  --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b \
  --assay "Adrenergic receptor binding chiral selectivity" \
  --smiles "C[C@H](O)[C@H](C)NC" "C[C@@H](O)[C@@H](C)NC" \
  --support "C[C@H](O)c1ccccc1:1" "C[C@@H](O)c1ccccc1:0"

# Pipe JSON straight from stdin for agent tool loops
echo '{"assay_text":"BACE1 inhibition","smiles":["CC(=O)Oc1ccccc1C(=O)O"]}' | \
  python -m quvis_pharm.serve route --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b --json-in -
```

> **macOS Apple Silicon note:** In custom Python scripts that also import `lightgbm` directly, always import `torch` (or `quvis_pharm`) **before** `lightgbm` so PyTorch initializes its OpenMP runtime first. All `quvis_pharm` CLIs and daemons handle this automatically.

### 3. Python API (Direct Integration)
```python
from quvis_pharm.router import QuVisRouter

router = QuVisRouter.from_pretrained(
    "Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b",
    enable_stage2_llm=True,   # Lazy MPS bf16 on Mac Studio
    enable_live_mace=False,   # Flip True if mace-torch is installed
)

# 1. Fast Tier-1 screening -> Top-5 Stage-2 potency cascade
res = router.cascade_screen(
    "Inhibition of human BACE1 enzymatic activity",
    ["CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1", "CC(=O)Oc1ccccc1C(=O)O"],
    top_k=2,
)

# 2. Enantiomer eutomer check + live P = -I mirror-flip proof
cmp = router.compare(
    "C[C@H](O)[C@H](C)NC",
    "C[C@@H](O)[C@@H](C)NC",
    support_smiles=[("C[C@H](O)c1ccccc1", 1), ("C[C@@H](O)c1ccccc1", 0)],
    assay_text="Adrenergic binding",
)
```

### 4. Interactive Gradio 3D Web App
```bash
python -m quvis_pharm.serve ui \
  --hf-repo Thomasche/quvis-pharm-v6-2-clean-chiral-qwen3_5-9b \
  --with-stage2 \
  --port 7860
```
