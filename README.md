# ProtGraft: Orthogonal Cellular-Context Grafting for Frozen Protein Language Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Release v1.0.0](https://img.shields.io/badge/Release-v1.0.0-blue.svg)](https://github.com/zhang-chris0320/Protgraft/releases/tag/v1.0.0)

Official code, categorized experiment scripts, verified benchmark summaries, pretrained plug-in checkpoints, and reproducibility suite for:

> **ProtGraft: Orthogonal cellular-context grafting for frozen protein language models**

---

## Overview

Pretrained protein language models (pLMs) compress sequence and structural regularities into a low-rank leading principal subspace (`U_32`), yet across models up to **3.0B** parameters functionally diverged paralogs cluster tightly while non-homologous subunits of the same protein complex remain dispersed.

**ProtGraft** is a lightweight (**0.76M–2.33M** parameters for 35M–650M backbones; 7.09M for 3B), backbone-agnostic residual plug-in **without outer LayerNorm** that projects multi-channel cellular context onto the orthogonal complement of each frozen backbone's leading 32-component subspace (`U_32`), regulated by an evidence-confidence gate with inductive sequence-neighborhood cold-start fallback:

```math
\mathbf{z}_i = \mathbf{h}_i + \gamma_{\max} \tanh(\alpha) \|\mathbf{h}_i\|_2 \left(\mathbf{I} - \mathbf{U}_k \mathbf{U}_k^\top\right)\left(\mathbf{g}_{\mathrm{conf},i} \odot \hat{\mathbf{r}}_i \cdot \mathbb{I}_i\right)
```

For zero-retrain temporal or tissue-specific updates, newly observed interaction matrices are projected directly onto the locked 2022 right-singular basis without rescaling by inverse singular values:

```math
\mathbf{E}_r^{(2026)} = \mathrm{RowL2Norm}\left(\mathbf{M}_r^{(2026)} \mathbf{V}_r\right)
```

### Summary of Core Properties & Benchmarks
- **Leading-subspace preservation**: Keeps `U_32` coordinates invariant (`CKA_top32 = 1.000`) across 10 pLM backbones (**35M–3.0B**, five paradigms) and hidden widths from **640d to 2,560d**, substantially reducing zero-retrain legacy probe degradation relative to unconstrained and arbitrary-subspace controls via a tunable `gamma_max` ceiling.
- **Efficiency & 0.03 s zero-retrain updates**: Trains in **23.0 s** on a single GPU (**0.49 GB** peak VRAM) and absorbs newly observed 2026 interactions or organ subgraphs in **0.03 s** via closed-form SVD fold-in projection.
- **Biological, cross-species & clinical evaluation**:
  - **14 independent human assays** + 23-organ GTEx atlas + 49 ProteinGym v1.3 human DMS assays (**77,543** variants).
  - **Zero-retrain transfer** across microscopy platforms (HPA immunofluorescence → OpenCell CRISPR-GFP) and **7 species spanning 4.2 Gyr** (including *Escherichia coli* K-12).
  - **Pre-2022 temporally synchronized clinical audits** (BioGRID `v4.4.216`, Reactome `v83`, dbPTM `2021`, 0 disease edges): ClinVar 2026 (9/9 backbones improved), AlphaMissense synergy (*p* = 0.001, rescuing 654–680 of 1,101 misses at FPR = 0.10), Open Targets 2026, and unbiased interactomes (BioPlex 3.0, HuRI).
  - **Atomic 3D structural analyses**: 602-pair Foldseek TM-align audit (ρ = -0.668), experimental complex interfaces (`PDB 3FGA`, `PDB 9I4I`), 613-PDB core-versus-surface variant dissection (*LDLR*, *GCK*, *GLA*, *GRIN2B*, *ABCA4*), and 356-PDB + 20,324-3Di atomic fold probes.

---

## Installation

```bash
git clone https://github.com/zhang-chris0320/Protgraft.git
cd Protgraft

# Option 1: Conda environment
conda env create -f environment.yml
conda activate protgraft

# Option 2: pip editable install
pip install -e ".[plm,dev]"
```

Run the unit tests and single-command repository smoke test verifying identity initialization (`alpha = 0`), `U_32` orthogonality (`CKA_top32 = 1.000`), Euclidean displacement bound (`<= gamma_max`), cold-start gating, SVD fold-in consistency, and all cross-script imports/paths:

```bash
pytest -v
python scripts/smoke_test.py
```

---

## Pretrained Weights & Data Package (`v1.0.0` Release)

All pretrained ProtGraft plug-in checkpoints, pre-2022 synchronized KG snapshots, harmonized splits/labels, and cached frozen backbone embeddings are hosted as modular archives on **[GitHub Releases (`v1.0.0`)](https://github.com/zhang-chris0320/Protgraft/releases/tag/v1.0.0)**:

| Release Asset (`v1.0.0`) | Size | Contents |
| :--- | ---: | :--- |
| `protgraft_checkpoints_v1.0.0.tar.gz` | 179.0 MB | **22 verified ProtGraft `.pt` checkpoints** across all 10 pLM backbones (`35M–3.0B`, pre-2022 Reactome `v83` full 4-ch & 0-Disease clinical + `gamma_max = 0.20` Pareto checkpoints; every checkpoint verified at `CKA_top32 = 1.000000`) |
| `protgraft_processed_data_v1.0.0.tar.gz` | 51.7 MB | Harmonized canonical human proteome (`UP000005640`, N = 20,659), AFDB v6 3Di tokens, MMseqs2 `<30%` Cluster30 splits, BioGRID/Reactome `v83`/dbPTM/Open Targets/ClinVar parquets, `leakage_audit.json`, and Source Data CSVs |
| `protgraft_kg_snapshots_v83_v1.0.0.tar.gz` | 35.4 MB | Ready-to-use 64-dim PPMI–SVD channel tensors (`base_2022_v83`, `disease_cross_scale_v83`, `pathway_subtree_masked_v83`) |
| `protgraft_human_embeddings_10bb_v1.0.0.tar.gz` | 451.9 MB | Cached frozen human proteome embeddings (N = 20,659, L <= 1,024) across all 10 pLM backbones |
| `protgraft_species_embeddings_6sp_v1.0.0.tar.gz` | 83.7 MB | Cached ESM-2 150M embeddings for 6 non-human species (mouse, fly, worm, yeast, *Arabidopsis*, *E. coli* K-12) |
| `SHA256SUMS.txt` / `MANIFEST.json` | 2 KB | SHA-256 verification checksums and manifest |

---

## Reproducing Results

### Path A: Fast Reproduction Using `v1.0.0` Release Assets (Recommended)

Skip raw database downloads and backbone embedding extraction by downloading the verified `v1.0.0` release bundle directly:

```bash
# 1. Download all v1.0.0 release assets and verify SHA-256 checksums
export PROTGRAFT_ROOT="$(pwd)"
mkdir -p release_v1.0.0 data data/expansion/species data/bio_external
gh release download v1.0.0 --repo zhang-chris0320/Protgraft -D release_v1.0.0
(cd release_v1.0.0 && shasum -a 256 -c SHA256SUMS.txt)

# 2. Extract into the exact directory layout expected by all scripts
tar -xzf release_v1.0.0/protgraft_checkpoints_v1.0.0.tar.gz -C .
tar -xzf release_v1.0.0/protgraft_processed_data_v1.0.0.tar.gz -C data/
tar -xzf release_v1.0.0/protgraft_kg_snapshots_v83_v1.0.0.tar.gz -C data/
tar -xzf release_v1.0.0/protgraft_human_embeddings_10bb_v1.0.0.tar.gz -C data/
tar -xzf release_v1.0.0/protgraft_species_embeddings_6sp_v1.0.0.tar.gz -C release_v1.0.0/
mv release_v1.0.0/species_embeddings_6sp/yeast_esm2_150m_L1024.pt data/bio_external/
mv release_v1.0.0/species_embeddings_6sp/*.pt data/expansion/species/
```

#### Quickstart: Load a Pretrained Checkpoint and Verify `CKA_top32 = 1.000`

```python
import torch
from protgraft import GraphResidualV2
from protgraft.spectral import linear_cka

# Load cached frozen ESM-2 150M embeddings, pre-2022 KG channels, and pretrained checkpoint
emb_obj = torch.load("data/embeddings_cache/esm2_150m_L1024.pt", map_location="cpu", weights_only=False)
h_seq = (emb_obj["embeddings"] if isinstance(emb_obj, dict) else emb_obj).float()
snap = torch.load("data/kg_snapshots_v83/base_2022_v83/channels.pt", map_location="cpu", weights_only=False)
model, ckpt = GraphResidualV2.from_checkpoint("checkpoints/protgraft_esm2_150m_base_v83_g050.pt", map_location="cpu")

# Construct 4-dim evidence-confidence vector and run inference
rel_mask = snap["rel_mask"].float()
degrees = snap["degrees"].float()
in_graph = (rel_mask.sum(dim=1, keepdim=True) > 0).float()
conf = torch.cat([in_graph, torch.log1p(degrees.sum(dim=1, keepdim=True)) / 10.0, rel_mask.mean(dim=1, keepdim=True), in_graph], dim=-1)

with torch.no_grad():
    z_grafted = model(h_seq, snap["rel_embs"].float(), rel_mask, conf)["h_final"]

u32 = model.top_pcs
cka_top32 = linear_cka(((h_seq - model.seq_mean) @ u32).numpy(), ((z_grafted - model.seq_mean) @ u32).numpy())
print(f"Grafted shape: {tuple(z_grafted.shape)} | Top-32 CKA: {cka_top32:.6f}")
```

#### Run Core Benchmarks & Evaluations Directly

```bash
export PROTGRAFT_ROOT="$(pwd)"

# 1. Core 10-backbone training & 20 competing baselines (Appendix Tables A1–A2)
python scripts/01_train/04_run_mvp.py
python scripts/01_train/30_run_kg_baselines_16m.py
python scripts/01_train/44_run_gamma_pareto_and_rgat_res.py

# 2. Subspace-identity ablations (640d–2560d) & KG noise/sparsity stress (Main Figs. 2–3)
python scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py
python scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py
python scripts/02_geometry_and_ablations/39_run_kg_noise_sparsity.py

# 3. 7-species transfer & 14 human biological benchmarks (Main Figs. 4–5)
python scripts/03_biology_and_evolution/28_run_species_ladder.py
python scripts/03_biology_and_evolution/15_run_bio_double_dissociation.py
python scripts/03_biology_and_evolution/42_run_28organ_pan_human_atlas.py

# 4. Pre-2022 Reactome v83 clinical, AlphaMissense & atomic 3D structure audits (Main Figs. 7–8)
python scripts/04_clinical_and_3d_structure/46_run_reactome_v83_strict_temporal.py
python scripts/04_clinical_and_3d_structure/47b_run_am_685_with_afdb613.py
python scripts/04_clinical_and_3d_structure/48_run_wp1_3d_structure_analyses.py
python scripts/04_clinical_and_3d_structure/48b_expand_wp1_3d.py

# 5. Regenerate publication figure plates (Main Figs. 2–7 & Appendix Figs. A1–A11)
python scripts/05_figures/34_make_plates_fig2_fig3.py
python scripts/05_figures/35_make_plates_fig4_fig5.py
python scripts/05_figures/36_make_plates_fig6_fig7.py
```

### Path B: Full From-Scratch Reproduction (From Public Raw Databases)

To rebuild all snapshots, embeddings, and external biological benchmarks starting strictly from public repositories (UniProtKB, BioGRID `v4.4.216`/`v5.0.264`, Reactome `v83`, dbPTM `2021`, Open Targets `22.11`/`26.12`, ClinVar `2022-12`/`2026-06`, AlphaMissense, AlphaFoldDB v6, RCSB PDB `3FGA`/`9I4I`, BioPlex 3.0, HuRI, HPA, OpenCell, GTEx v8, gnomAD v4.1, ClinGen, CORUM, Meltome, DepMap, Mathieson 2018, SynLethDB, ProteinGym v1.3, STRING v12.0), follow the stage-by-stage commands in **[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)** and the full dataset provenance table in **[`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md)**.

---

## Repository Structure (Categorized)

```text
Protgraft/
├── src/protgraft/                          # Core installable PyTorch package
│   ├── model.py                            # GraphResidualV2 orthogonal residual plug-in
│   ├── spectral.py                         # Per-channel PPMI-SVD builder & 0.03 s fold-in update
│   └── paths.py                            # Portable PROTGRAFT_ROOT path resolution
├── tests/
│   └── test_protgraft_guarantees.py        # Automated unit tests for core mathematical guarantees
├── scripts/
│   ├── smoke_test.py                       # Single-command end-to-end verification (guarantees, imports, real inference)
│   ├── 00_data/                            # Public database fetchers, KG builder, 3Di extraction, leakage audit (14 scripts)
│   ├── 01_train/                           # 10-backbone embeddings, PPMI-SVD channels, ProtGraft & 20 baselines (9 scripts)
│   ├── 02_geometry_and_ablations/          # Anisotropy, subspace-identity (640d-2560d), 3D landscape, KG stress (7 scripts)
│   ├── 03_biology_and_evolution/           # 14 human assays, 23-organ GTEx, HPA->OpenCell, ProteinGym, 7-species (8 scripts)
│   ├── 04_clinical_and_3d_structure/       # ClinVar '26, AlphaMissense, Reactome v83/LORO, 613-PDB & 602-pair 3D (9 scripts)
│   └── 05_figures/                         # Main Figs. 1-8 & Appendix Figs. A1-A12 scripts + shared style module (16 scripts)
├── results/
│   ├── README.md                           # Exact canonical JSON -> Manuscript Figure / Appendix Table mapping
│   ├── 00_provenance_and_audits/           # Leakage audits, timestamps, snapshot contract, masked pathways (6 JSONs)
│   ├── 01_backbones_and_baselines/         # Canonical 10-backbone scaling, 20 baselines, LoRA/RGAT-res, OntoProtein (14 JSONs)
│   ├── 02_geometry_and_ablations/          # Subspace-identity, cross-dim, gamma_max Pareto, KG stress, landscape (5 JSONs)
│   ├── 03_biology_and_evolution/           # 14 human assays, 23-organ GTEx, ProteinGym DMS, 7-species transfer (9 JSONs)
│   ├── 04_clinical_and_3d_structure/       # Canonical ClinVar '26, Reactome v83, AlphaMissense 613-PDB, 3D analyses (5 JSONs)
│   └── 99_dev_archive/                     # Historical pre-final iteration artifacts retained for provenance (9 JSONs)
└── docs/
    ├── DATA_SOURCES.md                     # Complete figure-to-dataset & public database provenance tables
    └── REPRODUCIBILITY.md                  # End-to-end categorized stage commands
```

---

## Citation

Citation details will be updated upon publication.
