# ProtGraft: Orthogonal Cellular-Context Grafting for Frozen Protein Language Models

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code, categorized experiment scripts, verified benchmark summaries, and reproducibility suite for:

> **ProtGraft: Orthogonal cellular-context grafting for frozen protein language models**

---

## Overview

Pretrained protein language models (pLMs) compress sequence and structural regularities into a low-rank leading principal subspace ($\mathbf{U}_{32}$), yet across models up to $3.0\text{B}$ parameters functionally diverged paralogs cluster tightly while non-homologous subunits of the same protein complex remain dispersed.

**ProtGraft** is a lightweight ($0.76\text{M}\text{--}2.33\text{M}$ parameters), backbone-agnostic residual plug-in **without outer LayerNorm** that projects multi-channel cellular context onto the orthogonal complement of each frozen backbone's leading 32-component subspace ($\mathbf{U}_{32}$), regulated by an evidence-confidence gate with inductive sequence-neighborhood cold-start fallback:

$$\mathbf{z}_{i} = \mathbf{h}_{i} + \gamma_{\max}\tanh(\alpha)\,\|\mathbf{h}_{i}\|_{2}\,\left(\mathbf{I}-\mathbf{U}_{k}\mathbf{U}_{k}^{\top}\right)\!\left(\mathbf{g}_{\mathrm{conf},i}\odot \hat{\mathbf{r}}_{i}\cdot \mathbb{I}[\text{has\_any}_{i}]\right)$$

### Summary of Core Properties & Benchmarks
- **Leading-subspace preservation**: Keeps $\mathbf{U}_{32}$ coordinates invariant ($\mathrm{CKA}_{\mathrm{top32}} = 1.000$) across 10 pLM backbones ($35\text{M}\text{--}3.0\text{B}$, five paradigms) and hidden widths from $640\mathrm{d}$ to $2{,}560\mathrm{d}$, substantially reducing zero-retrain legacy probe degradation relative to unconstrained and arbitrary-subspace controls via a tunable $\gamma_{\max}$ ceiling.
- **Efficiency & $0.03\,\mathrm{s}$ zero-retrain updates**: Trains in $23.0\,\mathrm{s}$ on a single GPU ($0.49\,\mathrm{GB}$ peak VRAM) and absorbs newly observed 2026 interactions or tissue subgraphs in $0.03\,\mathrm{s}$ via closed-form SVD fold-in projection ($\mathbf{E}_{r}^{(2026)} = \mathrm{RowL2Norm}(\mathbf{M}_{r}^{(2026)}\mathbf{V}_{r})$).
- **Biological, cross-species & clinical evaluation**:
  - **14 independent human assays** + 23-organ GTEx atlas + 49 ProteinGym v1.3 human DMS assays ($77{,}543$ variants).
  - **Zero-retrain transfer** across microscopy platforms (HPA immunofluorescence $\rightarrow$ OpenCell CRISPR-GFP) and **7 species spanning 4.2 Gyr** (including *Escherichia coli* K-12).
  - **Pre-2022 temporally synchronized clinical audits** (BioGRID `v4.4.216`, Reactome `v83`, dbPTM `2021`, 0 disease edges): ClinVar 2026 ($9/9$ backbones improved), AlphaMissense synergy ($p = 0.001$, rescuing $654\text{--}680/1{,}101$ misses at $\mathrm{FPR}=0.10$), Open Targets 2026, and unbiased interactomes (BioPlex 3.0, HuRI).
  - **Atomic 3D structural analyses**: 602-pair Foldseek TM-align audit ($\rho=-0.668$), experimental complex interfaces (`PDB 3FGA`, `PDB 9I4I`), 613-PDB core-versus-surface variant dissection (*LDLR*, *GCK*, *GLA*, *GRIN2B*, *ABCA4*), and 356-PDB + 20,324-3Di atomic fold probes.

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

Run unit tests verifying identity initialization ($\alpha=0$), $\mathbf{U}_{32}$ orthogonality ($\mathrm{CKA}_{\mathrm{top32}}=1.000$), Euclidean displacement bound ($\le \gamma_{\max}$), cold-start gating, and closed-form SVD fold-in consistency:

```bash
pytest -v
```

---

## Minimal Quickstart

```python
import torch
from protgraft import GraphResidualV2, build_ppmi_svd_channel, svd_fold_in_update

# h_seq: frozen pLM proteome embeddings [N, D]
# rel_embs: per-channel 64-dim PPMI-SVD spectral features [N, R, 64]
# rel_mask: binary channel presence mask [N, R]
# conf: 4-dim evidence-confidence vector [N, 4]
model = GraphResidualV2(seq_dim=640, num_relations=4, rel_in_dim=64, gamma_max=0.5)
model.set_sequence_stats(train_h_seq, num_orth_pcs=32)

out = model(h_seq, rel_embs, rel_mask, conf)
z_grafted = out["h_final"]  # Guaranteed: (z_grafted - mu) @ U_32 == (h_seq - mu) @ U_32
```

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
│   ├── 00_data/                            # Public database fetchers, KG builder, 3Di extraction, leakage audit (14 scripts)
│   ├── 01_train/                           # 10-backbone embeddings, PPMI-SVD channels, ProtGraft & 20 baselines (9 scripts)
│   ├── 02_geometry_and_ablations/          # Anisotropy, subspace-identity (640d-2560d), 3D landscape, KG stress (7 scripts)
│   ├── 03_biology_and_evolution/           # 14 human assays, 23-organ GTEx, HPA->OpenCell, ProteinGym, 7-species (8 scripts)
│   ├── 04_clinical_and_3d_structure/       # ClinVar '26, AlphaMissense, Reactome v83/LORO, 613-PDB & 602-pair 3D (9 scripts)
│   └── 05_figures/                         # Main Figs. 1-8 & Appendix Figs. A1-A12 scripts + shared style module (16 scripts)
├── results/
│   ├── 00_provenance_and_audits/           # Leakage audits, timestamps, snapshot contract, masked pathways (6 JSONs)
│   ├── 01_backbones_and_baselines/         # 10-backbone scaling, 20 baselines, LoRA/RGAT-res, OntoProtein (22 JSONs)
│   ├── 02_geometry_and_ablations/          # Subspace-identity, cross-dim, gamma_max Pareto, KG stress, landscape (5 JSONs)
│   ├── 03_biology_and_evolution/           # 14 human assays, 23-organ GTEx, ProteinGym DMS, 7-species transfer (9 JSONs)
│   └── 04_clinical_and_3d_structure/       # ClinVar '26, Reactome v83, AlphaMissense 613-PDB, 602-pair Foldseek/3D (6 JSONs)
├── docs/
│   ├── DATA_SOURCES.md                     # Complete figure-to-dataset & public database provenance tables
│   └── REPRODUCIBILITY.md                  # End-to-end categorized stage commands
```

---

## Pretrained Weights & Data Package (`v1.0.0` Release)

All pretrained ProtGraft plug-in checkpoints, pre-2022 synchronized KG snapshots, harmonized splits/labels, and cached frozen backbone embeddings are hosted as modular archives on **[GitHub Releases (`v1.0.0`)](https://github.com/zhang-chris0320/Protgraft/releases/tag/v1.0.0)**:

| Release Asset (`v1.0.0`) | Size | Contents |
| :--- | ---: | :--- |
| `protgraft_checkpoints_v1.0.0.tar.gz` | 179.0 MB | **22 verified ProtGraft `.pt` checkpoints** across all 10 pLM backbones (`35M–3.0B`, pre-2022 Reactome `v83` full 4-ch & 0-Disease clinical + $\gamma_{\max}=0.20$ Pareto checkpoints, every checkpoint verified at $\mathrm{CKA}_{\mathrm{top32}}=1.000000$) |
| `protgraft_processed_data_v1.0.0.tar.gz` | 51.7 MB | Harmonized canonical human proteome (`UP000005640`), AFDB v6 3Di tokens, MMseqs2 `<30%` Cluster30 splits, BioGRID/Reactome `v83`/dbPTM/Open Targets/ClinVar parquets, `leakage_audit.json`, and Source Data CSVs |
| `protgraft_kg_snapshots_v83_v1.0.0.tar.gz` | 35.4 MB | Ready-to-use 64-dim PPMI–SVD channel tensors (`base_2022_v83`, `disease_cross_scale_v83`, `pathway_subtree_masked_v83`) |
| `protgraft_human_embeddings_10bb_v1.0.0.tar.gz` | 451.9 MB | Cached frozen human proteome embeddings ($N=20{,}659$) across all 10 pLM backbones |
| `protgraft_species_embeddings_6sp_v1.0.0.tar.gz` | 83.7 MB | Cached ESM-2 150M embeddings for 6 non-human species (mouse, fly, worm, yeast, *Arabidopsis*, *E. coli* K-12) |
| `SHA256SUMS.txt` / `MANIFEST.json` | 2 KB | SHA-256 verification checksums and manifest |

```bash
# Download all release assets via GitHub CLI and verify integrity
gh release download v1.0.0 --repo zhang-chris0320/Protgraft -D release_v1.0.0
(cd release_v1.0.0 && shasum -a 256 -c SHA256SUMS.txt)
```

- **Included directly in this repository (`results/`)**: All **48 verified JSON summaries** and automated leakage-audit logs organized into five domain subfolders covering **Main Figs. 1–8**, **Appendix Tables A1–A3**, and **Appendix Figs. A1–A12**.
- **Public raw databases** (UniProtKB, BioGRID `v4.4.216`/`v5.0.264`, Reactome `v83`, dbPTM `2021`, Open Targets `22.11`/`26.12`, ClinVar `2022-12`/`2026-06`, AlphaMissense, AlphaFoldDB v6, RCSB PDB `3FGA`/`9I4I`, BioPlex 3.0, HuRI, HPA, OpenCell, GTEx v8, gnomAD v4.1, ClinGen, CORUM, Meltome, DepMap, Mathieson 2018, SynLethDB, ProteinGym v1.3, STRING v12.0): Fetched via `scripts/00_data/`. See [`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Citation

Citation details will be updated upon publication.
