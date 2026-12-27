# Reproducibility Guide

All scripts resolve the repository root dynamically via `PROTGRAFT_ROOT` (defaulting to the repository root). No hardcoded server or user paths are required.

```bash
export PROTGRAFT_ROOT="$(pwd)"
export PROTGRAFT_DATA_DIR="${PROTGRAFT_ROOT}/data"
```

> **Note on archived results**: Published verified JSON summaries are stored in categorized subfolders under `results/00_provenance_and_audits/` through `results/04_clinical_and_3d_structure/`. Running scripts fresh writes new outputs under `${PROTGRAFT_ROOT}/results/`.

---

## Stage 0: Public Database Download & Leakage-Controlled Bio-KG (`scripts/00_data/`)

```bash
bash scripts/00_data/00b_download_parallel.sh
bash scripts/00_data/00f_download_remaining.sh
python scripts/00_data/01_build_kg.py
python scripts/00_data/01b_stream_ot26.py
python scripts/00_data/01c_finalize_audit.py
python scripts/00_data/00e_verify.py
python scripts/00_data/02b_extract_saprot_3di.py
python scripts/00_data/27_download_expansion_data.py
python scripts/00_data/38a_fetch_ext_sota.py
```

Verify that all 5 automated leakage invariants in `results/00_provenance_and_audits/leakage_audit.json` pass (`true`).

---

## Stage 1: Backbone Embeddings, ProtGraft & 20 Competing Baselines (`scripts/01_train/`)

```bash
python scripts/01_train/02_extract_embeddings.py
python scripts/01_train/31_extract_large_plms.py
python scripts/01_train/03_build_kg_channels.py

# Core ProtGraft training across backbones (3 seeds; Appendix Table A1)
python scripts/01_train/04_run_mvp.py

# Weight-injection, GNN, KGE, multimodal fusion, gamma_max Pareto & regularized baselines (Appendix Table A2)
python scripts/01_train/05_train_weight_injection.py
python scripts/01_train/08_gnn_baselines.py
python scripts/01_train/30_run_kg_baselines_16m.py
python scripts/01_train/44_run_gamma_pareto_and_rgat_res.py
python scripts/01_train/45_run_lora_strong_pres.py
```

---

## Stage 2: Representation Geometry, Subspace Ablations & KG Stress (`scripts/02_geometry_and_ablations/`)

```bash
python scripts/02_geometry_and_ablations/20a_compute_cache.py
python scripts/02_geometry_and_ablations/12_embedding_3d_landscape.py
python scripts/02_geometry_and_ablations/24_run_orth_necessity_ablation.py
python scripts/02_geometry_and_ablations/38b_run_cross_bb_orth_ablation.py
python scripts/02_geometry_and_ablations/39_run_kg_noise_sparsity.py
```

---

## Stage 3: Human Biology Suite, 23-Organ Atlas, ProteinGym & 7-Species Transfer (`scripts/03_biology_and_evolution/`)

```bash
# 7-species 4.2 Gyr zero-retrain transfer (Main Fig. 4)
python scripts/03_biology_and_evolution/28_run_species_ladder.py

# 14 independent human assays, 23-organ GTEx atlas, HPA->OpenCell & ProteinGym v1.3 (Main Fig. 5)
python scripts/03_biology_and_evolution/15_run_bio_double_dissociation.py
python scripts/03_biology_and_evolution/17_run_cross_species_platform.py
python scripts/03_biology_and_evolution/07_biological_case_studies.py
python scripts/03_biology_and_evolution/29_run_new_bio_downstream.py
python scripts/03_biology_and_evolution/29b_run_synthetic_lethality.py
python scripts/03_biology_and_evolution/32_run_proteingym_dms.py
python scripts/03_biology_and_evolution/42_run_28organ_pan_human_atlas.py
```

---

## Stage 4: Pre-2022 Clinical Translation, External Interactomes & Atomic 3D Structure (`scripts/04_clinical_and_3d_structure/`)

```bash
# Prospective ClinVar 2026, BioPlex 3.0 / HuRI, AlphaMissense synergy & OntoProtein comparator (Main Fig. 6-7)
python scripts/04_clinical_and_3d_structure/06_eval_clinvar_bioplex_stats.py
python scripts/04_clinical_and_3d_structure/40_run_sota_ontoprotein_am_saprot35m.py
python scripts/04_clinical_and_3d_structure/26_final_audit_strict_temporal.py
python scripts/04_clinical_and_3d_structure/46_run_reactome_v83_strict_temporal.py
python scripts/04_clinical_and_3d_structure/46b_ot26_cluster30_v83.py

# 613-PDB AlphaMissense rescue dissection, 602-pair Foldseek TM-align & 356-PDB atomic 3D probes (Main Fig. 8, Appendix Fig. A12)
python scripts/04_clinical_and_3d_structure/47_run_am_685_rescued_bio_discovery.py
python scripts/04_clinical_and_3d_structure/47b_run_am_685_with_afdb613.py
python scripts/04_clinical_and_3d_structure/48_run_wp1_3d_structure_analyses.py
python scripts/04_clinical_and_3d_structure/48b_expand_wp1_3d.py
```

---

## Stage 5: Regenerate Main & Appendix Figures (`scripts/05_figures/`)

```bash
# Main Figs. 1-7 (Main Fig. 8 & Appendix Fig. A12 are generated directly by 48 / 48b above)
python scripts/05_figures/37_make_fig1_roadmap.py
python scripts/05_figures/34_make_plates_fig2_fig3.py
python scripts/05_figures/35_make_plates_fig4_fig5.py
python scripts/05_figures/36_make_plates_fig6_fig7.py

# Appendix Figs. A1-A11
python scripts/05_figures/19_make_hieraptm_p12_p13_figures.py
python scripts/05_figures/18_make_dense_main4_main5.py
python scripts/05_figures/22_make_dense_fig8_fig9.py
python scripts/05_figures/09_generate_figures.py
python scripts/05_figures/10_glm_style_figure.py
python scripts/05_figures/11_nature_methods_scorecard.py
python scripts/05_figures/13_generate_downstream_deep_dives.py
```
