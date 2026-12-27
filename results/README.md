# Verified Experiment Results (`results/`)

All published metrics reported in the manuscript (Main Figs. 1–8, Appendix Figs. A1–A12, and Appendix Tables A1–A3) are archived in five domain categories below. Historical developmental/intermediate runs are separated under `99_dev_archive/` so reviewers can unambiguously distinguish final reported results from early iteration artifacts.

## Canonical Manuscript Mapping

| Category Folder | Canonical Result JSON | Manuscript Location |
| :--- | :--- | :--- |
| `00_provenance_and_audits/` | `leakage_audit.json`, `data_provenance_timestamps.json`, `snapshot_contract.json`, `masked_pathways.json`, `final_audit_strict_temporal_v1.json`, `downstream_cache_meta.json` | Appendix Table A3, Methods 4.1, Main Fig. 7 |
| `01_backbones_and_baselines/` | `large_plms_9bb_v1.json` | Appendix Table A1, Main Fig. 6a–b |
| `01_backbones_and_baselines/` | `mvp_*_exactorth.json`, `mvp_esm2_650m_v4.json`, `mvp_protbert_v4.json`, `mvp_keap_v4.json` | Appendix Table A1, Appendix Fig. A6 |
| `01_backbones_and_baselines/` | `kg_baselines_16m_v1.json`, `gnn_baselines_esm2_150m_v1.json`, `weight_injection_esm2_150m_3seed.json`, `table2_lora_strong_pres_v1.json`, `table2_rgat_res_v1.json` | Appendix Table A2, Main Fig. 6c–d, Appendix Figs. A4, A7 |
| `01_backbones_and_baselines/` | `sota_ontoprotein_am_saprot35m_v1.json` | Main Fig. 6b (420M matched OntoProtein/KeAP/ProtBERT) & Main Fig. 7a (AlphaMissense) |
| `02_geometry_and_ablations/` | `orth_necessity_ablation_v1.json`, `cross_bb_orth_ablation_v1.json`, `gamma_max_pareto_v1.json` | Main Fig. 2, Appendix Table A2 |
| `02_geometry_and_ablations/` | `kg_noise_sparsity_v1.json`, `embedding_3d_landscape_summary.json` | Main Fig. 3 |
| `03_biology_and_evolution/` | `species_ladder_7sp_v1.json` | Main Fig. 4 (7-species 4.2 Gyr zero-retrain transfer) |
| `03_biology_and_evolution/` | `bio_double_dissociation_v1.json`, `cross_species_platform_v1.json`, `new_bio_downstream_v1.json`, `pan_organ_23_atlas_v1.json`, `proteingym_dms_v1.json` | Main Fig. 5, Appendix Figs. A1–A3 |
| `03_biology_and_evolution/` | `case_studies.json`, `glm_style_summary.json`, `downstream_deep_dives_summary.json` | Main Fig. 7c–f, Appendix Figs. A5, A8–A11 |
| `04_clinical_and_3d_structure/` | `clinvar_bioplex_v2_fixed.json`, `reactome_v83_strict_temporal_v1.json`, `reactome_v83_ot_react19_c30_v1.json` | Main Fig. 7a–e, Appendix Tables A1 & A3 |
| `04_clinical_and_3d_structure/` | `am_685_rescued_bio_discovery_v1.json`, `wp1_3d_structure_analyses_v1.json` | Main Fig. 8, Appendix Fig. A12 |
| `99_dev_archive/` | `mvp_*_v2.json`, `mvp_*_v3.json`, `mvp_*_m5fix.json`, `weight_injection_esm2_150m_s1.json`, `clinvar_bioplex_v1.json` | Early pre-final development runs retained solely for provenance completeness |
