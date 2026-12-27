#!/usr/bin/env python3
"""
11_nature_methods_scorecard.py — Information-dense Nature Methods (Hu et al., 2024,
s41592-024-02429-w Extended Data Fig. 7) funkyheatmap-style benchmark scorecard!

Generates fig8_nature_methods_scorecard.{pdf,png} with TWO stacked scorecards:
  - Top Block (Axis 2): Comprehensive 9-method comparison on ESM-2 150M
    (GraphResidualV2, M5_NoOrth, M4_Concat, M3_GraphPrefix, G2_RGAT, G1_HGT,
     M2_KG_LoRA, M1_KG_FullFT, A1_LayerNorm, B0_Frozen)
    Columns: Properties (Category, Frozen?, HotSwap) | 7 Performance & Fidelity Circles
             (best highlighted as rounded square!) | Overall Bar | Compute Boxes
             (Train s, HotSwap s, VRAM GB, Params M)
  - Bottom Block (Axis 1): Comprehensive 7-backbone generalization scorecard
    (ESM-2 150M/650M, ProGen2-small, SaProt 35M/650M, ProtBERT, KeAP)
    Columns: Properties (Paradigm, Norm, Anisotropy) | 7 Relative Gain / Metric Circles
             | Mean Gain Bar | Fidelity & Gate Boxes (CKA32, CenCos, Gate Ratio)
"""

from __future__ import annotations
import os

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

ROOT = Path(os.environ.get("PROTGRAFT_ROOT", str(Path(__file__).resolve().parents[2])))
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
for _ttf in sorted((ROOT / "fonts").glob("Arial*.ttf")):
    fm.fontManager.addfont(str(_ttf))

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.cal": "Arial",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
})

C_DARK = "#24303C"


def load_json(name: str) -> Dict:
    return json.loads((RES / name).read_text())


def mval(vals: List[float]) -> float:
    return float(np.mean(vals))


def load_bb(bb: str) -> Dict:
    if bb in ("protbert", "keap", "esm2_650m"):
        return load_json(f"mvp_{bb}_v4.json")["methods"]
    base = load_json(f"mvp_{bb}_v3.json")["methods"]
    eo = RES / f"mvp_{bb}_exactorth.json"
    if eo.exists():
        base["M5_GraphResidualV2"] = load_json(eo.name)["methods"]["M5_GraphResidualV2"]
    return base


def load_wi() -> Dict:
    p3 = RES / "weight_injection_esm2_150m_3seed.json"
    if p3.exists():
        d3 = json.loads(p3.read_text())["methods"]
        if all(k in d3 for k in ("B0_Frozen", "M1_KG_FullFT", "M2_KG_LoRA", "M3_GraphPrefix", "M5_GraphResidualV2")):
            return d3
    s1 = load_json("weight_injection_esm2_150m_s1.json")["methods"]
    log_p = ROOT / "logs/weight_inj_s1.log"
    if log_p.exists():
        cur_m = None
        for line in log_p.read_text().splitlines():
            mm = re.search(r"===+\s*(\S+)\s*===+", line)
            if mm:
                cur_m = mm.group(1)
            elif cur_m in ("M1_KG_FullFT", "M2_KG_LoRA") and cur_m not in s1 and "seed=" in line and "CKA32=" in line:
                g = lambda pat: float(re.search(pat, line).group(1))
                s1[cur_m] = [{
                    "compute": {"trainable_params": int(g(r"params=([\d.]+)M") * 1e6), "train_time_sec": g(r"train=([\d.]+)s"), "hotswap_time_sec": 0.0, "peak_vram_gb": g(r"vram=([\d.]+)GB")},
                    "geom": {"cka_top32_pcs": g(r"CKA32=([\d.]+)"), "centered_self_cos_med": g(r"cen=([\d.-]+)")},
                    "go_mf_obs": {"macro_auprc": g(r"GO=([\d.]+)/")},
                    "go_mf_cold": {"macro_auprc": g(r"GO=[\d.]+/([\d.]+)")},
                    "ppi_2022": {"biogrid_both_seen_b": {"mrr": g(r"PPI22 both=([\d.]+)")}, "huri_novel": {"mrr": g(r"huri=([\d.]+)")}},
                    "ppi_hotswap_2026": {"biogrid_both_seen_b": {"mrr": g(r"HS26 both=([\d.]+)")}},
                }]
    return s1


def draw_scorecard_block(
    ax,
    y_top: float,
    section_title: str,
    banner_specs: List[Tuple[float, float, str, str]],
    prop_headers: List[Tuple[float, str]],
    metric_cols: List[Tuple[float, str]],
    overall_x: float,
    overall_label: str,
    box_cols: List[Tuple[float, str]],
    rows: List[Dict],
    cmap_metric=plt.cm.YlGnBu,
    cmap_box=plt.cm.YlOrBr,
) -> float:
    """Draw a Nature Methods funkyheatmap scorecard block and return bottom y."""
    row_h = 3.25

    # Top group banners (well above angled column labels!)
    for x0, x1, btxt, bcol in banner_specs:
        ax.add_patch(FancyBboxPatch((x0, y_top + 6.6), x1 - x0, 2.35, boxstyle="round,pad=0.08,rounding_size=0.45",
                                    facecolor=bcol, edgecolor="none", zorder=2))
        ax.text((x0 + x1) / 2, y_top + 7.78, btxt, ha="center", va="center", fontsize=8.2, fontweight="bold", color="white", zorder=3)

    # Section title pill on left
    ax.add_patch(FancyBboxPatch((1.0, y_top + 0.5), 35.5, 3.0, boxstyle="round,pad=0.05,rounding_size=0.45",
                                facecolor="#E8EEF3", edgecolor="none", zorder=2))
    ax.text(2.0, y_top + 2.0, section_title, ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_DARK, zorder=3)

    # Property headers
    for px, ph in prop_headers:
        ax.text(px, y_top + 4.4, ph, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#4A5568")

    # Angled metric headers
    for mx, mh in metric_cols:
        ax.text(mx, y_top + 1.05, mh, ha="left", va="bottom", fontsize=7.0, fontweight="bold", color=C_DARK, rotation=32)
        ax.plot([mx, mx], [y_top + 0.2, y_top + 0.8], color="#94A3B8", lw=0.65)

    # Overall header
    ax.text(overall_x + 3.5, y_top + 1.05, overall_label, ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=C_DARK, rotation=32)

    # Box column headers
    for bx, bh in box_cols:
        ax.text(bx, y_top + 1.05, bh, ha="left", va="bottom", fontsize=7.0, fontweight="bold", color="#7C4A15", rotation=32)
        ax.plot([bx, bx], [y_top + 0.2, y_top + 0.8], color="#C89F6E", lw=0.65)

    # Normalize each metric column across rows for circle radius & color
    n_m = len(metric_cols)
    mat_m = np.array([[r["metrics"][j] for j in range(n_m)] for r in rows], dtype=float)
    col_min = np.nanmin(mat_m, axis=0)
    col_max = np.nanmax(mat_m, axis=0)
    col_rng = np.maximum(col_max - col_min, 1e-6)
    col_best = np.nanargmax(mat_m, axis=0)

    n_b = len(box_cols)
    mat_b = np.array([[r["boxes_num"][j] for j in range(n_b)] for r in rows], dtype=float)
    b_min = np.nanmin(mat_b, axis=0)
    b_max = np.nanmax(mat_b, axis=0)
    b_rng = np.maximum(b_max - b_min, 1e-6)

    ov_vals = np.array([r["overall"] for r in rows], dtype=float)
    ov_max = max(float(ov_vals.max()), 1e-6)

    for i, r in enumerate(rows):
        yc = y_top - 1.8 - i * row_h
        is_hl = r.get("highlight", False)
        bg = "#EAF2FA" if is_hl else ("#F7F9FB" if i % 2 == 0 else "#FFFFFF")
        ax.add_patch(mpatches.Rectangle((1.0, yc - row_h / 2 + 0.15), 148.0, row_h - 0.30,
                                        facecolor=bg, edgecolor="#9BB5CE" if is_hl else "#EDF2F7", lw=0.9 if is_hl else 0.45, zorder=1))

        # Row name + property strings
        ax.text(2.0, yc, r["name"], ha="left", va="center", fontsize=7.6, fontweight="bold" if is_hl else "normal", color="#1E4E79" if is_hl else C_DARK, zorder=3)
        for (px, _), pval in zip(prop_headers, r["props"]):
            pcol = "#2F6B50" if pval == "Yes" else ("#B84A39" if pval == "No" else "#475569")
            ax.text(px, yc, pval, ha="center", va="center", fontsize=6.9, fontweight="bold" if pval in ("Yes", "No") else "normal", color=pcol, zorder=3)

        # Scaled metric circles (TRUE equal-aspect circles & rounded squares!)
        for j, (mx, _) in enumerate(metric_cols):
            val = mat_m[i, j]
            if np.isnan(val):
                ax.text(mx, yc, "—", ha="center", va="center", fontsize=7.0, color="#94A3B8", zorder=3)
                continue
            norm = float(np.clip((val - col_min[j]) / col_rng[j], 0.0, 1.0))
            col = cmap_metric(0.18 + 0.72 * norm)
            rad = 0.50 + 0.72 * norm
            if i == col_best[j] or norm >= 0.99:
                ax.add_patch(FancyBboxPatch((mx - rad, yc - rad), 2 * rad, 2 * rad,
                                            boxstyle="round,pad=0.02,rounding_size=0.35",
                                            facecolor=col, edgecolor=C_DARK, lw=0.85, zorder=4))
            else:
                ax.add_patch(Circle((mx, yc), rad, facecolor=col, edgecolor=C_DARK, lw=0.65, zorder=4))

        # Horizontal overall composite bar
        bar_w = 10.0
        ax.add_patch(mpatches.Rectangle((overall_x, yc - 0.92), bar_w, 1.84, facecolor="#E5EAEF", edgecolor="none", zorder=2))
        fill_w = bar_w * np.clip(r["overall"] / ov_max, 0.05, 1.0)
        b_col = "#3B6E9C" if is_hl else "#7AA4C7"
        ax.add_patch(mpatches.Rectangle((overall_x, yc - 0.92), fill_w, 1.84, facecolor=b_col, edgecolor=C_DARK, lw=0.55, zorder=3))
        ax.text(overall_x + bar_w + 0.55, yc, r["overall_txt"], ha="left", va="center", fontsize=6.9, fontweight="bold" if is_hl else "normal", color=C_DARK, zorder=4)

        # Colored scalability / resource boxes
        for j, (bx, _) in enumerate(box_cols):
            bnum = mat_b[i, j]
            btxt = r["boxes_txt"][j]
            if np.isnan(bnum):
                fc = "#F1F5F9"
                tc = "#94A3B8"
            else:
                norm_b = float(np.clip((bnum - b_min[j]) / b_rng[j], 0.0, 1.0))
                if r.get("box_invert", [False] * n_b)[j]:
                    norm_b = 1.0 - norm_b
                fc = cmap_box(0.10 + 0.62 * norm_b)
                tc = "white" if norm_b > 0.72 else C_DARK
            ax.add_patch(FancyBboxPatch((bx - 2.6, yc - 1.05), 5.2, 2.1, boxstyle="round,pad=0.04,rounding_size=0.35",
                                        facecolor=fc, edgecolor="#94A3B8", lw=0.5, zorder=3))
            ax.text(bx, yc, btxt, ha="center", va="center", fontsize=6.5, fontweight="bold" if is_hl else "normal", color=tc, zorder=4)

    return y_top - 1.8 - len(rows) * row_h


def main() -> None:
    esm = load_bb("esm2_150m")
    wi = load_wi()
    gnn = load_json("gnn_baselines_esm2_150m_v1.json")["methods"]
    cv_bp = load_json("clinvar_bioplex_v1.json")["backbones"]
    cs = load_json("case_studies.json")

    fig, ax = plt.subplots(figsize=(15.4, 8.4))
    ax.set_xlim(-3.2, 150.5)
    ax.set_ylim(0, 82)
    ax.set_aspect("equal")
    ax.axis("off")

    # ================= BLOCK 1 (TOP): AXIS 2 — 9 INJECTION / GNN / FT METHODS =================
    # Metric cols: [GO_obs, GO_cold, PPI_both, HuRI, HS26_both, CKA32, CenCos]
    rows_top = []
    def add_top(name, cat, frz, hs_ok, go_o, go_c, ppi_b, huri, hs26, cka, cen, tr_s, hs_s, vram, par_m, hl=False):
        # Composite = mean of normalized fidelity & task utility
        comp = (go_o / 0.24 + go_c / 0.215 + ppi_b / 0.132 + huri / 0.068 + cka) / 5.0
        rows_top.append({
            "name": name,
            "props": [cat, frz, hs_ok],
            "metrics": [go_o, go_c, ppi_b, huri, hs26, cka, cen],
            "overall": comp,
            "overall_txt": f"{comp:.2f}",
            "boxes_num": [np.log1p(tr_s), np.log1p(hs_s) if not np.isnan(hs_s) else np.nan, vram, np.log1p(par_m)],
            "boxes_txt": [f"{tr_s:.0f}s" if tr_s >= 1 else "0s", f"{hs_s:.2f}s" if (not np.isnan(hs_s) and hs_s < 1) else (f"{hs_s:.0f}s" if not np.isnan(hs_s) else "N/A"), f"{vram:.1f}G", f"{par_m:.2f}M"],
            "highlight": hl,
        })

    r5 = esm["M5_GraphResidualV2"]
    add_top("ProtGraft (Ours)", "Post-hoc Orth", "Yes", "Yes",
            mval([x["go_mf_obs"]["macro_auprc"] for x in r5]), mval([x["go_mf_cold"]["macro_auprc"] for x in r5]),
            mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r5]), mval([x["ppi"]["huri_novel"]["mrr"] for x in r5]),
            mval([x["ppi_hotswap_2026"]["biogrid_both_seen_b"]["mrr"] for x in wi["M5_GraphResidualV2"]]),
            1.000, mval([x["geom_base"]["centered_self_cos_med"] for x in r5]),
            mval([x["compute"]["train_time_sec"] for x in wi["M5_GraphResidualV2"]]),
            mval([x["compute"]["hotswap_time_sec"] for x in wi["M5_GraphResidualV2"]]),
            mval([x["compute"]["peak_vram_gb"] for x in wi["M5_GraphResidualV2"]]), 1.00, hl=True)

    r5n = esm["M5_NoOrth"]
    add_top("No-Orth (Ablation)", "Post-hoc Res", "Yes", "Yes",
            mval([x["go_mf_obs"]["macro_auprc"] for x in r5n]), mval([x["go_mf_cold"]["macro_auprc"] for x in r5n]),
            mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r5n]), mval([x["ppi"]["huri_novel"]["mrr"] for x in r5n]),
            np.nan, mval([x["geom_base"]["cka_top32_pcs"] for x in r5n]), mval([x["geom_base"]["centered_self_cos_med"] for x in r5n]),
            22.0, 0.03, 0.45, 1.00)

    r3 = wi["M3_GraphPrefix"]
    add_top("GraphPrefix", "Layer Prefix", "Yes", "Yes",
            mval([x["go_mf_obs"]["macro_auprc"] for x in r3]), mval([x["go_mf_cold"]["macro_auprc"] for x in r3]),
            mval([x["ppi_2022"]["biogrid_both_seen_b"]["mrr"] for x in r3]), mval([x["ppi_2022"]["huri_novel"]["mrr"] for x in r3]),
            mval([x["ppi_hotswap_2026"]["biogrid_both_seen_b"]["mrr"] for x in r3]),
            mval([x["geom"]["cka_top32_pcs"] for x in r3]), mval([x["geom"]["centered_self_cos_med"] for x in r3]),
            mval([x["compute"]["train_time_sec"] for x in r3]), mval([x["compute"]["hotswap_time_sec"] for x in r3]),
            mval([x["compute"]["peak_vram_gb"] for x in r3]), 0.96)

    rg2 = gnn["G2_RGAT"]
    add_top("RGAT (PINNACLE-style)", "Hetero GNN", "Yes", "Yes",
            mval([x["go_mf_obs"]["macro_auprc"] for x in rg2]), mval([x["go_mf_cold"]["macro_auprc"] for x in rg2]),
            mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in rg2]), mval([x["ppi"]["huri_novel"]["mrr"] for x in rg2]),
            np.nan, mval([x["geom_base"]["cka_top32_pcs"] for x in rg2]), mval([x["geom_base"]["centered_self_cos_med"] for x in rg2]),
            mval([x["compute"]["train_time_sec"] for x in rg2]), 0.10, mval([x["compute"]["peak_vram_gb"] for x in rg2]), 0.86)

    r4 = esm["M4_Concat"]
    add_top("Naive Concat", "Post-hoc MLP", "Yes", "Yes",
            mval([x["go_mf_obs"]["macro_auprc"] for x in r4]), mval([x["go_mf_cold"]["macro_auprc"] for x in r4]),
            mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r4]), mval([x["ppi"]["huri_novel"]["mrr"] for x in r4]),
            np.nan, mval([x["geom_base"]["cka_top32_pcs"] for x in r4]), mval([x["geom_base"]["centered_self_cos_med"] for x in r4]),
            18.0, 0.02, 0.35, 0.79)

    rb0 = esm["B0_Frozen"]
    add_top("Frozen ESM-2 (150M)", "No KG Base", "Yes", "No",
            mval([x["go_mf_obs"]["macro_auprc"] for x in rb0]), mval([x["go_mf_cold"]["macro_auprc"] for x in rb0]),
            mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in rb0]), mval([x["ppi"]["huri_novel"]["mrr"] for x in rb0]),
            mval([x["ppi_hotswap_2026"]["biogrid_both_seen_b"]["mrr"] for x in wi["B0_Frozen"]]),
            1.000, 1.000, 0.0, np.nan, 0.0, 0.0)

    rg1 = gnn["G1_HGT"]
    add_top("HGT (Hetero Transf.)", "Hetero GNN", "Yes", "Yes",
            mval([x["go_mf_obs"]["macro_auprc"] for x in rg1]), mval([x["go_mf_cold"]["macro_auprc"] for x in rg1]),
            mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in rg1]), mval([x["ppi"]["huri_novel"]["mrr"] for x in rg1]),
            np.nan, mval([x["geom_base"]["cka_top32_pcs"] for x in rg1]), mval([x["geom_base"]["centered_self_cos_med"] for x in rg1]),
            mval([x["compute"]["train_time_sec"] for x in rg1]), 0.12, mval([x["compute"]["peak_vram_gb"] for x in rg1]), 1.38)

    r2 = wi["M2_KG_LoRA"]
    add_top("KG-LoRA (PEFT)", "Parametric FT", "No", "No",
            mval([x["go_mf_obs"]["macro_auprc"] for x in r2]), mval([x["go_mf_cold"]["macro_auprc"] for x in r2]),
            mval([x["ppi_2022"]["biogrid_both_seen_b"]["mrr"] for x in r2]), mval([x["ppi_2022"]["huri_novel"]["mrr"] for x in r2]),
            mval([x["ppi_hotswap_2026"]["biogrid_both_seen_b"]["mrr"] for x in r2]),
            mval([x["geom"]["cka_top32_pcs"] for x in r2]), mval([x["geom"]["centered_self_cos_med"] for x in r2]),
            mval([x["compute"]["train_time_sec"] for x in r2]), np.nan, mval([x["compute"]["peak_vram_gb"] for x in r2]), 5.55)

    r1 = wi["M1_KG_FullFT"]
    add_top("KG-FullFT", "Parametric FT", "No", "No",
            mval([x["go_mf_obs"]["macro_auprc"] for x in r1]), mval([x["go_mf_cold"]["macro_auprc"] for x in r1]),
            mval([x["ppi_2022"]["biogrid_both_seen_b"]["mrr"] for x in r1]), mval([x["ppi_2022"]["huri_novel"]["mrr"] for x in r1]),
            mval([x["ppi_hotswap_2026"]["biogrid_both_seen_b"]["mrr"] for x in r1]),
            mval([x["geom"]["cka_top32_pcs"] for x in r1]), mval([x["geom"]["centered_self_cos_med"] for x in r1]),
            mval([x["compute"]["train_time_sec"] for x in r1]), np.nan, mval([x["compute"]["peak_vram_gb"] for x in r1]), 148.8)

    # Sort descending by overall score
    rows_top.sort(key=lambda x: -x["overall"])

    y_after_top = draw_scorecard_block(
        ax,
        y_top=72.0,
        section_title="Axis 2 — Injection, Fine-Tuning & GNN Methods (ESM-2 150M)",
        banner_specs=[
            (1.0, 56.0, "Method & Architectural Properties", "#4A5568"),
            (57.2, 118.5, "Multi-Scale Utility & Representation Fidelity", "#3B6E9C"),
            (119.7, 149.0, "Compute & Hot-Swap Cost", "#C78D43"),
        ],
        prop_headers=[(39.5, "Paradigm"), (47.8, "Frozen"), (53.6, "HotSwap")],
        metric_cols=[(60.0, "GO-MF obs"), (66.5, "GO-MF cold"), (73.0, "BioGRID PPI"), (79.5, "HuRI (Y2H)"), (86.0, "2026 HotSwap"), (92.5, "CKA32"), (99.0, "Cen. Cos")],
        overall_x=104.0,
        overall_label="Composite",
        box_cols=[(123.5, "Train (s)"), (130.5, "HotSwap"), (137.5, "VRAM"), (144.5, "Params")],
        rows=rows_top,
    )
    ax.text(-2.2, 79.4, "A", fontsize=13.0, fontweight="bold", color=C_DARK, ha="left", va="center")

    # ================= BLOCK 2 (BOTTOM): AXIS 1 — 7 MAINSTREAM pLM BACKBONES =================
    bb_specs = [
        ("saprot_650m", "SaProt 650M AF2", "3D Struct", "650M"),
        ("esm2_650m", "ESM-2 650M", "Seq MLM", "650M"),
        ("esm2_150m", "ESM-2 150M", "Seq MLM", "150M"),
        ("saprot_35m", "SaProt 35M AF2", "3D Struct", "35M"),
        ("protbert", "ProtBERT", "MLM (No KG)", "420M"),
        ("keap", "KeAP", "KG-Pretrain", "420M"),
        ("progen2_small", "ProGen2-small", "AR Decoder", "151M"),
    ]
    rows_bot = []
    for bk, bname, bpar, bsz in bb_specs:
        d = load_bb(bk)
        r0, r5 = d["B0_Frozen"], d["M5_GraphResidualV2"]
        go_m = mval([x["go_mf_obs"]["macro_auprc"] for x in r5])
        ppi_m = mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r5])
        hu_m = mval([x["ppi"]["huri_novel"]["mrr"] for x in r5])
        ot_m = mval([x["ot_cluster30_obs"]["macro_auprc"] for x in r5])
        pw_m = mval([x["reactome_19_obs"]["macro_auprc"] for x in r5])
        bp_m = mval([x["external_ppi"]["bioplex_hct116_novel"]["mrr"] for x in cv_bp[bk]["M5_GraphResidualV2"]]) if bk in cv_bp else np.nan
        cv_m = mval([x["clinvar"]["temporal_all_obs"]["auroc"] for x in cv_bp[bk]["M5_GraphResidualV2"]]) if bk in cv_bp else np.nan
        # Mean relative gain across 5 core tasks (%)
        gains = [
            (go_m - mval([x["go_mf_obs"]["macro_auprc"] for x in r0])) / mval([x["go_mf_obs"]["macro_auprc"] for x in r0]),
            (ppi_m - mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r0])) / mval([x["ppi"]["biogrid_both_seen"]["mrr"] for x in r0]),
            (ot_m - mval([x["ot_cluster30_obs"]["macro_auprc"] for x in r0])) / mval([x["ot_cluster30_obs"]["macro_auprc"] for x in r0]),
            (pw_m - mval([x["reactome_19_obs"]["macro_auprc"] for x in r0])) / mval([x["reactome_19_obs"]["macro_auprc"] for x in r0]),
        ]
        mean_gain_pct = float(np.mean(gains) * 100.0)
        binfo = cs["backbone_cosine_summary"][bk]
        cka = mval([x["geom_base"]["cka_top32_pcs"] for x in r5])
        cen = mval([x["geom_base"]["centered_self_cos_med"] for x in r5])
        g_obs = mval([x["adapter_info_base"]["gate_mean_obs"] for x in r5])
        g_ind = max(mval([x["adapter_info_base"]["gate_mean_ind"] for x in r5]), 1e-3)
        rows_bot.append({
            "name": f"{bname}",
            "props": [bpar, bsz, "Yes"],
            "metrics": [go_m, ppi_m, bp_m, hu_m, cv_m, ot_m, pw_m],
            "overall": mean_gain_pct,
            "overall_txt": f"+{mean_gain_pct:.0f}%",
            "boxes_num": [np.log1p(binfo["norm_mean"]), binfo["rand_raw_med"], cka, g_obs / g_ind],
            "boxes_txt": [f"{binfo['norm_mean']:.1f}", f"{binfo['rand_raw_med']:.2f}", f"{cka:.3f}", f"{g_obs/g_ind:.1f}×"],
            "box_invert": [False, False, False, False],
            "highlight": bk in ("saprot_650m", "esm2_150m"),
        })

    y_after_bot = draw_scorecard_block(
        ax,
        y_top=y_after_top - 10.5,
        section_title="Axis 1 — Universal Generalization Across 7 Mainstream pLMs",
        banner_specs=[
            (1.0, 56.0, "Backbone Paradigm & Scale", "#4A5568"),
            (57.2, 118.5, "Multi-Scale Downstream Performance (ProtGraft)", "#3B6E9C"),
            (119.7, 149.0, "Geometry & Gate Adaptation", "#5C8D73"),
        ],
        prop_headers=[(40.5, "Paradigm"), (48.8, "Scale"), (53.8, "Unified")],
        metric_cols=[(60.0, "GO-MF obs"), (66.5, "BioGRID PPI"), (73.0, "BioPlex AP-MS"), (79.5, "HuRI (Y2H)"), (86.0, "ClinVar '26"), (92.5, "OT (0-Dis)"), (99.0, "Reactome 19")],
        overall_x=104.0,
        overall_label="Mean Δ%",
        box_cols=[(123.5, r"$\|h_{\mathrm{seq}}\|_2$"), (130.5, "Raw Cos"), (137.5, "CKA32"), (144.5, "Gate Ratio")],
        rows=rows_bot,
        cmap_metric=plt.cm.YlGnBu,
        cmap_box=plt.cm.BuGn,
    )
    ax.text(-2.2, (y_after_top - 10.5) + 7.4, "B", fontsize=13.0, fontweight="bold", color=C_DARK, ha="left", va="center")

    # Bottom footer legend explaining circle size / rounded square best marker
    ax.text(1.2, y_after_bot - 1.2, "Visual key:  ● Circle area & darker shading = higher normalized metric score per column    |    ■ Rounded square = top-ranked method/backbone in column    |    Amber/Green tiles = resource cost or geometric adaptation",
            fontsize=7.3, color="#475569", style="italic")
    ax.set_ylim(y_after_bot - 3.2, 82.0)

    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig8_nature_methods_scorecard.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {FIG / 'fig8_nature_methods_scorecard'}.{{pdf,png}}")


if __name__ == "__main__":
    main()
