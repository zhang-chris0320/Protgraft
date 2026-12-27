#!/usr/bin/env python3
"""
Fig 1 — Original Nature Methods-inspired Architecture & Evaluation Roadmap for ProtGraft.
Grounded 100% in models/graph_residual_v2.py (RelationDisentangledEncoder + GraphResidualV2 +
inductive_knn_fallback + exact U_32 orthogonal projection) and authentic rendered AlphaFoldDB
v6 3D protein ribbon structures (ABCA1, ABCA4, NDUFB3, NDUFV1, TP53, GRIN2B, RNASEL, E. coli GroEL).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Ellipse
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image

RENDERS = Path(str(Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2])) / "cache/protein_renders"))
OUT = Path(str(Path(os.environ.get("PROTGRAFT_ROOT", Path(__file__).resolve().parents[2])) / "results/nature_plates"))
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.linewidth": 0.6,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

# Soft Nature Methods editorial palette (distinct original tone, crisp dark slate ink)
INK = "#0F172A"
SUB = "#475569"
CRIMSON = "#B91C1C"
NAVY = "#1E3A5F"
TEAL = "#0F766E"
AMBER = "#B45309"
PURPLE = "#6D28D9"


def rbox(ax, x, y, w, h, fc="white", ec="#334155", lw=0.95, rad=0.012, ls="-", alpha=1.0, zorder=2, shadow=False):
    if shadow:
        sh = FancyBboxPatch((x + 0.0025, y - 0.003), w, h,
                            boxstyle=f"round,pad=0.0,rounding_size={rad}",
                            fc="#94A3B8", ec="none", alpha=0.16, zorder=zorder - 0.5)
        ax.add_patch(sh)
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0.0,rounding_size={rad}",
                       fc=fc, ec=ec, lw=lw, ls=ls, alpha=alpha, zorder=zorder)
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.15, rad=0.0, ls="-", ms=9, zorder=5):
    ar = FancyArrowPatch((x1, y1), (x2, y2),
                         connectionstyle=f"arc3,rad={rad}",
                         arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.34}",
                         color=color, lw=lw, ls=ls, zorder=zorder)
    ax.add_patch(ar)
    return ar


def place_protein(ax, name: str, cx: float, cy: float, zoom: float = 0.085, zorder: int = 6):
    p = RENDERS / f"{name}.png"
    if not p.exists():
        return
    im = Image.open(p).convert("RGBA")
    # Tightly crop transparent margins so the protein fills the slot cleanly
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    oi = OffsetImage(np.asarray(im), zoom=zoom, interpolation="lanczos")
    ab = AnnotationBbox(oi, (cx, cy), frameon=False, zorder=zorder, pad=0.0)
    ax.add_artist(ab)


def draw_cylinder(ax, cx, cy, w, h, fc="#DBEAFE", ec="#2563EB", label="", zorder=4):
    # Clean database cylinder icon
    rect = patches.Rectangle((cx - w/2, cy - h/2), w, h, fc=fc, ec="none", zorder=zorder)
    ax.add_patch(rect)
    ax.plot([cx - w/2, cx - w/2], [cy - h/2, cy + h/2], color=ec, lw=0.8, zorder=zorder+1)
    ax.plot([cx + w/2, cx + w/2], [cy - h/2, cy + h/2], color=ec, lw=0.8, zorder=zorder+1)
    bot = Ellipse((cx, cy - h/2), w, h * 0.42, fc=fc, ec=ec, lw=0.8, zorder=zorder)
    top = Ellipse((cx, cy + h/2), w, h * 0.42, fc="#EFF6FF", ec=ec, lw=0.8, zorder=zorder+2)
    ax.add_patch(bot); ax.add_patch(top)
    if label:
        ax.text(cx, cy - 0.001, label, ha="center", va="center", fontsize=5.3, fontweight="bold", color=INK, zorder=zorder+3)


def draw_mini_heatmap(ax, x0, y0, w, h, mat, cmap="RdBu_r", zorder=5):
    nr, nc = mat.shape
    cw, ch = w / nc, h / nr
    cm = plt.get_cmap(cmap)
    for r in range(nr):
        for c in range(nc):
            col = cm(mat[r, c])
            ax.add_patch(patches.Rectangle((x0 + c*cw, y0 + (nr-1-r)*ch), cw, ch,
                                           fc=col, ec="white", lw=0.35, zorder=zorder))
    ax.add_patch(patches.Rectangle((x0, y0), w, h, fc="none", ec="#334155", lw=0.65, zorder=zorder+1))


def make_fig1():
    fig = plt.figure(figsize=(16.5, 17.8), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, 1.0); ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ==========================================================================
    # PANEL a: END-TO-END PROTGRAFT ARCHITECTURE (y: 0.470 .. 0.992)
    # ==========================================================================
    ax.text(0.015, 0.978, "a", fontsize=14, fontweight="bold", color=INK, va="top")
    ax.text(0.036, 0.976, "ProtGraft: orthogonal cellular-context grafting architecture for frozen protein language models",
            fontsize=11.0, fontweight="bold", color=INK, va="top")

    # Outer soft backdrop card for Panel a
    rbox(ax, 0.015, 0.478, 0.970, 0.484, fc="#F8FAFC", ec="#CBD5E1", lw=0.9, rad=0.014, zorder=0)

    # --- Top Curved Hot-Swap Loop (Original signature: 0.03 s Nystrom update) ---
    arrow(ax, 0.770, 0.916, 0.145, 0.916, color=CRIMSON, lw=1.45, rad=0.085, ls="--", ms=10, zorder=6)
    rbox(ax, 0.352, 0.933, 0.312, 0.024, fc="#FEF2F2", ec=CRIMSON, lw=0.85, rad=0.008, zorder=7)
    ax.text(0.508, 0.945, "0.03 s Closed-Form Nyström Hot-Swap  (2022 → 2026 KG / Organ Subgraph / Species U₃₂)",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=CRIMSON, zorder=8)

    # ------------------------------------------------------------------
    # STAGE 0 (LEFT, x: 0.025..0.188): INPUT PROTEIN + 4-CH BIO-KG
    # ------------------------------------------------------------------
    # Sequence & 3D structure input card
    rbox(ax, 0.025, 0.735, 0.162, 0.172, fc="white", ec="#64748B", lw=0.95, rad=0.010, shadow=True, zorder=2)
    ax.text(0.106, 0.896, "Input Protein & 3D Fold", ha="center", va="top", fontsize=7.0, fontweight="bold", color=INK, zorder=4)
    # Colored amino acid sequence bar
    seq_chars = list("MEEPQSD··GVL")
    seq_cols  = ["#DBEAFE","#FEE2E2","#FEE2E2","#FEF3C7","#DCFCE7","#E0E7FF","#FEE2E2","#F1F5F9","#F1F5F9","#DCFCE7","#DBEAFE","#FEF3C7"]
    sx0 = 0.033
    for idx, (ch, sc) in enumerate(zip(seq_chars, seq_cols)):
        ax.add_patch(patches.Rectangle((sx0 + idx*0.0121, 0.865), 0.0114, 0.017, fc=sc, ec="#94A3B8", lw=0.35, zorder=4))
        ax.text(sx0 + idx*0.0121 + 0.0057, 0.8735, ch, ha="center", va="center", fontsize=5.3, fontweight="bold", color=INK, zorder=5)
    ax.text(0.106, 0.855, "1D sequence  +  AFDB v6 3Di tokens", ha="center", va="center", fontsize=5.3, color=SUB, zorder=4)
    # Real 3D AlphaFold protein (TP53 pLDDT ribbon!)
    place_protein(ax, "TP53", 0.106, 0.793, zoom=0.088, zorder=5)
    ax.text(0.106, 0.742, "N = 20,659 canonical human Swiss-Prot", ha="center", va="bottom", fontsize=5.2, fontweight="bold", color=NAVY, zorder=5)

    # Multi-channel Bio-KG input card
    rbox(ax, 0.025, 0.494, 0.162, 0.224, fc="white", ec="#64748B", lw=0.95, rad=0.010, shadow=True, zorder=2)
    ax.text(0.106, 0.708, "4-Channel Bio-KG Context", ha="center", va="top", fontsize=7.0, fontweight="bold", color=INK, zorder=4)
    cyl_specs = [
        (0.066, 0.664, "#DBEAFE", "#2563EB", "BioGRID\nPPI"),
        (0.146, 0.664, "#CCFBF1", "#0D9488", "Reactome\nPathway"),
        (0.066, 0.608, "#FEF3C7", "#D97706", "dbPTM\nPTM"),
        (0.146, 0.608, "#FCE7F3", "#BE185D", "OpenTgt*\n0-Dis eval"),
    ]
    for cx, cy, fc_c, ec_c, lbl in cyl_specs:
        draw_cylinder(ax, cx, cy, 0.064, 0.030, fc=fc_c, ec=ec_c, label=lbl, zorder=4)
    arrow(ax, 0.106, 0.584, 0.106, 0.566, color=SUB, lw=1.0, ms=7)
    rbox(ax, 0.034, 0.534, 0.144, 0.030, fc="#F0FDFA", ec=TEAL, lw=0.8, rad=0.006, zorder=4)
    ax.text(0.106, 0.549, "PPMI–SVD (4 × 64-d)  +  mask mᵢ", ha="center", va="center", fontsize=5.5, fontweight="bold", color=TEAL, zorder=5)
    rbox(ax, 0.034, 0.501, 0.144, 0.026, fc="#EFF6FF", ec=NAVY, lw=0.75, ls="--", rad=0.006, zorder=4)
    ax.text(0.106, 0.514, "0-ch Cold Fallback: Centered k-NN (k=8)", ha="center", va="center", fontsize=5.1, fontweight="bold", color=NAVY, zorder=5)

    # ------------------------------------------------------------------
    # TOP MACRO PIPELINE CAPSULES (y: 0.840..0.908)
    # ------------------------------------------------------------------
    # Capsule 1: Frozen pLM Backbone
    rbox(ax, 0.214, 0.840, 0.172, 0.068, fc="#FEF3C7", ec="#D97706", lw=1.25, rad=0.022, shadow=True, zorder=4)
    ax.text(0.300, 0.884, "Frozen pLM Backbone (❄)", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#78350F", zorder=5)
    ax.text(0.300, 0.861, "9 Backbones (35M–3.0B) · 5 Paradigms", ha="center", va="center", fontsize=5.6, color="#92400E", zorder=5)
    ax.text(0.300, 0.848, "ESM-2 · ProGen2 · SaProt · ProtT5 · KeAP", ha="center", va="center", fontsize=5.1, color=SUB, zorder=5)

    # Capsule 2: Relation-Disentangled Attention
    rbox(ax, 0.414, 0.840, 0.178, 0.068, fc="#FFEDD5", ec="#EA580C", lw=1.25, rad=0.022, shadow=True, zorder=4)
    ax.text(0.503, 0.884, "Relation-Disentangled Attn.", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#7C2D12", zorder=5)
    ax.text(0.503, 0.861, "Per-Channel Towers + Query Attention", ha="center", va="center", fontsize=5.6, color="#9A3412", zorder=5)
    ax.text(0.503, 0.848, "d_g = 256 → to_seq MLP → L2-norm r̂ᵢ", ha="center", va="center", fontsize=5.2, color=SUB, zorder=5)

    # Capsule 3: Confidence Gate & Orthogonal Projection
    rbox(ax, 0.620, 0.840, 0.184, 0.068, fc="#E0F2FE", ec="#0284C7", lw=1.25, rad=0.022, shadow=True, zorder=4)
    ax.text(0.712, 0.884, "Gate g(c) & Orthogonal Π⊥", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#0C4A6E", zorder=5)
    ax.text(0.712, 0.861, "Exact Top-32 PC Complement Lock", ha="center", va="center", fontsize=5.6, color="#0369A1", zorder=5)
    ax.text(0.712, 0.848, "No Outer LayerNorm · α=0 Identity Init", ha="center", va="center", fontsize=5.2, color=SUB, zorder=5)

    # Connecting macro arrows
    arrow(ax, 0.187, 0.874, 0.213, 0.874, color=INK, lw=1.35)
    arrow(ax, 0.387, 0.874, 0.413, 0.874, color=INK, lw=1.35)
    arrow(ax, 0.593, 0.874, 0.619, 0.874, color=INK, lw=1.35)
    arrow(ax, 0.805, 0.874, 0.826, 0.874, color=CRIMSON, lw=1.55)

    # ------------------------------------------------------------------
    # DETAILED CODE-ACCURATE BREAKOUT BOXES UNDERNEATH EACH CAPSULE (y: 0.494..0.816)
    # ------------------------------------------------------------------
    # Subtle trapezoid zoom connectors from capsules to breakout boxes
    for cx1, cx2, bx1, bx2, col in [
        (0.240, 0.360, 0.214, 0.386, "#F59E0B"),
        (0.440, 0.566, 0.414, 0.592, "#F97316"),
        (0.646, 0.778, 0.620, 0.804, "#0284C7"),
    ]:
        ax.plot([cx1, bx1 + 0.008], [0.840, 0.816], color=col, lw=0.75, ls=":", zorder=2)
        ax.plot([cx2, bx2 - 0.008], [0.840, 0.816], color=col, lw=0.75, ls=":", zorder=2)

    # --- Breakout 1: Frozen pLM Internals & Train-Split U_32 Basis ---
    rbox(ax, 0.214, 0.494, 0.172, 0.322, fc="white", ec="#D97706", lw=1.0, rad=0.010, shadow=True, zorder=3)
    ax.text(0.300, 0.806, "Frozen Pretrained Space (∇ = 0)", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#92400E", zorder=5)
    # Transformer layers stack (horizontal blocks like neural schematic)
    layers = [
        ("Multi-Head Self-Attention", "#FEF9C3", "#CA8A04"),
        ("Add & Norm  (frozen)", "#F8FAFC", "#64748B"),
        ("Feed-Forward Network", "#FFEDD5", "#EA580C"),
        ("Add & Norm  (frozen)", "#F8FAFC", "#64748B"),
    ]
    rbox(ax, 0.226, 0.684, 0.148, 0.108, fc="#FFFBEB", ec="#F59E0B", lw=0.7, ls="--", rad=0.006, zorder=4)
    for li, (lt, lfc, lec) in enumerate(layers):
        ly = 0.768 - li * 0.0235
        rbox(ax, 0.233, ly, 0.134, 0.019, fc=lfc, ec=lec, lw=0.65, rad=0.004, zorder=5)
        ax.text(0.300, ly + 0.0095, lt, ha="center", va="center", fontsize=5.1, fontweight="bold", color=INK, zorder=6)
    ax.text(0.300, 0.689, "Transformer Layers × L  (weights locked)", ha="center", va="center", fontsize=4.9, style="italic", color="#92400E", zorder=6)
    arrow(ax, 0.300, 0.684, 0.300, 0.664, color=INK, lw=1.0, ms=7)
    rbox(ax, 0.230, 0.634, 0.140, 0.029, fc="#EFF6FF", ec=NAVY, lw=0.85, rad=0.006, zorder=5)
    ax.text(0.300, 0.6485, r"Mean Pool  $\mathbf{h}_i \in \mathbb{R}^{D}$  (raw norm preserved)", ha="center", va="center", fontsize=5.4, fontweight="bold", color=NAVY, zorder=6)

    # Split down to U_32 extraction
    arrow(ax, 0.300, 0.634, 0.300, 0.612, color=NAVY, lw=1.0, ms=7)
    rbox(ax, 0.226, 0.506, 0.148, 0.104, fc="#F1F5F9", ec=NAVY, lw=0.85, rad=0.007, zorder=4)
    ax.text(0.300, 0.601, "Leading Sequence Subspace  U₃₂", ha="center", va="top", fontsize=6.0, fontweight="bold", color=NAVY, zorder=5)
    ax.text(0.300, 0.578, r"$\mathrm{SVD}(\mathbf{H}_{\mathrm{train}} - \boldsymbol{\mu}) \rightarrow \mathbf{U}_{32} \in \mathbb{R}^{D\times 32}$", ha="center", va="center", fontsize=5.7, color=INK, zorder=5)
    # Mini scree bar visual inside U_32 box!
    bx0, by0 = 0.240, 0.520
    scree_h = [0.036, 0.029, 0.024, 0.019, 0.016, 0.013, 0.011, 0.009, 0.006, 0.005, 0.004, 0.003]
    for bi, bh in enumerate(scree_h):
        c_b = NAVY if bi < 7 else "#CBD5E1"
        ax.add_patch(patches.Rectangle((bx0 + bi*0.0095, by0), 0.0075, bh, fc=c_b, ec="none", zorder=5))
    ax.plot([bx0 + 6.9*0.0095, bx0 + 6.9*0.0095], [by0, by0 + 0.040], color=CRIMSON, ls="--", lw=0.9, zorder=6)
    ax.text(bx0 + 0.032, by0 + 0.036, "k=32: 84–92% var.", fontsize=4.8, fontweight="bold", color=NAVY, zorder=6)
    ax.text(0.300, 0.511, "Train-split only · intrinsic biophysics floor", ha="center", va="bottom", fontsize=4.8, color=SUB, zorder=6)

    # --- Breakout 2: Relation-Disentangled Attention Internals ---
    rbox(ax, 0.414, 0.494, 0.178, 0.322, fc="white", ec="#EA580C", lw=1.0, rad=0.010, shadow=True, zorder=3)
    ax.text(0.503, 0.806, "RelationDisentangledEncoder", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#9A3412", zorder=5)
    # Input arrow from Bio-KG bottom box across into Breakout 2
    arrow(ax, 0.187, 0.548, 0.412, 0.752, color=TEAL, lw=1.05, rad=-0.06, ms=8, zorder=5)
    # 4 parallel channel projection towers
    ch_names = ["PPI", "Path", "PTM", "Dis*"]
    ch_fcs   = ["#DBEAFE", "#CCFBF1", "#FEF3C7", "#FCE7F3"]
    ch_ecs   = ["#2563EB", "#0D9488", "#D97706", "#BE185D"]
    for ci, (cn, cfc, cec) in enumerate(zip(ch_names, ch_fcs, ch_ecs)):
        cx_t = 0.424 + ci * 0.0405
        rbox(ax, cx_t, 0.728, 0.036, 0.056, fc=cfc, ec=cec, lw=0.75, rad=0.005, zorder=5)
        ax.text(cx_t + 0.018, 0.770, cn, ha="center", va="center", fontsize=5.3, fontweight="bold", color=INK, zorder=6)
        ax.text(cx_t + 0.018, 0.752, "Lin(64→256)", ha="center", va="center", fontsize=4.2, color=SUB, zorder=6)
        ax.text(cx_t + 0.018, 0.738, "LN+GELU", ha="center", va="center", fontsize=4.2, color=SUB, zorder=6)
        arrow(ax, cx_t + 0.018, 0.728, cx_t + 0.018, 0.706, color=cec, lw=0.8, ms=6)

    # Query + Mask-aware Attention block with mini attention matrix visual!
    rbox(ax, 0.424, 0.614, 0.158, 0.090, fc="#FFF7ED", ec="#EA580C", lw=0.85, rad=0.007, zorder=4)
    ax.text(0.503, 0.695, "Mask-Aware Cross-Channel Attention", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#9A3412", zorder=5)
    ax.text(0.478, 0.668, r"$\mathbf{q} = \mathbf{W}_q \tilde{\mathbf{h}}_i$", ha="center", va="center", fontsize=5.6, color=NAVY, zorder=5)
    ax.text(0.478, 0.646, r"$s_r = \mathbf{v}_r^{\top}\tanh(\mathbf{H}_r + \mathbf{q})$", ha="center", va="center", fontsize=5.3, color=INK, zorder=5)
    ax.text(0.478, 0.625, r"$\alpha_r = \mathrm{softmax}(\mathrm{mask}(s_r, m_r))$", ha="center", va="center", fontsize=5.0, color=SUB, zorder=5)
    # Crisp 4x4 attention weight grid graphic (inspired by Nature Methods tensor blocks)
    rng_m = np.random.default_rng(11)
    att_mat = np.array([[0.82, 0.35, 0.25, 0.12],
                        [0.42, 0.78, 0.30, 0.15],
                        [0.20, 0.28, 0.88, 0.18],
                        [0.15, 0.22, 0.55, 0.76]])
    draw_mini_heatmap(ax, 0.538, 0.625, 0.036, 0.056, att_mat, cmap="YlOrRd", zorder=6)
    ax.text(0.556, 0.619, "α weights", ha="center", va="top", fontsize=4.3, color=SUB, zorder=6)

    # Sequence standardized query arrow from Breakout 1 into Attention
    arrow(ax, 0.386, 0.648, 0.422, 0.658, color=NAVY, lw=1.05, ms=7)

    # Down to to_seq MLP + L2 normalize
    arrow(ax, 0.503, 0.614, 0.503, 0.592, color="#EA580C", lw=1.0, ms=7)
    rbox(ax, 0.428, 0.548, 0.150, 0.042, fc="#F8FAFC", ec="#475569", lw=0.8, rad=0.006, zorder=5)
    ax.text(0.503, 0.576, "to_seq Projection MLP", ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK, zorder=6)
    ax.text(0.503, 0.559, "Linear(256→512) → GELU → Linear(512→D)", ha="center", va="center", fontsize=4.8, color=SUB, zorder=6)

    arrow(ax, 0.503, 0.548, 0.503, 0.530, color="#EA580C", lw=1.0, ms=7)
    rbox(ax, 0.438, 0.503, 0.130, 0.026, fc="#FEF2F2", ec=CRIMSON, lw=0.85, rad=0.006, zorder=5)
    ax.text(0.503, 0.516, r"Unit Direction  $\hat{\mathbf{r}}_i = \mathbf{r}_i / \|\mathbf{r}_i\|_2$", ha="center", va="center", fontsize=5.5, fontweight="bold", color=CRIMSON, zorder=6)

    # --- Breakout 3: Confidence Gate + Geometric Orthogonal Projector + Residual ---
    rbox(ax, 0.620, 0.494, 0.184, 0.322, fc="white", ec="#0284C7", lw=1.0, rad=0.010, shadow=True, zorder=3)
    ax.text(0.712, 0.806, "Gated Orthogonal Residual Plug-In", ha="center", va="top", fontsize=6.6, fontweight="bold", color="#0C4A6E", zorder=5)
    # Arrow from r_hat into Gate & Projector
    arrow(ax, 0.569, 0.516, 0.624, 0.742, color=CRIMSON, lw=1.1, rad=0.14, ms=7)
    # Arrow from U_32 basis into Projector
    arrow(ax, 0.375, 0.535, 0.624, 0.636, color=NAVY, lw=0.95, ls="--", rad=-0.09, ms=7)

    # Gate Net sub-card
    rbox(ax, 0.630, 0.718, 0.164, 0.072, fc="#F0F9FF", ec="#0284C7", lw=0.8, rad=0.007, zorder=4)
    ax.text(0.712, 0.781, "Evidence-Confidence Gate  g(c)", ha="center", va="top", fontsize=5.8, fontweight="bold", color="#0369A1", zorder=5)
    ax.text(0.712, 0.758, r"$\mathbf{g}_i = \sigma(\mathrm{MLP}([\tilde{\mathbf{h}}_i,\; \hat{\mathbf{r}}_i,\; \mathbf{c}_i])) \in [0,1]^D$", ha="center", va="center", fontsize=5.3, color=INK, zorder=5)
    ax.text(0.712, 0.739, "cᵢ = [in_graph, log(1+deg), cov, max_knn]", ha="center", va="center", fontsize=4.6, color=SUB, zorder=5)
    ax.text(0.712, 0.725, "0-ch dark proteome: 0.11   vs   4-ch annotated: 0.97", ha="center", va="center", fontsize=4.6, fontweight="bold", color=TEAL, zorder=5)

    arrow(ax, 0.712, 0.718, 0.712, 0.697, color="#0284C7", lw=1.0, ms=7)

    # Exact Orthogonal Subspace Projection Visual Card (original 3D geometry schematic!)
    rbox(ax, 0.630, 0.576, 0.164, 0.120, fc="#FFFFFF", ec=CRIMSON, lw=0.95, rad=0.007, zorder=4)
    ax.text(0.712, 0.688, "Exact Algebraic Orthogonal Projection", ha="center", va="top", fontsize=5.7, fontweight="bold", color=CRIMSON, zorder=5)
    ax.text(0.712, 0.667, r"$\mathbf{\Pi}_{\perp}(\mathbf{v}) = \mathbf{v} - \mathbf{U}_{32}(\mathbf{U}_{32}^{\top}\mathbf{v})$", ha="center", va="center", fontsize=5.8, fontweight="bold", color=INK, zorder=5)
    # Mini isometric plane U_32 + 90-degree vertical Delta_perp vector!
    plane = Polygon([(0.650, 0.600), (0.715, 0.586), (0.774, 0.610), (0.709, 0.624)],
                    fc="#DBEAFE", ec=NAVY, lw=0.85, alpha=0.88, zorder=5)
    ax.add_patch(plane)
    ax.text(0.752, 0.595, r"$\mathbf{U}_{32}$ floor", fontsize=5.1, fontweight="bold", color=NAVY, zorder=6)
    ax.text(0.655, 0.588, "locked!", fontsize=4.6, style="italic", color=NAVY, zorder=6)
    # Origin dot on plane + 90-deg arrow straight up + right-angle square
    ox, oy = 0.706, 0.606
    ax.scatter([ox], [oy], s=18, c=NAVY, ec="white", lw=0.4, zorder=7)
    arrow(ax, ox, oy, ox, 0.654, color=CRIMSON, lw=1.6, ms=8, zorder=7)
    ax.plot([ox, ox + 0.008, ox + 0.008], [oy + 0.008, oy + 0.008, oy], color=INK, lw=0.75, zorder=7)
    ax.text(ox + 0.012, 0.642, r"$\mathbf{\Delta}_{\perp}$ (90°)", fontsize=5.3, fontweight="bold", color=CRIMSON, zorder=7)
    ax.text(0.712, 0.580, r"$\mathbf{U}_{32}^{\top}\mathbf{z}_i \equiv \mathbf{U}_{32}^{\top}\mathbf{h}_i \;\;(\mathrm{CKA}_{\mathrm{top32}}=1.000)$",
            ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=NAVY, zorder=6)

    arrow(ax, 0.712, 0.576, 0.712, 0.556, color=CRIMSON, lw=1.1, ms=7)

    # Final Scale-Adaptive Residual Equation Box (NO outer LayerNorm!)
    rbox(ax, 0.630, 0.502, 0.164, 0.052, fc="#FEF2F2", ec=CRIMSON, lw=1.05, rad=0.007, zorder=5)
    ax.text(0.712, 0.543, "Scale-Adaptive Residual (No Outer LN)", ha="center", va="top", fontsize=5.4, fontweight="bold", color=CRIMSON, zorder=6)
    ax.text(0.712, 0.521, r"$\mathbf{z}_i = \mathbf{h}_i + \gamma_{\max}\tanh(\alpha)\|\mathbf{h}_i\|_2\,\mathbf{\Pi}_{\perp}(\mathbf{g}_i\!\odot\!\hat{\mathbf{r}}_i)$",
            ha="center", va="center", fontsize=5.2, fontweight="bold", color=INK, zorder=6)
    ax.text(0.712, 0.506, r"$\gamma_{\max}=0.5,\;\alpha_0=0 \Rightarrow \|\mathbf{z}_i-\mathbf{h}_i\|_2/\|\mathbf{h}_i\|_2 \leq 0.5$",
            ha="center", va="bottom", fontsize=4.5, color=SUB, zorder=6)

    # ------------------------------------------------------------------
    # STAGE 4 (FAR RIGHT, x: 0.828..0.976): BIOLOGICAL OUTPUT WITH REAL 3D PROTEINS
    # ------------------------------------------------------------------
    rbox(ax, 0.828, 0.494, 0.148, 0.414, fc="#F0FDF4", ec="#059669", lw=1.1, rad=0.012, shadow=True, zorder=3)
    ax.text(0.902, 0.898, "Context-Grafted\nEmbedding  zᵢ", ha="center", va="top", fontsize=7.4, fontweight="bold", color="#065F46", zorder=5)

    # Real 3D Paralog Separation Vignette (ABCA1 vs ABCA4)
    rbox(ax, 0.836, 0.708, 0.132, 0.152, fc="white", ec="#10B981", lw=0.8, rad=0.008, zorder=4)
    ax.text(0.902, 0.852, "Paralog Disentanglement", ha="center", va="top", fontsize=5.7, fontweight="bold", color=INK, zorder=5)
    place_protein(ax, "ABCA1", 0.868, 0.790, zoom=0.056, zorder=6)
    place_protein(ax, "ABCA4", 0.936, 0.790, zoom=0.056, zorder=6)
    arrow(ax, 0.895, 0.790, 0.880, 0.790, color=CRIMSON, lw=1.0, ms=6, zorder=7)
    arrow(ax, 0.909, 0.790, 0.924, 0.790, color=CRIMSON, lw=1.0, ms=6, zorder=7)
    ax.text(0.868, 0.742, "ABCA1 (Liver)", ha="center", fontsize=4.7, fontweight="bold", color="#C2410C", zorder=6)
    ax.text(0.936, 0.742, "ABCA4 (Retina)", ha="center", fontsize=4.7, fontweight="bold", color=TEAL, zorder=6)
    ax.text(0.902, 0.715, "Identical 3D fold: cos 0.926 → 0.856", ha="center", fontsize=4.7, fontweight="bold", color=CRIMSON, zorder=6)

    # Real 3D Complex Subunit Tightening Vignette (NDUFB3 + NDUFV1)
    rbox(ax, 0.836, 0.546, 0.132, 0.150, fc="white", ec="#10B981", lw=0.8, rad=0.008, zorder=4)
    ax.text(0.902, 0.688, "Complex Co-Assembly", ha="center", va="top", fontsize=5.7, fontweight="bold", color=INK, zorder=5)
    place_protein(ax, "NDUFB3", 0.867, 0.625, zoom=0.054, zorder=6)
    place_protein(ax, "NDUFV1", 0.935, 0.625, zoom=0.056, zorder=6)
    arrow(ax, 0.883, 0.625, 0.900, 0.625, color=TEAL, lw=1.05, ms=6, zorder=7)
    arrow(ax, 0.920, 0.625, 0.903, 0.625, color=TEAL, lw=1.05, ms=6, zorder=7)
    ax.text(0.867, 0.578, "NDUFB3", ha="center", fontsize=4.8, fontweight="bold", color=CRIMSON, zorder=6)
    ax.text(0.935, 0.578, "NDUFV1", ha="center", fontsize=4.8, fontweight="bold", color=NAVY, zorder=6)
    ax.text(0.902, 0.553, "Complex I subunits: cos 0.308 → 0.361", ha="center", fontsize=4.7, fontweight="bold", color=TEAL, zorder=6)

    # Bottom efficiency pill inside Stage 4
    rbox(ax, 0.836, 0.503, 0.132, 0.034, fc="#065F46", ec="none", rad=0.006, zorder=5)
    ax.text(0.902, 0.520, "1.00M params · 23 s train\n0.49 GB VRAM · CKA₃₂ = 1.000", ha="center", va="center", fontsize=4.8, fontweight="bold", color="white", zorder=6)

    # ==========================================================================
    # PANEL b: ORIGINAL 3-PILLAR CURATION, LEAKAGE CONTROL & EVALUATION ROADMAP
    # (y: 0.015 .. 0.456)
    # ==========================================================================
    ax.text(0.015, 0.458, "b", fontsize=14, fontweight="bold", color=INK, va="top")
    ax.text(0.036, 0.456, "Leakage-controlled proteome curation, four controlled pairings (Pairs A–D), and multi-scale biological evaluation",
            fontsize=11.0, fontweight="bold", color=INK, va="top")

    # ------------------------------------------------------------------
    # PILLAR 1 (LEFT, x: 0.015..0.315): Proteome Curation & Leakage Controls
    # ------------------------------------------------------------------
    rbox(ax, 0.015, 0.016, 0.300, 0.422, fc="#EFF6FF", ec="#93C5FD", lw=1.0, rad=0.012, zorder=1)
    ax.text(0.165, 0.429, "Proteome Curation & Leakage Guards", ha="center", va="top", fontsize=7.6, fontweight="bold", color=NAVY, zorder=4)

    # Card 1.1: Harmonized Multi-Modal Proteome + Real 3D Complex Icon
    rbox(ax, 0.025, 0.296, 0.280, 0.118, fc="white", ec="#60A5FA", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.034, 0.405, "Canonical Proteome & Structural Coverage", ha="left", va="top", fontsize=6.3, fontweight="bold", color=INK, zorder=4)
    bullets_1 = [
        "• UniProtKB/Swiss-Prot UP000005640: 20,659 proteins",
        "• AlphaFoldDB v6 3Di tokens: 20,324 (98.4%)",
        "• BioGRID v4.4.216 ('22): 76,001 physical PPIs",
        "• Reactome: 51,660 edges | dbPTM '21: 556,290 sites",
    ]
    for bi, bt in enumerate(bullets_1):
        ax.text(0.034, 0.382 - bi * 0.020, bt, ha="left", va="top", fontsize=5.1, color=SUB, zorder=4)
    place_protein(ax, "PPP2R5A", 0.268, 0.344, zoom=0.062, zorder=5)
    ax.text(0.268, 0.301, "PPP2R5A (3D)", ha="center", fontsize=4.5, fontweight="bold", color=PURPLE, zorder=5)

    arrow(ax, 0.165, 0.295, 0.165, 0.278, color=NAVY, lw=1.1, ms=7)

    # Card 1.2: 5 Explicit Temporal & Relation Leakage Controls
    rbox(ax, 0.025, 0.162, 0.280, 0.114, fc="white", ec="#60A5FA", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.034, 0.268, "Five Temporal & Relation-Specific Leakage Controls", ha="left", va="top", fontsize=6.3, fontweight="bold", color=CRIMSON, zorder=4)
    guards = [
        ("1. Temporal 2022→2026", "BioGRID, Open Targets, ClinVar strict cutoff"),
        ("2. −164 Reactome Subtrees", "Recursive ancestor & descendant excision"),
        ("3. Molecular-Only Clinical", "disease_edge_count = 0 for ClinVar & OT"),
        ("4. LORO Channel Stripping", "No-Reactome / No-Disease / PPI-Only audits"),
        ("5. External Zero-Overlap", "BioPlex 3.0 (AP-MS) & HuRI (Y2H) transfer"),
    ]
    for gi, (gt, gd) in enumerate(guards):
        gy = 0.244 - gi * 0.0165
        ax.text(0.034, gy, gt, ha="left", va="center", fontsize=5.1, fontweight="bold", color=INK, zorder=4)
        ax.text(0.145, gy, gd, ha="left", va="center", fontsize=4.8, color=SUB, zorder=4)

    arrow(ax, 0.165, 0.161, 0.165, 0.144, color=NAVY, lw=1.1, ms=7)

    # Card 1.3: MMseqs2 <30% Homology Clustering (visual cluster graphic!)
    rbox(ax, 0.025, 0.026, 0.280, 0.116, fc="white", ec="#60A5FA", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.034, 0.134, "Homology Isolation: MMseqs2 <30% Identity", ha="left", va="top", fontsize=6.3, fontweight="bold", color=INK, zorder=4)
    ax.text(0.034, 0.113, "14,750 non-redundant sequence clusters\nTrain: 14,206  |  Val: 2,108  |  Test: 4,345",
            ha="left", va="top", fontsize=5.1, color=SUB, zorder=4)
    # Visual cluster bubbles (3 colored sequence clusters cleanly separated!)
    cl_specs = [
        (0.080, 0.056, 0.028, "#DBEAFE", "#2563EB", "Train\n14.2k"),
        (0.162, 0.056, 0.021, "#FEF3C7", "#D97706", "Val\n2.1k"),
        (0.244, 0.056, 0.025, "#FEE2E2", CRIMSON,   "Test\n4.3k"),
    ]
    for cx, cy, cr, cfc, cec, clbl in cl_specs:
        ax.add_patch(Ellipse((cx, cy), cr*2.3, cr*1.55, fc=cfc, ec=cec, lw=1.0, ls="--", zorder=4))
        ax.text(cx, cy, clbl, ha="center", va="center", fontsize=4.9, fontweight="bold", color=INK, zorder=5)
    ax.text(0.121, 0.056, "<30%", ha="center", va="center", fontsize=4.8, fontweight="bold", color=CRIMSON, zorder=5)
    ax.text(0.203, 0.056, "<30%", ha="center", va="center", fontsize=4.8, fontweight="bold", color=CRIMSON, zorder=5)

    # ------------------------------------------------------------------
    # PILLAR 2 (CENTER, x: 0.326..0.688): Multi-Scale Biology, Clinical & Cross-Kingdom
    # ------------------------------------------------------------------
    rbox(ax, 0.326, 0.016, 0.362, 0.422, fc="#F5F3FF", ec="#C4B5FD", lw=1.0, rad=0.012, zorder=1)
    ax.text(0.507, 0.429, "Multi-Scale Biological, Clinical & Cross-Kingdom Evaluation", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#4C1D95", zorder=4)

    # Card 2.1: Five-Scale Human Biology (14 datasets + 49 ProteinGym DMS)
    rbox(ax, 0.336, 0.284, 0.342, 0.130, fc="white", ec="#A78BFA", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.345, 0.406, "14 Independent Human Benchmarks + 49 ProteinGym v1.3 DMS Assays", ha="left", va="top", fontsize=6.2, fontweight="bold", color=INK, zorder=4)
    # Two-regime split visual (Intrinsic vs Cellular)
    rbox(ax, 0.345, 0.294, 0.148, 0.092, fc="#EFF6FF", ec=NAVY, lw=0.75, rad=0.006, zorder=4)
    ax.text(0.419, 0.379, "Intrinsic Grammar (Δ ≈ 0)", ha="center", va="top", fontsize=5.4, fontweight="bold", color=NAVY, zorder=5)
    ax.text(0.419, 0.360, "• Meltome Tm (9,595)\n• GRAVY & Membrane\n• gnomAD syn_z neg. ctrl\n• ProteinGym (77,543 var.)",
            ha="center", va="top", fontsize=4.8, color=SUB, linespacing=1.35, zorder=5)
    rbox(ax, 0.502, 0.294, 0.168, 0.092, fc="#FEF2F2", ec=CRIMSON, lw=0.75, rad=0.006, zorder=4)
    ax.text(0.586, 0.379, "Cellular Context (+Δ⊥ Gains)", ha="center", va="top", fontsize=5.4, fontweight="bold", color=CRIMSON, zorder=5)
    ax.text(0.586, 0.360, "• HPA IF & OpenCell GFP  • GTEx 6-Organ\n• Primary-Cell Half-Life (19/20 wins)\n• LLPS Condensates (P-body 2.9×)\n• Zero-PPI Syn. Lethality (33.6k, 8/8)",
            ha="center", va="top", fontsize=4.7, color=INK, linespacing=1.35, zorder=5)

    # Card 2.2: Prospective 2022->2026 Clinical & External Interactomes + Real 3D Structures
    rbox(ax, 0.336, 0.152, 0.342, 0.122, fc="white", ec="#A78BFA", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.345, 0.266, "Prospective 2022 → 2026 Clinical & Unbiased Interactome Transfer", ha="left", va="top", fontsize=6.2, fontweight="bold", color=INK, zorder=4)
    # Timeline split graphic bars (Train 2022 vs Blind Test 2026)
    tracks = [
        ("ClinVar '26 (22.2k var.)", 0.60, "#2563EB", CRIMSON, "7/8 BB sig."),
        ("OpenTgt '26 (705k edges)", 0.58, "#0D9488", CRIMSON, "18/20 traits"),
        ("BioGRID/BioPlex/HuRI",    0.54, "#7C3AED", CRIMSON, "29/29 Top-25"),
    ]
    for ti, (tn, frac, c_tr, c_te, tres) in enumerate(tracks):
        ty = 0.236 - ti * 0.025
        ax.text(0.345, ty + 0.006, tn, ha="left", va="center", fontsize=4.8, fontweight="bold", color=INK, zorder=5)
        bx = 0.456; bw = 0.118
        ax.add_patch(patches.Rectangle((bx, ty), bw*frac, 0.013, fc=c_tr, alpha=0.82, ec="white", lw=0.4, zorder=4))
        ax.add_patch(patches.Rectangle((bx + bw*frac, ty), bw*(1-frac), 0.013, fc=c_te, alpha=0.88, ec="white", lw=0.4, zorder=4))
        if ti == 0:
            ax.text(bx + bw*frac*0.5, ty + 0.0065, "≤2022", ha="center", va="center", fontsize=4.3, fontweight="bold", color="white", zorder=6)
            ax.text(bx + bw*(frac + (1-frac)*0.5), ty + 0.0065, "2026", ha="center", va="center", fontsize=4.3, fontweight="bold", color="white", zorder=6)
        ax.text(bx + bw + 0.005, ty + 0.0065, tres, ha="left", va="center", fontsize=4.6, fontweight="bold", color=CRIMSON, zorder=5)
    # Real 3D clinical rescue thumbnail (GRIN2B & RNASEL)
    place_protein(ax, "GRIN2B", 0.646, 0.228, zoom=0.044, zorder=6)
    ax.text(0.646, 0.197, "GRIN2B +0.094", ha="center", fontsize=4.3, fontweight="bold", color=CRIMSON, zorder=6)
    place_protein(ax, "RNASEL", 0.646, 0.173, zoom=0.042, zorder=6)
    ax.text(0.646, 0.155, "RNASEL #1426→#6", ha="center", fontsize=4.2, fontweight="bold", color=TEAL, zorder=6)

    # Card 2.3: Cross-Kingdom 7 Species (4.2 Gyr) + Cross-Platform Microscopy
    rbox(ax, 0.336, 0.026, 0.342, 0.116, fc="white", ec="#A78BFA", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.345, 0.134, "Zero-Retrain Cross-Kingdom (7 Species, 4.2 Gyr) & Cross-Platform", ha="left", va="top", fontsize=6.2, fontweight="bold", color=INK, zorder=4)
    # Phylogenetic evolutionary bar across 7 species
    sp_tags = [("Human\n0 Ma", "#B91C1C"), ("Mouse\n90 Ma", "#EA580C"), ("Fly\n780 Ma", "#D97706"),
               ("Worm\n780 Ma", "#059669"), ("Yeast\n1.1 Ga", "#0D9488"), ("Plant\n1.5 Ga", "#1E3A5F"), ("E. coli\n4.2 Ga", "#6D28D9")]
    for si, (st, scol) in enumerate(sp_tags):
        sx = 0.345 + si * 0.0385
        rbox(ax, sx, 0.072, 0.035, 0.042, fc=scol, ec="none", alpha=0.88, rad=0.005, zorder=4)
        ax.text(sx + 0.0175, 0.093, st, ha="center", va="center", fontsize=4.4, fontweight="bold", color="white", zorder=5)
    ax.text(0.345, 0.056, "• Swap closed-form U₃₂ˢᵖ only (0 grad steps): 6/7 species sig., E. coli +31.3% MRR",
            ha="left", va="center", fontsize=4.8, fontweight="bold", color=INK, zorder=5)
    ax.text(0.345, 0.038, "• Cross-Platform HPA IF → OpenCell CRISPR-GFP: 6/6 organelles (+12–38% AUPRC)",
            ha="left", va="center", fontsize=4.8, color=SUB, zorder=5)
    place_protein(ax, "SP_Ecoli", 0.646, 0.083, zoom=0.056, zorder=6)
    ax.text(0.646, 0.033, "E. coli GroEL", ha="center", fontsize=4.4, fontweight="bold", color=PURPLE, zorder=6)

    # ------------------------------------------------------------------
    # PILLAR 3 (RIGHT, x: 0.699..0.985): Controlled Pairings & Competitive Landscape
    # ------------------------------------------------------------------
    rbox(ax, 0.699, 0.016, 0.286, 0.422, fc="#FFFBEB", ec="#FCD34D", lw=1.0, rad=0.012, zorder=1)
    ax.text(0.842, 0.429, "Controlled Pairings & Competitive Audit", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#92400E", zorder=4)

    # Card 3.1: Four Controlled Pairings (Pairs A-D)
    rbox(ax, 0.709, 0.214, 0.266, 0.200, fc="white", ec="#F59E0B", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.718, 0.405, "Four Controlled Experimental Pairings", ha="left", va="top", fontsize=6.3, fontweight="bold", color=INK, zorder=4)
    pairs = [
        ("Pair A", "#B91C1C", "9 Backbones (35M–3.0B, 5 Paradigms)", "ESM-2 150M/650M/3B, ProGen2, SaProt 35M/650M, ProtT5-XL"),
        ("Pair B", "#0F766E", "Pretrained KG vs Post-Hoc Grafting", "Matched 420M ProtBERT vs KeAP vs ProtBERT+ProtGraft"),
        ("Pair C", "#1D4ED8", "1D Sequence → 3D Fold → 3D+KG", "ClinVar '26 FPR=0.10: 736/2,060 (+35.7%) rescued"),
        ("Pair D", "#7C3AED", "Subspace Identity & Negative Controls", "k∈{0..128}, No-Orth, Random-32, Bottom-32, EqualNorm, Shuf-KG"),
    ]
    for pi, (plbl, pcol, ptit, psub) in enumerate(pairs):
        py = 0.365 - pi * 0.044
        rbox(ax, 0.718, py - 0.014, 0.044, 0.028, fc=pcol, ec="none", rad=0.005, zorder=4)
        ax.text(0.740, py, plbl, ha="center", va="center", fontsize=5.3, fontweight="bold", color="white", zorder=5)
        ax.text(0.768, py + 0.006, ptit, ha="left", va="center", fontsize=5.2, fontweight="bold", color=INK, zorder=5)
        ax.text(0.768, py - 0.008, psub, ha="left", va="center", fontsize=4.4, color=SUB, zorder=5)

    # Card 3.2: 16-Method Competitive Landscape & Pareto Advantage
    rbox(ax, 0.709, 0.026, 0.266, 0.178, fc="white", ec="#F59E0B", lw=0.85, rad=0.008, zorder=2)
    ax.text(0.718, 0.196, "16-Method Competitive Landscape (ESM-2 150M)", ha="left", va="top", fontsize=6.2, fontweight="bold", color=INK, zorder=4)
    fam_rows = [
        ("Weight Tuning",   "FullFT (149M) · LoRA (5.6M) · GraphPrefix", "CKA 0.34–0.98", "#FEE2E2", "#991B1B"),
        ("Hetero. GNNs",    "HGT (1.38M) · RGAT (0.86M)",                "Cold −24–35%",  "#E0E7FF", "#3730A3"),
        ("KGE + Fusion",    "Node2Vec · TransE · RotatE  (923k triples)","Tm R² −79..−87","#FEF3C7", "#92400E"),
        ("Multimodal Cond.","FiLM Modulation · Gated MLP Fusion",        "Cold −17–22%",  "#F3E8FF", "#6B21A8"),
        ("ProtGraft (Ours)","1.00M · 23 s · 0.49 GB · 0.03 s Hot-Swap",  "CKA₃₂ = 1.000", "#DCFCE7", "#065F46"),
    ]
    for fi, (fnm, fdesc, fstat, ffc, fcol) in enumerate(fam_rows):
        fy = 0.165 - fi * 0.030
        rbox(ax, 0.716, fy - 0.011, 0.252, 0.024, fc=ffc, ec=fcol if fi == 4 else "#CBD5E1",
             lw=1.05 if fi == 4 else 0.5, rad=0.005, zorder=4)
        ax.text(0.722, fy + 0.001, fnm, ha="left", va="center", fontsize=5.0, fontweight="bold", color=fcol, zorder=5)
        ax.text(0.790, fy + 0.001, fdesc, ha="left", va="center", fontsize=4.5, color=INK, zorder=5)
        ax.text(0.963, fy + 0.001, fstat, ha="right", va="center", fontsize=4.6, fontweight="bold", color=fcol, zorder=5)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig1_architecture_roadmap.{ext}", dpi=300)
    plt.close(fig)
    print(f"[OK] Saved {OUT / 'fig1_architecture_roadmap.png'}", flush=True)


if __name__ == "__main__":
    make_fig1()
