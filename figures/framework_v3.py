"""
framework_v3.py -- copy of framework_v2.py with the layer-dropout keep probability fixed to 0.5 (v7 default, --layer-dropout 0.5); v2:
layer fusion module (independent sigmoid gates, layer dropout, LayerNorm).
Outputs framework_v3.pdf / .svg (vector, editable) and framework_v3.png (preview).
    python figures/framework_v3.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "font.size": 7, "svg.fonttype": "none", "pdf.fonttype": 42})

# colours: one per modality, neutral grey for shared modules, white for losses
M1_FILL, M1_EDGE = "#D6E6F7", "#2F6DB3"
M2_FILL, M2_EDGE = "#FBE3CC", "#C9701F"
N_FILL, N_EDGE = "#ECECEC", "#555555"
L_FILL, L_EDGE = "#FFFFFF", "#222222"
LINE, GREY_TXT = "#333333", "#555555"
FS_BOX, FS_SMALL = 6.5, 6

fig, ax = plt.subplots(figsize=(7.2, 2.75))
ax.set_aspect("equal")
ax.axis("off")


BOX_TEXTS = []   # (text artist, box width, box height) -- fonts shrunk at the end if the text overflows


def box(x, y, w, h, text, fc=N_FILL, ec=N_EDGE, ls="-", fs=FS_BOX):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.8, ls=ls, zorder=3))
    BOX_TEXTS.append((ax.text(x, y, text, ha="center", va="center", fontsize=fs, zorder=4), w, h))


def line(pts, ls="-", arrow=True):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], ls=ls, color=LINE, lw=0.8, zorder=2)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    if arrow:
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6, ls=ls,
                                     color=LINE, lw=0.8, zorder=2, shrinkA=0, shrinkB=0))
    else:
        ax.plot([x0, x1], [y0, y1], ls=ls, color=LINE, lw=0.8, zorder=2)


N_LAYERS, SW, GAP, SH = 12, 0.13, 0.055, 1.0
STACK_W = N_LAYERS * SW + (N_LAYERS - 1) * GAP
TAPS = (2, 5, 8, 11)          # 0-based -> layers 3, 6, 9, 12


def vit(x0, y, fill, edge, taps=()):
    """ViT encoder drawn as 12 blocks; tapped blocks filled dark. Returns the block centres."""
    xs = []
    for i in range(N_LAYERS):
        x = x0 + i * (SW + GAP)
        ax.add_patch(Rectangle((x, y - SH / 2), SW, SH, fc=edge if i in taps else fill, ec=edge, lw=0.6, zorder=3))
        xs.append(x + SW / 2)
    return xs


Y1, Y2, YM = 4.3, 1.3, 2.8
MODS = ((Y1, M1_FILL, M1_EDGE, 1, +1), (Y2, M2_FILL, M2_EDGE, 2, -1))   # s=+1: top row, -1: bottom row

# ============================ (a) pretraining ============================
IN_W, ST0 = 0.7, 1.05                  # input box width, stack start
XE = ST0 + STACK_W                     # stack end
XB = XE + 0.3                          # branching point
HX, HW = XB + 0.75, 0.8                # heads g/h
LX, LW = HX + HW / 2 + 0.55 + 0.95, 1.9  # losses
A_RIGHT = LX + LW / 2
for y, fill, edge, m, s in MODS:
    box(0.42, y, IN_W, 0.5, f"$x^{{({m})}}$", fill, edge)
    line([(0.42 + IN_W / 2, y), (ST0, y)])
    vit(ST0, y, fill, edge)
    ax.text(ST0 + STACK_W / 2, y - s * 0.7, f"ViT encoder $E_{m}$", ha="center", va="center", fontsize=FS_BOX,
            color=edge)
    yg, yh = y + s * 0.45, y - s * 0.45                      # g outer, h inner (towards L3)
    line([(XE, y), (XB, y)], arrow=False)
    line([(XB, yg), (XB, yh)], arrow=False)
    line([(XB, yg), (HX - HW / 2, yg)])
    line([(XB, yh), (HX - HW / 2, yh)])
    box(HX, yg, HW, 0.46, f"$g_{m}$", fill, edge)
    box(HX, yh, HW, 0.46, f"$h_{m}$", fill, edge)
    box(LX, yg, LW, 0.46, f"$\\mathcal{{L}}_{m}$ (intra)", L_FILL, L_EDGE)
    line([(HX + HW / 2, yg), (LX - LW / 2, yg)])
    line([(HX + HW / 2, yh), (LX - LW / 2, YM + s * 0.12)])
box(LX, YM, LW, 0.46, "$\\mathcal{L}_3$ (cross)", L_FILL, L_EDGE)
A_MID = A_RIGHT / 2
ax.text(A_MID, 6.3, "(a) Self-supervised pretraining", ha="center", fontsize=8, weight="bold")
ax.text(A_MID, 5.85, "unlabelled data", ha="center", fontsize=FS_BOX, color=GREY_TXT)
ax.text(A_MID, -0.35, "$\\mathcal{L}_{pre} = \\mathcal{L}_1 + \\mathcal{L}_2 + \\mathcal{L}_3$", ha="center",
        fontsize=7.5)

# ============================ (b) fine-tuning ============================
X = A_RIGHT + 1.5                      # panel (b) origin
ax.add_patch(FancyArrowPatch((A_RIGHT + 0.25, 5.55), (X - 0.1, 5.55),
                             arrowstyle="simple,head_width=4,head_length=4", mutation_scale=1.5,
                             fc="#999999", ec="#999999", zorder=2))
ax.text((A_RIGHT + X) / 2, 5.8, "init.", ha="center", fontsize=FS_SMALL, color=GREY_TXT)

BX0 = X + 1.15                          # stack start
BXE = BX0 + STACK_W
BUS_X = BXE + 0.55                      # vertical bus to the fusion boxes / SSL box
FX, FW = BUS_X + 0.3 + 1.2, 2.4         # fusion boxes and SSL-heads box (same column)
SLX, SLW = FX + FW / 2 + 0.3 + 1.15, 2.3   # L1+L2+L3 box
CX = SLX + SLW / 2 + 0.45               # concatenation
CLX, CLW = CX + 0.2 + 0.3 + 0.85, 1.7   # classifier
CEX, CEW = CLX + CLW / 2 + 0.3 + 0.55, 1.1
B_RIGHT = CEX + CEW / 2

for y, fill, edge, m, s in MODS:
    box(X + 0.42, y + 0.33, 0.84, 0.58, f"$x_l^{{({m})}}$", fill, edge)
    box(X + 0.42, y - 0.33, 0.84, 0.58, f"$x_u^{{({m})}}$", fill, edge, ls="--")
    line([(X + 0.84, y + 0.32), (BX0, y + 0.12)])
    line([(X + 0.84, y - 0.32), (BX0, y - 0.12)], ls="--")
    xs = vit(BX0, y, fill, edge, TAPS)
    ax.text(BX0 + STACK_W / 2, y - s * 0.7, f"$E_{m}$", ha="center", va="center", fontsize=7, color=edge)
    # labelled path: CLS tokens of layers 3, 6, 9, 12 -> layer fusion
    yb, ya = y + s * 0.8, y + s * 0.45
    for i in TAPS:
        line([(xs[i], y + s * SH / 2), (xs[i], yb)], arrow=False)
    line([(xs[TAPS[0]], yb), (BUS_X + 0.3, yb)], arrow=False)
    line([(BUS_X + 0.3, yb), (BUS_X + 0.3, ya), (FX - FW / 2, ya)])
    ax.text(xs[TAPS[0]], yb + s * 0.17, "CLS of layers 3, 6, 9, 12", ha="left", va="center",
            fontsize=FS_SMALL, color=GREY_TXT)
    box(FX, ya, FW, 0.55, f"Layer fusion $F_{m}$", fill, edge)
    line([(FX + FW / 2, ya), (CX, ya), (CX, YM + s * 0.2)])
    # unlabelled path: last-layer CLS -> SSL heads
    line([(BXE, y), (BUS_X, y), (BUS_X, YM + s * 0.2), (FX - FW / 2, YM + s * 0.2)], ls="--")

box(FX, YM, FW, 0.95, "$g_1, h_1, g_2, h_2$\n(as in (a))", N_FILL, N_EDGE)
line([(FX + FW / 2, YM), (SLX - SLW / 2, YM)], ls="--")
box(SLX, YM, SLW, 0.5, "$\\mathcal{L}_1 + \\mathcal{L}_2 + \\mathcal{L}_3$", L_FILL, L_EDGE)
ax.add_patch(Circle((CX, YM), 0.2, fc="white", ec=LINE, lw=0.8, zorder=3))
ax.text(CX, YM, "$\\Vert$", ha="center", va="center", fontsize=7, zorder=4)
line([(CX + 0.2, YM), (CLX - CLW / 2, YM)])
box(CLX, YM, CLW, 0.8, "Linear\nclassifier", N_FILL, N_EDGE)
line([(CLX + CLW / 2, YM), (CEX - CEW / 2, YM)])
box(CEX, YM, CEW, 0.46, "$\\mathcal{L}_{CE}$", L_FILL, L_EDGE)
ax.text(CEX, YM + 0.8, "$y$", ha="center", va="center", fontsize=7)
line([(CEX, YM + 0.65), (CEX, YM + 0.23)])

B_MID = (X + B_RIGHT) / 2
ax.text(B_MID, 6.3, "(b) Semi-supervised fine-tuning", ha="center", fontsize=8, weight="bold")
ax.text(B_MID, 5.85, "labelled + unlabelled data", ha="center", fontsize=FS_BOX, color=GREY_TXT)
ax.text(B_MID, -0.35, "$\\mathcal{L} = \\lambda\\,(\\mathcal{L}_1 + \\mathcal{L}_2 + \\mathcal{L}_3) + "
        "\\mathcal{L}_{CE}$,   $\\lambda = 0.1$", ha="center", fontsize=7.5)

# legend (top right of panel b)
lx, ly = CLX - 0.4, 5.15
line([(lx, ly), (lx + 0.6, ly)], arrow=False)
ax.text(lx + 0.75, ly, "labelled (also at inference)", va="center", fontsize=FS_SMALL)
line([(lx, ly - 0.4), (lx + 0.6, ly - 0.4)], ls="--", arrow=False)
ax.text(lx + 0.75, ly - 0.4, "unlabelled (training only)", va="center", fontsize=FS_SMALL)


# ============================ (c) layer fusion module ============================
YC0 = -1.0
ax.plot([-0.1, B_RIGHT + 0.1], [YC0 + 0.15, YC0 + 0.15], color="#BBBBBB", lw=0.6, zorder=1)
ax.text(0.0, YC0 - 0.2, "(c) Layer fusion module $F_m$ (zoom on (b))", ha="left", fontsize=8, weight="bold")
rows = [YC0 - 0.75 - k * 0.6 for k in range(4)]
ymid = sum(rows) / 4
TX, MX, DX, SX, NX = 1.6, 3.3, 4.75, 6.4, 8.0
for k, (yr, l) in enumerate(zip(rows, (3, 6, 9, 12))):
    box(TX, yr, 1.2, 0.54, f"$c^{{({l})}}_m$", N_FILL, N_EDGE)
    line([(TX + 0.6, yr), (MX - 0.18, yr)])
    ax.add_patch(Circle((MX, yr), 0.18, fc="white", ec=LINE, lw=0.8, zorder=3))
    ax.text(MX, yr, "$\\times$", ha="center", va="center", fontsize=6.5, zorder=4)
    ax.text(MX + 0.25, yr + 0.27, f"$\\sigma(a_{k + 1})$", ha="left", va="center", fontsize=FS_SMALL,
            color=M1_EDGE)
    line([(MX + 0.18, yr), (DX - 0.35, yr)])
    box(DX, yr, 0.7, 0.42, f"$m_{k + 1}$", "white", N_EDGE, ls="--")
    line([(DX + 0.35, yr), (SX - 0.22, ymid + (yr - ymid) * 0.25)])
ax.add_patch(Circle((SX, ymid), 0.22, fc="white", ec=LINE, lw=0.8, zorder=3))
ax.text(SX, ymid, "$\\Sigma$", ha="center", va="center", fontsize=7, zorder=4)
line([(SX + 0.22, ymid), (NX - 0.875, ymid)])
box(NX, ymid, 1.75, 0.5, "LayerNorm", N_FILL, N_EDGE)
line([(NX + 0.875, ymid), (NX + 1.35, ymid)])
ax.text(NX + 1.45, ymid, "$f_m$", ha="left", va="center", fontsize=7.5)
ax.text(DX, rows[-1] - 0.36, "layer dropout\n(training only)", ha="center", va="top", fontsize=FS_SMALL,
        color=GREY_TXT)
# explanation
ex, ey = 10.6, YC0 - 0.75
notes = [
    "$w_i = \\sigma(a_i) \\in (0, 1)$: one learnable gate per layer ($a_i$ scalar), decided",
    "    independently -- no competition between layers (unlike softmax), so",
    "    complementary layers can all be fully used",
    "layer dropout: $m_i \\sim \\mathrm{Bernoulli}(0.5)$, at least one layer kept,",
    "    rescaled by $L\\,/\\,\\Sigma_i\\, m_i$; all layers used at inference",
    "$f_m = \\mathrm{LN}(\\Sigma_{i=1}^{4}\\, w_i\\, m_i\\, c_m^{(l_i)})$,   $l_i \\in \\{3, 6, 9, 12\\}$",
]
for k, t in enumerate(notes):
    cont = t.startswith("    ")
    ax.text(ex + (0.3 if cont else 0), ey - k * 0.42, ("" if cont else "• ") + t.strip(), ha="left",
            va="center", fontsize=FS_SMALL + 0.5)
YBOT = rows[-1] - 1.05

ax.set_xlim(-0.1, B_RIGHT + 0.1)
ax.set_ylim(YBOT, 6.55)
fig.set_size_inches(7.2, 7.2 * (6.55 - YBOT) / (B_RIGHT + 0.2))
fig.subplots_adjust(0, 0, 1, 1)

# fit: shrink any box label wider than 90% (or taller than 85%) of its box
renderer = fig.canvas.get_renderer()
inv = ax.transData.inverted()
for t, w, h in BOX_TEXTS:
    for _ in range(10):
        bb = t.get_window_extent(renderer)
        (x0, y0), (x1, y1) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        r = max((x1 - x0) / (0.9 * w), (y1 - y0) / (0.97 * h))
        if r <= 1:
            break
        t.set_fontsize(t.get_fontsize() / r)
for t, w, h in BOX_TEXTS: print(repr(t.get_text()), round(t.get_fontsize(), 2), w, h)

out = os.path.dirname(os.path.abspath(__file__))
for ext in ("pdf", "svg"):
    fig.savefig(os.path.join(out, f"framework_v3.{ext}"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(out, "framework_v3.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved", out, "width units", round(B_RIGHT, 2))
