"""
framework_v4.py -- overview figure of the v8 version of the method (SupCon + nearest class mean, 2026-11-30).
Panel (a) (self-supervised pretraining) copied from framework_v3.py; panel (b) = v8 semi-supervised fine-tuning
(final CLS tokens, joint embedding z = phi([c_1 || c_2]) and per-modality embeddings p_m = psi_m(c_m), supervised
contrastive losses on the labelled pairs, L1+L2+L3 on the unlabelled pairs); panel (c) = inference (nearest class
mean with the class prototypes stored with the model).
Outputs framework_v4.pdf / .svg (vector, editable) and framework_v4.png (preview).
    python figures/framework_v4.py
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

# ============================ (b) fine-tuning (v8) ============================
X = A_RIGHT + 1.5                      # panel (b) origin
ax.add_patch(FancyArrowPatch((A_RIGHT + 0.25, 5.55), (X - 0.1, 5.55),
                             arrowstyle="simple,head_width=4,head_length=4", mutation_scale=1.5,
                             fc="#999999", ec="#999999", zorder=2))
ax.text((A_RIGHT + X) / 2, 5.8, "init.", ha="center", fontsize=FS_SMALL, color=GREY_TXT)

BX0 = X + 1.15                          # stack start
BXE = BX0 + STACK_W
NX = BXE + 0.5                          # node of the final CLS token c_m
PX, PW = NX + 0.75 + 0.85, 1.7          # psi_m (per-modality rows) and phi (middle row)
LSX, LSW = PX + PW / 2 + 0.55 + 0.85, 1.7   # supervised contrastive losses
SSX, SSW = LSX + LSW / 2 + 0.45 + 1.05, 2.1  # self-supervised losses (unlabelled)
B_RIGHT = SSX + SSW / 2
RAIL = 0.78                             # offset of the unlabelled rails from the modality rows

for y, fill, edge, m, s in MODS:
    box(X + 0.42, y + 0.33, 0.84, 0.58, f"$x_l^{{({m})}}$", fill, edge)
    box(X + 0.42, y - 0.33, 0.84, 0.58, f"$x_u^{{({m})}}$", fill, edge, ls="--")
    line([(X + 0.84, y + 0.32), (BX0, y + 0.12)])
    line([(X + 0.84, y - 0.32), (BX0, y - 0.12)], ls="--")
    vit(BX0, y, fill, edge, taps=(N_LAYERS - 1,))
    ax.text(BX0 + STACK_W / 2, y - s * 0.7, f"$E_{m}$", ha="center", va="center", fontsize=7, color=edge)
    line([(BXE, y), (NX, y)], arrow=False)
    ax.add_patch(Circle((NX, y), 0.06, fc=LINE, ec=LINE, zorder=3))
    ax.text(NX + 0.08, y + s * 0.2, f"$c_{m}$", ha="left", va="center", fontsize=7)
    # labelled: per-modality embedding p_m and its SupCon loss
    line([(NX, y), (PX - PW / 2, y)])
    box(PX, y, PW, 0.5, f"$\\psi_{m}$ (linear)", fill, edge)
    line([(PX + PW / 2, y), (LSX - LSW / 2, y)])
    ax.text((PX + PW / 2 + LSX - LSW / 2) / 2, y + 0.15, f"$p_{m}$", ha="center", va="bottom", fontsize=7)
    box(LSX, y, LSW, 0.5, f"$\\mathcal{{L}}_{{SC}}^{{({m})}}$", L_FILL, L_EDGE)
    # labelled: towards the concatenation
    line([(NX, y), (NX, YM + s * 0.2)])
    # unlabelled: rail to the self-supervised losses
    yr = y + s * RAIL
    line([(NX, y), (NX - 0.25, y), (NX - 0.25, yr), (SSX, yr), (SSX, YM + s * 0.62)], ls="--")

ax.add_patch(Circle((NX, YM), 0.2, fc="white", ec=LINE, lw=0.8, zorder=3))
ax.text(NX, YM, "$\\Vert$", ha="center", va="center", fontsize=7, zorder=4)
line([(NX + 0.2, YM), (PX - PW / 2, YM)])
box(PX, YM, PW, 0.62, "$\\phi$ (MLP)", N_FILL, N_EDGE)
line([(PX + PW / 2, YM), (LSX - LSW / 2, YM)])
ax.text((PX + PW / 2 + LSX - LSW / 2) / 2, YM + 0.15, "$z$", ha="center", va="bottom", fontsize=7)
box(LSX, YM, LSW, 0.5, "$\\mathcal{L}_{SC}^{(z)}$", L_FILL, L_EDGE)
ax.text(LSX + 0.35, YM + 0.62, "$y$", ha="center", va="center", fontsize=7)
line([(LSX + 0.35, YM + 0.5), (LSX + 0.35, YM + 0.25)])
ax.text(LSX - 0.3, Y1 + 0.5, "supervised contrastive (labelled)", ha="center", va="center", fontsize=FS_SMALL,
        color=GREY_TXT)
box(SSX, YM, SSW, 1.24, "$\\mathcal{L}_1 + \\mathcal{L}_2 + \\mathcal{L}_3$\n(heads $g_m, h_m$\nas in (a))",
    L_FILL, L_EDGE)

B_MID = (X + B_RIGHT) / 2
ax.text(B_MID, 6.3, "(b) Semi-supervised fine-tuning", ha="center", fontsize=8, weight="bold")
ax.text(B_MID, 5.85, "labelled + unlabelled data", ha="center", fontsize=FS_BOX, color=GREY_TXT)
ax.text(B_MID, -0.35, "$\\mathcal{L} = \\mathcal{L}_{SC}^{(z)} + \\beta\\,(\\mathcal{L}_{SC}^{(1)} + "
        "\\mathcal{L}_{SC}^{(2)}) + \\lambda\\,(\\mathcal{L}_1 + \\mathcal{L}_2 + \\mathcal{L}_3)$,   "
        "$\\beta = 0.5$, $\\lambda = 0.1$", ha="center", fontsize=7.5)

# legend (left of panel b, under the subtitle)
lx, ly = SSX - 0.2, 5.55
line([(lx, ly), (lx + 0.6, ly)], arrow=False)
ax.text(lx + 0.75, ly, "labelled", va="center", fontsize=FS_SMALL)
line([(lx, ly - 0.32), (lx + 0.6, ly - 0.32)], ls="--", arrow=False)
ax.text(lx + 0.75, ly - 0.32, "unlabelled", va="center", fontsize=FS_SMALL)

# ============================ (c) inference ============================
YC0 = -1.0
ax.plot([-0.1, B_RIGHT + 0.1], [YC0 + 0.15, YC0 + 0.15], color="#BBBBBB", lw=0.6, zorder=1)
ax.text(0.0, YC0 - 0.2, "(c) Inference: nearest class mean", ha="left", fontsize=8, weight="bold")
YC1, YC2 = YC0 - 0.85, YC0 - 2.05
YCM = (YC1 + YC2) / 2
IX, EX, KX = 0.6, 2.0, 3.25
for yc, fill, edge, m in ((YC1, M1_FILL, M1_EDGE, 1), (YC2, M2_FILL, M2_EDGE, 2)):
    box(IX, yc, 0.8, 0.5, f"$x^{{({m})}}$", fill, edge)
    line([(IX + 0.4, yc), (EX - 0.5, yc)])
    box(EX, yc, 1.0, 0.5, f"$E_{m}$", fill, edge)
    line([(EX + 0.5, yc), (KX, yc), (KX, YCM + (0.2 if m == 1 else -0.2))])
    ax.text(EX + 0.62, yc + 0.17, f"$c_{m}$", ha="left", va="center", fontsize=7)
ax.add_patch(Circle((KX, YCM), 0.2, fc="white", ec=LINE, lw=0.8, zorder=3))
ax.text(KX, YCM, "$\\Vert$", ha="center", va="center", fontsize=7, zorder=4)
FX2 = KX + 0.2 + 0.45 + 0.65
line([(KX + 0.2, YCM), (FX2 - 0.65, YCM)])
box(FX2, YCM, 1.3, 0.55, "$\\phi$", N_FILL, N_EDGE)
CSX, CSW = FX2 + 0.65 + 0.7 + 1.35, 2.7
line([(FX2 + 0.65, YCM), (CSX - CSW / 2, YCM)])
ax.text((FX2 + 0.65 + CSX - CSW / 2) / 2, YCM + 0.12, "$z$", ha="center", va="bottom", fontsize=7)
box(CSX, YCM, CSW, 0.75, "$\\cos(z, \\mu_k)$\n$k = 1, \\ldots, K$", N_FILL, N_EDGE)
AX = CSX + CSW / 2 + 0.6 + 0.6
line([(CSX + CSW / 2, YCM), (AX - 0.6, YCM)])
box(AX, YCM, 1.2, 0.5, "argmax", N_FILL, N_EDGE)
line([(AX + 0.6, YCM), (AX + 1.05, YCM)])
ax.text(AX + 1.12, YCM, "$\\hat{y}$", ha="left", va="center", fontsize=7.5)
ex, ey = AX + 2.0, YC1 + 0.1
notes = [
    "$\\mu_k$: class prototypes, the normalized mean of the normalized $z$",
    "    of the labelled pairs of class $k$ (computed once at the end of the",
    "    training and stored with the model)",
    "no classifier is learnt: $\\phi$ is trained so that the pairs of the same",
    "    class are close in the embedding space",
    "only $E_1$, $E_2$ and $\\phi$ are used at inference",
]
for k, t in enumerate(notes):
    cont = t.startswith("    ")
    ax.text(ex + (0.3 if cont else 0), ey - k * 0.36, ("" if cont else "• ") + t.strip(), ha="left",
            va="center", fontsize=FS_SMALL + 0.5)
YBOT = YC2 - 0.55

ax.set_xlim(-0.1, B_RIGHT + 0.1)
ax.set_ylim(YBOT, 6.55)
fig.set_size_inches(7.2, 7.2 * (6.55 - YBOT) / (B_RIGHT + 0.2))
fig.subplots_adjust(0, 0, 1, 1)

# fit: shrink any box label wider than 90% (or taller than 97%) of its box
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

out = os.path.dirname(os.path.abspath(__file__))
for ext in ("pdf", "svg"):
    fig.savefig(os.path.join(out, f"framework_v4.{ext}"), bbox_inches="tight", pad_inches=0.02)
fig.savefig(os.path.join(out, "framework_v4.png"), dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved", out, "width units", round(B_RIGHT, 2))
