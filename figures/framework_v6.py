"""Overview figure of ProSeCCo, version 6 (2026-12-17, TMLR version): copy of framework_v5.py (left untouched) with
the psi_m heads no longer hatched (kept for single-modality inference, Sec. 4.6), neutral panel (c) subtitle (no mention of the missing modality, author),
and "labelled samples" instead of "labelled pairs" (final consistency check, agreed with the author).

Version 5 notes (framework_v4.py left untouched). Changes requested by the author:
  * aligned with the current manuscript (L_con^1, L_con^2, L_con^cr, L_pre reused in L_ft, m in {1,2});
  * no layer-by-layer drawing of the ViT encoders (one trapezoid per encoder);
  * style closer to the author's own figures (CroCoMAE, papers/own/2611.14124v1.pdf): real input images, trapezoid
    encoders with "shared weights" links, CLS tokens drawn as small tokens, loss tags in grey boxes, legend box.
Sample images: SUN RGB-D (RGB + depth), indices below, shown only for illustration (percentile stretch).
Output: figures/framework_v6.{pdf,png}. Run: ~/anaconda3/envs/pytorch4/bin/python figures/framework_v6.py
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "framework_v6")
IDX_PRE, IDX_LAB, IDX_UNL, IDX_TEST = 1781, 1710, 1334, 86

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "cm", "font.size": 11})

# palette (modality 1 / modality 2 / joint embedding), as in the author's CroCoMAE figure: purple, orange, green
C1, C1L = "#8E6CC0", "#E6DCF4"
C2, C2L = "#E08A3C", "#FBE3CC"
CZ, CZL = "#5FA052", "#DCEFD6"
GREY, GREYL, INK = "#6B6B6B", "#EDEDED", "#262626"
PANEL = "#F7F7F7"
FREE_SCALE = 1.3   # text and symbols outside the blocks enlarged (author 2026-12-14)


# ---------------------------------------------------------------------------------------------------------- images
def load_images():
    R = np.load(os.path.join(ROOT, "SUNRGBD_STD", "RGB_data_normalized.npy"), mmap_mode="r")
    D = np.load(os.path.join(ROOT, "SUNRGBD_STD", "DEPTH_data_normalized.npy"), mmap_mode="r")

    def stretch(a):
        a = np.asarray(a, dtype=np.float32).transpose(1, 2, 0)
        lo, hi = np.percentile(a, [1, 99])
        return np.clip((a - lo) / (hi - lo), 0, 1).squeeze()
    return {i: (stretch(R[i]), stretch(D[i])) for i in (IDX_PRE, IDX_LAB, IDX_UNL, IDX_TEST)}


def crop_resize(a, box, flip=False):
    """illustrative augmentation: crop (fractions x0, y0, x1, y1), resize back, optional horizontal flip"""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    c = (a[y0:y1, x0:x1] * 255).astype(np.uint8)
    c = np.asarray(Image.fromarray(c).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
    return c[:, ::-1] if flip else c


def jitter(a, gain, bias):
    return np.clip(a * gain + bias, 0, 1)


# ------------------------------------------------------------------------------------------------------- primitives
def image(ax, arr, x, y, s, edge, dashed=False, gray=False, z=3):
    ax.imshow(arr, extent=(x, x + s, y, y + s), cmap="gray" if gray else None, zorder=z, interpolation="bilinear")
    ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=edge, lw=1.6, ls=(0, (3, 2)) if dashed else "-", zorder=z + 0.1))


def encoder(ax, x, y, w, h, color, label, alpha=1.0):
    """trapezoid narrowing towards the output, centred vertically on y"""
    pts = [(x, y - h / 2), (x + w, y - 0.28 * h), (x + w, y + 0.28 * h), (x, y + h / 2)]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", alpha=alpha, zorder=3))
    ax.text(x + 0.45 * w, y, label, color="white", ha="center", va="center", fontsize=14, zorder=4)


def token(ax, x, y, color, w=0.26, h=0.62, z=4):
    """a CLS token: small rounded bar with a darker side, as the tokens of the CroCoMAE figure"""
    d = 0.07
    ax.add_patch(Polygon([(x + w, y), (x + w + d, y + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True,
                         fc=shade(color, 0.7), ec="none", zorder=z))
    ax.add_patch(Polygon([(x, y + h), (x + d, y + h + d), (x + w + d, y + h + d), (x + w, y + h)], closed=True,
                         fc=shade(color, 0.85), ec="none", zorder=z))
    ax.add_patch(Rectangle((x, y), w, h, fc=color, ec="none", zorder=z))


def shade(c, f):
    c = matplotlib.colors.to_rgb(c)
    return tuple(v * f for v in c)


def box(ax, x, y, w, h, text, fc, ec, fs=12, tc=INK, hatch=None, z=4, round_=0.12):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                fc=fc, ec=ec, lw=1.3, hatch=hatch, zorder=z))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, zorder=z + 1)


def head(ax, x, y, text, color, light, train_only=True, w=0.72, h=0.56):
    """heads only used by the training objectives are hatched (discarded at inference)"""
    box(ax, x, y, w, h, "", light, color)
    if train_only:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc="none", ec=shade(color, 1.0), lw=0, hatch="////", alpha=0.35, zorder=4.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=13, color=INK, zorder=5)


def loss(ax, x, y, text, w=1.25, h=0.62, fs=13):
    box(ax, x, y, w, h, text, "#E4E4E4", "#9A9A9A", fs=fs, round_=0.08)


def arrow(ax, p, q, color=INK, dashed=False, lw=1.3, rad=0.0, head_=True, z=2):
    st = "-|>" if head_ else "-"
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=st, mutation_scale=11, color=color, lw=lw,
                                 ls=(0, (4, 2.5)) if dashed else "-", shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z))


def poly(ax, pts, color=INK, dashed=False, lw=1.3, head_=True, z=2):
    """polyline with an arrow head on the last segment"""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=(0, (4, 2.5)) if dashed else "-",
                solid_capstyle="butt", zorder=z)
    arrow(ax, pts[-2], pts[-1], color, dashed, lw, head_=head_, z=z)


def concat(ax, x, y, r=0.26):
    ax.add_patch(Circle((x, y), r, fc="white", ec=INK, lw=1.3, zorder=4))
    ax.text(x, y - 0.01, r"$\Vert$", ha="center", va="center", fontsize=13, zorder=5)


def panel(ax, x0, y0, x1, y1, title, subtitle):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.35",
                                fc=PANEL, ec="#D0D0D0", lw=1.0, zorder=0))
    ax.text(x0 + 0.3, y1 - 0.42, title, fontsize=14, fontweight="bold", style="italic", ha="left", va="center")
    ax.text(x0 + 0.3, y1 - 0.92, subtitle, fontsize=11 * FREE_SCALE, color=GREY, ha="left", va="center")


def tag(ax, x, y, text, color=INK, fs=12, ha="center", style="normal", weight="normal", inbox=False):
    ax.text(x, y, text, fontsize=fs if inbox else fs * FREE_SCALE, color=color, ha=ha, va="center", style=style, fontweight=weight, zorder=6)


# ----------------------------------------------------------------------------------------------------------- figure
def main():
    imgs = load_images()
    fig = plt.figure(figsize=(16, 8.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 17.2)
    ax.set_aspect("equal")
    ax.axis("off")

    # ===================================================================== (a) pretraining  (x 0.2 .. 13.6)
    panel(ax, 0.2, 6.3, 13.6, 17.0, "(a) Cross-modal self-supervised pretraining",
          "")   # subtitle removed (author 2026-12-14: confusing); all flows of (a) dashed = data used without labels, as in (b) (author 2026-12-14)
    rgb, dep = imgs[IDX_PRE]
    rows = {1: (13.85, 12.15), 2: (9.65, 7.95)}           # y of view a / view b for each modality
    views = {1: (crop_resize(rgb, (0.05, 0.1, 0.85, 0.9)), jitter(crop_resize(rgb, (0.2, 0.0, 1.0, 0.8), True), 1.15, -0.08)),
             2: (crop_resize(dep, (0.05, 0.1, 0.85, 0.9)), crop_resize(dep, (0.2, 0.0, 1.0, 0.8), True))}
    for m, (ya, yb) in rows.items():
        col, light = (C1, C1L) if m == 1 else (C2, C2L)
        orig = rgb if m == 1 else dep
        ym = (ya + yb) / 2
        image(ax, orig, 0.55, ym - 0.8, 1.6, col, gray=(m == 2), dashed=True)
        tag(ax, 1.35, ym - 1.05 if m == 1 else ym + 1.05, f"$x_{m}$", fs=13)
        for k, (yv, v, nm) in enumerate(((ya, views[m][0], "a"), (yb, views[m][1], "b"))):
            poly(ax, [(2.15, ym), (2.45, ym), (2.45, yv), (2.75, yv)], color=GREY, dashed=True)
            image(ax, v, 2.75, yv - 0.55, 1.1, col, gray=(m == 2), dashed=True)
            arrow(ax, (3.85, yv), (4.25, yv), dashed=True)
            encoder(ax, 4.25, yv, 1.45, 1.25, col, f"$E_{m}$")
            arrow(ax, (5.7, yv), (6.05, yv), dashed=True)
            token(ax, 6.08, yv - 0.31, col)
            tag(ax, 6.6, yv + 0.55, f"$c_{m}^{{{nm}}}$", fs=12)
        # shared weights between the two views
        ax.plot([4.9, 4.9], [ya - 0.63, yb + 0.63], color=GREY, lw=1.1, zorder=2)   # solid thin grey: flows in (a) are dashed (no labels)
        tag(ax, 5.0, ym, "shared\nweights", color=GREY, fs=7.5, ha="left", style="italic")
        tag(ax, 0.55, ya + 0.95 if m == 1 else yb - 0.95, "modality 1" if m == 1 else "modality 2", color=col, fs=11,
            ha="left", style="italic", weight="bold")
        # within-modality head g_m and loss, cross-modal head h_m
        yg = ya + 0.0 if m == 1 else yb - 0.0
        yh = yb if m == 1 else ya
        xg, xh = 8.1, 8.1
        for yv in (ya, yb):
            poly(ax, [(6.45, yv), (7.0, yv), (7.0, yg if True else yv), (xg - 0.36, yg)], color=INK, dashed=True)
        head(ax, xg, yg, f"$g_{m}$", col, light)
        arrow(ax, (xg + 0.36, yg), (9.4, yg), dashed=True)
        loss(ax, 10.05, yg, f"$\\mathcal{{L}}_{{con}}^{{{m}}}$")
        poly(ax, [(7.0, yh), (xh - 0.36, yh)], color=INK, dashed=True)
        ax.plot([7.0, 7.0], [min(ya, yb), max(ya, yb)], color=INK, lw=1.3, ls=(0, (4, 2.5)), zorder=2)
        head(ax, xh, yh, f"$h_{m}$", col, light)
        for yv in (ya, yb):
            ax.plot(7.0, yv, "o", ms=4.5, color=INK, zorder=3)
    # cross-modal loss between h_1 and h_2
    ycr = (rows[1][1] + rows[2][0]) / 2
    poly(ax, [(8.46, rows[1][1]), (10.05, rows[1][1]), (10.05, ycr + 0.31)], color=INK, dashed=True)
    poly(ax, [(8.46, rows[2][0]), (10.05, rows[2][0]), (10.05, ycr - 0.31)], color=INK, dashed=True)
    loss(ax, 10.05, ycr, r"$\mathcal{L}_{con}^{cr}$")
    tag(ax, 10.85, ycr, "pairs $(c_1^{a}, c_2^{a})$,\n$(c_1^{b}, c_2^{b})$ are\npositives", color=GREY, fs=9,
        ha="left", style="italic")
    tag(ax, 6.9, 6.85, r"$\mathcal{L}_{pre} = \mathcal{L}_{con}^{1} + \mathcal{L}_{con}^{2} + \mathcal{L}_{con}^{cr}$",
        fs=14)

    # init arrow
    arrow(ax, (13.75, 11.0), (14.45, 11.0), color=GREY, lw=2.2)
    tag(ax, 14.1, 11.45, "init.", color=GREY, fs=10, style="italic")

    # ===================================================================== (b) fine-tuning (x 14.6 .. 31.8)
    panel(ax, 14.6, 6.3, 31.8, 17.0, "(b) Semi-supervised fine-tuning",
          "")   # subtitle removed (author 2026-12-14)
    lr, ld = imgs[IDX_LAB]
    ur, ud = imgs[IDX_UNL]
    Y1, Y2 = 13.3, 8.7
    for m, y, lab, unl in ((1, Y1, lr, ur), (2, Y2, ld, ud)):
        col, light = (C1, C1L) if m == 1 else (C2, C2L)
        image(ax, unl, 15.7, y - 0.5, 1.3, col, dashed=True, gray=(m == 2), z=2)
        image(ax, lab, 15.35, y - 0.85, 1.3, col, gray=(m == 2), z=3)
        tag(ax, 15.22, y - 0.2, f"$x_{m}$", fs=13, ha="right")
        arrow(ax, (17.05, y + 0.1), (17.55, y + 0.1))
        arrow(ax, (17.05, y - 0.35), (17.55, y - 0.35), dashed=True)
        encoder(ax, 17.55, y, 1.6, 1.4, col, f"$E_{m}$")
        arrow(ax, (19.15, y), (19.6, y))
        token(ax, 19.63, y - 0.31, col)
        tag(ax, 20.05, y + (0.62 if m == 1 else -0.62), f"$c_{m}$", fs=13)
    # class label chip of the labelled pair
    # removed (author 2026-12-14): box(ax, 16.0, 11.0, 1.1, 0.5, "label $y$", "white", INK, fs=10.5)
    # removed (author 2026-12-14): ax.plot([16.0, 16.0], [11.25, 12.45], color=INK, lw=1.0, ls=":", zorder=2)
    # removed (author 2026-12-14): ax.plot([16.0, 16.0], [10.75, 9.95], color=INK, lw=1.0, ls=":", zorder=2)
    # psi heads and modality-specific SupCon
    xs = 21.3
    for m, y in ((1, Y1), (2, Y2)):
        col, light = (C1, C1L) if m == 1 else (C2, C2L)
        arrow(ax, (20.0, y), (xs - 0.42, y))
        head(ax, xs, y, rf"$\psi_{m}$", col, light, train_only=False, w=0.84)
        arrow(ax, (xs + 0.42, y), (22.35, y))
        token(ax, 22.38, y - 0.31, light, w=0.24)
        ax.add_patch(Rectangle((22.38, y - 0.31), 0.24, 0.62, fill=False, ec=col, lw=1.0, zorder=5))
        tag(ax, 22.5, y + (0.62 if m == 1 else -0.62), f"$p_{m}$", fs=13)
        arrow(ax, (22.75, y), (24.65, y))
        loss(ax, 25.35, y, f"$\\mathcal{{L}}_{{SC}}^{{({m})}}$", w=1.4)
    # fusion
    yc = (Y1 + Y2) / 2
    xc = 20.6
    poly(ax, [(19.95, Y1 - 0.31), (19.95, Y1 - 0.75), (xc, Y1 - 0.75), (xc, yc + 0.26)])
    poly(ax, [(19.95, Y2 + 0.31), (19.95, Y2 + 0.75), (xc, Y2 + 0.75), (xc, yc - 0.26)])
    concat(ax, xc, yc)
    arrow(ax, (xc + 0.26, yc), (21.65, yc))
    box(ax, 22.15, yc, 1.0, 0.7, r"$\phi$", CZL, CZ, fs=14)
    tag(ax, 22.15, yc - 0.62, "fusion MLP", color=GREY, fs=9, style="italic")
    arrow(ax, (22.65, yc), (23.05, yc))
    token(ax, 23.08, yc - 0.31, CZ)
    tag(ax, 23.2, yc + 0.62, "$z$", fs=13)
    arrow(ax, (23.45, yc), (24.65, yc))
    loss(ax, 25.35, yc, r"$\mathcal{L}_{SC}^{(z)}$", w=1.4)
    # (supervised contrastive sketch removed in draft 2: panel too crowded, the embedding space is shown in (c))
    cx, cy, r = 27.6, yc, 0.95
    if False:
      ax.add_patch(Circle((cx, cy), r))
    # unlabelled pairs: self-supervised losses of (a)
    xu = 29.4
    poly(ax, [(19.4, Y1 + 0.5), (19.4, Y1 + 1.55), (xu, Y1 + 1.55), (xu, yc + 1.0)], dashed=True)
    poly(ax, [(19.4, Y2 - 0.5), (19.4, Y2 - 1.3), (xu, Y2 - 1.3), (xu, yc - 1.0)], dashed=True)
    box(ax, xu, yc, 2.6, 1.95, "", "#E4E4E4", "#9A9A9A", round_=0.08)
    tag(ax, xu, yc + 0.45, r"$\mathcal{L}_{pre}$", fs=15, inbox=True)
    tag(ax, xu, yc - 0.35, "self-supervised\nlosses of (a)", color=GREY, fs=9.5, style="italic", inbox=True)
    tag(ax, 23.2, 6.78, r"$\mathcal{L}_{ft} = \mathcal{L}_{SC}^{(z)} + \beta\,(\mathcal{L}_{SC}^{(1)} + "
        r"\mathcal{L}_{SC}^{(2)}) + \lambda\,\mathcal{L}_{pre}$", fs=14)

    # ===================================================================== (c) inference (x 0.2 .. 22.6)
    panel(ax, 0.2, 0.2, 22.6, 6.0, "(c) Inference: nearest class mean",
          r"$E_1$, $E_2$, $\phi$ and the class prototypes $\mu_k$ are used")
    tr, td = imgs[IDX_TEST]
    T1, T2 = 3.95, 1.75
    for m, y, im in ((1, T1, tr), (2, T2, td)):
        col = C1 if m == 1 else C2
        image(ax, im, 1.0, y - 0.6, 1.2, col, gray=(m == 2))
        tag(ax, 0.7, y, f"$x_{m}$", fs=13)
        arrow(ax, (2.2, y), (2.6, y))
        encoder(ax, 2.6, y, 1.3, 1.05, col, f"$E_{m}$")
        arrow(ax, (3.9, y), (4.25, y))
        token(ax, 4.28, y - 0.27, col, h=0.54)
        tag(ax, 4.75, y + 0.5, f"$c_{m}$", fs=12)
    tcy = (T1 + T2) / 2
    poly(ax, [(4.6, T1), (5.3, T1), (5.3, tcy + 0.26)])
    poly(ax, [(4.6, T2), (5.3, T2), (5.3, tcy - 0.26)])
    concat(ax, 5.3, tcy)
    arrow(ax, (5.56, tcy), (6.15, tcy))
    box(ax, 6.65, tcy, 1.0, 0.7, r"$\phi$", CZL, CZ, fs=14)
    tag(ax, 6.65, tcy - 0.62, "fusion MLP", color=GREY, fs=9, style="italic")   # as in (b) (author 2026-12-14)
    arrow(ax, (7.15, tcy), (7.55, tcy))
    token(ax, 7.58, tcy - 0.31, CZ)
    tag(ax, 7.7, tcy + 0.62, "$z$", fs=13)
    # prototype bank (option B chosen by the author 2026-12-14; replaces the embedding-space sketch)
    arrow(ax, (7.95, tcy), (8.95, tcy))
    bx0, bx1, by0, by1 = 9.05, 12.75, tcy - 1.2, tcy + 1.35
    ax.add_patch(FancyBboxPatch((bx0, by0), bx1 - bx0, by1 - by0, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="white", ec=INK, lw=1.2, zorder=3))
    tag(ax, (bx0 + bx1) / 2, by1 - 0.32, "class prototypes", color=GREY, fs=9.5, style="italic", inbox=True)
    for j, lab in enumerate([r"$\mu_1$", r"$\mu_2$", r"$\mu_3$", None, r"$\mu_K$"]):
        x = bx0 + 0.45 + j * 0.62
        if lab is None:
            tag(ax, x + 0.13, tcy - 0.1, r"$\cdots$", fs=13, inbox=True)
            continue
        token(ax, x, tcy - 0.55, CZ, w=0.26, h=0.9)
        tag(ax, x + 0.15, by0 + 0.3, lab, fs=12, inbox=True)
    arrow(ax, (bx1, tcy), (13.85, tcy))
    tag(ax, 13.3, tcy + 0.3, "cos", color=GREY, fs=10, style="italic")
    sims = [0.25, 0.85, 0.40, None, 0.30]
    for j, s in enumerate(sims):
        x = 14.0 + j * 0.42
        if s is None:
            tag(ax, x + 0.15, tcy - 0.6, r"$\cdots$", fs=11)
            continue
        ax.add_patch(Rectangle((x, tcy - 0.9), 0.3, 1.9 * s, fc=CZ if j == 1 else "#CFCFCF", ec="none", zorder=3))
    ax.plot([13.92, 16.15], [tcy - 0.9, tcy - 0.9], color=GREY, lw=0.9, zorder=3)
    tag(ax, 15.05, tcy - 1.3, "similarity scores", color=GREY, fs=9, style="italic")
    arrow(ax, (16.3, tcy), (16.85, tcy))
    box(ax, 19.4, tcy, 4.9, 0.95, r"$\hat{y} = \arg\max_k \; \cos(z, \mu_k)$", "white", INK, fs=14)
    tag(ax, (bx0 + bx1) / 2, 0.85, r"$\mu_k$: normalized mean of the joint embeddings" "\n"
        r"of the labelled samples of class $k$", color=GREY, fs=9.5, style="italic")

    # ===================================================================== legend (x 22.9 .. 31.8)
    panel(ax, 22.9, 0.2, 31.8, 6.0, "", "")
    lx, ly = 23.35, 5.25
    tag(ax, lx, ly, "Legend", fs=12, ha="left", weight="bold", style="italic")
    items = [
        ("tok", C1, "CLS token $c_1$"), ("tok", C2, "CLS token $c_2$"), ("tok", CZ, "joint embedding $z$"),
        ("head", C1, "training-only head"), ("solid", None, "data used with labels"),
        ("dashed", None, "data used without labels"),
    ]
    for j, (kind, cc, text) in enumerate(items):
        col_x = lx                                  # single column (larger text, 2026-12-14)
        yy = ly - 0.8 - 0.76 * j
        if kind == "tok":
            token(ax, col_x + 0.15, yy - 0.25, cc, w=0.22, h=0.5)
        elif kind == "head":
            head(ax, col_x + 0.12, yy, "", C1, C1L, w=0.36, h=0.42)   # both modalities (author 2026-12-14)
            head(ax, col_x + 0.56, yy, "", C2, C2L, w=0.36, h=0.42)
        elif kind in ("solid", "dashed"):
            arrow(ax, (col_x, yy), (col_x + 0.65, yy), dashed=(kind == "dashed"))
        elif kind == "star":
            ax.plot(col_x + 0.3, yy, "*", ms=14, color=cc, zorder=6)
        tag(ax, col_x + 0.9, yy, text, fs=10, ha="left")

    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=150 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    print("written", OUT + ".pdf/.png")


if __name__ == "__main__":
    main()
