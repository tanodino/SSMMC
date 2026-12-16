"""make_tables_v8.py -- copy of make_tables.py for the v8 version of our method (SupCon + nearest class mean,
OURS_V8_SUPCON; 2026-11-30). Differences: our row = OURS_V8_SUPCON, read from results/preds_local_v8; a result of OURS
is printed ONLY when all 5 splits are available (author's request); ablation rows = the v8 plan; the missing-modality
table is replaced by the multi-modality benefit table (mono-modal counterparts V8_MONO_<MOD>); "--" until trained.

make_tables.py -- LaTeX tables of the paper, built ONLY from the exported per-split results
(per_split.csv written by export_predictions.py), so the numbers in the paper are exactly the experiment outputs.

    python paper/make_tables_v8.py         # from the repository root -> paper/tables/*.tex

Sources (a later source overrides an earlier one for the same dataset/method/budget/split):
  * the most recent Jean Zay download   results/jz_download_*/results/preds_jz_full/per_split.csv  (competitors)
  * the most recent Jean Zay v8 export  results/jz_download_*/results/preds_jz_v8/per_split.csv    (ours on Jean Zay)
  * results/preds_local_ours/per_split.csv                                                        (ours)
  * results/preds_local_a1/per_split.csv, results/preds_local_abl/per_split.csv                   (ablations)
Metric: weighted F1 x 100, mean +- std (population std, as summarize_per_split.py) over the available splits.
Only results with all 5 splits compete for bold (best) / underline (second best); a result with fewer splits is
printed with its number of splits as a superscript.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "tables")
N_SPLITS = 5
DATASETS = [("SUNRGBD_STD", "SUN RGB-D"), ("EUROSAT_STD", "EuroSAT-MS-SAR"), ("TRISTAR_STD", "TRISTAR")]
BUDGETS = [5, 25, 50]
OURS = "OURS_V8_SUPCON"
ALPHA = 0.05
WILCOXON_PER_DS = []          # filled by main_table: [row index, dataset, wins, n, raw p, Holm-adjusted p]
WILCOXON_REPORT = []          # filled by main_table: (method, raw p, Holm-adjusted p), printed at the end

# main table: (group, folder, display name); edit names / rows here
MAIN_ROWS = [
    ("Supervised", "SF", "SF (scratch)"),
    ("Supervised", "FC", "FC (scratch)"),
    ("Supervised", "SF_MAE", "SF (MAE init)"),
    ("Supervised", "FC_MAE", "FC (MAE init)"),
    ("Semi-supervised", "FIXMATCH_WRN_SF", "FixMatch"),
    ("Semi-supervised", "SEMIVIT_FC", "Semi-ViT"),
    ("Semi-supervised", "SEMISST_FC", "Semi-SST"),
    ("Semi-supervised", "TCGM", "TCGM"),
    # ("Semi-supervised", "TCGM_V2", "TCGM (MAE init)"),   # removed 2026-12-11 (author): each competitor in the setting
    #   of its original paper; TCGM = from scratch (TCGM_V2 runs kept, not reported)
    ("Semi-supervised", "KDMvC_V3", "KDMvC"),
    ("Semi-supervised", "MSC_V5", "MSC"),
    ("Ours", "OURS_V8_SUPCON", "\\method"),   # author 2026-12-16: \method instead of Ours
]
# initialization of each method's encoders, shown as a small symbol next to its name in the main table (author's choice
# 2026-12-09, option 1): o = random (from scratch), * (bullet) = MAE encoders pretrained per modality on the unlabelled
# training images; no symbol for our method (author 2026-12-09: the cross-modal pretraining is part of the proposed
# approach, its main contribution)
INIT_SYMBOL = {"scratch": "$^{\\circ}$", "mae": "$^{\\bullet}$", "ours": ""}
MAIN_INIT = {"SF": "scratch", "FC": "scratch", "SF_MAE": "mae", "FC_MAE": "mae", "FIXMATCH_WRN_SF": "scratch",
             "SEMIVIT_FC": "mae", "SEMISST_FC": "mae", "TCGM": "scratch", "TCGM_V2": "mae", "KDMvC_V3": "mae",
             "MSC_V5": "mae", "OURS_V8_SUPCON": "ours"}
# ablation table (5 labels per class): (folder, display name)
ABL_BUDGET = 5
# v8 plan (2026-11-30, folders to be agreed / trained; "--" until all 5 splits exist)
ABL_ROWS = [
    ("OURS_V8_SUPCON", "\\method"),   # author 2026-12-16
    ("V8_ABL_NO_PRETRAIN", "w/o pretraining (random init)"),
    ("V8_ABL_NO_CROSS", "w/o cross-modal loss $\\mathcal{L}_{con}^{cr}$ (both stages)"),   # L_3 renamed by the author 2026-12-12 (TMLR)
    ("V8_ABL_NO_FT_SSL", "w/o self-supervised loss in fine-tuning"),   # removed then restored 2026-12-11 (author)
    ("V8_ABL_NO_MOD_SUPCON", "w/o per-modality SupCon ($\\beta=0$)"),
    ("V8_ABL_CE_LINEAR_AUG", "linear classifier with CE (w/o SupCon and prototypes)"),   # 2026-12-16 (author, option a): linear classifier on z + CE, no SupCon / psi_m, labelled samples in 2 augmented views as ProSeCCo (V8_ABL_CE_LINEAR = no augmentation: run, not shown)
]   # 4 variants agreed with the author 2026-11-30 + the CE variant (2026-12-15)


# TRISTAR pretraining mix-up (found 2026-12-05): on Jean Zay, TRISTAR_STD/PRETRAIN_V2/checkpoint_latest.pth was the
# no_cross (L1 + L2) checkpoint from 2026-11-30 16:57 to 2026-12-05 11:11 (upload mix-up, md5 FAILED, no_cross = True).
# Results trained from it are invalid and are ignored when read from the Jean Zay v8 exports made before the fix; the
# reruns (jz_fix_tristar.sh + jz_resubmit_after_fix.sh) will come with the next export.
INVALID_KEYS = {("TRISTAR_STD", "OURS_V8_SUPCON", 25), ("TRISTAR_STD", "OURS_V8_SUPCON", 50),
                ("TRISTAR_STD", "V8_ABL_NO_FT_SSL", 5), ("TRISTAR_STD", "V8_ABL_NO_MOD_SUPCON", 5)}
INVALID_SOURCES = ("jz_download_v8_2026-12-02", "jz_download_v8_2026-12-03", "jz_download_v8_2026-12-04")
# TRISTAR lambda = 0 / beta = 0 are rerun on the WORKSTATION only (Jean Zay jobs cancelled, step 75); the Jean Zay export
# keeps the old (invalid) rows in its per_split.csv when the checkpoint is missing, so these keys are ignored in EVERY
# Jean Zay v8 export (found 2026-12-08 in jz_download_v8_2026-12-08).
# single diverged runs excluded until their rerun is exported (2026-12-11: TCGM SimCLR init EuroSAT split 2, L_TC -> inf / NaN,
# F1 1.57; checkpoint moved to EUROSAT_STD/TCGM_SIMCLRINIT_diverged/, rerun job 1691832)
INVALID_RUNS = set()   # TCGM_SIMCLRINIT EUROSAT 5 split 2: diverged run replaced by its rerun (F1 89.3), filter removed 2026-12-11
INVALID_KEYS_ANY_JZ = {("TRISTAR_STD", "V8_ABL_NO_FT_SSL", 5), ("TRISTAR_STD", "V8_ABL_NO_MOD_SUPCON", 5)}


def load_results():
    jz = sorted(glob.glob(os.path.join(ROOT, "results", "jz_download_*", "results", "preds_jz_full", "per_split.csv")))
    # v8 runs on Jean Zay (jz_export_v8.sh: main table EUROSAT 50 / TRISTAR 25-50, ablations, mono-modal): most recent
    jz_v8 = sorted(glob.glob(os.path.join(ROOT, "results", "jz_download_*", "results", "preds_jz_v8", "per_split.csv")),
                   key=os.path.getmtime)
    sources = jz[-1:] + jz_v8[-1:] + [os.path.join(ROOT, "results", d, "per_split.csv")
                         for d in ("preds_local_ours", "preds_local_a1", "preds_local_abl", "preds_local_v8",
                                   "preds_local_v8_mono", "preds_local_oursinit", "preds_local_competitors",
                                   "preds_local_simclrinit", "preds_local_abl_ce")]
    # preds_local_competitors: competitor checkpoints finished on Jean Zay and exported on the workstation before the next
    # Jean Zay export (2026-12-09: SF_MAE EuroSAT 50 split 0, FC_MAE EuroSAT 25 split 3, low-memory reruns)
    res = defaultdict(dict)                       # (dataset, folder, perc) -> {run: f1 x 100}
    used = []
    for path in sources:
        if not os.path.exists(path):
            continue
        used.append(os.path.relpath(path, ROOT))
        stale = any(d in path for d in INVALID_SOURCES)
        jz_v8 = "preds_jz_v8" in path
        for r in csv.DictReader(open(path)):
            key = (r["dataset"], r["folder"], int(r["perc"]))
            if (stale and key in INVALID_KEYS) or (jz_v8 and key in INVALID_KEYS_ANY_JZ):
                continue                              # trained from the wrong TRISTAR encoders, see INVALID_KEYS
            if key + (int(r["run"]),) in INVALID_RUNS:
                continue
            res[key][int(r["run"])] = 100 * float(r["f1_weighted"])
    # our method (and its v8 ablations): only complete results (all 5 splits) are reported
    # (also the competitors started from our encoders, *_OURSINIT: the new table only shows complete results)
    # (author 2026-12-07: the ablation variants are shown with the splits available so far, superscript = n splits)
    for key in [k for k in res if k[1] == OURS or k[1].startswith("V8_MONO_") or k[1].endswith("_OURSINIT")
                or k[1].startswith("V8_ABL_CE_LINEAR")]:   # CE ablation (2026-12-15): shown only when complete
        if len(res[key]) < N_SPLITS:
            del res[key]
    return res, used


def stats(res, ds, folder, perc):
    vals = res.get((ds, folder, perc))
    if not vals:
        return None
    v = np.array(list(vals.values()))
    return v.mean(), v.std(), len(v)


def ranks(cells):
    """indices of best and second best among complete results (n == N_SPLITS)"""
    full = sorted(((c[0], i) for i, c in enumerate(cells) if c and c[2] == N_SPLITS), reverse=True)
    return (full[0][1] if full else None), (full[1][1] if len(full) > 1 else None)


def fmt(c, best=False, second=False):
    if c is None:
        return "--"
    m, s, n = c
    txt = f"{m:.1f}"
    if best:
        txt = f"\\textbf{{{txt}}}"
    elif second:
        txt = f"\\underline{{{txt}}}"
    if n > 1:
        txt += f"{{\\tiny$\\pm${s:.1f}}}"
    if n < N_SPLITS:
        txt += f"$^{{{n}}}$"
    return txt


def main_table(res):
    cols = [(ds, p) for ds, _ in DATASETS for p in BUDGETS]
    grid = [[stats(res, ds, f, p) for ds, p in cols] for _, f, _ in MAIN_ROWS]
    best, second = {}, {}
    for j in range(len(cols)):
        best[j], second[j] = ranks([grid[i][j] for i in range(len(MAIN_ROWS))])
    # Avg. F1 and Avg. rank over all dataset/budget columns, only for methods complete in EVERY column (5 splits);
    # ranks are computed per column among those methods (1 = best, ties share the average rank)
    complete = [i for i in range(len(MAIN_ROWS)) if all(c and c[2] == N_SPLITS for c in grid[i])]
    avg_f1 = {i: float(np.mean([c[0] for c in grid[i]])) for i in complete}
    avg_rank = {i: 0.0 for i in complete}
    for j in range(len(cols)):
        for i in complete:
            better = sum(grid[k][j][0] > grid[i][j][0] for k in complete)
            ties = sum(grid[k][j][0] == grid[i][j][0] for k in complete)
            avg_rank[i] += (better + (ties + 1) / 2) / len(cols)
    by_f1 = sorted(complete, key=lambda i: -avg_f1[i])
    by_rank = sorted(complete, key=lambda i: avg_rank[i])

    def extra(i):
        if i not in complete:
            return "-- & --"
        f, r = f"{avg_f1[i]:.1f}", f"{avg_rank[i]:.2f}"
        f = f"\\textbf{{{f}}}" if i == by_f1[0] else (f"\\underline{{{f}}}" if len(by_f1) > 1 and i == by_f1[1] else f)
        r = f"\\textbf{{{r}}}" if i == by_rank[0] else (f"\\underline{{{r}}}" if len(by_rank) > 1 and i == by_rank[1] else r)
        return f"{f} & {r}"

    # Wilcoxon signed-rank test, ours vs each competitor complete in every setting: one-sided (ours better), paired
    # over the 9 settings x 5 splits = 45 split-level results (same splits for all methods), Holm correction over the
    # tested competitors. Marker on the competitor's name when the adjusted p-value < ALPHA.
    ours = next(i for i, r in enumerate(MAIN_ROWS) if r[1] == OURS)
    tested, pvals = [], []
    if ours in complete:
        keys = [(ds, p, r) for ds, p in cols for r in range(N_SPLITS)]
        o = np.array([res[(ds, OURS, p)][r] for ds, p, r in keys])
        for i in complete:
            if i == ours:
                continue
            c = np.array([res[(ds, MAIN_ROWS[i][1], p)][r] for ds, p, r in keys])
            tested.append(i)
            pvals.append(wilcoxon(o, c, alternative="greater").pvalue)
    adj, running = {}, 0.0                       # Holm step-down adjusted p-values (monotone)
    for rank, k in enumerate(np.argsort(pvals)):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[k]))
        adj[tested[k]] = running
    signif = {i for i in tested if adj[i] < ALPHA}
    WILCOXON_REPORT[:] = [(MAIN_ROWS[i][2], pvals[k], adj[i]) for k, i in enumerate(tested)]
    # Per-benchmark tests (added 2026-12-11, agreed with the author after the TMLR review): same one-sided test on the
    # 15 paired results of each benchmark (3 budgets x 5 splits), Holm correction over all the (competitor, benchmark)
    # tests; printed below and reported in the text (Section results; all 15/15 wins, so no table).
    WILCOXON_PER_DS.clear()
    if ours in complete:
        flat = []
        for ds, _ in DATASETS:
            keys = [(p, r) for p in BUDGETS for r in range(N_SPLITS)]
            o = np.array([res[(ds, OURS, p)][r] for p, r in keys])
            for i in tested:
                c = np.array([res[(ds, MAIN_ROWS[i][1], p)][r] for p, r in keys])
                flat.append([i, ds, int((o > c).sum()), len(keys), wilcoxon(o, c, alternative="greater").pvalue])
        running = 0.0
        for rank, k in enumerate(np.argsort([x[4] for x in flat], kind="stable")):
            running = max(running, min(1.0, (len(flat) - rank) * flat[k][4]))
            flat[k].append(running)
        WILCOXON_PER_DS.extend(flat)

    n_cols = 1 + 3 * len(DATASETS) + 2
    L = ["% generated by paper/make_tables_v8.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         "\\caption{Weighted F1 (\\%, mean$\\pm$std over 5 splits) with 5, 25 and 50 labelled samples per class. "
         "Best in bold, second best underlined. Avg.: average F1 over the nine dataset/budget settings; Rank: "
         "average rank over the same settings (lower is better). $^\\dagger$: our method is better on all the 45 paired split-level results "
         "(exploratory one-sided Wilcoxon signed-rank test, Holm correction, adjusted $p<0.05$; see "
         "Section~\\ref{sec:results}). Initialization of the encoders: "
         "$^{\\circ}$ random (from scratch), $^{\\bullet}$ MAE pretraining of each modality on the unlabelled "
         "training images.}",
         "\\label{tab:main}", "\\setlength{\\tabcolsep}{2.5pt}", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{l" + "ccc" * len(DATASETS) + "|cc}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{name}}}" for _, name in DATASETS) + " & & \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(DATASETS))),
         "Method & " + " & ".join(str(p) for _ in DATASETS for p in BUDGETS) + " & Avg. & Rank \\\\", "\\midrule"]
    group = None
    for i, (g, folder, name) in enumerate(MAIN_ROWS):
        if g != group:
            if group is not None:
                L.append("\\midrule")
            L.append(f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{{g}}}}} \\\\")
            group = g
        L.append(name + INIT_SYMBOL[MAIN_INIT[folder]] + ("$^\\dagger$" if i in signif else "") + " & " + " & ".join(fmt(grid[i][j], best[j] == i, second[j] == i)
                                         for j in range(len(cols))) + " & " + extra(i) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(L) + "\n"


def ablation_table(res):
    ref = {ds: stats(res, ds, ABL_ROWS[0][0], ABL_BUDGET) for ds, _ in DATASETS}
    L = ["% generated by paper/make_tables_v8.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         f"\\caption{{Ablation study, weighted F1 (\\%, mean$\\pm$std over 5 splits) with {ABL_BUDGET} labelled "
         "pairs per class; in brackets the difference with the full method (on the same splits). "
         "Avg.: average over the three benchmarks. Differences and averages are computed before rounding.}",
         "\\label{tab:ablation}", "\\setlength{\\tabcolsep}{4pt}",
         # first column wraps (2026-12-16: the CE row made the table 53 pt wider than the text width)
         "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{4.9cm}" + "c" * len(DATASETS) + "|c}", "\\toprule",
         "Variant & " + " & ".join(name for _, name in DATASETS) + " & Avg. \\\\", "\\midrule"]
    def avg(folder):
        """(mean over the benchmarks, mean same-split difference with the full method, partial?) or None when a
        benchmark has no result at all (author 2026-12-07: include the benchmarks with fewer than 5 splits)"""
        cs = [stats(res, ds, folder, ABL_BUDGET) for ds, _ in DATASETS]
        if any(c is None for c in cs):
            return None
        diffs = []
        for ds, _ in DATASETS:
            v, full = res[(ds, folder, ABL_BUDGET)], res.get((ds, ABL_ROWS[0][0], ABL_BUDGET), {})
            common = sorted(set(v) & set(full))
            diffs.append(np.mean([v[r] - full[r] for r in common]) if common else np.nan)
        return float(np.mean([c[0] for c in cs])), float(np.mean(diffs)), any(c[2] < N_SPLITS for c in cs)
    for k, (folder, name) in enumerate(ABL_ROWS):
        cells = []
        for ds, _ in DATASETS:
            c = stats(res, ds, folder, ABL_BUDGET)
            txt = fmt(c)
            if k > 0 and c is not None and ref[ds] is not None:
                # difference with the full method on the SAME splits (matters when fewer than 5 splits are available)
                v, full = res[(ds, folder, ABL_BUDGET)], res[(ds, ABL_ROWS[0][0], ABL_BUDGET)]
                common = sorted(set(v) & set(full))
                txt += f" ({np.mean([v[r] - full[r] for r in common]):+.1f})"
            cells.append(txt)
        a = avg(folder)
        cells.append("--" if a is None else f"{a[0]:.1f}" + ("$^{*}$" if a[2] else "")
                     + (f" ({a[1]:+.1f})" if k > 0 else ""))
        L.append(name + " & " + " & ".join(cells) + " \\\\")
        if k == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


MODALITIES = {"SUNRGBD_STD": ("RGB", "DEPTH"), "EUROSAT_STD": ("SAR", "MS"), "TRISTAR_STD": ("DEPTH", "THERMAL")}
MOD_NAMES = {"RGB": "RGB", "DEPTH": "Depth", "SAR": "SAR", "MS": "MS", "THERMAL": "Thermal"}
KNN_CSV = os.path.join(ROOT, "results", "repr_analysis", "knn_per_split.csv")
KNN_COLS = [("mae", "MAE"), ("simclr", "SimCLR"), ("ours", "Ours")]
MONO_BUDGET = 5   # mono-modal counterparts: 5 labels per class only (agreed 2026-11-30)


def read_split_csv(path, key_fields):
    """{key tuple: [f1 values over splits]} from a per-split csv"""
    out = defaultdict(list)
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            out[tuple(r[k] for k in key_fields)].append(float(r["f1_weighted"]))
    return out


def cell(v, bold=False):
    if not v:
        return "--"
    m = f"{np.mean(v):.1f}"
    m = f"\\textbf{{{m}}}" if bold else m
    sd = f"{{\\tiny$\\pm${np.std(v):.1f}}}" if len(v) > 1 else ""
    return m + sd + (f"$^{{{len(v)}}}$" if len(v) < N_SPLITS else "")


def knn_table():
    """per-modality k-NN (k=5) of the frozen pretrained encoders, 5 labels per class"""
    res = read_split_csv(KNN_CSV, ("dataset", "source", "modality"))
    L = ["% generated by paper/make_tables_v8.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         "\\caption{$k$-NN classification ($k=5$) with the frozen pretrained encoders of each modality (final CLS "
         "token, cosine similarity), 5 labelled samples per class as reference set: weighted F1 (\\%, "
         "mean$\\pm$std over 5 splits). Best per row in bold.}",
         "\\label{tab:knn}", "\\setlength{\\tabcolsep}{5pt}",
         "\\begin{tabular}{ll" + "c" * len(KNN_COLS) + "}", "\\toprule",
         "Dataset & Modality & " + " & ".join(n for _, n in KNN_COLS) + " \\\\", "\\midrule"]
    for d, (ds, name) in enumerate(DATASETS):
        for k, mod in enumerate(MODALITIES[ds]):
            vals = [res.get((ds, src, mod), []) for src, _ in KNN_COLS]
            means = [np.mean(v) if len(v) == N_SPLITS else -1 for v in vals]
            best = int(np.argmax(means)) if max(means) >= 0 else -1
            first = f"\\multirow{{2}}{{*}}{{{name}}}" if k == 0 else ""
            L.append(f"{first} & {MOD_NAMES[mod]} & " + " & ".join(cell(v, j == best) for j, v in enumerate(vals))
                     + " \\\\")
        if d < len(DATASETS) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


def multimodal_table(res):
    """benefit of multi-modality (agreed 2026-11-30), 5 labels per class: our framework with both modalities vs its
    mono-modal counterpart on each modality (SimCLR pretraining = PRETRAIN_V2_NOCROSS encoder of that modality,
    mono-modal v8 fine-tuning: SupCon + lambda * L_m, nearest class mean). Folders V8_MONO_<MOD>; only complete results."""
    L = ["% generated by paper/make_tables_v8.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         f"\\caption{{Contribution of the multi-modality information, {MONO_BUDGET} labelled samples per class: weighted F1 (\\%, "
         "mean$\\pm$std over 5 splits) of the single-modal counterpart of our framework (self-supervised pretraining and "
         "supervised contrastive fine-tuning on one modality only, nearest class mean inference) and of our framework "
         "with both modalities. In brackets the difference with the best single-modal model, computed before rounding.}",
         "\\label{tab:multimodal}", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{l" + "c" * len(DATASETS) + "}", "\\toprule",
         "Input & " + " & ".join(name for _, name in DATASETS) + " \\\\", "\\midrule"]
    mono = {ds: [stats(res, ds, f"V8_MONO_{m}", MONO_BUDGET) for m in MODALITIES[ds]] for ds, _ in DATASETS}
    for k in range(2):
        cells = []
        for ds, _ in DATASETS:
            m = MODALITIES[ds][k]
            cells.append(f"{MOD_NAMES[m]}: " + fmt(mono[ds][k]))
        L.append(f"Single-modal (mod.~{k + 1}) & " + " & ".join(cells) + " \\\\")
    L.append("\\midrule")
    cells = []
    for ds, _ in DATASETS:
        c = stats(res, ds, OURS, MONO_BUDGET)
        txt = fmt(c)
        done = [x for x in mono[ds] if x is not None]
        if c is not None and len(done) == 2:
            txt += f" ({c[0] - max(x[0] for x in done):+.1f})"
        cells.append(txt)
    L.append("Both modalities (\\method) & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


# competitors started from OUR pretrained encoders (controlled comparison agreed with the author 2026-12-04):
# (display name, folder with the MAE start = main table, folder with our encoders); 5 labels per class
INIT_BUDGET = 5
# same-initialization table, format agreed with the author 2026-12-11: "Method" = the method as in Table 1, "Method +
# ours" = the same method starting from our cross-modal pretrained encoders. (name, Table-1 folder, our-init folder,
# SimCLR-init folder). TCGM: the from-scratch row of Table 1 (author's choice). SimCLR rows: runs completed but NOT shown
# in the paper for the moment (author 2026-12-11, maybe later): SHOW_SIMCLR = False.
INIT_ROWS = [
    ("Semi-ViT", "SEMIVIT_FC", "SEMIVIT_FC_OURSINIT", "SEMIVIT_FC_SIMCLRINIT"),
    ("TCGM", "TCGM", "TCGM_OURSINIT", "TCGM_SIMCLRINIT"),
    ("KDMvC", "KDMvC_V3", "KDMvC_OURSINIT", "KDMvC_SIMCLRINIT"),
]
SHOW_SIMCLR = False


def init_table(res):
    """each competitor as in Table 1 ("Method") and starting from our cross-modal pretrained encoders ("Method + ours"),
    then our framework; 5 labels per class. Differences with the Table-1 version computed on the same splits."""
    L = ["% generated by paper/make_tables_v8.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         f"\\caption{{Competing approaches starting from our pretrained encoders, {INIT_BUDGET} labelled samples per "
         "class: weighted F1 (\\%, mean$\\pm$std over 5 splits) of each competitor as in Table~\\ref{tab:main} "
         "(\\textit{Method}) and when its encoders start from our cross-modal pretrained encoders (\\textit{Method + "
         "ours}), all the other settings being unchanged except, for \\textit{TCGM} (trained from scratch in "
         "Table~\\ref{tab:main}), the learning rate of the pretrained encoders ($5\\times10^{-6}$, as for the other "
         "pretrained competitors). Only the initialization of the encoders is controlled: losses, augmentations, optimization "
         "settings and inference rule remain those of each method. In brackets the difference with \\textit{Method} (on the same splits). Avg.: average "
         "over the three benchmarks. Best per column in bold. Differences and averages are computed before rounding.}",
         "\\label{tab:init}", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{l" + "c" * len(DATASETS) + "|c}", "\\toprule",
         "Method & " + " & ".join(name for _, name in DATASETS) + " & Avg. \\\\", "\\midrule"]
    rows, folders, starts = [], [], []        # (label, cells, index of the reference row or None)
    for name, f_base, f_ours, f_sim in INIT_ROWS:
        starts.append(len(rows))
        rows.append([name, [stats(res, ds, f_base, INIT_BUDGET) for ds, _ in DATASETS], None]); folders.append(f_base)
        ref = len(rows) - 1
        if SHOW_SIMCLR:
            rows.append([name + " + SimCLR", [stats(res, ds, f_sim, INIT_BUDGET) for ds, _ in DATASETS], ref])
            folders.append(f_sim)
        rows.append([name + " + ours", [stats(res, ds, f_ours, INIT_BUDGET) for ds, _ in DATASETS], ref])
        folders.append(f_ours)
    starts.append(len(rows))
    rows.append(["\\method{}", [stats(res, ds, OURS, INIT_BUDGET) for ds, _ in DATASETS], None]); folders.append(OURS)
    for r in rows:                            # average column (only when the 3 cells are complete)
        c = r[1]
        c.append((float(np.mean([x[0] for x in c])), 0.0, N_SPLITS) if all(x is not None and x[2] == N_SPLITS for x in c)
                 else None)
    best = [ranks([r[1][j] for r in rows])[0] for j in range(len(DATASETS) + 1)]
    for i, (label, cells, ref) in enumerate(rows):
        txt = []
        for j, c in enumerate(cells):
            if j == len(DATASETS):
                t = "--" if c is None else (f"\\textbf{{{c[0]:.1f}}}" if best[j] == i else f"{c[0]:.1f}")
            else:
                t = fmt(c, best[j] == i)
            if ref is not None and c is not None and rows[ref][1][j] is not None:
                if j < len(DATASETS):
                    a, b = res[(DATASETS[j][0], folders[i], INIT_BUDGET)], res[(DATASETS[j][0], folders[ref], INIT_BUDGET)]
                    t += f" ({np.mean([a[r] - b[r] for r in a if r in b]):+.1f})"
                else:
                    t += f" ({c[0] - rows[ref][1][j][0]:+.1f})"
            txt.append(t)
        if i in starts[1:]:
            L.append("\\midrule")
        L.append(f"{label} & " + " & ".join(txt) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


MISSING_CSV = os.path.join(ROOT, "results", "missing_modality_v8", "per_split.csv")
MISSING_SF_CSV = os.path.join(ROOT, "results", "missing_modality_v8", "per_split_sf.csv")
OUT_TMLR = os.path.join(ROOT, "paper_tmlr", "tables")


def missing_table(res):
    """missing modality at inference time (agreed with the author 2026-12-15, own subsection, TMLR only), 5 labels:
    ProSeCCo with one modality (nearest class mean on p_m, missing_modality_v8.py), score-fusion baselines SF / SF (MAE
    init) / FixMatch and TCGM from scratch with one modality (their own classifier of that modality,
    missing_modality_v8_sf.py / missing_modality_v8.py), mono-modal counterpart (V8_MONO_<MOD>, as Table multimodal).
    Per dataset: one column per available modality + 'Both' (check: identical to Table main). Bold = best per
    single-modality column (complete results only); the Both columns are not ranked."""
    mm = read_split_csv(MISSING_CSV, ("dataset", "method", "setting"))
    mm.update(read_split_csv(MISSING_SF_CSV, ("dataset", "method", "setting")))   # score-fusion baselines (2026-12-15)
    mm = {k: [100 * x for x in v] for k, v in mm.items()}
    cols = [(ds, s) for ds, _ in DATASETS for s in (*MODALITIES[ds], "both")]
    mono = lambda ds, s: [] if s == "both" else list(res.get((ds, f"V8_MONO_{s}", MONO_BUDGET), {}).values())
    # Both = the Table-main results (same checkpoints; recomputing them gives differences of ~1e-4 in F1 on a few
    # splits, GPU floating point, which can flip a rounding: SF EuroSAT 59.35 vs 59.34)
    main_folder = {"SF": "SF", "SF_MAE": "SF_MAE", "FIXMATCH_WRN_SF": "FIXMATCH_WRN_SF", "TCGM": "TCGM",
                   "ProSeCCo": OURS}
    get = lambda key: (lambda ds, s: list(res.get((ds, main_folder[key], MONO_BUDGET), {}).values()) if s == "both"
                       else mm.get((ds, key, f"only_{s}"), []))
    rows = [("Single-modal counterpart", mono),
            ("SF (scratch)$^{\\circ}$", get("SF")), ("SF (MAE init)$^{\\bullet}$", get("SF_MAE")),
            ("FixMatch$^{\\circ}$", get("FIXMATCH_WRN_SF")), ("TCGM$^{\\circ}$", get("TCGM")),
            ("\\method{}", get("ProSeCCo"))]
    vals = [[f(ds, s) for ds, s in cols] for _, f in rows]
    best = [-1 if cols[j][1] == "both" else
            int(np.argmax([np.mean(v[j]) if len(v[j]) == N_SPLITS else -1 for v in vals])) for j in range(len(cols))]
    L = ["% generated by paper/make_tables_v8.py (missing_table) -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         f"\\caption{{Missing modality at inference time, {MONO_BUDGET} labelled samples per class: weighted F1 (\\%, "
         "mean$\\pm$std over 5 splits) when only the modality in the column header is available at test time, and "
         "with both modalities (Both, as in Table~\\ref{tab:main}). Single-modal counterpart: our framework trained on "
         "that modality only (Table~\\ref{tab:multimodal}); score-fusion baselines (SF, FixMatch) and \\textit{TCGM}: "
         "prediction of the classifier of the available modality; \\method{}: nearest class mean in the per-modality "
         "space $p_m$. Initialization of the encoders as in Table~\\ref{tab:main}: $^{\\circ}$ random, $^{\\bullet}$ "
         "MAE. Bold: best result with one modality.}",
         "\\label{tab:missing}", "\\setlength{\\tabcolsep}{2.5pt}", "\\resizebox{\\linewidth}{!}{%",
         "\\begin{tabular}{l" + "ccc" * len(DATASETS) + "}", "\\toprule",
         "& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{name}}}" for _, name in DATASETS) + " \\\\",
         "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(DATASETS))),
         "Method & " + " & ".join("Both" if s == "both" else MOD_NAMES[s] for _, s in cols) + " \\\\", "\\midrule"]
    for i, (name, _) in enumerate(rows):
        L.append(name + " & " + " & ".join(cell(vals[i][j], bold=best[j] == i) for j in range(len(cols))) + " \\\\")
        if i == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res, used = load_results()
    if not used:
        sys.exit("no per_split.csv found")
    if "--ablation_only" in sys.argv:  # TMLR only (2026-12-16): writes paper_tmlr/tables/ablation_table.tex only
        with open(os.path.join(OUT_TMLR, "ablation_table.tex"), "w") as fh:
            fh.write(ablation_table(res))
        print("written", os.path.join("paper_tmlr", "tables", "ablation_table.tex"))
        sys.exit(0)
    if "--missing_only" in sys.argv:   # TMLR only (LNCS paper/ frozen since 2026-12-11): writes paper_tmlr/tables only
        with open(os.path.join(OUT_TMLR, "missing_table.tex"), "w") as fh:
            fh.write(missing_table(res))
        print("written", os.path.join("paper_tmlr", "tables", "missing_table.tex"))
        sys.exit(0)
    os.makedirs(OUT, exist_ok=True)
    for name, txt in (("main_table.tex", main_table(res)), ("ablation_table.tex", ablation_table(res)),
                      ("knn_table.tex", knn_table()), ("multimodal_table.tex", multimodal_table(res)),
                      ("init_table.tex", init_table(res))):
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(txt)
        print("written", os.path.join("paper", "tables", name))
    print("sources:", *used, sep="\n  ")
    print("Wilcoxon (ours > method, 45 paired split-level results), raw p / Holm-adjusted p:")
    for name, p, a in WILCOXON_REPORT:
        print(f"  {name:18s} {p:.2e} / {a:.2e}")
    print("Wilcoxon per benchmark (15 paired results), wins/n, raw p / Holm-adjusted p (over all the tests):")
    for i, ds, w, n, p, a in WILCOXON_PER_DS:
        print(f"  {MAIN_ROWS[i][2]:18s} {ds:12s} {w:2d}/{n} {p:.2e} / {a:.2e}")
