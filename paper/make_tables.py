"""make_tables.py -- LaTeX tables of the paper, built ONLY from the exported per-split results
(per_split.csv written by export_predictions.py), so the numbers in the paper are exactly the experiment outputs.

    python paper/make_tables.py            # from the repository root -> paper/tables/*.tex

Sources (a later source overrides an earlier one for the same dataset/method/budget/split):
  * the most recent Jean Zay download   results/jz_download_*/results/preds_jz_full/per_split.csv  (competitors)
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
DATASETS = [("SUNRGBD_STD", "SUN RGB-D"), ("EUROSAT_STD", "EuroSAT"), ("TRISTAR_STD", "TRISTAR")]
BUDGETS = [5, 25, 50]
OURS = "OURS_V7"
ALPHA = 0.05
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
    ("Semi-supervised", "TCGM_V2", "TCGM (MAE init)"),
    ("Semi-supervised", "KDMvC_V3", "KDMvC"),
    ("Semi-supervised", "MSC_V5", "MSC"),
    ("Ours", "OURS_V7", "Ours"),
]
# ablation table (5 labels per class): (folder, display name)
ABL_BUDGET = 5
ABL_ROWS = [
    ("OURS_V7", "Full method"),
    ("A1_LR1E4", "w/o pretraining (random init)"),
    ("ABL_NO_CROSS", "w/o cross-modal loss (both stages)"),
    ("ABL_NO_FT_SSL", "w/o self-supervised loss in fine-tuning"),
    ("ABL_LAST_LAYER", "last ViT layer only"),
]


def load_results():
    jz = sorted(glob.glob(os.path.join(ROOT, "results", "jz_download_*", "results", "preds_jz_full", "per_split.csv")))
    sources = jz[-1:] + [os.path.join(ROOT, "results", d, "per_split.csv")
                         for d in ("preds_local_ours", "preds_local_a1", "preds_local_abl")]
    res = defaultdict(dict)                       # (dataset, folder, perc) -> {run: f1 x 100}
    used = []
    for path in sources:
        if not os.path.exists(path):
            continue
        used.append(os.path.relpath(path, ROOT))
        for r in csv.DictReader(open(path)):
            res[(r["dataset"], r["folder"], int(r["perc"]))][int(r["run"])] = 100 * float(r["f1_weighted"])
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

    n_cols = 1 + 3 * len(DATASETS) + 2
    L = ["% generated by paper/make_tables.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         "\\caption{Weighted F1 (\\%, mean$\\pm$std over 5 splits) with 5, 25 and 50 labelled samples per class. "
         "Best in bold, second best underlined (among results with all 5 splits); a superscript gives the number of "
         "splits when fewer than 5 are available. Avg.: average F1 over the nine dataset/budget settings; Rank: "
         "average rank over the same settings (lower is better), both computed for the "
         f"{len(complete)} methods with complete results. $^\\dagger$: our method is significantly better "
         "(one-sided Wilcoxon signed-rank test on the 45 paired split-level results, Holm correction, "
         f"$\\alpha={ALPHA}$); tested only for methods with complete results.}}",
         "\\label{tab:main}", "\\setlength{\\tabcolsep}{2.5pt}", "\\resizebox{\\textwidth}{!}{%",
         "\\begin{tabular}{l" + "ccc" * len(DATASETS) + "|cc}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{name}}}" for _, name in DATASETS) + " & & \\\\",
         " ".join(f"\\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}" for k in range(len(DATASETS))),
         "Method & " + " & ".join(str(p) for _ in DATASETS for p in BUDGETS) + " & Avg. & Rank \\\\", "\\midrule"]
    group = None
    for i, (g, _, name) in enumerate(MAIN_ROWS):
        if g != group:
            if group is not None:
                L.append("\\midrule")
            L.append(f"\\multicolumn{{{n_cols}}}{{l}}{{\\textit{{{g}}}}} \\\\")
            group = g
        L.append(name + ("$^\\dagger$" if i in signif else "") + " & " + " & ".join(fmt(grid[i][j], best[j] == i, second[j] == i)
                                         for j in range(len(cols))) + " & " + extra(i) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}}", "\\end{table}"]
    return "\n".join(L) + "\n"


def ablation_table(res):
    ref = {ds: stats(res, ds, ABL_ROWS[0][0], ABL_BUDGET) for ds, _ in DATASETS}
    L = ["% generated by paper/make_tables.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         f"\\caption{{Ablation study, weighted F1 (\\%, mean$\\pm$std over 5 splits) with {ABL_BUDGET} labelled "
         "samples per class; in brackets the difference with the full method.}",
         "\\label{tab:ablation}", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{l" + "c" * len(DATASETS) + "}", "\\toprule",
         "Variant & " + " & ".join(name for _, name in DATASETS) + " \\\\", "\\midrule"]
    for k, (folder, name) in enumerate(ABL_ROWS):
        cells = []
        for ds, _ in DATASETS:
            c = stats(res, ds, folder, ABL_BUDGET)
            txt = fmt(c)
            if k > 0 and c is not None and ref[ds] is not None:
                txt += f" ({c[0] - ref[ds][0]:+.1f})"
            cells.append(txt)
        L.append(name + " & " + " & ".join(cells) + " \\\\")
        if k == 0:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


MODALITIES = {"SUNRGBD_STD": ("RGB", "DEPTH"), "EUROSAT_STD": ("SAR", "MS"), "TRISTAR_STD": ("DEPTH", "THERMAL")}
MOD_NAMES = {"RGB": "RGB", "DEPTH": "Depth", "SAR": "SAR", "MS": "MS", "THERMAL": "Thermal"}
KNN_CSV = os.path.join(ROOT, "results", "repr_analysis", "knn_per_split.csv")
KNN_COLS = [("mae", "MAE"), ("simclr", "SimCLR"), ("ours", "Ours")]
MM_CSV = os.path.join(ROOT, "results", "missing_modality", "missing_modality_per_split.csv")
MM_ROWS = [("OURS_V7", "Full method"), ("A1_LR1E4", "w/o pretraining"), ("ABL_NO_CROSS", "w/o cross-modal loss")]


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
    L = ["% generated by paper/make_tables.py -- do not edit by hand",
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


def missing_modality_table():
    """test-time missing modality (mean imputation of the missing modality's embedding), 5 labels per class"""
    res = read_split_csv(MM_CSV, ("dataset", "folder", "setting"))
    L = ["% generated by paper/make_tables.py -- do not edit by hand",
         "\\begin{table}[t]", "\\centering",
         "\\caption{Test-time missing modality, 5 labelled samples per class: weighted F1 (\\%, mean$\\pm$std over 5 "
         "splits) with both modalities and with only one of them (the embedding of the missing modality is replaced "
         "by its average over the training images); in brackets the difference with both modalities.}",
         "\\label{tab:missing}", "\\setlength{\\tabcolsep}{4pt}",
         "\\begin{tabular}{llccc}", "\\toprule",
         "Dataset & Variant & Both & Only mod.~1 & Only mod.~2 \\\\", "\\midrule"]
    for d, (ds, name) in enumerate(DATASETS):
        m1, m2 = MODALITIES[ds]
        L.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{name}}} (mod.~1: {MOD_NAMES[m1]}, mod.~2: "
                 f"{MOD_NAMES[m2]})}} \\\\")
        for folder, label in MM_ROWS:
            both = res.get((ds, folder, "both"), [])
            cells = [cell(both)]
            for m in (m1, m2):
                v = res.get((ds, folder, f"only_{m}"), [])
                txt = cell(v)
                if v and both:
                    txt += f" ({np.mean(v) - np.mean(both):+.1f})"
                cells.append(txt)
            L.append(f" & {label} & " + " & ".join(cells) + " \\\\")
        if d < len(DATASETS) - 1:
            L.append("\\midrule")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    res, used = load_results()
    if not used:
        sys.exit("no per_split.csv found")
    os.makedirs(OUT, exist_ok=True)
    for name, txt in (("main_table.tex", main_table(res)), ("ablation_table.tex", ablation_table(res)),
                      ("knn_table.tex", knn_table()), ("missing_modality_table.tex", missing_modality_table())):
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(txt)
        print("written", os.path.join("paper", "tables", name))
    print("sources:", *used, sep="\n  ")
    print("Wilcoxon (ours > method, 45 paired split-level results), raw p / Holm-adjusted p:")
    for name, p, a in WILCOXON_REPORT:
        print(f"  {name:18s} {p:.2e} / {a:.2e}")
