# Claims review — TMLR version (started 2026-12-09)

TMLR criterion: *are the claims supported by accurate, convincing and clear evidence?*
Every number below was checked against the generated tables (`paper_tmlr/tables/`) and the per-split results
(`paper/make_tables_v8.py` sources). **2026-12-09: A1, A2, A4 and B1–B12 applied (author's agreement) to both versions (paper/ and paper_tmlr/; B12 TMLR
only). Evening update: Semi-ViT EuroSAT 25 split 3 done (94.22) -> A1 = 92.8, A5 = Semi-ViT second best (59.9), applied. A3 waits for the pending runs (section D); the β TRISTAR value is a \todo in ablation.tex.**

Status legend: **WRONG** (contradicted by the data) · **STALE** (outdated value or todo) · **UNSUPPORTED** (no
evidence in the paper) · **SOFTEN** (true, but phrased stronger than the evidence) · OK (checked, no change).

## A. Errors and stale statements (must be fixed)

| # | Where | Current text | Issue | Proposal |
|---|---|---|---|---|
| A1 | results.tex, EuroSAT | "88.5, 94.6 and 96.0 vs. 86.7, **91.7** and 94.7 achieved by the best competitor" | **WRONG**: with 25 labels the best competitor is Semi-ViT, **92.5** (4 splits so far), not 91.7 (FixMatch / FC MAE) | "86.7, 92.5 and 94.7"; re-check when Semi-ViT EuroSAT 25 split 3 arrives (running on Jean Zay) |
| A2 | ablation.tex, last sentence | "the performed ablations indicate that \method{} clearly benefits from **all** the components it is built on" | **WRONG**: λ=0 is not significant (avg −0.3, p = 0.36) and *improves* TRISTAR on all 5 splits (+1.2 to +5.8); β has a negligible effect on SUN RGB-D (+0.4 without it) and, so far, on TRISTAR (−0.7, 3 splits) | "the ablations indicate that the cross-modal pretraining is the key component of \method{}, while the fine-tuning terms (λ, β) have benchmark-dependent effects" — final wording after the β runs |
| A3 (DONE 2026-12-10: β TRISTAR −1.2 with 5 splits, p = 0.013 overall) | ablation.tex, β sentence | "especially on TRISTAR (5.2 points)" | **STALE**: 5.2 came from the wrong TRISTAR encoders; current value −1.3 (4/5 splits: −1.1, +0.5, −1.6, −3.0) | rewrite once the 5 splits are in (≈ 11 Dec) |
| A4 | results.tex, Wilcoxon todo | "the four competitors with missing splits (SF and FC (MAE init), Semi-ViT, Semi-SST …)" | **STALE**: SF/FC MAE are complete; only Semi-ViT and Semi-SST miss EuroSAT 25 split 3 | update the todo (or the text once the 2 runs are done) |
| A5 | results.tex, "second best competitor, KDMvC (58.9)" | | **AT RISK**: Semi-ViT has no average yet; with its 4 available EuroSAT-25 splits its average would be ≈ 59.9 > 58.9, i.e., Semi-ViT may become the second best | re-check when Semi-ViT is complete |

## B. Unsupported or over-strong claims

| # | Where | Current text | Issue | Proposal |
|---|---|---|---|---|
| B1 | results.tex, low-label paragraph | "This point can be related to the design of our framework, which never learns a parametric classifier … Conversely, the competing approaches learn a classifier …, which makes them more sensitive to the scarcity of labelled information." | **UNSUPPORTED** as a causal explanation: no experiment isolates "classifier vs. prototypes" (E5 removed; the earlier check found a linear classifier and NCM giving the same predictions on 99.4–100% of test samples). The same-initialization analysis instead shows that much of the gap comes from the pretraining. The pseudo-label part *is* supported (MSC collapse, FixMatch/MSC variance, Semi-ViT degradation on SUN with our encoders) | Attribute the low-label gap to (a) the cross-modal pretraining (evidence: ablation, Sec. init) and (b) the absence of pseudo-labels (evidence: MSC, Semi-ViT); drop or mark as hypothesis the "no parametric classifier" explanation |
| B2 | analysis.tex, same initialization | "\method{} still achieves the best average F1-Score (59.8 vs. 58.3 …)" | **SOFTEN**: vs. TCGM with our encoders the difference is **not significant** (ProSeCCo better on 10/15 splits, one-sided Wilcoxon p = 0.13); it *is* significant vs. Semi-ViT (15/15, p = 3·10⁻⁵) and KDMvC (14/15, p = 4·10⁻⁴) | Report the three tests; state that with the same encoders ProSeCCo is significantly better than Semi-ViT and KDMvC and on par with TCGM on average (clearly better on SUN RGB-D, slightly worse on EuroSAT) |
| B3 | analysis.tex, last sentence | "the supervised contrastive fine-tuning … brings a further gain on average and is **especially effective on the most challenging benchmark**" | **WRONG/UNCLEAR**: vs. TCGM (ours) the gap is +4.2 on SUN RGB-D, +1.1 on TRISTAR (lowest scores, i.e., the most challenging) and −0.7 on EuroSAT | "… brings a further gain on SUN RGB-D and TRISTAR" (after B2: "on par on average with the strongest competitor") |
| B4 | analysis.tex, EuroSAT | "TCGM with our encoders reaches comparable results (89.2 vs. 88.5)" | **SOFTEN/consistency**: the limitations say "slightly outperforms" | harmonize: "slightly outperforms our framework (89.2 vs. 88.5)" |
| B5 | introduction.tex | foundation models "cannot be directly exploited for non-standard modalities such as radar, depth or thermal imagery" | **SOFTEN**: SAR / multispectral foundation models exist (e.g., FG-MAE, which we cite) | "are mostly available for RGB images, and their transfer to non-standard modalities … is not straightforward" |
| B6 | results.tex | "Generally, differences are more pronounced when the amount of labelled pairs is low" | **SOFTEN**: true on SUN RGB-D (20.2/19.2/18.2) and TRISTAR (11.6/10.0/6.4), not on EuroSAT (1.8/2.1/1.3) | "On SUN RGB-D and TRISTAR, the differences are more pronounced …" |
| B7 | abstract | "co-registered views of the same scene" | **consistency** with the limitations (sample-level correspondence, no pixel-level co-registration needed) | "paired views of the same scene" |
| B8 | abstract, introduction (iii), conclusion | "The findings clearly demonstrate the quality of \method{} … especially when labelled samples are scarce" | **SOFTEN / vague**: TMLR favours specific claims; "especially when scarce" holds on 2 of 3 benchmarks (B6) | state the actual findings: best on all 9 settings, significant vs. every competitor; the cross-modal pretraining as main driver, which also improves existing methods; best average with the same encoders (significant vs. 2 of 3) |
| B9 | conclusion | the main finding of the analyses (the pretraining is the key component and benefits the competitors) is absent | **missing**: contribution (ii) of the introduction is not recalled | add one sentence |
| B10 | conclusion, advantage ii) | "it does not rely on pseudo-labels, thus avoiding the confirmation bias that affects several semi-supervised competitors" | OK in substance (no pseudo-labels by design; evidence: MSC, Semi-ViT on SUN), but "avoiding" is a design argument, not measured | optional: "thus it is not exposed to the confirmation bias … (Sections results, init)" |
| B11 | analysis.tex, multi-modality | "two modalities collected via different acquisition modes … and are, therefore, highly complementary" | **SOFTEN** (interpretation): "which suggests a high complementarity" | |
| B12 | introduction, roadmap | sections list | **STALE**: no mention of the new Limitations section | add it |

## C. Checked, no change needed

- Main table: best on all 9 settings and rank 1.00; SUN RGB-D margins vs. Semi-ViT (49.5/65.1/72.1 vs. 29.3/45.9/53.9);
  "with 5 labels, outperforms nine of the eleven competitors trained with 50" (only FC MAE 52.2 and Semi-ViT 53.9
  are higher); TRISTAR margins 11.6/10.0/6.4; EuroSAT lowest std with 25 and 50; Wilcoxon on the 9 complete
  competitors (45/45, Holm p < 10⁻¹²); FixMatch/MSC variance (52.5±9.2, 33.1±12.2).
- Ablation: w/o pretraining −15.7/−11.1/−7.6; w/o L3 −5.3/−10.4/−4.5 and EuroSAT 78.1 vs. 77.4; λ: +2.8/+1.8 and
  −3.7 on TRISTAR "on all the splits" (per split: −5.3, −1.2, −5.8, −2.7, −3.2); Wilcoxon p = 3·10⁻⁵.
- k-NN: gains over MAE 7.6 (SAR) to 25.6 (MS); L3 gains MS 19.3, RGB 7.0, SAR 4.3, Thermal 4.3, Depth 0.6 / 1.5.
- Same initialization: gains 8.4/10.8/8.1; > 17 points on SUN for TCGM and KDMvC; KDMvC EuroSAT −1.6; Semi-ViT
  smallest gain on SUN and TRISTAR.
- Multi-modality: 49.5/88.5/41.4 vs. 37.8/71.1/35.9; largest gain EuroSAT (+17.5); both mono-modal variants above
  all multi-modal competitors on SUN RGB-D (33.2, 37.8 > 29.3) and TRISTAR (34.7, 35.9 > 29.8).
- Conclusion advantages i) and iii) (no parametric classifier; no external data): factual.

## D. Pending results that affect the claims

- TRISTAR β = 0, splits 2–4 (workstation, ≈ 11 Dec) → A3, A2 wording, ablation Wilcoxon todo.
- Semi-ViT and Semi-SST, EuroSAT 25 split 3 (Jean Zay) → A1, A4, A5, their average / rank / Wilcoxon.
