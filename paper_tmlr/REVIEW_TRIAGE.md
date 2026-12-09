# Triage of `review_online_claude.md` (external review, 2026-12-09)

Checked against our results and code. Nothing has been changed in the paper because of this review yet.

## 1. Already answered by existing results (no new runs)

| Review item | What we already have |
|---|---|
| **M2.1(b) CE fine-tuning from our encoders** (author 2026-12-09: NOT reported in the paper) | `FC_OURSINIT` = supervised FC + cross-entropy from our encoders, labelled pairs only (Semi-ViT stage 2 of the same-initialization table), 5 splits × 3 datasets: **44.3 / 85.3 / 46.8** (avg 58.8) vs ProSeCCo **49.5 / 88.5 / 41.4** (avg 59.8). Per split ProSeCCo − FC: SUN +6.8 +5.0 +0.9 +4.7 +8.5; EuroSAT +2.3 +3.8 +4.4 +2.5 +3.0; **TRISTAR −7.1 −7.7 −6.7 −4.6 −0.6**. Wins 10/15, one-sided Wilcoxon p = 0.24 (not significant). **Important: on TRISTAR plain CE fine-tuning from our encoders beats ProSeCCo** (consistent with λ = 0 improving TRISTAR). |
| M6.2 NCM vs linear classifier | Earlier check (E5, removed from the paper): a linear classifier on z (C = 1) and the NCM rule give the same predictions on 99.4–100% of the test samples (5 labels, splits 0–1, 3 datasets). Could go to the appendix. |
| M7 macro-F1 | Stored for every run (`f1_macro` in all `per_split.csv`): an appendix table only needs the generator. |
| M5 win counts | Already in the text (45/45 paired comparisons). Per-dataset tests or a Friedman / Nemenyi critical-difference diagram can be computed from the stored results. |
| Table rounding (Tables 2, 4, 5) | The differences and averages are computed from unrounded values (correct); add "computed before rounding" to the captions. |
| M7 compute | Wall-clock times are in the training logs (local and Jean Zay): can be tabulated. |
| M2.2 SimCLR init for competitors | Agreed and prepared on 2026-12-09 (scripts committed, e24f5c0). |

## 2. Text changes possible now (author's agreement needed on wording)

- **M1 related work (important):** the sentence "the cross-modal interaction is only exploited at the level of the predictions, and never to learn the representations" is risky. Candidate works to verify before citing (metadata NOT verified yet): Montanaro et al. (SAR + MS, arXiv 2108.09075), Chen et al. M2CP (BMVC 2021, multimodal contrastive prototypes for semi-supervised 3D objects — the closest), STiL (CVPR 2025, already discussed and rejected as a competitor), SemiBaCon (TGRS 2025), MoSAiC (arXiv 2025), CROMA (NeurIPS 2023, pretraining only). Then soften the sentence in §1 and §2.
- **Contribution (iii):** qualify "significant improvements" with the same-initialization nuance (on par with TCGM).
- **M3 hyper-parameters:** add how each value was chosen — **needs the author's information** (source of β = 0.5, λ = 0.1, temperatures, EMA schedule).
- Limitations: single 70/30 split per dataset.
- FixMatch with WRN-28-2: justify (original backbone of the paper, setting-of-the-original-paper rule).
- Notation (labelled set vs losses, already a todo), algorithm box (todo), dataset statistics (appendix).
- M6.3: phrase the TRISTAR λ interpretation as a hypothesis.

## 3. Possible experiments (author's decision)

| Item | Cost | Value |
|---|---|---|
| Ablations λ, β at 25 and 50 labels | 2 variants × 3 datasets × 2 budgets × 5 splits = 60 runs | medium–high (λ/β justification) |
| Shared vs separate cross-modal heads | new variant, pretraining + fine-tuning (1000-epoch pretraining × 3 datasets) | medium |
| Foundation-model reference (DINOv2/v3 on SUN RGB, CROMA / DOFA on EuroSAT) | moderate, external data | medium (supports the softened intro sentence) |
| Reproduce one original number per re-implemented competitor | high (other datasets / pipelines) | medium |
| FixMatch with ViT-S | 45 runs | low–medium |

## 4. Points to discuss rather than apply

- **W1 style list:** several "fixes" ("Firstly", "We underline that", "with the aim to") are the author's own style (paper/STYLE.md, derived from the author's papers): author's choice.
- M3.2 leave-one-dataset-out tuning: heavy; a limitation sentence may suffice.
- "Make λ = 0 / β = 0 the default": a method change — research decision for the author (see the CE fine-tuning finding above).
- Cutting the roadmap paragraph: optional.
