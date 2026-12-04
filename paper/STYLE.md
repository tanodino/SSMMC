# Writing style guide (from the author's previous papers, papers/own/)

Reference samples, most representative first: SHeDD (arXiv 2024, LNCS format, closest to ECML-PKDD), DisCoM-KD (2024,
first author), conDetSEC (Neurocomputing 2023, first author); then M3SPADA (TGRS 2023), HEADS (MLJ 2026),
CroCoMAE (2026, AI-edited per its acknowledgment: least reliable sample). "Core style" = shared by SHeDD, DisCoM-KD,
conDetSEC and at least one other paper.

## 1. Spelling, person, tense
- American spelling, -ize verbs, but **"labelled" / "unlabelled"** (confirmed by the author 2026-11-28); one
  consistent choice throughout.
- "we", "our framework", "our proposal"; the method is a **framework**.
- Present tense in intro / related work / method / results; past or present in the setup; present perfect in the
  conclusion ("In this paper we have presented ...", "The evaluation ... has demonstrated ...").

## 2. Abstract (one paragraph, ~170-250 words, NO numbers)
1. broad context ("Huge amount of data are nowadays produced by ..."); 2. harder setting / limitation ("While this
setting already poses challenges ..., an even more complex scenario arises when ..."); 3. proposal with acronym
expanded ("here we introduce X (expansion) an end-to-end neural framework tailored to ..."); 4. mechanism in 2-3
sentences ("To this end, X ...", "Additionally, X adopts ..."); 5. qualitative evaluation claim ("Empirical
evaluations on three ... benchmarks ... demonstrate the quality of X compared to both baseline and state-of-the-art
competing approaches"); 6. "Our code is publicly available here." (link; anonymised for review).

## 3. Introduction
- Sweeping opening on the field ("Nowadays, ...", "The modern landscape is characterized by ...", "When it comes to
  real-world applications of machine learning, disposing of a vast amount of labelled samples remains a major issue").
- Funnel: general problem -> named setting with acronym -> gap with "However"/"Nevertheless" + "strong assumption".
- Proposal: "With the aim to address ..., in this research work we introduce a new end-to-end deep learning framework
  especially tailored to ...", one mechanism paragraph, one-sentence evaluation preview.
- Contributions: "In summary, the contributions of our work are the following:" + 3 bullets, noun phrases ending
  with ";" ("A novel ... framework based on ...; An alternative ... strategy that ...; An extensive comparison ...").
- Ends with the organisation paragraph: "The rest of the manuscript is organized as follows: ... while Section 6
  draws the conclusions."

## 4. Related work
- Title "Related Work"; by topic, general -> specific, **bold run-in headings** ("**Semi-Supervised Learning.**").
- Optional opening map: "In this section, we firstly provide a brief recap of ..., then we focus on ... and,
  finally, ...".
- Citations as subjects: "In [14], an adversarial learning paradigm is leveraged ..."; "The work in [23] decomposes".
- Each block ends with the limitation ("Despite the effectiveness demonstrated by these methods, they are especially
  designed for ..."); final positioning sentence ("In this work we propose a different framework for ... based on").

## 5. Method
- Title "Proposed Method" / "Method"; subsections such as Notation and Definitions, Training losses, Training
  procedure, Implementation details.
- Opens on the overview figure: "The proposed architecture, depicted in Figure 1, consists of two independent
  branches, one for each modality ...".
- Notation: calligraphic sets with set-builder notation, e.g. $\mathcal{L} := \{(x_1^{(i)}, x_2^{(i)}, y^{(i)})\}_{i=1}^{N_l}$,
  $\mathcal{U}$; modalities $M_1, M_2$; embeddings $z$ with word superscripts; encoders $g$; classifiers $f_{cl}$;
  losses $\mathcal{L}_{cl}$, $\mathcal{L}_{\perp}$ ... with short subscripts, CE$(\cdot,\cdot)$; data a loss applies to
  as superscript set.
- Losses one at a time ("The first term is directly related to the downstream classification task ... The second
  term has the goal to ..."), equation after a colon, then "where ..."; total loss "defined as the sum of all the
  previous terms".
- Algorithm box for the training procedure, referenced by line numbers ("(lines 4 and 5)").
- Long explanatory figure captions naming each part and stating what is kept at inference time.
- Method name: mixed-case acronym expanded at first use, introduced with "named"/"namely"; title pattern
  "Acronym: Task via Mechanism and Mechanism".

## 6. Experiments
- Title "Experiments" / "Experimental Evaluation"; opening: "To evaluate our framework, X, we designed an
  experimental evaluation considering three different multi-modal benchmarks ... Additionally, an ablation study ...
  is proposed to analyze the interplay between its different components."
- Blocks: Datasets, Competing Methods, Evaluation Scenarios, Experimental Settings (small-caps run-in labels in
  DisCoM-KD) -> Results -> Ablation.
- Datasets enumerated inline "i) ...; ii) ...; iii) ..."; thousands with thin space ("54\,000").
- Formulaic sentences: "to set up a fair comparison, we adopt the same backbone architecture"; "we consider the
  weighted F1-Score, subsequently referred simply as F1-Score. We repeat each experiment five times and report
  average and standard deviation results"; "Experiments are carried out on a workstation equipped with ...".
- Results dataset by dataset ("Concerning the ... benchmark", "Regarding ..."); strong wins ("systematically
  outperforms all the competing approaches", "by a notable margin", "nearly a 6-point increase in F1-Score over the
  second-best competitor"); losses conceded briefly with numbers in brackets and softened ("exception made for the
  case with ... where our proposed approach, nonetheless, still achieves comparable performance to ..."), often
  explained by the competitor's design; moderate hedging ("This suggests", "probably due to", "It is worth noting").
- Best bold, second best underlined.
- Ablation: named variants (X_noC style or "w/o $\mathcal{L}_{...}$" rows), discussion in ordinal steps ("Firstly,
  ... Secondly, ... Finally, the performed ablations indicate that X clearly benefits from all the components it is
  built on").

## 7. Conclusion
Recap ("In this study we have introduced a new framework for ..., namely X") -> mechanism in 1-2 sentences -> verdict
-> limitations and concrete future work ("Several possible future avenues can be drawn."; "In the short term, we aim
to ... In the medium term, we plan to ...").

## 8. Phrases, rhythm, punctuation
- Connectors: With the aim to, More precisely, More in detail, To this end, Here, Concerning / Regarding, Conversely,
  Furthermore, Additionally, Notably, Summing up, We underline that, It is worth noting that, Overall.
- Words: tailored, cope with, challenging setting/scenario, leverage, exploit, effectiveness, the quality of our
  proposal, benchmark, competing approaches.
- **Keep the voice but fix (confirmed by the author)** non-native constructions reviewers flag: "allows to + verb" -> "allows us to / makes it
  possible to"; "dispose of" (= have); "successively" (= subsequently); "conversely to"; "on-pair with".
- Long sentences (25-40 words) with parenthetical asides "(e.g., optical or radar)"; paragraphs of 4-8 sentences.
- "resp." construction; inline "i) ... ii) ... and iii) ..."; no Oxford comma; "e.g.," / "i.e.," with commas;
  em-dashes for asides; footnotes only for code/library details.
- Italics for method / competitor / dataset names and key terms (*end-to-end*); bold only in tables and run-in
  headings. No research questions, no summary boxes.

## 9. Typical section titles
Introduction; Related Work; Proposed Method; Experimental Evaluation (Datasets, Competing Methods, Experimental
Settings, Results, Ablation Study); Conclusion(s) (and Perspectives).

## 10. Decisions of the author for this paper (2026-11-28)
- "labelled"/"unlabelled"; fix the non-native constructions listed in Section 8; no t-SNE visualisation for now.

## 11. Addendum 2026-12-04: five more papers added by the author (papers/own/)
Reliability: TNNLS19 (SESAM, graph-based SSL) and DS19 (Ts2DEC, semi-supervised clustering), first author = MOST
reliable; CroDiNo-KD (arXiv 2505.24361, Ienco last author, LNCS) = medium; CroCoMAE new version = still AI-edited
(acknowledgment), do not imitate; CF-CBM (2310.02116, Panousis first author) = not his voice.
- Introduction openings: also a blunt one-line problem statement, then the family of methods answering it
  ("Data labeling is a time-consuming and cost-prohibitive task. To cope with this issue, semi-supervised learning
  (SSL) methods were conceived to ... by taking advantage of the abundant and rich information provided by unlabeled
  samples." TNNLS19); "Multi-modal information, such as ..., is becoming predominant in a plethora of diverse domains
  including ..." (CroDiNo-KD).
- Gap: standard pipeline as numbered steps, then "However, all these strategies suffer from the same two problems:
  i) ...; ii) ..." (DS19); "Despite the huge research efforts in ..., to the best of our knowledge, none of the previous
  works addresses ..." (TNNLS19).
- Proposal: "In this work, we tackle exactly this problem: ..." (TNNLS19); "With the aim to advance ..., we introduce X
  (...), a novel framework that goes beyond conventional ..." (CroDiNo-KD).
- Contributions: also "In summary, our contributions are threefold: (i) We introduce ...; (ii) We are the first to
  ...; (iii) We provide ..." followed by one evaluation sentence ("We validate the effectiveness of X on three ...
  benchmarks ..., demonstrating superior performance compared to recent state-of-the-art methods ..."). The
  organisation paragraph is optional (absent from DS19 / CroDiNo-KD, both LNCS): drop it if space is short.
- Related work: unheaded topic paragraphs are as typical as bold run-in headings; each paragraph opens on a definition
  ("Knowledge Distillation (KD) is the process of ...") or chronologically ("Early ... approaches ...", "In recent
  years, the advances in ... have also fostered new research in ..."). Citations as subjects ("In [23], ... is
  described."; "[2] proposes ..."; "Instead, [4] integrates ..."; "In a very recent work [21], ... is proposed.").
  Limitations are mostly stated in the introduction; the final positioning sentence names the closest work ("Our
  approach is also based on X, but, contrary to [21], it ..."; "Inspired by this pioneering work, we further extend
  this research path to ...").
- Semi-supervised framing: label cost stated bluntly; scarce labels "not sufficient for driving a supervised task.
  Still, it can be helpful in guiding a semi-supervised learning process" (DS19); unlabelled data = "abundant and rich
  information"; realistic scenario = "only very few examples ... per class" (fits our 5-label setting); motif
  "injecting as soon as possible the label information" / "incorporating semi-supervision earlier in the process".
- Extra connectors: "To this purpose", "Differently from ...", "contrary to [x]", "In a nutshell", "It is out of the
  scope of this work", "w.r.t.". Keep fixing the non-native ones: "successively" (very frequent), "conversely to",
  "We remind that" -> "We recall that".
- Spelling: the new papers use "labeled"; the author's decision for this paper stays "labelled".
