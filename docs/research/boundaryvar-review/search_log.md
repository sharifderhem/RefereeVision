# Search and screening log

All searches were executed through public-web discovery on **2026-12-12**, followed by primary-source verification. Counts are returned result appearances screened at title/snippet level, including duplicates and irrelevant results; they are not database-wide coverage or citation counts.

Across four recorded workstream logs, **167 queries returned 1,736 screened appearances**. Only queries preserved in this log are counted. Each workstream included ten records before de-duplication; the combined evidence table contains 33 unique records. Primary verification used arXiv, CVF, NeurIPS Proceedings, PMLR, JMLR, publisher pages, OpenReview, official challenge reports, official repositories, and official SoccerNet/StatsBomb documentation. Backward/forward citation chasing was used where publicly exposed. No test artifacts were accessed.

## Workstream 1: referee systems

55 recorded queries; 430 appearances; ten included records. Sources included arXiv, CVF, SoccerNet reports/repositories, Springer, ACM, IEICE, PubMed/PMC, Crossref, and OpenReview.

```text
SoccerNet MVFouls VARS arXiv 2304.04617 — 8
extended VARS arXiv 2407.12483 multi view foul recognition — 5
SoccerNet 2024 video assistant referee challenge MVFouls winning system — 8
SoccerNet 2025 video assistant referee challenge MVFouls system — 8
multi-view foul classification severity referee subjectivity MVFouls architecture — 8
site:openaccess.thecvf.com SoccerNet MVFouls VARS — 5
site:arxiv.org SoccerNet 2025 challenge referee foul recognition — 10
video assistant referee calibrated uncertainty human review foul classification — 10
X-VARS multimodal large language model football referee decisions arXiv 2024 — 10
MatchVision foul recognition SoccerNet MVFouls CVPR 2025 — 10
"A Multi-View Foul Recognition in Soccer Through a Mamba-Based" — 10
"CAS-FD" "Contact-Aware Temporal Sampling" — 10
"SoccerNet-FoulRet" referee 2026 — 10
"Multi-Agent System for Automated Soccer Refereeing" — 10
MVFouls calibration abstention uncertainty severity borderline candidate set — 10
"Towards AI-Powered Video Assistant Referee System" DOI 10.1007 — 10
MatchVision GitHub Towards Universal Soccer Video Understanding code — 10
site:arxiv.org/html/2304.04617 "Single-view" "multi-view" "Number of views" — 0
site:arxiv.org/html/2404.06332 X-VARS "Table 4" "0.62" — 1
site:scitepress.org/publishedPapers/2025/136825 S-amba results balanced accuracy — 0
site:arxiv.org/html/2610.09742 FoulRet inter annotator agreement — 0
site:arxiv.org/html/2608.17060 CAS-FD test macro F1 split seeds — 0
M2VFCN SoccerNet 2024 GitHub Jing Zhang Xinyu Liu — 10
UniBW Munich VIS SoccerNet 2025 MVFoul GitHub Habel TAdaFormer — 10
MVFouls "calibration" OR "calibrated" OR "abstention" OR "selective prediction" — 6
MVFouls "view subset" OR "view disagreement" OR "leave-one-out" — 1
SoccerNet MVFouls 2026 foul classification architecture — 10
"SoccerNet-MVFoul" "borderline" learning — 10
"SoccerNet-MVFouls" human review uncertainty — 10
"A deep learning-based multi-modal fusion framework for football foul recognition" calibration code — 10
"Decomposing Vision-Language Model Instability in Football Officiating" — 10
"Multi-View Soccer Foul Recognition Using Spatial-Temporal Query" — 10
"s41598-026-58030-y" PMC — 10
"Multi-View Soccer Foul Recognition Using Spatial-Temporal Query Network" accuracy code — 10
"A Referee That Cannot Repeat Its Call" accuracy cross-view — 10
"A Referee That Cannot Repeat Its Call" "actions" — 10
"A Referee That Cannot Repeat Its Call" "accuracy" — 10
"A Referee That Cannot Repeat Its Call" "calibration" — 10
"A Referee That Cannot Repeat Its Call" "code" — 10
"A Referee That Cannot Repeat Its Call" "temperature" — 10
"A Referee That Cannot Repeat Its Call" "test" — 10
"A Referee That Cannot Repeat Its Call" "severity" — 10
site:pmc.ncbi.nlm.nih.gov/articles/PMC13578331 "calibration" — 0
site:pmc.ncbi.nlm.nih.gov/articles/PMC13578331 "Data availability" — 0
site:pmc.ncbi.nlm.nih.gov/articles/PMC13578331 "human review" "risk" — 0
site:openreview.net/pdf?id=UnYJS5eF8g "411" "100" — 10
site:openreview.net/pdf?id=UnYJS5eF8g "github" — 10
"2025EDL8056" DOI — 0
"STQNet" "github" foul — 10
"SoccerNet 2024 Challenges Results" DOI arXiv — 10
"SoccerNet 2025 Challenges Results" DOI arXiv — 10
"VARS: Video Assistant Referee System" "10.1109" — 10
"Towards Universal Soccer Video Understanding" "10.1109" — 10
"X-VARS" "10.1109/CVPRW63382.2024.00332" — 10
"A Referee That Cannot Repeat Its Call" "10.1145/3841455.3841532" — 10
```

## Workstream 2: ambiguous-label objectives

42 queries; 408 appearances; 16 unique papers received full-text review; ten included records. Every query returned ten entries except query 4 (8) and query 37 (0). Backward citation chasing connected recent PLL work to Jin–Ghahramani and Cour et al.; ordinal work led to interval-label literature.

```text
1. partial label learning candidate set loss
2. imprecise label learning candidate sets 2305.12715
3. superset learning cross entropy candidate mass
4. ambiguous ordinal labels severity video classification
5. "partial label" "sum" "probabilities" "cross-entropy" candidate set
6. "candidate set" "probability mass" "partial-label"
7. "partial-label" "log" "sum" "candidate labels" loss
8. "superset label learning" "log" "sum" loss
9. "What Makes Partial-Label Learning Algorithms Effective?" arxiv
10. "Minimum commitment Loss" semantic segmentation partial labels arxiv
11. "Provably Consistent Partial-Label Learning" arxiv
12. "Learning from Partial Labels" Cour Sapp Taskar JMLR
13. Jin Ghahramani "Learning with Multiple Labels" 2003 pdf
14. "Ordinal conformal partial-label prediction for medical image grading"
15. "partial-label learning" ordinal classification candidate sets
16. "ordinal" "candidate label set" partial label
17. "severity" "partial-label learning" candidate sets
18. "hierarchical" "partial-label" "probability" loss candidate labels
19. "Deep Ordinal Partial-Label Learning for Cost-Effective Small"
20. "Ordinal Conformal Partial-Label" arxiv
21. V-shaped interval insensitive loss ordinal classification partially annotated examples 2016
22. site:proceedings.neurips.cc "Learning with Multiple Labels" "Jin"
23. "Structured prediction with partial labelling through the infimum loss"
24. "Learning from Interval Targets" "partial" "cross entropy"
25. SoccerNet MVFouls "partial label" severity candidate set
26. VARS foul severity "partial-label learning"
27. football referee "candidate-set" loss severity
28. MVFouls ambiguous severity labels loss offence sanction
29. "SoccerNet" "imprecise label" OR "partial-label"
30. "What Makes Partial-Label Learning Algorithms Effective?" BibTeX 2024
31. "On the Robustness of Average Losses for Partial-Label Learning" DOI
32. "Proper losses for learning from partial labels"
33. "minimum commitment" loss partial labels Grandvalet Bengio
34. partial label "maximum likelihood loss" "sum" probabilities Jin Ghahramani
35. partial label "set-mass" loss
36. "partial label" "logarithmic loss" candidate set
37. site:proceedings.neurips.cc/paper/2002/hash/653ac11ca60b3e021a8c609c7198acfc "Learning with Multiple Labels"
38. "Imprecise Label Learning" "NeurIPS 2024" BibTeX
39. "Deep Ordinal Partial-Label Learning" "Jensen" "one-hot"
40. "Ordinal conformal partial-label prediction" objective candidate set mass
41. "Deep Ordinal Partial-Label Learning" "candidate" "loss"
42. "Proper losses for learning from partial labels" "cross entropy"
```

## Workstream 3: calibration and human review

38 queries; 556 appearances; ten included records. Secondary reviews, generic applications, and records without verifiable primary claims were excluded.

```text
[01] n=20 | "On Calibration of Modern Neural Networks" temperature scaling expected calibration error code
[02] n=20 | "SelectiveNet" integrated reject option coverage risk code ICML 2019
[03] n=20 | "VARS" "Video Assistant Referee" human referees accuracy 2023
[04] n=20 | "human-in-the-loop" "referee" AI football decision support
[05] n=12 | ordinal severity classification deep learning CORAL rank consistent code MAE QWK
[06] n=8  | video assistant referee calibrated uncertainty abstention human review SoccerNet
[07] n=20 | "Selective Classification for Deep Neural Networks" risk coverage guarantee validation set code
[08] n=15 | "Rank consistent ordinal regression" CORAL MAE MORPH AFAD CACD exact results
[09] n=19 | AI sports referee human AI decision support experiment uncertainty abstention football foul classification
[10] n=20 | "Time added on" "multiple AI teammates" referee authors
[11] n=20 | football referee "human-AI" decision-making foul experiment
[12] n=20 | sports referee AI "uncertainty" "human-in-the-loop" decision support system
[13] n=6  | SoccerNet MVFouls calibration ECE abstention risk coverage ordinal severity
[14] n=20 | "Measuring Calibration in Deep Learning" classwise adaptive ECE code NeurIPS 2019
[15] n=1  | site:arxiv.org/abs/2407.12483 "Towards AI-Powered"
[16] n=12 | Guo Pleiss Sun Weinberger temperature scaling official GitHub gpleiss
[17] n=20 | "Measuring Calibration in Deep Learning" "github.com" "code"
[18] n=12 | "calibration" "abstention" multi-class classifiers risk coverage 2026 AAAI Bhattacharya
[19] n=7  | ordinal classification "MVFouls" severity foul
[20] n=20 | "selective prediction" "sports" referee video classification
[21] n=11 | "calibrated" "SoccerNet-MVFouls"
[22] n=10 | "Faster, more accurate?" "1632326" code availability ChatGPT OpenPose protocol 177 241
[23] n=20 | "Towards AI-Powered Video Assistant Referee System" Sports Engineering DOI
[24] n=20 | "Time added on" "multiple AI teammates" DOI pages
[25] n=20 | "Measuring Calibration in Deep Learning" "pages" CVPR Workshops 2019
[26] n=1  | site:proceedings.mlr.press/v97/geifman19a SelectiveNet pages 2151 2159
[27] n=0  | site:proceedings.neurips.cc/paper/2017 "Selective Classification for Deep Neural Networks" 4878
[28] n=20 | "Time added on" Low Cox King McLean Baber Salmon 2026 pages
[29] n=20 | "Measuring Calibration in Deep Learning" "pages" CVPR Workshops 2019
[30] n=1  | site:link.springer.com/chapter/10.1007/978-3-031-95911-0_21 "Towards an AI-Powered"
[31] n=20 | "Selective Classification for Deep Neural Networks" "4878–4887"
[32] n=20 | "Rank consistent ordinal regression" "S016786552030413X"
[33] n=6  | site:frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1632326 "Faster, more accurate?" code availability
[34] n=20 | "Refereeing the sport of squash with a machine learning system" confidence human review
[35] n=5  | "Refereeing the Sport of Squash" calibration abstention accuracy
[36] n=20 | "Refereeing the Sport of Squash" code dataset GitHub
[37] n=10 | Nixon Dusenberry Jerfel calibration "google-research" "calibration" github
[38] n=20 | "Measuring Calibration in Deep Learning" "github.com/google"
```

## Workstream 4: views and event acquisition

32 queries; 342 appearances; ten included records. Primary verification included official StatsBomb schema/terms and SoccerNet access documentation. The VLM instability paper had access-limited full text; its verification limits remain explicit in `evidence.csv`.

```text
1 | 19 | SoccerNet MVFouls multi-view subset leave one out camera views foul classification
2 | 13 | camera view disagreement uncertainty foul recognition multi-view referee
3 | 5 | SoccerNet event metadata automatic annotation referee decisions StatsBomb fouls dataset video
4 | 2 | site:statsbomb.com open data events specification foul committed referee decision Public Data User Agreement
5 | 11 | "SoccerNet-MVFouls" "views" "ablation"
6 | 19 | "VARS" "number of views" foul classification
7 | 14 | "SoccerNet-MVFoul" "camera views" performance live replay
8 | 9 | "Decomposing Vision-Language Model Instability in Football Officiating"
9 | 16 | multi-view foul recognition view disagreement uncertainty SoccerNet per-view predictions
10 | 6 | SoccerNet MVFouls leave-one-out view subset analysis
11 | 0 | site:github.com/statsbomb/open-data "Foul Committed" "Open Data"
12 | 2 | site:github.com/statsbomb/open-data "StatsBomb Public Data User Agreement"
13 | 2 | site:statsbomb.com "Open Data" "Attribution" agreement
14 | 4 | site:soccer-net.org terms dataset video copyright SoccerNet MVFouls
15 | 1 | site:github.com/SoccerNet/sn-mvfoul license NDA video dataset
16 | 19 | StatsBomb Public Data User Agreement PDF
17 | 16 | StatsBomb Open Data Specification foul committed card advantage timestamp related_events
18 | 24 | "A Referee That Cannot Repeat Its Call" view disagreement
19 | 7 | Noworolnik Jaworek-Korjakowska 2026 football officiating instability arxiv
20 | 10 | site:openreview.net/pdf?id=UnYJS5eF8g "cross-view"
21 | 7 | site:openreview.net/pdf?id=UnYJS5eF8g "identical-input" "view"
22 | 11 | site:openreview.net/pdf?id=UnYJS5eF8g "results" "disagreement"
23 | 11 | SoccerNet-v2 holistic understanding broadcast soccer videos fouls cards replay grounding annotations 2021
24 | 5 | SoccerNet MVFouls automatic event extraction StatsBomb referee decision metadata dataset
25 | 14 | automatic football foul event dataset referee decisions event data video synchronization
26 | 5 | StatsBomb event data synchronized video automatic timestamp football clips fouls
27 | 20 | "Towards AI-Powered Video Assistant Referee System" DOI Sports Engineering
28 | 19 | "SoccerNet-v2" DOI 2021 Deliège
29 | 21 | "A Referee That Cannot Repeat Its Call" code GitHub
30 | 10 | site:openreview.net/pdf?id=UnYJS5eF8g "validation" "actions"
31 | 10 | site:openreview.net/pdf?id=UnYJS5eF8g "subset" "test"
32 | 10 | site:openreview.net/pdf?id=UnYJS5eF8g "calibration" "consistency"
```
