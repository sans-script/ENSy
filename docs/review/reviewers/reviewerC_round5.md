# Reviewer C, round 5: does the text say what the data say?

Reviewed: branch `dev` at `d6a41be` (DOCS.pdf of 24 December 2026, 33 pages).
Focus: framing, agreement between prose and results, consistency across the
paper, README.md, docs/CONTINUE.md and docs/AUDIT.md section 13, readability.

Commands run (from the repo root, `/home/claude/venv312/bin/python`):

- `docs/check_claims.py`: 0 failed checks.
- `docs/confirmatory.py --hash cd8ff9c81179`: C1 28/36, C2 30/36 (partly
  supported), C3 6/6 (supported); exceptions as listed in Finding 1.
- `docs/confirmatory.py --hash 37ad3d560734`: C1 34/36, C2 22/36, C3 6/6.
- `scripts/r_nx_tail.py`: null SD of R_NX 0.0022 to 0.0034 at K = 108 ... 430;
  AUC weight above N/2 0.103, from K = 400 0.011.
- Ad hoc readers of `results/{main,sensitivity,resampling}_{37ad3d560734,cd8ff9c81179}.json`
  (scripts in `/tmp/rc_check.py`, `/tmp/rc_check2.py` and inline; outputs quoted
  below), plus `docs/update_results.py::_ordered` for the model-comparison rule.
- `pdftotext docs/DOCS.pdf` and `pdftoppm -r 70 -f 11 -l 15` (pages 11 to 15 viewed).

No external source was needed: every finding below is about the paper against
its own result files.

## 1. Verdict: minor revision

The reframing works. Title, abstract, introduction, contributions, the
confirmatory subsection and the conclusion now treat the geometry of the
embedding spaces as the object and ENSy as the instrument; H1/H2/H3 are gone
from the paper and the README; the confirmatory table is easy to find (Table VI,
Section VI-B) and its numbers match `confirmatory.py` exactly. The problems are
textual, but some are substantive: one wrong number in the abstract; several
statements in Results VI-C to VI-F and in the Discussion that come from the
exploratory sample alone are written as general findings, and some of them do
not hold on the confirmatory sample, whose results are already in `results/`;
"confirmed" is used where the protocol's outcome is "partly supported"; and the
confirmatory model comparison, already computed, is not reported. No analysis
needs to be redone. Every fix below is a change of wording or one added sentence
or caption.

## 2. Findings

### Finding 1 (major). The abstract's "half of the exceptions in GPT-2" is wrong

- Location: abstract, DOCS.tex l. 75.
- What is wrong: the C2 exceptions on the confirmatory sample are 6 cells:
  ρ_D in gpt2/tsne, gpt2/tsne_p30, gpt2/umap, smollm2/tsne_p30, bloom/tsne_p30, and
  R_NX(108) in gpt2/umap. Four of the six are GPT-2: two thirds, not half. Counted
  as distinct model × configuration pairs it is 3 of 5. "Half" is not true either way.
- Evidence: `confirmatory.py --hash cd8ff9c81179` output, "C2_rho_D: not met in
  gpt2/tsne, gpt2/tsne_p30, gpt2/umap, smollm2/tsne_p30, bloom/tsne_p30;
  C2_R_NX_Kg: not met in gpt2/umap". `check_claims.py` passes because it does not
  check this phrase.
- Fix: "... better in 30 of 36 cells, four of the six exceptions in GPT-2
  (partly supported)". Add a check to `check_claims.py`.

### Finding 2 (major). Exploratory-only statements read as general, and some do not replicate on the confirmatory sample

- Location: Section VI-C to VI-F (l. 1244 to 1770), Fig. 5 caption (l. 1329),
  Discussion (l. 2074 to 2175).
- What is wrong: after Section VI-B, nothing tells the reader that VI-C onwards,
  Tables IX to XXIV and Fig. 5 are on the exploratory (PTB) sample. Only Table
  "intervals" carries the label (l. 1446). PROTOCOL.md §6 says that on the
  confirmatory sample these analyses "are reported as a replication of the
  exploratory findings where they apply". The main, sensitivity (with 2-D) and
  resampling results of that sample exist, but the paper does not use them for
  this. Read against them, these statements hold on PTB only:

  | Statement (line) | PTB | Brown (`*_cd8ff9c81179.json`) |
  |---|---|---|
  | "Isomap or PCA the highest R_NX(100) in all six" (l. 1369; Discussion l. 2076; README finding 1) | Isomap 5, PCA 1 | **UMAP in GPT-2**, PCA 5, Isomap 0 |
  | UMAP's lead "ending between K = 51 and 87" (l. 1370, 2077) | 51 to 87 | 53 to **109** (GPT-2) |
  | "Perplexity 5 is intrusive in two dimensions in all six models and seeds" (l. 1722) | +0.001 to +0.023 | **GPT-2 −0.008 to −0.002, OLMo −0.013 to −0.005** (all seeds negative); Qwen, SmolLM2, BLOOM ranges include zero |
  | 2-D p30 extrusive "in four models" (l. 1728; README finding 2) | 4 | 5 (all but Gemma) |
  | "the 2-D range of Q_NX(10) lies below the 3-D range in all 18" (l. 1720) | 18/18 | 16/18 |
  | A_sep of p30 higher in 2-D beyond seed ranges "in all six" (l. 1735) | 6 | 4 |
  | p5 sign "not robust in Gemma" (l. 2086; README finding 2) | Gemma −0.006 to +0.006 | Gemma +0.005 to +0.016 (robust); **GPT-2 −0.001 to +0.005 and SmolLM2 −0.008 to +0.002** include zero |
  | B_TC at p30 "close to zero or slightly positive (−0.002 to +0.029)" (l. 2131) | as stated | −0.025 to +0.013, four of six negative (Table VII) |
  | "PCA reverses local density ... negative in all six models" (l. 2171, with the practical advice that follows) | −0.593 to −0.070 | **Gemma +0.171**; others −0.662 to −0.401 |

  (Script outputs: `rc_check.py`, `rc_check2.py` and the density reader; values
  are seed min to max from `sensitivity_*.json`, or canonical from `main_*.json`.)
- Fix: (a) open Section VI-C with "Sections VI-C to VI-I use the exploratory
  sample; where the confirmatory sample was also run (main matrix, five seeds in 3-D
  and 2-D, resampling), a statement that does not hold there is marked." (b) Add
  "(exploratory sample)" to the captions of Tables IX to XXIV and Fig. 5. (c) In the
  Discussion, rewrite each statement above as sample-bound, for example:
  "t-SNE preserves the first few neighbours and UMAP the neighbourhoods of about
  10 to 50 words on both samples; at K = 100 Isomap or PCA leads in every model of
  the exploratory sample, and PCA in five of six of the confirmatory one (UMAP in
  GPT-2)." "The Spearman density correlation of PCA is negative in all six models
  of the exploratory sample and in five of six of the confirmatory one (Gemma
  +0.171)." Report the 2-D p5 sign as "intrusive on the exploratory sample,
  extrusive in GPT-2 and OLMo on the confirmatory one: the sign at perplexity 5 is
  not a stable property". The same applies to README findings 1 and 2.

### Finding 3 (major). "Confirmed" where the protocol's outcome is "partly supported"

- Location: l. 1106 to 1107 ("so it confirms the claims for nouns and verbs");
  l. 2225 ("the hypothesis is therefore confirmed for content words"); README §15
  ("so the hypothesis is confirmed for content words").
- What is wrong: by PROTOCOL.md §3, C1 and C2 are *partly supported*. Only C3 is
  supported. "Confirms/confirmed" claims more than the frozen criteria give, which is
  exactly what a pre-registered design is meant to prevent.
- Fix: l. 1106: "The confirmatory sample has no function words, so its outcome
  applies to nouns and verbs." l. 2225: "... so the confirmatory outcome (C1 and C2
  partly supported, C3 supported) concerns content words, and its application to
  function words rests on the exploratory sample." README §15 likewise.

### Finding 4 (major). The confirmatory model comparison is computed but not reported; the abstract's "few differences pass" is from one sample

- Location: abstract l. 83 to 86; Discussion l. 2111 to 2125; Limitations l. 2246.
- What is wrong: `resampling_cd8ff9c81179.json` under the paper's own rule
  (`update_results._ordered`, 2.935 SD and 2.935 jackknife SE) states **16 of 75**
  differences by Q_NX(10) (PTB: 7), **23** by M_T (PTB: 9), 0 by B_NX. Fifteen of the
  16 place Gemma or BLOOM below another model under t-SNE or UMAP. The 16th is OLMo
  above SmolLM2 under PCA. The paper reports only the PTB counts. The replication
  makes the Gemma/BLOOM statement stronger, and leaving it out hides a replicated
  finding. "Few differences pass" also reads differently with 16 of 75.
- Evidence: inline run importing `_ordered`. Q_NX pairs stated on Brown:
  gpt2>gemma, qwen>gemma, olmo>gemma, smollm2>gemma, olmo>bloom (t-SNE p5);
  gpt2>gemma, gpt2>bloom, qwen>gemma, olmo>gemma, smollm2>gemma (p30);
  gpt2>gemma, qwen>gemma, qwen>bloom, olmo>gemma, smollm2>gemma (UMAP);
  olmo>smollm2 (PCA). Point estimates: Gemma and BLOOM have the lowest Q_NX under
  all four nonlinear configurations on Brown too (Table VII), and the mean cosine
  order is the same (Gemma 0.778, BLOOM 0.312, GPT-2 0.251; `original_space`).
- Fix: Discussion: "... although only seven comparisons between models pass the
  decision rule on the exploratory sample, all of them placing one of these two
  below another model; on the confirmatory sample 16 pass, 15 of them of the same
  kind." Add the same to the abstract ("... although few differences between models
  pass a conservative rule on the first sample (7 of 75) and more on the second (16
  of 75), almost all of them of this kind") and to Limitations l. 2246.

### Finding 5 (major). C2 compares PCA only with t-SNE and UMAP; the conclusion reads as "PCA is the best guide to global structure"

- Location: conclusion l. 2285 to 2287; abstract l. 74 to 75; Discussion l. 2143 to 2149.
- What is wrong: the protocol leaves Isomap out of C2, which is legitimate. But
  `confirmatory.py`'s own C3 table shows the best configuration by ρ_D is Isomap in
  GPT-2, Qwen, SmolLM2 (both samples) and OLMo (PTB), and t-SNE p30 in BLOOM (both).
  By R_NX(108) the best is Isomap in 5 of 6 on PTB. "PCA keeps more large-scale
  structure in most cells" is true against t-SNE and UMAP. A board member will read
  it as a statement about linear against non-linear methods in general, and the
  data do not support that reading.
- Fix: conclusion: "... PCA keeps more large-scale structure than t-SNE and UMAP in
  most cells, with GPT-2 the clearest exception (Isomap, a non-linear method
  outside the claim, keeps the order of all distances best in three or four of the
  six models), ..." Add one sentence in the Discussion after l. 2149.

### Finding 6 (major). "No comparison in this paper uses K above 108" is not literally true

- Location: l. 1403 to 1405; README caption under Fig. "curves" (l. 184).
- What is wrong: AUC_lnK sums R_NX up to K = N − 2. It is one of the five C3
  measures and it decides "t-SNE at perplexity 30 is highest at the canonical seed",
  "UMAP has a lower area than p30 in all six" (E2) and the 2-D statements. The text
  itself says K > N/2 carries 10% of the AUC weight (`r_nx_tail.py`: 0.103).
- Fix: "No comparison in this paper is made at a single K above ⌊N/4⌋ = 108; the
  area AUC_lnK includes every K, with 10 % of its weight above N/2 and 1 % from
  K = 400." Same in README.

### Finding 7 (minor). The C1/C2 counts hinge on cells decided by margins far below the sampling error

- Location: Section VI-B (l. 1084 to 1107), Table VI.
- Evidence: 8 of the 72 confirmatory cells are decided by less than 0.01: C1
  continuity GPT-2 p5 −0.0017, BLOOM p5 −0.0082, BLOOM p30 +0.0079; C1 trustworthiness
  OLMo p5 +0.0086; C2 ρ_D GPT-2 p5 +0.0022 (fails), Qwen p30, BLOOM p5; R_NX(108) GPT-2
  UMAP +0.0009 (fails). The M_T interval half-widths are 0.016 to 0.046 (Table VIII).
- Why it matters: the outcome *labels* are robust (every count is far above half),
  but the exact counts (28, 30) and the named exceptions are not. The protocol
  rightly keeps intervals out of the decision, but the reader should be told.
- Fix, after "C3 is supported" (l. 1098): "Eight of the 72 cells are decided by
  less than 0.01, well inside the intervals of Table VIII, so the counts and the
  named exceptions could change with another sample of words; the outcomes, at
  least half of the cells in every case, would not."

### Finding 8 (minor). "Fewer but larger in rank": correct, but the step is not shown

- Location: l. 2139 to 2143.
- Check: the number of hard intrusions is Σ_{k>K, l≤K} q_kl = NK(1 − Q_NX(K)). A
  higher Q_NX (true in every model, configuration and seed of both samples; smallest
  margin of the t-SNE seed minimum over PCA +0.111, Gemma p30, Brown) with a lower
  M_T therefore means fewer intrusions with a larger *mean* rank excess. The same
  holds for extrusions and M_C. The claim is right.
- Fix: "... so its errors are fewer but, on average, farther in rank (the number of
  hard intrusions is NK(1 − Q_NX)), which trustworthiness and continuity weight."

### Finding 9 (minor). Fig. 5 caption and bands

- Location: l. 1329 (PDF p. 13).
- What is wrong: (a) the figure has four rows (R_NX, B_NX for GPT-2/Qwen/Gemma, then
  for OLMo/SmolLM2/BLOOM), so "(top) ... (bottom)" is wrong; the README caption
  ("two rows per group of three models") is right. (b) The t-SNE p30 seed band is
  grey, the same as the "grey band" of random layouts; on the rendered page the
  large grey regions around the p30 dip are easily taken for the random band. (c)
  The random band is the SD of B_NX(10) drawn across all K. (d) The sample is not named.
- Fix: "Rows 1 and 3: R_NX(K); rows 2 and 4: B_NX(K), for K = 1 to N − 2 on a log
  scale (exploratory sample). Shaded bands: range over five seeds, in the colour of
  each configuration (dark grey for t-SNE at perplexity 30). Light grey horizontal
  band: ±2 SD of B_NX(10) over i.i.d. random layouts, drawn at every K for
  reference." Better: change the p30 colour or the random-band colour.

### Finding 10 (minor). Dataset table: the 432 excluded words do not add up

- Location: Table IV (dataset), l. 609 to 610.
- Evidence: `dataset_brown.json` counts: 33,189 − 3 − 282 − 7,661 = 25,243, and the
  table's "Remaining" is 24,823. So 420 words were removed by the exclusion, not 432.
  `ensy/dataset.py` l. 227 to 231 removes the exploratory words after
  disambiguation, and 12 of them were already gone (tie or majority outside the
  partition). The PTB column adds up (7,295 − 7 − 78 − 1,418 = 5,792). Overlap of
  the two item lists checked: 0 words.
- Fix: cell "432 (420 still present)" or a footnote.

### Finding 11 (minor). Small framing leftovers

- l. 230 "ENSy studies exclusively the static input-embedding matrix": "This study
  uses only the static input-embedding matrix ...". l. 1275 "ENSy observes the same
  property": "The same property appears here as neighbourhood structure ...".
- l. 1101 to 1102 "The two samples agree in direction" is vague: "Both samples give
  the same outcome for every claim".
- Section V (ENSy instrument) plus Appendices C to F (API, keyboard, gamepad), and
  the gamepad text opening "Scope and limitations" (l. 2207 to 2212), give the
  software a weight out of proportion in a paper about embedding geometry. Suggest
  moving the gamepad sentence to the end of the limitations, and the API, keyboard
  and gamepad appendices to the README (the README already has them).
- Limitations "Reproducibility" (l. 2255 to 2261) lists the processors of the
  23 December run only; Section IV-E (l. 824 to 828) also reports the 24 December run
  (66 layouts, EPYC 9V74, Xeon 6975P-C). Mention it there too.
- l. 1436 to 1439: on Brown the B_NX interval also excludes zero for Isomap in Qwen
  and OLMo (Table VIII; check_claims lists them). Mention it, as AUDIT §13 does.

### Finding 12 (minor). README and companion documents

- README l. 172: "(Table II of the paper)" for the PCA variance. In the PDF, Table II
  is the model checkpoints and the PCA variance is in **Table IX** (order from
  `pdftotext`: VI hypothesis, VII main-brown, VIII intervals-brown, IX original spaces).
  (`docs/DOCS.aux` is stale, 23 Dec, and gives other numbers. It should not be used
  to check references.)
- README l. 178: "The 36 saved layouts ... bit-identical": now 66, including the 30
  confirmatory layouts (paper l. 825 to 828, AUDIT §13).
- README finding 4: "lifts Gemma to second". From `robustness_37ad3d560734.json`
  (centred, mean Q_NX), Gemma is second under p30 and UMAP but fourth under p5, and
  these are point estimates. Write "to second under t-SNE p30 and UMAP (point
  estimates)". "Projected least faithfully" is wider than the measure: write "keep
  the fewest neighbours".
- docs/AUDIT.md §1 (l. 25 to 27) and the traceability matrix (l. 54), which README §2
  links to as "the full traceability matrix", still say "Stated (H1–H3)" and
  "Theoretical section on real and complex Hilbert spaces". The header note says
  sections 1 to 10 are historical, but a reader who follows the README link lands on
  the matrix. Add a row "Hypothesis of the proposal: C1 to C3, PROTOCOL.md,
  confirmatory.py (see §13)" and mark the H1–H3 row as superseded.
- Section references checked and correct: README "Sections VI and VII" (VI Results,
  VII Discussion), README and AUDIT "Section VI-D" (Neighbourhood preservation across
  scales, which holds the end-of-curves paragraph). CONTINUE.md matches the paper
  and AUDIT §13 (C1 28/36, C2 30/36, C3; hashes; open items).

### Finding 13 (minor). README math leftovers

All the co-ranking notation is now in `$...$`. Remaining raw notation outside code
blocks: l. 39 "K = 10" inside the HTML `<em>` caption (Markdown math is not
processed in HTML blocks: use `<i>K</i> = 10`); bare "K" in l. 108, 131, 253, 296,
394 (`$K$`); "L2" in l. 150, 168, 232 (`$L_2$`); "k-NN"/"kNN" in l. 74 and 413
(`$k$-NN`). l. 287 "L2" is the gamepad button and should stay.

## 3. Checked and found correct

- Table VI equals `confirmatory.py` on both hashes, and the text of VI-B names exactly
  the failing cells (C1: Gemma p5/p30 for M_T; GPT-2 p5, BLOOM p5, Gemma p5/p30,
  OLMo p5/p30 for M_C; C2 as in Finding 1). "Every exception being t-SNE" and "UMAP
  exceeds PCA on both measures in all six models" are true. On PTB the C1 exceptions
  are Gemma t-SNE only, so "without exception for UMAP" holds on both samples.
- "t-SNE still keeps more of the ten nearest neighbours than PCA in every model and
  configuration of both samples": true at every seed. Smallest margin +0.150 (PTB)
  and +0.111 (Brown), both Gemma p30.
- "In GPT-2, on both samples, t-SNE p30 and UMAP keep that order as well as PCA or
  better": true, in fact better at every seed (Brown 0.333 to 0.366 and 0.351 to 0.357
  against 0.252; PTB 0.347 to 0.489 and 0.312 to 0.389 against 0.234).
- Gemma and BLOOM have the lowest Q_NX(10) under every non-linear configuration,
  Isomap included, on both samples (point estimates).
- The abstract's 3-D p30 statement: B_NX(10) negative at every seed on both samples
  (PTB −0.047 to −0.019, Brown −0.056 to −0.029). The variants exist on PTB only,
  and the abstract's wording allows for that.
- The end of the R_NX curves (l. 1381 to 1407): K runs to N − 2, K = N − 1 is
  excluded, the null SD does not grow (rerun: 0.0022 to 0.0034), and the PCA values
  at K = 416 and 415 are reproduced. This answers the author's three questions
  about the tail.
- Brown dataset: 432 items, 216 content_noun and 216 content_verb, 0 overlap with
  the PTB items. Created 09:49:58 UTC, 28 s after the protocol commit `22150c9`
  (06:49:30 −03).
- No H1/H2/H3 in DOCS.tex or README.md. PROTOCOL.md maps them to E1/E2 explicitly.
- `check_claims.py`: 0 failures. It does not cover Finding 1 or the
  sample-specific statements of Finding 2.
- Confirmatory table rendering (PDF p. 12): readable, criteria in the note. It would
  be clearer with the failing cells in a last column, for example "Gemma p5, p30".
