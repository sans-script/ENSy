# Reviewer C, round 6: the paper as a whole document and its companion documents

Version reviewed: branch `dev`, commit `a1b8002`, `docs/DOCS.pdf` (34 pages, rebuilt in
`aaf7a71`). Read end to end with `pdftotext -layout`; pages 1, 3, 6, 10, 11, 12, 14, 15,
16, 23, 24, 31 and 33 rendered at 70 dpi and inspected. `docs/check_claims.py`: 0 failed
checks (run with `/home/claude/venv312/bin/python docs/check_claims.py`).

No finding below rests on an external source: every one is a comparison between the
paper, its companion documents, the proposal PDF and the result files, with the command
used. I did not query NotebookLM, so I make no new claim about any cited paper.

## 1. Verdict: minor revision

The reframing holds in the paper: the object of study is stated in the introduction, ENSy
appears as the instrument in every section title and caption, and the chain question,
hypothesis (both drafts), design, confirmatory result, exploratory results, replication
and limitations can be followed in that order. What remains is of three kinds. (a) Two
sentences in the discussion and one in Section VI-I say more than the data: E1 "holds
globally" and Gemma, centred, reaches "the level of the highest" at perplexity 30; the
second is contradicted by the result file and by Section VI-J. (b) The companion documents
still contradict the paper on the proposal: README and PROTOCOL attribute the tested text
to "Section 1.4", which in the proposal PDF holds the other draft, and TEST_PLAN calls the
scope document "approved". (c) Document hygiene that an examining board will notice: the
sentence "every table states its source file and commit" is false for five tables, one
caption cites a table that does not contain its numbers, five floats are never referenced,
two appendices have empty headings, and the paper's size (34 pages, 28 tables, abstract of
about 430 words) buries the results prose among 16 pages of floats. None of these changes
an outcome label; all are cheap to fix.

## 2. Findings

### C6.1 (major) E1 overstated in the discussion; E1 and E2 numbers first appear there; "turn round" is inaccurate

Location: Section VII, paragraph "The hypothesis, part by part" (DOCS.tex 2256 to 2270).

What is wrong.
1. "On the exploratory sample, *E1 holds globally*": by the rank separation $A_{\mathrm{sep}}$
   E1 holds in 14 of 18 cells (UMAP 6, t-SNE p5 5, t-SNE p30 3), so it holds globally for
   UMAP and in part for t-SNE, not "globally". The numbers in the same sentence already say so.
2. These per-configuration comparisons (t-SNE p5 in five models, p30 in three; UMAP more
   neighbours than p30 at $K = 100$ in Qwen and OLMo) appear nowhere in Section VI; the
   discussion is the first place they are reported. Section VI-E gives only the rise of
   $A_{\mathrm{sep}}$ against the original space, and VI-F only the $\rho_D$ comparison.
3. "On the confirmatory sample the first two comparisons turn round": $\rho_D$ goes from
   better in two / worse in one to better in one / worse in four (a reversal), but the
   $K = 100$ comparison goes from two models to six in the same direction (VI-K), which is
   not a reversal.

Evidence (exploratory and confirmatory, min over five seeds of $A_{\mathrm{sep}}$ against PCA):

```
/home/claude/venv312/bin/python -c "...results/sensitivity_<h>.json quality.separation_auc.min vs main PCA..."
37ad3d560734: tsne p5 above PCA in gpt2 qwen olmo smollm2 bloom (not gemma);
              tsne p30 above in qwen olmo smollm2 (gpt2 0.747 vs 0.748, gemma, bloom not); umap all six
cd8ff9c81179: tsne p5 above in qwen smollm2; tsne p30 in none; umap all six
```

Fix. Move the E1 and E2 comparisons into Results (end of VI-E for E1, end of VI-F for E2)
and keep only the reading in VII. Wording for VII: "On the exploratory sample E1 holds for
UMAP in every model and for t-SNE in part: by the rank separation $A_{\mathrm{sep}}$ t-SNE
exceeds PCA beyond its seed range in five models at perplexity 5 and three at perplexity 30
(Section VI-E); by the 10-NN purity only UMAP does." And: "On the confirmatory sample the
$\rho_D$ comparison turns round (better in one model, worse in four) and the advantage at
$K = 100$ extends to all six models (Section VI-K)."

### C6.2 (major) Centred Gemma does not reach "the level of the highest" at perplexity 30

Location: Section VI-I (DOCS.tex 2042, "rises from the lowest $Q_{NX}$ of the six models to
the level of the highest under t-SNE at perplexity 30 and UMAP"); Section VII, "Differences
between models" (DOCS.tex 2213, "raises Gemma to the level of the best projected models
under t-SNE at perplexity 30 and UMAP").

Evidence: `results/robustness_37ad3d560734.json`, variant `centred`, $Q_{NX}(10)$ over five seeds:

```
tsne_p30  gpt2 0.522 [0.515, 0.531]   gemma 0.505 [0.497, 0.511]   olmo 0.501 [0.494, 0.505]
umap      gpt2 0.518 [0.514, 0.521]   gemma 0.517 [0.512, 0.524]   olmo 0.516 [0.513, 0.522]
```

At perplexity 30 GPT-2's range lies entirely above Gemma's; Gemma is second, level with
OLMo. Section VI-J says exactly this ("reaches the level of OLMo at perplexity 30 and of
GPT-2 and OLMo under UMAP"), so VI-I and VII contradict VI-J. README finding 4 ("lifts
Gemma to second") is closer to the data than the paper.

Fix. VI-I: "rises from the lowest $Q_{NX}$ of the six models to second under t-SNE at
perplexity 30 (its seed range overlaps OLMo's, below GPT-2's), to the level of the highest
under UMAP (overlapping GPT-2 and OLMo) and to the highest value under Isomap". VII: "raises
Gemma to the level of the best projected models under UMAP and close to them under t-SNE at
perplexity 30". README finding 4: "lifts Gemma to the level of the best under UMAP and to
second under t-SNE at perplexity 30, but not BLOOM". Add the statement to `check_claims.py`.

### C6.3 (major) Companion documents contradict the paper about the proposal

1. `README.md` line 49: "**Hypothesis** (research proposal, Section 1.4, translated; ...
   this is the one tested)". In the proposal PDF, Section 1.4 "Hipótese" is the *other*
   draft (E1, E2 and "no technique universally superior"; checked with
   `pdftotext -layout <proposal>.pdf`, lines 40 to 46). The paper does not give a section
   number, and the PROTOCOL addendum says the tested draft is the one held in NotebookLM.
   Fix: "Hypothesis (research proposal, translated; the proposal exists in two unreviewed
   working drafts by the author, and this is the one tested, the draft held in the
   project's NotebookLM notebook)".
2. `docs/PROTOCOL.md` Section 3 heading "TCC proposal, Section 1.4, verbatim": same
   problem. The protocol is frozen, so do not edit the heading; add to addendum item 1:
   "The heading of Section 3 cites Section 1.4; that number refers to the draft quoted
   there, not to Section 1.4 of the PDF draft, which holds the other hypothesis." (If the
   NotebookLM draft has no Section 1.4, say that instead.)
3. `docs/TEST_PLAN.md` Section 2: "The objectives are those of the approved scope
   document." The paper, the PROTOCOL addendum and AUDIT section 13 state that no draft was
   reviewed or approved. Fix: "The objectives are those of the scope document (an
   unreviewed working draft by the author)."

### C6.4 (major) "Every table states its source file and commit" is false; one caption cites the wrong table

Location: Section VI, first paragraph (DOCS.tex 1064); captions of Tables VII, IX, XII,
XIX, XXI, XXIII.

Evidence: `grep -n "Source:" docs/DOCS.tex` lists sources for Tables VII, VIII, X, XI, XIII,
XIV, XV, XVI, XVII, XVIII, XX, XXII, XXIV, XXV; Tables IX (original spaces), XII (random
layouts), XIX (sensitivity, co-ranking), XXI (robustness of $B_{NX}$) and XXIII (PCA-NC)
have none (DOCS.tex 1262, 1396, 1884, 1972, 2030). Table VII's note says "Random layouts
(Table XII): i.i.d. points give $M_T \approx 0.51$, $Q_{NX} \approx 0.024$ ... random linear
$+0.004$ to $+0.008$", but Table XII holds the exploratory baselines ($M_T$ 0.503 to 0.506,
random linear $+0.005$ to $+0.009$); the confirmatory values come from
`results/main_cd8ff9c81179.json`, key `baselines` (GPT-2 i.i.d. $M_T$ 0.5059, checked).

Fix. Add the standard source line to the five tables in `update_results.py`; in Table VII's
note replace "Random layouts (Table XII)" by "Random layouts of this sample (same file,
key `baselines`; exploratory values in Table XII)".

### C6.5 (minor) Two different parameter ranges

Section IV-A: "124M to about 2.5B parameters, Gemma's 2B counting only the non-embedding
weights"; Section VII-B: "124M to about 2B parameters". Fix VII-B: "124M to about 2.5B".

### C6.6 (minor) Reproducibility statements across sections do not match AUDIT

Section IV-E (DOCS.tex 848 to 851) says the 24 December run reproduced "the 66 saved
layouts ... bit for bit, on an Intel Xeon Platinum 8573C, an AMD EPYC 9V74 and an Intel Xeon
6975P-C". AUDIT section 13: main on the 8573C, sensitivity, robustness and resampling on the
EPYC 9V74, confirmatory on the 6975P-C; the EPYC jobs save no layouts. Section VII-B
(DOCS.tex 2365 to 2373) says it correctly but in one sentence with three parentheses and two
model sets that a board member will not parse. Fix IV-E: "reproduced every committed number
again to $10^{-5}$ (main matrix on an Intel Xeon Platinum 8573C; sensitivity, robustness and
resampling on an AMD EPYC 9V74; confirmatory sample on an Intel Xeon 6975P-C) and the 66
saved layouts bit for bit (36 on the 8573C, 30 on the 6975P-C)". Split the VII-B sentence
into one sentence per run.

### C6.7 (minor) GPT-2 exception incomplete in the discussion

VII, "Its second part": "in GPT-2, on both samples, t-SNE at perplexity 30 and UMAP keep
that order as well as PCA or better". On the confirmatory sample $\rho_D$ fails in GPT-2
under all three configurations (VI-B; `confirmatory.py` output: "C2_rho_D: not met in
gpt2/tsne, gpt2/tsne_p30, gpt2/umap, ..."), and on the exploratory sample t-SNE p5 also
exceeds PCA (Table XVI: 0.360 against 0.234). Fix: "in GPT-2, on both samples, every
neighbourhood configuration keeps that order as well as PCA or better".

### C6.8 (minor) Conclusion drops the C3 caveat and makes an unquantified comparison

Conclusion: "supported in its third: ... no technique is best on every measure" without the
weakness stated in the abstract and VI-B. Fix: "and supported in its third (a weak test on
these data: no configuration could lead on all five measures)". Also "depend on the
neighbourhood size, the hyperparameters, ... at least as much as on the embeddings": no
analysis compares the size of these factors with that of the model. Fix: "depend on the
neighbourhood size, ... and the words sampled, as well as on the embeddings".

### C6.9 (minor) "Within the intervals of Table VIII" cannot be checked for six of the eight close cells

VI-B: "Eight of the 72 cells ... are decided by less than 0.01, within the intervals of Table
VIII". Command: `python docs/confirmatory.py --hash cd8ff9c81179 --json /tmp/c.json`, then
cells with |seed bound minus PCA| < 0.01: $M_T$ OLMo p5; $M_C$ GPT-2 p5, BLOOM p5, BLOOM
p30; $\rho_D$ GPT-2 p5, Qwen p30, BLOOM p5; $R_{NX}(108)$ GPT-2 UMAP. Table VIII has intervals
for $M_T$, $Q_{NX}$ and $B_{NX}$ only. Fix: "decided by less than 0.01, less than the
half-width of the $M_T$ intervals of Table VIII (0.016 to 0.042); no interval was computed
for $M_C$, $\rho_D$ or $R_{NX}(108)$".

### C6.10 (minor) Floats, captions and appendix layout

- Never referenced in the text (`grep -c "ref{label}"` = 0): Fig. 1 (`fig:workspace`), Fig. 3
  (`fig:probing`), Fig. 4 (`fig:metrics-panel`), Table V (`tab:projection-parameters`),
  Table XXIII (`tab:ablation`). Table XXIII (PCA-NC) is also never discussed: either add one
  sentence in VI-I ("Without centring, PCA has lower trustworthiness and continuity in every
  model, $M_T$ lower by 0.030 to 0.077; Table XXIII") or move it to an appendix.
- Fig. 4 caption: "$M_T$, $M_C$, $Q_{NX}$ and $B_{NX}$ over $K$, and the Silhouette", but the
  panel (page 12) shows four values of $K$, not curves, and also Davies–Bouldin, stress,
  Spearman correlation and density. Fix: "... at $K = 5, 10, 15, 20$, the Silhouette and the
  global and density measures of Section III; exploratory sample".
- Appendices (pages 31 and 33): Appendix D ("Additional views") and Appendix F ("Keyboard
  controls") are empty headings; Tables XXVI and XXVII float above the headings of
  Appendices E and F, and Figs. 8 to 10 are not next to Appendix D. Fix: `[H]` placement or
  `\FloatBarrier` before each appendix, and one sentence under D and F pointing to their floats.
- Fig. 6 (page 23): the legend in the sixth panel is illegible at print size; enlarge it or
  state the colours in the caption, as Section VI-G does.
- Table XII prints "-0.000" and "-0.001" with a hyphen (DOCS.tex 1393, raw `-0.000`);
  several tables print "$-0.000$" and "$+0.000$". Use the math minus and print 0.000.
- Captions cite "(RADOVANOVIĆ et al.)" (Table IX) and "(SPEER)" (Table X) instead of [35]
  and [47].
- Sample not named in the title or note of Tables XI, XII, XIV, XVI, XVII, XIX to XXV and
  Figs. 4, 6, 7, although Tables VII, VIII, XIII and XVIII and Fig. 5 name it. Section VI-C
  says it once, but tables are read out of order. Add "(exploratory sample)" to each.

### C6.11 (minor) README leftovers

- Line 92: "so ENSy observes whether distortion patterns hold or vary across families" (the
  framing slip removed from the paper in round 5, C11). Fix: "so the study observes ...".
- Curve caption (line 191) and AUDIT section 13 ("no comparison uses K > 108"): round 5
  (A5.7) changed the paper to "no comparison ... at a single $K$ above 108"; README and AUDIT
  were not updated. Also, for GPT-2 on the confirmatory sample UMAP's lead ends at $K = 109$
  (computed from `curves_full.R_NX` of `results/main_cd8ff9c81179.json`: GPT-2 run 10 to
  109), a comparison at a single $K$ just above 108 quoted in VI-K and VII; say "UMAP leads
  up to $K = 109$ in GPT-2, a crossing point, not a comparison used for any claim", or quote
  53 to 109 as a description only.
- Same caption: does not say "exploratory sample" and calls the grey band "random layouts";
  the paper defines it as $\pm 2$ SD of $B_{NX}(10)$ for i.i.d. layouts. Fix: "*Exploratory
  sample.* ... grey band: $\pm 2$ SD of $B_{NX}(10)$ over i.i.d. random layouts".
- Order: the Gemma figure (line 187) is followed by the curves figure and its caption, then
  the Gemma caption. Put each caption under its own figure.
- Raw math outside code: "the K slider" (line 133), "N" (line 139), "row/column sums of Q",
  "over all K equal the per-K computation" (line 396), "α*" (line 397). Use $K$, $N$, $Q$,
  $\alpha^\ast$.
- Sections 6 (data flow), 13 (layout: no `data/dataset_brown.json`, `dataset.py` described as
  "Penn Treebank → frozen lexical dataset") and 16 (licences: Brown corpus terms) describe
  the exploratory sample only.
- "Six causal Transformers from six labs" (and the paper's conclusion, "from six
  laboratories") against "one per releasing organisation" (criterion 4); BigScience was a
  workshop. Use "organisations".

### C6.12 (minor) TEST_PLAN and CONTINUE out of date

- TEST_PLAN AUT-8: "the 36 saved layouts identical bit for bit"; now 66, including the
  confirmatory main matrix. No entry runs `docs/confirmatory.py` (C1 to C3 recomputed in CI)
  or `docs/check_claims.py`. Add AUT-9 and AUT-10.
- TEST_PLAN header: results "in the audit report (AUDIT.md, section 7)"; section 7 is
  "Bibliographic sources", tests are section 8.
- TEST_PLAN OBJ-3 pass criterion: "Silhouette and Davies-Bouldin present in the original
  space and in each projection"; the paper uses $h_{10}$ and $A_{\mathrm{sep}}$ to compare
  spaces and reports the other two for projections only. Align the criterion.
- TEST_PLAN AUT-3: "PTB rules"; add the Brown sample.
- CONTINUE: "Sources checked in NotebookLM"; AUDIT section 13 says Cai et al., Jo and Choi,
  Liu et al. and Nosek et al. were read on publishers' pages. Fix: "Sources checked in
  NotebookLM or on the publishers' pages (AUDIT section 13)". The row "Review of the
  reframed paper: done (round 5)" should mention round 6.

### C6.13 (minor) Terminology

- "first sample"/"second sample" (5 and 2 times in DOCS.tex) next to "exploratory
  sample"/"confirmatory sample" (19 and 24). Abstract: "on that sample but not on the
  second". Use the two defined names throughout.
- "every nonlinear projection" (abstract) against "nonlinear configuration" (VI-K, VII);
  "neighbourhood configuration" (Table VI) against "neighbourhood-based configurations"
  (IV-E). Use "configuration" and define "neighbourhood configurations" once in IV-E.
- README uses "scope document" (4 times) and "research proposal" (once); the paper only
  "research proposal". The paper never mentions that the proposal names the platform
  "Semantic Manifold Vector Visualizer" (README line 10 and TEST_PLAN do). A board member
  holding the proposal will look for that name: add one clause to Section V ("called
  Semantic Manifold Vector Visualizer in the research proposal").

### C6.14 (minor) Structure and length

The order of the argument is findable, but two places slow a reader. (a) The confirmatory
design sits as a bold paragraph in the middle of IV-E, after the decision rule for model
differences; make it its own subsection "IV-F Confirmatory design" (validation becomes
IV-G), so the board finds question (I), hypothesis and drafts (I), design (IV-F), result
(VI-B). (b) From page 12 to 27 the results prose is split into short slices between 18
full-width tables; Tables XV, XIX to XXIII and XXV support single sentences and could move to
an appendix "Supplementary tables" without loss. The abstract is about 430 words (`awk` over
the abstract environment, `wc -w`); the sentence on the two-sample design and the long
exploratory list could each be halved.

## 3. Checked and found correct

- Abstract, Table VI, VI-B, VII and conclusion agree on C1 28/36, C2 30/36 (four of six
  exceptions in GPT-2), C3 6/6, and on 7 and 16 of 75 model differences; recomputed with
  `docs/confirmatory.py --hash cd8ff9c81179` (same cells as AUDIT section 13).
- VI-B list of failing cells equals the script output; the eight close cells are as counted.
- Gemma and BLOOM lowest $Q_{NX}(10)$ under every nonlinear configuration on Brown (Table VII).
- UMAP lead ranges 51 to 87 (exploratory) and 53 to 109 (confirmatory), recomputed from
  `curves_full.R_NX`.
- E1 exploratory counts (p5 five, p30 three) and confirmatory (p5 Qwen and SmolLM2, p30 none)
  recomputed from the sensitivity files.
- $R_{NX}(N-2) = 1 - (N-1)m/(N(N-2))$ derived by hand from Eqs. (8) and the definition of
  $R_{NX}$; the weight of $K > N/2$ in AUC$_{\ln K}$ (about 10%, 1% from $K = 400$) checked.
- Framing in the paper: section titles, figure captions, abstract and conclusion treat ENSy
  as the instrument; no "ENSy studies/observes" left in DOCS.tex.
- README math is in GitHub LaTeX except the items in C6.11; the HTML caption uses `<i>K</i>`.
- No em dashes in DOCS.tex, README, CONTINUE, AUDIT, PROTOCOL or TEST_PLAN (`grep "—"`).
- No undefined references or multiply defined labels in `docs/DOCS.log`.
- PROTOCOL addendum timestamps and commit order agree with AUDIT section 13 and with the
  confirmatory table sources (commit `22150c98`).
