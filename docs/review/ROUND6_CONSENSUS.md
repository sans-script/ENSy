# Round 6: second review of the reframed paper (24 December 2026)

Four new reviewers (brief: `round6_brief.md`; reports:
`reviewers/reviewer{A,B,C,D}_round6.md`). Verdicts: all four minor revision. No
reviewer found a number that does not follow from the result files; every outcome
label of C1 to C3 was reproduced. One finding (A6.2) led to new computation: the
resampling of both samples was rerun with the measures of C1 and C2, every existing
number unchanged (max abs diff 0), and the word-sampling uncertainty of every cell is
now reported. It changes the reading of C2 (see below).

## The finding that changed the reading of the result

**A6.2 (adopted, with new data).** The cells of C1 and C2 decided by small margins had
no word-sampling interval for $M_C$, $\rho_D$ and $R_{NX}(\lfloor N/4 \rfloor)$. The
resampling now records them and the paired contrast of every configuration against
PCA (`ensy/experiment.py`, commit `501ea4f`; results `f4539c7`). With the interval
required to exclude zero, the confirmatory sample has 21 of 36 C1 cells and 18 of 36
C2 cells resolved in the claimed direction (2 and 2 resolved against). C1 stays
"partly supported"; C2 sits exactly at the threshold, so its label is not robust to
the sampling of the words. The abstract, the results, the discussion, the conclusion
and the README say so (tables `contrasts-brown`, `contrasts`).

## Decisions

| Finding | Decision |
|---|---|
| A6.1 the abstract, contributions and conclusion hid that the hypothesis was written after the exploratory sample | **Adopted.** "Held-out test" wording; Nosek et al. Challenge 7 cited; the three departures (post hoc hypothesis, N/4 and thresholds; another corpus, not a random split; feasibility count before the freeze) and the limits of the commit record stated in a new subsection IV-F "Confirmatory design" (also C6.14a) |
| A6.3 unadjusted B_NX intervals | **Adopted.** With a Bonferroni allowance over six models no p30 interval excludes zero on the confirmatory sample (z from -2.05 to -2.41); the evidence for the sign is its agreement over models, seeds and samples; the Isomap exclusions are 2 of 30 |
| A6.4 / C6.8 "at least as much as on the embeddings" | **Adopted** ("and not only on the embeddings"); conclusion carries the C3 caveat and the C2 edge |
| A6.5 two general headings | **Adopted** ("raise category separation more globally than locally"; "PCA reverses local density in most models") |
| A6.6 / C6.1 "turn round"; E1 "holds globally"; E1/E2 first reported in the discussion | **Adopted.** E1 and E2 numbers moved into Results (VI-E, VI-F); E1 "for UMAP in every model and for t-SNE in part" (14 of 18 cells); only $\rho_D$ turns round |
| A6.7 sample labels in the discussion | **Adopted** |
| A6.8 / D6.7 jackknife approximate; factor 2 vs 2.006 | **Adopted.** One factor, sqrt(n/(N-n)) = 2.006, everywhere; subsample shift stated (up to 1.9 SE, median 0.5 to 0.75); "nominal 95% is not a coverage guarantee" |
| A6.9 unit of replication | **Adopted** (words, not models; cells not independent) |
| A6.10 per-measure vs pooled labels | **Adopted.** PROTOCOL addendum item 5; they differ in one place (PTB trustworthiness alone would be "supported") |
| C6.2 centred Gemma "level of the highest" at p30 | **Adopted** ("second"); checked in `check_claims.py` |
| C6.3 companion documents about the proposal | **Adopted.** README, PROTOCOL addendum (both drafts number the hypothesis 1.4), TEST_PLAN, AUDIT ("approved scope" removed) |
| C6.4 tables without source; Table VII note | **Adopted.** Every results table names its sample and source; the confirmatory main table points to its own baselines |
| C6.5, C6.6, C6.7 | **Adopted** (2.5B; one sentence per CI run with processors and layouts; GPT-2 "every neighbourhood configuration") |
| C6.9 | **Adopted** (superseded by the new contrast tables) |
| C6.10 floats | **Adopted:** Figs. 1, 3, 4 and Tables V, XXIII referenced; PCA-NC discussed (M_T lower by 0.030 to 0.077); Fig. 4 caption corrected; appendices D and F have text and `\FloatBarrier`; colours stated in figure captions; math minus and no "-0.000"; captions cite [r35], [r48] |
| C6.11 README leftovers | **Adopted** (framing, curve caption with sample and grey band, caption order, raw math, data flow, layout, licence, "organisations") |
| C6.12 TEST_PLAN, CONTINUE | **Adopted** (AUT-8 66 layouts, new AUT-9 and AUT-10, section 8, OBJ-3, AUT-3 Brown; CONTINUE sources) |
| C6.13 terminology; the proposal's platform name | **Adopted** ("exploratory/confirmatory sample", "configuration"; Section V names "Semantic Manifold Vector Visualizer") |
| C6.14b move supplementary tables to an appendix | **Not adopted.** Each of those tables supports a statement in its section; moving them would separate the numbers from the text that cites them. The abstract was shortened to 366 words |
| D6.1 README reproduction overwrote committed files | **Adopted.** Same targets as CI (`/tmp`, `repro/`); Gemma token stated |
| D6.2 rebuild at today's tokenizer revisions | **Adopted.** `--revisions-from`, used by CI; an unresolved revision makes the build provisional |
| D6.3 Methods paragraph on CI | **Adopted** |
| D6.4 t-SNE squares the cosine distance | **Adopted** (parameter table) |
| D6.5 README "no comparison uses K > 108" | **Adopted** (README and AUDIT) |
| D6.6 robustness not run on the confirmatory sample | **Adopted** (discussion and limitations) |
| D6.8 CI does not check the step from results to paper | **Adopted.** New CI step: `update_results.py` + `git diff --exit-code docs/DOCS.tex`, `check_claims.py`, `confirmatory.py` on committed vs CI results, `scripts/r_nx_tail.py`; push paths extended. Runner image, action SHAs and a hash-locked requirements file are not pinned further: stated as a limit, not changed |
| D6.9 dataset provenance; hand-edited metadata | **Adopted.** `build()` records the commit; PROTOCOL addendum item 6 |
| D6.10 network tests fail instead of skipping; stale docstrings | **Adopted** (`requires_hub` marker; docstrings) |
| B6-1 R_NX undefined; AUC cited to a paper nobody read | **Adopted.** Defined with Lee et al. 2013, Eq. 44 (r64) and Lee, Peluffo-Ordóñez, Verleysen, ESANN 2014 (r65), both fetched and checked; r38 removed |
| B6-2 Hesterberg wording | **Adopted** |
| B6-3 centring "as in the hubness literature" | **Adopted** (Suzuki et al. centre and use the inner product; hubs near the mean, Radovanović Sec. 4.2) |
| B6-4 page of the B_NX quotation | **Adopted** (Eq. 23) |
| B6-5 OLMo section | **Adopted** (Sec. 3.3 of arXiv:2402.00838) |
| B6-6 Tenney BERT-base | **Adopted** |
| B6-7 UMAP quotation | **Adopted** (Sec. 4.3, full phrase) |

After the round (24 December): the ICLR 2018 venue of r34 was confirmed (ICLR 2018
virtual page, poster 298, and the "Published as a conference paper at ICLR 2018" header of
the arXiv v2 PDF, which lists Mu and Viswanath as authors; the arXiv listing adds Suma
Bhat). The ACL version of r55 was read: the 2,048-token instances are in its Sec. 3.3,
RoPE, the tokenizer and Table 1 in Sec. 2.1, as cited.
