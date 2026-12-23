# Examiner 1: oral examination (machine learning, dimensionality reduction and evaluation of projections)

Material read: `/home/claude/review/CONTEXT.md`; the whole of `docs/DOCS.tex`; `ensy/coranking.py`, `ensy/quality.py`, `ensy/projection.py`, `ensy/experiment.py` (lines 1 to 130), `docs/make_projection_gif.py` (alignment of the figures); `results/main_c2416895b599.json`; figures `projections_gemma2_print.png` and `curves_bnx.png`.

Computations I ran (scripts in `/tmp/ex1.py` and `/tmp/ex2.py`, Python `-I`, on `/mnt/user-data/uploads/embeddings/*.npy`, L2-normalised, labels from `data/dataset.json`). Nothing in `/home/claude/ensy` was changed.
- Silhouette in the original space with cosine vs. Euclidean: BERT 0.025 vs 0.014; Gemma 0.044 vs 0.023; GPT-2 0.048 vs 0.026; Qwen 0.031 vs 0.016.
- Hubness (Radovanović et al., 2010): skewness of the k-occurrence with K=10 (cosine) equal to 6.85 in BERT ("disclosed" appears in 178 of the 438 10-NN lists, "expects" in 176), 5.21 in Gemma ("in": 135), 1.58 in GPT-2 (maximum 47) and 1.36 in Qwen (maximum 39).
- Fragility of the orderings near the K boundary: the median relative difference between the 10th and the 11th neighbour distance lies between 0.34% and 0.63%; the median ratio d1/d10 is around 0.65 to 0.71.
- Null baseline (random 3D Gaussian layout, 3 repetitions, K=10): M_T ≈ 0.50 to 0.51, Q_NX ≈ 0.023 to 0.025 (≈ K/(N−1)), B_NX ≈ 0.
- From the main JSON: R_NX(10) and LCMC are computed but do not appear in the paper; the 2D Silhouette (`silhouette_projected_2d`) is also computed and does not appear. Isomap removed no point (1 component).
- TwoNN (rough estimate, N=438): intrinsic dimension between ≈ 3.6 (Qwen) and ≈ 5.4 (GPT-2). It is only an indication, not a reliable measurement with this N.

---

## 1. Opinion (short)

**Strongest.** The co-ranking implementation is careful: it agrees with `sklearn.manifold.trustworthiness`, has synthetic sign tests and the B_NX,i decomposition is exact. The B_NX sign convention matches the conference version (Lee & Verleysen 2008, eq. 14), which I checked. SNS was used instead of the non-normalised stress, and the paper is honest about reproducibility (AVX-512, threads). Reporting t-SNE at both perplexities and the limitations section are also mature points.

**Weakest.** The comparative conclusions (H1 to H3, "UMAP has the highest trustworthiness in every model", "GPT-2 is the most faithful") rest on a single seed, without an inferential test and without variation over the sample of words. The range of K (5 to 20 at N=438) is narrow and favours the local methods. There is no null baseline that gives a scale to M_T and Q_NX. The magnitudes of B_NX (0.01 to 0.04) are of the order of the error of the Barnes-Hut approximation. H1 is practically unfalsifiable, and H3 is confounded by the initialisation. The original space has strong hubness in BERT and Gemma, which was not measured and is an obvious candidate to explain the difference "between models". The choice of 3D for the evaluation has no empirical justification, and the figures are single views of 3D layouts aligned to the PCA.

---

## 2. Questions (from hardest to easiest)

### Q1. "GPT-2 is the most faithful and BERT the least faithful": is this a property of the model or of the hubness of the original space?
**Priority: high. Type: (a) and (b).**

**How it would be put.** "You conclude that fidelity differs between models 'independently of dimension'. I computed the k-occurrence with K=10 on your embeddings: in BERT, two words ('disclosed' and 'expects') are among the 10 neighbours of about 40% of all points, and the skewness is 6.85. In GPT-2 it is 1.58. A hub cannot be a neighbour of 178 points in a 3D layout. Would you not be measuring the hubness of the original space, and not something about the model's 'training'?"

**Why I ask.** `DOCS.tex` l. 906–913 ("Faithfulness differs between models, independently of dimension ... GPT-2 ... has the highest trustworthiness, and BERT the lowest") and the abstract, l. 70–72. The paper measures no property of the original space besides the Silhouette and the PCA variance (Table `tab:highdim`), but the metric is entirely based on K-NN lists. By my computations, the order of hubness (BERT > Gemma > GPT-2 ≈ Qwen) follows much of the order of M_T in t-SNE and UMAP. Qwen is the partial exception, which already shows that the explanation is not trivial.

**Good answer.** Acknowledge the confounder and report the distribution of the k-occurrence (skewness and maximum N_k) and an estimate of intrinsic dimension per model. Ideally, repeat the metrics after a hubness reduction (for example, centring or removal of the dominant directions, as in Mu, Bhat & Viswanath, "All-but-the-top") and check whether the order between models holds. If there is no time, downgrade the sentence to "fidelity differs between models; nominal dimension does not explain the difference, and the hubness of the original space is an untested candidate explanation".

**Sources.** Radovanović, Nanopoulos & Ivanović (2010), "Hubs in Space", JMLR 11: https://jmlr.org/papers/v11/radovanovic10a.html (the abstract says that the distribution of the k-occurrence "becomes considerably skewed as dimensionality increases, causing the emergence of hubs"). Mu, Bhat & Viswanath, "All-but-the-Top": https://arxiv.org/abs/1702.01417.

---

### Q2. One seed, no test and no variation over the sample: which comparative claims hold up?
**Priority: high. Type: (a) methodological.**

**How it would be put.** "The main matrix uses only seed 42. In your own sensitivity Table, UMAP on GPT-2 has M_T = 0.917 ± 0.003 and t-SNE p=30 has 0.915 ± 0.003. On what basis do you write that 'UMAP reaches the highest trustworthiness in every model'? And the UMAP B_NX on Gemma is +0.004 ± 0.011: what is its sign?"

**Why I ask.**
- l. 899–900 ("UMAP reaches the highest trustworthiness in every model") against Table `tab:sensitivity`, l. 842–843.
- l. 66–68 of the abstract ("by margins well beyond the seed-to-seed variation"): a claim of significance without a test.
- l. 991–993 admits "no hypothesis tests are performed", but the Discussion makes ordinal comparisons, model by model, as if they were firm.
- At the value of seed 42, the B_NX of GPT-2 t-SNE p=5 is +0.015 in Table `tab:main`, but the mean over 5 seeds is +0.024. The single seed is not even representative of the mean.
- There are two sources of variance and only one was considered. The seed covers the variance of the algorithm; the sample of 438 words is fixed, and no resampling (bootstrap of words) was done.

**Good answer.** Run the main matrix with the 5 seeds (or more, for example 10 to 20, since N=438 is cheap) and report mean ± SD or CI per configuration. For orderings of several configurations over several "sets" (models), use Friedman with post-hoc and a critical difference diagram, or paired Wilcoxon between pairs, as Demšar recommends. Add a bootstrap over words for the comparison between models. Rewrite every sentence "in every model" as "at seed 42" or as "on average, with SD x".

**Source.** Demšar (2006), "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7: https://jmlr.org/papers/v7/demsar06a.html (recommends Wilcoxon for two methods, and Friedman with post-hoc and CD diagrams for several).

---

### Q3. B_NX of the order of 0.01 to 0.04 with Barnes-Hut: is this a signal of t-SNE or an error of the approximation?
**Priority: high. Type: (a) and (b).**

**How it would be put.** "Your main finding is the sign of the t-SNE B_NX. The values are ±0.01 to ±0.04, that is, a balance of 1 to 4% of the K·N pairs. The scikit-learn documentation says that the exact method should be used when nearest-neighbour errors need to be below 3%. With N=438, the exact method costs nothing. Why Barnes-Hut? And why the 'auto' learning rate, which at N=438 equals the floor of 50, below the value that Kobak & Berens keep for small datasets (200)? Did you check convergence (final KL) with 1000 iterations?"

**Why I ask.** Table `tab:projection-parameters`, l. 464–466 ("learning rate 'auto'; 1000 iterations; Barnes–Hut, θ=0.5"), and `projection.py` l. 20–29. Calculation: learning_rate = max(N/early_exaggeration/4, 50) = max(438/12/4, 50) = max(9.1, 50) = 50. In the Discussion, l. 886–889, there is also a "numerical artefact" (a word ejected with p=5) that was not investigated; this is compatible with ill-conditioned optimisation.

**Good answer.** Repeat t-SNE with `method="exact"` (or a smaller θ) and learning rate 200 and/or N/12, report the final KL and show that the sign of B_NX(K) holds. If it holds, the finding becomes much stronger. The artefact of the ejected word should be diagnosed (variance σ_i obtained by the perplexity binary search for that point, gradient).

**Sources.**
- scikit-learn 1.6, `TSNE`: https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.TSNE.html ("The 'auto' option sets the learning_rate to max(N / early_exaggeration / 4, 50)"; "The exact algorithm should be used when nearest-neighbor errors need to be better than 3%").
- Kobak & Berens (2019), Nat. Commun.: https://pmc.ncbi.nlm.nih.gov/articles/PMC6882829 (learning rate n/12 adopted only when it exceeds 200; the default of 200 is kept for smaller datasets).

---

### Q4. H3 compares UMAP and t-SNE in "global structure", but would the difference not come from the initialisation?
**Priority: high. Type: (a) experimental design.**

**How it would be put.** "t-SNE starts from PCA and UMAP from spectral initialisation (the umap-learn default). Kobak & Linderman showed that the global advantage attributed to UMAP comes from the initialisation, not from the optimisation. What does H3 test, then: the algorithms or the initialisations? And why does the protocol say that H3 compares 'with t-SNE at both perplexities', but the Discussion compares only with p=30?"

**Why I ask.**
- l. 115 (H3) and l. 492–494 (criterion: "at both perplexities ... against the seed-to-seed spread").
- l. 936–941: the conclusion on H3 uses only p=30, and the sensitivity Table has no SNS. Hence the criterion "against the seed-to-seed spread" cannot be applied to SNS.
- The Table of parameters (l. 467) does not declare the UMAP `init`. `projection.py` l. 30–31 does not declare it either, so the library default applies, contradicting the promise of l. 450–451 ("library defaults are written out").

**Good answer.** Declare the UMAP `init="spectral"`. Run a controlled condition (the same initialisation for both, for example scaled PCA) and report SNS and ρ_D with SD over the 5 seeds. Reformulate H3 as "under default initialisations".

**Source.** Kobak & Linderman, "Initialization is critical for preserving global data structure in both t-SNE and UMAP", Nat. Biotechnol. 2021: https://www.nature.com/articles/s41587-020-00809-z. The preprint is at https://www.biorxiv.org/content/10.1101/2019.12.19.877522v1.full.pdf ("t-SNE and UMAP with random initializations perform similarly poorly", "with LE/PCA initializations perform similarly well").

---

### Q5. Why K ∈ {5, 10, 15, 20} at N = 438, and why Q_NX instead of R_NX and the area under the curve in log K?
**Priority: high. Type: (b) and (c).**

**How it would be put.** "Lee & Verleysen plot the curves over the whole range 1 ≤ K ≤ N−1. You look up to K=20, less than 5% of N. In that range, t-SNE (p=30, ~30 effective neighbours) and UMAP (15 neighbours) are in the regime for which they were optimised, and PCA is penalised by construction. Your code already computes R_NX and LCMC; why are they not in the paper? And what is the M_T value of a random layout? Without that, how does the reader interpret 0.82 vs 0.92?"

**Why I ask.**
- l. 479–484 (justification of K=10 by a sentence of Venna & Kaski about "a handful (say 10)").
- `coranking.py` l. 90–91 (R_NX and LCMC computed) and `results/main_*.json` (for example, Qwen UMAP R_NX(10) = 0.474).
- By my computations, a random Gaussian layout gives M_T ≈ 0.50 and Q_NX ≈ 0.024, neither of them reported.
- The sign of B_NX changes with K in Fig. `curves_bnx` itself: GPT-2 UMAP and Isomap negative at K=5 and positive from 10 on; BERT PCA changes sign between 10 and 15. That is, "the sign" is not a scalar property of the projection.

**Good answer.** Report R_NX(K) for K from 1 to N−2 on a log axis and the scalar AUC_lnK. Show the baselines (K/(N−1) for Q_NX, ~0.5 for random M_T). Restrict the claims about the sign of B_NX to the range in which it is stable.

**Sources.**
- Lee & Verleysen (2008), JMLR W&CP 4: http://proceedings.mlr.press/v4/lee08a/lee08a.pdf (curves for 1 ≤ K ≤ N−1; Q_NX = LCMC + K/(N−1), eq. 13; B_NX, eq. 14).
- Documentation of `AUC_ln_K` (coRanking package), which cites Lee, Peluffo-Ordóñez & Verleysen (2015), Neurocomputing 169, 246–261: https://rdrr.io/cran/coRanking/man/AUC_ln_K.html. I did not open the 2015 paper itself: the primary reference was not verified.

---

### Q6. Is H1 falsifiable? And was the protocol really fixed before the measurement?
**Priority: medium-high. Type: (b).**

**How it would be put.** "H1 says that no configuration is the best in every measure. With five configurations and some nine criteria that measure properties known to be in tension (local vs. global, density), what result would refute H1? And you write that the hypotheses were fixed before any measurement, but the t-SNE p=30 configuration entered the main matrix because the sensitivity analysis showed that the sign changed. Is that not a decision taken after seeing the data?"

**Why I ask.**
- l. 110–112 ("fixed in the research proposal before any measurement").
- l. 473–475 ("t-SNE is reported at both perplexities because the sensitivity analysis ... shows that the sign of its behaviour indicator depends on this choice").
- l. 490–491 (criterion of H1).

**Good answer.** Admit that H1, as formulated, is almost tautological (the "no free lunch" theorem of projections is known), and reformulate it as a specific ordinal hypothesis, or present it as a premise. Explicitly separate what was pre-specified (p=5) from what is exploratory (p=30), labelling the second as a post-hoc analysis.

**Source.** No external source: the objection is logical, about the text itself.

---

### Q7. Does the "inflation of category separation" compare comparable Silhouettes?
**Priority: medium-high. Type: (a) and (b).**

**How it would be put.** "In the original space you compute the Silhouette with cosine; in the projection, with Euclidean distance. The cosine distance is d²/2 of the chord distance, and the Silhouette is not invariant to monotone transformations, because it uses means. I recomputed it: with Euclidean distance in the original space, the Silhouette drops by half (BERT 0.025 → 0.014). Moreover, Silhouettes computed in 768 to 2304 dimensions and in 3 dimensions are under very different regimes of distance concentration. Is the Silhouette of a t-SNE even interpretable, if t-SNE does not preserve sizes and distances between groups?"

**Why I ask.**
- l. 296–298 (cosine in the original, Euclidean in the projection; `experiment.py` l. 135 vs l. 120).
- l. 891–897 ("Projections inflate category separation"); l. 934–936 on H2.
- The computed 2D Silhouette (`silhouette_projected_2d`) inverts orderings reported in 3D. Examples: in Qwen, t-SNE p=5 vs p=30 gives 0.247 > 0.203 in 3D and 0.295 < 0.318 in 2D; the BERT Isomap drops from 0.166 in 3D to 0.056 in 2D. These numbers are in the JSON and not in the paper.

**Good answer.** Use the same metric on both sides. Interpret the Silhouette of t-SNE and UMAP as a measure of the grouping produced by the layout, not of the structure of the data. For H2, prefer a neighbourhood-based, scale-independent measure, for example the label purity of the K-NN (kNN accuracy) in the original and in the projection, which is comparable across dimensions. Report the 2D Silhouette or justify its omission.

**Source.** Wattenberg, Viégas & Johnson (2016), "How to Use t-SNE Effectively", Distill: https://distill.pub/2016/misread-tsne/ ("you cannot see relative sizes of clusters in a t-SNE plot"; "distances between well-separated clusters in a t-SNE plot may mean nothing").

---

### Q8. Why 3D? The empirical literature does not support 3D for class separation
**Priority: medium. Type: (b) and (c).**

**How it would be put.** "The whole evaluation is in 3D, but most of the literature on the evaluation of projections, and your own scope document, according to the comment in `experiment.py`, works in 2D. Sedlmair, Munzner & Tory concluded that interactive 3D scatterplots rarely help and often hurt class separation. What is the scientific argument for 3D? And do the metrics you report (all in 3D) correspond to what the user sees on the screen, which is always a 2D view?"

**Why I ask.**
- `projection.py` l. 14 (`N_COMPONENTS = 3`) and `experiment.py` l. 112–113 ("the scope document's setting" is 2D, and even so the paper reports only 3D).
- l. 796–798 admits that each panel is a single view of a 3D layout.

**Good answer.** Justify 3D by the instrument (immersive navigation), but also report M_T, M_C and B_NX in 2D, which are cheap to compute, because that is the comparison the literature uses. Discuss that the fidelity measured in 3D is an upper bound on what a 2D view shows.

**Source.** Sedlmair, Munzner & Tory (2013), IEEE TVCG (InfoVis): https://www.cs.ubc.ca/labs/imager/tr/2013/ScatterplotEval/ (interactive 3D "rarely helps but often hurts in terms of poorer class separation and usability"; 2D is often "good enough").

---

### Q9. B_NX and B_TC disagree: which one do you believe, and what does B_NX really measure?
**Priority: medium. Type: (b).**

**How it would be put.** "You yourself show that, with p=30, B_NX is clearly negative (extrusive) while B_TC is positive in three models (+0.005, +0.001, +0.010 in the main Table). B_NX only counts mild events within the K×K block. Does it actually 'see' the hard intrusions, which are what the user perceives as false neighbours? Should the abstract's sentence 'extrusive at 30 in all four models' not be 'negative B_NX'?"

**Why I ask.**
- l. 66–68 (abstract).
- l. 915–921 ("Two behaviour indicators, two views").
- Table `tab:main`, column B_TC for t-SNE p=30.
- l. 258–262 (the argument that a hard intrusion generates K−r mild extrusions is an argument, not an identity: a pair of swaps also generates mild events without any hard intrusion).

**Good answer.** Explain that B_NX is a balance of mild events and an indirect indicator of the type of error. Report the raw counts of weighted hard intrusions and extrusions (the summands of M_T and M_C) or, better, neighbourhood precision and recall (Venna et al., 2010), which correspond directly to "false neighbours" and "missed neighbours". Replace "intrusive/extrusive" by "positive/negative B_NX" where the two indicators do not agree.

**Sources.**
- Lee & Verleysen (2008): http://proceedings.mlr.press/v4/lee08a/lee08a.pdf (I checked: U_N and U_X are summed over the triangles the paper says, and B_NX = U_N − U_X with "positive = intrusive"; the paper's claim, l. 253–256, that the 2008 version gives the same value is correct).
- Venna, Peltonen, Nybo, Aidos & Kaski (2010), JMLR 11: https://jmlr.org/papers/v11/venna10a.html (balance between precision and recall in visualisation).
- I could not open Lee & Verleysen (2009) in Neurocomputing (ScienceDirect refused): the citation at l. 257–258 was not verified by me.

---

### Q10. What can and cannot the figures aligned by Procrustes to the PCA show?
**Priority: medium. Type: (b) and (d).**

**How it would be put.** "You rotate every layout to the model's PCA and draw the axes PC1, PC2 and PC3. But t-SNE is already initialised by PCA, so the alignment favours the visual similarity of t-SNE to PCA. And, in a rotated t-SNE layout, the axes 'PC1' to 'PC3' mean nothing. Moreover, the text says that the Qwen function-word tail is 'visible in Fig. projections-gemma', which is the Gemma figure. Which claims of the text rest on the visual impression of a single 2D view of a 3D cloud?"

**Why I ask.**
- l. 792–801 (the alignment "changes neither the neighbour ranks nor any measure", which is correct, because orthogonal Procrustes with reflection preserves distances; see `make_projection_gif.py` l. 64–67).
- Captions of Figs. `projections-gemma` and `umap-models` (l. 809–823), with qualitative claims: "evenly filled ball", "separate island", "overlap the most".
- l. 945–948: inconsistency between Qwen in the text and the Gemma figure.
- Different scales: the viewer uses the 99th percentile and the figures the 90th percentile (`make_projection_gif.py` l. 5–8).

**Good answer.** Label the axes as "orientation of the reference PCA" or remove them from the non-PCA panels. Fix the Qwen/Gemma reference. Anchor each visual claim of a caption in a number (for example, "island" ↔ kNN accuracy of the function words), or mark it as illustrative. Show 2 to 3 orthogonal views or the native 2D view.

**Source.** No external source: the criticism is about the text and the code themselves.

---

### Q11. "Frozen" perplexity 5 and UMAP/Isomap with 15 neighbours: are the neighbourhood scales comparable?
**Priority: medium. Type: (c).**

**How it would be put.** "What was the criterion for freezing p=5 in the proposal? Kobak & Berens suggest combining 30 with perplexity ≈ N/100 in small samples. UMAP with n_neighbors=15 and Isomap with 15 operate at another scale. Does comparing 'algorithms' with different neighbourhood scales not mix algorithm with hyperparameter, exactly the problem you denounce for t-SNE? Why is there no sweep of the UMAP n_neighbors and min_dist, if the documentation itself says that n_neighbors controls the local/global balance and that min_dist controls the packing (and, therefore, your density measure)?"

**Why I ask.** Table `tab:projection-parameters`; l. 882–885 ("a statement ... is a statement about a hyperparameter as much as about the algorithm"), which applies equally to UMAP and Isomap. The Discussion on density (l. 943–951) compares UMAP with min_dist=0.1 without varying min_dist.

**Good answer.** Justify p=5 and acknowledge the asymmetry. Add a small grid (for example, UMAP n_neighbors ∈ {5, 15, 30} and min_dist ∈ {0.01, 0.1, 0.5}) or at least limit the conclusions to "at the default parameters".

**Sources.**
- UMAP documentation: https://umap-learn.readthedocs.io/en/latest/parameters.html ("This parameter controls how UMAP balances local versus global structure"; min_dist "controls how tightly UMAP is allowed to pack points together").
- Kobak & Berens (2019): https://pmc.ncbi.nlm.nih.gov/articles/PMC6882829.

---

### Q12. Are the neighbour orderings in the original space stable enough for the metric?
**Priority: low-medium. Type: (b) and (c).**

**How it would be put.** "With cosine distances so concentrated, the median difference between the 10th and the 11th neighbour is 0.3 to 0.6% of the distance. Small perturbations would swap who is inside N_K. You break ties by index. How much of M_T(10) is ordering noise near the boundary? Did you test the stability of ρ, for example with float32 vs float64 or with small noise?"

**Why I ask.** `coranking.py` l. 24–33 (tie-breaking by index) and l. 202–203 of the paper; my computations of the relative gap and d1/d10 ≈ 0.7. The embeddings are converted to float32 (l. 394), but the distances are computed in float64.

**Good answer.** Show that M_T and Q_NX change very little under small noise and resampling, or report the metric over a range of K (AUC), which is less sensitive to the exact boundary. Cite distance concentration as a limitation.

**Source.** Radovanović et al. (2010): https://jmlr.org/papers/v11/radovanovic10a.html, on the behaviour of K-NN in high dimension.

---

## Minor remarks (for the minutes, not for the oral examination)
- (d) l. 450–451 promises to write out all the defaults, but the UMAP `init`, `n_epochs`, `spread` and `negative_sample_rate`, and the Isomap `eigen_solver`/`path_method`, are not in the Table of parameters.
- (c) The curves of Fig. `curves_bnx` have no SD bands, although the 5 seeds exist for t-SNE and UMAP.
- (d) The caption of Fig. `curves_bnx` says "|B_NX| ≤ 0.015" for BERT p=5. In the figure, the value at K=20 seems close to −0.012, within the limit, but the limit was adjusted afterwards (l. 1026–1028). This should be stated explicitly as a post-hoc reformulation.
- (c) Isomap with the cosine metric in the k-NN graph deserves a sentence: the geodesic is computed over cosine distances, which are not a metric (they fail the triangle inequality). The chord distance, which is monotone and a metric, would be cleaner.
