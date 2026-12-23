# Peer review, Reviewer A (round 1)

**Expertise:** quality evaluation of dimensionality reduction (co-ranking, T&C, LCMC, R_NX, stress, distance correlation, density) and the algorithms PCA, t-SNE, UMAP and Isomap.

**Material reviewed:** `/home/claude/ensy/docs/DOCS.tex` (commit c9be343, branch `production`), `ensy/coranking.py`, `ensy/quality.py`, `ensy/projection.py`, `ensy/experiment.py`, `tests/test_coranking.py`, `tests/test_quality.py`, `results/main_c2416895b599.json`, `results/sensitivity_c2416895b599.json`, embeddings in `/mnt/user-data/uploads/embeddings/*.npy` and canonical layouts in `/mnt/user-data/uploads/embeddings/layouts-f49da0f/layouts_*.npz`.

---

## 1. Summary of the work

ENSy projects to 3D the static *input embedding* matrices of Qwen 2.5 0.5B, Gemma 2 2B, GPT-2 and BERT base, restricted to 438 words from the Penn Treebank (146 nouns, 146 verbs, 146 function words), with PCA, t-SNE (perplexities 5 and 30), UMAP and Isomap. Fidelity is measured by the co-ranking framework of Lee and Verleysen (M_T, M_C, Q_NX, B_NX, B_TC and an exact per-token decomposition B_NX,i), complemented by Silhouette, Davies-Bouldin, scale-normalised stress (SNS), Spearman correlation of the distances (ρ_D) and local density correlation (r_dens). The main results are: the sign of the t-SNE B_NX depends on the perplexity; every projection inflates the separation of the categories; and no technique wins on every measure. The work includes a WebGL viewer and a reproducible pipeline.

## 2. Strengths

1. **Correct and well-validated co-ranking implementation.** I checked `coranking.py` line by line against the primary source (Lee and Verleysen 2009, Eqs. 9, 22 to 27) and against the 2008 conference version: the definition of Q, the LT/UT/LL/UR blocks, G_K for K < N/2 and K ≥ N/2, U_N over LT_K, U_X over UT_K, B_NX = U_X − U_N, B_TC = M_C − M_T, Q_NX, LCMC and R_NX are correct. The remark that the 2008 version swaps the names U_N/U_X but produces the same B_NX is correct (I checked in both sources).
2. **The explanation of the sign of B_NX is correct and didactic** (DOCS.tex l. 258 to 262): a hard intrusion at rank l ≤ K pushes the neighbours of ranks l..K−1 one rank down, generating exactly K − l mild extrusions. I checked it algebraically and through the test `test_hard_intrusion_shows_up_as_mild_extrusions`.
3. **Synthetic cases by rank permutation** (and not by moving points) are the right way to test the arithmetic of the triangles; the sign anchors (crushed vs. torn sphere) with an independent B_TC are a good control.
4. **The correction of the α\* of Smelser et al.** is right: the preprint prints Σd² (original distances) in the denominator, which does not minimise the residual; the test `test_optimal_alpha_minimises_normalised_stress` demonstrates this numerically.
5. **Reproducibility that is actually verifiable.** I reproduced PCA, t-SNE (p=5 and p=30) and Isomap of the canonical result with a maximum difference of 1.06×10⁻⁶ in all metrics (see Section 4). The limitations section on AVX-512, threads and UMAP is honest and rare in works at this level.
6. **The central finding about t-SNE is robust.** The pattern "B_NX > 0 at p=5 (except BERT) and B_NX < 0 at p=30" holds with 5 seeds (sensitivity Table) and, in my test, also when switching the input metric from cosine to Euclidean (Problem 3).

---

## 3. Problems

### Problem 1. SNS is practically uninformative on these data, and the conclusion "UMAP preserves the order, but not the proportions" (H3) is an artefact

- **Category:** methodological error. **Priority:** high.
- **Passages:** Abstract, DOCS.tex l. 74 to 76 ("keeps the rank order of distances better than t-SNE in three of the four models, but not their proportions"); Section II-E, l. 308 to 328 (definition and justification of SNS); Discussion, l. 926 ("t-SNE at perplexity 30 has the lowest stress in every model") and l. 936 to 941 ("its scale-normalised stress is higher than t-SNE's in all four. UMAP preserves the order of large distances somewhat better, not their proportions"); Table `tab:scope`, column SNS; `ensy/quality.py` l. 56 to 81.
- **Explanation.** With the optimal α\*, SNS has a closed form: SNS = √(1 − c²), where c = (d·δ)/(‖d‖‖δ‖) is the cosine (**uncentred** correlation) between the vector of the N(N−1)/2 original distances d and that of the projected ones δ. I checked it numerically: the identity holds in all 20 configurations to the 3rd decimal place. In all four models, the original distances (chords on the unit sphere) are strongly concentrated: coefficient of variation of d = 0.036 (Qwen), 0.051 (GPT-2), 0.052 (Gemma), 0.058 (BERT). When d is almost constant, c ≈ 1/√(1 + CV_δ²), and therefore **SNS ≈ CV_δ/√(1 + CV_δ²)**: SNS essentially measures how uniform the **projected** distances are, not whether they follow the original ones. Evidence I computed:
  - A layout of "constant distances" (not realisable in 3D, but it is the limit of the metric) would have SNS = 0.036 to 0.058, much better than any real projection.
  - **Random** orthogonal projection to 3D (20 repetitions): SNS = 0.386 to 0.388 (SD ≤ 0.006). i.i.d. Gaussian points in 3D, **without any relation to the data**: SNS = 0.391 to 0.397. i.i.d. uniform points in a ball: SNS = 0.346 to 0.350.
  - The paper's projections have SNS = 0.332 to 0.490. That is: t-SNE p=30 (0.332 to 0.349) ties with a **uniform random ball**, and UMAP (0.404 to 0.472), PCA (0.390 to 0.432) and Isomap (0.375 to 0.490) are **equal to or worse than random layouts**. The caption of Fig. `fig:projections-gemma` itself describes t-SNE p=30 as "an evenly filled ball", which explains the "best" SNS.
  - The order of SNS within each model follows the order of the CV of the projected distances with Spearman 0.90 (Qwen, GPT-2, Gemma) and 1.00 (BERT).
  - By contrast, ρ_D is informative: random projection gives ρ_D = 0.058 to 0.106, against 0.25 to 0.76 in the projections.
  - The claim "not the proportions" is directly contradicted by a scale- and shift-invariant measure of proportion: the **Pearson** correlation of the distances (the measure of Becht et al. used by Kobak and Linderman, and the `pr` of ZADU) gives UMAP > t-SNE p=30 in Qwen (0.424 vs 0.412), Gemma (0.577 vs 0.527) and BERT (0.521 vs 0.440), and the reverse only in GPT-2 (0.376 vs 0.523), exactly the same pattern as Spearman. Random Pearson baseline: 0.079 to 0.124.
  - SNS is also unstable between seeds: t-SNE p=5 has SNS = 0.419 ± 0.112 (Gemma) and 0.500 ± 0.092 (BERT) in `sensitivity_c2416895b599.json`, because a single ejected word (the artefact described at l. 886 to 889) dominates the sum of squares. With the Euclidean metric, the SNS of BERT t-SNE p=5 goes to 0.777 with the same seed.
- **Sources consulted:** Smelser, Miller, Kobourov, arXiv:2408.07724, https://arxiv.org/pdf/2408.07724 (Sec. 3.2.3, Eq. 4; the paper uses a random layout RND as a reference and does **not** state that SNS ∈ [0,1]); Kobak and Linderman, "Initialization is critical...", https://dkobak.github.io/pdfs/kobak2021initialization.pdf (global structure measured by the Pearson correlation of the pairwise distances); list of measures of ZADU, https://hyeonword.com/zadu/measures/ (`pr`, `srho`, `sn_stress`).
- **Proposed correction.**
  1. Do not use SNS to decide H3. Replace, in the Abstract, "but not their proportions" by: "and the linear correlation of the distances agrees in the same three models; the scale-normalised stress is not informative here, because the original distances are concentrated (coefficient of variation below 0.06) and random layouts reach the same stress."
  2. In the Discussion (l. 936 to 941), replace the H3 passage by: "*H3 is partly supported*: UMAP keeps both the rank order (ρ_D) and the linear correlation (r_D) of the pairwise distances better than t-SNE at perplexity 30 in three models, but not in GPT-2. The scale-normalised stress cannot decide the question on these data: since the original distances are almost constant (CV 0.04 to 0.06), SNS ≈ CV_δ/√(1+CV_δ²) rewards layouts with uniform distances, and a random uniform ball (SNS ≈ 0.35) scores as well as t-SNE at perplexity 30."
  3. In Section II-E, add the identity SNS = √(1 − c²) (it also justifies the interval [0,1], which today is stated without proof at l. 321) and a sentence on distance concentration.
  4. Code: add Pearson and a random baseline in `quality.global_structure`:
     ```python
     from scipy.stats import pearsonr
     ...
     out["distance_pearson"] = float(pearsonr(d_high, d_low).statistic)
     out["distance_cv_low"] = float(d_low.std() / d_low.mean())

     def random_projection_baseline(X, n_rep=20, seed=0, dim=3):
         """Same measures for random orthonormal projections of X (null reference)."""
         rng = np.random.default_rng(seed)
         rows = []
         for _ in range(n_rep):
             R, _ = np.linalg.qr(rng.normal(size=(X.shape[1], dim)))
             rows.append(global_structure(X, X @ R))
         return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
                 for k in rows[0]}
     ```
     and report the baseline in Table `tab:scope` (one row "random orthogonal projection" per model).

### Problem 2. "GPT-2 has the most faithful t-SNE and UMAP projections" holds only for M_T; by the framework's own global criterion (Q_NX) it is false

- **Category:** error (claim of the Abstract not supported). **Priority:** high.
- **Passages:** Abstract, l. 70 to 72 ("GPT-2 has the most faithful t-SNE and UMAP projections and BERT, with the same 768 dimensions, the least"); Discussion, l. 906 to 913.
- **Explanation.** Lee and Verleysen (2009) propose Q_NX as the global quality measure ("overall quality") and B_NX as the behaviour indicator; M_T alone measures only hard intrusions. From Table `tab:main` and from the sensitivity analysis (5 seeds, K=10):
  - t-SNE p=5: Q_NX Qwen 0.482 ± 0.002 > GPT-2 0.453 ± 0.007; M_C Gemma 0.907 (seed 42) > GPT-2 0.898.
  - UMAP: Q_NX Qwen 0.491 ± 0.004 > GPT-2 0.476 ± 0.002.
  - Only in t-SNE p=30 does GPT-2 also lead in Q_NX (0.493 ± 0.003).
  The differences in Q_NX exceed the SD between seeds several times, so it is not noise: the "most faithful model" changes with the measure. The part "BERT the least" holds up better (lowest Q_NX at p=30 and UMAP; at p=5, Gemma 0.435 and BERT 0.429 are 2 SD apart).
- **Source:** Lee and Verleysen 2009, https://perso.uclouvain.be/michel.verleysen/papers/neurocomputing09jl.pdf (Eqs. 22 to 25, p. 1434; Q_NX as overall quality).
- **Proposed correction.** Abstract: "Third, faithfulness differs between models independently of dimension: by trustworthiness, GPT-2 has the most faithful t-SNE and UMAP projections and BERT, with the same 768 dimensions, the least; by the overall quality Q_NX, Qwen leads under t-SNE (perplexity 5) and UMAP, and BERT remains among the least faithful." Discussion: replace "has the highest trustworthiness" by a sentence that cites both measures and says explicitly that the ordering between models depends on the measure, which reinforces H1.

### Problem 3. The use of `metric="cosine"` inside t-SNE and Isomap is not neutral, contrary to what Section II-A suggests

- **Category:** methodological weakness. **Priority:** medium-high.
- **Passages:** DOCS.tex l. 168 to 173 ("the neighbour ranks used by every metric below are identical whichever of the two metrics is used"); Table `tab:projection-parameters`, l. 464 and 468 ("cosine"); `ensy/projection.py` l. 21 to 33.
- **Explanation.** The cosine/Euclidean equivalence after normalisation holds for **ranks** (and therefore for the evaluation metrics), but the projection algorithms consume distance **values**, and 1 − cos θ = ‖û − v̂‖²/2 (square of the chord).
  - **t-SNE:** in the installed scikit-learn 1.6.1 (`sklearn/manifold/_t_sne.py`, l. 957 to 958 in the exact branch and l. 1009 to 1015 in Barnes-Hut), any non-Euclidean metric is **squared** before the Gaussian kernel. With cosine, the input kernel becomes exp(−(‖û−v̂‖²/2)²/2σ²) = exp(−‖û−v̂‖⁴/8σ²), which is not the Gaussian kernel in Euclidean distance of Eq. 1 of van der Maaten and Hinton. The library's code itself comments: "the method was derived using the euclidean method as in the input space. Not sure of the implication of using a different metric."
  - **Isomap:** the k-NN graph receives weights 1 − cos = chord²/2 and the geodesics become sums of squared chords; since (a+b)² ≥ a²+b², paths with many short hops are favoured, and the estimate no longer approximates the geodesic distance that justifies the method.
  - **Measured effect** (same seed 42, K=10, Euclidean metric instead of cosine on the same L2-normalised vectors): the Isomap B_NX **changes sign** in Gemma (+0.012 → −0.008) and BERT (+0.012 → −0.004) and drops from +0.028 to +0.006 in Qwen; the B_TC of t-SNE p=30 changes sign in Qwen, Gemma and BERT; the M_C of Gemma t-SNE p=30 drops from 0.909 to 0.874. The main pattern of the t-SNE B_NX (positive at p=5 except BERT, negative at p=30) **holds**, which is good news for the central finding.
- **Sources:** van der Maaten and Hinton 2008, https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf (Eq. 1, p. 2581: Gaussian over ‖x_i − x_j‖²); source code of the installed scikit-learn 1.6.1 in `/home/claude/venv/lib/python3*/site-packages/sklearn/manifold/_t_sne.py` (read locally). The statement about the geodesic construction of Tenenbaum et al. (Science 2000) is my own deduction; I **did not verify** the text of the paper (paywall).
- **Proposed correction.** Preferred option: use `metric="euclidean"` in t-SNE and Isomap on the already L2-normalised vectors (same ranks, canonical kernel and geodesics) and keep cosine in UMAP, or Euclidean in all for uniformity. Minimum option: keep the configuration and (a) replace the sentence at l. 171 to 173 by "As a consequence, the neighbour ranks used by every metric below are identical whichever of the two metrics is used in the original space; the projection algorithms, however, consume distance values, and with `metric="cosine"` scikit-learn's t-SNE squares 1 − cos θ and Isomap sums it along graph paths, which is not equivalent to the Euclidean versions."; (b) report the robustness to the metric in a short table and (c) not interpret the sign of the Isomap B_NX (l. 904 and Table `tab:main`), which is not robust.

### Problem 4. Comparative claims that do not survive the dispersion between seeds, and SNS/r_dens absent from the sensitivity analysis

- **Category:** weakness. **Priority:** medium.
- **Passages:** l. 899 to 900 ("UMAP reaches the highest trustworthiness in every model"); l. 492 to 494 (the protocol says that H3 compares SNS and ρ_D "against the seed-to-seed spread"); Table `tab:sensitivity` (has neither SNS nor r_dens); Abstract l. 75 ("better than t-SNE in three of the four models", without saying which perplexity).
- **Explanation.** In GPT-2, the UMAP M_T = 0.917 ± 0.003 and that of t-SNE p=30 = 0.915 ± 0.003: indistinguishable. The protocol promises to compare H3 against the dispersion of the seeds, but the sensitivity table shows neither SNS nor r_dens, although the JSON contains them (SNS of t-SNE p=5 with SD of up to 0.112). For ρ_D in GPT-2, UMAP 0.347 ± 0.031 vs t-SNE p=5 0.354 ± 0.021 is also a tie. The Abstract says "better than t-SNE in three of the four models", but this only holds against p=30; against p=5 it would be "four of four" by seed 42, and a tie in GPT-2 by the seeds.
- **Source:** the work's own data (`results/sensitivity_c2416895b599.json`).
- **Proposed correction.** (a) Add to Table `tab:sensitivity` the columns Q_NX, SNS (or the replacement of Problem 1) and r_dens(10). (b) Adopt an explicit rule, for example: "a difference is reported as an ordering only when the two means differ by more than twice the larger SD", and apply it to the text. (c) l. 899: "UMAP reaches the highest trustworthiness in every model, tied with t-SNE at perplexity 30 in GPT-2 (0.917 ± 0.003 vs 0.915 ± 0.003)". (d) Abstract: "better than t-SNE at perplexity 30 in three of the four models".

### Problem 5. The sign of the PCA r_dens depends on the choice of the neighbour set; document the choice and the sensitivity

- **Category:** weakness. **Priority:** medium.
- **Passages:** Section II-E, l. 330 to 343; Discussion, l. 943 to 951 ("PCA inverts local density"); `ensy/quality.py` l. 106 to 143.
- **Explanation.** ENSy computes R_K^Y with the K neighbours **of the projected space**. This is consistent with densMAP, in which the radius in the embedding uses weights of the embedding itself (Q_ij, or a kernel P′ calibrated in the embedding). I checked the claim about Qwen: the function words are the densest category in the original space (mean log R = 0.324 against 0.437 for the nouns) and the sparsest in PCA (−4.73 against −6.36), and the correlation is also negative **within** each category (−0.10 to −0.36), so it is not just an effect between categories. However, if the projected radius is measured over the **original neighbours** of each point (the variant "how much the true neighbours spread"), the PCA correlation becomes +0.03 (Qwen), +0.13 (GPT-2), +0.16 (Gemma), +0.69 (BERT), and that of Isomap rises from 0.17 to 0.65 in Qwen. The two variants answer different questions: apparent density in the figure vs. dispersion of the true neighbours. The sentence "regions that are dense in the original space are sparse in the PCA projection" holds for the first. In addition, densMAP reports R² (squared Pearson); ENSy reports r to keep the sign, which is better, but this only appears in the docstring, not in the paper.
- **Source:** Narayan, Berger, Cho, densMAP bioRxiv preprint, https://www.biorxiv.org/content/10.1101/2020.05.12.077776v1.full (R_e with weights of the embedding; "Pearson correlation coefficient (R²) between log R ...").
- **Proposed correction.** At l. 341 to 343, add: "R_K^Y uses the K nearest neighbours in the projection, as densMAP uses the embedding's own affinities, so r_dens compares the apparent density of the picture with the original density. densMAP reports R²; ENSy reports r to keep the sign." At l. 943, qualify: "PCA inverts the apparent local density...", and state in a note that with the original neighbours the PCA correlation lies between +0.03 and +0.69.

### Problem 6. R_NX(K) and the AUC over the whole range of K are missing, which the code already computes and which test H3 without depending on scale

- **Category:** suggestion. **Priority:** medium.
- **Passages:** l. 479 to 482 (K ∈ {5, 10, 15, 20} "presented as curves"); `ensy/coranking.py` l. 90 to 91 (R_NX computed and never reported).
- **Explanation.** Four values of K between 1% and 5% of N do not form a curve, and the co-ranking framework is precisely the tool that answers "global structure" without the scale ambiguities of Problem 1: it suffices to look at large K. R_NX(K) = ((N−1)Q_NX − K)/(N−1−K) removes the random baseline K/(N−1) (0 = random, 1 = perfect) and AUC_lnK = Σ_K R_NX(K)/K ÷ Σ_K 1/K summarises the curve. I computed, with the canonical layouts (UMAP included):
  - AUC_lnK: t-SNE p=30 is the largest in all four models (0.448 to 0.507), t-SNE p=5 comes second (0.439 to 0.478), UMAP 0.360 to 0.381, PCA and Isomap 0.198 to 0.273.
  - R_NX(100): UMAP > t-SNE p=30 in all four models, by small margins (Qwen 0.344 vs 0.323; GPT-2 0.394 vs 0.386; Gemma 0.421 vs 0.412; BERT 0.310 vs 0.305). R_NX(200): UMAP > t-SNE p=30 in three (not in GPT-2: 0.259 vs 0.342); in Gemma and BERT, Isomap and PCA are the best at K=200 (Gemma Isomap 0.547; BERT PCA 0.466).
  This gives H3 a rank-based reading, consistent with ρ_D, and shows that the answer depends on the scale K, which is exactly the point of H1.
- **Sources:** Kraemer, Reichstein, Mahecha, "dimRed and coRanking", R Journal 2018, https://journal.r-project.org/archive/2018/RJ-2018-039/RJ-2018-039.pdf (Eqs. 14, 15, 18, 19; R_NX attributed to Lee et al. 2013); Lee and Verleysen 2009 (link above), who recommend reading the curves over a wide range of K.
- **Proposed correction.** Add a figure with R_NX(K) for K = 1..N−2 on a logarithmic axis (one per model) and an AUC_lnK column in Table `tab:main`; in the protocol, define H3 also as "R_NX(K) for K ≥ N/4". The `server` already computes up to K=50; for the figure a loop over `metrics_from_q(Q, K)` suffices.

### Problem 7. Null baselines are missing for all measures

- **Category:** suggestion (that strengthens existing claims). **Priority:** medium.
- **Passages:** l. 891 to 897 ("Projections inflate category separation"); Tables `tab:main` and `tab:scope`.
- **Explanation.** An examination panel will ask whether the "inflation" of the Silhouette is not a trivial effect of reducing the dimension (distance concentration in high dimension). I computed random orthogonal projections to 3D (20 per model): Silhouette = −0.009 to −0.018 and DB = 7.2 to 9.4, that is, **worse** than in the original space (Silhouette 0.025 to 0.048; DB 5.5 to 7.2). Therefore the inflation is **not** an effect of dimension; it comes from the directions chosen by the algorithms. This reinforces the authors' conclusion and should be in the paper. The same baseline qualifies B_NX: random projections have B_NX(10) = +0.006 to +0.009 (SD 0.002 to 0.004), Q_NX ≈ 0.05 and M_T ≈ 0.55. Values reported such as Gemma UMAP (+0.005), GPT-2 Isomap (+0.008) and Gemma/BERT Isomap (+0.012) are of the same order as that of a projection without structure, and should not be read as "intrusive".
- **Source:** Smelser et al. (link above) use a random layout as a reference for the same reason.
- **Proposed correction.** Add a row "random orthogonal projection (mean ± SD of 20)" per model in Tables `tab:main` and `tab:scope`, and in the Discussion: "A random orthogonal projection to three dimensions lowers the Silhouette below its original-space value (−0.01 to −0.02), so the inflation is produced by the algorithms' choice of directions, not by the reduction in dimension." Also declare that |B_NX| ≲ 0.01 is indistinguishable from a random projection.

### Problem 8. Silhouette of the original space with a different metric from the projection

- **Category:** weakness. **Priority:** medium-low.
- **Passages:** l. 296 to 297 ("Silhouette with the cosine metric, DB with the Euclidean distance on the unit sphere"); Table `tab:highdim`; `ensy/experiment.py` l. 135.
- **Explanation.** The Silhouette uses distance values, not ranks; hence the cosine/Euclidean equivalence does not apply. 1 − cos = chord²/2, and the Silhouette with cosine is the Silhouette over the squared chord. The comparison "original vs projected" (l. 891 to 894) mixes cosine (original) with Euclidean (projection). With the Euclidean chord, the original Silhouette is even smaller: 0.016 (Qwen), 0.026 (GPT-2), 0.023 (Gemma), 0.014 (BERT). The conclusion does not change, but the comparison becomes coherent, and DB is already Euclidean.
- **Source:** my own computation with `sklearn.metrics.silhouette_score`.
- **Proposed correction.** Report the original Silhouette with `metric="euclidean"` (chord) as the main value and the cosine one in parentheses; update "Silhouette 0.025--0.048" at l. 892 to "0.014 to 0.026 (Euclidean chord; 0.025 to 0.048 with cosine)".

### Problem 9. H1 is almost unfalsifiable as formulated

- **Category:** weakness. **Priority:** low-medium.
- **Passages:** l. 111 to 112 and l. 490 to 491 ("H1 holds if no configuration is best on every measure").
- **Explanation.** With seven measures that capture properties known to be in conflict (local neighbourhood, separation, global distances, density), the chance of a single configuration winning on all of them is negligible; the "confirmation" of H1 is not very informative. An examination panel will point this out.
- **Proposed correction.** Reformulate H1 in a testable way, for example: "the ranking of the five configurations by neighbourhood preservation (Q_NX at K=10) differs from their ranking by global structure (ρ_D) in every model", measured by Kendall τ between the two orderings, with the result reported (and, if possible, compared with the dispersion of the seeds). Or explicitly accept that H1 is a descriptive hypothesis.

### Problem 10. Initialisation as a confounder of H3 and incomplete "written out" parameters

- **Category:** suggestion / wording. **Priority:** low-medium.
- **Passages:** l. 449 to 451 ("library defaults are written out"); Table `tab:projection-parameters`; `projection.py` l. 31 to 32.
- **Explanation.** t-SNE uses PCA initialisation and UMAP uses, by default, spectral initialisation (Laplacian eigenmaps), which is written neither in the table nor in `PARAMS`. Kobak and Linderman show that the supposed global advantage of UMAP over t-SNE is attributable to the initialisation; the UMAP paper itself (Sec. 6) acknowledges this. Since both use informative initialisations here, this is defensible, but it must be said when discussing H3. Also missing from the table: UMAP's `init`, `n_epochs`, `spread`, `negative_sample_rate`; t-SNE's `early_exaggeration=12` (it is in the code, not in the table); Isomap's `path_method` and `eigen_solver`.
- **Sources:** Kobak and Linderman (link above); McInnes, Healy, Melville, arXiv:1802.03426, https://arxiv.org/pdf/1802.03426 (Secs. 4.3, 5.1, 6).
- **Proposed correction.** Add `"init": "spectral"` (and the others) in `PARAMS["umap"]` and in the table; in the Discussion of H3: "Both methods start from an informative initialisation (PCA for t-SNE, spectral for UMAP), which Kobak and Linderman identify as the main source of differences in global structure between them."

### Problem 11. The decomposition B_NX,i is only by row; the interpretation "contribution of the token" is partial

- **Category:** suggestion. **Priority:** low.
- **Passages:** l. 266 to 280; l. 589 to 599; `coranking.py` l. 110 to 122.
- **Explanation.** B_NX,i accounts for the events in the neighbourhood **of point i** (i as the query). A token that is an intruder in many neighbourhoods of others (a *hub* of the projection) does not appear in its own B_NX,i. Since Q = Σ_j q^(·,j) also decomposes exactly by column (j as neighbour), there is a second exact decomposition, equally cheap.
- **Proposed correction.** Replace "the token's net contribution to intrusive or extrusive behaviour" by "the intrusive or extrusive behaviour of the token's own neighbourhood"; optionally, offer in the viewer the count of times the token is a false neighbour (column of LL_K), which is what the user usually looks for visually.

### Problem 12. Wording and precision of citations

- **Category:** wording. **Priority:** low.
  1. **l. 308, "Normalised (Kruskal) stress".** Kruskal (1964) is associated with **non-metric** stress and Kruskal's stress-1 normalises by the distances of the layout, not by the original ones. Smelser et al. say that normalised stress is "perhaps often confused" with Kruskal's non-metric stress, and ZADU cites Kruskal only for `nm_stress`. Correct to "Normalised stress \cite{r25}". Sources: https://arxiv.org/pdf/2408.07724 and https://hyeonword.com/zadu/measures/.
  2. **l. 185 to 186, citation of van der Maaten and Hinton.** The original text is "typical values are between 5 and 50" (p. 2582); in quotation marks, the sentence must be literal. Source: https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf.
  3. **l. 513 to 515, "to 10⁻¹² for every K".** The test covers K ∈ {5, 10, 15, 20} on a synthetic Euclidean cloud; write "for K ∈ {5, 10, 15, 20} on a synthetic cloud".
  4. **l. 945 to 948.** The paragraph speaks of **Qwen** ("In Qwen, function words form the densest region...") and refers to Fig. `fig:projections-gemma`, which shows **Gemma 2**. I checked that the inversion also occurs in Gemma (function words: original log R 0.183, the densest; in PCA −4.91, the sparsest), so it suffices to say "as in Gemma 2 (Fig. ...)" or point to the Qwen animation.
  5. **Isomap.** State that the k-NN graph was connected in all four models (N_evaluated = 438 in every row of the JSON, no word removed); today the reader does not know whether the giant-component policy had any effect.
  6. **l. 482 to 483, citation of Venna and Kaski 2006, p. 894.** I confirmed the literal sentence ("a human analyst usually looks at a handful (say 10) data points around it") in the preprint version at https://research.cs.aalto.fi/pml/papers/wsom05-nn.pdf; the page number in the journal **not verified**.
  7. **l. 197, "[note 19]" of Tenenbaum et al.:** **not verified** (paywall).
  8. Add DOIs where missing: r1 (10.1016/j.neucom.2008.12.017), r8, r10, r11, r12, following the IEEE standard.

---

## 4. Checks carried out

All scripts are in `/tmp/revA/` (outside the repository; nothing in `/home/claude/ensy` was changed). Python: `/home/claude/venv/bin/python -I`.

1. **Repository tests:** `pytest tests/test_coranking.py tests/test_quality.py` → 38 passed.
2. **Code review vs. primary source:** `coranking.py` (rank_matrix, coranking_matrix, _blocks, _g_k, metrics_from_q, local_b_nx) and `quality.py` (scale_normalised_stress, global_structure, local_radius, local_density) checked against Lee and Verleysen 2009 (Eqs. 9, 22 to 27), Lee and Verleysen 2008 (FSDM), Venna and Kaski (Eq. 14 of the preprint), Smelser et al. (Sec. 3.2.3) and densMAP. No implementation error found. I checked by hand: promotion from rank m to 1 → B_NX,i = (m−2)/K; |B_NX,i| ≤ (K−1)/K; a hard intrusion at rank l generates K−l mild extrusions.
3. **Reproduction of the canonical result** (`/tmp/revA/recompute.py`): `experiment.run_config` on the L2-normalised `.npy` files, comparing M_T, M_C, Q_NX, B_NX, B_TC (K=5,10,15,20), SNS, ρ_D, DB and Silhouette with `results/main_c2416895b599.json`. Maximum difference: PCA ≤ 4.4×10⁻¹⁶; t-SNE p=5 and p=30 ≤ 5.6×10⁻¹⁷; Isomap ≤ 1.06×10⁻⁶; UMAP 3.1×10⁻² to 5.1×10⁻² (expected on this machine with AVX-512). The layouts in `layouts-f49da0f/*.npz` reproduce the canonical metrics, UMAP included, and were used in the following analyses.
4. **Identity and baselines of SNS** (`analysis.py`, `sns2.py`): SNS = √(1−c²) confirmed in the 20 configurations; CV of the original distances 0.036 to 0.058; SNS of constant distances 0.036 to 0.058; random orthogonal projection 0.386 to 0.388; i.i.d. Gaussian 0.391 to 0.397; i.i.d. uniform ball 0.346 to 0.350; Spearman(SNS, CV_δ) per model 0.90 to 1.00; Pearson of the distances per configuration and random baseline 0.079 to 0.124.
5. **Random baselines** (20 orthogonal projections per model): ρ_D 0.058 to 0.106; Silhouette −0.009 to −0.018; DB 7.2 to 9.4; M_T 0.55 to 0.57; Q_NX 0.046 to 0.055; B_NX +0.006 to +0.009; r_dens 0.01 to 0.09.
6. **R_NX(K) and AUC_lnK** for K = 1..436 with the canonical layouts (values in Problem 6).
7. **Density:** r_dens with neighbours of the space itself (reproduces the canonical one) vs. original neighbours (Problem 5); mean log R per category in Qwen and Gemma, original vs PCA, and correlation within each category.
8. **Robustness to the input metric** (`metric.py`): t-SNE p=5, p=30 and Isomap with `metric="euclidean"` vs `"cosine"`, seed 42 (Problem 3).
9. **Library source:** reading of `sklearn/manifold/_t_sne.py` (installed 1.6.1) confirming that non-Euclidean metrics are squared.
10. **Claims of the text checked against the JSON that passed:** UMAP with the highest M_T and the best Silhouette/DB in every model; Isomap with M_T below PCA in three models (not GPT-2) and B_TC between +0.057 and +0.117; t-SNE p=30 with higher DB than PCA in three models (not Gemma); maximum ρ_D of Isomap in three models and of t-SNE p=30 in GPT-2; maximum r_dens of t-SNE p=30 in three models (Gemma: Isomap 0.607 vs 0.597); caption of Fig. `fig:curves-bnx` (BERT p=5: |B_NX| ≤ 0.0119 at every K; p=30 negative at every K and model); "median of 98% of the tokens with |B_NX,i| ≤ 0.3, minimum 85% at K=5" (I obtained median 98.4% and minimum 86.1%, at K=5); no word removed by Isomap.

## 5. Recommendation

**Major revisions.**

The instrumental part, which is the declared contribution (implementation of co-ranking, per-token decomposition, validation and reproducibility), is correct and above the standard for this level; I found no implementation error. The finding on the sign of the t-SNE B_NX is solid and robust to the checks I made. However, two conclusions that appear in the **Abstract** do not hold as they stand: (1) the verdict on H3 ("not their proportions") rests on SNS, which on these data measures the uniformity of the projected distances and is matched by random layouts (Problem 1); (2) "GPT-2 has the most faithful t-SNE and UMAP projections" holds only for M_T and is contradicted by Q_NX beyond the dispersion between seeds (Problem 2). Moreover, the choice `metric="cosine"` inside t-SNE and Isomap changes results (the sign of the Isomap B_NX is not robust), and null baselines are missing that the examination panel will certainly ask for. The corrections are direct (text, two columns, an R_NX figure and a random baseline) and do not require redoing the main experiment; once these changes are made, I would recommend acceptance.
