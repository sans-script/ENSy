# Peer review, Reviewer A (round 3): decisions on every open point

**Expertise:** evaluation of dimensionality reduction (co-ranking matrix, trustworthiness and continuity, Q_NX, R_NX and its log-K area, B_NX, stress, density preservation, neighbourhood hit).

**Material:** `docs/review/round3_brief.md`; my rounds 1 and 2; `PEER_REVIEW_REPORT.md`; `docs/DOCS.tex` and `ensy/` on branch `dev` (HEAD 0d261f4); `results/*_c2416895b599.json` and `results/main_layouts_c2416895b599.npz` (four-model canonical run); embeddings in `/mnt/user-data/uploads/embeddings/` with the dataset of commit 898e451.

**Scripts and outputs** (all in `/home/claude/review_round3/A/`, run with `/home/claude/venv312/bin/python`; nothing in the repository was changed except this file):

| Script | What it does | Output |
|---|---|---|
| `design_check2.py` | reproduces `model_comparison` exactly (same seed, 200 subsets of 350) and adds the full-sample difference, the subsample mean with K scaled to 8, the point-level SE and the delete-d jackknife SE | `out/design_check2.txt`, `out/kscale_summary.txt` |
| `run_resampling_sub.py` | runs `ensy.experiment.run_resampling` unchanged for PCA, UMAP and Isomap (t-SNE took about 30 s per run on this 2-core machine, so the 600 t-SNE runs were not feasible here), four models, 50 repetitions; then the fixed-layout spread on the same 50 subsets | `out/resampling_sub.json`, `out/resampling_analysis.txt` |
| `percentile_mc.py` | Monte Carlo error of a 2.5% percentile taken from R values | `out/percentile_mc.txt` |
| `reflection_check.py` | metrics of a layout and of its reflection | `out/reflection_check.txt` |
| `ab_check.py` | UMAP `find_ab_params(1.0, 0.1)` with and without the ENSy kernel pins | `out/ab_check.txt` |
| `b6_check.py` | lexical controls as `ensy.experiment` computes them, their chance levels, and genuine 2-D projections of the five configurations | `out/b6_check.txt`, `out/b6_check.json` |
| `c_numbers.py`, `bnx_k.py` | numbers for C1 to C4 from `results/*.json` | `out/c_numbers.txt`, `out/bnx_k.txt` |

(`design_check.py` is an earlier, slower version of `design_check2.py` that I stopped; its partial output agrees with it.) The committed `results/robustness_c2416895b599.json` is still the one-seed version; the five-seed robustness run described in the brief has no results file yet, so robustness numbers below are one seed.

All ENSy numbers below are from the four-model run. The decisions are about designs and wording; the numbers must be regenerated on the six-model run.

---

## A1. Procrustes with reflection in the figures

The orthogonal Procrustes problem asks for the nearest orthogonal matrix, and the version restricted to rotations is a separate, constrained problem (Wahba, Kabsch) in which the smallest singular value is replaced by +1 or -1 so that the determinant is positive (Wikipedia, "Orthogonal Procrustes problem", text fetched in this session; the original solution is attributed there to Schönemann's 1964 thesis and his 1966 Psychometrika paper). The unconstrained solution therefore never fits worse than the rotation-only one; B's residuals (0.68 against 0.98, Qwen Isomap, round 2) show how much better it fits here. I did not recompute B's residuals.

Is a reflected layout an equally valid view? For every measure in the paper, yes. `reflection_check.py` applies diag(1, 1, -1) and a random orthogonal matrix with det = -1 to the canonical Qwen Isomap layout: the largest change in any pairwise distance is 0.0 and 1.3e-15, and the largest change in M_T, M_C, Q_NX, B_NX at K = 5, 10, 20 is 0.0. Every ENSy measure is a function of the pairwise distances, so none can tell a layout from its mirror image. What a reflection does change is handedness: the static figure can be the mirror image of what the viewer shows for the same model and algorithm. A reader who compares a figure with the viewer has to be told.

**Decision:** adopt the reflection (orthogonal Procrustes without the determinant constraint), with a stated limit. The text must say "rotated or reflected" (DOCS.tex l. 1006 already does) and add one sentence: "A reflection leaves every pairwise distance, and therefore every measure in this paper, unchanged; the figure may be the mirror image of the viewer's default orientation." C's request for det = +1 is rejected: it buys handedness agreement with the viewer at the cost of a worse alignment, and the figures exist to compare layouts with each other, not with the viewer.

**Sources:** Wikipedia, "Orthogonal Procrustes problem", https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem (problem statement; restriction to rotations; Wahba's problem; Kabsch algorithm). `out/reflection_check.txt`.

---

## A2. Centring by the sample mean, not the vocabulary mean

What Mu and Viswanath actually do: in Section 2, μ is "the average of all v(w)'s", μ = 1/|V| Σ_{w∈V} v(w), over the vocabulary V of the representation; Algorithm 1 (Section 2.1) then runs PCA on the centred vectors of V and removes the top D components ("a good rule of thumb is to choose D approximately to be d/100", Section 2.1); Section 1 says "our dominating vectors are over the entire vocabulary of the language" (arXiv:1702.01417, full text fetched). ENSy's `centred()` (`ensy/experiment.py`, l. 157 to 161) removes the mean of the 438 analysed words and removes no principal component. It is therefore not their post-processing, and the docstring's citation must not suggest that it is.

There is published support for centring at the mean of the analysed set when the purpose is hubs: Suzuki et al. (EMNLP 2013) describe centring as "a transformation of feature space in a way that the origin of the space is moved to the data centroid (sample mean)", motivated by "the observation that the objects similar to the data centroid tend to become hubs" (Radovanović et al. 2010), and conclude that "centering similarity matrices reduces the emergence of hubs" (Sections 1 and 8, via NotebookLM d811). Radovanović et al. (2010, Section 4.1) report that "points closer to the mean tend to become hubs" (via NotebookLM d811). ENSy's question in the robustness variant is exactly that one: is the hubness of these 438 words, and the projection deficit that goes with it, produced by their common direction? For that question the centroid of the analysed set is the relevant one, because the neighbourhoods being ranked are those of the 438 words.

The limit is just as clear. The sample mean depends on the composition of the sample (146 words per category, frequent single-token words). It says nothing about the common direction of the full vocabulary, which is what the softmax-invariance argument of B (round 2) is about.

**Decision:** adopt the sample mean as the final choice, with the stated limit, and close the point instead of leaving it as an extension. The paper must say, in Section II-A and in the caption of the robustness table: "Centred: the mean of the 438 analysed vectors is removed and the vectors are renormalised, as hub-reduction by centring moves the origin to the centroid of the data at hand [Suzuki et al. 2013]. This is not the post-processing of Mu and Viswanath, who remove the vocabulary mean and the leading principal components [Mu and Viswanath 2018, Sec. 2]; the variant tests whether the common direction of this sample shapes its neighbourhoods, not whether the vocabulary-wide common direction does." The conclusion's list of "natural extensions" must not mention the vocabulary mean. Add Suzuki et al. 2013 to the bibliography and correct the docstring of `centred()`.

**Sources:** J. Mu and P. Viswanath, "All-but-the-Top: Simple and effective postprocessing for word representations", ICLR 2018, arXiv:1702.01417, https://arxiv.org/pdf/1702.01417 (Sec. 1; Sec. 2, definition of μ; Sec. 2.1, Algorithm 1 and choice of D). I. Suzuki, K. Hara, M. Shimbo, M. Saerens, K. Fukumizu, "Centering similarity measures to reduce hubs", EMNLP 2013, pp. 613 to 623 (Introduction; Sec. 8), NotebookLM d811 answer quoting the text. M. Radovanović, A. Nanopoulos, M. Ivanović, "Hubs in space", JMLR 11, 2010 (Sec. 4.1), NotebookLM d811.

---

## A3. Subsampling with re-projection (`run_resampling`)

This is the item where I disagree most with the current design, and with my own round 2 proposal.

### A3.1 The fixed-K estimand changes inside a subsample

`model_comparison` and `run_resampling` both evaluate Q_NX at K = 10 inside a subset of n = 350 words. Q_NX(K) is the average neighbourhood agreement Σ_i |ν_i^K ∩ n_i^K| / (KN) (Lee, Peluffo-Ordóñez and Verleysen, ESANN 2014, unnumbered definition; fetched), and K acts as a scale parameter (Lee and Verleysen 2009, Sec. 5.1, p. 1438: "Considering that K is a sort of scale parameter, ..."; NotebookLM 8bbb). Ten neighbours among 350 words are a coarser neighbourhood than ten among 438. The subsample mean is then not an estimate of the full-sample difference the paper's sentences are about.

`design_check2.py` reproduces the 30 entries of `model_comparison` in `results/main_c2416895b599.json` exactly (all means and percentile limits agree to 4 decimals). Over those 30 pairs, the mean absolute gap between the subsample mean at K = 10 and the full-sample difference is 0.0062 (max 0.0138). That is about one subsample SD (0.006 to 0.010). With K scaled to keep K/(N-1) (K = 8 in 350 words) the gap drops to 0.0018 (max 0.0041) (`out/kscale_summary.txt`). Examples: UMAP Qwen - GPT-2 is +0.003 in Table `tab:modelcomp` but +0.012 on the full sample (+0.012 at K = 8); t-SNE p = 5 GPT-2 - BERT is +0.023 in the table and +0.011 on the full sample.

### A3.2 The interval describes 80% subsamples, not the sampling error of the 438-word value

The spread of a statistic over subsets of size n - d drawn without replacement is smaller than the spread of the full-sample statistic. The delete-d jackknife corrects this by the factor (n - d)/d on the variance (McIntosh 2016, Sec. 2, fetched; consistent when √n < d < n - 1, ibid.; Shao and Wu 1989 give the conditions on d for non-smooth statistics, abstract fetched). Here (n - d)/d = 350/88, so the SE is about 2.0 times the subsample SD. Using the full-sample difference ± 1.96 jackknife SE instead of the raw percentile range, **8 of the 30 starred or unstarred decisions in Table `tab:modelcomp` change** (all from "distinguished" to "not distinguished": for example PCA Qwen - GPT-2, PCA Gemma 2 - BERT, t-SNE p = 5 GPT-2 - BERT, t-SNE p = 30 Qwen - GPT-2, Isomap Qwen - GPT-2; `out/design_check2.txt`). The point-level SE sd(d_i)/√N, which treats each word's 10-NN overlap as one observation, gives values only 1.1 to 1.3 times the subsample SD. The two corrections bracket the truth: the point-level one ignores that the neighbours are sampled too, and the jackknife assumes a smooth statistic. I cannot say from a source which one is right for co-ranking statistics, and I found none that addresses it. The honest conclusion is that the current intervals are a lower bound on the uncertainty.

### A3.3 Fifty repetitions and a percentile interval

For a percentile endpoint, Hesterberg (2014, Sec. 3.6, fetched) argues that keeping the Monte Carlo error of the 2.5% and 97.5% endpoints within 10% takes r ≥ 15000 resamples, that r ≥ 5000 suffices for an interval built from the resampling SE, and recommends r = 10000 for routine use; he also notes that percentile intervals "badly under-cover in small samples" (abstract) and are too narrow (Sec. 3.2, 5.3). Those numbers are for the bootstrap; the same order-statistic arithmetic applies to any percentile of R replicates. `percentile_mc.py`: from R = 50 normal replicates, the 2.5% endpoint computed with `np.percentile` lands on average at -1.80 SD instead of -1.96 SD, with a Monte Carlo SD of 0.32 SD; at R = 200 it is -1.91 ± 0.18; at R = 1000, -1.95 ± 0.08. With 50 repetitions the interval is biased inwards by about 8% and each endpoint wobbles by a third of a replicate SD, enough to flip a decision when an endpoint sits near zero.

### A3.4 Does re-projection add variability, and does it change the decisions?

`run_resampling_sub.py` (PCA, UMAP, Isomap; 50 repetitions; the code unchanged): the SD of Q_NX(10) with re-projection is 0.91 to 1.40 times the fixed-layout SD for PCA, 1.13 to 1.34 for UMAP, and 1.24 to 1.50 for Isomap (`out/resampling_analysis.txt`). Isomap is deterministic, so its extra variability comes from rebuilding the neighbourhood graph on a different word set, which the fixed-layout analysis cannot see. B was right in round 2. On the same 50 subsets, the decision "interval excludes zero" differs between the two analyses for PCA Gemma 2 - BERT (fixed: excludes; re-projected: does not) and UMAP Gemma 2 - BERT (fixed with 200 subsets in the paper: does not; re-projected: +0.025 [+0.009, +0.045], excludes). The UMAP mean itself moves (+0.014 fixed, +0.025 re-projected). That is the A3.1 effect again: `n_neighbors = 15` among 350 words is a different relative scale, as K = 10 is.

### A3.5 Other design points

* **Pairing.** Pairing by subset is correct and useful: it removes the between-subset variance shared by two models. Giving the two models the same seed index adds nothing, because the same seed on different inputs does not produce correlated layouts. It does no harm either.
* **Isomap removing points.** `model_comparison` skips a configuration whose layout lost points (`experiment.py` l. 337). `run_resampling` does not: it stores `N_evaluated_min` per configuration but subtracts the two models' values even if Isomap kept different word sets in one repetition (l. 563 to 566). In my runs no point was ever removed (`N_evaluated_min` = 350 everywhere), so the numbers are unaffected, but the code must restrict each paired difference to repetitions where both models kept all n words, and report how many were dropped.
* **Perplexity at n = 350.** scikit-learn notes that "larger datasets usually require a larger perplexity" (TSNE documentation, via NotebookLM d811). Keeping perplexity 30 in 350 words changes its relative scale in the same direction as K. That is a stated limit, not a reason to rescale perplexity.

**Decision:** adopt the re-projection design as the analysis for statements about model differences, with four changes and a stated limit.
1. Inside each subset, evaluate at K_sub = round(K (n - 1)/(N - 1)) (8 for K = 10), so that the subsample statistic estimates the same neighbourhood scale. Report as the point estimate the **full-sample** difference, not the subsample mean.
2. Use 200 repetitions (as the fixed-layout analysis already does), or keep 50 and replace the percentile range by mean ± 1.96 SD. A percentile range from 50 values is not acceptable.
3. Skip, and count, repetitions where Isomap kept different words in the two models.
4. A difference is stated only if both analyses exclude zero: fixed-layout (word sampling only, 200 subsets) and re-projection (word sampling and projection variability).

Stated limit, in the Statistics paragraph of the Limitations: "The intervals describe the spread over random 80% subsets. By the delete-d jackknife the sampling error of a 438-word value is up to twice that spread, so the intervals are lower bounds on the uncertainty; under that correction 8 of the 30 orderings in Table X would not be distinguished." Table `tab:modelcomp` must also say what the mean is (full-sample difference) and how many repetitions it uses. This replaces the current sentence that the subsamples "keep the layouts fixed and therefore do not include the variation of re-projecting".

**Sources:** J. A. Lee, D. H. Peluffo-Ordóñez, M. Verleysen, "Multiscale stochastic neighbor embedding: Towards parameter-free dimensionality reduction", ESANN 2014, https://www.esann.org/sites/default/files/proceedings/legacy/es2014-64.pdf (definitions of Q_NX, R_NX, AUC_logK). J. A. Lee and M. Verleysen, "Quality assessment of dimensionality reduction: Rank-based criteria", Neurocomputing 72, 2009, pp. 1431 to 1443 (Sec. 5.1, p. 1438), NotebookLM 8bbb. A. I. McIntosh, "The jackknife estimation method", arXiv:1606.00497, 2016, https://arxiv.org/pdf/1606.00497 (Sec. 2, delete-d estimator and consistency condition). J. Shao and C. F. J. Wu, "A general theory for jackknife variance estimation", Ann. Statist. 17(3), 1989, https://projecteuclid.org/journals/annals-of-statistics/volume-17/issue-3/A-General-Theory-for-Jackknife-Variance-Estimation/10.1214/aos/1176347263.short (abstract only). T. Hesterberg, "What teachers should know about the bootstrap", arXiv:1411.5279, 2014, https://arxiv.org/pdf/1411.5279 (abstract; Secs. 3.1, 3.2, 3.6, 5.3). scikit-learn TSNE documentation, parameter `perplexity`, NotebookLM d811. Scripts and outputs listed above.

---

## B4. Six models instead of four

* **The RoBERTa claim.** Liu et al. (2019, Sec. 4.4, fetched) say they follow Radford et al. (2019) in using byte-level BPE, with a vocabulary of "50K subword units", where BERT used a character-level BPE vocabulary of "size 30K". Section 4.4 supports "the same byte-level BPE scheme as GPT-2 at a similar vocabulary size". It does not say that the token inventory is identical. In the current `data/dataset.json` none of the 438 RoBERTa token ids equals the GPT-2 id (0 of 438), so the two vocabularies are at least ordered differently. Whether the token strings coincide must be checked from the two tokenizer files; I could not do that here (the Hugging Face Hub is not reachable from this machine).
* **What GPT-2 vs RoBERTa holds fixed.** At most the tokenizer family and the 768 width. It does not hold the training data or the training procedure fixed, so "contrasts the training objective with the vocabulary held fixed" overstates it. I make no further claim about RoBERTa's training here, because the only RoBERTa text I fetched in this session is Sec. 4.4.
* **"Balance" by count.** Three plus three is a balanced design only in the number of rows. With three models per group, the most extreme possible split in a two-group permutation comparison has probability 1/C(6,3) = 1/20 one-sided (1/10 two-sided). That is arithmetic, not a source claim. No statement "encoders differ from decoders" can be tested, and size (124M to 2.6B decoders against 110M to 150M encoders, per the brief) is confounded with the group.
* **Alternatives.** DeBERTa-v3 replaces MLM by replaced-token detection and uses "gradient-disentangled embedding sharing" between generator and discriminator (He et al., arXiv:2111.09543, abstract, via NotebookLM d811). Its input matrix is shaped by two networks, which makes "the static input embedding" harder to interpret. I would not add it. GPT-2 (124M) is already a decoder of encoder size, so the size confound can be read off one pair (GPT-2 against BERT, RoBERTa, ModernBERT) without a new model.

**Decision:** adopt the six models, with stated limits. The paper must (a) describe RoBERTa as "byte-level BPE following GPT-2 [Liu et al., Sec. 4.4]" and claim an identical vocabulary only after checking the tokenizer files; (b) drop "balance" as an argument for conclusions about architecture and say explicitly that three models per group allow description, not comparison of groups; (c) keep "the findings do not attribute causes to architecture". Not adding DeBERTa-v3 is the right call.

**Sources:** Y. Liu et al., "RoBERTa: A robustly optimized BERT pretraining approach", arXiv:1907.11692, https://arxiv.org/pdf/1907.11692 (Sec. 4.4). P. He, J. Gao, W. Chen, "DeBERTaV3", arXiv:2111.09543 (abstract), NotebookLM d811. `data/dataset.json` (token ids).

---

## B5. Cross-machine reproducibility fixes

* **UMAP a, b.** `ab_check.py` on this AVX-512 machine: with the ENSy pins, `find_ab_params(1.0, 0.1)` returns a = 1.57694346046584, b = 0.8950608779639974, identical to the values written in `ensy/projection.py` l. 43. Without the pins it returns 1.5769434602697652 and 0.8950608778515733, a relative difference of 1.2e-10. The written values are what umap-learn fits for spread 1 and min_dist 0.1, to the last bits, on an AVX2 path. Böhm et al. (2022, text after Eq. 7) describe the default kernel as 1/(1 + a d^{2b}) "with a ≈ 1.6 and b ≈ 0.9" (NotebookLM d811). The method is unchanged.
* **Isomap dense eigensolver.** Tenenbaum et al. (2000, Table 1, step 3) set the p-th coordinate to √λ_p v_p^i, with λ_p the p-th largest eigenvalue of τ(D_G), and "the global minimum of Eq. 1 is achieved by setting the coordinates y_i to the top d eigenvectors of the matrix τ(D_G)" (NotebookLM 8bbb). A dense eigendecomposition computes exactly that. ARPACK approximates the same eigenvectors iteratively. The dense solver is closer to the definition, not further from it.
* **Single-threaded BLAS, NumPy SIMD groups, numba target.** These change rounding, not the algorithm. The UMAP documentation already states that "a fixed random_state makes layout optimization single threaded so that its immediate updates remain reproducible" (UMAP Reproducibility page, umap 0.6.1 docs, NotebookLM d811). ENSy extends the same idea to the BLAS and SIMD layers.

**Decision:** adopt. The paper must remove "the cause of UMAP's dependence on AVX-512" from the conclusion's extensions (DOCS.tex l. 1361 to 1362), since it was found, and keep the round 2 statement that bit-for-bit reproduction is not stability: one unit in the last place changes a t-SNE layout as much as a seed does.

**Sources:** J. B. Tenenbaum, V. de Silva, J. C. Langford, "A global geometric framework for nonlinear dimensionality reduction", Science 290, 2000 (Table 1 step 3; text after Eq. 1; note 19), NotebookLM 8bbb. J. N. Böhm, P. Berens, D. Kobak, "Attraction-repulsion spectrum in neighbor embeddings", JMLR 23, 2022, NotebookLM d811. umap-learn, "UMAP Reproducibility" (0.6.1 docs), NotebookLM d811. `out/ab_check.txt`.

---

## B6. New analyses: 2-D measures, unambiguous subset, lemma and frequency controls

The committed `results/main_c2416895b599.json` has `two_d = null` and no lexical fields, so I ran the code paths myself (`b6_check.py`, four models, WordNet data and wordfreq 3.1.1 installed outside the repository).

**2-D measures.** The design is right: `run_config` computes a genuine 2-D projection with the same parameters (`n_components = 2`), not a 2-D view of the 3-D layout. Results (`out/b6_check.txt`):
* Q_NX(10) is lower in 2-D than in 3-D in all 20 configurations (for example Qwen PCA 0.137 against 0.205; GPT-2 t-SNE p = 30 0.455 against 0.491).
* t-SNE at perplexity 30 keeps B_NX(10) < 0 in 2-D in every model, but smaller in size: -0.008 to -0.024, against -0.032 to -0.046 in 3-D. UMAP becomes more intrusive in 2-D (+0.031 to +0.041, against +0.005 to +0.032).
* PCA and Isomap stay the two lowest by Q_NX(10) in every model in both dimensions; the order among t-SNE and UMAP changes in some models (GPT-2: t-SNE p = 30, t-SNE p = 5, UMAP in 2-D against t-SNE p = 30, UMAP, t-SNE p = 5 in 3-D).

The paper must report the 2-D table with M_T, M_C, Q_NX, B_NX, AUC_lnK, h_10 and A_sep next to the 3-D values, and say that the sign of t-SNE p = 30 survives in 2-D while its size depends on the target dimension. A projection's behaviour must be read at a stated dimension and K.

**Unambiguous subset (PTB share ≥ 0.9).** The subset is balanced (126 nouns, 125 verbs, 129 function words; chance 10-NN purity 0.332), and ranks are recomputed inside it, which is correct. In R^d the purity rises from 0.768 to 0.836 to 0.796 to 0.871 and A_sep from 0.656 to 0.703 to 0.662 to 0.727. Ambiguous words lower the purity, so the coherence of the categories is not produced by them. Adopt as designed; report the chance level of the subset.

**Lemma control: the design mixes two opposite effects.** The lemmatizer is called with the category's part of speech, so a noun and a verb can share a lemma. 17 of the 105 same-lemma pairs cross categories (for example increase/increased, issue/issued, plan/planned, orders/ordered). Excluding a cross-category same-lemma neighbour *raises* purity; excluding a within-category one lowers it. `knn_purity_excluding_lemma` excludes both. Measured in R^d:

| Model | h_10 | excluding all same-lemma | only within-category | only cross-category |
|---|---|---|---|---|
| Qwen | 0.830 | 0.824 | 0.820 | 0.834 |
| GPT-2 | 0.836 | 0.830 | 0.826 | 0.840 |
| Gemma 2 | 0.822 | 0.809 | 0.805 | 0.826 |
| BERT | 0.768 | 0.760 | 0.756 | 0.771 |

The control for "morphology inflates category purity" is the within-category exclusion: it lowers purity by 0.010 to 0.017, so inflection explains little of the coherence. Same-lemma words make 4.6% to 4.8% of the 10-NN lists.

**Frequency control: the chance level is not 1/3.** "Category purity across terciles" counts only neighbours from a different frequency tercile. Categories are distributed unevenly over the terciles (PTB tercile by category, nouns/verbs/function words: low 0/99/46, middle 93/34/20, high 53/13/80; Zipf: 64/63/19, 62/56/28, 20/27/99). The chance of sharing the category with a random neighbour from another tercile is therefore 0.254 with PTB terciles and 0.288 with Zipf terciles, not 1/3. The observed values are 0.640 to 0.739 (PTB) and 0.740 to 0.793 (Zipf). The conclusion "not only a frequency structure" stands, and is stronger against the right chance level, but the paper (l. 805 to 807) must state that level. PTB counts and Zipf frequencies correlate only moderately (Spearman 0.497, `lexical_summary`), and neighbourhoods share a tercile far above chance (tercile purity 0.51 to 0.53 with PTB, 0.57 to 0.61 with Zipf, chance about 1/3). Frequency does organise the neighbourhoods, and Zipf is the better control.

**Is purity measured on both sides the right evaluation design?** Yes, and it has published support. Nonato and Aupetit (2019, Sec. 6.2, p. 2658) warn that "the class-as-pure-cluster assumption is practically never validated in the data space before use", and that checking "the actual class separation in the data space" first is the way out (NotebookLM 8bbb). ZADU lists the neighbourhood hit as a label-based local measure (Jeon et al. 2023, Table 1). ENSy's h_10 in both spaces follows that advice. The paper cites Espadoto et al. for the neighbourhood hit; I did not open that paper in this session, so I cannot confirm its locator.

**Decision:** adopt the 2-D measures and the unambiguous subset as designed. Adopt the lemma control after one change: report the within-category exclusion as the control, the all-pairs value only next to it. Adopt the frequency control after one change: report the cross-tercile chance level (0.254 PTB, 0.288 Zipf on the four-model dataset; recompute for the six-model one), make Zipf the primary control, and keep PTB as secondary. All of this goes into the original-space table and one sentence of Section V.

**Sources:** L. G. Nonato and M. Aupetit, "Multidimensional projection for visual analytics", IEEE TVCG 25, 2019 (Sec. 6.2, p. 2658), NotebookLM 8bbb. H. Jeon et al., ZADU, 2023 (Table 1), NotebookLM 8bbb. `out/b6_check.txt`, `out/b6_check.json`.

---

## B7. Frame rate with a GPU

This is outside my field; the following are reporting requirements, not claims about any method. A fair report gives: GPU, driver, browser and version, the WebGL backend (ANGLE over D3D12 in WSL2), canvas resolution and device pixel ratio, display refresh rate and whether vsync caps the rate (a capped rate cannot show headroom), N (438 and the 3,000-point import limit), a scripted interaction (idle, orbit, K-slider drag, probe), warm-up excluded, and **frame-time** statistics (median, 95th and 99th percentile, over at least a few thousand frames and several runs), not only mean FPS. The software-rendering numbers stay next to them as the lower bound. I consulted no source on this; if B or C cite one, theirs should be used.

**Decision:** adopt with that content. Replace "measured only with software rendering" in the Limitations.

**Sources:** none (reporting requirements only).

---

## B8. Deferred by decision: user evaluation and a physical DualShock 4

The paper already argues why the measures, not the viewer, carry the conclusions (Sec. III-A, citing Sedlmair et al.). These items must be worded as scope, in the Introduction's statement of contributions and in the Limitations, and must not reappear as "natural extensions" in the conclusion (l. 1360 to 1362). Proposed text: "Scope. The contribution is the measurement; the viewer makes the measured distortions inspectable. Its usability was not evaluated with users, and no claim about the viewer's effect on understanding is made. The gamepad mapping follows the W3C standard layout and was tested with a simulated DualShock 4 in Chromium (Appendix C); no claim is made about a physical controller." The same applies to "A controlled comparison on a quantum simulator is left as future work" (end of Sec. VI-A): the subsection is declared theoretical, so the sentence should read "No quantum simulation was carried out; the note is theoretical."

**Decision:** adopt as scope decisions with the wording above; remove all three from "future work".

**Sources:** DOCS.tex (Sec. III-A, Limitations, conclusion, Appendix C).

---

## C1. The most faithful technique depends on K

**ENSy measured** (`out/c_numbers.txt`, canonical seed):
* t-SNE has the highest R_NX(1) in all four models (0.812 to 0.904).
* UMAP is best at K = 20, 30 and 50 in all four.
* At K = 100 the best is Isomap (Qwen, GPT-2, Gemma 2) or PCA (BERT), and at K = 300 PCA (Qwen, Gemma 2, BERT) or Isomap (GPT-2).
* At K = 30 the five-seed ranges of UMAP and t-SNE p = 30 do not overlap in any model (for example Qwen 0.422 to 0.425 against 0.365 to 0.386), so the UMAP result is not seed noise.
* At K = 100 Isomap and PCA are within 0.005 in Qwen (0.364 against 0.359), which is why "Isomap or PCA" is the right wording.
* At K = 10 the winner is UMAP in Qwen, t-SNE p = 30 in GPT-2 and t-SNE p = 5 in Gemma 2 and BERT. K = 10 is exactly where the curves cross, so no single "best at K = 10" exists across models.

**Published results, all supporting the pattern:**
* Lee and Verleysen (2009, Sec. 5.1, p. 1438): K is "a sort of scale parameter", and "one method outperforms the other if it has the highest value of the quality criterion for a wide range among the smallest values of K". The curves of NLM and CCA "rejoin or cross each other as K grows" (crossing at K ≈ 500 in Fig. 3, p. 1439). Q_NX and B_NX "provide useful information over the whole range 1 ≤ K ≤ N" (Sec. 5.2, p. 1442). Their experiments do not include t-SNE or SNE (NotebookLM 8bbb, which lists the ten methods of Sec. 5.2).
* Lee, Renard, Bernard, Dupont and Verleysen (2013, Sec. 5.4.1, MNIST): for K ≤ 600 the ranking is "JSE, tSNE, NeRV, SNE, CCA, NMDS, the NLM, and PCA"; for K ≥ 3000 it becomes "NMDS, the NLM, NeRV, CCA, SNE, JSE, t-SNE, and PCA". On the spherical shell NMDS is best "for K larger than 1650". This is the closest published analogue of ENSy's result: t-SNE second best locally and second worst globally, with distance-based MDS winning at large K.
* Lee, Peluffo-Ordóñez and Verleysen (ESANN 2014): "t-SNE delivers the best results for small neighborhoods, at expense of overlooking the global structure", and classical methods (CMDS, NMDS, NLM) "favor the rendering of the global arrangement". The 2015 Neurocomputing paper (the paper's r38) aims to preserve "both local and global neighbourhoods" without a user-fixed scale (abstract, bibbase record).
* Böhm, Berens and Kobak (2022, abstract; Fig. 1; Secs. 4, 5, 8): "stronger attraction can better represent continuous manifold structures, while stronger repulsion can better represent discrete cluster structures and yields higher kNN recall". UMAP "is similar to ρ ≈ 4", that is, t-SNE with increased attraction. kNN recall (k = 15) falls from 0.34 (t-SNE) to 0.12 at ρ = 4 on MNIST. They advise t-SNE "if the goal of the analysis is to explore the fine clusters and the local neighborhood structure". This predicts the ENSy ordering at small K (t-SNE above UMAP). It does not by itself predict UMAP winning at K = 20 to 50; I found no source that does.
* Venna et al. (2010, Sec. 4.4 and Fig. 5): precision and recall cannot both be optimised, and in their curves the best method changes with the retrieved neighbourhood size.
* Kobak and Linderman (2021): global-structure differences between t-SNE and UMAP "can be entirely attributed to different choices of initialization". This is a caveat for the large-K end: ENSy's t-SNE uses PCA initialisation and UMAP spectral initialisation, both informative, so the large-K comparison is between configured implementations.

**Wording the paper may use:** "As in earlier rank-based comparisons [Lee and Verleysen 2009; Lee et al. 2013], the most faithful method depends on the neighbourhood size. In all four models t-SNE keeps the nearest neighbours best (R_NX(1) 0.81 to 0.90), UMAP keeps the most neighbours at K = 20 to 50 (seed ranges separate at K = 30), and Isomap or PCA at K ≥ 100. This agrees with the attraction-repulsion account of t-SNE and UMAP [Böhm et al. 2022] at small K; the UMAP lead at intermediate K is ENSy's observation. At the conventional K = 10 the curves cross and the leader differs between models." Keep the Kobak and Linderman caveat already in the Discussion.

**Decision:** adopt with that wording (claim supported by published work, plus one part marked as ENSy's own observation).

**Sources:** Lee and Verleysen 2009 (Secs. 5.1, 5.2; Fig. 3; pp. 1438 to 1442), NotebookLM 8bbb. J. A. Lee, E. Renard, G. Bernard, P. Dupont, M. Verleysen, "Type 1 and 2 mixtures of Kullback-Leibler divergences as cost functions in dimensionality reduction based on similarity preservation", Neurocomputing 112, 2013, pp. 92 to 108, https://perso.uclouvain.be/michel.verleysen/papers/neurocomputing13jl.pdf (Sec. 5.2 Eq. 44; Sec. 5.4.1, Figs. 3, 5, 7). Lee, Peluffo-Ordóñez, Verleysen, ESANN 2014 (link in A3). J. A. Lee, D. H. Peluffo-Ordóñez, M. Verleysen, Neurocomputing 169, 2015, pp. 246 to 261, doi:10.1016/j.neucom.2014.12.095, record and abstract at https://bibbase.org/network/publication/lee-peluffoordez-verleysen-multiscalesimilaritiesinstochasticneighbourembeddingreducingdimensionalitywhilepreservingbothlocalandglobalstructure-2015 (full text not read). Böhm, Berens, Kobak 2022 (abstract; Fig. 1; Secs. 4, 5, 8), NotebookLM d811. J. Venna, J. Peltonen, K. Nybo, H. Aidos, S. Kaski, "Information retrieval perspective to nonlinear dimensionality reduction for data visualization", JMLR 11, 2010 (Sec. 2.2.3; Eq. 4; Sec. 4.4; Fig. 5), NotebookLM d811. D. Kobak and G. C. Linderman, Nat. Biotechnol. 39, 2021 (main text and Table 1), NotebookLM d811. `out/c_numbers.txt`.

---

## C2. t-SNE perplexity 30 is extrusive; perplexity 5 small and not robust

**ENSy measured** (`out/c_numbers.txt`, `out/bnx_k.txt`):
* At K = 10, perplexity 30 gives B_NX < 0 in every model (canonical -0.032 to -0.046), every seed (no seed above -0.026), every one-seed robustness variant (-0.068 to -0.021) and in genuine 2-D layouts (-0.008 to -0.024, `out/b6_check.txt`). Perturbing the reference moves B_NX(10) by an SD of at most 0.0013.
* **The sign is scale-bound.** For perplexity 30 the first K ≥ 2 with B_NX > 0 is 39 (Qwen), 34 (GPT-2), 39 (Gemma 2) and 87 (BERT). All five seeds are negative up to K = 32, 33, 38 and 68. At large K the indicator turns clearly positive (maximum +0.025 to +0.038 at K = 180 to 260 in Qwen, GPT-2, Gemma 2). B_NX(K) of perplexity 30 is negative for only 7% to 9% of all K in three models (20% in BERT).
* For perplexity 5, B_NX(K) is positive for almost every K ≥ 2 to 4 in Qwen, GPT-2 and Gemma 2, and positive at K = 10 in all five seeds of those three. It is not robust to the gradient: with the exact gradient Qwen's falls to +0.000.
* M_T and M_C do not show the extrusion. At perplexity 30, M_C ≥ M_T in Qwen, GPT-2 and Gemma 2 (0.890 against 0.885; 0.913 against 0.912; 0.909 against 0.899), and B_TC is +0.001 to +0.011 there. Only BERT has M_T > M_C (0.876 against 0.851).

**Published results:**
* B_NX > 0 means intrusive and B_NX < 0 extrusive (Lee and Verleysen 2009, Sec. 4, p. 1435). Because a hard K-intrusion "translates into several mild K-extrusions", the indicator built from mild events measures hard events of the opposite kind (ibid.). It is a statement about rank swaps around K.
* The heavy tail of t-SNE "allows a moderate distance in the high-dimensional space to be faithfully modeled by a much larger distance in the map" (van der Maaten and Hinton 2008, Sec. 3.3, p. 2584), and t-SNE "puts emphasis on (1) modeling dissimilar datapoints by means of large pairwise distances" (p. 2586). That is a tearing mechanism for moderately distant neighbours, consistent with an extrusive sign at intermediate K.
* In the other direction, Venna et al. (2010, Sec. 4.6.3, Eq. 8) show that t-SNE's cost is the λ = 1 case of t-NeRV, "a method that maximizes recall of query points and their neighbors". Venna and Kaski (2006, discussion of their Figs. 1 and 2) found SNE "very good at preserving the continuity of the original neighborhoods". A recall-maximising cost predicts few missing neighbours, that is high continuity, and ENSy's M_C ≥ M_T in three models agrees with it. The two pictures do not contradict each other only because B_NX (mild rank events within K, unweighted) and M_T/M_C (hard events weighted by rank error) measure different things. The paper must say so rather than call t-SNE "extrusive" without qualification.
* Perplexity is "a smooth measure of the effective number of neighbors" (van der Maaten and Hinton 2008, Sec. 2, p. 2582), "the size of a soft K-ary neighborhood" (Lee et al. 2013, Sec. 4.1). SNE-type methods show "a bump near the chosen perplexity value" in their R_NX curves (Lee et al., ESANN 2014). ENSy's sign change at K ≈ 34 to 39 for perplexity 30 sits at that scale in three models. With one non-trivial perplexity value, this is an observation, not a law.
* "The perplexity value has a complex effect on the resulting pictures" (Wattenberg et al. 2016, introduction); "at low perplexity, local effects and meaningless 'clumping' take center stage" (Sec. 5). This supports reporting both perplexities.
* I found no published measurement of the sign of B_NX for t-SNE in the sources consulted. Lee and Verleysen (2009) did not include t-SNE (NotebookLM 8bbb).

**Wording the paper may use:** "At perplexity 30, t-SNE's behaviour indicator is negative from K = 2 up to K ≈ 35 in Qwen, GPT-2 and Gemma 2 (≈ 70 in BERT) in every seed and variant, and in 2-D layouts. Over that range mild intrusions outnumber mild extrusions, the signature of hard extrusions [Lee and Verleysen 2009], consistent with the heavy-tailed kernel placing moderately distant neighbours far away [van der Maaten and Hinton 2008]. The sign reverses at larger K, and trustworthiness and continuity, which weight hard errors by their rank, do not show the same asymmetry (M_C ≥ M_T in three models), in line with the recall-oriented cost of t-SNE [Venna et al. 2010]. At perplexity 5 the indicator is positive at almost every K in three models but small, and the exact gradient removes it in Qwen." Remove the unqualified "t-SNE tears neighbourhoods apart" and "it tears neighbourhoods apart rather than crowding unrelated words together" (Discussion), or limit them to "at neighbourhood sizes below about the perplexity". Also correct the quotation at DOCS.tex l. 205 to 206: the source reads "typical values are between 5 and 50" (p. 2582), not "typical values between 5 and 50" (my round 1, Problem 12.2, still open).

**Decision:** adopt with the qualified wording. The claim "extrusive in every model, seed and variant" holds only at K = 10 and must carry its K range.

**Sources:** Lee and Verleysen 2009 (Sec. 4, Eqs. 22 and 23, p. 1435), NotebookLM 8bbb. L. van der Maaten and G. Hinton, "Visualizing data using t-SNE", JMLR 9, 2008 (Sec. 2, p. 2582; Secs. 3.2 and 3.3, pp. 2583 to 2584; p. 2586), NotebookLM 8bbb. Venna et al. 2010 (Sec. 4.6.3, Eq. 8; Sec. 4.6.4), NotebookLM d811. J. Venna and S. Kaski, "Local multidimensional scaling", Neural Netw. 19, 2006 (Sec. 1; Sec. 3.2, Eqs. 14 and 15; discussion of Figs. 1 and 2), NotebookLM 8bbb. Lee et al. 2013 (Sec. 4.1), link in C1. Lee, Peluffo-Ordóñez, Verleysen, ESANN 2014, link in A3. M. Wattenberg, F. Viégas, I. Johnson, "How to use t-SNE effectively", Distill 2016 (introduction; Secs. 1 and 5), NotebookLM d811. `out/c_numbers.txt`, `out/bnx_k.txt`, `out/b6_check.txt`.

---

## C3. Categories already coherent in the original space; only UMAP increases purity in every model

**ENSy measured:**
* Original-space h_10: 0.830, 0.836, 0.822, 0.768. Random linear projections give 0.354 to 0.388 and chance is 1/3.
* UMAP increases h_10 in all four models (to 0.870, 0.854, 0.852, 0.852), at every seed (minimum over seeds 0.869, 0.854, 0.852, 0.846), in every one-seed robustness variant (compared with the uncentred original-space value), and also in genuine 2-D layouts (0.871, 0.851, 0.841, 0.860).
* "Only UMAP" holds, but the GPT-2 margin is small (0.854 against 0.836).
* In BERT every projection increases purity (0.783 to 0.852 from 0.768).
* Isomap increases it in three models (not Qwen), and t-SNE p = 5 in two (GPT-2 by 0.005).
* The control results of B6 (lemma, unambiguous subset, frequency with the corrected chance level) leave the original-space coherence in place.

**Published results:**
* Nonato and Aupetit (2019, Sec. 6.2, p. 2658): the class-as-pure-cluster assumption "is practically never validated in the data space before use", and assuming separated classes that are not separated "leads to an overly pessimistic evaluation". ENSy's case is the mirror image: classes that are already coherent in the data space must not be credited to the projection. The source supports checking both spaces, which is what h_10 does.
* Böhm et al. (2022, Fig. 1 caption): exaggeration values above 1 "yield more compact clusters", and UMAP is similar to ρ ≈ 4. At the same time UMAP's kNN recall is lower than t-SNE's (Sec. 4). A rise in label purity together with lower neighbourhood recall is consistent with compact clusters.
* Radovanović et al. (2010, Sec. 6) report that reducing dimension below the intrinsic dimension reduces or removes hubness. That may explain why BERT, whose original neighbourhoods are hub-dominated, gains purity under every projection. This is a hypothesis; ENSy did not test it.

**Wording the paper may use:** "The categories are already coherent among nearest neighbours in the original spaces (77% to 84% of the 10 nearest neighbours share the category; chance 33%, random projections 35% to 39%), as recommended, class structure was measured in the data space before judging the projection [Nonato and Aupetit 2019]. UMAP raises this purity in every model, seed and variant, and in 2-D, consistent with its stronger attraction producing compact clusters [Böhm et al. 2022]; the other methods raise it in some models only, and all of them in BERT, whose original neighbourhoods are the least pure."

**Decision:** adopt with that wording (the observation is ENSy's; the interpretation is supported and marked "consistent with").

**Sources:** Nonato and Aupetit 2019 (Sec. 6.2, p. 2658), NotebookLM 8bbb. Böhm, Berens, Kobak 2022 (Fig. 1 caption; Sec. 4), NotebookLM d811. Radovanović et al. 2010 (Sec. 6, Fig. 10), NotebookLM d811. `out/c_numbers.txt`, `out/b6_check.txt`.

---

## C4. BERT: strongest hubs and lowest Q_NX under every projection

**ENSy measured:**
* BERT has the largest hubness skewness (6.85; largest 10-occurrence 178), then Gemma 2 (5.21; 135). Centring reduces BERT to 1.58 and 37.
* Q_NX(10) is lowest for BERT under every projection in the canonical run. By the paired intervals, BERT is below Qwen and GPT-2 under every projection, but not distinguished from Gemma 2 under t-SNE (both perplexities) and UMAP in the fixed-layout analysis.
* The statistical support is weaker than the table suggests (A3): with the jackknife-scaled SE, Qwen - BERT under PCA (+0.023 ± 0.028) and GPT-2 - BERT under t-SNE p = 5 (+0.011 ± 0.037) are no longer distinguished. In the re-projection analysis, Gemma 2 - BERT under UMAP *is* distinguished (+0.025 [+0.009, +0.045]).
* With centred vectors, re-projected, BERT moves to second at perplexity 30 (one seed).

**Published results:**
* Hubness grows with intrinsic dimension and hubs lie close to the data mean (Radovanović et al. 2010, Secs. 4.1 to 4.3). Centring at the data centroid reduces hubs (Suzuki et al. 2013, Sec. 8). Both support the mechanism ENSy proposes, since BERT's mean vector has the largest norm in round 2 (B: 0.48) after GPT-2 (0.51). That ordering itself shows the link is not a simple monotone one.
* Aggressive dimension reduction below the intrinsic dimension reduces or removes hubness (Radovanović et al. 2010, Sec. 6), consistent with the 3-D layouts having almost no hubs (largest 10-occurrence 18 to 24), so neighbours lost by projection are partly a hub's surplus.
* **No source I consulted compares BERT and GPT-2 (or any of these models) for hubness or anisotropy of static input embeddings.** NotebookLM d811 found no such statement in Ethayarajh 2019, Gao et al. 2019 or Mu and Viswanath 2018, and Ethayarajh reports anisotropy for contextual representations of all three of his models. The model ranking is ENSy's result only.

**Wording the paper may use:** "Among the four (six) models, BERT's input embeddings have the strongest hubs (one word among the 10 nearest neighbours of 178 of 438 words), and its projections have the lowest Q_NX(10) under every projection, below Qwen and GPT-2 by the paired subsampling ranges and not distinguished from Gemma 2 under t-SNE and UMAP. Hubs concentrate near the data mean [Radovanović et al. 2010] and centring reduces them [Suzuki et al. 2013]; removing the mean of the 438 vectors removes most of BERT's hubs and of its deficit. With so few models this is a description of these spaces, not a property of encoders." Do not write "tied with Gemma 2" as a finding: "not distinguished" is the correct term, and it depends on the analysis (A3).

**Decision:** adopt with that wording. The ordering claim is restricted to what the paired analyses support under both designs of A3.

**Sources:** Radovanović et al. 2010 (Secs. 4.1, 4.2, 4.3, 6; Fig. 10), NotebookLM d811. Suzuki et al. 2013 (Sec. 8), NotebookLM d811. K. Ethayarajh, "How contextual are contextualized word representations?", EMNLP 2019 (abstract), NotebookLM d811. `results/main_c2416895b599.json` (`original_space`, `model_comparison`), `results/robustness_c2416895b599.json`, `out/design_check2.txt`, `out/resampling_analysis.txt`.

---

## Summary of decisions

| Item | Decision |
|---|---|
| A1 | Keep orthogonal Procrustes with reflection; state that a reflection changes no measure and may mirror the viewer's orientation. |
| A2 | Keep the 438-word sample mean as final; cite Suzuki et al. for centring at the data centroid; state that it is not Mu and Viswanath's vocabulary post-processing; remove the vocabulary mean from future work. |
| A3 | Re-projection subsampling becomes the analysis for model differences, with K scaled inside subsets, the full-sample difference as estimate, 200 repetitions or mean ± 1.96 SD, Isomap pairs checked, and an ordering only when both analyses exclude zero; state that the intervals are lower bounds (jackknife factor 2; 8 of 30 orderings would fall). |
| B4 | Keep six models; RoBERTa is "byte-level BPE following GPT-2", identical vocabulary only after checking; no group conclusions from 3 + 3; no DeBERTa-v3. |
| B5 | Adopt all fixes; a, b and the dense Isomap solution are the methods as defined; remove the AVX-512 cause from future work. |
| B6 | Adopt 2-D and unambiguous subset; lemma control as within-category exclusion; frequency control with the correct chance level (0.254 / 0.288) and Zipf as primary. |
| B7 | Report frame-time percentiles with full hardware, backend, refresh-rate and scenario description. |
| B8 | Word user evaluation, physical gamepad and the quantum simulation as scope decisions; remove them from future work. |
| C1 | Supported by Lee and Verleysen 2009, Lee et al. 2013, Lee et al. 2014, Böhm et al. 2022; the UMAP lead at K = 20 to 50 is marked as ENSy's own observation. |
| C2 | Reword: negative B_NX for perplexity 30 holds for K up to about the perplexity, reverses at large K, and is not seen in M_T/M_C; cite the heavy-tail mechanism and the recall interpretation. |
| C3 | Adopt, citing Nonato and Aupetit for measuring classes in the data space; the UMAP rise is "consistent with" Böhm et al. |
| C4 | Adopt as a description; no published model comparison exists; "not distinguished from Gemma 2", not "tied"; analysis-dependent. |

## Information for the record (memory)

Nothing about the user's preferences was learned in this session beyond the brief's rules.

---

## Round 3 consensus

**Material:** `docs/review/round3_consensus_brief.md`; `reviewerB_round3.md` and `reviewerC_round3.md`; the six-model results `results/{main,sensitivity,robustness,resampling}_ec2845ada9e9.json` (HEAD 9302de0). New scripts are in `/home/claude/review_round3/A/consensus/`, each with a `.txt` output of the same name:

| Script | What it computes |
|---|---|
| `rules.py` | how many of the 75 (pair, configuration) cells of Q_NX(10) each proposed rule orders |
| `c6.py`, `c2_range.py`, `centred_rank.py` | C1 to C4 numbers |
| `gram_threads.py` | float32 cosine distances under 1 to 4 BLAS threads |

No new literature source was used beyond those listed in the sections above. Where I accept a citation that only B or C opened, I say so.

### Q1. One rule for model differences

`rules.py`, Q_NX(10), 15 pairs × 5 configurations = 75 cells. Both analyses are evaluated at K = 8, with 200 fixed-layout subsets and 50 re-projected subsets; no Isomap repetition was skipped. Number of cells ordered under each rule:

| Rule | Cells ordered |
|---|---|
| Fixed layout alone, mean ± 1.96 SD | 51 |
| Mine (both analyses exclude zero at 1.96) | 41 |
| B (re-projection alone at 1.96) | 43 |
| B (sign count 50 of 50) | 39 |
| C (re-projection, z = 2.935) | 29 |
| Re-projection with delete-d jackknife | 25 |

The C rule is the strictest of the three, and on these data it implies the other two. Every one of its 29 cells also excludes zero in the fixed-layout analysis (my condition) and has the same sign in 50 of 50 repetitions (B's count).

Two further facts:
- **Sign disagreements.** In 4 cells the full-sample difference and the subsample mean disagree in sign: t-SNE p = 30 Qwen - GPT-2 (+0.013 against -0.020), t-SNE p = 30 Qwen - ModernBERT, UMAP Qwen - GPT-2, Isomap GPT-2 - ModernBERT. For a stochastic projection the full-sample value is one seed, so it can sit far from the mean over seeds. None of the 29 C-rule cells is among these 4.
- **Jackknife.** 4 of the 29 C-rule cells are not excluded by the jackknife interval: PCA GPT-2 - BERT, t-SNE p = 5 GPT-2 - Gemma 2, t-SNE p = 5 GPT-2 - ModernBERT, and Isomap Qwen - BERT.

**Final position:** I withdraw my "both analyses" rule and accept C's rule as the single rule, used everywhere in the text, not only in the Abstract and Conclusion. The rule: an ordering between two models under one configuration and one measure is stated only if (i) the re-projection interval mean ± 2.935 SD (Bonferroni over the 15 pairs of that configuration and measure) excludes zero, and (ii) the full-sample difference has the same sign. Every other cell is "not distinguished", and the word "significant" is never used.

The table keeps three things:
- the full-sample value, with a mark for the C rule;
- B's sign count k/50;
- a dagger where the jackknife interval also excludes zero.

The fixed-layout analysis goes to the appendix as the word-only decomposition, as B proposes. The current table caption (mean ± 1.96 SD in both analyses) marks 41 cells and must be changed to the rule above, which marks 29.

### Q2. Reproducibility wording (B5)

I reproduce C's finding on this 2-core AVX-512 Xeon (`gram_threads.py`). The Qwen float32 cosine-distance matrix that scikit-learn computes gives four different hashes for 1, 2, 3 and 4 BLAS threads, each repeatable over two calls. The largest difference from one thread is 1.2e-7 to 1.8e-7. I also read the installed umap-learn 0.5.7 source. For dense input with fewer than 4,096 points, it calls `pairwise_distances(X[index], metric=self._input_distance_func)` with `dist.named_distances[self.metric]` (`umap_.py` l. 1881 and l. 2550 to 2555), a numba metric, not a BLAS product.

The paper may make exactly these claims:
1. The last bits of the float32 distances that scikit-learn computes for t-SNE depend on the number of BLAS threads (several thread counts give different matrices on the machines tested). The fix is single-threaded BLAS. No claim is made about OpenBLAS capping threads at the core count, or about 1 and 2 threads agreeing.
2. umap-learn 0.5.7 computes its cosine distances without BLAS. The UMAP differences came from (a) NumPy's AVX-512 loops in `find_ab_params`, which changed a and b in the 10th digit (my `ab_check.txt`: 1.5769434602697652 against 1.57694346046584), fixed by writing a and b out; and (b) numba compiling for the host CPU, because `NUMBA_CPU_NAME` alone keeps the host feature list. C read this in numba's `config.py` and `codegen.py`; I accept C's reading. The fix is the name plus an explicit feature list. With a and b written out, the NumPy pin is a second guard for UMAP, not a requirement.
3. Isomap's ARPACK solver started from a random vector on every call. The dense solver computes Tenenbaum et al.'s step 3 exactly.
4. Barnes-Hut t-SNE sums its normalisation term in an OpenMP reduction whose combination order is not fixed. One OpenMP thread fixes it. This is accepted from C's reading of `_barnes_hut_tsne.pyx` and from the author's observation; it is a diagnosis supported by the bit-identical layouts, not proven to be the only remaining cause.
5. The scope sentence: "the 30 main layouts were bit-identical on the processors tested (named), with the pinned versions in `requirements.txt`", plus the existing sentence that bit-identity is not stability.

DOCS.tex l. 1587 to 1606 still says "now fixed to four", "the remaining cause was not isolated" and "the canonical run refuses such processors". All three are false now and must be replaced.

### Q3. Other points where decisions differed (final decision I accept)

- **Lemma control:** within-category exclusion as the control (all three reviewers agree; now implemented).
- **Frequency control:** chance level printed, Zipf primary and PTB secondary (agreed). I also accept B's combined control (unambiguous words, lemma excluded, cross-Zipf-tercile neighbours), one row per model.
- **0.9 threshold:** stated as a choice, with C's alternative at 0.8 reported in a note.
- **C2 wording:** B's point stands. Venna et al. (2010) is not support for extrusion, and I cited it only for the trustworthiness and continuity reading. With six models that reading itself fails (see Q4), so Venna et al. is dropped from C2. B's CCA precedent (Lee and Verleysen 2009, Sec. 5) for a sign that changes with scale is accepted as B's citation; I did not open that passage myself.
- **C3 and Böhm et al.:** I accept B's stricter reading. Böhm et al. concerns cluster compactness and kNN recall, not label purity, so "consistent with Böhm et al." is removed. The UMAP purity result is ENSy's measurement only.
- **A1:** I add C's caption clause that the t-SNE alignment is weak (relative residual near 1).
- **B4:** I accept C's evidence that `tests/test_models.py` checks that RoBERTa uses GPT-2's tokens and merges, and B's fairseq recipe, for "RoBERTa uses GPT-2's byte-level BPE, re-indexed". This replaces my "only after checking".
- **B7:** I accept C's content (iGPU faster than the RTX 4070 Ti, main-thread bound, numbers are telemetry, not a GPU comparison).

### Q4. C1 to C4 against the six-model results

**C1** (`c6.txt`):
- **Supported:**
  - t-SNE p = 5 has the highest R_NX(1) in all six models (0.810 to 0.899).
  - UMAP is best at K = 20, 30 and 50 in all six.
  - At K = 30 the five-seed ranges of UMAP and t-SNE p = 30 separate in all six (for example RoBERTa 0.434 to 0.437 against 0.386 to 0.410).
- **Corrected:**
  - At K = 100 the best is Isomap in GPT-2, Gemma 2 and ModernBERT, PCA in BERT, and a tie at three decimals in Qwen (0.360) and RoBERTa (0.390).
  - At K = 10 the leader is t-SNE p = 30 in Qwen and UMAP in the other five, tied with t-SNE p = 5 to three decimals in Gemma 2 and BERT.
  - Wording: "t-SNE at K = 1, UMAP at K = 20 to 50, Isomap or PCA at K ≥ 100, in all six models".

**C2** (`c6.txt`, `c2_range.txt`):
- **Supported:**
  - Perplexity 30 gives B_NX(10) < 0 in every model: canonical -0.029 to -0.052, five seeds -0.053 to -0.029, every variant over five seeds -0.068 to -0.018.
  - In 2-D it stays negative but shrinks to -0.003 (Gemma 2) and -0.007 (Qwen).
  - In all five seeds B_NX(K) is negative for every K from 5 up to 30 (GPT-2), 37 (Qwen), 42 (Gemma 2), 51 (ModernBERT), 61 (BERT) and 73 (RoBERTa). It turns positive at large K: mean maximum +0.016 to +0.039 at K = 176 to 366.
- **Corrected:**
  - Perplexity 5 is now positive at K = 10 in all six models and all five seeds (BERT +0.0005 to +0.0066), and in every variant except BERT with the exact gradient (-0.0021 to +0.0064). Qwen with the exact gradient is now +0.006 to +0.016, so the paper's "the exact gradient removes it in Qwen" is withdrawn and replaced by BERT.
  - In 2-D, perplexity 5 is negative for BERT (-0.008) and ModernBERT (-0.003).
  - My statement "M_C ≥ M_T in three models" no longer generalises. At perplexity 30, M_C ≥ M_T only in Qwen, Gemma 2 and BERT (by 0.003 to 0.007); M_T > M_C in GPT-2 (by 0.001), RoBERTa (0.016) and ModernBERT (0.006). Write "trustworthiness and continuity differ by at most 0.016, in no consistent direction".
  - Final wording: "At perplexity 30, B_NX(K) is negative for K from 5 to between 30 and 73 in every model and seed and in every variant, and positive at large K; at perplexity 5 it is positive but small (+0.0005 to +0.034 at K = 10) and changes sign with the exact gradient (BERT) and in 2-D (BERT, ModernBERT)."

**C3** (`c6.txt`):
- **Corrected:** the original-space h_10 is 0.768 to 0.859 ("77% to 86%", not "77% to 84%").
- **Supported:**
  - The controls keep it far above chance: lemma within category 0.758 to 0.850; unambiguous subset 0.797 to 0.900; across Zipf terciles 0.742 to 0.819, against a chance level of 0.289.
  - "Only UMAP raises purity in every model" holds in 3-D (0.840 to 0.897). It also holds at every seed (the lowest seed is above the original in all six) and in the centred and Euclidean variants (lowest 0.846). In 2-D, UMAP raises purity in all six too, while t-SNE p = 30 raises it in five. Isomap raises it in five of six in 3-D (not Qwen).
- **Withdrawn:** "every projection raises BERT's purity" (B's and mine). In 3-D, t-SNE p = 30 lowers it (0.762 against 0.768).

**C4** (`c6.txt`, `rules.txt`, `centred_rank.txt`):
- **Supported:**
  - BERT has the strongest hubs (skewness 6.83, largest 10-occurrence 177), then Gemma 2 (5.22, 135).
  - BERT has the lowest Q_NX(10) under all five configurations, and Gemma 2 the second lowest under all five. Under the Q1 rule the two are never distinguished from each other.
  - BERT is below all four other models under t-SNE p = 30, UMAP and Isomap; below Qwen, RoBERTa and ModernBERT under t-SNE p = 5; and below GPT-2 only under PCA.
- **Corrected:**
  - The six models refute any encoder reading. RoBERTa has the weakest hubs (1.26) and the highest Q_NX(10) under PCA, t-SNE p = 30 and UMAP. ModernBERT has the third strongest hubs (3.73) and has the highest Q_NX(10) under t-SNE p = 5 (0.497) and Isomap (0.267). So "strong hubs, low Q_NX" is not monotone either.
  - With the mean removed and the layouts re-projected (five-seed means), BERT moves to fourth under both t-SNE perplexities and fifth under UMAP, and stays last under Isomap; Gemma 2 becomes the lowest under t-SNE and UMAP. "Removing the mean removes most of BERT's gap" therefore holds for t-SNE and UMAP only, not for Isomap.
  - Final wording: "BERT and Gemma 2, the two spaces with the strongest hubs, have the two lowest Q_NX(10) under every projection and are not distinguished from each other; the other two encoders are among the most faithfully projected, so no statement about encoders follows. Removing the sample mean lifts BERT from last to fourth or fifth under t-SNE and UMAP, not under Isomap."
