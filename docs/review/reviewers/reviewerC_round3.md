# Reviewer C, round 3: decisions on every open point

Expertise: scientific visualisation, descriptive statistics and computational reproducibility.

Material: `docs/review/round3_brief.md`; my rounds 1 and 2; `PEER_REVIEW_REPORT.md`; branch `dev` read at HEAD `0d261f4` and again at `845a96e` (the author pushed the t-SNE OpenMP fix, the frame-time percentiles and the statistics rewrite while I worked; the coordinator's note on the six-model run is addressed in B5). Paper `docs/DOCS.tex`; code `ensy/`, `docs/make_projection_gif.py`, `docs/bench_frontend.py`, `.github/workflows/experiment.yml`; results `results/*_c2416895b599.json` (four-model canonical run, commit `b9c429f`, AMD EPYC 7763; the six-model results of run 51364677911 are not in `results/` at `845a96e`, so every ENSy number below is from the four-model run and must be regenerated); benchmarks `docs/benchmarks/fps_*.json`; embeddings `/mnt/user-data/uploads/embeddings/*.npy` with the dataset of commit `898e451`.

Machine for my runs: 2-core Intel Xeon @ 2.80 GHz with `avx512f`, `/home/claude/venv312/bin/python` (numpy 2.1.3, umap-learn 0.5.7, numba 0.68.0, scikit-learn 1.6.1). All scripts are in `/home/claude/review_round3/C/` and were run with `python -I`. Nothing in the repository was changed except this file.

| Script | What it does |
|---|---|
| `fp.py` | the 20 main layouts (4 models x 5 configurations) with the package's pins, and with `ENSY_NATIVE_KERNELS=1`; hash and max abs difference against `results/main_layouts_c2416895b599.npz` (outputs `fp_pinned.log`, `fp_native.log`) |
| `ab.py` | `umap.umap_.find_ab_params(1.0, 0.1)` with and without `NPY_DISABLE_CPU_FEATURES` |
| `umap_bisect.py`, `umap_bisect_noab.py` | UMAP on Qwen with each kernel pin switched on alone (a, b written out, or fitted) |
| `gram.py`, `gram2.py` | the float32 cosine distance matrix of Qwen with 1, 2, 3, 4, 8 BLAS threads, 3 calls each |
| `omp.py`, `omp2.py` | t-SNE (p = 5, 30) on Gemma 2 and Qwen with 1, 2, 4 OpenMP threads; 5 repeated runs at 4 threads |
| `iso.py` | Isomap on Qwen, 3 calls with `eigen_solver="dense"` and 3 with ARPACK |
| `nb.py` | numba's target configuration and the vector registers in a compiled loop |
| `procr.py` | Procrustes residual, O(3) vs SO(3), with the GIF's own `viewer_frame` normalisation |
| `ci_sim.py` | Monte Carlo of a 95% range from 50 replicates; Bonferroni critical values |
| `fps.py` | summary of `docs/benchmarks/fps_*.json` |
| `cnum.py`, `cnum2.py` | numbers for C1 to C4 from `results/` |

---

## A1. Procrustes with or without reflection in the figures

**What orthogonal Procrustes is.** Schönemann (1966) solved the problem of the orthogonal matrix that best maps one configuration onto another; SciPy's implementation, which cites that paper, "minimizes the Frobenius norm of `(A @ R) - B`, subject to `R.conj().T @ R = I`" and states in its Notes that it "only uses orthogonal transformations like rotations and reflections". The constraint R^T R = I admits det = -1. Restricting to det = +1 is a different, constrained problem (the Wahba/Kabsch variant), in which the smallest singular value is replaced by plus or minus 1 so that det R is positive (Wikipedia, "Orthogonal Procrustes problem", section on rotations, citing Schönemann 1966 and Gower and Dijksterhuis 2004). The unconstrained optimum can never fit worse than the rotation-only one.

**Measured effect here** (`procr.py`, residual ||AR - B|| / ||B||, layouts recomputed on this machine, GIF normalisation):

| Layout | det of O(3) solution | O(3) | SO(3) |
|---|---|---|---|
| Qwen Isomap | -1 | 0.681 | 0.980 |
| GPT-2 Isomap | -1 | 0.634 | 1.044 |
| GPT-2 t-SNE p=30 | -1 | 0.881 | 1.157 |
| BERT t-SNE p=5 | -1 | 1.089 | 1.253 |
| Qwen t-SNE p=5 | +1 | 0.989 | 0.989 |

Nine of the 16 alignments have det = -1. Reviewer B's Qwen Isomap values (0.681 / 0.980) are reproduced exactly.

**Is a reflected 3-D layout an equally valid view?** For the measures, yes, and for a reason that comes from the methods themselves. The t-SNE map affinities depend on the points only through ||y_i - y_j|| (van der Maaten and Hinton 2008, Eq. 4); the UMAP low-dimensional similarity is a function of ||y_i - y_j|| (McInnes et al. 2018, Eq. 17 and Definition 11); Isomap's coordinates are sqrt(lambda_p) v_i^p from eigenvectors of tau(D_G) (Tenenbaum et al. 2000, Table 1, step 3), whose signs are not fixed by the method; ENSy's own PCA fixes component signs by a convention ("SVD sign is arbitrary: fix it so each component's largest loading is positive", `ensy/projection.py`, `_svd_projection`). So the PCA reference has no meaningful handedness, and neither does any layout aligned to it. What a reflection does change for the reader is chirality: a chiral figure "cannot be mapped to its mirror image by rotations and translations alone", and an isometry with determinant -1 is orientation-reversing (Wikipedia, "Chirality (mathematics)"). Consequence: a reader who orbits the same layout in the viewer (which does not align layouts; there is no Procrustes code in `src/`) can never rotate it into the static panel when that panel was reflected. That is the only cost, and it is a cost of orientation, not of geometry.

**My round-2 request is withdrawn.** I asked for det = +1 to make the word "rotated" true. The paper now says "rotated or reflected" (`DOCS.tex` l. 1006 to 1007; `docs/make_projection_gif.py` l. 9, l. 65), which makes the text true without paying a 0.3 increase in residual. Critical note on the author's side: residuals near or above 1 for t-SNE (0.88 to 1.09) mean the alignment there barely constrains anything; the figure caption must not suggest that panels of different algorithms are "the same shape seen from the same side".

**Decision:** adopt orthogonal Procrustes with reflection (O(3)), with a stated limit. Add to the caption of the projection figures: "Each layout is rotated or reflected onto the model's PCA layout; a reflection changes no distance and no measure, but a reflected panel is the mirror image of the layout shown by the viewer, which cannot be rotated into it. For t-SNE the alignment is weak (relative residual near 1)." Optionally mark reflected panels (det = -1) with a small "mirrored" tag. The residuals must be recomputed on the six-model layouts.

**Sources:** Schönemann, P. H. (1966), "A generalized solution of the orthogonal Procrustes problem", Psychometrika 31(1):1 to 10, doi:10.1007/BF02289451 (bibliographic record fetched at https://ideas.repec.org/a/spr/psycho/v31y1966i1p1-10.html; no abstract available there). SciPy, `scipy.linalg.orthogonal_procrustes`, Returns and Notes, https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.orthogonal_procrustes.html . Wikipedia, "Orthogonal Procrustes problem", sections on the solution and on rotations, https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem . Wikipedia, "Chirality (mathematics)", definition and orientation, https://en.wikipedia.org/wiki/Chirality_(mathematics) . van der Maaten and Hinton (2008), JMLR 9, Sec. 3.3, Eq. 4; McInnes, Healy and Melville (2018), arXiv:1802.03426, Sec. 4.1, Definition 11 and Eq. 17; Tenenbaum, de Silva and Langford (2000), Science 290, Table 1 step 3 (all three quoted by NotebookLM, notebook 8bbb7633). `procr.py` output above.

---

## A2. Centring by the sample mean, not the vocabulary mean

The brief says Mu and Viswanath "remove the mean of their vocabulary sample". That is not what they do: mu is "the average of all v(w)'s, i.e., mu = 1/|V| sum v(w)" over the vocabulary V of the representation (Sec. 2), Algorithm 1 then removes the top D principal components (Sec. 2.1, D about d/100), and "our dominating vectors are over the entire vocabulary of the language" (Sec. 1); their vocabularies run to 3,000,000 words (Table 1). ENSy's variant removes the mean of the 438 analysed words and no principal component, so it is neither their mean nor their post-processing.

Is the 438-word mean defensible? For what the variant is used for, yes. The robustness question the paper asks is how much the neighbour structure and the hubs of this data set depend on a shared offset, and the hubness literature uses exactly the empirical mean of the analysed data as its reference: "points closer to the mean tend to become hubs" (Radovanović et al. 2010, Sec. 4.1, with the sample mean as reference point). The paper's own numbers show the variant matters: removing the mean changes 8% (Qwen) to 29% (BERT) of the 10 nearest neighbours and cuts BERT's largest hub from 178 to 37 (`DOCS.tex`, Table "The Original Spaces", columns Hubs, Hubs centred, Delta 10-NN). The limit is that a sample mean depends on the sample's composition (here one third function words by construction).

**Decision:** adopt the sample-mean centring as the final robustness variant, with a stated limit, and no "future work". The paper must say: "Centred variant: the mean of the 438 analysed vectors is subtracted (the empirical data mean, the reference used for hubness by Radovanović et al. 2010, Sec. 4.1). This is not the post-processing of Mu and Viswanath (2018), who subtract the mean over the whole vocabulary and also remove the leading principal components; results of the variant describe this sample and depend on its category composition." The citation of Mu and Viswanath as precedent for the variant (in `ensy/experiment.py` docstring and the paper) must be reworded accordingly.

**Sources:** Mu, J., Bhat, S. and Viswanath, P. (2018), "All-but-the-Top: Simple and effective postprocessing for word representations", ICLR 2018, arXiv:1702.01417, Sec. 1, Sec. 2, Sec. 2.1 (Algorithm 1), Table 1 (full text fetched, https://arxiv.org/pdf/1702.01417). Radovanović, Nanopoulos and Ivanović (2010), "Hubs in space", JMLR 11, Sec. 4.1 and 4.2 (NotebookLM, notebook d811b20c). `DOCS.tex` Table `tab:highdim`.

---

## A3. Statistics of the resampling design

What the code does now (`ensy/experiment.py` at `845a96e`): `run_resampling` draws 50 subsets of 80% of the words (350 of 438), the same subset for every model, re-projects each subset with seed = repetition index, evaluates M_T, Q_NX, B_NX at K scaled to 8, and for each pair reports the full-sample difference as point estimate, the subsample mean and SD, an interval mean +- 1.96 SD and a delete-d jackknife interval with factor n/(N - n) (`paired_interval`, l. 336 to 348). The brief says "2.5 to 97.5 percentile range"; the code no longer does that, and the table note in the paper still says "95% percentile interval" over "200 random subsets" (`DOCS.tex` l. 1174). These three must agree.

1. **50 repetitions and the interval type.** Hesterberg (2014, Sec. 3.6) suggests r = 10,000 bootstrap replicates for routine use and says percentile interval endpoints need r of about 15,000 to bring their Monte Carlo variability down to 10%, versus about 5,000 for an interval built from the bootstrap SE. With r = 50 a percentile range is not usable; my Monte Carlo (`ci_sim.py`, 20,000 trials of 50 normal values) gives a 2.5 to 97.5 percentile range that covers on average 91.5% of the distribution (5% to 95% of trials: 84.6% to 96.7%), while mean +- 1.96 SD covers 94.2% (89.4% to 97.6%); the SD itself has a coefficient of variation of 0.101. So the switch to mean +- 1.96 SD is right. The code comment's citation, though, says a percentile range from few replicates is "biased inwards (HESTERBERG, 2014, Sec. 3.6)"; Sec. 3.6 is about Monte Carlo variability and the number of replicates, and the "too narrow" statements in that paper (Sec. 3.2, 5.2) are about small samples n, not small r. The comment must cite the right thing ("needs far more replicates", Sec. 3.6) or my Monte Carlo.
2. **What the interval estimates.** These are subsamples without replacement, not bootstrap resamples, so their SD is not the sampling SD of the full-sample difference. The delete-d jackknife corrects this: SE = [ (n - d)/(d C(n,d)) sum (theta_z - theta_bar)^2 ]^(1/2), consistent when sqrt(n) < d < n - 1 (McIntosh 2016, Sec. 2). Here d = 88 and sqrt(438) = 20.9, so the condition holds; the code's factor (N - d)/d = 350/88 matches. Two caveats the paper must state: (a) McIntosh sums over all C(n,d) subsets and does not discuss a random subset of 50, so the Monte Carlo version is an approximation the author introduces; (b) because each subsample is also re-projected with a new seed, the SD contains seed variance, which the jackknife factor (x 3.98 in variance) inflates as if it were sampling variance. The jackknife interval is therefore conservative, as the docstring says, and the plain mean +- 1.96 SD is a description of the spread under "new words and new seed", not a confidence interval for anything.
3. **Pairing.** Using the same words for both models removes the variance due to which words are drawn. Using the same seed index for both models pairs nothing: seed r gives unrelated layouts in two models. Correct, but the text should not call the seeds paired.
4. **Isomap.** Repetitions in which Isomap removes points in either model are skipped and counted (`skipped`). This conditions on connectivity; the count must be printed next to every Isomap interval, and an interval with more than, say, 10 of 50 skipped should be flagged.
5. **Multiplicity.** With six models there are 15 pairs; with 5 configurations and 3 measures, 225 intervals. If no difference existed and the intervals were independent, 225 x 0.05 = 11.25 would exclude zero by chance (`ci_sim.py`). Demšar (2006, Sec. 3.2): "When so many tests are made, a certain proportion of the null hypotheses is rejected due to random chance, so listing them makes little sense", and the goal is "to control the family-wise error"; for all-pairs comparisons he recommends Friedman with the Nemenyi post-hoc test, and he notes (Sec. 3.2.3) that repeated samples of one data set overlap and are not independent observations. The paper declares that no hypothesis test is performed (`DOCS.tex` l. 1312 to 1313); that is honest, but a marked "excludes zero" table of 75 cells reads as 75 tests. Bonferroni within one family of 15 pairs (one configuration, one measure) needs z = 2.935 instead of 1.96; over all 225, z = 3.692 (`ci_sim.py`).
6. **Population.** The 438 words are a rule-based list (PTB, single tokens in all tokenizers), not a random sample of a vocabulary. Word resampling measures robustness to the choice of words within this list; it does not license statements about "the model's vocabulary".

**Which analysis for model differences.** The re-projection analysis (`run_resampling`), because it contains both sources of variation that a reader cares about (which words, which seed); this also meets my round-2 rule that seed and word variation be required together. The fixed-layout analysis (`model_comparison`, 200 subsets) stays as a decomposition: the difference between the two spreads shows how much is projection variability.

**Decision:** adopt the re-projection design with 50 repetitions and mean +- SD intervals, with these limits written in Section III-E: (i) intervals are descriptive spreads under re-sampling of words and seeds, not confidence intervals, and no p-value is implied; (ii) a model ordering is stated in the Abstract, Discussion or Conclusion only if it holds with z = 2.94 (Bonferroni over the 15 pairs of one configuration and one measure) in the re-projection analysis, and the cell is otherwise reported as "not distinguished"; (iii) the jackknife interval is reported as a conservative bound with the Monte Carlo and seed-inflation caveats; (iv) the count of skipped Isomap repetitions is printed; (v) wording: "robust to the choice of words in this list and to the seed", never "significant" and never "for the model's vocabulary". The table note (l. 1174) and the Limitations sentence "The word subsamples keep the layouts fixed" (l. 1314 to 1316) must be rewritten to match.

**Sources:** Hesterberg, T. (2014), "What teachers should know about the bootstrap", arXiv:1411.5279, Sec. 2.5, 3.2, 3.6, 5.2 (fetched, https://arxiv.org/pdf/1411.5279; I read the first 100,000 of 149,764 characters). McIntosh, A. (2016), "The jackknife estimation method", arXiv:1606.00497, Sec. 2 (fetched, https://arxiv.org/pdf/1606.00497). Demšar, J. (2006), "Statistical comparisons of classifiers over multiple data sets", JMLR 7:1 to 30, Sec. 3, 3.2, 3.2.2, 3.2.3 (NotebookLM, notebook d811b20c). `ci_sim.py` output above; `ensy/experiment.py` l. 324 to 348, 554 to 614.

---

## B4. Six models instead of four

Facts I could check. RoBERTa: "byte-level BPE following Radford et al." with a 50K-unit vocabulary instead of BERT's 30K character-level BPE, which adds about 15M parameters to BERT-base (Liu et al. 2019, Sec. 4.4); the repository's new test (`tests/test_models.py`, `test_roberta_uses_gpt2_tokens_and_merges`, commit `12837d6`) asserts that RoBERTa's vocabulary contains every GPT-2 token plus 8 entries and that the merges files are identical. I could not run it (network test; the Hub is unreachable here), so the identity of tokens rests on the test, not on Liu et al., who only say they follow Radford et al. ModernBERT base: 149M parameters, hidden size 768, modified OLMo tokenizer with vocabulary 50,368 (Warner et al. 2024, Sec. 2.1.3, 2.2.1). BERT base: 110M, H = 768, WordPiece 30,000 (Devlin et al. 2019, Sec. 3). I could not find the Qwen 2.5 and Gemma 2 sizes in the sources (only abstracts are in the notebook); the paper's own table gives input dimensions d = 896 (Qwen), 768 (GPT-2), 2304 (Gemma 2), 768 (BERT).

Judgement. "Balance by count" is cosmetic: all three encoders have d = 768 while the decoders span 768 to 2304, so "encoder vs decoder" is confounded with dimension (which matters for distance concentration and hubness, Radovanović et al. 2010, Sec. 1 and 4.3), with release date, training data and tokenizer. With three per group, no class-level statement is supportable, and Demšar's warning against many uncorrected comparisons (Sec. 3.2) applies to any attempt. GPT-2 vs RoBERTa is a good pairwise contrast with the token set held fixed, but not the training data or corpus size, so it isolates the objective only partly. DeBERTa-v3 would add a third tokenizer family and I could not verify its vocabulary or size in the sources; ModernBERT-large (395M, Warner et al. Sec. 2.1.3) would widen the encoder size range a little; neither changes what can be concluded.

**Decision:** adopt the six models, but remove "balance" as a justification and forbid class-level claims. The paper must say: "Three decoders and three encoders are included for coverage, not as samples of their classes; no statement is made about encoders or decoders as such. GPT-2 and RoBERTa share the byte-level BPE tokens (verified in `tests/test_models.py`) but differ in objective, data and size." No additional model.

**Sources:** Liu et al. (2019), RoBERTa, arXiv:1907.11692, Sec. 4 and 4.4 (fetched, https://arxiv.org/pdf/1907.11692). Warner et al. (2024), ModernBERT, arXiv:2412.13663, Sec. 2.1.3 and 2.2.1 (fetched, https://arxiv.org/pdf/2412.13663). Devlin et al. (2019), BERT, NAACL, Sec. 3 (NotebookLM, notebook d811b20c). Radovanović et al. (2010), Sec. 1, 4.3; Demšar (2006), Sec. 3.2 (NotebookLM, d811b20c).

---

## B5. Cross-machine reproducibility (including the t-SNE OpenMP update)

I checked each claimed cause against the library source and documentation and re-ran the bisection on this 2-core AVX-512 Xeon.

**(ii) UMAP a, b. Confirmed exactly.** `ab.py`: with NumPy's AVX-512 dispatch active (`AVX512F: True`), `find_ab_params(1.0, 0.1)` gives a = 1.5769434602697652, b = 0.8950608778515733; with `NPY_DISABLE_CPU_FEATURES` set as in `ensy/__init__.py` (`AVX512F: False`) it gives a = 1.57694346046584, b = 0.8950608779639974, the values written in `PARAMS["umap"]`. The method is unchanged: McInnes et al. (2018, Definition 11) choose a, b "by non-linear least squares fitting against the curve Psi", which depends only on min_dist; both values are that fit, differing by about 2e-10 relative. Note: the same paper says the defaults give "a ≈ 1.929 and b ≈ 0.7915" (Sec. 4.1 after Eq. 17); that does not match spread 1, min_dist 0.1 in umap-learn 0.5.7, so the paper must cite the function's output, not McInnes's numbers.

**(iii) numba target. Confirmed in source and by experiment.** numba 0.68.0 `core/config.py` l. 306 to 309: `NUMBA_CPU_FEATURES` defaults to `""` only when `NUMBA_CPU_NAME` is `generic`, else `None`; `core/codegen.py` l. 1327 to 1330: with `CPU_FEATURES` `None` it returns `get_host_cpu_features()`. The numba documentation says the same for `generic` ("the feature list (NUMBA_CPU_FEATURES) defaults to empty"). `umap_bisect.py`, UMAP on Qwen with a, b written out:

| Pins (others native) | identical to committed layout | max abs difference |
|---|---|---|
| `NPY_DISABLE_CPU_FEATURES` only | no | 13.4 |
| `NUMBA_CPU_NAME=haswell` only | no | 13.4 |
| `NUMBA_CPU_NAME` + `NUMBA_CPU_FEATURES` | yes | 0 |
| all three | yes | 0 |

With a, b fitted instead (`umap_bisect_noab.py`), numba pinned and NumPy native gives 8.35; all pins give 0. So with a, b written out the NumPy pin is redundant for UMAP; it is harmless and should be documented as a second guard. This also explains the paper's statement that "fixing Numba's compilation target did not remove it" (`DOCS.tex` l. 1337 to 1338): the name alone was set.

**(iv) Isomap. Confirmed.** `iso.py`: three ARPACK calls give three hashes (`f707d34bb058`, `8792602396ab`, `3bd9b9ed2665`), three dense calls one hash; dense vs sign-aligned ARPACK differ by at most 2.4e-6 (coordinates up to 1.85). The dense solver computes exactly Tenenbaum et al.'s step 3 (eigenvalues and eigenvectors of tau(D_G)); ARPACK is an iterative approximation of the same quantities, so the change makes the method more exact, not different.

**(i) BLAS threads. The fix is right; the stated mechanism is not reproduced here, and one claim is wrong.**
- The code comment and `docs/AUDIT.md` say OpenBLAS "caps its thread count at the number of cores" and that the Gram matrix is "bit-identical with 1 or 2 BLAS threads on both" machines. On this 2-core machine (`gram2.py`, Qwen, float32, `pairwise_distances(metric="cosine")`), 1, 2, 3, 4 and 8 threads give five different matrices (max difference from 1 thread 1.2e-7 to 1.8e-7), each repeatable over three calls. So 1 and 2 threads differ here, and 3, 4, 8 differ from 2, which is not what a cap at 2 cores would give. Whatever the author saw, the safe statement is "the result depends on the BLAS thread count", and single-threaded BLAS is the correct fix regardless.
- The comment says "the cosine distances inside t-SNE and UMAP come from a float32 Gram matrix". For UMAP this is not so in umap-learn 0.5.7: with dense input and fewer than 4,096 points it calls `pairwise_distances(X, metric=self._input_distance_func)` (`umap_.py` l. 2550 to 2555), and for `metric="cosine"` that is numba's `dist.named_distances["cosine"]` (l. 1881), a Python-callable metric evaluated pair by pair, not a BLAS product. The evidence agrees: with the current pins, all four UMAP layouts are bit-identical to the committed canonical ones made with 4 BLAS threads, while all eight t-SNE layouts differ from them (`fp.py`; max abs difference 14.4 to 179.3).

**(v) t-SNE OpenMP reduction (coordinator's update). Plausible and adequately fixed; the diagnosis is supported, not proven.** In scikit-learn 1.6.1 `_barnes_hut_tsne.pyx`, `sum_Q` is a `double` updated by `sum_Q += size * qijZ` inside `for i in prange(start, n_samples, schedule='static')` within `with nogil, parallel(num_threads=num_threads)` (l. 181 to 221, read in the installed 1.6.1 source). In Cython an in-place operator on a variable inside `prange` makes it a reduction whose per-thread copies are combined after the loop (Cython documentation, "Using Parallelism", paraphrased by the fetch; the page says nothing about the combination order). The OpenMP C/C++ 2.0 specification says of reductions that "the compiler may freely reassociate the computation of the final value" (Sec. 2.7.2.6), so bitwise equality across runtimes is not promised. My runs (`omp.py`, `omp2.py`): on this machine 1, 2 and 4 OpenMP threads give bit-identical t-SNE layouts for Gemma 2 and Qwen at both perplexities, while `kl_divergence_` changes in the 6th to 7th significant digit (Gemma 2 p=5: 0.769097865 with 1 thread, 0.769101202 with 2 and 4), and 5 runs at 4 threads are identical. This matches the author's observation on the i9 (thread count changes only the reported KL) and shows why the effect is rare: `sum_Q` differs in its last bits, and the float32 positions change only when that crosses a rounding boundary, which on Gemma 2 p=5 happened at iteration 525 on some runners. One thread removes the freedom completely, at a cost the author states (1.3 s to 2.0 s). What is not shown: that the reduction, and not another thread-dependent step in the same loop (the tree summary is per point and should not be), is the only remaining cause; the evidence for that is the 30 bit-identical layouts on two processors (fingerprint run 51363468812), which I cannot access from here.

**Consequences the paper must absorb.**
1. The current code does not reproduce the paper's current numbers: t-SNE layouts differ from the committed canonical ones by 14 to 179 units, PCA by up to 1.0e-15, Isomap by up to 3.1e-6 (`fp.py`); only UMAP and some PCA layouts are identical. The six-model run 51364677911 must replace every number, table and layout in `results/`, and `docs/check_claims.py` must be run on it. Until its `results/*_ec2845ada9e9.*` files are committed, the CI step "Layouts bit-identical to the committed ones" finds no committed file and prints "no committed ..." without failing (`experiment.yml`, the `continue` branch), so the check is vacuous.
2. `DOCS.tex` l. 1321 to 1340 is out of date: it says threads are "fixed to four", that AVX-512 runners are refused and that the remaining cause "was not isolated". `docs/AUDIT.md` still calls run 51198503602 canonical. Both must describe the five causes and fixes and name run 51364677911.
3. The claim must be scoped: "bit-identical on the processors tested (Intel Core i9-13900K; Intel Xeon 6973P-C runner; this list), with the pinned versions in `requirements.txt`". umap-learn's own documentation makes exact reproduction conditional on "the platform and dependency versions [being] the same, in particular Numba, NumPy and the BLAS library it uses, SciPy, scikit-learn and PyNNDescent". The AUDIT's own finding that the workstation venv had drifted to numba 0.65.1 illustrates this; the environment record in each result (already present) is the guard.
4. Sentence to keep, already in the paper and correct: bit-for-bit reproduction is not stability (l. 1338 to 1341).

**Decision:** adopt all five fixes; none alters the method (dense Isomap is Tenenbaum's step 3 exactly; a, b are umap-learn's fit for spread 1, min_dist 0.1). Correct three statements: OpenBLAS "caps at the core count" and "identical with 1 or 2 threads" are withdrawn (not reproduced: five different matrices for five thread counts here); UMAP's cosine distances do not go through BLAS in umap-learn 0.5.7 (remove UMAP from that comment and from the AUDIT row); the NumPy pin is redundant for UMAP once a, b are written out. Scope the claim to the processors tested, regenerate all results from run 51364677911 and rewrite `DOCS.tex` l. 1321 to 1340.

**Sources:** numba 0.68.0 source `numba/core/config.py` l. 306 to 309 and `numba/core/codegen.py` l. 1322 to 1330 (read in `/home/claude/venv312`); numba documentation, environment variables, `NUMBA_CPU_NAME` / `NUMBA_CPU_FEATURES` (NotebookLM, notebook d811b20c). umap-learn 0.5.7 source `umap/umap_.py` l. 1881, 2550 to 2555; umap-learn documentation "UMAP Reproducibility", section "Reproducing results from earlier releases" (NotebookLM, d811b20c). scikit-learn 1.6.1 `sklearn/manifold/_barnes_hut_tsne.pyx` l. 175 to 221 (installed source); scikit-learn TSNE documentation, `random_state`, `n_jobs` (NotebookLM, d811b20c). Cython documentation, "Using Parallelism", https://cython.readthedocs.io/en/latest/src/userguide/parallelism.html . OpenMP C and C++ API 2.0, Sec. 2.7.2.6 "reduction", as published by Microsoft, https://learn.microsoft.com/en-gb/cpp/parallel/openmp/2-directives?view=msvc-160 . Shanmugavelu et al. (2024), "Impacts of floating-point non-associativity on reproducibility for HPC and deep learning applications", arXiv:2408.05148, abstract (fetched; background only). McInnes et al. (2018), Definition 11, Eq. 17; Tenenbaum et al. (2000), Table 1 step 3 (NotebookLM, notebook 8bbb7633). Scripts and outputs listed above.

---

## B6. New analyses

- **Five-seed robustness variants.** Correct design; it fixes the one-seed limitation stated in `DOCS.tex` l. 1314. The committed `results/robustness_c2416895b599.json` has no seed dimension yet; the six-model file must carry per-seed values (my round-2 R7).
- **2-D co-ranking and category measures.** The code projects a genuine 2-D layout with the same parameters (`ensy/experiment.py` l. 121 to 130), not a slice of the 3-D one. Report it as a supplementary table, with the same K = 10 and the same decision rule.
- **Unambiguous-category subset (share >= 0.9: 380 of 438).** The threshold is a choice, not a sourced value; I found no source for 0.9. Report the per-category counts (the code records them, l. 262 to 263) and one alternative threshold (0.8) in a note, so a reader sees whether the conclusion depends on it.
- **10-NN purity without same-lemma neighbours.** `ensy/lexical.py` l. 31 lemmatises with the WordNet part of speech of the word's category, which avoids the noun default; function words are left as they are. Adequate; report the share of neighbour pairs removed.
- **wordfreq Zipf.** "The Zipf frequency of a word is the base-10 logarithm of the number of times it appears per billion words", compiled from eight domains (Wikipedia, subtitles, news, Google Books, web, Twitter, Reddit, misc.) (wordfreq 3.1.1 on PyPI). It is a different corpus mix from the PTB, which is the point of the control; the paper must report the Spearman correlation between PTB counts and Zipf values (recorded as `spearman_ptb_zipf`) and the number of words missing from wordfreq (`zipf_missing`).

**Decision:** adopt all five analyses with these reporting requirements; all are descriptive and go to a supplementary section with the decision rule of A3.

**Sources:** wordfreq on PyPI, https://pypi.org/project/wordfreq/ (definition of Zipf; data sources). `ensy/experiment.py`, `ensy/lexical.py` (code read). For the unambiguous threshold: no source found; stated as a choice.

---

## B7. Frame rate with a GPU

What the repository holds (`fps.py` over `docs/benchmarks/fps_*.json`; 3 runs of about 15 s each, UMAP layout, camera moved by `__focusCamera` every 700 ms, viewport 1600 x 900, headless unless `--headed`):

| Device and path | N | fps per run | main-thread busy (ms/s) | app renders/s |
|---|---|---|---|---|
| RTX 4070 Ti, WSL2, ANGLE over D3D12, Chromium | 438 | 25.1, 27.3, 26.0 | 777, 801, 798 | 16.7 to 17.4 |
| same | 3,000 | 15.3, 14.3, 14.8 | 679 to 740 | 11.8 to 13.0 |
| Radeon iGPU (Ryzen 5 5500U), Windows, ANGLE D3D11, Edge 159 | 438 | 62.6, 63.0, 63.6 | 890 to 897 | 29.1 to 29.7 |
| same | 3,000 | 44.2, 43.0, 42.2 | 991 to 997 | 29.9 to 30.3 |
| llvmpipe (software), i9-13900K, Chromium | 438 | 9.5, 10.3, 9.8 | 370 to 404 | 9.2 to 9.6 |
| same | 3,000 | 4.5, 4.5, 4.5 | 262 to 310 | 4.3 to 4.4 |

The striking result is that a laptop iGPU renders 2.4 times as many frames as an RTX 4070 Ti. That cannot be a GPU-limited measurement: the main thread is busy 0.8 to 1.0 s of every second, React commits 17 to 30 times per second, and the two machines differ in CPU, browser, operating system and translation layer (WSL D3D12 vs native D3D11). The measurement validates "how fast this implementation runs on this machine", which Munzner (2009, Sec. 3.6) places at the algorithm level ("measure the wall-clock time and memory performance"), and she warns that a claim at a higher level "cannot ... be validated by wall-clock timings" (Sec. 3.7). For a reference threshold, the RAIL model gives a frame budget of about 16 ms at 60 fps (web.dev, "RAIL", Animation). rAF callbacks "generally match the display refresh rate" and are paused in background tabs (MDN, `requestAnimationFrame`), so a headless run has no display refresh to match and its rAF rate is not what a user sees.

A fair report contains: (1) for each device, CPU, GPU, driver, OS, browser and version (missing in the Chromium files: "browser not recorded"), ANGLE backend and the WebGL renderer string, headed or headless, display refresh rate, viewport and device pixel ratio; (2) N, algorithm, label mode, and the scripted camera path; (3) at least 3 runs of at least 15 s after a warm-up, reported as the median and the range of the runs, plus frame-time p50, p95, p99 and the share of frames over 33 ms (added to the script in `8a123d1`; the committed JSONs predate it and must be regenerated); (4) main-thread busy time and app renders per second next to the fps, with the sentence that the viewer is main-thread bound on these machines, so the GPU model does not predict the frame rate; (5) no comparison across machines as a GPU comparison.

**Decision:** adopt the GPU measurements with these contents and limits. Replace `DOCS.tex` l. 731 to 733 ("measured only with software rendering ... no performance claim is made for GPU rendering") and the Limitations clause (l. 1317 to 1318) by a short table as above and: "Frame rates are engineering telemetry of this implementation on three machines, not a property of the method; the viewer is limited by main-thread work (0.7 to 1.0 s busy per second), so a faster GPU did not give a higher frame rate."

**Sources:** Munzner, T. (2009), "A nested model for visualization design and validation", IEEE TVCG 15(6), Sec. 3.6 and 3.7 (fetched, https://www.cs.ubc.ca/labs/imager/tr/2009/NestedModel/NestedModel.pdf). web.dev, "Measure performance with the RAIL model", Animation, https://web.dev/articles/rail . MDN, `Window.requestAnimationFrame()`, https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame . `docs/bench_frontend.py`; `docs/benchmarks/fps_*.json` via `fps.py`.

---

## B8. User evaluation and the physical DualShock 4

Munzner's nested model separates the levels at which a visualisation can be wrong: "wrong problem", "wrong abstraction", "wrong encoding/interaction", "wrong algorithm" (Sec. 1). Validation of the encoding/interaction level needs a "formal user study in the form of a laboratory experiment" or qualitative results; validation of the domain level needs interviews, observation or adoption (Sec. 3.3, 3.5). ENSy has done neither, and that is legitimate if the paper claims only the levels it validated: the measures (computed, checked), the algorithm (timings, B7) and the design rationale ("justify the design with respect to known perceptual and cognitive principles", Sec. 3.5, an immediate validation). For the gamepad, the W3C Gamepad specification (Working Draft of 19 November 2026) says a user agent "SHOULD indicate that a mapping is in use" only "if [it] has knowledge of the layout of the device", and the empty string means no mapping. Whether a physical DualShock 4 arrives as `standard` therefore depends on browser, OS and connection; the simulated controller (`docs/check_gamepad.py`) tests ENSy's handling of a `standard` pad, not that a real pad is recognised.

**Decision:** adopt both as scope decisions, with wording that does not promise them. In Scope (Section I or III, not Limitations or Future Work): "ENSy is evaluated as a measurement instrument. No user study was carried out, and the paper makes no claim about usability, insight or task performance; the interface design is justified by design rationale only (Munzner 2009, Sec. 3.5)." In Appendix (gamepad), replace "not yet with the physical controller" (`DOCS.tex` l. 1478 to 1479) by: "The controls were tested with a simulated DualShock 4 reporting the W3C standard mapping in Chromium. A physical controller is used only if the browser reports that mapping, which depends on the browser and the operating system; this was not tested." Remove "not yet" everywhere.

**Sources:** Munzner (2009), Sec. 1, 3.3, 3.5, 3.7 (fetched, URL above). W3C, Gamepad, Working Draft 19 November 2026, `mapping` attribute and `GamepadMappingType`, https://www.w3.org/TR/gamepad/ (I read the first 100,000 of 149,564 characters).

---

## C1. "The most faithful technique depends on K"

ENSy numbers (`cnum.py`, `results/main_c2416895b599.json`, R_NX from `curves_full`): at K = 1 t-SNE p=5 is best in all four models (R_NX 0.812 to 0.904; UMAP 0.240 to 0.346); at K = 30 UMAP is best in all four (0.346 to 0.459); at K = 100 Isomap is best in Qwen, GPT-2 and Gemma 2 (0.364 to 0.491) and PCA in BERT (0.370). Published support for the general pattern: Lee and Verleysen (2009) show curves of methods crossing as K grows ("the crossing of CCA and NLM curves for K ≈ 500 in Fig. 3", Sec. 5.1; the SOM recovers small neighbourhoods "but the performance indexes steeply decrease as K grows", Sec. 5.2) and conclude that Q_NX and B_NX "provide useful information over the whole range 1 ≤ K ≤ N" (Sec. 5.2). Venna et al. (2010) show method rankings that change with the number of retrieved neighbours (Sec. 4.3, Figs. 4 to 7, as summarised by NotebookLM). On the t-SNE vs UMAP part, Kobak and Linderman (2021) show that UMAP's apparent advantage in global structure "can be entirely attributed to different choices of initialization"; ENSy uses PCA initialisation for t-SNE and spectral for UMAP, so the K = 30 advantage of UMAP must not be read as an algorithmic property.

**Decision:** keep, reworded: "In these four models, the configuration with the highest R_NX changes with K (t-SNE at K = 1, UMAP at K = 30, Isomap or PCA at K = 100), as rank-based curves of other methods do in Lee and Verleysen (2009); with different initialisations (PCA for t-SNE, spectral for UMAP) the comparison is between configurations, not algorithms (Kobak and Linderman 2021)." Numbers to be regenerated on six models, with seed ranges.

**Sources:** Lee, J. A. and Verleysen, M. (2009), "Quality assessment of dimensionality reduction: Rank-based criteria", Neurocomputing 72:1431 to 1443, Sec. 5.1, 5.2, Fig. 3 (NotebookLM, notebook 8bbb7633). Venna et al. (2010), JMLR 11, Sec. 4.3 and 6 (NotebookLM, d811b20c). Kobak, D. and Linderman, G. C. (2021), Nature Biotechnology, doi:10.1038/s41587-020-00809-z, abstract and main text (NotebookLM, d811b20c, bioRxiv version).

## C2. "t-SNE p=30 is extrusive in every model, seed and variant; p=5 small and not robust"

ENSy numbers (`cnum2.py`, `results/sensitivity_c2416895b599.json`, seeds 0, 1, 2, 3, 42): B_NX(10) at p=30 from -0.049 to -0.026 in every model and seed; at p=5 from -0.009 to +0.032, with BERT's range containing zero (-0.009 to +0.002). The sign convention is Lee and Verleysen's: B_NX "is positive for intrusive embeddings and negative for extrusive ones" (Sec. 4, Eq. 23). I found no published measurement of B_NX for t-SNE in the sources: Lee and Verleysen (2009) evaluate PCA ("the most intrusive"), CDA and the SOM ("the most extrusive") but not t-SNE (Sec. 5.2). There is a published mechanism consistent with extrusion: the heavy-tailed kernel "allows a moderate distance in the high-dimensional space to be faithfully modeled by a much larger distance in the map" (van der Maaten and Hinton 2008, Sec. 3.3). Against it, nothing in the sources. The project's scope document asserts that t-SNE is intrusive "in sparse areas" (scope document, Sec. 9.2, as returned by NotebookLM); that is an internal planning text, not literature, and ENSy's own p=30 result contradicts it, so it must not be cited.

**Decision:** keep as an ENSy-measured result only: "In ENSy's runs, t-SNE with perplexity 30 had B_NX(10) < 0 in all four models and five seeds (range -0.049 to -0.026); with perplexity 5 the sign varied between models and BERT's range included zero. We know of no published B_NX values for t-SNE; the heavy-tailed kernel (van der Maaten and Hinton 2008, Sec. 3.3) is a plausible reason, not a demonstrated one." "Every variant" must be checked against the five-seed robustness file before it stays.

**Sources:** Lee and Verleysen (2009), Sec. 4 Eq. 22 to 23, Sec. 5.2 (NotebookLM, 8bbb7633). van der Maaten, L. and Hinton, G. (2008), "Visualizing data using t-SNE", JMLR 9:2579 to 2605, Sec. 3.3 (NotebookLM, 8bbb7633).

## C3. "The categories are already coherent in the original space; only UMAP increases purity in every model"

ENSy numbers: h_10 in R^d 0.830, 0.836, 0.822, 0.768 (Qwen, GPT-2, Gemma 2, BERT; `DOCS.tex` Table `tab:highdim`, chance 1/3). I found no published result on category purity of static input embeddings of these models for this word list, so the first half can only be an ENSy measurement. For "only UMAP increases purity", the one published mechanism I can cite argues for caution: UMAP and t-SNE differences in global structure come from initialisation (Kobak and Linderman 2021), and purity at K = 10 is local, so there is no external support either way.

**Decision:** keep, reworded to what ENSy measured: "In these 438 words, 77% to 84% of each word's 10 nearest neighbours in the original space share its category (chance 33%); of the five configurations, only UMAP raised this share in all four models (one seed per configuration in the main run)." Requires the five-seed ranges before "in every model" is kept.

**Sources:** `DOCS.tex` Table `tab:highdim`; Kobak and Linderman (2021) (NotebookLM, d811b20c). No published source found for the purity claim itself.

## C4. "BERT has the geometry most concentrated in hubs and the lowest Q_NX under every projection"

ENSy numbers: BERT hub skewness 6.85, largest 10-occurrence 178 (Gemma 2 5.21 / 135; `DOCS.tex` Table `tab:highdim`); Q_NX(10) of BERT lowest in all five configurations (`cnum2.py`: PCA 0.182, t-SNE p=5 0.433, p=30 0.416, UMAP 0.425, Isomap 0.201; Gemma 2 0.438, 0.426, 0.428 in t-SNE p=5, p=30 and UMAP), but the paper's own fixed-layout table does not distinguish Gemma 2 from BERT in t-SNE p=5, p=30 and UMAP (`DOCS.tex` l. 1170). Published background: hubness arises "as dimensionality increases" and "depends on the intrinsic rather than embedding dimensionality", and points closer to the data mean tend to be hubs (Radovanović et al. 2010, Sec. 1, 4.1, 4.3). BERT and GPT-2 have the same d = 768 but very different hubness (6.85 vs 1.58), which fits Radovanović's "intrinsic, not embedding" statement and rules out embedding dimension as the explanation. A causal link from hubs to Q_NX is not established by any source I consulted, and my round-2 analysis showed hubs lose their in-links under every projection without being the badly projected points.

**Decision:** keep the description, drop the implied causation and the "every projection" ordering unless it survives A3's rule: "BERT's original space has the strongest hubs of the four (skewness 6.85; one word among the 10 nearest neighbours of 178 words), consistent with hubness depending on intrinsic rather than embedding dimension (Radovanović et al. 2010), since GPT-2 has the same dimension and weak hubs. BERT's Q_NX(10) is the lowest in every configuration, but under t-SNE and UMAP it is not distinguished from Gemma 2. We do not claim that the hubs cause the lower Q_NX."

**Sources:** Radovanović, Nanopoulos and Ivanović (2010), JMLR 11, Sec. 1, 4.1, 4.2, 4.3 (NotebookLM, d811b20c). `DOCS.tex` Tables `tab:highdim` and `tab:modelcomp`; `cnum2.py`.

---

## Summary of decisions

| Item | Decision |
|---|---|
| A1 | O(3) Procrustes with reflection; my det = +1 request withdrawn; caption states mirror image vs viewer and weak t-SNE alignment |
| A2 | Sample-mean centring adopted as final variant; must not be attributed to Mu and Viswanath (who use the full-vocabulary mean and remove PCs) |
| A3 | Re-projection resampling is the analysis for model differences; mean +- SD (not percentile) from 50; Bonferroni z = 2.94 within 15 pairs for any headline ordering; descriptive wording; fix paper l. 1174 and l. 1314 to 1316 |
| B4 | Six models adopted; "balance" dropped; no class-level encoder/decoder claims |
| B5 | Five fixes adopted and method-neutral; withdraw the OpenBLAS "cap" and "1 = 2 threads" claims (not reproduced) and the UMAP-through-BLAS claim (false for umap-learn 0.5.7); OpenMP diagnosis plausible, fix sufficient; regenerate all results from run 51364677911; rewrite l. 1321 to 1340; scope to processors tested |
| B6 | All analyses adopted with reporting requirements; 0.9 threshold stated as a choice with one alternative |
| B7 | GPU numbers reported with device/browser/headless details, frame-time percentiles, main-thread busy; stated as telemetry; the iGPU beating the RTX shows the viewer is main-thread bound |
| B8 | Scope statements (no user study, no usability claim; physical pad untested and depends on the browser's mapping); remove "not yet" |
| C1 | Keep, cite Lee and Verleysen crossing curves; configurations, not algorithms (initialisation) |
| C2 | ENSy-only result; no published t-SNE B_NX found; heavy tail as plausible reason; do not cite the scope document |
| C3 | ENSy-only result, reworded; five-seed check required |
| C4 | Description kept, causation dropped, Gemma 2 tie stated |

Items of the user's memory used: none.

---

## Round 3 consensus

Material: `docs/review/round3_consensus_brief.md`; `reviewerA_round3.md`; `reviewerB_round3.md`; the six-model results `results/*_ec2845ada9e9.json` (run 51364677911); `docs/benchmarks/README.md` and the regenerated `fps_*.json`. New scripts, in `/home/claude/review_round3/C/`: `consensus_a3.py` (rules of A3 applied to `resampling_ec2845ada9e9.json` and `main_ec2845ada9e9.json["model_comparison"]`), `gram3.py` (BLAS threads set by `OPENBLAS_NUM_THREADS` before import, one fresh process per count), `consensus_c.py` and `consensus_c2.py` (C1 to C4 numbers). Sources are those already cited above; no new source was needed.

### 1. Model differences (A3): one rule

What the three proposals admit, over 75 cells per measure (15 pairs x 5 configurations), from `consensus_a3.py`:

| Rule | Q_NX(10) cells stated | M_T(10) cells stated |
|---|---|---|
| fixed layout alone, mean +- 1.96 SD (200 subsets) | 51 | 47 |
| re-projection alone, mean +- 1.96 SD (50 subsets) | 43 | 40 |
| A: both of the above exclude zero | 41 | 35 |
| B: re-projection, same sign in 50 of 50 | 39 | 34 |
| C: re-projection, mean +- 2.94 SD excludes zero | 29 | 28 |
| re-projection delete-d jackknife interval excludes zero | 25 | 17 |

Every Q_NX cell that passes C also passes A (29 of 29); for M_T, 27 of 28. Every cell that passes C has a sign count of 50/50 or 0/50 (one M_T cell 49/50), so B's k/50 adds information only below the C threshold. No Isomap repetition was skipped in any pair.

A finding none of us anticipated: the full-sample difference, which the code reports as the point estimate, has the opposite sign to the re-projection mean in 4 Q_NX cells (t-SNE p=30 Qwen - GPT-2: full +0.013, mean -0.020; t-SNE p=30 Qwen - ModernBERT: +0.001 vs -0.025; UMAP Qwen - GPT-2: -0.002 vs +0.013; Isomap GPT-2 - ModernBERT: -0.002 vs +0.002) and in 5 M_T cells. For a stochastic projection the full-sample value is one seed draw, so it cannot be the point estimate of a quantity whose spread is taken over seeds.

**Final position (I accept this as the one rule).** An ordering between two models under one configuration is stated only if the re-projection analysis gives mean +- 2.94 SD excluding zero (Bonferroni over the 15 pairs of one configuration and one measure, Demšar 2006, Sec. 3.2). The paper reports the re-projection mean, its SD and the sign count k/50 (B's proposal); for deterministic PCA the full-sample difference may be printed beside it. A's requirement that the fixed-layout interval also exclude zero is kept as a check, not as a second gate, because on these data it removes no Q_NX cell. The fixed-layout table moves to the appendix as "robustness of the canonical layouts to the choice of words" (B). Wording: "robust to the choice of words and to the seed"; never "significant", never "confidence interval". Under this rule, 29 of 75 Q_NX orderings and 28 of 75 M_T orderings can be stated.

### 2. Reproducibility wording (B5), including the Gram matrix question

New measurement on this 2-core AVX-512 Xeon (`gram3.py`, Qwen, float32 cosine distances, `OPENBLAS_NUM_THREADS` set before import, a fresh process per value, three calls each):

| `OPENBLAS_NUM_THREADS` | threads OpenBLAS reports | cosine distance hash | `X @ X.T` float32 hash |
|---|---|---|---|
| 1 | 1 | `55518319237b` | `236d80d68e67` |
| 2 | 2 | `a8421e082ab7` | `fcd157acc11b` |
| 3, 4, 8 | 2 | `a8421e082ab7` | `fcd157acc11b` |

So the cap is real when the count comes from the environment: 3, 4 and 8 are reduced to the 2 cores and give the 2-thread matrix. When the count is raised at run time with `threadpoolctl` (my first test, `gram2.py`), the reported count follows the request and 3, 4, 8 give three further matrices. In both paths 1 thread differs from 2 threads here, also with the package's pins switched off. The main session's observation on "this same cloud machine" (1 = 2, 4 different, environment variable) disagrees with mine on both counts: here 1 and 2 differ and 4 equals 2.

To accept "1 and 2 threads give the same matrix" I would need: the exact script, the SHA-256 of the input array, its dtype and shape, the function called (`pairwise_distances`, `X @ X.T`, or scikit-learn's chunked path inside `NearestNeighbors`), `threadpoolctl.threadpool_info()` and `os.cpu_count()` (and the cgroup CPU quota) at the time of the run, and the values of `OPENBLAS_CORETYPE` and `ENSY_NATIVE_KERNELS`. I would accept it if that script, run here in fresh processes, gives 1 = 2; I would reject it as a general statement if the same script gives 1 != 2 here, since then the result depends on the machine's state (for example a different core count when the main session ran). Neither outcome changes the fix.

**Claims the paper may make (I accept these):**
1. "The result of a float32 matrix product in OpenBLAS depends on the number of threads it actually uses. A count set by `OPENBLAS_NUM_THREADS` is limited to the available cores, so the same setting gave different results on machines with different core counts. BLAS is therefore single-threaded inside the projections." No claim that 1 and 2 threads agree.
2. "This affects t-SNE (scikit-learn computes its cosine distances with a matrix product) and the last digits of PCA and Isomap. It does not affect UMAP: umap-learn 0.5.7 computes cosine distances for fewer than 4,096 points with its own numba function (`umap_.py` l. 1881, 2550 to 2555)."
3. The UMAP curve parameters a, b are written out with the values umap-learn fits for spread 1.0 and min_dist 0.1 on AVX2 NumPy kernels (McInnes et al. 2018, Definition 11). NumPy's AVX-512 loops are also disabled; that is a second guard, not needed for the layouts once a, b are fixed.
4. numba compiles for `haswell` with an explicit feature list, because the CPU name alone keeps the host's features (numba `config.py` l. 306 to 309, `codegen.py` l. 1327 to 1330).
5. Isomap uses the exact dense eigendecomposition (Tenenbaum et al. 2000, Table 1 step 3); ARPACK's random start changed the last digits (2.4e-6) on every call.
6. t-SNE runs single-threaded in OpenMP, because scikit-learn 1.6.1 sums the normalisation term of the Barnes-Hut gradient as an OpenMP reduction (`_barnes_hut_tsne.pyx` l. 181 to 221), and OpenMP may reassociate a reduction (OpenMP 2.0, Sec. 2.7.2.6). Wording: "the most likely cause; one thread removes it".
7. Scope: "bit-identical on the processors tested", followed by the list from the runs (AMD EPYC 9V74 for the main matrix, EPYC 7763, Xeon 6975P-C, Xeon 6973P-C, Core i9-13900K), "with the versions pinned in `requirements.txt`"; umap-learn itself conditions exact reproduction on the same platform and dependency versions. Keep the sentence that bit-identity is not stability. Remove from the conclusion the open question of UMAP on AVX-512 (A's point).

### 3. Points where my decision differed, and what I accept

- **A1 caption:** A's sentence ("the figure may be the mirror image of the viewer's default orientation") and mine say the same; accept A's, adding my clause that t-SNE alignment is weak (residual near 1).
- **A2 source:** A adds Suzuki et al. 2013 for centring on the data at hand; I did not consult it. Accept A's wording, on A's sourcing, together with my Radovanović Sec. 4.1 reference.
- **B4, the 3 vs 3 sentence (B):** accept. A complete separation of three encoders from three decoders has probability 1/20 for a direction fixed in advance, and 2/20 = 1/10 for either direction (20 equally likely ways to choose which 3 of 6 are "top"); the paper should say which.
- **B6 frequency control:** accept A and B: wordfreq Zipf is the primary control, PTB secondary, each across-tercile purity printed with its own chance level (now in the JSON as `chance_across_terciles`).
- **B6 lemma control:** accept A and B: report the within-category exclusion (`knn_purity_excluding_lemma_within`) as the control; in the six-model run it lowers purity by 0.009 to 0.017 (e.g. BERT 0.768 to 0.758, Gemma 2 0.824 to 0.807).
- **B6, the 0.9 threshold:** accept A's "adopt as designed", provided it is stated as a choice and the per-category counts are printed; I drop my request for an alternative threshold.
- **B7:** my reading "the iGPU beats the RTX, so the viewer is main-thread bound" was based on the first WSL session (25 to 27 FPS), which `docs/benchmarks/README.md` now reports as an unexplained session-to-session variation (52 to 55 FPS in the second session). I withdraw the comparison. Accepted report: B's list (median, p95, p99 frame time; refresh rate and cap; labels on and off; browser, ANGLE backend, GPU and OS; devicePixelRatio), plus both WSL sessions with the statement that the cause of the variation was not found, and main-thread busy time, which still supports "at 3,000 points the limit is JavaScript on the CPU" for the notebook (about 1 s busy per second).
- **B8:** B's and A's wording and mine agree; accept B's text, with my clause that a physical pad is used only if the browser reports the standard mapping.
- **C2 wording:** accept A: the claim carries its K (K = 10), and B's "we know of no published measurement of t-SNE's B_NX".
- **C3 and C4:** accept B's fuller wording (lemma, unambiguous and frequency controls; Tenney et al. 2019; BERT's hubs as rare content words, "consistent with" Gao et al. 2019). Gao et al. study tied-weight generation models; all six models here have tied input and output embeddings (`config.tie_word_embeddings` true in `main_ec2845ada9e9.json`), so "consistent with" is the most that may be said for the encoders. Numbers corrected below.

### 4. C1 to C4 against the six-model results

- **C1 holds, one correction.** Best R_NX(K) (`consensus_c.py`): K = 1, t-SNE p=5 in all six (0.810 to 0.899; UMAP 0.256 to 0.362); K = 30, UMAP in all six (0.353 to 0.464); K = 100, Isomap in GPT-2, Gemma 2 and ModernBERT (0.418, 0.490, 0.408) and PCA in Qwen, BERT and RoBERTa (0.360, 0.373, 0.390). The text must say "Isomap or PCA at K = 100" (three models each), not "Isomap (PCA in BERT)".
- **C2 holds for perplexity 30; the perplexity-5 clause must change.** p=30: B_NX(10) negative in all six models and five seeds (-0.053 to -0.029, `sensitivity_ec2845ada9e9.json`) and in every robustness variant (centred, Euclidean, exact gradient; -0.068 to -0.018, `robustness_ec2845ada9e9.json`, `consensus_c2.py`). p=5: positive in every model and seed (+0.000 to +0.034; BERT +0.000 to +0.007), and only BERT's exact-gradient variant includes zero (-0.002 to +0.006). In the four-model run BERT p=5 was -0.009 to +0.002, so its sign changed with the numerical environment. Wording: "At perplexity 5, B_NX(10) is small and positive (+0.000 to +0.034); in BERT it is close to zero, and its sign changed between runs that differed only in numerical kernels and with the exact gradient."
- **C3, one number corrected.** Original-space 10-NN purity is 0.768 to 0.859 (BERT to RoBERTa), so "77% to 86%", not "77% to 84%". UMAP raises purity in all six models (e.g. Qwen 0.831 to 0.871, BERT 0.768 to 0.840). Isomap raises it in five of six (not Qwen: 0.813 against 0.831), so "only UMAP in every model" still holds, with one seed.
- **C4 holds, with the tie stated.** BERT has the strongest hubs (skewness 6.83, largest 10-occurrence 177; Gemma 2 5.22 / 135, ModernBERT 3.73 / 69; centring brings BERT to 1.61 / 37). BERT has the lowest Q_NX(10) in all five configurations, and Gemma 2 is second in all five (PCA 0.183 vs 0.190; t-SNE p=5 0.429 vs 0.434; p=30 0.425 vs 0.427; UMAP 0.430 vs 0.434; Isomap 0.201 vs 0.230). Under the rule of question 1, Gemma 2 - BERT is not stated in any configuration (Isomap +0.032 +- 0.012 passes 1.96 SD but not 2.94 SD). Wording: "BERT's Q_NX is the lowest of the six in every configuration, but it is not distinguished from Gemma 2's under the paper's rule." The same-dimension argument now covers three models: BERT, RoBERTa and ModernBERT all have d = 768, with hub skewness 6.83, 1.26 and 3.73. That fits Radovanović et al.'s point that hubness depends on intrinsic, not embedding, dimension.
