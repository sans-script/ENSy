# Examiner 3: prepared oral examination

Profile: software engineering and scientific computing (reproducibility, interactive WebGL/three.js visualisation, evaluation of tools, HCI).
Material read: `docs/DOCS.tex` (in full), `README.md`, `docs/AUDIT.md`, `docs/TEST_PLAN.md`, `.github/workflows/experiment.yml` and `figures.yml`, `app.py`, `ensy/*.py`, `src/` (App, gamepad, SpaceVisualizer, types), `tests/`, `docs/check_gamepad.py`, `docs/bench_frontend.py`, `results/*.json`.
Repository checked at `c9be343` (`git status` shows the `dev` branch, not `production` as CONTEXT says; the commit is the same).

## What I ran (without changing anything in the repository)

1. `pytest -q -p no:playwright tests/test_coranking.py tests/test_quality.py tests/test_projection_threads.py tests/test_projector.py`: **51 passed** in 2.3 s.
2. Independent recomputation (my own script, in /tmp) of M_T, Q_NX and B_NX at K = 10 for the PCA of the four models, from `/mnt/user-data/uploads/embeddings/*.npy`: `sklearn.manifold.trustworthiness` for M_T, intersection of neighbour sets for Q_NX and an explicit pair-by-pair loop for U_N and U_X. **It matches `results/main_c2416895b599.json` to 6 decimal places** (e.g. Qwen M_T 0.829865, Q_NX 0.205023, B_NX −0.006849).
3. `python -m ensy.compare` between the canonical result and the artefacts of CI runs 51204333839 (Xeon 8370C, AVX-512, already with fixed kernels and threads) and 51197014634 (EPYC 9V74, SkylakeX kernels, before the pinning).
4. Reading of the `environment` recorded in the three canonical JSON files and of the per-seed deviations of the scope measures in `results/sensitivity_c2416895b599.json`.
5. Check, in the installed scikit-learn 1.6.1, that `Isomap` with N = 438 and 3 components uses ARPACK with an unseeded initial vector (`KernelPCA` without `random_state`). Three consecutive runs on Qwen gave coordinates equal to 4·10⁻¹⁵: the practical effect is negligible, but the parameter is not "written out".

## 1. Opinion (short)

ENSy is a piece of engineering above the average for a TCC (undergraduate thesis): pipeline with a dataset hash, pinned model revisions, extraction by HTTP Range tested bit for bit, `check_claims.py` checking the numbers cited in the text, and an honest and well-documented reproducibility investigation (AUDIT, section 4). The co-ranking is correct: I recomputed M_T, Q_NX and B_NX independently and it matched. The weaknesses are on three fronts. (i) The "interactive instrument" contribution (title and contribution 3) has no evaluation at all: no user study, no case study, no performance reported in the paper, and the work does not position itself relative to earlier tools that already show false and missing neighbours. (ii) "Reproducible" is used more strongly than the data support: the canonical numbers come from a commit prior to the pinning of threads, the file does not record what the paper says it records, the CI compares but never fails, and "bit for bit" coexists with differences of 10⁻⁶ on the same CPU. (iii) The apparatus protects the exactness of a seed whose own variance (and the cross-platform variance the author themself measured) is of the order of the differences used in H1 and H2. None of this invalidates the work, but the examination panel will exploit each point. I recommend approval conditional on adjustments to the wording and scope of the claims.

## 2. Questions (from hardest to easiest)

Legend: (a) factual or methodological error; (b) weakness the examination panel would exploit; (c) suggestion for improvement; (d) wording. Priority in brackets.

---

### Q1. What exactly is the engineering contribution, and what does ENSy do that the state of the art in visualising projection quality did not? (b) [high]

**Question.** The paper says that ENSy "is not the object of study, but the instrument", and at the same time the title and contribution 3 present it as a contribution. Probing with true, false and missing neighbours and per-point colouring by a quality measure already exist in the visual analytics literature on projections, for example in Martins et al. (2014), which deals explicitly with "finding false and missing neighbors" in 2D and 3D projections and with the dependence of these errors on the algorithm and the parameters. There is no related work section in the paper. What is new: the decomposition B_NX,i? the integration? the application to input embeddings? the interoperability with the TF Projector?

**Passage that motivates it.**
- `DOCS.tex` l. 40 to 41 (title: "An Interactive Instrument for Measuring...").
- l. 101 to 106: "ENSy addresses this gap. It is not the object of study of the thesis but the instrument that produces its evidence".
- l. 135 to 138: contribution 3, "An interactive instrument: a WebGL viewer with a reference-partition colouring, a behaviour map of B_NX,i(K) and neighbourhood probing".
- Section 2 (l. 145 to 343) is only "Background" on methods; no projection diagnosis tool is cited besides the TF Embedding Projector (l. 577, 642).

**Good answer.** Acknowledge the earlier line of work (Martins et al. 2014; Nonato and Aupetit, already cited as r3, is a survey that covers these "layout enrichment" techniques) and delimit the novelty precisely. For example: (1) the exact decomposition B_NX,i with mean equal to B_NX, tested, as a visual layer, something that does not appear in the cited sources; (2) the reproducible pipeline integrated with the viewer (the numbers on the screen come from the same code as the tables); (3) round trip with the TF Projector measuring external layouts; (4) the application to input embeddings of four LMs. Ideally: add a short subsection "Related tools" with 3 or 4 references and a table comparing ENSy, TF Projector, ZADU and Martins et al. by feature (per-point metrics, 3D, probing, reproducibility, external import).

**Sources (opened).**
- Martins, Coimbra, Minghim, Telea, "Visual analysis of dimensionality reduction quality for parameterized projections", *Computers & Graphics* 41:26 to 42, 2014, doi:10.1016/j.cag.2014.01.006: https://research.ucc.ie/en/publications/visual-analysis-of-dimensionality-reduction-quality-for-parameter/
- Jeon et al., ZADU (r26), lists implemented local, cluster and global measures: https://arxiv.org/abs/2308.00282

---

### Q2. Where is the evaluation of the interactive tool? And why 3D, if the empirical literature indicates that interactive 3D rarely helps? (b) [high]

**Question.** There is no user study, no usability test, no case study with an external analyst, not even a structured report of use. The TEST_PLAN acceptance criteria for the interface (UI-1 to UI-7, OBJ-1, OBJ-4) are functional ("loads without error", "the camera moves"), not of effectiveness. How do you know that the behaviour map and probing help anyone not to be misled by a projection, which is the motivation declared in the introduction? And what was the justification for 3D with 6-DOF flight, given that Sedlmair, Munzner and Tory (2013) conclude that 2D is usually "good enough" and that interactive 3D "rarely helps but often hurts in terms of poorer class separation and usability"?

**Passage that motivates it.**
- `DOCS.tex` l. 96 to 99: "Without measuring these distortions, a reader cannot tell which visual clusters belong to the model and which were created by the projection." (motivation centred on the human reader).
- l. 626 to 640 (6-DOF flight, three cameras, minimap, gamepad): description only, no evaluation.
- `TEST_PLAN.md` l. 48 and 51 (OBJ-1 and OBJ-4, type MAN, functional criterion).
- Search of the `.tex` for "usab", "user stud", "participant": zero occurrences.

**Good answer.** Admit that the tool was not evaluated with users and choose one of two honest ways out: (1) downgrade contribution 3 to "inspection instrument used by the author to produce and audit the evidence", with the metrics computed without the interface (which is true: `ensy.experiment` does not depend on the frontend); or (2) carry out, before the final version, a small, well-designed evaluation, for example 5 to 8 participants with defined tasks ("which of these groupings is an artefact of the projection?") with and without the diagnostic layers, plus the SUS at the end. Frame it in Munzner's nested model: the work validates the algorithm and encoding levels well (tested metrics), but not the task and domain level. For 3D, justify it by the fact that the metrics are computed in 3D and that the paper also reports the 2D projection (see Q8), or declare 3D as an unvalidated choice.

**Sources (opened).**
- Sedlmair, Munzner, Tory, "Empirical Guidance on Scatterplot and Dimension Reduction Technique Choices", IEEE TVCG (InfoVis 2013): https://www.tableau.com/research/publications/empirical-guidance-scatterplot-and-dimension-reduction-technique-choices
- Munzner, "A Nested Model for Visualization Design and Validation", IEEE TVCG 15(6):921 to 928, 2009: https://www.cs.ubc.ca/labs/imager/tr/2009/NestedModel/
- Brooke, "SUS: A Retrospective" (origin of the SUS; cites Tullis and Stetson 2004: reliable results with about 8 to 12 users): https://uxpa.org/?p=3799

---

### Q3. What does "reproducible" mean in this work, and are the paper's claims about the pipeline true for the published numbers? (a) [high]

**Question.** In the ACM terminology, there is repeatability (same team, same system), reproducibility (another team, same artefacts) and replicability (another team, another system). At which level is ENSy, and with what precision? Four concrete inconsistencies:
1. The canonical numbers come from commit `62263974` ("ci: fix OpenBLAS kernel family"), **prior** to commit `c0df84a` ("fix: pin threads for stochastic projections"). The paper says "The pipeline now fixes both [...] and records them with every result", but the `environment` of the three canonical JSON files has neither the `projection_threads` nor the `kernel_env` fields (which `experiment.py` l. 82 to 83 records today), and it records an OpenMP pool with `num_threads: 2` next to another with 4, as well as two copies of OpenBLAS (0.3.27 and 0.3.28). That is: the published numbers were not produced by the pipeline described.
2. "Bit for bit" (Appendix A, step 4) and "exactly" against the AUDIT itself: two runs on the same CPU model differ by 1.1·10⁻⁶; the i9 differs from the canonical one by 2.1·10⁻⁶ in Isomap, while l. 996 says that Isomap "reproduce[s] exactly everywhere".
3. The CI comparison step calls `ensy.compare` **without `--strict`**, so it never fails: the workflow stays green with UMAP differing by 0.07. The sensitivity measures are not compared, and `tests/test_quality.py`, `test_projector.py` and `test_projection_threads.py` are not part of the CI "validation suite".
4. "Library defaults are written out so that results do not depend on the installed version's defaults": this does not hold for UMAP (`n_epochs`, `init`, `learning_rate`, `negative_sample_rate` etc. are not in `PARAMS`) nor for Isomap (`eigen_solver='auto'` resolves to ARPACK with an unseeded initial vector).

In addition, the paper's screenshots were taken in October on Windows, and the text itself admits that the values visible in the t-SNE and UMAP panels may not match the tables.

**Passage that motivates it.**
- `DOCS.tex` l. 130 to 134 (contribution 2: "a continuous-integration run that rebuilds the dataset and reproduces the results"); l. 449 to 451 (defaults); l. 498 to 503 ("compares its numbers with the committed results"); l. 547 to 552 (screenshots); l. 996 ("reproduce exactly everywhere"); l. 1009 to 1011 ("now fixes both [...] and records them with every result"); l. 1065 to 1067 ("match bit for bit").
- Footer of Tables IV, V and VI: "commit 62263974".
- `.github/workflows/experiment.yml` l. 69 to 70 (CI suite) and l. 94 to 103 (compare without `--strict`); `ensy/compare.py` l. 72 to 73.
- `docs/AUDIT.md` l. 164 (1.1·10⁻⁶ on the repetition), l. 213 (Isomap ≤ 2.1·10⁻⁶), l. 334 (pending screenshots).
- `ensy/projection.py` l. 77 to 79 (UMAP and Isomap with few explicit parameters).

**Good answer.** Define the level precisely: bit-for-bit repeatability for t-SNE and UMAP only on the same software stack, kernels and threads, on a CPU without AVX-512; reproducibility within a declared tolerance (for example 10⁻⁵ on the metrics) for PCA and Isomap on any platform; replicability not claimed. Fix the items: (1) rerun the canonical matrix at the current commit (or show that run 51210234106 of the figures workflow, already with the current code, matched to 10⁻⁶) and regenerate the JSON files with `projection_threads`; (2) replace "bit for bit" by "to 10⁻⁶"; (3) `--strict` in CI for PCA, PCA-NC and Isomap, and for t-SNE when the runner has no AVX-512; include `test_quality.py` in the suite; (4) write out all the UMAP parameters and the Isomap `eigen_solver`; (5) regenerate the screenshots.

**Sources (opened).**
- ACM, "Artifact Review and Badging" (definitions of repeatability, reproducibility, replicability): https://www.acm.org/publications/policies/artifact-review-and-badging-current
- UMAP documentation on reproducibility (compatibility within the 0.5.x series holds "provided that the platform and dependency versions are the same"; it cites Numba, NumPy and its BLAS, SciPy, scikit-learn and PyNNDescent): https://umap-learn.readthedocs.io/en/latest/reproducibility.html

---

### Q4. Do the conclusions of H1 and H2 withstand the variation that you yourself measured (between seeds and between platforms)? (a) [high]

**Question.** All the reproducibility effort guarantees the exactness of **one** seed (42). But:
- The paper says that the change between platforms was "comparable to the seed-to-seed spread". I ran `ensy.compare` against run 51204333839 (AVX-512, already with fixed threads and kernels): in Qwen UMAP, B_NX(10) changes by 0.0365, against a **range** of 0.0119 across the five seeds (deviation 0.0046). It is three times the range, not "comparable".
- In the scope measures the sensitivity is much greater and does not appear in the paper: the sensitivity JSON gives, for r_dens(10), Gemma t-SNE p30 0.468 ± 0.164 and GPT-2 t-SNE p5 0.379 ± 0.136; for DB, BERT t-SNE p30 2.302 ± 0.420 and Gemma t-SNE p30 1.456 ± 0.101.
- H1 uses "in Gemma 2, Isomap's [density correlation] is 0.01 higher" than that of t-SNE p30, whose deviation between seeds is 0.164. In run 51197014634 (SkylakeX kernels) this order inverts (t-SNE p30 becomes the largest in all four models) and the r_dens of GPT-2 t-SNE p5 goes from 0.28 to 0.52.
- H2 uses "t-SNE at perplexity 30 has a higher (worse) DB than PCA in three of the four models": in Gemma, PCA 1.409 against t-SNE p30 1.345 (seed 42), but the mean across seeds is 1.456 ± 0.101; in the SkylakeX run the value is 1.564, and the sentence would become "four of four".

The protocol (l. 493 to 494) says that H3 would be read "against the seed-to-seed spread". Why not H1 and H2?

**Passage that motivates it.**
- `DOCS.tex` l. 923 to 941 (H1 to H3 in parts); l. 999 to 1001 ("changed their metrics by up to 0.05, an amount comparable to the seed-to-seed spread"); Table VII (l. 829 to 854), which shows M_T, B_NX, s and ρ_D, but omits DB, SNS and r_dens, whose deviations are in the JSON.
- `results/sensitivity_c2416895b599.json`, field `quality` of each configuration.

**Good answer.** Acknowledge that the ordinal claims of H1 and H2 that depend on differences smaller than one deviation between seeds are not supported; rewrite them with means and deviations (or ranges) of the five seeds; add DB, SNS and r_dens to Table VII; and correct the sentence "comparable to the seed-to-seed spread" with the numbers. The qualitative conclusion of H1 ("no technique is the best at everything") probably still stands; that of H3 too (UMAP SNS 0.456 ± 0.013 against t-SNE p30 0.351 ± 0.009 in GPT-2, for example). The engineering point: bit-for-bit reproducibility of one seed does not replace the quantification of variance, as the paper itself says at l. 1031 to 1032.

**Source.** Not applicable (the numbers are from the repository itself; command declared in the section "What I ran").

---

### Q5. The UMAP limitation on AVX-512: what is the causal hypothesis, and why pin 4 threads for a UMAP that, with a fixed seed, already optimises the layout on a single thread? (b) [medium-high]

**Question.** The paper and the AUDIT record what was tried (OpenBLAS kernels, `NUMBA_CPU_NAME`, `NPY_DISABLE_CPU_FEATURES`) and that the cause "was not isolated". The UMAP documentation says that, with a fixed `random_state`, the layout optimisation is single threaded. So what exactly does `N_THREADS = 4` control in UMAP? And which stage diverges: the approximate k-nearest-neighbour graph (PyNNDescent), the spectral initialisation (eigenvectors, with BLAS and ARPACK) or the SGD epochs (Numba code)? Did you compare the intermediates?

**Passage that motivates it.**
- `DOCS.tex` l. 1016 to 1023 ("fixing the instruction set for which Numba compiles UMAP did not remove the difference. Its remaining cause was not isolated").
- `ensy/projection.py` l. 82 to 89 (the comment justifies 4 threads with t-SNE) and l. 142 to 150 (the same limit applied to UMAP).
- `docs/AUDIT.md` l. 186 to 200.

**Good answer.** A bisection strategy, not more environment variables: run UMAP stage by stage on the two CPUs and compare (1) the k-NN graph (indices and weights), (2) the initial embedding, (3) the embedding after N epochs. If the graph diverges, test with precomputed exact neighbours (`precomputed_knn` or a distance matrix), which eliminates PyNNDescent; if it diverges only in the SGD, the suspicion is vectorisation-dependent floating-point arithmetic in the compiled code. This is a hypothesis to be tested, not a conclusion. On the threads, the honest answer is that in UMAP they affect BLAS and PyNNDescent, not the SGD loop, and the code comment should say so. A defensible alternative: declare UMAP as "reproducible in distribution" and report the mean and deviation across seeds as the main estimate, with seed 42 kept only as a visual example.

**Source (opened).** https://umap-learn.readthedocs.io/en/latest/reproducibility.html (passage: "a fixed `random_state` makes layout optimization single threaded so that its immediate updates remain reproducible"). Remark: the page opened is the current version of the documentation; I did not check whether the text is identical for 0.5.7.

---

### Q6. Was the co-ranking implementation validated against an independent implementation in everything, or only in M_T and M_C? (b) [medium]

**Question.** The abstract and contribution 1 say "validated against an independent library". Reading `tests/test_coranking.py`, only M_T and M_C are compared with third-party code (`sklearn.manifold.trustworthiness`). Q_NX is checked against a second definition written by the author themself; B_NX, B_TC and B_NX,i are checked against synthetic cases built by the author themself and against a sign anchor. This is internal verification, not independent validation. Why not compare Q_NX and R_NX with an existing package, for example the R package `coRanking`? And what about rank ties in the projected space (tie-breaking by index), which may matter in layouts with coincident points or imported from the TF Projector?

**Passage that motivates it.**
- `DOCS.tex` l. 63 to 64 ("validated against an independent library and synthetic rank permutations"); l. 121 to 126; l. 510 to 532.
- `tests/test_coranking.py` l. 81 to 86 (the only test against an external library) and l. 89 to 100 (Q_NX against the author's own definition).

**Good answer.** Make the wording precise: "M_T and M_C identical to an independent library; Q_NX, B_NX and B_NX,i verified against the definition of Lee and Verleysen by synthetic permutations and a sign anchor". Mention that I (the examiner) recomputed M_T, Q_NX and B_NX for the four PCAs with independent code and it matched to 6 decimal places, which reinforces, but does not replace, a versioned test against an external package. For ties: measure how many ties exist in the 20 layouts (probably zero in float64) and declare it.

**Source (opened).** `coRanking` package (R): "An implementation of the Co-Ranking matrix and derived methods to assess the quality of dimensionality reductions": https://github.com/gdkrmr/coRanking (I did not check the list of functions; the page does not show it).

---

### Q7. What is the nature and coverage of the tests? Does the frontend, which holds most of the code, have any test? (b) [medium]

**Question.** The scientific backend has good, fast tests. But:
- The frontend has about 5,300 lines of TypeScript (`SpaceVisualizer.tsx` alone has 2,878) and no unit test; the check is `tsc --noEmit`. Functions that carry scientific semantics were reimplemented in TypeScript and are not tested: `probeSets` (`src/types.ts` l. 128 to 139) duplicates `coranking.neighbourhood_probe`; `heatStep` and `heatScale` (`SpaceVisualizer.tsx` l. 67 to 73) define the rounding and the ±0.3 cap described in the paper.
- `tests/test_api.py` calls `pytest.skip` when the server does not respond (l. 37 to 38), so "passed" may mean "did not run"; there are still tests inherited from the template (`test_embedding_dim_is_896`, header "SMVV").
- `docs/check_gamepad.py` has time-dependent checks that failed under load (AUDIT l. 317).
- There is no coverage measurement in any layer.

**Passage that motivates it.** `DOCS.tex` l. 589 to 603 (rules of the behaviour map and of probing, implemented only in the client); `docs/TEST_PLAN.md` l. 32 (AUT-7: "zero errors" of typing as the criterion); `docs/AUDIT.md` l. 317.

**Good answer.** Separate what is science (tested, with oracles) from what is interface (verified manually). Accept the gap and propose the minimum: unit tests with Vitest for `probeSets`, `heatStep` and the similarity transformation of l. 568 to 571 (oracle: the lists and values of the backend); a contract test checking that `/api/projection` returns the same numbers as `results/main_*.json` for the deterministic configurations; `--cov` in pytest to report coverage; make the tests that depend on the server explicit (fail, not skip, when marked as `api`).

**Source.** Not applicable.

---

### Q8. The "faithful rendering" is faithful to what? What the user sees is a second projection, not measured. (a) [medium]

**Question.** L. 568 to 571 says that the similarity transformation "preserves all ratios of distances". This holds in the 3D world space, but the screen is a 3D-to-2D perspective projection, with depth-dependent fog and labels placed only where they do not collide, nearest first. This second reduction creates intrusions of its own (l. 795 to 797 even admits: "points that look close may be apart in depth") and is not measured. Moreover, `experiment.py` computes the Silhouette on a genuine 2D projection ("the scope document's setting", l. 110 to 111), the JSON contains it (`silhouette_projected_2d`), the README says it is reported, but the paper does not report it. Why is 3D the main case if the scope document foresaw 2D?

**Passage that motivates it.** `DOCS.tex` l. 566 to 582 ("Faithful rendering"); l. 795 to 797; API Table l. 1123 to 1124 ("a 2D value on request"); `ensy/experiment.py` l. 110 to 121; `README.md` l. 192.

**Good answer.** Rename the section to something like "Undistorted placement" and say that the fidelity is of the 3D placement, not of the image; report the 2D Silhouette (and ideally the co-ranking metrics of the 2D projection) in a supplementary table, since it is computed; justify 3D as an inspection choice, citing the result of Sedlmair et al. (Q2) as a limitation.

**Source (opened).** Sedlmair, Munzner, Tory 2013 (link in Q2).

---

### Q9. Performance: the only FPS measured is under software rendering. Is ENSy interactive on the presentation machine? And up to what N does it scale? (b) [medium]

**Question.** The AUDIT measures 3.7 to 8.7 FPS after the fixes, with WebGL in software ("WSL does not expose the D3D12 driver to Mesa"), and marks "To be measured: FPS on the presentation machine, with a GPU". The paper, which sells an interactive viewer with 6-DOF flight and "live profiling" (caption of Fig. 1), reports no performance number. Also: the server limits imports to 3,000 points (`EXT_MAX_POINTS`, because co-ranking is N × N), a limit that does not appear in the paper; the claim "about 0.25 s per projection" has no versioned benchmark; and there is an inconsistency about the renderer (TEST_PLAN l. 158 speaks of SwiftShader, `bench_frontend.py` l. 40 to 42 says it falls back to Mesa's llvmpipe).

**Passage that motivates it.** `DOCS.tex` l. 543 to 546 ("about 0.25 s per projection"), l. 557 to 562 (caption of Fig. 1), l. 572 to 574 ("one draw call for the cloud regardless of N"); `docs/AUDIT.md` l. 248 to 266 and l. 332; `app.py` l. 58 and l. 369 to 371.

**Good answer.** Run `docs/bench_frontend.py` with a GPU before the defence and report the median FPS and 5th percentile, with hardware and browser, in a small table (or in an appendix); explain that "one draw call regardless of N" holds for the points, but that the cost of the labels (2D canvas per frame, up to 450 labels) and of co-ranking (O(N²) memory: for N = 3,000, each int64 rank matrix takes about 72 MB) defines the practical limit; declare the 3,000 limit in the paper; make the name of the software renderer uniform.

**Source.** Not applicable (numbers from the repository itself).

---

### Q10. What is the scientific purpose of the gamepad control, and why is it documented in the paper if it was only tested with a simulated controller? (b) [medium-low]

**Question.** Appendix D describes the DualShock 4 mapping as an established feature. The README itself says "Physical tests are pending". `docs/check_gamepad.py` replaces `navigator.getGamepads` by a JavaScript object that already declares `mapping: 'standard'`; therefore it tests ENSy's logic, but it does not test the central premise of the appendix, which is that the browser applies the standard layout to the DS4 over USB and Bluetooth. The W3C specification says that the remapping is RECOMMENDED, not mandatory. What research question does the gamepad help to answer?

**Passage that motivates it.** `DOCS.tex` l. 635 to 638 and l. 1160 to 1183 ("which Chromium-based browsers apply to the Sony DualShock 4 over USB and Bluetooth"); `README.md` l. 270; `docs/check_gamepad.py` l. 8 to 11 and l. 30 to 35; `docs/AUDIT.md` l. 349 to 351 ("Not verified with the physical controller").

**Good answer.** Accept that the gamepad is a presentation feature, not a research one, and that it therefore belongs in the README and not in the paper (or in an appendix marked as "not verified on hardware"). Before the defence, run GP-1 to GP-11 over USB and Bluetooth in Chrome and record the result in the AUDIT; if that is not possible, remove from the appendix the claim about what Chromium does, or cite the source that supports it.

**Source (opened).** W3C Gamepad, standard mapping section ("it is RECOMMENDED that it be remapped to a canonical ordering when possible"; the API does not expose the connection type): https://www.w3.org/TR/gamepad/

---

### Q11. The behaviour map is "colour-blind-safe", but probing uses green and red. Was this checked? (c) [low]

**Question.** L. 591 to 592 describes the diverging palette of the behaviour map as safe for colour-blind people (ColorBrewer RdBu, indeed suitable). Probing, however, distinguishes true and false neighbours by green `#16a34a` and red `#dc2626` (`SpaceVisualizer.tsx` l. 58 to 60), precisely the most problematic pair for protanopes and deuteranopes. Was it tested with a colour blindness simulator?

**Passage that motivates it.** `DOCS.tex` l. 599 to 603 and caption of Fig. 3 (l. 619 to 622); `src/components/SpaceVisualizer.tsx` l. 58 to 61.

**Good answer.** Acknowledge it; switch to a pair from the Okabe and Ito palette (for example bluish green and vermilion) or add a redundant encoding (shape or outline) for "false"; check in a simulator and declare it. I did not check whether the luminance contrast between the two current hues is enough; that is the question.

**Source (opened).** Okabe and Ito, "Color Universal Design" (red and green of similar brightness are difficult for protanopes and deuteranopes; recommends vermilion and bluish green): https://jfly.uni-koeln.de/color/

---

### Q12. Scope: what was left out, and what should have been left out? (d) [low]

**Question.** In one sentence each: why contextual embeddings, the 2D projection, the user evaluation and desktop packaging were left out; and, in the opposite direction, why the theoretical note on complex Hilbert spaces (section VI A, with nothing implemented or measured) and the gamepad stayed in a 17-page paper. Small identification inconsistencies: `package.json` says version 1.0.0, the paper 2.2.0; the README cites the scope with the old name "Semantic Manifold Vector Visualizer", which persists in `tests/conftest.py` and `tests/test_api.py`.

**Passage that motivates it.** `DOCS.tex` l. 953 to 981 (theoretical note) and l. 983 to 1034 (limitations); `README.md` l. 71 to 77 (scope); `docs/AUDIT.md` l. 52 to 55 and l. 335; `package.json` field `version`.

**Good answer.** Link each exclusion to a method decision (contextual: it would require choosing layer, context and pooling, l. 150 to 153; desktop distribution: a non-goal of the v2.1.2 plan) and admit that the theoretical note serves the scope document, not the research question, and that it could go to an appendix. Align the version and the name in all artefacts.

**Source.** Not applicable.

---

## Summary of priorities

| # | Topic | Type | Priority |
|---|---|---|---|
| Q1 | Novelty of the engineering contribution, without related work | (b) | high |
| Q2 | No evaluation of the interactive tool; justification of 3D | (b) | high |
| Q3 | "Reproducible": numbers from a commit prior to the pinning of threads, fields not recorded, CI that does not fail, "bit for bit" against 10⁻⁶, defaults not written out | (a) | high |
| Q4 | H1 and H2 supported by differences smaller than the variance between seeds and platforms | (a) | high |
| Q5 | Cause of the UMAP difference on AVX-512; role of the threads in UMAP | (b) | medium-high |
| Q6 | "Validated against an independent library" holds only for M_T and M_C | (b) | medium |
| Q7 | Frontend without tests; tests that skip silently; no coverage | (b) | medium |
| Q8 | "Faithful rendering" and the second 3D-to-2D projection; 2D Silhouette computed and not reported | (a) | medium |
| Q9 | FPS only in software, absent from the paper; N limit not declared | (b) | medium |
| Q10 | Gamepad without a physical test and without a declared scientific purpose | (b) | medium-low |
| Q11 | Probing in green and red | (c) | low |
| Q12 | Scope and consistency of version and name | (d) | low |
