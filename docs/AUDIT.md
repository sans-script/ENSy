# Audit and consolidation report: ENSy v2.2.0 to v2.3.0

> Sections 1 to 10 record the audit of 22 and 23 December 2026 as it was carried
> out, on earlier model sets (four, then six models including encoders). The
> change to the current set of six tied causal Transformers and the closing
> state are in section 12.

Technical, scientific and documentation audit carried out on 22 December 2026, on the
`dev` branch. It compares the project with the **research proposal** (an unreviewed working draft by the author; see section 13)
("Geometric Analysis of Embedding Spaces Through Dimensionality Reduction"),
with the v2.1.2/v2.1.3 implementation plan (`docs/notes/`) and with the
code itself.

Status convention: **OK** = implemented and verified; **FIXED** = there was a
defect, fixed in this stage; **NEW** = it was missing, implemented in this stage;
**PENDING** = depends on something outside our control (hardware, login), with the
reason stated.

---

## 1. Summary

| Area | Situation before | What changed |
|---|---|---|
| Scope objectives | 3 of the 4 metrics of the evaluation framework (scope, 5.3) **did not exist**: Davies-Bouldin, local density, global structure (stress / distance correlation). Without them, part H3 of the hypothesis was not testable | Implemented in `ensy/quality.py`, with tests, in the API, in the panel, in the results and in the paper |
| Scope hypothesis | Absent from the paper | Stated (H1–H3) in December; superseded on 24 December by claims C1 to C3 (`docs/PROTOCOL.md`, `docs/confirmatory.py`) and E1/E2, see section 13 |
| Theoretical discussion (scope, 6.1) | Absent from the paper | Theoretical section on real and complex Hilbert spaces, with the 5 scope sources verified |
| Viewer slowness | `App` re-rendered the entire React tree every frame; labels redrawn as text every frame; shaders recompiled while flying | 3 fixes; ~6× more frames and 5–9× less layout on the same machine (section 6) |
| Gamepad (DualShock 4) | An idle controller locked the keyboard; no handling of non-standard mapping; a single controller read without a criterion | Module `src/gamepad.ts`; 16/16 checks with a simulated controller; physical USB/BT tests pending |
| Reproducibility | The "canonical" CI used `ubuntu-latest` and loose transitive dependencies; a rerun in December gave t-SNE/UMAP differing by up to 0.05 | Image, Python and transitive dependencies pinned; CPU and BLAS kernels recorded in each result |
| README | Outdated (3 models, status table saying "pending" for everything that already existed, broken links, `T` "planned") | Entirely rewritten as technical documentation; GIF and comparative figures |
| Paper (LaTeX) | Coherent in essence; it lacked the metrics, the hypothesis, the theoretical section and the gamepad control; one fragile claim; typo in the form " run" | Revised (section 5) |

---

## 2. Revised objectives and traceability matrix

General objective (scope, 1.5): analyse quantitatively and qualitatively how the
main projection techniques influence the geometric interpretation of
semantic spaces of language models.

| Objective / requirement | Functionality | Algorithm or procedure | Implementation | Status | Verification criterion |
|---|---|---|---|---|---|
| **O1** Visual analytics platform (scope: "Semantic Manifold Vector Visualizer"; today ENSy) | 3D viewer, colour layers, inspector, deep links | WebGL, one `BufferGeometry`, reticle selection | `src/App.tsx`, `src/components/SpaceVisualizer.tsx`, `SidebarLeft/Right.tsx` | OK; performance **FIXED** | TEST_PLAN OBJ-1, UI-1…UI-7 |
| **O2** Compare PCA, t-SNE, UMAP, Isomap by trustworthiness and continuity | Curves M_T(K), M_C(K) for K = 1…50; panel; 4 × 5 matrix | Co-ranking matrix (Lee & Verleysen, 2009); T&C (Venna & Kaski, 2001) | `ensy/coranking.py` (`metrics_from_q`), `ensy/experiment.py` | OK | AUT-1 (equal to `sklearn.manifold.trustworthiness` to 1e-12); OBJ-2 |
| **O3** Evaluate the preservation of groupings | Silhouette and Davies-Bouldin of the reference partition, in the original space and in each projection | Rousseeuw (1987); Davies & Bouldin (1979) | `experiment.silhouette`, `quality.davies_bouldin` | Silhouette OK; DB **NEW** | AUT-2 (`test_davies_bouldin_matches_definition`); OBJ-3 |
| **O4** Diagnose false neighbours and missing neighbours | Probing (green/red/blue); behaviour map B_NX,i | Sets T_K, F_K, M_K; per-point decomposition of B_NX | `coranking.neighbourhood_probe`, `coranking.local_b_nx`, layers in `SpaceVisualizer` | OK | AUT-1 (mean of B_NX,i = B_NX to 1e-12); OBJ-4 |
| R1a Neighbourhood | same as O2 | same | same | OK | same |
| R1b Cluster separation | same as O3 | same | same | **NEW** (DB) | same |
| R1c Local density (scope: "Local Density Estimation", UMAP) | r_dens(K) per projection | Local radius of Narayan, Berger & Cho (2021), uniform weights over the K neighbours; Pearson correlation of the logarithms | `quality.local_radius`, `quality.local_density` | **NEW** | AUT-2 (`test_density_*`) |
| R1d Global structure (scope: "Stress / distance correlation", Isomap, PCA) | SNS and ρ_D per projection | Scale-normalised stress (Smelser, Miller & Kobourov, 2024); Spearman of the distances (ZADU) | `quality.scale_normalised_stress`, `quality.global_structure` | **NEW** | AUT-2 (`test_optimal_alpha_*`, `test_isometry_is_perfect`) |
| R2 Isomap: filter disconnected components | Only the giant component is projected; removed words listed | Tenenbaum et al. (2000), note 19 | `projection.project` (`isomap` branch) | OK; interface message **FIXED** (it said scikit-learn "linked" components) | `test_isomap_keeps_only_giant_component` |
| R3 Reproducible protocol | Dataset with hash, pinned revisions, explicit parameters, seeds, CI | n/a | `ensy/dataset.py`, `projection.PARAMS`, `.github/workflows/experiment.yml` | **FIXED** (pinning of the runner and of the transitive dependencies) | AUT-8; section 4 |
| Hypothesis H1–H3 (superseded) | n/a | Replaced by the proposal's hypothesis as C1 to C3 (section 13) | `docs/PROTOCOL.md`, `docs/confirmatory.py`, `docs/DOCS.tex` | **NEW** | `confirmatory.py`, `check_claims.py`, CI |
| Gamepad control (interaction requirement of the project) | Flight (presentation mode removed on 24 December 2026) | Gamepad API, W3C standard layout | `src/gamepad.ts`, `SpaceVisualizer`, `BottomHUD` | **FIXED**; physical **PENDING** | `docs/check_gamepad.py`; TEST_PLAN GP-1…GP-13 |

Scope items explicitly outside the experiment, and declared as such in the
paper: contextual embeddings; applications (RAG, Quantum ML) and extensions
(temporal dynamics, alignment between models), which the scope places as
future work.

---

## 3. Gaps found and how they were resolved

### 3.1 Scientific

1. **Scope metrics missing.** Framework 5.3 of the scope associates a metric with each
   concept; Davies-Bouldin, local density and global structure
   did not exist in code nor in the paper. Implemented with foundations
   verified in the primary sources (section 7). Two choices were declared:
   - the stress is the **scale-normalised** one (SNS), not raw Kruskal stress,
     because the raw one changes with the arbitrary scale of t-SNE/UMAP and allows
     any ordering of the methods (Smelser et al., 2024);
   - the local radius uses **uniform weights** over the K neighbours instead of the
     densMAP kernel weights, so that the same number serves the four techniques.
2. **Formula error in the stress source.** The preprint (arXiv:2408.07724v2,
   section 3.2.3) prints α* with Σ d² (high dimension) in the denominator; the derivative
   that the text itself sets to zero gives Σ δ² (projection). The code uses the derived
   form and `test_optimal_alpha_minimises_normalised_stress` confirms
   numerically that it is the minimiser and the printed one is not.
3. **Hypothesis neither stated nor tested.** H1–H3 now appear in the introduction,
   each with its criterion in the protocol, and the discussion says what the data
   support and what they contradict.
4. **Fragile claim in the paper.** "With perplexity 30, the sign of B_TC
   differs between models" did not hold in a rerun (the four values
   stay close to zero). The text was rewritten to say what is robust.
5. **Scope theoretical section missing** (6.1: Hilbert spaces, barren
   plateaus, measurement cost, NISQ, no-cloning). Written as a theoretical note,
   without an experiment, with the 5 sources verified.
6. **Surface form.** The paper said that in Qwen "`run` and `run`" are
   different rows; the second is "`␣run`" (LaTeX swallowed the space).

### 3.2 Technical

7. **Per-frame re-rendering (main cause of the slowness).** The rendering loop
   called `setCameraCoords` every frame, and React rebuilt the
   entire tree 60 times per second. The pose now lives in a `ref`; the
   X/Y/Z readout updates at most every 100 ms.
8. **Settings were not saved during flight.** The "save
   every second" interval depended on that state and was recreated every frame, without
   ever firing. It now saves when a setting changes and when the camera stops.
9. **MathJax scanning the document every 1.2 s**, unnecessarily (all
   formulas go through the `<Tex>` component). Removed.
10. **Labels redrawn per frame.** `strokeText` was the most expensive JavaScript function
    in the loop. Each word is now rasterised once and reused.
11. **Shader recompilation.** The adaptive grid discarded the materials at
    every zoom change, and three.js recompiled the programs. Materials
    are now shared and never discarded.
12. **An idle gamepad locked the keyboard.** The polling reset every frame the
    flags that W/A/S/D set. States separated and summed.
13. **Non-standard mapping** (for example, Firefox on Windows) was read with
    wrong indices. It is now detected, reported and ignored.
14. **Unused template dependencies** (`@google/genai`, `express`,
    `dotenv`, `motion` etc.). Removed.
15. **README outdated and with broken links.** Rewritten.
16. **Isomap message** said scikit-learn linked components; the
    code removes the points outside the giant component. Fixed, and it lists the
    removed words.
17. **Server started twice and could hang.** `uvicorn.run("app:app")`
    imported `app.py` a second time: the dataset was loaded twice and
    two warm-up threads competed for the CPU. The object is now passed
    directly. In addition, the warm-up thread started at module import
    and imported C extensions lazily; one such import
    during a threadpoolctl call in another thread deadlocks the process
    (the dynamic loader and the GIL wait for each other). This was observed
    on the workstation: the test suite stopped forever when importing `app`.
    The extensions are now imported in the main thread before any
    other thread, and the warm-up only starts when the server is started, not
    on import.
18. **t-SNE slow and dependent on the number of threads.** On a hybrid 32-thread
    CPU (i9-13900K, the workstation), the Qwen t-SNE took 2.2 s with
    `OMP_NUM_THREADS=4` and 62.5 s with 8; a 60-point t-SNE took 0.87 s and
    37.8 s. In addition, with a fixed seed, the result changed with the number of
    threads (up to 21.7 units between 1 and 4 BLAS threads; 0.38 between 1 and 4
    OpenMP threads). t-SNE and UMAP now run with all BLAS and OpenMP pools
    limited to 4, the number of cores of the runner that generates the canonical
    results (`ensy/projection.py`, `N_THREADS`; test
    `tests/test_projection_threads.py`).
19. **Figures with values that did not match the tables.** The figures and the GIF
    had been generated in this session's cloud, on a processor with AVX-512; the
    UMAP panels (and the card's B_NX) differed from the canonical numbers. In
    addition, the card showed raw TeX (`M_T`, `B_NX`). Now: composed symbols
    (italic, real subscript, `ρ_D`); the positions are computed by the
    *ENSy Figure layouts* workflow on a runner without AVX-512 (run 51210234106) and the
    script checks each value against `results/main_*.json` (K = 10) before
    drawing, failing if it differs by more than 10⁻⁶.

---

## 4. Reproducibility: what was found

Rerunning the canonical workflow in December, with the same code and the same
dataset, gave:

| Configurations | Maximum difference from the versioned results (October) |
|---|---|
| PCA, PCA-NC, Isomap (deterministic) | 0 (exact) |
| t-SNE and UMAP | up to 0.05 in M_T, Q_NX, B_NX |

Investigation, one variable at a time (runs of the *ENSy Experiment* workflow):

| Run | What changed | Difference from October | Difference from the previous one |
|---|---|---|---|
| 51193247770 | nothing (new code only) | 0.05 | n/a |
| 51195030433 | image `ubuntu-24.04`, Python 3.12.14 | 0.05 | n/a |
| 51197014634 | + transitive dependencies pinned at the October versions (`pynndescent` 0.6.0, `numba` 0.68.0, `threadpoolctl` 3.7.0); CPU recording | 0.05 | 1.3·10⁻⁶ |
| 51198503602 | + fixed OpenBLAS kernels (`OPENBLAS_CORETYPE=Haswell`) | 0.05 | n/a |
| 51200246207 | repetition of the previous one | n/a | **1.1·10⁻⁶** |
| 51204333839 | + 4 fixed threads; landed on an Intel Xeon 8370C (AVX-512) | t-SNE 0; UMAP up to 0.07 | n/a |
| 51207008528 | + fixed Numba target (later reverted); AMD EPYC 9V74 (AVX-512) | t-SNE 0; UMAP up to 0.07 | 1.1·10⁻⁶ from the previous one |

Conclusion: the dependencies were not the cause. Two runs on the same CPU
agree to 10⁻⁶ even with different transitive versions. Two hardware choices
change a stochastic projection with a fixed seed:

1. **The linear algebra kernels** that OpenBLAS chooses for the processor
   (run 51197014634 landed on an AMD EPYC 9V74 with AVX-512, "SkylakeX"
   kernels; the others, on EPYC 7763, "Haswell" kernels).
2. **The number of BLAS and OpenMP threads**, which changes the order of the parallel
   sums. Measured on the workstation, Qwen t-SNE: 1 versus 4 BLAS threads
   moved points by up to 21.7 units; 1 versus 4 OpenMP threads, 0.38.

The October result did not record the CPU and cannot be recreated. The following
were pinned: image and Python, transitive dependencies, OpenBLAS Haswell kernels
(`ensy/__init__.py` sets `OPENBLAS_CORETYPE` when importing the package, on
x86-64 CPUs with AVX2; the workflow also declares it) and 4 threads for t-SNE and UMAP
(`ensy/projection.py`, `N_THREADS`, equal to the number of cores of the runner); CPU,
kernels and threads are recorded in each result.

**Resolved (23 December 2026): bit-identical layouts on any x86-64 processor
with AVX2.** The difference first attributed to AVX-512 was bisected stage by
stage (scripts in `scripts/`: `layout_fingerprint.py`, `tsne_stages.py`,
`tsne_trace.py`; workflow `.github/workflows/fingerprint.yml`). It had five
separate causes, none of which is the instruction set as such:

| Stage | Cause | Evidence | Fix |
|---|---|---|---|
| Cosine distances in t-SNE (scikit-learn) | the float32 Gram matrix depends on the number of BLAS threads | Gram matrix of Qwen: 1, 2 and 4 threads give three different matrices on the i9; the same count (1 or 2) gives the same matrix on the i9 and on a 2-core Xeon with AVX-512 | BLAS single-threaded inside the projections (`ensy/projection.py`) |
| UMAP curve parameters a, b | `find_ab_params` fits through NumPy's `exp`/`power`, which have AVX-512 implementations | a = 1.5769434602697652 (Xeon) vs 1.57694346046584 (i9); with NumPy's AVX-512 groups disabled the Xeon gives the i9 value | `a`, `b` written out in `PARAMS` (the values umap-learn fits) and `NPY_DISABLE_CPU_FEATURES` for the AVX-512 groups (`ensy/__init__.py`) |
| UMAP numba code (σ, optimiser) | numba compiles for the host; `NUMBA_CPU_NAME` alone keeps the host's feature list, AVX-512 included, which is why the October test failed | with an explicit feature list the optimiser's machine code has the same SHA-256 on both CPUs (no `zmm` registers) | `NUMBA_CPU_NAME=haswell` and an explicit `NUMBA_CPU_FEATURES` (`ensy/__init__.py`) |
| Isomap | `eigen_solver="auto"` uses ARPACK for three components, and Isomap gives ARPACK no random state | three runs on one machine, three different layouts (1.5·10⁻⁶) | `eigen_solver="dense"`, the exact eigendecomposition of classical MDS |
| t-SNE optimiser | scikit-learn sums the normalisation term of the Barnes-Hut gradient over OpenMP threads (`sum_Q += size * qijZ` in a `prange`, `_barnes_hut_tsne.pyx`, lines 181 to 221 in 1.6.1), a reduction with unspecified order | Gemma 2, perplexity 5: rows, k-NN, P and initialisation identical on the i9 and on Xeon 6975P-C / EPYC runners; gradient different from iteration 525, positions from iteration 700 | OpenMP single-threaded for t-SNE (Gemma 2: 1.3 s → 2.0 s) |

Result: the 30 layouts of the six models (fingerprints of
`scripts/layout_fingerprint.py`) are bit-identical on an Intel Core i9-13900K
(32 threads, AVX2) and a 4-core Intel Xeon 6973P-C runner with AVX-512
(fingerprint run 51363468812). The CI no longer refuses AVX-512 runners and
checks every layout bit for bit against the committed ones
(`.github/workflows/experiment.yml`, job `compare`). The workstation's own
environment also had a drift that the bisection exposed: its venv held numba
0.65.1 and llvmlite 0.47.0 instead of the pinned 0.68.0 and 0.50.0; it was
re-synchronised with `requirements.txt`.

The canonical numbers of the paper were then those of run 51198503602 (AMD EPYC
7763, without AVX-512). For the current model set see section 12.

**Reproduction on another processor without AVX-512.** With these settings, the
workstation (Intel Core i9-13900K) redid the main matrix of the four models and compared it with the canonical run (AMD EPYC 7763):

| Configurations | Maximum difference |
|---|---|
| t-SNE p5, t-SNE p30, UMAP (4 models) | 0 (identical) |
| PCA | 0 (≤ 2·10⁻¹⁶ in the scope measures) |
| Isomap | ≤ 2.1·10⁻⁶ |

Gemma 2 was also redone after the workstation received the Hugging
Face token: the five configurations matched (max. 8.4·10⁻⁸, Isomap). This
revealed a defect: the HTTP range row reader only read `HF_TOKEN` from the
environment and ignored the token saved by `hf auth login` (fixed in
`ensy/models.py`).

Conclusion for the paper: all quantitative claims, except one (item 4
of section 3), remained valid with the December numbers
(`docs/check_claims.py`). This reinforces what the paper already said: for stochastic
methods, the correct report is the distribution over seeds, not a single value.

---

## 5. Academic document (`docs/DOCS.tex`)

Changes:

- Version 2.2.0, December 2026.
- Introduction: research question aligned with the scope ("geometric structure",
  not only neighbourhood), hypothesis H1–H3, contributions.
- Background: Davies-Bouldin; new subsection "Global structure and local
  density" with SNS, α*, ρ_D, R_K and r_dens.
- Methods: protocol with the new metrics and the criterion for each hypothesis.
- Visual comparison: the 9 full-page screenshots were replaced by 2
  composite figures legible in print (5 projections of Gemma; UMAP in the 4
  models), with Procrustes alignment declared and without a decorative plane.
- Results and discussion: table of the scope metrics; discussion of the
  hypotheses; density inverted by PCA; fragile claim rewritten.
- Theoretical note on real and complex Hilbert spaces.
- Appendices: full API, `P` key, gamepad table.
- References r24–r32 (all verified, with DOI or arXiv).

Compilation: 16 pages, without undefined references or citations (section 8).

---

## 6. Performance

Measured with `docs/bench_frontend.py` on the laboratory workstation (32 cores,
RTX 4070 Ti), Chromium without GPU (WSL does not expose the D3D12 driver to Mesa), Qwen 2.5
with UMAP, 3 runs of 15 s with the camera flying between tokens:

| | Original (`production`, 59df94d) | `dev` (fixes 7–11) |
|---|---|---|
| Frames per second | 1.3–1.4 | 3.7–8.7 |
| Layout (ms per second) | 124–145 | 15–28 |
| `App` renders per second | ≈ 1 per frame | ≤ 10 (throttled) |

The absolute FPS is low because WebGL runs in software on this machine; on a
machine with a GPU the numbers will be different. The relative comparison (same machine,
same browser) is what matters. After the fixes, the main thread
spends most of its time idle: the remaining bottleneck on this machine is
software rasterisation, which does not exist with a GPU.

**To be measured:** FPS on the presentation machine, with a GPU, with the same script.

---

## 7. Bibliographic sources

Sources already used in the project and checked against the code (Lee & Verleysen 2009;
Venna & Kaski 2001, 2006; van der Maaten & Hinton 2008; McInnes et al. 2018;
Tenenbaum et al. 2000; Rousseeuw 1987; Pearson 1901; Hotelling 1933). The previous scientific
review (`docs/notes/v2.1.3_scientific_review.md`) had already read them
in full text, including through the NotebookLM sources.

**New sources consulted in this stage**, all with a verified public URL:

| Reference | What for | URL |
|---|---|---|
| Davies & Bouldin (1979), IEEE TPAMI 1(2):224–227 | definition of DB | https://doi.org/10.1109/TPAMI.1979.4766909 |
| Smelser, Miller & Kobourov (2024), BELIV | scale-normalised stress; α* | https://arxiv.org/abs/2408.07724 |
| Jeon et al. (2023), ZADU, IEEE VIS | Spearman's ρ and SNS as standard measures; cited in the scope | https://arxiv.org/abs/2308.00282 |
| Narayan, Berger & Cho (2021), Nat. Biotechnol. 39:765–774 | local radius and density correlation | https://doi.org/10.1038/s41587-020-00801-7 |
| Wang et al. (2019), WWW, pp. 3293–3299 | Semantic Hilbert Space | https://doi.org/10.1145/3308558.3313516 |
| Havlíček et al. (2019), Nature 567:209–212 | quantum kernel estimation through measurements | https://doi.org/10.1038/s41586-019-0980-2 |
| McClean et al. (2018), Nat. Commun. 9:4812 | barren plateaus | https://doi.org/10.1038/s41467-018-07090-4 |
| Preskill (2018), Quantum 2:79 | NISQ, noise limits the size of circuits | https://doi.org/10.22331/q-2018-08-06-79 |
| Wootters & Zurek (1982), Nature 299:802–803 | no-cloning | https://doi.org/10.1038/299802a0 |
| W3C Gamepad, standard layout | indices of the buttons and axes | https://www.w3.org/TR/gamepad/#remapping |

**NotebookLM.** The connection to NotebookLM in Alex's notebook is
configured, but the Google session saved by `nlm` was rejected by the service
("NotebookLM rejected the credentials extracted from the saved browser
profile"). Until `nlm login --clear` is run, the notebook sources could not be
consulted again in this stage; the new claims were checked directly in the
primary sources listed above.

---

## 8. Tests run and results

| Test | Type | Where | Result |
|---|---|---|---|
| `tests/test_quality.py` (10) | AUT | cloud | passed |
| `tests/test_coranking.py` (28) | AUT | cloud | passed |
| `tests/test_projector.py`, `tests/test_interop_api.py` (16) | AUT | cloud | passed |
| `npm run lint` (tsc) | AUT | cloud | zero errors |
| `vite build` | AUT | cloud and workstation | ok |
| Local reproduction from the extracted rows | AUT | cloud | PCA, PCA-NC, Isomap identical to the versioned ones |
| Reproduction of the main matrix on another processor (4 models; Haswell, 4 threads) | AUT | workstation (i9-13900K) | identical to the canonical run (max. 2.1·10⁻⁶) |
| `tests/test_projection_threads.py` (external thread limit does not leak) | AUT | cloud | passed |
| Canonical workflow (CI), 5 runs | AUT | GitHub Actions | all green (validation, dataset hash, matrix, ablation, sensitivity); differences in section 4 |
| Full suite `pytest tests` (72, includes `test_dataset` and `test_models` with Hugging Face) | AUT | workstation | 72 passed |
| `tests/test_api.py` (server running, Qwen) | AUT | workstation | 46 passed |
| `docs/check_gamepad.py` (simulated DualShock 4) | AUT | workstation | 16/16 with the machine idle. With the old warm-up occupying ~25 cores (item 18), 4 time-dependent checks failed; after the fix, 16/16 |
| `docs/bench_frontend.py` | AUT | workstation | section 6 |
| `docs/check_claims.py` (all numerical claims of the text, including H1–H3) | AUT | cloud | 0 failures with the canonical numbers |
| Compilation of the paper (Tectonic) | AUT | workstation | 16 pages; no undefined references nor overfull boxes; only cosmetic *underfull* warnings |

In the cloud, `tests/test_dataset.py` and `tests/test_models.py` do not run (the proxy
blocks Hugging Face); on the workstation and in CI they run and pass.

---

## 9. Pending items

State at 24 December 2026 (sections 12 and 13). The items of the earlier
version of this table (GPU frame rate, NotebookLM login, screenshots) are done.

| Pending item | Why it is pending | How to close it |
|---|---|---|
| Physical tests of the DualShock 4 over USB and Bluetooth (GP-1…GP-13) | they require the controller in hand; a simulated controller passes 16/16 | script in `TEST_PLAN.md`, section 6; adjust `GAMEPAD_LOOK_SPEED` and `STICK_DEADZONE` if necessary |
| Cause of the last-bit PCA difference on Windows | found on 23 December (section 12); results are reproduced on Linux, and the paper states the limit | compare the LAPACK/OpenBLAS paths of the Windows and Linux wheels stage by stage, as was done for AVX-512 (section 4) |
| 2-D analysis over five seeds; confirmatory test of the proposal's hypothesis | done 24 December (section 13) | -- |
| Distribution as an installable application | outside the scope of the proposal (the v2.1.2 plan listed "no desktop packaging" as a non-goal) | not planned |

---

## 10. Status of the DualShock 4

- Mapping: W3C standard layout, DS4 names in `src/gamepad.ts`; documented in the
  README (section 10) and in the appendix of the paper.
- Detection and identification: the panel shows "DualShock 4 (054c:05c4)" or
  "(054c:09cc)"; without a controller, "no controller"; with a non-standard mapping, a warning.
- Radial dead zone with rescaling (0.18); triggers with threshold 0.1.
- Buttons on rising edge: holding does not repeat; only one controller is read.
- Disconnection stops movement immediately; reconnection resumes without reloading.
- Keyboard and gamepad independent.
- **Verified with a simulated controller (16/16). Not verified with the physical
  controller.** The API does not report USB or Bluetooth, so the two modes can only be
  verified by hand, with the script of the test plan.

---

## 11. Mock examination panel and peer review (23 December 2026)

Three examiners and three expert reviewers, simulated by independent
agents, examined and reviewed version 2.2.0. Reports:
[`docs/review/MOCK_DEFENCE_REPORT.md`](review/MOCK_DEFENCE_REPORT.md)
(approved with reservations, grade 7.7) and
[`docs/review/PEER_REVIEW_REPORT.md`](review/PEER_REVIEW_REPORT.md)
(major revisions). Raw material in `docs/review/panel/` and
`docs/review/reviewers/`.

Resulting changes (version 2.3.0):

- **Code:** R_NX/B_NX/Q_NX curves for every K and AUC in log K
  (`ensy/coranking.py`); 10-NN purity, rank-based separation, hubness,
  Pearson correlation of the distances and density by Spearman
  (`ensy/quality.py`); descriptors of the original space, frequency
  control, random baselines, stability of B_NX under noise,
  centred reference, paired comparison between models and robustness
  file (centred, Euclidean, exact t-SNE) (`ensy/experiment.py`);
  UMAP and Isomap parameters written out in full and the final t-SNE KL
  recorded (`ensy/projection.py`); `config.json` facts per model
  (`ensy/models.py`).
- **CI:** refuses runners with AVX-512, `pipefail`, `--strict --tol 1e-5`,
  compares sensitivity and robustness, runs the whole Python suite.
- **Results:** run 51245184233 (AMD EPYC 7763), identical to the previous one
  in all the old measures (strict comparison passed).
- **Paper:** Results and Discussion rewritten; decision rule;
  hypotheses H2 and H3 reread and marked as exploratory; related
  work; extended limitations; `docs/check_claims.py` rewritten.
- **Figures:** orthographic camera with all points, Procrustes described
  as rotation or reflection, Okabe-Ito palette with distinct line styles and markers,
  new figure R_NX(K) and B_NX(K) with seed bands; probing colours
  in the frontend also Okabe-Ito.

---

## 12. Six tied causal Transformers and closing state (23 December 2026)

**Model set.** The earlier sets mixed decoders and encoders and included a
distilled checkpoint (Gemma 2 2B) and an instruction-tuned one (Qwen 2.5
Instruct). The set was replaced by one class with fixed inclusion criteria:
Transformer pre-trained from scratch by next-token prediction, base
checkpoint, input matrix tied to the output layer, one model per laboratory
(paper, section "Models"): GPT-2, Qwen 2.5 0.5B, Gemma 2B (v1), OLMo 1B,
SmolLM2 360M, BLOOM 560M. Tying is a test (`tests/test_models.py::test_input_matrix_is_tied`).
Every fact about the models in the paper (data, tokens, sequence length,
positions, tokenizer, tying, BLOOM's embedding LayerNorm, Gemma 2's
distillation) was checked in the authors' reports through NotebookLM
(notebook "TCC ENSy: Redução de Dimensionalidade e Embeddings (fontes)", full-text
PDFs added on 23 December) and the bibliographic data on the ACL Anthology.

**Dataset.** Rebuilt with transformers 5.27.1: N = 432 (144 per category),
hash `37ad3d560734`. The other five models together keep 146 function words;
BLOOM's tokenizer splits two.

**Results and reproduction.** The five analyses were computed on the
workstation (Intel Core i9-13900K, Linux, no AVX-512) with the commands of the
canonical workflow and committed (0af8417). Workflow run 51451412015 on dev
reproduced every number (largest difference 3.7e-9, in the main and ablation
files; source not traced) on three processors (main matrix, ablation and
resampling on an Intel Xeon Platinum 8573C with AVX-512; sensitivity on an Intel
Xeon 6973P-C with AVX-512; robustness on an AMD EPYC 7763) and the 36 saved
layouts of the main matrix and the ablation (72 arrays with the Isomap index
vectors) bit for bit. The compare job now fails if a committed result or a CI
result is missing, and checks the number of saved layouts.

**Tests on the workstation** (pinned environment, `.venv-new`): `pytest tests`
without the API suite, 97 passed; `tests/test_api.py` with the server, 46
passed; `docs/check_claims.py`, 0 failures. The test configuration now imports
`ensy` first, so the kernel settings apply during the tests, and `ensy` warns
when it is imported after NumPy or numba.

**Windows.** On the notebook (Ryzen 5 5500U, Windows), with the same package
versions and kernel settings, Isomap is identical, PCA differs by at most
2.1e-15, and t-SNE and UMAP reach different layouts (Qwen 2.5 at K = 10:
trustworthiness up to 0.0013 and B_NX up to 0.009 apart; UMAP B_NX +0.014 on
Windows, +0.023 on Linux). Cause found on 24 December (`scripts/pca_stages.py`): every stage up to the centred float64 matrix is bit-identical; the SVD differs. On the same Ryzen 5 5500U, NumPy 2.1.3's Linux wheel (WSL) gives the Linux singular values bit for bit and its Windows wheel does not; both bundle OpenBLAS 0.3.27 (scipy-openblas64) with Haswell kernels and one thread, so the difference is in the two builds of the library.
The claim of bit-identical layouts was scoped to Linux in `ensy/__init__.py`,
the README and the paper.

**Paper.** Prose rewritten for the new set (abstract, introduction, models with
a table of pre-training facts, dataset, every results subsection, discussion,
limitations, conclusion, appendices); references r54 to r58 added (Gemma 2,
OLMo, SmolLM2, BLOOM, Press and Wolf), RoBERTa and ModernBERT removed.
`docs/check_claims.py` rewritten for the new prose: 0 failures. Findings that
changed with the new set: t-SNE at perplexity 30 is extrusive in every model,
seed and variant in 3D but not in Gemma in 2D; Gemma and BLOOM, the spaces with
the strongest common direction, are the least faithfully projected; centring
lifts Gemma but not BLOOM.

**Interface.** Editor-like workbench (title bar with command box, activity bar,
side bars, tabs per model and projection, bottom panel), own icon set, Chrome-
style tabs; screenshots recaptured on the workstation with a Chromium that
supports CSS `text-box`, so the numbers in them equal the committed results.

**Frame rate.** Notebook (native, Edge 159): N = 432 at the 60 Hz display rate
with or without labels; N = 3,000: 44.8 to 46.2 FPS with labels, 52.9 to 53.9
without. Workstation (WSL): 21 to 32 FPS at N = 432 in a slow session
(`docs/benchmarks/README.md`).

**Dependencies.** Security bump (Pillow, nltk, transformers, huggingface_hub,
tokenizers, torch, pytest family, requests explicit, accelerate removed, vite,
npm audit fix) validated by CI with identical numbers. The Dependabot alerts
of `production` close when `dev` is merged. On 24 December 2026 `pip-audit` on
`requirements-ci.lock` found advisories in starlette 0.45.3 (through fastapi
0.115.8) and setuptools 78.1.0; fastapi went to 0.168.4 (starlette 1.11.2) and
setuptools to 84.2.1, and the API tests pass. One advisory stays open: Pillow
13.0.0, CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9, an integer overflow in
`ImageMath` division on crafted mode-I images), for which no fixed release
exists yet. ENSy does not call `ImageMath` and opens no image supplied by a user;
Pillow is used only by matplotlib to write the figures. `npm audit` reports no
vulnerabilities.

**Review.** A new round of three independent reviewers on this version, and what
was changed in answer, is recorded in
[`review/ROUND4_SIX_MODELS.md`](review/ROUND4_SIX_MODELS.md). The main change:
the rule for differences between models now also requires the full-sample
difference +- 2.935 jackknife SE to exclude zero (7 of 75 comparisons by Q_NX
instead of 34).


## 13. Confirmatory round and reframing (24 December 2026)

**Why.** A check of the TCC proposal in NotebookLM ("Escopo_Pesquisa_TCC", Sec. 1.4)
found a hypothesis different from the paper's H2/H3 (category separation by
t-SNE/UMAP; UMAP better than t-SNE globally). Correction (round 5, reviewer A): the
proposal exists in two unreviewed drafts by the author; the PDF draft does state
those two predictions, so they were not "wrongly" attributed. Both drafts are now
quoted in the paper and in the addendum of `docs/PROTOCOL.md`; the author decided
(24 December) that neither is official and to keep the frozen design. The
proposal's hypothesis is: neighbourhood-preserving methods have higher
trustworthiness and continuity, linear methods preserve global properties better,
and no technique is universally superior. The author chose a confirmatory design
on a new sample, the proposal's title, and four reinforcements (related-work table,
95% intervals, 2-D over five seeds, Hilbert section trimmed to future work).
ENSy is framed as the instrument; the object of study is the geometry of the
embedding spaces and what projections preserve of it.

**Order of events (git history).**

| Commit | What |
|---|---|
| `22150c9` (06:49 -03) | `docs/PROTOCOL.md` frozen: claims C1 to C3, criteria, the confirmatory sample's rules, `docs/confirmatory.py` |
| `033d5b5` | Brown sample (built 09:49:58 UTC, after the protocol), its main, sensitivity and resampling results; PTB sensitivity rerun adds 2-D seed aggregates (every other number identical: maximum difference 0, checked on the workstation) |
| `66bb30f` | paper rewritten; `check_claims.py` extended |
| `08b4ce4` | CI reproduces the confirmatory sample and its analyses |

The Brown file's metadata strings (`rules.disambiguation`,
`rules.auxiliaries_as_function_words`) first said "PTB occurrences" and listed the
PTB auxiliaries; they were corrected in place. The hash covers the items only and
did not change.

**Outcome, as it came out** (`python docs/confirmatory.py --hash cd8ff9c81179`):

| Claim | PTB (exploratory) | Brown (confirmatory) |
|---|---|---|
| C1 trustworthiness | 18/18 | 16/18 (not Gemma t-SNE p5, p30) |
| C1 continuity | 16/18 | 12/18 (t-SNE: GPT-2 p5, BLOOM p5, Gemma p5 and p30, OLMo p5 and p30) |
| C1 | 34/36 partly supported | 28/36 partly supported |
| C2 rho_D | 9/18 | 13/18 (not GPT-2 x3, SmolLM2 p30, BLOOM p30) |
| C2 R_NX(N/4) | 13/18 | 17/18 (not GPT-2 UMAP) |
| C2 | 22/36 partly supported | 30/36 partly supported |
| C3 | 6/6 supported | 6/6 supported |

**Findings that changed with the reinforcements.**

- 2-D over five seeds: t-SNE at perplexity 30 is extrusive in four models (GPT-2,
  Qwen, OLMo, SmolLM2), not five as the single seed suggested; p30 above p5 in area
  only in GPT-2, OLMo and SmolLM2.
- 95% intervals with the words resampled: B_NX(10) excludes zero only for t-SNE p30
  in GPT-2 and SmolLM2 on PTB; on Brown, for p30 in all six models (and Isomap in
  Qwen and OLMo). The paper states this.
- The Embedding Projector paper (2016) offers PCA, t-SNE and custom linear
  projections; the earlier text said UMAP, which the 2016 paper does not include.

**Related-work table.** Facts read in NotebookLM (notebook d811b20c; Espadoto,
Smilkov and Ning PDFs added this session) and on the publishers' pages: Venna and
Kaski 2006, Lee and Verleysen 2009, Espadoto et al. 2021, Kobak and Linderman 2021,
Smilkov et al. 2016, Cai et al. 2021, Ning et al. 2025 (arXiv:2511.21594), Jo and
Choi 2026 (Appl. Sci. 16(7) 3307). Brown corpus cited by its manual (Francis and
Kucera 1964/1979).

**CI.** Run 51568897140 (dev, `08b4ce4`): both samples rebuilt with identical
hashes; every committed number reproduced to 1e-5; 66 layouts identical bit for bit
(main and ablation of PTB, main of Brown); C1 28/36, C2 30/36, C3 6/6 recomputed in the
job. Processors: Intel Xeon Platinum 8573C (main), AMD EPYC 9V74 (sensitivity,
robustness, resampling), Intel Xeon 6975P-C (confirmatory). Run 51647308066 (dev, `b1a50fe`), after
the robustness and ablation of Brown were added, the actions pinned by SHA and the
dependencies hash-locked (`requirements-ci.lock`): every committed number of both
samples reproduced (largest difference 7.45e-9), 72 layouts identical bit for bit
(42 from an Intel Xeon 6975P-C, 30 from an AMD EPYC 9V74), claims identical,
`check_claims.py` 0 failures.

**End of the R_NX curves.** Asked by the author whether the fall of every curve
near K = N-2 is an artefact: it is computed. K runs to N-2 = 430 (K = N-1 excluded,
R_NX undefined there). At K = N-2, R_NX = 1 - (N-1)m/(N(N-2)), m = words whose farthest
word differs between spaces (new test in `tests/test_coranking.py`). The chance spread
does not grow near the end (SD 0.002 to 0.003 over 30 random layouts at every K,
`scripts/r_nx_tail.py`). Near the end R_NX measures agreement of the farthest words,
not neighbourhoods; no comparison is made at a single K above 108, and the area under R_NX (used in C3) gives 10% of its weight to K above N/2; the paper says so (Section VI-D).

**Review round 5.** Three reviewers; all findings adopted after verification,
recorded in [`review/ROUND5_REFRAMED.md`](review/ROUND5_REFRAMED.md). Related-work
sources now also include Liu et al. 2018 (TVCG) and Nosek et al. 2018 (PNAS), read on
the publishers' pages; Cai et al. 2021 and Jo and Choi 2026 were read on OpenReview
and MDPI, not in NotebookLM.

**Review round 6** (four reviewers, all minor revision): see
[`review/ROUND6_CONSENSUS.md`](review/ROUND6_CONSENSUS.md). The resampling of both
samples was rerun to give every cell of C1 and C2 a word-sampling interval (every
earlier number unchanged); with it, 21 and 18 of the 36 confirmatory cells are
resolved, and the label of C2 is not robust to the sampling of the words. CI now also
checks that the paper's tables and prose follow from the committed results.
