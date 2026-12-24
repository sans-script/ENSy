# Reviewer D, round 6: the instrument and the reproducibility of the evidence

Reviewed: branch `dev`, commit `a1b8002` (HEAD). Focus: does the code compute what
the paper says, and can the evidence be reproduced. Scripts I wrote are in
`/tmp/rd/` (outside the repository); nothing in the repository was edited except
this file.

## 1. Verdict: minor revision

The measurement code matches the paper's formulas exactly: I recomputed every
co-ranking quantity independently on synthetic data and against scikit-learn, the
`LT`/`UT` convention and the sign of `B_NX` match Lee and Verleysen (2009, Eqs. 22
and 23, p. 1434, checked in NotebookLM), `docs/confirmatory.py` implements
`docs/PROTOCOL.md` as written, and the confirmatory outcomes, the "8 of 72 cells
decided by less than 0.01" and the outlier figures reproduce from `results/`.
CI run 51589326751 (commit `201d6c5`; HEAD differs only in `docs/CONTINUE.md` and
the PDF) rebuilt both samples with identical hashes, reproduced all eight committed
result files to at most 7.5e-9 and all 66 layouts bit for bit. Running
`docs/update_results.py` on a clean `git archive` copy regenerates `DOCS.tex`
byte for byte. I found nothing that changes a result. What is left is about what
a third party can reproduce from the README alone, three places where the text
describes the pipeline wrongly or incompletely, and a few silent defaults. None of
it is blocking; finding 1 should be fixed before the defence, because an examiner
who follows the README literally will lose the reference files they are meant to
compare against.

## 2. Findings

### D6.1 (major) The README instructions overwrite the files they are meant to reproduce

**Location:** `README.md`, section 12 (lines 342 to 355).

**Problem:** `python -m ensy.dataset` writes to `data/dataset.json` by default
(`DEFAULT_OUT`, `ensy/dataset.py` l.45), and `python -m ensy.experiment` writes to
`results/` by default (`--out`, default `Path("results")`, `ensy/experiment.py`).
Result files are named `<kind>_<hash>.json`, so a rerun replaces the committed file
with the new one. Someone who follows the README in order overwrites the committed
dataset, and then every committed result, before they get to `python -m ensy.compare
A.json B.json`, and has nothing left to compare against (unless they know to use
`git`). The Brown command takes `--exclude data/dataset.json`, so if the first
rebuild had come out different, the confirmatory sample would be built against
the wrong exclusion list. CI avoids all this by writing to `/tmp/dataset*.json` and
`ci-results/` (`.github/workflows/experiment.yml`). The README also gives no step
that checks the Brown hash, and says nothing about the token needed for Gemma when
running the experiment (it says "Without a token the other five models still work",
but the default `--models` includes Gemma, so the run fails without one).

**Fix:** use the same commands as CI:
```
python -m ensy.dataset --out /tmp/dataset.json        # the hash must equal data/dataset.json's
python -m ensy.experiment --out repro                 # likewise --ablation/--sensitivity/--robustness/--resampling
python -m ensy.dataset --corpus brown --exclude data/dataset.json --content-only --n-per-category 216 --out /tmp/dataset_brown.json
python -m ensy.experiment --dataset data/dataset_brown.json --out repro     # also --sensitivity, --resampling
python docs/confirmatory.py --hash cd8ff9c81179 --results-dir repro
python -m ensy.compare results/main_37ad3d560734.json repro/main_37ad3d560734.json --strict --tol 1e-5
```
Add: "All six models, Gemma included, are needed for the experiment; set `HF_TOKEN` first."

### D6.2 (minor) The dataset rebuild does not use the recorded model revisions, and the hash does not cover them

**Location:** `ensy/dataset.py` l.232 (`revisions = {k: M.resolved_revision(k) ...}`),
`ensy/models.py` l.109 to 116; DOCS.tex, data paragraph ("records ... the model
revisions and a SHA-256 hash of the items").

**Problem:** `build()` fetches the current HEAD SHA of each Hugging Face repository
(`model_info(hf_id).sha`, with no revision) and loads the tokenizer at that commit.
It does not use the revisions recorded in `data/dataset.json`. `resolved_revision`
returns `None` on any exception (no network, Gemma without a token), and the
tokenizer is then loaded at the default revision without a warning.
`dataset_hash` covers only `sorted(model_keys)` and the items (l.211 to 215), not the
revisions. So the CI rebuild check means "today's tokenizers give the same items".
It cannot report a false match, because the token ids are in the items, but it is
not a pinned rebuild: if an upstream repository changes its tokenizer, the check
fails even though the recorded revision still exists. Embedding extraction itself
is pinned (`EmbeddingCache.get` passes `dataset["models"][k]["revision"]`).

**Fix:** add a `--revisions-from data/dataset.json` option (used by CI) that passes
the recorded SHAs to `single_token_filter`; have `resolved_revision` raise instead
of returning `None`, or set `frozen: false` when any revision is `None`.

### D6.3 (minor) The Methods paragraph on reproducibility describes an older workflow

**Location:** DOCS.tex l.828 to 837.

**Problem:** It says the workflow has "one job that extracts the embedding rows once
and four parallel jobs" and that the last job checks "any saved layout (main matrix
and ablation)". `experiment.yml` now has five analysis jobs (`main, sensitivity,
robustness, resampling, confirmatory`), and the layout check covers
`main_layouts_cd8ff9c81179.npz` too (30 + 6 + 30 = 66). The paragraph's last
sentence mentions the 66 layouts, so the paragraph contradicts itself.

**Fix:** "... has one job that extracts the embedding rows of both samples once and
five parallel jobs: the main matrix with the ablation and the validation tests
(after rebuilding the exploratory sample and checking its hash), the sensitivity,
the robustness and the resampling analyses, and the confirmatory sample (rebuilt
and hash-checked, then its main matrix, sensitivity and resampling, and
\texttt{docs/confirmatory.py}). A last job fails if any number differs from the
committed results by more than \(10^{-5}\), or any of the 66 saved layouts differs
by a single bit."

### D6.4 (minor) t-SNE's input kernel works on squared cosine distances, which only one table note says

**Location:** Table "Projection Parameters" (DOCS.tex l.686 to 690, "cosine"); the
note of the robustness table (l.1972) is the only place it is stated.

**Evidence:** scikit-learn 1.6.1 `sklearn/manifold/_t_sne.py`: l.957 to 958
(`if self.metric != "euclidean": distances **= 2`, exact method) and l.1014
(`distances_nn.data **= 2`, Barnes-Hut, after the k-NN distances in the chosen
metric). With `metric="cosine"` the Gaussian of the input space is applied to
\((1-\cos)^2\). On unit vectors, the Euclidean variant uses \(\|x-y\|^2 = 2(1-\cos)\),
so the two variants are rank-equivalent but have different kernel shapes. That
matters for reading the "Euclidean" robustness variant, which the paper presents as
a change of metric only.

**Fix:** in the t-SNE row of the parameter table: "cosine (scikit-learn squares the
cosine distance before the Gaussian kernel; with the Euclidean metric the kernel
sees \(2(1-\cos)\))".

### D6.5 (minor) The README still says "no comparison uses K > 108" (round-5 fix A5.7 incomplete)

**Location:** `README.md` l.186 (caption of `curves_rnx_bnx.png`).

**Problem:** A5.7 replaced this in DOCS.tex (l.1445 to 1449: "No comparison ... is
made at a single \(K\) above ... 108; AUC ... covers every \(K\) ... 10 % of its
weight"). The README caption still has the old, false wording: C3 uses AUC_lnK over
\(K = 1\) to 430. `scripts/r_nx_tail.py` gives the weight above N/2 as 0.103 (I
ran it). The caption also sits between the curves figure and the Gemma figure's
own caption, so the Gemma caption ends up under the wrong image.

**Fix:** "... no comparison is made at a single \(K\) above \(\lfloor N/4 \rfloor = 108\);
the area under \(R_{NX}\) (used in C3) covers every \(K\), with 10\,% of its weight
above \(N/2\)". Move the Gemma caption directly under `projections_gemma.png`.

### D6.6 (minor) A robustness statement is extended to the confirmatory sample, where robustness was not run

**Location:** DOCS.tex l.2175 to 2177 (Discussion: "With perplexity 30, t-SNE is
extrusive in three dimensions in every model, seed and variant tested"); README
finding 2.

**Problem:** The robustness variants (centred, Euclidean, exact) and the PCA-NC
ablation exist only for the exploratory sample. CI runs `--robustness` and
`--ablation` only on `data/dataset.json`, and there is no
`robustness_cd8ff9c81179.json`. On Brown, the claim rests on seeds alone. The
discussion is meant to be sample-bound (round 5, C2).

**Fix:** "... in every model and seed of both samples, and in every preprocessing
variant tested (exploratory sample only)". Add to the limitations: "The robustness
analysis and the PCA-NC ablation were not run on the confirmatory sample."

### D6.7 (minor) The jackknife standard error belongs to a related statistic, not to the full-sample one

**Location:** DOCS.tex l.738 to 752 (decision rule), intervals tables;
`ensy/experiment.py` `paired_interval`, `run_resampling`; `docs/update_results.py`
`table_intervals`.

**Problem:** McIntosh (2016, Sec. 2, arXiv:1606.00497) defines
\(SE_{d\text{-jack}} = \{\frac{n-d}{d\binom{n}{d}}\sum_z(\hat\theta_{(z)}-\hat\theta_{(\cdot)})^2\}^{1/2}\),
with \(\hat\theta_{(z)}\) the same estimator recomputed with \(d\) observations
deleted. The code's factor is right: with 50 random subsets, `sd * sqrt(n/(N-n))`
is the Monte Carlo form of this, and \(d = 86 > \sqrt{432}\). But each replicate
here differs from the full-sample estimator in two ways: it is evaluated at
\(K = 8\) instead of 10, and the stochastic configurations are re-projected with a
new seed (`random_state = r`). The seed variance is therefore also multiplied by
\((N-d)/d \approx 4\). The paper already calls the intervals conservative (round 5,
A5.9). It should also say why, so that "95 %" is not read as a coverage claim.
There is a small inconsistency too: `table_intervals` uses the factor
\(\sqrt{0.8/0.2} = 2\), while `paired_interval` (the decision rule) uses
\(\sqrt{346/86} = 2.006\).

**Fix:** after "delete-\(d\) jackknife standard error" add: "(approximate: each
replicate is computed at the scaled \(K = 8\) and, for t-SNE and UMAP, with a new
seed, so the seed variability is inflated by the same factor; the intervals are
conservative and their nominal 95\,\% is not a coverage guarantee)". Use the same
factor in both code paths, preferably `sqrt(n/(N-n))`.

### D6.8 (minor) CI does not cover the step from result files to the paper

**Location:** `.github/workflows/experiment.yml`; README section 12 ("evaluates claims
C1 to C3, and fails if any number differs").

**Problem:** CI checks the result files. It does not check that the numbers in the
paper come from them: `docs/update_results.py` (tables and figures) and
`docs/check_claims.py` (prose numbers) are not run, and neither are the cited
scripts (`scripts/r_nx_tail.py`, `sign_and_outliers.py`,
`behaviour_scale_coverage.py`, `vocab_overlap.py`). The output of
`docs/confirmatory.py` is printed and compared with nothing. The `push` trigger
`paths` also leave out `docs/confirmatory.py`, `data/dataset_brown.json` and
`docs/update_results.py`, so a change to the confirmatory criteria or the Brown
sample would not trigger a run (all recent runs were `workflow_dispatch`). Other
loose pins: the runner image is the moving `ubuntu-24.04` label, actions are pinned
by tag rather than SHA, `pip install --upgrade pip` is unpinned, there is no
hash-locked requirements file, and the NLTK corpora (`nltk.download`) are not
versioned (a change there would be caught by the hash check, but not prevented).
Locally both checks pass: `update_results.py` regenerates DOCS.tex identically, and
`check_claims.py` reports 0 failures.

**Fix:** add a final CI step that runs `python docs/update_results.py && git diff
--exit-code docs/DOCS.tex` and `python docs/check_claims.py`; add the three paths to
`on.push.paths`. In the reproducibility appendix, list which numbers come from
`scripts/` and are checked by neither CI nor `check_claims.py`.

### D6.9 (minor) Provenance of the dataset files

**Location:** `data/dataset_brown.json`; commit `033d5b5`.

**Problem:** Result files record `commit_sha` and `working_tree_dirty`. The dataset
files record neither. The `rules` strings of `dataset_brown.json` ("Brown
occurrences", "BE, HV or DO") were corrected by hand after the build (commit
message of `033d5b5`), and the code that produces them was committed later
(`66bb30f`, 07:47 local, after `033d5b5` at 07:41). The hash does not cover
`rules`, so the edit cannot be detected, and it is disclosed only in a commit
message. No item changed, so this does not affect any result. It is still the kind
of thing an examiner checking the timeline would ask about.

**Fix:** record `commit_sha`/`working_tree_dirty` in `build()`. Add one sentence to
the PROTOCOL addendum (item 2): "Two metadata strings of `dataset_brown.json`
(rules, not items) were corrected by hand in `033d5b5`; items and hash are
unchanged."

### D6.10 (minor) Tests that need the network fail rather than skip; stale docstrings

**Location:** `tests/test_dataset.py`, `tests/test_models.py`; `ensy/experiment.py` l.1;
`ensy/dataset.py` l.1.

**Evidence:** `pytest -q -p no:playwright` here: 24 failed, 74 passed, 46 skipped.
All 24 failures are `OSError`/`ProxyError` to huggingface.co:
`test_single_token_criterion[*]` (6), `test_qwen_uses_word_initial_form`,
`test_safetensors_matrix_equals_get_input_embeddings[*]` (5),
`test_ranged_rows_equal_full_matrix[*]` (6), `test_input_matrix_is_tied[*]` (6).
The 46 skips are `tests/test_api.py`, which needs a running backend. In CI (run
51589326751, with network) the validation subset gave 98 passed. An examiner
without network or a Gemma token sees red failures. `experiment.py`'s docstring says
"4 models x 5 projection configurations", and since its first line is the argparse
description, `--help` prints that too. `dataset.py`'s first line names only the
Penn Treebank.

**Fix:** a `requires_hub` marker that skips when `huggingface.co` cannot be reached
(and the Gemma cases when there is no token); correct the two docstrings to "6
models x 5 configurations" and "from the Penn Treebank or the Brown corpus".

## 3. Checked and found correct

- `coranking.py` against an independent implementation (`/tmp/rd/check_coranking.py`,
  N = 120, K = 5, 10, 30, 70): M_T and M_C equal `sklearn.manifold.trustworthiness`
  (both directions) and the Venna and Kaski sums exactly; Q_NX, U_N, U_X, B_NX, LCMC,
  R_NX and B_TC differ from naive set/rank computations by at most 1e-17;
  `full_curves` equals `metrics_from_q`; mean of `local_b_nx` equals B_NX; AUC_lnK
  recomputed. Ties: a duplicated point gets distinct ranks 1 and 1, and every row
  stays a permutation of 1..N-1.
- `LT_K` = {k > l} = mild intrusions = U_N, `UT_K` = U_X, B_NX = U_X - U_N, positive
  for intrusive: Lee and Verleysen 2009, Eqs. (5), (6), (22), (23), p. 1434 (NotebookLM,
  notebook d811b20c).
- Identity \(R_{NX}(N-2) = 1-(N-1)m/(N(N-2))\) (DOCS.tex l.1433), derived
  independently; `scripts/r_nx_tail.py` output matches l.1424 to 1449 (null SD 0.0021
  to 0.0034, PCA 0.385 at K = 416 and 0.670 at K = 415, weights 0.103 and 0.011).
  Coordinator: the sample has N = 432, not 438, so K = 400 is 400/431 = 93 % of the
  other words.
- `confirmatory.py` against PROTOCOL.md section 3: groups, seed min/max, canonical seed
  for C3, K_g = 108 (index Kg-1 is K = 108), outcome thresholds; only the addendum was
  appended since `22150c9` (0 removed lines), and the script is unchanged since then.
  Outputs: PTB C1 34/36, C2 22/36, C3 6/6; Brown C1 28/36, C2 30/36, C3 6/6; cells
  decided by < 0.01: 4 (PTB) and 8 (Brown); the canonical value lies inside the five-seed
  range in every configuration (3-D and 2-D).
- Resampling and fixed-layout comparisons: same subset for both models, K_sub = 8, seed
  = repetition index, no Isomap repetition skipped, no Isomap point removed in either
  sample; Z_RULE = 2.935; `_ordered` implements the rule as described at l.738 to 752.
- Dataset: PTB and Brown rules as described at l.585 to 655; the two samples share 0
  words; 216 + 216; balancing ties alphabetical.
- Quality measures: SNS alpha* (derived form), rho_D on chord distances, uniform-weight
  local radius, purity, A_sep, k-occurrence hubness, matching their docstrings and the paper.
- Outlier figures (6.6, 6.5, 5.6, 16.7; at most 2.1 elsewhere) recomputed from
  `main_layouts_37ad3d560734.npz`.
- CI run 51589326751: both hashes rebuilt identical; 8 result files compared at 1e-5 (max
  7.45e-9); 66 layouts identical; C1 to C3 recomputed on Brown as committed; processors
  AMD EPYC 7763, Xeon 6975P-C, Xeon Platinum 8370C and 8573C.
- `ensy.compare` walks every number and structure except `environment` and `created_utc`;
  `update_results.py` regenerates DOCS.tex unchanged; `check_claims.py` 0 failures.
