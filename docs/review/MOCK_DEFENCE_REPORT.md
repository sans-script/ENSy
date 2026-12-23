# Report of the mock TCC (undergraduate thesis) defence (ENSy)

> **Status.** This report concerns version 2.2.0 and an earlier model set
> (decoders and encoders, N = 438). The decisions taken on it are in
> [`ROUND3_CONSENSUS.md`](ROUND3_CONSENSUS.md); the review of the current
> version (six tied causal Transformers, N = 432) is in
> [`ROUND4_SIX_MODELS.md`](ROUND4_SIX_MODELS.md).

Simulated oral examination carried out on 22 and 23 December 2026 on the paper
`docs/DOCS.tex` (version 2.2.0, commit c9be343) and the repository at the same
revision. Three examiners with distinct profiles prepared the examination
independently, an agent playing the candidate answered based only on the
repository (with permission to run checks), and each examiner evaluated
the answers to their own questions. All were required to cite public
sources they had opened and not to invent results. The raw material is in
[`panel/`](panel/) and the shared context in [`CONTEXT.md`](CONTEXT.md).

## 1. Composition

| Examiner | Profile | Files |
|---|---|---|
| E1 | Machine learning; dimensionality reduction and evaluation of projections | `panel/examiner1_questions.md`, `panel/examiner1_evaluation.md` |
| E2 | NLP and computational linguistics; embeddings and tokenisation | `panel/examiner2_questions.md`, `panel/examiner2_evaluation.md` |
| E3 | Software engineering, scientific computing, reproducibility and HCI | `panel/examiner3_questions.md`, `panel/examiner3_evaluation.md` |
| Candidate | Answers to 36 questions | `panel/candidate_answers.md` |

## 2. Outcome

| Examiner | Mean of the answers | Final grade of the work | Verdict |
|---|---|---|---|
| E1 | 8.2 | 8.0 | Approved with reservations (9 conditions) |
| E2 | 6.6 | 7.5 | Approved with reservations (7 conditions) |
| E3 | 6.75 | 7.5 | Approved with reservations (9 conditions) |
| **Panel** | | **7.7** | **Approved with reservations** |

Classification of the 36 answers by the candidate themself: 2 defended, 19
partial, 15 conceded. The three examiners considered the
classifications fair (E1 found one of them generous). The examiners'
synthesis was the same: implementation and reproducibility above what is
expected for a TCC; several conclusions of the Abstract and the Discussion did not
withstand the candidate's own analyses. These are errors of inference from
correct data, not of method.

## 3. Strongest points of the examination

1. **Hubness and anisotropy as an alternative explanation** for the difference
   in fidelity between models (E1, E2). In BERT, one word is among the
   10 neighbours of 178 of the 438 words.
2. **"Every projection inflates the separation" was an artefact of the Silhouette**
   (E1, E2): the Silhouette in ℝ^d (cosine) and in 3D (Euclidean) are not
   comparable; the purity of the 10 neighbours was already 0.77 to 0.84 in the original
   space.
3. **One seed and no resampling of the words** (E1, E3): several
   orderings were within the variation between seeds.
4. **Barnes-Hut against small values of B_NX** (E1) and initialisation
   as a confounder of H3 (E1, citing Kobak and Linderman).
5. **CI that never failed** and reproducibility claims that were too
   strong (E3).
6. **Tool without user evaluation, without related work and
   with performance measured only under software rendering** (E3).
7. **Partition by majority class in the WSJ, frequency not matched across
   categories and embeddings shared with the output** (E2).

During the examination, the candidate rightly corrected two examiners: the
scikit-learn "auto" learning rate is already equivalent to that of Kobak and Berens
(E1-Q3), and precision and recall coincide with Q_NX for neighbourhoods of the
same size (E1-Q9). E2 detected that one of the candidate's scripts had a wrong
label ("frozen projections", but it reprojected), which invalidated one
answer.

## 4. Mandatory conditions and what was done

The conditions of the three evaluations were grouped. Status in version 2.3.0
of the paper (branch `dev`, later `production`).

| # | Condition (examiners) | Status | Where |
|---|---|---|---|
| 1 | Rewrite Abstract, Discussion and Conclusion according to the analyses (E1, E2) | Done | DOCS.tex, Abstract, Sections V to VII; `docs/check_claims.py` checks every number |
| 2 | Full R_NX(K) curve, AUC in log K and null baselines (E1) | Done | Fig. of R_NX and B_NX; Tables of baselines and main table |
| 3 | Mean and dispersion over seeds in every ordinal claim (E1, E3) | Done | decision rule (Section III-E); extended sensitivity table (Q_NX, AUC, h_10, DB, SNS, r_D, ρ_dens) |
| 4 | Replace the comparison of Silhouettes with k-NN purity; reformulate H2 (E1, E2) | Done | h_10 and A_sep in both spaces; H2 reread and marked as exploratory |
| 5 | t-SNE with the exact method and final KL; remove the "slight intrusion" with p=5 (E1) | Done | "exact" variant in the robustness table; the sign with p=5 is declared not robust |
| 6 | H1 as a premise; separate the pre-specified from the exploratory (E1) | Done | Introduction and Section III-E |
| 7 | Stability of B_NX under noise; B_NX vs B_TC (E1) | Done | σ_ε column in the main table (max. 0.0013) |
| 8 | Declare all default parameters and rewrite H3 with both perplexities (E1, E3) | Done | `ensy/projection.py` and Table of parameters; H3 through r_D, ρ_D and R_NX |
| 9 | Fix figures: Qwen/Gemma reference, captions anchored in numbers (E1, E3) | Done | orthographic figures with all points; caption of Fig. 1; reference removed |
| 10 | Operational definition of "knowledge" or change of title (E2) | Done (definition) | Introduction: distributional lexical knowledge |
| 11 | Ablation of the centred reference in two labelled variants (E2) | Done | robustness table: "centred reference, same layout" and "centred, reprojected" |
| 12 | Partition renamed, frequency control, frequency limitation (E2) | Done (partial) | Sections III-C and V-B: purity across frequency terciles 0.64 to 0.74; the analysis with `category_share ≥ 0.9` was not included |
| 13 | Weight tying verified per model; BERT input; vocabulary column (E2) | Done | Table of models ("Matrix rows", "Tied" from each `config.json`) |
| 14 | Hilbert section without an unverified claim (E2) | Done | sentence about phases removed; effect of cos² measured (≥ 97% of neighbours identical) |
| 15 | Word subsampling for all algorithms, with the correct name (E2) | Done | table comparing the models (200 paired subsamples of 80%) |
| 16 | Regenerate the JSON files at the current commit, on a runner without AVX-512, recording threads and kernels (E3) | Done | CI run 51245184233 (AMD EPYC 7763), identical to the previous numbers in all the old measures |
| 17 | Reproducibility claims faithful to the data (E3) | Done | Limitations rewritten; "bit for bit" restricted to processors without AVX-512 |
| 18 | CI that fails (`--strict`, missing tests) (E3) | Done | `experiment.yml`: refuses AVX-512, `pipefail`, `--strict --tol 1e-5`, compares sensitivity and robustness, runs the whole suite |
| 19 | Related work; delimit contribution 3; declare the absence of user evaluation (E3) | Done | new subsection "Related tools"; Limitations |
| 20 | "Validated against an independent library" restricted to M_T and M_C (E3) | Done | Contributions and Section III-F |
| 21 | Rename "Faithful rendering"; supplementary 2D table (E3) | Done (partial) | section renamed and the perspective explained; the 2D table was not included |
| 22 | Measure FPS with a GPU or remove performance claims; declare the 3,000-point limit (E3) | Done (removal) | Section IV-D and Limitations; no measurement with a GPU |
| 23 | Gamepad appendix marked as not verified on hardware (E3) | Done | Appendix C |

## 5. What remains pending

| Item | Why | Who |
|---|---|---|
| User evaluation of the tool | out of scope for this stage; declared as a limitation and as future work | author |
| FPS with a GPU | the workstation has no usable GPU; no performance claim with a GPU is made | author |
| Physical DualShock 4 over USB and Bluetooth | requires the controller; script in `docs/TEST_PLAN.md` (GP-1 to GP-13) | author |
| Cause of the UMAP difference on AVX-512 | bisection not concluded; CI refuses those machines | open |
| Robustness with 5 seeds per variant | CI cost; declared | open |
| Repeat with base Qwen, external corpus frequency, lemmatisation | non-binding recommendations | future |

## 6. Reading of the outcome

The examination panel would approve with reservations. What supports the approval is the
validated implementation, the frozen protocol and the reproducibility
investigated down to its cause. What required correction was the reading of the
results, and that reading changed: the paper now claims only what passes the
decision rule and survives the robustness variants. The four findings
that remained (quality depends on the scale K; the sign of t-SNE with
perplexity 30; the local coherence of the categories already present in the original
space; the relation between hubs and fidelity) were checked by
`docs/check_claims.py` against the canonical results.
