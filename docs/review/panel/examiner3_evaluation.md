# Examiner 3: evaluation of the candidate's answers (E3-Q1 to E3-Q12)

Material: `/home/claude/review/panel/candidate_answers.md` (section "Examiner 3" and summary table). Repository at `c5b40dc` (branch `dev`), two commits after the one read in the examination; nothing was changed.

## Checks I made before giving the grades

1. **New claim of the candidate in E3-Q3** (the layouts of the figures workflow, generated with the current code and fixed threads, reproduce the 20 canonical configurations). I recomputed M_T(10) and B_NX(10) from `layouts-f49da0f/layouts_*.npz` with `ensy.coranking.evaluate` on the L2-normalised embeddings and compared with `results/main_c2416895b599.json`: **maximum difference 0 in the 20 configurations**. The claim holds. The candidate's script `t0.py` exists in `/tmp/cand/`, but the output `t0.out` is not there; the check above is mine.
2. **Number corrected by the candidate in E3-Q4.** In my question I used 0.0365, which is the maximum over K. The candidate used K = 10: Qwen UMAP on AVX-512 gives B_NX(10) = 0.0087, outside the range of the five seeds [0.0196, 0.0315]. I checked it in both JSON files. Their number is the more appropriate one (K = 10 is the paper's reference value). At K = 5 the AVX-512 value also falls outside the range (0.0005 against [0.0123, 0.037]).
3. **Gemma 2 on the workstation.** `docs/AUDIT.md` l. 214 to 219 now records the five Gemma configurations reproduced (max. 8.4·10⁻⁸) and the defect fixed in reading the token. This closes the gap "Gemma 2 was not repeated" of the paper, which the text does not yet reflect.

## Evaluation per question

Scale: 10 = an answer I would accept without a rejoinder; 5 = acknowledges the problem, but brings nothing beyond what I already said; below 5 = evasive or incorrect.

| Question | Candidate's classification | Fair? | Grade |
|---|---|---|---|
| E3-Q1 Novelty relative to the state of the art | Conceded | Yes | 7 |
| E3-Q2 Evaluation of the tool; 3D | Conceded | Yes | 6 |
| E3-Q3 "Reproducible" | Partial | Yes | 8 |
| E3-Q4 H1 and H2 against the variance | Partial | Yes | 8 |
| E3-Q5 UMAP on AVX-512; threads | Conceded | Yes | 5 |
| E3-Q6 Independent validation | Partial | Yes | 8 |
| E3-Q7 Frontend tests | Conceded | Yes | 6 |
| E3-Q8 "Faithful rendering"; 2D | Partial | Yes, with a reservation | 7 |
| E3-Q9 Performance and scale | Conceded | Yes | 5 |
| E3-Q10 Gamepad | Conceded | Yes | 7 |
| E3-Q11 Probing colours | Conceded | Yes | 7 |
| E3-Q12 Scope, version, name | Partial | Yes | 7 |

Mean of the grades: 6.75.

### E3-Q1 (grade 7, conceded: fair)
Good answer: it acknowledges Martins et al. (2014) and narrows the novelty to four concrete and verifiable points. What is missing is support for the first of them. "The exact decomposition B_NX,i used as a visual layer" is presented as unprecedented without any declared search.

**Rejoinder.** "You say that the per-point decomposition of B_NX is your contribution. Did you search whether it already exists? Per-point quality measures derived from co-ranking are a natural idea. If you did not do the search, the correct sentence is 'we did not find it in the sources consulted', with the sources listed, and not 'it is new'."

### E3-Q2 (grade 6, conceded: fair)
The answer is honest and uses the nested model well. But "if there is time, I will do a small evaluation" is not a commitment: contribution 3 and the title still promise an interactive instrument.

**Rejoinder.** "Choose now. Either the title and contribution 3 stop selling interactivity as a result, or the study is done before deposit. Not both at once. And the 'if there is time' goes out of the final version."

### E3-Q3 (grade 8, partial: fair)
This is the best answer of the block. It brings new and correct evidence (checked above: 20 of 20, zero difference), separates what it claims (repeatability and reproducibility with the same artefacts) from what it does not claim (replicability) and accepts all the factual items. I do not give more because the decisive evidence is in a CI artefact with 90-day retention, outside the repository.

**Rejoinder.** "The proof that the published numbers are those of the current pipeline is in an artefact that expires. The JSON files regenerated at the current commit, with `projection_threads` and `kernel_env`, are a condition, not a suggestion. And the paper still says that Gemma was not repeated, which your own AUDIT already contradicts."

### E3-Q4 (grade 8, partial: fair)
The answer is precise, separates what holds from what does not and corrects a number of mine with the right K. Two remarks. First, "in BERT, by a little more than one deviation" is not robustness with n = 5 seeds. Second, the answer does not treat the platform point in H1: in the SkylakeX run, the order of the density correlation in Gemma inverts and the r_dens of GPT-2 t-SNE p5 goes from 0.28 to 0.52.

**Rejoinder.** "With five seeds, one standard deviation separates nothing. Use the range or an interval, and write 'undetermined' when the ranges overlap. And say in the text that the density and DB measures are much more sensitive to the platform than the co-ranking ones; that is a result, not a detail."

### E3-Q5 (grade 5, conceded: fair)
The answer repeats the strategy I proposed, without any step carried out. The candidate had at hand a machine with AVX-512 (they declare this in the header), the canonical UMAP layouts and the embeddings. Comparing the PyNNDescent k-NN graph between this machine and the canonical layout was feasible during the preparation itself. The part about the threads is correct, but it also came from the question.

**Rejoinder.** "You had a machine with AVX-512 and the canonical data in this very session. One hour of bisection would have told whether the problem is in the graph or in the SGD. Why did you not do it? Until you do, UMAP has to be treated as reproducible only in distribution, and the main value is the mean and range, not seed 42."

### E3-Q6 (grade 8, partial: fair)
The answer accepts the wording correction and brings a new datum (zero distance ties in the 20 layouts), which closes the question of ties for the paper's results. What is missing is the versioned test against third-party code, which was not written.

**Rejoinder.** None needed. The condition is the wording, plus a versioned test against the R package `coRanking` or against an independent pair-by-pair loop.

### E3-Q7 (grade 6, conceded: fair)
Complete diagnosis and adequate plan, but nothing carried out: not even a Vitest test for `probeSets`, which would take minutes.

**Rejoinder.** "The logic that decides which word appears in red in your Fig. 3 was never tested. That is the kind of function one tests before printing the figure, not afterwards."

### E3-Q8 (grade 7, partial: fair, with a reservation)
The 2D numbers (M_T drops in the 20 configurations; the sign of the t-SNE p30 B_NX holds) are good work. The reservation comes from the linked answer (E1-Q8): "the fidelity measured in 3D is an upper bound for 2D" generalises an observation in 20 cases as if it were a property. It is not a theorem. A 2D t-SNE optimised separately can, in principle, preserve neighbourhoods better than a 3D one from another run.

**Rejoinder.** "Write 'in all 20 configurations measured, the 2D trustworthiness was lower', and not 'upper bound'."

### E3-Q9 (grade 5, conceded: fair)
The concession is correct and nothing was measured. I acknowledge that the GPU was not accessible in this session; even so, the minimum way out (removing from the paper what is not measured) could have been accepted already in the answer.

**Rejoinder.** "If the FPS with a GPU is not measured before the defence, the caption of Fig. 1 stops mentioning 'live profiling' as a feature, and the '0.25 s per projection' goes out or gets a benchmark. One does not publish a performance number without a measurement."

### E3-Q10 (grade 7, conceded: fair)
Correct and honest answer: the gamepad is a presentation feature and leaves the paper, or stays marked as not verified.

### E3-Q11 (grade 7, conceded: fair)
The proposed correction is right (Okabe and Ito pair plus redundant encoding). A cheap correction, not blocking.

### E3-Q12 (grade 7, partial: fair)
It justifies each exclusion by method and accepts moving the theoretical note and the gamepad. Coherent.

## Remark on the classifications

The candidate's classifications are fair in all twelve questions: they did not inflate any to "defended". If there is a bias, it is in the conservative direction (E3-Q3 and E3-Q6 could be read as almost defended, given the new evidence). The pattern of the block is clear: the candidate diagnoses very well and carries out little. Where there was something verifiable with the session's resources (E3-Q3, E3-Q4, E3-Q6, E3-Q8), they verified it and the grades go up. Where it required building something (bisection, frontend tests, benchmark), it stayed as a promise.

## Final opinion

**Approved with reservations.**

**Final grade of the work (Examiner 3's perspective): 7.5.**

**Justification.** The scientific core is solid. The co-ranking is correct (recomputed independently in the examination) and the published numbers are those the current pipeline produces on a CPU without AVX-512 (checked in this stage, 20 of 20). The reproducibility investigation is above what is expected of a TCC (undergraduate thesis). The posture at the defence was exemplary in honesty: no disguised concession and two number corrections in favour of precision. What prevents a higher grade: (i) the "interactive instrument" contribution has no evaluation at all and does not position itself relative to the state of the art; (ii) the text claims more about reproducibility, parameters and validation than the artefacts support; (iii) parts of H1 and H2 depend on differences smaller than the variance measured by the author themself. The three problems are solved by rewording and by runs that the pipeline already knows how to do, which is why they are reservations and not a failure.

### Mandatory conditions for correction (before deposit)

1. **Canonical results regenerated at the current commit**, on a runner without AVX-512, with `projection_threads` and `kernel_env` in the `environment`, and table footers updated. Update the Limitations with the reproduction of Gemma on the workstation.
2. **Reproducibility claims consistent with the data.** Replace "bit for bit" and "exactly" by the real precision (t-SNE and UMAP identical without AVX-512; Isomap to about 2·10⁻⁶) and correct l. 996. Write out all the effective parameters of UMAP and Isomap in `PARAMS` and in Table III. Correct "comparable to the seed-to-seed spread" with the numbers (the Qwen UMAP B_NX(10) on AVX-512 outside the range of the five seeds).
3. **CI that fails.** `--strict` in the comparison step for PCA, PCA-NC and Isomap, and for t-SNE and UMAP on a runner without AVX-512; `test_quality.py`, `test_projector.py` and `test_projection_threads.py` in the suite. Without this, the sentence "a continuous-integration run that [...] reproduces the results" cannot stay in the paper.
4. **H1 and H2 rewritten with the mean and range of the five seeds**, marking as undetermined the comparisons whose ranges overlap. DB, SNS and r_dens added to the sensitivity table, with a sentence on the sensitivity of these measures to the platform.
5. **Contribution 3 and title consistent with the absence of evaluation.** Subsection "Related tools" (Martins et al. 2014, ZADU, TF Projector, r3) with the novelty delimited; "the interface was not evaluated with users" in the Limitations; justification of 3D citing Sedlmair et al. (2013) as a limitation.
6. **"Validated against an independent library" restricted to M_T and M_C** in the abstract, in contribution 1 and in the Conclusion.
7. **Section "Faithful rendering" renamed**, saying that the fidelity is of the 3D placement and not of the image, plus the supplementary 2D table without the expression "upper bound".
8. **No performance number without a measurement.** Either FPS with a GPU (median and 5th percentile, hardware and browser), or remove "live profiling" as a feature and the "0.25 s"; declare the 3,000-point limit and the O(N²) cost.
9. **Gamepad appendix** moved to the README or marked "not verified on hardware", without the claim about Chromium's behaviour.

### Recommended (do not block approval)

Stage-by-stage bisection of UMAP; Vitest tests for `probeSets` and `heatStep` and an API contract test against the JSON files; coverage in pytest; versioned test of co-ranking against an external package; colour-blind-safe pair of probing colours; Hilbert theoretical note to an appendix; version and name aligned (`package.json`, tests); a small usability study (5 to 8 participants, defined tasks, SUS), if the title keeps "interactive instrument".
