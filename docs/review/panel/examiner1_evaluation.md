# Examiner 1: evaluation of the candidate's answers (second stage)

I read `candidate_answers.md` (E1-Q1 to E1-Q12, plus the summary table and the priorities at l. 467 to 506). I did not read the reviewers' reports. I spot-checked the candidate's outputs in `/tmp/cand/`: `t1.out` (AUC, R_NX, purity, sign of B_NX), `t4.out` (centred reference and common initialisation) and `t7.out` (noise). I also checked the docstring of the installed `sklearn/manifold/_t_sne.py` (1.6.1, l. 609 to 613 and l. 876). The numbers cited by the candidate match those outputs. Nothing in `/home/claude/ensy` was changed.

Grades from 0 to 10. "Fair classification?" assesses the label the candidate themself gave (defended/partial/conceded).

---

## Evaluation per question

### E1-Q1. Hubness and the order between models
**Grade: 8.5. Classification "Conceded": fair.**

The candidate confirmed my numbers and went further: they ran the ablation with a centred reference. The result is strong, because BERT leaves last place (UMAP 0.895 → 0.922; t-SNE p30 0.876 → 0.915) and the skewness of the k-occurrence drops from 6.85 to 1.58. The proposed rewrite ("nominal dimension does not explain it; anisotropy and hubness are a candidate explanation") is the correct one.

**Rejoinder.** "Be careful with the interpretation. The projections were computed in the uncentred space and evaluated against the centred reference. This shows that t-SNE and UMAP reproduce the neighbourhoods without the mean direction better than the original neighbourhoods. That is, part of BERT's 'unfaithfulness' is the impossibility of reproducing hubs in 3D, and not a defect of the projection. Say it in those words. And note that, in your own `t4.out`, the UMAP B_NX on GPT-2 changes sign with the centred reference (+0.012 → −0.003): one more reason not to treat the sign of B_NX as a stable property."

### E1-Q2. Single seed, no test, no resampling
**Grade: 8.0. Classification "Partial": fair.**

The answer separates well what holds up (the p5 versus p30 contrast, whose ranges do not touch, and GPT-2 versus BERT over 10 subsamples) from what does not ("UMAP has the highest M_T in every model", the sign of the UMAP B_NX on GPT-2 and Gemma). The resampling of words was done, which I did not expect. The correction is still a promise: the main matrix still has one seed.

**Rejoinder.** "You propose a paired Wilcoxon over seeds. With five seeds, the smallest possible two-sided p-value of the exact Wilcoxon test is 2/32 = 0.0625, never below 0.05. The test is useless with n = 5. Either increase the number of seeds (the cost at N = 438 is negligible; 20 to 30 seeds solve it), or keep only intervals and say so explicitly. And the abstract's sentence 'well beyond the seed-to-seed variation' can only stay if the contrast is that of p5 versus p30, which is what you now restrict it to; that is correct."

### E1-Q3. Barnes-Hut and learning rate
**Grade: 8.5. Classification "Partial": fair.**

On the learning rate, **the candidate is right and I withdraw the objection.** The installed scikit-learn documentation says that its rate is four times that of the other implementations ("our learning_rate=200 corresponds to learning_rate=800"). Thus, 50 in scikit-learn is equivalent to 200 in the units of Kobak & Berens, exactly the default they keep for small datasets. It was a good answer, anchored in the code.

On Barnes-Hut, my objection was confirmed. With the exact gradient, B_NX(10) with p = 5 goes to 0.000 in Qwen and to +0.001 in BERT, and the final KL is always smaller (Qwen p5: 0.437 against 0.734). GPT-2 p30 with BH stopped at 799 iterations. The sign contrast p5/p30 survives, but the "slight intrusion in three models" with p = 5 does not.

**Rejoinder.** "If the exact method converges better (smaller KL) and costs nothing at N = 438, why does it not become the canonical configuration, instead of a robustness table? Today the paper reports as its main result the version with the larger optimisation error. And the sentence about the ejected word must go, if it is not diagnosed."

### E1-Q4. H3 and the initialisation
**Grade: 8.0. Classification "Partial": fair.**

The Kobak & Linderman control was done (PCA and random initialisation for both methods). With it, the UMAP SNS remains larger than that of t-SNE p30 in all four models, and ρ_D holds as before. The answer also acknowledges the two text problems: the undeclared UMAP initialisation and the criterion "at both perplexities" not being applied. The comparison with p = 5 was made and changes the picture, which is honest.

**Rejoinder.** "The UMAP runs of this analysis were on a machine with AVX-512, one seed per condition. For the text, I need the mean and SD of SNS over the seeds; today SNS is not even in the sensitivity table. The conclusion on H3 must say which of the two perplexities and which measure: 'UMAP preserves the order of large distances better than t-SNE p30 in three models; no advantage in proportions'."

### E1-Q5. Range of K, R_NX, AUC and baseline
**Grade: 9.0. Classification "Conceded": fair.**

This is the best answer. The candidate computed the baseline (M_T ≈ 0.50; Q_NX ≈ K/(N−1)) and the full R_NX curve, and reported against themself that the order inverts. By the AUC in log K, t-SNE p30 has the largest AUC in all four models (0.448 to 0.507) and UMAP sits below both t-SNEs (0.360 to 0.381). They also confirmed that the sign of the t-SNE p30 B_NX turns positive from K ≈ 34 to 39 on in three models.

**Rejoinder (short, not for insufficiency).** "Remind the reader that AUC_lnK weights small K with weight 1/K. UMAP loses there because of `min_dist`, which undoes the order of the nearest neighbours, but, for example, it has a larger R_NX(50) than t-SNE p30 on GPT-2 (0.437 against 0.418). Report the curve, not just the scalar, and correct the abstract, which today suggests UMAP as the most faithful."

### E1-Q6. Falsifiability of H1 and post-hoc p = 30
**Grade: 7.0. Classification "Conceded": fair.**

The concession is honest, and the citation of the plan (p = 5 "adopted because of the small sample size") shows that they went to check. But the proposed correction has a problem of method.

**Rejoinder.** "You propose to rewrite H1 as a specific ordinal hypothesis, now. A hypothesis written after seeing the results is not tested by those results. The only sound way out is to present H1 as a premise (or descriptive result) and, if you want an ordinal hypothesis, declare it as a hypothesis for future work or test it on a new set of words. The same applies to H3: the reformulation 'under default initialisations' is a legitimate qualification; a new hypothesis is not."

### E1-Q7. Non-comparable Silhouettes
**Grade: 9.0. Classification "Conceded": fair.**

The answer replaces the Silhouette with 10-NN purity, which is the measure coherent with the rest of the work, and the result changes the narrative. The categories are already locally separated in the original (purity 0.77 to 0.84 against 0.33 by chance), PCA reduces the purity in two models and UMAP increases it. The omitted 2D Silhouette goes to the supplement. It is exactly the right correction. No rejoinder.

### E1-Q8. Why 3D
**Grade: 8.0. Classification "Partial": fair.**

3D was accepted as an unvalidated choice of instrument, and the candidate brought numbers in genuine 2D: M_T drops in all 20 configurations, and the t-SNE p30 B_NX remains negative in all four models.

**Rejoinder.** "'Upper bound for 2D' holds for the best 2D projection of the same algorithm, not for the image on the screen. Say the two things separately, as you yourself began to say: the 3D layout is measured; the 2D view on the screen is a second, perspective projection, not measured."

### E1-Q9. B_NX against B_TC
**Grade: 8.5. Classification "Partial": fair (I would accept "defended" on the technical part).**

**The candidate rightly corrects me on two points.**
1. The raw counts of hard intrusions and extrusions are equal by construction, because each row has K neighbours in both spaces. This is in the paper itself (l. 517 and 518), and I should not have suggested reporting them.
2. With neighbourhoods of the same size K, precision and recall coincide (both equal Q_NX). To separate them one needs different radii or the smoothed versions of Venna et al.

The text correction ("negative B_NX", and "intrusive/extrusive" only when B_NX and B_TC agree) is the appropriate one.

**Rejoinder (short).** "Then what is still missing is the sentence at l. 259 to 262. If it is an intuition, and not an identity, it cannot support the reading of positive B_NX as 'intrusive' in the abstract. Use the conditional formulation you proposed."

### E1-Q10. Figures aligned by Procrustes
**Grade: 7.5. Classification "Partial": a little generous; it is almost a full concession.**

The candidate was right that the orthogonal alignment changes no measure and conceded all the rest: the axes without meaning outside PCA, the bias of the PCA initialisation, the Qwen/Gemma error and the captions without numbers. There was no defence of content.

**Rejoinder.** "If t-SNE starts from PCA and the figure is rotated to PCA, the visual similarity between the two panels is partly constructed. What is the alternative? I propose aligning everything to a neutral frame of reference (for example, the classical MDS projection of the original data) or showing each panel in its own system of principal axes. Decide and justify it in the caption."

### E1-Q11. Neighbourhood scales and UMAP grid
**Grade: 8.0. Classification "Partial": fair.**

The 3 × 3 grid was done and shows two relevant things. The conclusion on H3 about SNS holds over the whole grid. But "UMAP has the highest M_T" depends on n_neighbors = 15: with 5 neighbours, UMAP sits below t-SNE p30 in all four models. The admission that the justification of p = 5 is weak is honest.

**Rejoinder.** "That closes the circle: your sentence at l. 882 to 885 ('a statement about a hyperparameter as much as about the algorithm') holds for all methods, not only for t-SNE. Write it that way in the Conclusion."

### E1-Q12. Stability of the orderings
**Grade: 8.0. Classification "Defended": fair for M_T, incomplete for B_NX.**

The candidate tested with noise, with float32 against float64 and with ties, and explained why M_T is robust: the error is weighted by the distance to the K boundary.

**Rejoinder.** "Exactly for that reason the most fragile measure is not M_T, it is B_NX: it counts mild events without weighting, and a swap at the boundary is a full event. Your `t7.out` only reports ΔM_T. Repeat with B_NX(10) and Q_NX under the same noise. If the UMAP B_NX on GPT-2 changes sign, as it did with the centred reference, it goes into the Limitations."

---

## Summary table

| Question | Grade | Candidate's classification | Fair? |
|---|---|---|---|
| E1-Q1 | 8.5 | Conceded | Yes |
| E1-Q2 | 8.0 | Partial | Yes |
| E1-Q3 | 8.5 | Partial | Yes (I withdraw the objection on the learning rate) |
| E1-Q4 | 8.0 | Partial | Yes |
| E1-Q5 | 9.0 | Conceded | Yes |
| E1-Q6 | 7.0 | Conceded | Yes |
| E1-Q7 | 9.0 | Conceded | Yes |
| E1-Q8 | 8.0 | Partial | Yes |
| E1-Q9 | 8.5 | Partial | Yes (I would accept "defended" on the technical part) |
| E1-Q10 | 7.5 | Partial | Generous (it is almost a concession) |
| E1-Q11 | 8.0 | Partial | Yes |
| E1-Q12 | 8.0 | Defended | Yes for M_T; B_NX is missing |

Mean of the answers: 8.2.

On the posture: the candidate defended no indefensible claim, redid the analyses instead of arguing, reported results against their own thesis (the AUC in log K, the exact method with p = 5) and corrected me with good grounds on two points (units of the learning rate; equality of the hard counts and of precision/recall). That is the behaviour expected of a researcher.

---

## Final opinion

**Approved with reservations.**

**Final grade of the work: 8.0.**

**Justification.** The scientific engineering part is above the level expected for a TCC (undergraduate thesis): implementation of co-ranking validated against an independent library and synthetic cases, frozen protocol with a hash, reproducibility investigated down to the level of BLAS kernels, and all of this was confirmed by the checks redone at the defence (the recomputation of the 20 configurations matched to 9 decimal places).

What prevents a higher grade is that several conclusions of the abstract and of the Discussion, in the submitted version, **do not withstand the analyses the candidate themself did at the defence**:
- UMAP's superiority in fidelity is restricted to K ≈ 10, n_neighbors = 15 and one seed; by the AUC in log K it falls behind both t-SNEs;
- "BERT is the least faithful" depends on centring;
- the "inflation of separation" was an artefact of comparing Silhouettes;
- the "slight intrusion" with p = 5 is of the order of the Barnes-Hut error;
- H1 is not a testable hypothesis.

None of these is an implementation error; they are errors of inference from correct data. That is why the grade stays at 8 and not below: the correction is one of text and supplementary analyses, not of method.

**Mandatory conditions for correction (for the final version):**
1. **Abstract, Discussion and Conclusion rewritten** according to the analyses of the defence: UMAP's fidelity restricted to the neighbourhood K ≈ 10 and to the default parameters; "BERT the least faithful" and "independently of dimension" downgraded, with the centred-reference ablation and the hubness reported (E1-Q1, E1-Q5, E1-Q11).
2. **Full R_NX(K) curve, from K = 1 to N−2, on a log axis, with AUC_lnK and null baselines** (M_T ≈ 0.5; Q_NX = K/(N−1)) in the tables (E1-Q5).
3. **Variability in all ordinal sentences:** main matrix with several seeds (at least the five existing ones; I recommend 20 or more if there is an intention to test) and mean ± SD. Withdraw the proposal of a Wilcoxon test with n = 5 (E1-Q2).
4. **Replace the comparison of Silhouettes between spaces** with k-NN purity in both spaces, with the same metric on both sides. Reformulate H2 accordingly (E1-Q7).
5. **t-SNE:** report the exact method, preferably as canonical, or at least in a robustness table with final KL and iterations. Remove or qualify the "slight intrusion" with p = 5. Explain the unit convention of the learning rate. Remove the sentence about the ejected word if it is not diagnosed (E1-Q3).
6. **H1 presented as a descriptive premise**, without a post-hoc reformulation as a tested hypothesis. Explicit separation between what was pre-specified (p = 5, measures, K = 10) and what is exploratory (p = 30, ablations) (E1-Q6).
7. **B_NX:** "positive/negative" instead of "intrusive/extrusive" whenever B_TC does not agree. The sentence at l. 259 to 262 in conditional form. Stability of B_NX under noise in the reference, reported in the Limitations (E1-Q9, E1-Q12).
8. **Declare all defaults** (UMAP `init`; Isomap `eigen_solver` and `path_method`). Rewrite the conclusion on H3 with both perplexities and the common-initialisation condition (E1-Q4).
9. **Figures:** fix the Qwen/Gemma reference (l. 945 to 948). Label the triad of axes as the reference orientation. Anchor each visual claim of the captions in a number. Declare the scale percentile (E1-Q10).

**Non-mandatory recommendations:**
- Supplementary 2D table (E1-Q8).
- Repeat with the base Qwen 2.5, instead of the Instruct.
- UMAP grid as a sensitivity analysis with seeds.
