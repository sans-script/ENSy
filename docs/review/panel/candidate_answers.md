# Candidate's answers to the examination panel (mock TCC (undergraduate thesis) defence, ENSy)

Repository checked: `/home/claude/ensy`, branch `dev`, commit `c5b40dc` (two commits after the `c9be343` read by the examination panel; the only change of content is the reproduction of Gemma 2 on the workstation and the fix to reading the Hugging Face token in `ensy/models.py` l. 58 to 69). Because of this, the lines of `DOCS.tex` after l. 1009 are shifted one line up relative to those cited by the panel; I use the current lines here. Nothing in `/home/claude/ensy` was changed.

## Checks I ran to prepare the answers

All with `/home/claude/venv/bin/python`, my own scripts in `/tmp/cand/` (outside the repository), importing `ensy` without modifying it, on `/mnt/user-data/uploads/embeddings/*.npy` L2-normalised. The "canonical" layouts used are those of the figures workflow (`/mnt/user-data/uploads/embeddings/layouts-f49da0f/layouts_*.npz`, code later than the pinning of threads). The outputs are in `/tmp/cand/t*.out`.

| Script | What it does | Main result |
|---|---|---|
| `t0.py` | Recomputes M_T and B_NX(10) of the 20 layouts of the figures workflow and compares with `results/main_c2416895b599.json` | difference 0 (to 9 decimal places) in the 20 configurations, UMAP included |
| `t1.py` | Null baseline (3D Gaussian layout, 5 draws), hubness, Euclidean Silhouette in the original, 10-NN purity, R_NX(K) for K = 1 to 436 and AUC in log K, ties, sign of B_NX(K) for K = 1 to 50 | see answers E1-Q1, E1-Q5, E1-Q7, E2-Q1, E2-Q4, E3-Q6 |
| `t3.py` | t-SNE with Barnes-Hut θ = 0.5, θ = 0.2 and `method="exact"`, both perplexities, seed 42, final KL | see E1-Q3 |
| `t4.py` | (A) centred reference (X minus the mean, then L2) with the frozen projections; (B) H3 with the same initialisation for UMAP and t-SNE | see E1-Q1, E1-Q4, E2-Q3 |
| `t5.py` | Resampling of words: 10 balanced subsamples of 351 items (117 per category, without replacement), PCA, t-SNE p30 and UMAP | see E1-Q2, E2-Q8 |
| `t6.py`, `t7.py` | cos versus cos², 4-letter prefix, purity by frequency tercile, purity without neighbours of the same prefix, noise in the reference, float32 versus float64 | see E1-Q12, E2-Q5, E2-Q9, E2-Q10 |
| `t8.py` | The 20 configurations in genuine 2D (`n_components=2`) | see E1-Q8, E3-Q8 |
| `t9.py` | UMAP grid: n_neighbors ∈ {5, 15, 30} × min_dist ∈ {0.01, 0.1, 0.5} | see E1-Q11 |
| `pytest` | `tests/test_coranking.py` and `tests/test_quality.py` | 38 passed |

Caveat: this machine has AVX-512 and 2 cores. t-SNE and PCA match the canonical run; the new UMAP runs (t4, t5, t9) do not match the canonical run bit for bit (for example, Qwen UMAP M_T 0.903 here against 0.899 in the paper), which is the limitation already declared. That is why I use these runs only for qualitative conclusions, never to replace numbers of the paper. I could not open external pages in this session (Hugging Face is blocked by the proxy and web search reached its limit); where I needed an external source that I did not open, I write "not verified".

---

## Examiner 1 (dimensionality reduction and evaluation of projections)

### E1-Q1. GPT-2 most faithful and BERT least faithful: property of the model or hubness?

**Oral answer.** "You are right, and I did the check that was missing. I confirm the hubness: skewness of the k-occurrence with K = 10 of 6.85 in BERT ('disclosed' in 178 lists), 5.21 in Gemma, 1.58 in GPT-2 and 1.36 in Qwen. Then I repeated the matrix with the centred reference (I subtract the mean vector and renormalise). BERT's hubness drops to 1.58, and BERT stops being the least faithful: t-SNE p30 goes from 0.876 to 0.915 and UMAP from 0.895 to 0.922, above Qwen and Gemma. GPT-2 remains the highest. So the sentence 'BERT is the least faithful' describes the uncentred space, and the mean direction, which creates the hubs, is the most likely explanation. What survives is: fidelity differs between models and nominal dimension does not explain this difference. I will rewrite the sentence of the abstract and of the Discussion."

**Evidence.** `DOCS.tex` l. 70 to 72 and l. 906 to 913. `t1.out` (hubness). `t4.out`, part A: with the centred reference, M_T(10) t-SNE p30: Qwen 0.893, GPT-2 0.936, Gemma 0.908, BERT 0.915; UMAP: 0.907, 0.937, 0.927, 0.922; skewness of N_10: Qwen 2.65, GPT-2 1.60, Gemma 3.34, BERT 1.58.

**Classification.** Conceded.

**Proposed correction.** (1) Add to Table `tab:highdim` the skewness and the maximum N_k of the k-occurrence and the mean cosine between pairs. (2) New ablation "centred reference" next to PCA-NC, with M_T, B_NX and the order between models. (3) Replace l. 906 to 913 by: "Fidelity differs between models, and nominal dimension does not explain the difference. The order between models changes when the mean vector is removed from the reference (BERT moves from last to second), which points to the anisotropy and hubness of the original space as a candidate explanation." Same replacement in the abstract, l. 70 to 72.

---

### E1-Q2. One seed, no test, no variation over the sample

**Oral answer.** "I separate what holds up from what does not. The main finding holds up: the ranges of B_NX(10) over the five seeds at p = 5 and at p = 30 do not touch in any model; in Qwen, for example, p5 goes from +0.006 to +0.016 and p30 from −0.037 to −0.026. The GPT-2 versus BERT difference also holds up when I resample the words: in 10 balanced subsamples the smallest difference was 0.032 in t-SNE p30 and 0.027 in UMAP. 'UMAP has the highest trustworthiness in every model' does not hold up: in GPT-2, UMAP goes from 0.913 to 0.919 and t-SNE p30 from 0.912 to 0.920. And the sign of the UMAP B_NX in GPT-2 and Gemma is not determined, because the range crosses zero. I will rewrite these sentences with mean and deviation, and run the main matrix with the five seeds."

**Evidence.** `results/sensitivity_c2416895b599.json`, fields `min` and `max` of B_NX and M_T at K = 10 (read now): GPT-2 UMAP B_NX from −0.009 to +0.014; Gemma UMAP from −0.006 to +0.023; GPT-2 t-SNE p5 B_NX from +0.015 to +0.032 (seed 42 is the minimum). `t5.out`: t-SNE p30, GPT-2 0.907 ± 0.007 against BERT 0.862 ± 0.007, GPT-2 best in 10 of 10 and BERT worst in 9 of 10; UMAP, GPT-2 best in 7 of 10 (Gemma in 3), BERT worst in 10 of 10. `DOCS.tex` l. 66 to 68, l. 899 to 900, l. 991 to 993.

**Classification.** Partial.

**Proposed correction.** (1) Run the main matrix for the five seeds (`run_sensitivity` already exists, `ensy/experiment.py` l. 158 to 195; it suffices to extend the grid to all measures) and report mean ± SD and range. (2) Bootstrap of words for the comparisons between models. (3) Paired test (Wilcoxon) over seeds for pairs of configurations; with only four models, a Friedman test with a critical difference diagram would have little power, so I prefer intervals. (4) Rewrite l. 899 to 900 as "UMAP has the highest trustworthiness in three models; in GPT-2 it ties with t-SNE p30 within the variation between seeds". (5) The abstract's "by margins well beyond the seed-to-seed variation" is explicitly restricted to the p5 versus p30 contrast.

---

### E1-Q3. B_NX of 0.01 to 0.04 with Barnes-Hut: signal or error of the approximation? Learning rate

**Oral answer.** "On the learning rate, there is a question of units: scikit-learn defines the rate four times larger than the other implementations, and its own documentation says that its 200 is equivalent to 800 in openTSNE. 'auto' gives max(N/48, 50) = 50, which corresponds to 200 in the units of Kobak and Berens, exactly the default they keep for small datasets. On Barnes-Hut, I have now run the exact method. With p = 30 B_NX remains negative at K = 5, 10, 15 and 20 in all four models. With p = 5 the exact method gives positive values in GPT-2 and Gemma, but practically zero in Qwen (0.000 at K = 10) and in BERT. That is, the contrast between perplexities holds up; the 'slight intrusion in three models' with p = 5 is of the order of the error of the approximation. The exact method also lowers M_T by 0.01 to 0.03. I did not diagnose the ejected word."

**Evidence.** Installed `sklearn/manifold/_t_sne.py` (1.6.1), l. 610 to 611 ("our learning_rate=200 corresponds to learning_rate=800") and l. 876 to 877 (formula of "auto"). `t3.out`, K = 10: Qwen p5 BH +0.013, exact +0.000; GPT-2 p5 +0.015 against +0.024; Gemma p5 +0.024 against +0.008; BERT p5 −0.006 against +0.001; p30 exact: −0.041, −0.021, −0.040, −0.023. Final KL: exact always smaller (for example, Qwen p5 0.437 against 0.734). GPT-2 p30 with BH stopped at 799 iterations. `DOCS.tex` l. 464 to 466, l. 878 to 889.

**Classification.** Partial.

**Proposed correction.** (1) Explain in Table `tab:projection-parameters` the unit convention of the scikit-learn rate. (2) Add a robustness table (BH against exact, final KL and number of iterations). (3) Rewrite l. 878 to 881: "with p = 30, negative B_NX in all four models, also with the exact gradient; with p = 5, positive or close to zero, with a magnitude of the order of the difference between Barnes-Hut and the exact method". (4) Diagnose the ejected word (σ_i of the binary search, gradient) or remove the sentence at l. 886 to 889.

---

### E1-Q4. H3: difference of the algorithms or of the initialisation? Why only p = 30 in the Discussion?

**Oral answer.** "I did the control that Kobak and Linderman suggest: the same initialisation for both methods, PCA and then random. The conclusion of H3 does not change: with any of the three initialisations, the UMAP SNS is larger than that of t-SNE p30 in all four models, and the UMAP ρ_D is larger in Qwen, Gemma and BERT and smaller in GPT-2. So, in this set, H3 is not an artefact of the initialisation. But you are right about two things in the text. The UMAP initialisation is not declared, which contradicts the promise to write out the defaults. And the protocol says 'at both perplexities' while the Discussion uses only p = 30. Against p = 5 the picture is different: the UMAP SNS is larger in three models and smaller in BERT, and ρ_D ties in GPT-2."

**Evidence.** `t4.out`, part B (run on this machine): for example, GPT-2 SNS t-SNE p30 with PCA 0.349 and random 0.348, UMAP spectral 0.441, PCA 0.465, random 0.457. `ensy/projection.py` l. 31 to 32 (UMAP without `init`). `DOCS.tex` l. 492 to 494 against l. 936 to 941. Table `tab:scope` and `results/sensitivity_*.json`: BERT SNS t-SNE p5 0.500 ± 0.092 against UMAP 0.412 ± 0.010; GPT-2 ρ_D p5 0.354 ± 0.021 against UMAP 0.347 ± 0.031.

**Classification.** Partial (the result holds; the text needs to change).

**Proposed correction.** Declare `init="spectral"` in `PARAMS` and in the Table. Include the common-initialisation condition as a robustness analysis. Rewrite the conclusion of H3 comparing with both perplexities, with mean ± SD of SNS and ρ_D, and reformulate H3 as "under the default initialisations; the result holds with a common initialisation".

---

### E1-Q5. Why K from 5 to 20? Why not R_NX, AUC in log K and a baseline?

**Oral answer.** "K = 10 follows Venna and Kaski, but I accept that the range from 5 to 20 is narrow and that I did not give a scale to the measures. I have computed it now. A random layout gives M_T of about 0.50 and Q_NX of about 0.023, which is K/(N−1). And the most important result: with the full R_NX curve, from K = 1 to 436, and the AUC in log K, the order changes. t-SNE p30 has the largest AUC in all four models, about 0.45 to 0.51, and UMAP sits below both t-SNEs, about 0.36 to 0.38. So 'UMAP is the most faithful' is a statement about K near 10. I also confirm that the sign of the t-SNE p30 B_NX turns positive from K of 34 to 39 on in three models. I will report the full curves and restrict the sign claims to the range in which it is stable."

**Evidence.** `t1.out`: baseline M_T 0.502 to 0.507, Q_NX 0.022 to 0.025, R_NX ≈ 0, B_NX ≈ 0. AUC_lnK(R_NX): Qwen PCA 0.217, p5 0.478, p30 0.487, UMAP 0.381, Isomap 0.235; GPT-2 0.198, 0.462, 0.507, 0.368, 0.245; Gemma 0.237, 0.472, 0.485, 0.379, 0.273; BERT 0.227, 0.439, 0.448, 0.360, 0.224. `t2.py`: K with B_NX > 0 for t-SNE p30: Qwen and Gemma from 39 to 50, GPT-2 from 34 to 50, BERT none. R_NX and LCMC are already in the JSON (`ensy/coranking.py` l. 90 to 91). `DOCS.tex` l. 479 to 484.

**Classification.** Conceded.

**Proposed correction.** New figure with R_NX(K) on a log axis for K = 1 to N−2 and the AUC in Table `tab:main`; baselines in the tables; rewrite "UMAP reaches the highest trustworthiness" as "in the reference neighbourhood K = 10"; caption of Fig. `curves_bnx` saying "for K from 5 to 20" and citing the change of sign at larger K.

---

### E1-Q6. Is H1 falsifiable? Was the protocol fixed before the measurement?

**Oral answer.** "I agree. As written, H1 would only be refuted if one configuration won in every measure, and the measures were chosen precisely because they measure properties in tension; it works more as a premise than as a hypothesis. On the protocol: perplexity 5 was fixed in the plan, and the plan justifies it only by the small size of the sample. Perplexity 30 came in after seeing the sensitivity analysis; it is the library default, but the decision to put it in the main matrix is later than the data. This needs to be labelled as exploratory, and the sentence 'fixed before any measurement' needs to say what was fixed."

**Evidence.** `DOCS.tex` l. 110 to 112, l. 473 to 475, l. 490 to 491. `docs/notes/v2.1.2_implementation_plan.md` l. 178 (perplexity 5 "adopted because of the small sample size").

**Classification.** Conceded.

**Proposed correction.** Rewrite H1 as a specific ordinal hypothesis (for example, "the method with the largest M_T(10) does not have the smallest SNS in any model") or present it as a premise. In Section `sec:evaluation-protocol`, a sentence separating the pre-specified (p = 5, measures, K = 10) from the exploratory (p = 30, centring ablation).

---

### E1-Q7. Does the "inflation of separation" compare comparable Silhouettes?

**Oral answer.** "It does not, and the criticism is valid. I confirm the numbers: with Euclidean distance in the original space the Silhouette drops by half, from 0.025 to 0.014 in BERT. And, since the Silhouette depends on scale and on distance concentration, comparing 768 dimensions with 3 is not legitimate. The measure coherent with the rest of the work is one of neighbourhood: the purity of the 10 neighbours is already 0.77 to 0.84 in the original space, against 0.33 by chance, and in the projections it lies between 0.78 and 0.87. PCA even reduces the purity in Qwen and GPT-2. So the correct sentence is: the categories are already locally separated in the original; the projections turn this local separation into compact groups, and UMAP increases the purity a little. I also omitted the 2D Silhouette, which inverts orderings; it goes to the supplement."

**Evidence.** `t1.out`: original Silhouette cosine against Euclidean: Qwen 0.031/0.016, GPT-2 0.048/0.026, Gemma 0.044/0.023, BERT 0.025/0.014. Original 10-NN purity: 0.830, 0.836, 0.822, 0.768; UMAP 0.870, 0.854, 0.852, 0.852; PCA 0.800 (Qwen) and 0.817 (GPT-2). `results/main_*.json`, `silhouette_projected_2d` (for example, Qwen p5 0.295 against p30 0.318; BERT Isomap 0.056). `ensy/experiment.py` l. 135 against l. 120. `DOCS.tex` l. 296 to 298, l. 891 to 897, l. 934 to 936.

**Classification.** Conceded.

**Proposed correction.** Compute the Silhouette of the original also with the Euclidean distance on the sphere (the same metric on both sides) and add the k-NN purity, in both spaces and with the same K, to Tables `tab:main` and `tab:highdim`. Rewrite the paragraph "Projections inflate category separation" and the sentence of the abstract (l. 69 to 70) according to the answer. Report the 2D Silhouette in a supplementary table.

---

### E1-Q8. Why 3D?

**Oral answer.** "3D is a choice of the instrument, which is one of navigation, and it was not validated empirically; I accept the result of Sedlmair, Munzner and Tory as a limitation. What I can say now with numbers: I ran the 20 configurations in genuine 2D. M_T(10) drops in all 20, by 0.005 to 0.09, and the t-SNE p30 B_NX remains negative in all four models. That is, the fidelity measured in 3D is an upper bound for 2D, and the sign finding holds in 2D. A view on the screen, which is always 2D, is not measured, and this needs to be said."

**Evidence.** `t8.out`: for example, GPT-2 PCA M_T 0.827 → 0.741; GPT-2 t-SNE p5 0.896 → 0.890; B_NX t-SNE p30 in 2D: −0.021, −0.013, −0.016, −0.019. `ensy/projection.py` l. 15; `ensy/experiment.py` l. 110 to 113; `DOCS.tex` l. 796 to 798.

**Classification.** Partial.

**Proposed correction.** Supplementary table with M_T, M_C, B_NX and Silhouette in 2D; a sentence in the Limitations: "the measures are of the 3D layout; the image on the screen is a second projection, not measured; in 2D the trustworthiness is lower in all configurations". Cite Sedlmair et al. (2013).
---

### E1-Q9. B_NX and B_TC disagree: what does B_NX measure?

**Oral answer.** "B_NX is a balance of mild events within the K by K block; it does not see the hard intrusions directly, and the argument of l. 259 is an intuition, not an identity. I agree that the abstract should say 'negative B_NX' instead of 'extrusive', because B_TC does not confirm it. On counting hard intrusions and extrusions: the raw counts are always equal by construction, because each row has exactly K neighbours in both spaces; the paper itself says this in the validation. The weighted versions are already M_T and M_C. Precision and recall with neighbourhoods of the same size K also coincide, both equal to Q_NX; to separate them one would need to use different radii or the smoothed versions of Venna et al., which I can add."

**Evidence.** `DOCS.tex` l. 66 to 68, l. 256 to 262, l. 517 to 518 ("hard intrusions equal hard extrusions"), l. 915 to 921. `ensy/coranking.py` l. 105 to 106. Table `tab:main`, column B_TC (t-SNE p30: +0.005, +0.001, +0.010, −0.025).

**Classification.** Partial.

**Proposed correction.** Abstract: "negative B_NX at p = 30 in all four models" and use "intrusive/extrusive" only where B_NX and B_TC agree. Replace the "so the number of mild extrusions measures the severity of the intrusions" by a conditional formulation. Optional: smoothed precision and recall (Venna et al., 2010; I did not reopen the paper, so the exact form remains to be checked).

---

### E1-Q10. What can the figures aligned by Procrustes show?

**Oral answer.** "The alignment is orthogonal, so it changes no distance nor measure; that is correct. But I agree with the rest: in the panels that are not PCA, the axes 'PC1 to PC3' are only the reference orientation and have no meaning; and t-SNE starts from PCA, which favours the visual similarity. There is also an error of mine: the text speaks of the Qwen function-word tail and points to the Gemma figure. And the captions make visual claims, such as 'island' and 'overlap', without a number. I will anchor each one in a number, such as the k-NN purity of the function words, or mark them as illustrative."

**Evidence.** `DOCS.tex` l. 792 to 801, captions l. 809 to 824, l. 945 to 948 (Qwen in the text, Fig. `projections-gemma`). `docs/make_projection_gif.py` (90th percentile in the figures against 99th in the viewer, `DOCS.tex` l. 570).

**Classification.** Partial.

**Proposed correction.** Label the triad as "orientation of the reference PCA"; correct l. 945 to 948 (cite the right figure or include the Qwen one); add to the caption a number per visual claim; make the scale percentile uniform or declare it; include a second orthogonal view.

---

### E1-Q11. Different neighbourhood scales; no UMAP sweep

**Oral answer.** "Perplexity 5 came from the plan, justified only by the size of the sample; it is a weak justification and I say so. I have now run a small UMAP grid, n_neighbors 5, 15 and 30 and min_dist 0.01, 0.1 and 0.5. The conclusion of H3 on SNS holds over the whole grid: the smallest UMAP SNS, about 0.36 to 0.38, is still larger than that of t-SNE p30. But 'UMAP has the highest trustworthiness' depends on the default of 15 neighbours: with 5 neighbours M_T drops to 0.87 to 0.90, below t-SNE p30 in all four models. And min_dist affects the density, as you said. So the claims about UMAP are restricted to the default parameters."

**Evidence.** `t9.out` (UMAP on this machine with AVX-512, qualitative use): smallest SNS of the grid: Qwen 0.381, GPT-2 0.369, Gemma 0.367, BERT 0.364, against t-SNE p30 0.345, 0.349, 0.334, 0.332 (`tab:scope`); M_T with n_neighbors = 5: Qwen 0.878 to 0.882, GPT-2 0.887 to 0.891, Gemma 0.882 to 0.895, BERT 0.866 to 0.871. r_dens varies from 0.09 to 0.45 in Qwen across the grid. `docs/notes/v2.1.2_implementation_plan.md` l. 178; `DOCS.tex` l. 882 to 885.

**Classification.** Partial.

**Proposed correction.** Add the grid as a sensitivity analysis of UMAP (with the five seeds at the default point) and a sentence in `sec:evaluation-protocol` saying that the comparisons between algorithms hold for the default neighbourhood scales; declare the real justification of perplexity 5.

---

### E1-Q12. Are the neighbour orderings in the original stable?

**Oral answer.** "I have tested it now. With Gaussian noise of norm 0.03 on the original vectors, five to ten times the typical difference between the 10th and the 11th neighbour, the M_T(10) of the canonical t-SNE p30 and UMAP layouts changes by at most 0.0003 in all four models. Switching float32 for float64 changes nothing, and there is no distance tie in the 20 layouts, so the tie-breaking by index is never triggered in the projected space. This happens because M_T weights the errors by the distance to the K boundary: swaps at the boundary cost almost nothing. It stays as a sentence in the Limitations, with distance concentration cited."

**Evidence.** `t7.out` (ε = 0.01 and 0.03: max |ΔM_T| ≤ 3·10⁻⁴); `t6.out` (float64: ΔM_T = 0; noise 10⁻³: < 10⁻⁴); `t1.out` (ties: 0 in all configurations). `ensy/coranking.py` l. 24 to 33.

**Classification.** Defended (with a new check; the paper does not yet have this number).

**Proposed correction.** A sentence and the number in Section `sec:validation-implementation`.

---

## Examiner 2 (NLP and linguistics)

### E2-Q1. Is the inflation due to the projections or to the Silhouette?

**Oral answer.** "It is due to the Silhouette, and I accept the reformulation you proposed. I reproduced your numbers: purity of the 10 neighbours from 0.77 to 0.84 in the original and from 0.78 to 0.87 in the projections, with PCA reducing the purity in Qwen and GPT-2. I also reproduced that a random projection does not inflate the Silhouette; what produces the compact groups is the structured projection. The sentence becomes: the categories are already locally separated; the projections turn them into compact groups, and UMAP slightly increases the local purity. This also changes the reading of H2."

**Evidence.** `t1.out` (original and projected purity); see E1-Q7. `DOCS.tex` l. 69 to 70, l. 891 to 897, l. 929 to 936.

**Classification.** Conceded.

**Proposed correction.** The same as E1-Q7, plus: reread H2 with the purity (UMAP is the only one that increases the purity in all four models; t-SNE and Isomap increase it in some and reduce it in others, according to `t1.out`).

---

### E2-Q2. Where is the "knowledge"?

**Oral answer.** "The paper does not claim to measure knowledge, and that is why its title speaks of the geometry of input embeddings. The problem is the title of the TCC, inherited from the research line, and there the criticism is valid. What I measure is static distributional lexical similarity: which words the model treats as close at the input. Factual or relational knowledge, in the sense of Petroni et al., is not in the scope, and the input layer is where one least expects to find it. The choice of the input layer is deliberate: it is the only representation comparable across the four models without choosing layer, context and pooling. I propose to adjust the title of the TCC or to define 'knowledge' operationally and narrowly in the introduction."

**Evidence.** `DOCS.tex` l. 40 to 41 (title of the paper), l. 149 to 153; `README.md` l. 6 ("Representação Geométrica do Conhecimento").

**Classification.** Partial.

**Proposed correction.** Title of the TCC, for example: "Geometry of the input embeddings of language models and the distortions of dimensionality reduction"; or a paragraph in the Introduction defining "distributional lexical knowledge" and explicitly excluding factual knowledge. Decision of the author with the supervisor.

---

### E2-Q3. Why is the reference not centred? The citation of Ethayarajh

**Oral answer.** "I defend the choice as 'the geometry the model uses', because it is this matrix that enters the network. But the criticism is valid on two points. First, the ablation centres only the PCA, not the reference; I have now run the centred reference and the order between models changes, with BERT moving from last to second, while the sign of the t-SNE B_NX (positive at p = 5, negative at p = 30) holds in all four models. Second, Ethayarajh and Cai et al. deal with contextual representations; for the input matrix I should cite work on it, such as Gao et al. on degeneration and Mu et al. on the mean vector. I did not reopen these papers in this session, so I will confirm the citations before changing the text."

**Evidence.** `t4.out`, part A: B_NX(10) with the centred reference, t-SNE p5: +0.008, +0.008, +0.023, +0.003; p30: −0.048, −0.068, −0.038, −0.057. `DOCS.tex` l. 168 to 173; bibliography l. 1195 to 1200 (r4 and r5, both on contextual spaces).

**Classification.** Conceded.

**Proposed correction.** "Centred reference" ablation (see E1-Q1). Rewrite l. 168 to 173 to separate anisotropy (which L2 normalisation does not remove) from centring (which changes the neighbourhoods) and replace or complement r4 and r5 by references on the input matrix, after verifying them.

---

### E2-Q4. Partition by majority label in a financial corpus

**Oral answer.** "The partition is 'majority grammatical class in the 1989 WSJ', and I will call it that. In the work it is a colour layer and a reference for Silhouette, DB and purity; no co-ranking metric depends on it. I did the sensitivity analysis you suggested, with the 380 items whose majority category has at least 90% of the occurrences: the purity rises a little in every case, by 0.02 to 0.03, and the order between projections does not change. The cases you cited, such as 'trading', 'according' and 'rose', are real; type polysemy is unavoidable in a static vector."

**Evidence.** `t1.out`: purity with `category_share ≥ 0.9` (n = 380): original Qwen 0.859, GPT-2 0.864, Gemma 0.848, BERT 0.789 (against 0.830, 0.836, 0.822, 0.768 with all); UMAP 0.899, 0.881, 0.879, 0.874. `ensy/dataset.py` l. 99 to 115; `DOCS.tex` l. 403 to 414.

**Classification.** Partial.

**Proposed correction.** Rename the partition in the text; add the analysis with `category_share ≥ 0.9`; mark the ambiguous items in the viewer; a sentence on type polysemy in the Limitations (Arora et al. cited by the examiner; I did not reopen it).

---

### E2-Q5. Frequency as a confounder

**Oral answer.** "The design does not control frequency between categories, and that has to be in the Limitations; today only the single-token bias is there. But your own check, which I reproduced, helps to separate the two effects: the purity of the 10 neighbours by category is 0.77 to 0.84, and by frequency tercile it is 0.51 to 0.53, against 0.33 by chance in both cases. Frequency explains part of the neighbourhood, but much less than category. I also agree that the PTB frequency, with 100 thousand tokens, is a poor indicator of the pre-training frequency."

**Evidence.** `t6.out` (purity by tercile: 0.510, 0.525, 0.525, 0.529); `t1.out` (purity by category). `ensy/dataset.py` l. 136 to 149; `DOCS.tex` l. 415 to 416, l. 1031 to 1033.

**Classification.** Partial.

**Proposed correction.** Include both purities as a baseline; report Silhouette and purity within frequency bands; replace the frequency source by a broad external list; new limitation "frequency not matched across categories".

---

### E2-Q6. Is it "the same word" in the four tokenizers?

**Oral answer.** "The comparability is one of procedure, not of object: the same set of words, the same rank-based metric. 'Directly comparable' is too strong and I will change it. The 932 drops of Qwen come from the order of attribution, which the paper declares: Qwen is checked first. And 'independently of dimension' is a generalisation with two models of 768 dimensions; after the analysis with the centred reference (E1-Q1), the sentence becomes even weaker and will be downgraded. On Qwen Instruct against the other base models, I have no better justification than the inheritance from the scope; the right thing is to repeat with the base Qwen. The 'Vocabulary' column is the size of the tokenizer; the README already says 151,665 tokens and 151,936 matrix rows, and the paper should say the same."

**Evidence.** `DOCS.tex` l. 150 to 153, l. 360 to 365, l. 432, l. 667 to 670, l. 906 to 913; `README.md` l. 141.

**Classification.** Partial.

**Proposed correction.** Replace "directly comparable" by "comparable in procedure"; add a row with how many forms each tokenizer would reject in isolation; repeat with base `Qwen/Qwen2.5-0.5B`; correct the column of Table `tab:model-checkpoints`; sentence of the abstract as in E1-Q1.

---

### E2-Q7. Input or output? Weight tying

**Oral answer.** "I did not record this, and I should have. In Qwen 2.5 0.5B the matrix is shared with the output, according to the config.json you opened. For GPT-2, BERT and Gemma 2 I believe it is also shared by the library's default configuration, but I did not verify it in this preparation, so I do not claim it. If that is the case in all four, the geometry measured is that of a matrix shaped mainly by the prediction objective, which is consistent with the anisotropy and with the link to frequency. This does not invalidate the comparison, but it changes the interpretation and goes into Section 2.1 and the Limitations."

**Evidence.** `ensy/models.py` l. 37 to 55 (no tying field). Tying check: not verified by me (this session's proxy blocks huggingface.co).

**Classification.** Conceded.

**Proposed correction.** A `tied_output` field per model, read from the `config.json` of the pinned revision and recorded in `data/dataset.json` and in Table `tab:model-checkpoints`; a paragraph in Section 2.1 citing Press and Wolf (cited by the examiner; I did not reopen it).

---

### E2-Q8. Size and representativeness of the sample

**Oral answer.** "The scope is descriptive and the Limitations say that the results describe these 438 forms. But I varied seeds and never words, and I have now done it: 10 balanced subsamples of 351 words. The difference between GPT-2 and BERT holds up: GPT-2 above BERT in all subsamples, with a minimum difference of 0.027 in UMAP and 0.032 in t-SNE p30. I also agree that the neighbourhoods are relative to the sample: the neighbour of 'rose' in the whole vocabulary is probably not among the 438. This is a choice for comparability, with that cost, and it needs to be written down."

**Evidence.** `t5.out` (PCA, t-SNE p30 and UMAP, mean ± SD over subsamples; UMAP from this machine). `DOCS.tex` l. 988 to 993.

**Classification.** Partial.

**Proposed correction.** Bootstrap of words in the pipeline and intervals in the comparisons between models; a sentence in the Limitations on neighbourhoods relative to the sample; a second sample from another domain as an extension.

---

### E2-Q9. The note on complex Hilbert spaces

**Oral answer.** "The note serves the scope document, not the hypotheses, and you showed that the only consequence I draw from it is testable today. I reproduced it: ranking by cos², the 10 neighbours coincide 100% in BERT and GPT-2, 99.5% in Qwen and 97.3% in Gemma, because there are almost no negative cosines. The prediction is practically null on these data. On 'phases', I could not verify it in the full text of Wang et al. in this preparation. I propose to reduce the section to a paragraph of future work, with this classical check, or to move it to an appendix."

**Evidence.** `t6.out` (overlap cos against cos²: 0.995, 1.000, 0.973, 1.000). `DOCS.tex` l. 953 to 981, in particular l. 960 to 961 and l. 975 to 981. Wang et al.: not verified.

**Classification.** Conceded.

**Proposed correction.** Cut the section to a paragraph in Future work (or an appendix), with the number above; remove "whose phases allow" until the text of Wang et al. is checked.

---

### E2-Q10. Is "verb" a category or an inflectional family?

**Oral answer.** "The unit is the form, because of the single-token criterion, and this creates families such as 'say, said, says'. I confirm that in 21% to 26% of the words the first neighbour has the same four-letter prefix. I tested whether the cohesion of the categories depends on this: I redid the purity ignoring the neighbours with the same prefix, and it practically does not change, for example 0.830 to 0.829 in Qwen and 0.768 to 0.762 in BERT. So the separation of categories is not lemma cohesion. What I did not test is how much of the preserved M_T depends on these pairs."

**Evidence.** `t6.out` (first neighbour with the same prefix: 0.26, 0.21, 0.25, 0.23; purity without the same prefix: 0.829, 0.836, 0.817, 0.762). The prefix is a rough heuristic for the lemma.

**Classification.** Partial.

**Proposed correction.** Add the lemma control (with a lemmatiser, not a prefix) for the purity and for M_T and Q_NX, discounting pairs of the same lemma.

---

### E2-Q11. Is the "function word" class homogeneous?

**Oral answer.** "It is not, and I do not expect a single cluster. The content versus function division is the most robust and the most studied, and with 146 items it is not possible to subdivide without ending up with groups of ten words. But the three-class Silhouette treats the class as a convex group, which reinforces the argument for using the local purity instead. I propose an optional colour layer with the majority PTB tag, which costs little."

**Evidence.** `DOCS.tex` l. 404 to 409; `ensy/dataset.py` l. 25 to 42; caption of Fig. `umap-models` (l. 821 to 823).

**Classification.** Partial.

**Proposed correction.** Colour layer by PTB tag in the viewer; a sentence in Section 3.3 acknowledging the heterogeneity; purity by subclass as supplementary data.

---

### E2-Q12. Why a single token?

**Oral answer.** "A row of the matrix is a representation of the model. The mean of the subwords is a representation built by me, which does not exist in the model and mixes in the geometry of the tokenizer. The cost is declared: a bias towards short and frequent forms, and the function class limits N to 146 per category. I add that this bias interacts with frequency, which is question E2-Q5."

**Evidence.** `DOCS.tex` l. 384 to 387, l. 441, l. 1031 to 1033.

**Classification.** Defended.

**Proposed correction.** Only link the single-token limitation to the new frequency limitation (E2-Q5).

---

## Examiner 3 (engineering, reproducibility, interaction)

### E3-Q1. What is the engineering contribution relative to the state of the art?

**Oral answer.** "The paper has no section on related tools, and it should. Probing of true, false and missing neighbours already exists, for example in Martins et al. 2014. What I claim as new is narrower: the exact decomposition B_NX,i with mean equal to B_NX, tested and used as a visual layer; the same code producing the tables and the numbers on the screen; the round trip with the TF Projector measuring external layouts; and the application to input embeddings of four models with a frozen protocol. I will write it that way, with a table comparing features."

**Evidence.** `DOCS.tex` l. 101 to 106, l. 121 to 143, Section 2 (l. 145 to 343) without related tools; l. 266 to 280 and l. 530 to 531 (decomposition and test); l. 652 to 653 (round trip to 10⁻⁹).

**Classification.** Conceded.

**Proposed correction.** Subsection "Related tools" with Martins et al. (2014), ZADU (r26), TF Projector and the survey r3, and a table of features; rewrite contribution 3 delimiting the novelty.

---

### E3-Q2. Where is the evaluation of the tool? Why 3D?

**Oral answer.** "There is no user evaluation, and I am not going to pretend there is. The criteria of the test plan for the interface are functional. The honest way out is to downgrade contribution 3: ENSy is the instrument I used to produce and audit the evidence, and the metrics are computed without the interface. In Munzner's nested model, I validated the algorithm and encoding levels, not the task level. If there is time before the final version, I will do a small evaluation with defined tasks, with and without the diagnostic layers, plus the SUS. On 3D, see E1-Q8: I now have the 2D numbers, and 3D is declared as an unvalidated choice."

**Evidence.** `DOCS.tex` l. 96 to 99, l. 135 to 138, l. 626 to 640 (no evaluation); `docs/TEST_PLAN.md` (functional UI and OBJ criteria, according to the examiner); `t8.out`.

**Classification.** Conceded.

**Proposed correction.** Rewrite contribution 3 and add to the Limitations "the interface was not evaluated with users"; optionally, a study of 5 to 8 participants with a pre-registered protocol.

---

### E3-Q3. What does "reproducible" mean? Do the claims hold for the published numbers?

**Oral answer.** "In the ACM vocabulary, I claim repeatability and reproducibility with the same artefacts, not replicability. On the main item, I have evidence you did not see: the layouts of the figures workflow, generated with the current code, already with fixed threads, reproduce the 20 canonical configurations with zero difference; and the workstation, with the current code, reproduced the four models. So the published numbers are those the current pipeline produces on a CPU without AVX-512. But I accept the rest: the canonical JSON comes from commit 62263974 and records neither threads nor kernels, despite what l. 1010 says; 'bit for bit' and 'exactly' coexist with 2.1·10⁻⁶ in Isomap; the CI does not use `--strict`; and the UMAP and Isomap defaults are not written out."

**Evidence.** `t0.py`: |ΔM_T| = |ΔB_NX| = 0 in the 20 configurations (layouts `layouts-f49da0f`). `git merge-base --is-ancestor 62263974 c0df84a` confirms that the canonical commit precedes the pinning of threads. The three canonical JSON files: without `projection_threads` and `kernel_env`, with OpenMP pools of 2 and 4 threads and OpenBLAS 0.3.27 and 0.3.28. `.github/workflows/experiment.yml` (comparison step without `--strict`; suite without `test_quality.py`). `docs/AUDIT.md` (workstation table: Isomap ≤ 2.1·10⁻⁶; Gemma max. 8.4·10⁻⁸). `DOCS.tex` l. 449 to 451, l. 996, l. 1009 to 1011, l. 1064 to 1067.

**Classification.** Partial.

**Proposed correction.** (1) Regenerate the three canonical JSON files at the current commit, on a runner without AVX-512, so that they record threads and kernels (the check above indicates that the numbers do not change). (2) "bit for bit" → "identical for t-SNE and UMAP; Isomap to 2·10⁻⁶" and correct l. 996. (3) `--strict` in CI for PCA, PCA-NC and Isomap, and for t-SNE and UMAP when the runner does not expose AVX-512; include `test_quality.py`, `test_projector.py` and `test_projection_threads.py`. (4) Write in `PARAMS` the UMAP `init`, `n_epochs`, `learning_rate`, `negative_sample_rate`, `spread` and the Isomap `eigen_solver` and `path_method`. (5) Regenerate the screenshots.

---

### E3-Q4. Do H1 and H2 withstand the variation between seeds and platforms?

**Oral answer.** "In part. I used the deviations and ranges of the sensitivity JSON. These hold up: the SNS of H3; the contrast of the B_NX sign between perplexities; t-SNE p30 with the highest density correlation in Qwen, GPT-2 and BERT; and the DB of t-SNE p30 worse than that of PCA in Qwen and GPT-2 (in BERT, by a little more than one deviation). The sentences that depend on differences smaller than one deviation do not hold up: in Gemma, 'Isomap 0.01 above' against a deviation of 0.164, and the DB of t-SNE p30 against PCA, 1.456 ± 0.101 against 1.409. And the sentence 'comparable to the seed-to-seed spread' is wrong for Qwen UMAP on AVX-512: the B_NX was 0.0087, outside the range of 0.020 to 0.032 of the five seeds. I will rewrite H1 and H2 with mean and deviation and add DB, SNS and r_dens to the sensitivity table."

**Evidence.** `results/sensitivity_c2416895b599.json` (read now): Gemma t-SNE p30 r_dens 0.468 ± 0.164, DB 1.456 ± 0.101; BERT p30 DB 2.302 ± 0.420; Qwen p30 r_dens 0.604 ± 0.028; GPT-2 p30 0.727 ± 0.019. `python -m ensy.compare results/main_c2416895b599.json .../ci-51204333839/.../main_c2416895b599.json`: UMAP Qwen ΔB_NX = 3.65·10⁻²; AVX-512 value 0.0087. `DOCS.tex` l. 923 to 941, l. 999 to 1001.

**Classification.** Partial.

**Proposed correction.** Rewrite "The hypothesis, part by part" only with claims that withstand the range of the five seeds, marking the undetermined ones; add DB, SNS and r_dens to Table `tab:sensitivity`; correct l. 999 to 1001 with the numbers (up to 3 times the range between seeds in UMAP on AVX-512).

---

### E3-Q5. Cause of the UMAP difference on AVX-512; role of the threads in UMAP

**Oral answer.** "The cause was not isolated, and the paper says so. I agree that the right strategy is stage-by-stage bisection, not more environment variables: compare on the two CPUs the k-nearest-neighbour graph, the spectral initialisation and the layout after the epochs. If the graph diverges, I test with precomputed exact neighbours, which eliminates PyNNDescent; if it diverges only in the SGD, the suspicion is vectorisation-dependent arithmetic in the compiled code. This is a hypothesis. On the threads, the code comment justifies the number 4 with t-SNE measurements; in UMAP, with a fixed seed, the layout optimisation runs on a single thread, so the 4 threads can only affect BLAS and earlier stages. The comment needs to say this. Until the cause is isolated, the main UMAP estimate should be the distribution over seeds."

**Evidence.** `ensy/projection.py` l. 36 to 43 (comment only about t-SNE) and l. 96 to 104; `docs/AUDIT.md`, section 4; `DOCS.tex` l. 1015 to 1022. UMAP documentation on reproducibility: cited by the examiner, not reopened by me.

**Classification.** Conceded.

**Proposed correction.** A bisection script that saves the intermediates (fuzzy graph, initial embedding, final embedding) and compares them between runs; correct the `N_THREADS` comment; treat UMAP as "reproducible in distribution" in the text and use mean ± SD as the main value.

---

### E3-Q6. Independent validation only of M_T and M_C?

**Oral answer.** "You are right about the wording. Only M_T and M_C are compared with third-party code, `sklearn.manifold.trustworthiness`. Q_NX is checked against a second definition written by me, and B_NX and B_NX,i against synthetic permutations and a sign anchor: that is internal verification. Your independent recomputation, which matched to six decimal places, reinforces, but does not replace a versioned test. On ties in the projected space, I checked: there is no distance tie in the 20 layouts, so the tie-breaking by index does not act. For layouts imported from the TF Projector it may act, and this should be declared."

**Evidence.** `tests/test_coranking.py` l. 81 to 86 (the only test against an external library) and l. 89 to 100; `t1.out` (ties = 0); `DOCS.tex` l. 63 to 64, l. 121 to 126, l. 513 to 531, l. 1038 to 1039.

**Classification.** Partial.

**Proposed correction.** Wording: "M_T and M_C identical to an independent implementation; Q_NX, B_NX and B_NX,i verified against the definition of Lee and Verleysen by synthetic permutations and a sign anchor" (abstract, contribution 1, Conclusion). Versioned test against the R package `coRanking` or against an independent pair-by-pair loop. Count ties on import and warn the user.

---

### E3-Q7. Nature and coverage of the tests; frontend without tests

**Oral answer.** "The scientific backend has tests with oracles; the frontend has no unit test, and that is a real gap, because functions with scientific semantics were reimplemented in TypeScript, such as `probeSets`, `heatStep` and `heatScale`. There are also tests that skip silently when the server does not respond, and leftovers from the template with the old name and the dimension 896 hard-coded. I did not measure coverage. I propose the minimum: Vitest tests for these functions using the backend as the oracle, a contract test checking the API against the canonical JSON files for the deterministic configurations, `--cov` in pytest and API tests that fail, not skip, when marked."

**Evidence.** `src/components/SpaceVisualizer.tsx` l. 59 to 60 and l. 69 to 73; `tests/test_api.py` l. 30 to 38 (`pytest.skip`), l. 2 ("SMVV") and l. 79 to 83 (`test_embedding_dim_is_896`); `tests/conftest.py` l. 3; `package.json` without a test runner.

**Classification.** Conceded.

**Proposed correction.** The one in the answer, plus cleaning up the template leftovers.

---

### E3-Q8. "Faithful rendering" is faithful to what?

**Oral answer.** "The similarity transformation preserves the ratios of distances in the 3D world space, and only there. The screen is a second, perspective projection, with fog and selected labels, and it is not measured. The text itself admits that points close in the image may be far apart in depth. I will rename the section to something like 'Undistorted placement'. On 2D: the 2D Silhouette is computed and is not in the paper, and I now also have the 2D co-ranking metrics of the 20 configurations; they go into a supplementary table."

**Evidence.** `DOCS.tex` l. 566 to 582, l. 796 to 798; `ensy/experiment.py` l. 110 to 121; `results/main_*.json` (`silhouette_projected_2d`); `t8.out`.

**Classification.** Partial.

**Proposed correction.** Rename the section and say that the fidelity is of the 3D placement; supplementary 2D table (see E1-Q8).

---

### E3-Q9. Performance and scale

**Oral answer.** "The paper does not report performance, and the only number measured, 3.7 to 8.7 frames per second, is with software WebGL, because WSL did not expose the GPU. Before the defence I need to run `bench_frontend.py` with a GPU and report the median and 5th percentile, with hardware and browser. The 'one draw call independent of N' holds for the points; the practical limit comes from the labels and from co-ranking, which is N by N in memory, which is why the server limits imports to 3,000 points, and this limit is not in the paper. The 0.25 s per projection also needs a versioned benchmark, and the name of the software renderer has to be made uniform."

**Evidence.** `docs/AUDIT.md`, section 6 (1.3 to 1.4 → 3.7 to 8.7 FPS, Chromium without GPU); `app.py` l. 58 and l. 370 to 371 (`EXT_MAX_POINTS = 3000`); `DOCS.tex` l. 543 to 546, l. 572 to 573.

**Classification.** Conceded.

**Proposed correction.** A small performance table with a GPU (or an appendix); declare the 3,000-point limit and the O(N²) memory; a versioned benchmark of the time per projection.

---

### E3-Q10. Scientific purpose of the gamepad

**Oral answer.** "The gamepad answers no research question; it is a presentation feature. The current test simulates the controller already with the standard mapping, so it tests ENSy's logic, not the premise that the browser applies this mapping to the DualShock 4, and the W3C specification only recommends the remapping. The README already says that the physical tests are pending. I will move the description to the README, or keep the appendix marked as not verified on hardware and remove the claim about what Chromium does until it is tested over USB and Bluetooth."

**Evidence.** `README.md` l. 270 and l. 377 ("Physical tests are pending"); `DOCS.tex` l. 635 to 638 and the gamepad appendix.

**Classification.** Conceded.

**Proposed correction.** The one in the answer; record GP-1 to GP-11 in the AUDIT when the physical controller is available.

---

### E3-Q11. Probing in green and red

**Oral answer.** "The behaviour map palette is colour-blind safe, but probing uses green `#16a34a` and red `#dc2626`, which is the problematic pair for protanopes and deuteranopes. I did not test with a simulator. I will switch to an Okabe and Ito pair, bluish green and vermilion, and add a redundant encoding for 'false', such as an outline or a shape, and check in a simulator."

**Evidence.** `src/components/SpaceVisualizer.tsx` l. 59 to 60; `DOCS.tex` l. 591 to 603 and caption of Fig. `probing` (l. 618 to 622).

**Classification.** Conceded.

**Proposed correction.** The one in the answer, with the figure caption updated.

---

### E3-Q12. Scope: what was left out and what should have been left out

**Oral answer.** "Contextual embeddings were left out because they would require choosing layer, context and pooling, which changes the object measured; user evaluation and desktop packaging were not objectives of the plan. In the opposite direction, I agree: the note on Hilbert spaces serves the scope document, not the research question, and goes to an appendix or future work; the gamepad goes to the README. And I will align version and name in all artefacts: `package.json` says 1.0.0, the paper 2.2.0, and the old name persists in the tests."

**Evidence.** `DOCS.tex` l. 149 to 153, l. 953 to 981; `package.json` l. 4; `tests/conftest.py` l. 3; `README.md` l. 10.

**Classification.** Partial.

**Proposed correction.** Move the theoretical note and the gamepad; version 2.2.0 in `package.json`; replace "SMVV" and "Semantic Manifold Vector Visualizer" by ENSy in the tests (keeping only the historical sentence in the README).

---

## Summary table

| Question | Topic | Classification |
|---|---|---|
| E1-Q1 | Hubness as the explanation of the difference between models | Conceded |
| E1-Q2 | One seed, no test, no resampling of words | Partial |
| E1-Q3 | Barnes-Hut and the t-SNE learning rate | Partial |
| E1-Q4 | H3 and the initialisation | Partial |
| E1-Q5 | Range of K, R_NX, AUC and baseline | Conceded |
| E1-Q6 | Falsifiability of H1; post-hoc p = 30 | Conceded |
| E1-Q7 | Silhouettes not comparable between spaces | Conceded |
| E1-Q8 | Justification of 3D | Partial |
| E1-Q9 | B_NX against B_TC | Partial |
| E1-Q10 | Figures aligned by Procrustes | Partial |
| E1-Q11 | Neighbourhood scales and UMAP grid | Partial |
| E1-Q12 | Stability of the neighbour orderings | Defended |
| E2-Q1 | Inflation of separation | Conceded |
| E2-Q2 | "Knowledge" in the title | Partial |
| E2-Q3 | Uncentred reference; citation of Ethayarajh | Conceded |
| E2-Q4 | Partition by majority label in the WSJ | Partial |
| E2-Q5 | Frequency as a confounder | Partial |
| E2-Q6 | Comparability between tokenizers | Partial |
| E2-Q7 | Weight tying | Conceded |
| E2-Q8 | Size and representativeness of the sample | Partial |
| E2-Q9 | Note on Hilbert spaces | Conceded |
| E2-Q10 | Inflectional families | Partial |
| E2-Q11 | Heterogeneity of the function words | Partial |
| E2-Q12 | Single-token criterion | Defended |
| E3-Q1 | Novelty relative to existing tools | Conceded |
| E3-Q2 | Evaluation of the tool; 3D | Conceded |
| E3-Q3 | Meaning of "reproducible" | Partial |
| E3-Q4 | H1 and H2 against the measured variance | Partial |
| E3-Q5 | Cause of the UMAP difference on AVX-512; threads | Conceded |
| E3-Q6 | Independent validation only of M_T and M_C | Partial |
| E3-Q7 | Frontend tests and coverage | Conceded |
| E3-Q8 | "Faithful rendering" and the second projection | Partial |
| E3-Q9 | Performance and scale | Conceded |
| E3-Q10 | Gamepad | Conceded |
| E3-Q11 | Probing colours | Conceded |
| E3-Q12 | Scope, version and name | Partial |

Totals: 2 defended, 19 partial, 15 conceded.

Priority of correction, in my assessment as the candidate: (1) downgrade or rewrite "BERT is the least faithful" and "independently of dimension" (E1-Q1, E2-Q3, E2-Q6); (2) rewrite the inflation of separation with the k-NN purity (E1-Q7, E2-Q1); (3) full R_NX curves and AUC, which change the order between UMAP and t-SNE (E1-Q5); (4) main matrix with five seeds and ordinal sentences with mean ± SD (E1-Q2, E3-Q4); (5) consistency of the reproducibility claims and regeneration of the JSON files at the current commit (E3-Q3).
