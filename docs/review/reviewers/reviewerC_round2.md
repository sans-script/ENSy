# Reviewer C, round 2: discussion with Reviewers A and B

Expertise: scientific visualisation, descriptive statistics and reproducibility.

Material: repository on the `dev` branch (HEAD `c5b40dc`), round 1 reviews (`reviewerA_round1.md`, `reviewerB_round1.md`, `reviewerC_round1.md`), canonical layouts `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`, embeddings `/mnt/user-data/uploads/embeddings/*.npy`, `results/*_c2416895b599.json`. Nothing was changed in `/home/claude/ensy`. Scripts of this round: `/tmp/rc/r2.py`, `/tmp/rc/r2b.py`, `/tmp/rc/r2c.py` (run with `/home/claude/venv/bin/python -I`).

## 0. What changed between `production` (c9be343) and `dev` (c5b40dc)

`git diff --stat c9be343 HEAD` shows only four files: `README.md`, `docs/AUDIT.md`, `docs/DOCS.tex` (l. 1009 to 1014) and `ensy/models.py` (reading of the token saved by `hf auth login`). Section VI-B now says that the i9-13900K reproduced the five configurations of the **four** models (Gemma 2 included, max. 8.4·10⁻⁸ according to the AUDIT). This closes the Gemma gap that round 1 treated as a limitation, and I consider the point resolved.

None of the round 1 problems (of the three reviewers) was touched in this interval. In particular, these remain as they were: the CI comparison step without `--strict` and with `tee` (`.github/workflows/experiment.yml` l. 99, my C11); Appendix A, step 4, promising reproduction with "AVX2" (`DOCS.tex` l. 1065, my C12); the notes of Tables IV, VI and VII citing commit `62263974` and "seed 42" in a table of five seeds (l. 705, 768, 852); "Version 2.2.0" in the title (l. 46) with screenshots in v2.1.2.

## 1. Position on my colleagues' main points

Convention: **I agree**, **I agree with a reservation**, **I disagree**. All the new numbers below come from the canonical layouts of the CI artefact (which reproduce the tables, UMAP included), not from local reprojection.

### 1.1 Reviewer A, Problem 1 (SNS is uninformative; H3 "not the proportions" is an artefact): **I agree**

Evidence I reproduced (`/tmp/rc/r2c.py`, `r2.py`):

- The identity SNS = √(1 − c²), with c the uncentred cosine between the vector of the original distances and that of the projected ones, holds in **all** printed decimal places: GPT-2 t-SNE p=5, 0.4551 = 0.4551; GPT-2 UMAP, 0.4718 = 0.4718; BERT t-SNE p=30, 0.3317 = 0.3317. The approximation SNS ≈ CV_δ/√(1+CV_δ²) is off by 0.01 to 0.03, enough to preserve the order.
- Baselines (20 repetitions per model, seed 0): random orthogonal projection SNS = 0.387 to 0.390 (SD ≤ 0.007); i.i.d. Gaussian 3D 0.389 to 0.392; i.i.d. uniform ball 0.346 to 0.348 (SD ≈ 0.001). The same numbers as Reviewer A. t-SNE p=30 (0.332 to 0.349) ties with a random ball.

My addition, which joins A1 to my C8: the same mechanism explains the instability of the SNS of t-SNE p=5 between seeds. A single word ejected at ~6 p90 radii (GPT-2 "in", BERT "analysts") greatly increases the CV of the projected distances, and SNS follows the CV: removing it lowers SNS from 0.455 to 0.363 (GPT-2) and from 0.469 to 0.390 (BERT), while M_T, B_NX and ρ_D barely change (round 1, C8). That is, SNS here measures "how uniform the 3D cloud is", and the ejected point is the largest source of non-uniformity.

How it should appear: the SNS column leaves the main tables (or stays, but with a row "random uniform ball / random orthogonal projection" right below, so that the reader sees that it does not separate projections from noise). The decision on H3 moves to ρ_D, the Pearson correlation of the distances r_D (Kobak and Linderman, as A proposes) and R_NX at large K (see 1.6). The identity goes into Section II-E in one line, because it also proves the interval [0, 1] that today is only stated.

### 1.2 Reviewer A, Problem 2 (Q_NX vs M_T to rank models): **I agree with a reservation**

I agree that the ordering between models changes with the measure and that this is not seed noise. I did the paired token subsampling (100 repetitions, 80% without replacement, the same subsample for the four models, K scaled to 8 to keep K/N) also for Q_NX (`/tmp/rc/r2b.py`). Paired differences, 95% percentile CI:

| Algorithm | Pair | ΔQ_NX | ΔM_T |
|---|---|---|---|
| t-SNE p=5 | Qwen − GPT-2 | **+0.033 [+0.018, +0.050]** | **−0.016 [−0.022, −0.006]** |
| t-SNE p=5 | BERT − Qwen | **−0.050 [−0.064, −0.033]** | −0.004 [−0.013, +0.007] |
| t-SNE p=5 | BERT − Gemma | −0.009 [−0.028, +0.008] | −0.009 [−0.018, +0.002] |
| t-SNE p=30 | Qwen − GPT-2 | **−0.020 [−0.036, −0.004]** | **−0.027 [−0.035, −0.016]** |
| t-SNE p=30 | GPT-2 − Gemma | **+0.062 [+0.048, +0.075]** | **+0.012 [+0.004, +0.020]** |
| t-SNE p=30 | BERT − Gemma | −0.013 [−0.031, +0.011] | **−0.025 [−0.035, −0.015]** |
| UMAP | Qwen − GPT-2 | +0.011 [−0.003, +0.025] | **−0.018 [−0.024, −0.008]** |
| UMAP | GPT-2 − Gemma | **+0.046 [+0.028, +0.063]** | +0.004 [−0.003, +0.012] |
| UMAP | BERT − Qwen | **−0.065 [−0.085, −0.046]** | −0.006 [−0.015, +0.003] |

Reading:

1. The divergence that A points out is real and strong in t-SNE p=5: Q_NX says Qwen > GPT-2 and M_T says the opposite, both with a CI excluding zero. This is not an error of one of the measures: M_T weights the intrusions by how far the intruder comes from, Q_NX only counts the overlap; Qwen keeps more neighbours, but the ones it loses are replaced by more distant intruders. This sentence, with the number, is better evidence for H1 than the current formulation of H1.
2. **Reservation:** the correction A proposes for the Abstract ("by Q_NX, Qwen leads under t-SNE (perplexity 5) and UMAP") replaces one fragile ordering by another. In UMAP, Qwen − GPT-2 in Q_NX has CI [−0.003, +0.025]: the difference exceeds the SD between seeds (0.491 ± 0.004 vs 0.476 ± 0.002), but does not survive the variation of the sample of words. And "BERT among the least" in Q_NX cannot be distinguished from Gemma in any of the three algorithms.
3. What is robust in both measures: BERT below Qwen in Q_NX in the three stochastic algorithms; GPT-2 above Gemma in t-SNE p=30 (in both measures) and in Q_NX in UMAP; GPT-2 above Qwen in t-SNE p=30 (in both measures).

Proposal: the Abstract should not carry "the most faithful / least faithful model". It should say "the ranking of models depends on the measure (trustworthiness vs overall quality Q_NX) and, for most pairs, lies within the variation over word samples", and the evidence goes to a **figure of paired differences** (see 3, item D2). A's rule in Problem 4 ("an ordering only if the means differ by more than 2 seed SD") is necessary, but not sufficient: the two sources of variation (seed and sample of words) should be required together.

### 1.3 Reviewer A, Problem 3 (`metric="cosine"` inside t-SNE and Isomap): **I agree**

I confirmed in the installed code (`sklearn/manifold/_t_sne.py`, l. 1009 to 1011: "knn return the euclidean distance but we need it squared ... the method was derived using the euclidean method as in the input space") that the distance is squared. I did not rerun the Euclidean vs cosine comparison. Visual consequence: the sign of the Isomap B_NX cannot appear in Fig. 6 nor in Table IV as a finding; if the configuration is kept, it should be marked (for example with † and a note "sign not robust to the input metric") and kept out of the discussion of behaviour.

### 1.4 Reviewer A, Problem 4 (comparisons within the seed dispersion; SNS and r_dens out of the sensitivity table): **I agree**

It is the same finding as my C9.3. I add that the sensitivity JSON keeps only the mean, SD, minimum and maximum, not the per-seed values; to draw the five points (a recommendation to show raw data when n is small) `experiment.py` needs to record them. See 3, item R7.

### 1.5 Reviewer A, Problem 5 (r_dens depends on the neighbour set): **I agree**, and I join it with my C8

These are two independent problems of the same measure: (a) which neighbourhood defines the projected radius (A5) and (b) Pearson correlation over log radii, sensitive to a single ejected point (C8: the r_dens of GPT-2 t-SNE p=5 goes from 0.282 to 0.484 without "in"). The joint correction: report r_dens with Spearman, declare that R_K^Y uses the projected neighbours ("apparent density") and give the variant with original neighbours in a note.

### 1.6 Reviewer A, Problem 6 (R_NX(K) and AUC_lnK): **I agree**

I checked the definition in the source (Kraemer et al., R Journal 2018, Eq. 18 and 19: R_NX = ((n−1)Q_NX − K)/(n−1−K), 0 = random, 1 = perfect; AUC with K on a log scale, which "favors methods that preserve local distances"), https://journal.r-project.org/archive/2018/RJ-2018-039/RJ-2018-039.pdf .

I tested whether the advantage of UMAP over t-SNE p=30 at large K, which A uses to give H3 a rank-based reading, survives the sample of words: R_NX(K ≈ 100) UMAP − t-SNE p=30, 40 paired subsamples: Qwen +0.022 [+0.015, +0.031]; GPT-2 +0.009 [+0.002, +0.015]; Gemma +0.012 [+0.002, +0.023]; BERT +0.004 [−0.006, +0.017]. Robust in three models, not in BERT. This should be in the text on H3 with this caveat.

On the figure: R_NX(K) for K = 1..N−2 on a log axis is the standard representation of the framework (the package's own function `plot_R_NX` does this, according to the paper above). For t-SNE the seed bands can be computed on any machine (t-SNE is bit-for-bit identical even on AVX-512, README §12); for UMAP, only on the CI runner without AVX-512. See 3, item D1.

### 1.7 Reviewer A, Problem 7 (random baselines): **I agree with a reservation**

I agree that the tables need a null baseline and I reproduce A's numbers (`/tmp/rc/r2.py`, 20 repetitions): random orthogonal projection B_NX(10) = +0.005 to +0.007 (SD 0.003 to 0.004), Q_NX 0.045 to 0.050, M_T 0.55 to 0.56, ρ_D 0.07 to 0.11.

**Reservation 1 (B_NX).** The random orthogonal projection is not the "neutral" baseline of B_NX: a linear projection only collapses, it never tears, so it is intrusive by construction. A layout with no structure at all (i.i.d. Gaussian or uniform ball in 3D) gives B_NX(10) = 0.000 ± 0.002 to 0.003 in all four models, as expected from the symmetry of LT_K and UT_K in a uniform co-ranking. So the sentence proposed by A, "|B_NX| ≲ 0.01 is indistinguishable from a random projection", mixes two references. I propose two explicit references: (i) null without structure, range ±0.005 (2 SD) at K = 10, to decide "neutral"; (ii) random linear projection, +0.006 ± 0.003, as the reference for "typical linear behaviour". With this, Gemma UMAP (+0.005 at seed 42; −0.006 to +0.023 over the seeds) and GPT-2 UMAP at K ≤ 10 (−0.009 to +0.014) are neutral, and Isomap Gemma/BERT (+0.012) is above the null, but close to the linear reference, which reinforces not interpreting it (see 1.3).

**Reservation 2 (Silhouette).** A uses the random projection to conclude that "the inflation comes from the directions chosen by the algorithms, not from the reduction in dimension". This is true, but it does not answer Reviewer B's objection: the random projection also destroys neighbourhood cohesion (neighbourhood hit with K = 10: 0.36 to 0.38, against 0.77 to 0.84 in the original space and 0.33 by chance). It is a lower bound of structure, not a control for the scale compression that compresses the Silhouette in ℝ^d. A and B are both right and the solution is the same: compare spaces with a rank measure (1.9).

### 1.8 Reviewer A, Problems 8 to 12: **I agree**

P8 is my C10 (Silhouette with different metrics). P9: I agree that H1 is almost unfalsifiable; from the point of view of visualisation, the natural way to show H1 is a **rank map** (configurations × measures, cell = rank 1 to 5 within the model) with Kendall's τ between pairs of measures; see 3, item R3. P11: my hubness numbers (1.11) show that the decomposition by column is exactly where the loss of the hubs appears. P12.4 coincides with my C3.3.

### 1.9 Reviewer B, Problem 1 ("every projection inflates the separation" is an artefact of concentration): **I agree**

We reached the same conclusion independently (my C10 with neighbourhood hit K = 7; B with purity K = 10). I recomputed with K = 10 on the canonical layouts:

| Model | ℝ^d | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap | random orthogonal |
|---|---|---|---|---|---|---|---|
| Qwen | 0.830 | 0.800 | 0.805 | 0.808 | 0.870 | 0.818 | 0.361 |
| GPT-2 | 0.836 | 0.817 | 0.841 | 0.836 | 0.854 | 0.849 | 0.368 |
| Gemma 2 | 0.822 | 0.832 | 0.815 | 0.831 | 0.852 | 0.844 | 0.379 |
| BERT | 0.768 | 0.810 | 0.812 | 0.783 | 0.852 | 0.800 | 0.362 |

The ℝ^d, PCA and Isomap columns coincide with B's table; t-SNE and UMAP differ by up to 0.012 because B reprojected locally (UMAP is not bit for bit on this machine). I recommend that all new analyses use the layouts of the CI artefact, as the figures already do.

The only robust "inflation" of local cohesion is that of UMAP (+0.016 to +0.084). In BERT all projections increase the cohesion (0.768 in the original), which is consistent with BERT's strong hubness (1.11): hubs of another category contaminate neighbourhoods in the original and disappear in 3D. How it should appear: an NH(10) column in the unified table (my C15.6), with the ℝ^d row and the "random orthogonal" row, and the sentence of the Abstract reformulated (3, item M2).

### 1.10 Reviewer B, Problem 2 (frequency as a confounder): **I agree**, and I add an effect on per-token fidelity

I did not recompute ρ(PC1, ID) nor the matching by frequency; I accept B's numbers (their script in `scriptsB/`). Using the token ID as a proxy for frequency (the same approximation as B, also not verified by me for each tokenizer), I measured whether the **per-token fidelity** depends on frequency: neighbourhood preservation of each token (fraction of the original 10-NN kept in 3D) against log ID, Spearman (`/tmp/rc/r2.py`):

- BERT: −0.31 (PCA), −0.51 (t-SNE p5), −0.45 (p30), −0.50 (UMAP), −0.45 (Isomap). Rare words are systematically projected worse.
- Gemma 2: +0.02, +0.16, +0.18, +0.34, +0.06. The opposite, weaker.
- Qwen and GPT-2: −0.24 to +0.04.
- By contrast, the per-token B_NX,i has |ρ| ≤ 0.13 with log ID in all 20 configurations.

Two consequences for the paper. (a) The comparison between models (1.2) may be confounded by frequency: BERT's lower fidelity is concentrated in the rare words, and the sample has different frequencies per category (B2.1). (b) The per-token behaviour map (Fig. 2) is **not** a disguised frequency map, which is good news and should be said. How it should appear: see 3, item M6 (table by frequency tercile and scatter plot), and a "log token ID" colour mode in the viewer.

### 1.11 Reviewer B, Problem 5 (hubness and intrinsic dimension): **I agree with a reservation**

I reproduced the skewness of the k-occurrence (K = 10): Qwen 1.36, GPT-2 1.58, Gemma 5.21, BERT 6.85; largest BERT hub "disclosed" with 178. Source for the phenomenon: Radovanović et al., JMLR 11, 2010 ("this distribution becomes considerably skewed as dimensionality increases"), https://www.jmlr.org/papers/v11/radovanovic10a.html .

Reservation: the data do not support hubness as the explanation of BERT's lower M_T, and the right mechanism needs to be stated.

1. In **all** 20 projections the skewness drops to −0.19 to +0.37 and the largest k-occurrence lies between 18 and 24. Hubness is removed by any projection to 3D, so it does not discriminate between techniques.
2. The hubs lose almost all their entries: "disclosed" 178 → 0 (t-SNE p5), 5 (p30), 11 (UMAP), 3 (Isomap); Gemma "in" 135 → 6 to 20. This appears as missing neighbours (extrusions) in the **columns** of co-ranking, that is, in the decomposition by column that A suggests in Problem 11, and not in the per-row B_NX,i that the paper shows.
3. By row, tokens with high k-occurrence preserve their own neighbourhood **better**: ρ(preservation_i, k-occurrence) = +0.22 to +0.57 in 19 of the 20 configurations (Gemma UMAP +0.05). The badly projected ones are the anti-hubs, not the hubs.
4. Counterexample between models: GPT-2, with the best M_T, has more anti-hubs (10 tokens with k-occurrence 0) than BERT (7); Gemma has high hubness and intermediate M_T.

So I agree with B that it is descriptive, and I propose to reformulate the mechanism: "hubs of the original space lose almost all their in-links in every projection (BERT 'disclosed': 178 → 0 to 11), so hubness explains where missing neighbours concentrate, not which model projects best". Figure: see 3, item R5.

### 1.12 Reviewer B, Problems 3, 4, 6 to 9: **I agree**

P3 (mechanism of the PCA density inversion): I agree and it combines with A5: the inversion is one of **apparent** density, and B's mechanism (content words compressed near the origin of the subspace of the 3 PCs) is exactly what a figure of the distribution per category would show. The wrongly cited Fig. 7 (my C3.3, A12.4, B3) should be replaced by that figure (3, item M5). P4 (anisotropy with a citation of contextual representations): outside my area, I agree; table of descriptors of the original space (3, item R4). P6 (noise of the partition): I agree; in the viewer, tokens with `category_share` < 0.8 could get an outline. P7 to P9: I agree; low priority.

## 2. My points revised in the light of my colleagues

1. **C9.1 (ordering between models).** I extended the subsampling to Q_NX (1.2). The conclusion becomes stronger than in round 1: besides "GPT-2 most faithful" holding only for M_T in t-SNE p=30, the two measures disagree with a CI excluding zero in t-SNE p=5. I change the proposed correction: instead of rewriting the ranking, remove it from the Abstract and show the paired differences in a figure. With K scaled (8 in 350 words), the M_T CIs changed a little relative to round 1 (UMAP GPT-2 − Gemma: +0.004 [−0.003, +0.012], previously +0.001 [−0.006, +0.008]); the reading is the same.
2. **C9.4 (criterion of "close to zero" for BERT t-SNE p=5).** In round 1 I said that it would be negative in the five seeds. With the minimum and maximum of the JSON: at K = 10, BERT p=5 goes from −0.009 to +0.002 (includes zero), and at K = 5 from −0.003 to +0.008. Only at K = 20 is it negative in all five (−0.012 to −0.003). I withdraw the accusation of an asymmetric reading for K ≤ 10: "close to zero" is defensible there. I keep the request for an explicit criterion, now concrete: neutral if the interval of the seeds contains zero or if |mean| < 0.005 (2 SD of the null without structure, 1.7).
3. **C10 (Silhouette vs rank measure).** I unify with B1 using K = 10 (the main K of co-ranking) instead of K = 7. I correct a sentence of mine: at K = 10 t-SNE p=5 does not reduce the cohesion in GPT-2 (0.841 vs 0.836); the reduction holds for PCA and t-SNE in Qwen and for PCA in GPT-2. I add the random baseline (0.36 to 0.38) to the table.
4. **C8 (ejected point).** For SNS, the point loses importance because SNS should leave the decision on H3 anyway (1.1); the ejected point becomes the explanation of the instability of SNS. For r_dens it remains high priority (1.5). The request to quantify the artefact (how many points with radius > 3× p90 per model and seed) stands, because it also clips points in the figures (C7.2).
5. **C13 (figure of the central finding with uncertainty).** I extend it to a two-row figure, B_NX(K) and R_NX(K), with a band between seeds and a null band (3, item D1). It replaces Fig. 4 (C5) and incorporates A6.
6. **C11 and C12.** Kept without change: they are still present on `dev`. The reproduction of Gemma on the workstation improves the evidence of processor independence, but CI still does not fail when the numbers diverge.
7. **C1, C3, C7.** Kept. I add that all the new figures proposed below should be born with the encoding of C1 (Okabe-Ito, marker per technique, dashed line for t-SNE, direct label), otherwise the revision creates new figures with the same defect.

## 3. Final prioritised list

General rule for all new analyses: run them in a versioned script (for example `docs/review_analyses.py`) that reads the layouts of the CI artefact, writes a JSON in `results/` and is consumed by `docs/update_results.py`, as already happens with the tables. This keeps rule 1 and rule 9 of Sandve et al. (2013), https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003285 .

### MUST change before the defence

**M1. Ordering of models in the Abstract and in the Discussion** (A2, C9.1). Correction: remove "GPT-2 has the most faithful ... BERT ... the least" and write: "The ranking of models depends on the measure: trustworthiness and the overall quality Q_NX disagree under t-SNE (perplexity 5), and most pairwise differences lie within the variation over word samples. BERT is below Qwen 2.5 in Q_NX under t-SNE and UMAP." Decision rule declared in Section III-E: a difference is only reported as an ordering if the paired 95% CI by word subsampling excludes zero **and** |Δ mean| > 2 × the largest SD between seeds.
- New figure (D2): *forest plot* of paired differences. Rows = pairs of models (6), columns of panels = algorithm (t-SNE p5, p30, UMAP), two markers per row (M_T circle, Q_NX square), bar = 95% CI, vertical line at zero. It is the estimation form recommended instead of comparing point means (Ho et al., "estimation instead draws the analyst's attention to the question of 'How much?'", preprint at https://www.biorxiv.org/content/10.1101/377978v2.full ; title and authors not confirmed on the page opened).

**M2. "Every projection inflates category separation"** (B1, C10, A7, A8). Correction of the Abstract: "Projections inflate the global separation of the categories (Silhouette, Davies-Bouldin), whose values in the original space are compressed by distance concentration; local category coherence, already 0.77 to 0.84 in the original space (chance 0.33, random projection 0.36 to 0.38), changes by −0.03 to +0.08 and increases consistently only under UMAP."
- Table: an NH(10) column in the results table, with an "ℝ^d" row and a "random orthogonal projection (mean ± SD, 20)" row per model; Silhouette of the original space with the Euclidean chord as the main value and the cosine one in parentheses; relative contrast of the distances (SD/mean) in the ℝ^d row.
- Optional figure: *dot plot* per model, x axis = NH(10), one point per configuration, vertical line at the ℝ^d value and a grey band for the random projection.

**M3. H3 without SNS** (A1, C8). Correction: Discussion and Abstract according to A1 (text proposed by A), plus the BERT caveat in R_NX (1.6). Section II-E with the identity SNS = √(1 − c²).
- Table: replace the SNS column by the Pearson correlation of the distances r_D (keep ρ_D); SNS goes to the appendix with the three baselines (orthogonal 0.387 to 0.390; Gaussian 0.389 to 0.392; ball 0.346 to 0.348).

**M4. Uncertainty of the central finding and behaviour figure** (C13, A6, 1.7). Correction: replace Fig. 4 by a figure of 2 × 4 panels (D1). Top row: B_NX(K), K = 5..20 (or 1..50 if the loop is run), t-SNE p5, t-SNE p30, UMAP, line = mean of the 5 seeds, band = minimum to maximum of the seeds (with n = 5 this is more honest than ±1 SD), horizontal grey band = null without structure (±0.005 at K = 10, recomputed per K). Bottom row: R_NX(K), K = 1..436, log x axis, five techniques, band by word subsampling, AUC_lnK in the legend. One panel per model, the same order of models as in the tables (C15.2), colours and markers of C1. The caption defines "neutral" with the criterion of item 2 of Section 2.
- Table: AUC_lnK column in the main table.

**M5. PCA density inversion** (B3, A5, C3.3, C8). Correction: text "PCA inverts the apparent local density in three of the four models", r_dens with Spearman (Pearson in parentheses), B3's mechanism in one sentence, and the reference to the figure corrected.
- New figure: for Qwen and Gemma (or all four), *box/violin plots* of log R_10 per category, side by side "ℝ^d" and "PCA", with the individual points overlaid. It replaces the current support in Fig. 7, which is a single 3D view and of the wrong model.

**M6. Frequency as a covariate** (B2, 1.10). Minimum correction: subsection "Frequency as a covariate" with (a) B's numbers (ρ(PC1, ID), Silhouette with [log ID, length] only, purity after regressing out log ID and length) and (b) the dependence of per-token fidelity on frequency (BERT ρ ≈ −0.5; Gemma up to +0.34) and the independence of B_NX,i (|ρ| ≤ 0.13).
- New table: rows = model × log ID tercile (rare, medium, frequent), columns = mean preservation of the 10-NN and mean B_NX per tercile, for t-SNE p30 and UMAP.
- Figure (supplementary): scatter of preservation_i × log ID per model, colour by category, with a smoothed curve.

**M7. Honest projection figures** (C7). Correction: orthographic projection and constant radius in the static figures; a scale that contains all points or arrows at the edge with a count in the caption; `procrustes_rotation` with a determinant correction or the text "rotated or reflected". Without this, the density readings of the captions (Fig. 7) do not hold.

**M8. Palette and captions** (C1, C3). Correction: Okabe-Ito, marker per technique, t-SNE p5 and p30 with the same hue and distinct lightness, dashed line for t-SNE, direct label; a CVD simulation test in `update_results.py`. Caption of Fig. 1 rewritten; interface version equal to that of the title.

**M9. Verifiable reproducibility** (C11, C12). Correction: `shell: bash` in the comparison step, `--strict` with a tolerance declared in the paper (1e−6 for PCA, PCA-NC and Isomap; zero for t-SNE and UMAP on the runner without AVX-512), include `sensitivity_*`; Appendix A step 4 "with AVX2 and without AVX-512"; table notes with the commit that generated the numbers and "seeds {0, 1, 2, 3, 42}" in Table VII.

**M10. Sign of Isomap** (A3, 1.3, 1.7). Minimum correction: mark the Isomap B_NX with † ("not robust to the input metric; within the linear-projection reference") in the table and in Fig. 6, and remove the interpretation from the Discussion (l. 904). A's preferred correction (running with `metric="euclidean"`) is recommended (R1), because it changes the canonical numbers and requires redoing CI, figures and text.

### Recommended

- **R1.** `metric="euclidean"` in t-SNE and Isomap on the normalised vectors (A3), with a short cosine vs Euclidean robustness table.
- **R2.** Extended Table VII: Q_NX, DB, r_D, r_dens (Spearman), NH(10), mean ± SD and [min, max] (A4, C9.3). The JSON already has DB and SNS.
- **R3.** Testable H1 (A9): **rank map** (*heatmap*), rows = five configurations, columns = measures (M_T, Q_NX, AUC_lnK, ρ_D, r_D, NH(10), r_dens), cell = rank within the model, one panel per model, with Kendall's τ between Q_NX and ρ_D in the title of each panel.
- **R4.** Table of descriptors of the original space (B4, B5): d, TwoNN intrinsic dimension, participation ratio, norm of the mean vector, relative contrast of the distances, NH(10), k-occurrence skewness, largest hub, number of anti-hubs (Qwen 2, GPT-2 10, Gemma 3, BERT 7).
- **R5.** Hubness figure (B5, 1.11): histogram of the k-occurrence on a log y axis, original vs the five projections, one panel per model; in the text, the reformulated mechanism. In the viewer, the decomposition by column (A11) as a mode "times this token is a false / missing neighbour".
- **R6.** Baselines as code functions (`random_projection_baseline` and the i.i.d. layout) and exposed in the tables and figures, not only in the text (A7).
- **R7.** Record the per-seed values in `sensitivity_*.json` (today only mean, SD, min, max), so that the figures show the five points.
- **R8.** C2 (colours and shape in probing), C4 (recapture screens with the canonical layouts), C6 (final font size 9 pt), C14 (GIF with transition and orbit separated), C15 (wording).
- **R9.** Complete parameters (UMAP spectral init, `early_exaggeration`, etc.) in the parameter table (A10); "tied input/output" column in Table I (B7); a sentence on BERT using only the word table (B8).
- **R10.** Robustness of the partition (B6): repeat the main table without the forms with `category_share` < 0.8, one row per model with the difference.

### May remain as a declared limitation

- **L1.** UMAP does not reproduce bit for bit on processors with AVX-512 (already declared; with Gemma resolved, the sentence of Section VI-B is complete).
- **L2.** Five seeds estimate the SD roughly (CI of the SD from ~0.6× to ~2.9×); word subsampling evaluates fixed layouts, it does not reproject. Declare both things together with the decision rule of M1.
- **L3.** Token ID as a proxy for frequency in the training corpus, and the absence of a frequency-matched sample (B2d).
- **L4.** Four models: hubness, intrinsic dimension and anisotropy remain descriptive, without a causal claim about why one model projects better.
- **L5.** Lexical noise of the partition (majority class in the PTB), if R10 is not done.
- **L6.** Static figures show one view of a 3D layout; the measure is always computed in 3D (already declared; keep after M7).

## 4. Checks carried out in this round

1. `git log`, `git status` and `git diff c9be343 HEAD` on `dev`; reading of `experiment.yml` l. 99 and `DOCS.tex` l. 46, 705, 768, 852, 1006 to 1014, 1065.
2. `/tmp/rc/r2.py`: for the four models, baselines (20 random orthogonal projections, 20 i.i.d. Gaussians, 20 uniform balls) of B_NX(10), Q_NX, M_T, SNS, ρ_D and NH(10); original k-occurrence and in the 20 canonical layouts; fate of the three largest hubs; Spearman of the per-token preservation and of B_NX,i with log ID and with k-occurrence; original and projected NH(10).
3. `/tmp/rc/r2b.py`: anti-hubs; paired word subsampling (100 × 80%, K = 8) for ΔQ_NX and ΔM_T between pairs of models in t-SNE p5, p30 and UMAP; ΔR_NX(K ≈ 100) UMAP − t-SNE p30 (40 subsamples, K = 80).
4. `/tmp/rc/r2c.py`: identity SNS = √(1 − c²) and approximation by CV_δ in six configurations.
5. Reading of the mean, SD, minimum and maximum of B_NX per K in `results/sensitivity_c2416895b599.json`.
6. Reading of `sklearn/manifold/_t_sne.py` (l. 940 to 945 and 1009 to 1011) in the installed environment.
7. Sources opened in this round: Kraemer et al. 2018 (R Journal, PDF); Radovanović et al. 2010 (JMLR page); bioRxiv preprint on estimation plots (text opened, title and authors not confirmed on the page). The other sources cited were opened in round 1 (by me or by my colleagues, as indicated in each review).
8. I did not rerun t-SNE, UMAP or Isomap; I did not verify the effect of `metric="euclidean"` (A's number) nor ρ(PC1, ID) and the regression control (B's numbers).

## 5. Recommendation after the discussion

I maintain **major revisions**. The three reviewers converge on three points that affect the Abstract: H3 supported by SNS (A1, confirmed), "every projection inflates the separation" (B1, C10, independent convergence) and the ordering of models (A2, C9, now with evidence that neither M_T nor Q_NX supports a single ranking). The three corrections use data and layouts that already exist. The central finding on the sign of the t-SNE B_NX withstands everything the three of us tested (seeds, input metric, null without structure: p=30 lies from −0.018 to −0.043, far outside the ±0.005 range), and should be presented with the uncertainty figure proposed in M4.

Items of the user's memory used: none.
