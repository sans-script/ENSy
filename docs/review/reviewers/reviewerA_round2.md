# Peer review, Reviewer A (round 2): discussion with Reviewers B and C

**Expertise:** quality evaluation of dimensionality reduction (co-ranking, T&C, LCMC, R_NX, stress, distance correlation, density) and the algorithms PCA, t-SNE, UMAP and Isomap.

**Material:** my round 1 notes (`reviewerA_round1.md`), `reviewerB_round1.md`, `reviewerC_round1.md`; repository at `/home/claude/ensy`, now on the `dev` branch (commit c5b40dc); canonical layouts `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`; embeddings `/mnt/user-data/uploads/embeddings/*.npy`. Nothing in `/home/claude/ensy` was changed. New scripts in `/tmp/revA2/` (`r2.py`, `r3.py`, `r4.py`), run with `/home/claude/venv/bin/python -I`.

## 0. What changed between `production` (c9be343) and `dev` (c5b40dc)

`git diff c9be343 HEAD --stat`: only `README.md`, `docs/AUDIT.md`, `ensy/models.py` (Hugging Face token for downloads) and 7 lines of `docs/DOCS.tex` (l. 1009 to 1015: Gemma 2 has now also been reproduced on the i9-13900K). No claim criticised in the three reviews was changed. The line references of round 1 remain valid up to l. 1008; after that, they shift one line up. Appendix A (l. 1064 to 1066) still says "processors with AVX2, the package fixes the kernels that t-SNE and UMAP need to match bit for bit", so C12 still stands.

## 1. Position on my colleagues' points

### 1.1 Separation of the categories: B1 and C10 (overlap with my Problems 7 and 8)

**I agree with a reservation.** B and C show, with rank measures (purity of the 10-NN in B; *neighbourhood hit* with K=7 in C), that the categories are already locally cohesive in the original space (0.77 to 0.85, against 1/3 by chance). The two tables agree with each other and with what I recomputed (original 10-NN purity: 0.830 / 0.836 / 0.822 / 0.768, identical to B's). The relative contrast of the distances that B measures (0.036 to 0.058) is exactly the CV I used in my Problem 1: three reviewers, by different paths, reached the same diagnosis of distance concentration.

The reservation: B writes that the separation "is largely produced by the projection" **does not hold** and that the inflation is "largely an artefact". That goes too far in the opposite direction. The Silhouette mixes two things: the scale (compressed by the concentration) and the order (who is closer to whom). To separate the two, I computed a **global, rank-based, scale-free** measure: the probability that a pair from the same category is closer than a pair from different categories (Mann-Whitney AUC between within- and between-category distances; 0.5 = chance). It is comparable between ℝ^d and 3D because it does not depend on the scale of the distances (`/tmp/revA2/r2.py`):

| Model | ℝ^d | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap | random orthogonal projection (20) |
|---|---|---|---|---|---|---|---|
| Qwen | 0.693 | 0.700 | 0.784 | 0.757 | 0.870 | 0.824 | 0.513 ± 0.006 |
| GPT-2 | 0.687 | 0.745 | 0.783 | 0.775 | 0.833 | 0.836 | 0.521 ± 0.012 |
| Gemma 2 | 0.703 | 0.761 | 0.781 | 0.789 | 0.840 | 0.794 | 0.521 ± 0.015 |
| BERT | 0.656 | 0.701 | 0.744 | 0.723 | 0.799 | 0.695 | 0.518 ± 0.012 |

10-NN purity of the random projections: 0.358 to 0.374 (chance 0.333).

Joint reading, which in my view is the correct consensus position:
1. **Locally** (neighbourhood), the projections barely change the cohesion of the categories (−0.03 to +0.08; B and C).
2. **Globally**, the separation does increase, even with a scale-free measure, in 19 of the 20 configurations (Qwen PCA ties: 0.700 vs 0.693; BERT Isomap rises a little: 0.695 vs 0.656). The increase is large in UMAP (+0.13 to +0.18) and moderate in PCA (+0.01 to +0.06).
3. **It is not an effect of reducing the dimension**: random projections to 3D bring both measures down to almost chance (my Problem 7, now with purity and AUC too).
4. The **size** of the inflation reported by the Silhouette (from 0.03 to 0.15 to 0.40, a factor of 5 to 10) is exaggerated by the distance concentration in the original. The rank AUC rises by a much smaller factor.

Therefore the sentence of the Abstract should be qualified, not inverted. My Problem 8 (Silhouette with cosine in the original and Euclidean in the projection) is subsumed by this point: C confirmed my Euclidean numbers (0.016 / 0.026 / 0.023 / 0.014), but the incompatibility of metric is secondary to the incompatibility of scale. I withdraw it as an isolated problem (see Section 2).

### 1.2 Frequency as a confounder: B2

**I agree.** It is the most likely objection of an NLP member of the examination panel, and the control that B did (purity 0.82 to 0.86 after regressing out log ID and length; Silhouette ≈ 0 with frequency and length only) is good news that needs to be in the paper. I add the reading from the evaluation side: the **per-token** fidelity (fraction of the original 10-NN preserved) barely depends on frequency in Qwen, GPT-2 and Gemma 2 (|ρ| with log ID ≤ 0.34, generally ≤ 0.2), but it does depend on it in BERT (ρ = −0.45 to −0.51 with log ID in t-SNE, t-SNE p30, UMAP and Isomap): in BERT, the rare tokens are the badly projected ones. This connects B2 to B5 (BERT's hubs are rare words; see 1.5). Reservation: the ID as a proxy for frequency is an approximation, as B declares; the correlation with the PTB frequency (`frequency` in the JSON) gives the same sign in BERT (ρ = +0.20 to +0.33), but the PTB is a sample of 100 thousand tokens from one genre.

### 1.3 Mechanism of the PCA density inversion: B3 (overlap with my Problem 5)

**I agree, and the two points complement each other.** My Problem 5 showed that the sign of the PCA r_dens depends on where the projected radius is measured (neighbours of the layout itself: −0.39 to −0.55 in three models; original neighbours: +0.03 to +0.69). B's mechanism (the 3 PCs capture twice the variance of the function words, which are the frequent ones) explains the first variant: the content words, with variance outside these axes, collapse near the origin of the subspace and **look** dense. The correct sentence is "PCA inverts the **apparent** density", with B's mechanism and the original-neighbours variant in a note. B, C and I pointed out independently that the paragraph speaks of Qwen and refers to the Gemma 2 figure (l. 945 to 948): unanimous consensus, trivial correction.

### 1.4 Anisotropy, centring and normalisation: B4 (overlap with my Problem 3)

**I agree, and I reinforce it with a new piece of evidence that I consider the most important finding of this round.** B observes that L2 normalisation does not remove the common component (centring does) and that the mean vector of the unit vectors has norm 0.22 (Qwen), 0.27 (Gemma 2), 0.48 (BERT) and 0.51 (GPT-2). The methodological consequence that is missing: **cosine is not invariant to translation**. Since ENSy uses cosine on **uncentred** vectors both for the reference (the ranks ρ_ij of co-ranking) and inside t-SNE, UMAP and Isomap, the common component enters the neighbourhoods. I measured (`r2.py`, `r3.py`, `r4.py`):

- **Overlap of the reference 10-NN** without and with centring (followed by renormalisation): 0.923 (Qwen), 0.854 (GPT-2), 0.779 (Gemma 2), **0.711 (BERT)**. In BERT, 29% of the reference neighbourhoods change.
- **Hubness** (skewness of the k-occurrence, K=10): BERT 6.85 → **1.58** (largest hub 178 → 37); Gemma 2 5.21 → 3.34; GPT-2 1.58 → 1.60; Qwen 1.36 → 2.65. Centring undoes BERT's hubs.
- **Projections redone on centred data** (t-SNE and Isomap reproduce the canonical run on this machine; UMAP here is not bit-for-bit identical because of AVX-512, so its values are indicative), evaluated against the centred reference, K=10:

| Model | t-SNE p5 M_T / Q_NX / B_NX | t-SNE p30 M_T / Q_NX / B_NX | UMAP M_T / Q_NX (indicative) | Isomap B_NX |
|---|---|---|---|---|
| Qwen | 0.886 / 0.484 / +0.008 (canonical 0.880 / 0.481 / +0.013) | 0.884 / 0.479 / −0.041 (0.885 / 0.472 / −0.036) | 0.910 / 0.494 (0.899 / 0.486) | +0.037 (+0.028) |
| GPT-2 | 0.909 / 0.479 / +0.013 (0.896 / 0.444 / +0.015) | 0.926 / 0.521 / −0.051 (0.912 / 0.491 / −0.032) | 0.943 / 0.514 (0.917 / 0.474) | +0.026 (+0.008) |
| Gemma 2 | 0.897 / 0.448 / +0.024 (0.885 / 0.438 / +0.024) | 0.918 / 0.449 / −0.032 (0.899 / 0.426 / −0.040) | 0.924 / 0.458 (0.911 / 0.428) | +0.006 (+0.012) |
| BERT | **0.902 / 0.479 / +0.006** (0.877 / 0.433 / −0.006) | **0.917 / 0.502 / −0.040** (0.876 / 0.416 / −0.046) | **0.919 / 0.489** (0.895 / 0.425) | +0.018 (+0.012) |

Consequences:
1. **The central finding survives and becomes even cleaner**: the B_NX of t-SNE p5 is positive in all four models (the BERT exception disappears) and that of p30 is negative in all four.
2. **The finding "BERT is the least faithful" does not survive**: with centred data, BERT moves ahead of Qwen in M_T and Q_NX in t-SNE p30 (0.917 vs 0.884; 0.502 vs 0.479) and ties with Gemma 2 and Qwen in UMAP. BERT's lower fidelity in the paper is, to a large extent, produced by the hubs that the common component creates (see 1.5), not by an intrinsic property of the geometry of the words.
3. This joins B4, B5, my Problem 2 and C9 into a single point: the ordering between models depends on a preprocessing choice that the paper does not discuss.

I am not saying that the paper should start centring; not centring is defensible (it is the space the model uses, and uncentred cosine is common practice). But the choice needs to be declared and the robustness reported, because it changes one of the three conclusions of the Abstract. Source for "centring reduces hubs" in text similarities: Suzuki, Hara, Shimbo, Saerens, Fukumizu, "Centering Similarity Measures to Reduce Hubs", EMNLP 2013, pp. 613 to 623, https://aclanthology.org/D13-1058/ (I opened the record page: authors, venue and pages checked; full text **not verified** in this round, because I reached the web access limit; the effect on BERT was measured by me, above).

### 1.5 Hubness: B5 (overlap with my Problem 11)

**I agree, and I reinforce it with a measure of impact.** B showed BERT's hubs (`disclosed` in 178 10-NN lists, `expects` in 176) and made the correct reservation that, with 4 models, causality is not tested. I measured what these hubs do to the co-ranking metrics (`r2.py`):
- **In 3D, no point appears in more than 24 10-NN lists** in any of the 20 projections (maximum observed 18 to 24). BERT's hubs drop to 0 to 19 occurrences. Hence, by construction, most of the neighbourhoods they were in become "missing neighbour".
- **Fraction of missing neighbours** (original neighbour outside the projected 10-NN) attributable to the 5 largest hubs (1.1% of the tokens): BERT 16% to 24%, Gemma 2 11% to 15%, GPT-2 and Qwen 4% to 7%.
- The intervention of item 1.4 (centring) undoes BERT's hubs and with them the fidelity deficit. This is not causal proof, but it is stronger than a correlation across 4 models: it is a manipulation of the same space with the predicted effect.

This also strengthens my Problem 11: B_NX,i describes the neighbourhood **of token i** and does not see a hub, which is the intruding/missing token in the neighbourhoods of others. The decomposition by column (original vs. projected k-occurrence) is exactly what the viewer would need to show the user "this word was close to 178 others and the layout cannot keep that".

### 1.6 B6 (lexical noise), B7 (shared weights), B8 (BERT word table only), B9 (wording)

- **B6: I agree**, low priority; reporting the minimum `category_share` and a replica without the ambiguous forms is cheap.
- **B7: I agree** that the "tied input/output" column should appear in Table I. I could not verify Gemma 2 and BERT (Hugging Face access blocked in this session and web limit reached): **not verified**.
- **B8: I agree**; one sentence.
- **B9: I agree** with (a), checked in the JSON (PCA r_dens in BERT = +0.143); with (b); and with (c), "the oldest decoder" is correct independently of the exact number of parameters of BERT base, which I did not recheck.

### 1.7 Figures: C1 to C7

- **C1 (palette of the curves): I agree, high priority.** I checked the CIELAB lightness of the colours of `docs/update_results.py` l. 117: t-SNE p5 `#d73a49` L* = 49.4; t-SNE p30 `#22863a` L* = 49.1. In grey the two lines that support the main finding are the same. C's correction (different marker and line style, the same hue with distinct lightness for the two perplexities) is the right one.
- **C2: I agree**, medium priority, outside my expertise.
- **C3: I agree**, high. C's item 3 (Fig. 7 is Gemma) is the same as my 12.4 and B3.
- **C4: I agree.** A difference of 0.013 in B_NX, 2.6 times the deviation between seeds, is not "slightly". This also affects my area: a reader who looks at Fig. 1 reads B_NX = +0.019 for a layout whose canonical value is +0.032.
- **C5: I agree**: Fig. 4 should give way to the figure of B_NX(K) and R_NX(K) with a seed band (my Problem 6 and C13; see 1.9).
- **C6: I agree.**
- **C7: I agree with a reservation.** Perspective and depth-dependent radius are real problems in the static figures, above all because the captions make density readings ("evenly filled ball"); that part is high. The Procrustes reflection (det = −1) changes no measure (orthogonal transformations preserve all distances), and the code itself already documents this (`docs/make_projection_gif.py` l. 65: "rotation or reflection"); only the text (DOCS.tex l. 794) says "rotated". It is a wording issue, low priority.

### 1.8 SNS and the ejected token: C8 (strong overlap with my Problem 1)

**I agree entirely, and the two points are the same cause seen from different sides.** I reproduced C's numbers with the canonical layouts: GPT-2 t-SNE p5, token 354 at 6.2 p90 radii from the median, SNS 0.455 → 0.363 without it; BERT t-SNE p5, token 4 at 6.1 p90 radii, SNS 0.469 → 0.390. By the identity of round 1 (SNS = √(1 − c²), with c the uncentred cosine between the distance vectors), a single distant point increases the CV of the projected distances and dominates c. For r_dens, I computed the Spearman version in the 20 configurations: it differs from the Pearson one by less than 0.05 in almost all, except exactly in the cells with an ejected point (GPT-2 t-SNE p5: Pearson 0.282, Spearman 0.464; BERT t-SNE p5: 0.145 vs 0.305) and in Gemma t-SNE (0.491 vs 0.367) and t-SNE p30 (0.597 vs 0.470). Common conclusion: SNS and Pearson r_dens are the two fragile measures of the set; the rank ones (M_T, M_C, Q_NX, B_NX, ρ_D) are not.

### 1.9 Descriptive statistics: C9 (overlap with my Problems 2, 4 and 6)

**I agree.** C did paired token subsampling for M_T; I repeated it for Q_NX, which is the measure on which I based my Problem 2 (`r3.py --boot`, 100 subsamples of 80% without replacement, the same subsample in the four models, canonical layouts fixed, K=10; 95% percentile CI of the differences):

| Configuration | Qwen − GPT-2 | GPT-2 − Gemma 2 | Gemma 2 − BERT | Qwen − BERT |
|---|---|---|---|---|
| t-SNE p5 | +0.026 [+0.014, +0.041] | +0.011 [−0.002, +0.021] | +0.013 [−0.009, +0.029] | +0.051 [+0.033, +0.066] |
| t-SNE p30 | −0.025 [−0.040, −0.012] | +0.063 [+0.050, +0.079] | +0.018 [−0.003, +0.037] | +0.056 [+0.040, +0.073] |
| UMAP | +0.002 [−0.010, +0.016] | +0.048 [+0.034, +0.065] | +0.016 [−0.007, +0.036] | +0.066 [+0.050, +0.082] |

This **adjusts** my Problem 2: "Qwen leads in Q_NX" holds for t-SNE p5, but in UMAP Qwen and GPT-2 tie. What is robust to the sample of words: GPT-2 leads in t-SNE p30 by any measure; Qwen and GPT-2 beat Gemma 2 and BERT in Q_NX; Gemma 2 and BERT cannot be distinguished. Added to item 1.4, not even this last point is robust to preprocessing. On the dependence on K pointed out by C (UMAP only leads M_T from K=10 on): I checked it in the JSON (K=5: t-SNE p30 0.945 / 0.957 / 0.943 / 0.929 against UMAP 0.931 / 0.937 / 0.934 / 0.928), and this is the same phenomenon that my Problem 6 shows with R_NX(K) at large K. The two things fit in a single figure (C13 + my Problem 6): B_NX(K) and R_NX(K) in log K, with a ±1 SD band between seeds, one panel per model.

### 1.10 Reproducibility: C11 to C15

- **C11: I agree, high.** I checked `.github/workflows/experiment.yml` l. 94 to 103 (`python -m ensy.compare "$ref" "$f" --markdown | tee -a ...`, without `--strict`, without `shell: bash`, only `main_*` and `ablation_*`) and `ensy/compare.py` l. 72 (`if args.strict and worst > args.tol`). The step never fails. For someone who evaluates metrics, a comparison that does not fail is not an acceptance test.
- **C12: I agree**; the text of Appendix A remains the same on `dev` (l. 1065 to 1066).
- **C13: I agree** (see 1.9).
- **C14 and C15: I agree**, low priority. I add to C15.6 that, if Tables IV and VI are merged, it is worth including Q_NX and the rank AUC of Section 1.1 in the same row.

## 2. Revision of my own points

| Round 1 point | Decision | Reason |
|---|---|---|
| P1. SNS uninformative; H3 "not their proportions" is an artefact | **Reinforce** | C8 reaches the same result from the side of the ejected token; B measures the same CV (0.036 to 0.058). Three independent pieces of evidence. |
| P2. "GPT-2 most faithful" holds only for M_T | **Adjust** | The subsampling (1.9) shows that Qwen > GPT-2 in Q_NX is robust in t-SNE p5, but in UMAP it is a tie. And item 1.4 shows that "BERT the least" depends on centring. The correction of the Abstract changes (see 3.1, item 3). |
| P3. `metric="cosine"` inside t-SNE and Isomap | **Keep and extend** | It joins B4 in a single table of robustness to preprocessing (metric and centring). The sign of the Isomap B_NX remains not robust: it flips with the metric (round 1) and changes magnitude with centring (Gemma +0.012 → +0.006; GPT-2 +0.008 → +0.026). |
| P4. Comparisons within the dispersion between seeds | **Merge with C9** | Same correction: columns in Table VII and an explicit ordering rule. |
| P5. Sign of the PCA r_dens depends on the neighbour set | **Keep, complemented by B3** | B gives the mechanism; I give the qualification ("apparent density"). I add: also report r_dens by Spearman (C8). |
| P6. R_NX(K) and AUC_lnK | **Merge with C13 and C5** | One figure replaces Fig. 4. |
| P7. Null baselines | **Reinforce** | Now with 10-NN purity (0.36 to 0.37) and rank AUC (0.51 to 0.52) for random projections; this is what allows saying that the measured global separation comes from the choices of the algorithms. |
| P8. Silhouette with different metrics in the two spaces | **Withdraw as an isolated point** | Subsumed by B1/C10: the main problem is the scale, not the metric. It remains as a detail within correction 3.1, item 2. |
| P9. H1 almost unfalsifiable | **Keep, low priority** | No colleague disagreed; acceptable as a declared limitation if it is not reformulated. |
| P10. Initialisation and parameters not written out | **Keep, low priority** | |
| P11. B_NX,i only by row | **Reinforce (medium)** | B5 and item 1.5 show that the phenomenon the row decomposition does not see (hubs) is precisely what explains BERT. |
| P12. Wording and citations | **Keep**; 12.4 is a consensus of all three | |

## 3. Final prioritised list (my consensus proposal)

### 3.1 MUST change before the defence

1. **H3 and SNS** (my P1, C8). Abstract l. 74 to 76 and Discussion l. 936 to 941. Remove "but not their proportions". Proposed text for the Abstract: "UMAP separates the categories best and keeps the rank order and the linear correlation of the distances better than t-SNE at perplexity 30 in three of the four models; the scale-normalised stress cannot decide this on these data, because the original distances are concentrated (coefficient of variation below 0.06) and random layouts reach the same stress." In Section II-E, add the identity SNS = √(1 − c²). Code: `distance_pearson` in `quality.global_structure` (snippet from round 1).

2. **"Every projection inflates category separation"** (B1, C10, my P7 and P8). Abstract l. 68 to 70, Discussion l. 891 to 897 and l. 934 to 935. Proposed text: "Second, projections inflate the global separation of the linguistic categories (Silhouette, DB) far more than they change their local coherence: the categories are already coherent among nearest neighbours in the original space (80% to 84% of the 10 nearest neighbours share the category, against 33% by chance), and a scale-free rank measure of separation rises moderately (from 0.66 to 0.70 in the original space to 0.70 to 0.87), most in UMAP." Analysis: add to Table V (or to a new table) the 10-NN purity and the within/between rank AUC in ℝ^d, in the five projections and in a random projection. Minimal code:
   ```python
   from scipy.stats import rankdata
   def separation_auc(D, labels):
       """P(within-category pair closer than between-category pair); 0.5 = chance, scale-free."""
       iu = np.triu_indices(len(labels), 1)
       w = (labels[:, None] == labels[None, :])[iu]
       r = rankdata(D[iu]); n1, n0 = w.sum(), (~w).sum()
       return 1 - (r[w].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

   def knn_purity(D, labels, K=10):
       D = D.copy(); np.fill_diagonal(D, np.inf)
       nn = np.argsort(D, axis=1, kind="stable")[:, :K]
       return float((labels[nn] == labels[:, None]).mean())
   ```

3. **Ordering between models** (my adjusted P2, C9, B5, item 1.4). Abstract l. 70 to 72 and Discussion l. 906 to 913. Proposed text: "Third, how faithfully a model's input-embedding space can be projected depends on the measure, the projection and the preprocessing: GPT-2 has the highest trustworthiness and overall quality under t-SNE at perplexity 30; under UMAP and t-SNE at perplexity 5 the leading model changes with the measure; and BERT's lower faithfulness is tied to strong hubs (one word is among the 10 nearest neighbours of 178 of the 438 words) that centring the vectors removes." Replace "the oldest and smallest" by "the oldest decoder" (B9c).

4. **Declare and test the preprocessing** (B4, my P3, item 1.4). Section II-A, l. 168 to 173: replace "Normalisation does not remove the anisotropy ... it only makes cosine and Euclidean neighbourhoods coincide" by B4's text and add: "Cosine similarity is not invariant to translation, so the common direction shapes both the reference neighbourhoods and the projections; centring changes 8% (Qwen) to 29% (BERT) of the reference 10-NN sets. Table X reports the main measures with centred vectors and with the Euclidean metric inside t-SNE and Isomap." Code: an option `centre: bool` in `experiment.run_config` (`X = l2_normalise(X); if centre: X = l2_normalise(X - X.mean(0))`), applied at the same time to the reference and to the projection, and a short robustness table (M_T, Q_NX, B_NX at K=10 for t-SNE p5, p30, UMAP and Isomap; canonical, centred, Euclidean). This is high priority because it changes a conclusion of the Abstract; the cost is one run of the pipeline.

5. **Complete sensitivity Table VII and ordering rule** (my P4, C9). Add Q_NX, SNS, DB and r_dens (the data are already in `results/sensitivity_c2416895b599.json`); declare in the protocol: "an ordering is reported only when the two means differ by more than twice the larger SD across seeds and the paired token-subsample interval excludes zero". Apply it to the text: l. 899 ("UMAP reaches the highest trustworthiness in every model for K ≥ 10; at K = 5 t-SNE at perplexity 30 is higher"); Abstract ("better than t-SNE at perplexity 30").

6. **r_dens and cells with an ejected point** (C8, my P1). Also report r_dens by Spearman (or only by Spearman) and mark in Table VI the t-SNE p5 cells of GPT-2 and BERT, with the value without the ejected point. In the Discussion (l. 886 to 889), replace "occasionally" by numbers (how many points with radius > 3 × p90 per model and seed).

7. **Legible figure of the central finding** (C1). `docs/update_results.py` l. 117 and l. 138: distinct markers and line styles per technique; t-SNE p5 and p30 in the same hue with very different lightness.

8. **Wrong references and captions** (C3, B3, my 12.4). Fig. 7 cited for Qwen (l. 947); caption of Fig. 1 ("curves" and "true, false and missing neighbours" that the figure does not show); interface version in the screenshot.

9. **CI that does not fail** (C11). `.github/workflows/experiment.yml` l. 94 to 103: `shell: bash`, `--strict` with a tolerance declared per algorithm, and include `sensitivity_*`. In the text (Section III-E), say what happens when the comparison fails. Appendix A l. 1065: "with AVX2 and without AVX-512" (C12).

### 3.2 Recommended

1. **Figure B_NX(K) and R_NX(K)** in log K, K = 1 to N−2, with a seed band, one panel per model, replacing Fig. 4 (my P6, C5, C13); AUC_lnK column in Table IV.
2. **Descriptors of the original space** (B5): d, intrinsic dimension, norm of the mean vector, skewness of the k-occurrence and largest hub, with and without centring; plus the fraction of missing neighbours attributable to the 5 largest hubs (item 1.5).
3. **Frequency as a covariate** (B2): ρ(PC1, ID), control by regression, and per-token fidelity vs. log ID (item 1.2).
4. **Mechanism of the density inversion** (B3, my P5): "apparent density", fraction of the variance per category in the 3 PCs, a note with the original-neighbours variant; say that densMAP reports R² and ENSy reports r.
5. **Random baselines** in one row per model in Tables IV and VI (my P7), including the |B_NX| ≈ 0.006 to 0.009 of a projection without structure.
6. **Orthographic static figures**, constant radius, count of points outside the frame (C7 a, b); "rotated or reflected" at l. 794.
7. **Hubs in the viewer** (my P11): original vs. projected k-occurrence per token.
8. **Token subsampling** for the comparisons between models (C9, item 1.9).
9. Initialisation parameters and other defaults in Table III (my P10); "tied input/output" column in Table I (B7); a sentence on BERT's word table (B8); probing palette (C2); recapture of screenshots from the canonical layouts (C4); legibility at final size (C6).

### 3.3 May remain as a declared limitation

1. Reference partition as an "approximation of the dominant class" in the PTB, with lexical noise and heterogeneous function subclasses (B6), and the token ID as an imperfect proxy for frequency (B2).
2. With four models, any relation between properties of the space (hubness, intrinsic dimension) and fidelity is descriptive (B5), even with the evidence from centring.
3. Five seeds give a rough estimate of the deviation (C9.5); sufficient for the signs of the t-SNE B_NX, not for fine differences.
4. UMAP bit for bit only on processors without AVX-512 (already declared; keep).
5. A single static view per 3D layout (C7 d) and the animation (C14), provided the figures are not used to claim density without a number.
6. H1 as a descriptive hypothesis, if it is not reformulated with Kendall's τ between orderings (my P9).
7. Use of only BERT's *word embeddings* table (B8), as a choice for comparability.

## 4. Checks carried out in this round

1. `git diff c9be343 HEAD --stat` and diff of `docs/DOCS.tex` (Section 0).
2. `r2.py`: within/between-category rank AUC and 10-NN purity in ℝ^d, in the 20 canonical projections and in 20 random orthogonal projections per model; overlap of the 10-NN without and with centring; co-ranking metrics of the canonical layouts against the centred reference; k-occurrence and hubs in the original and in 3D; fraction of missing neighbours attributable to the 5 largest hubs; Spearman's ρ between per-token fidelity and log ID / log PTB frequency; r_dens by Pearson and Spearman (the Pearson values reproduce the canonical run in all 20 configurations).
3. `r3.py --centre`: t-SNE p5, p30 and Isomap redone with `ensy.projection.project` on centred and renormalised vectors, evaluated against the centred reference.
4. `r3.py --boot`: 100 paired subsamples of 80% of the tokens, Q_NX(10) of t-SNE p5, p30 and UMAP, differences between models with 95% percentile CI.
5. `r4.py`: skewness of the k-occurrence with and without centring; UMAP on centred data (indicative, machine with AVX-512).
6. Check of the numbers of C8 (SNS with and without the ejected point) and of C9.2 (M_T per K in the canonical JSON); lightness L* of the colours of the curves (C1); reading of `.github/workflows/experiment.yml` l. 94 to 103, `ensy/compare.py` l. 72 and `docs/make_projection_gif.py` l. 64 to 67.

**Sources opened in this round:** ACL record page of Suzuki et al. 2013, https://aclanthology.org/D13-1058/ (metadata; full text not verified because of the access limit). The other sources cited are those of round 1, opened by me (Lee and Verleysen 2009; Smelser et al.; Kobak and Linderman; van der Maaten and Hinton; McInnes et al.; densMAP; Kraemer et al.) or by my colleagues, with URLs in their reviews (Beyer et al. 1999, Mu and Viswanath 2018, Gao et al. 2019, Radovanović et al. 2010, Espadoto et al. 2021, IEEE Author Center, GitHub Docs); I did not reopen them.

## 5. Recommendation

**Major revisions**, maintained. The discussion round strengthened the central finding (the sign of the t-SNE B_NX follows the perplexity, now also on the centred data, in all four models) and the instrumental contribution. At the same time, it showed that the other two conclusions of the Abstract need to be rewritten: the inflation of separation is real on the global scale, but exaggerated by the Silhouette and absent on the local scale; and the ordering between models, in particular BERT as the least faithful, depends on the measure, the sample of words and centring, which undoes BERT's hubs. All the corrections of Section 3.1 are of text, of tables or of an additional run of the pipeline; none requires redoing the main experiment.
