# Report of the simulated peer review (ENSy)

> **Status.** This report concerns version 2.2.0 and an earlier model set
> (decoders and encoders, N = 438). The decisions taken on it are in
> [`ROUND3_CONSENSUS.md`](ROUND3_CONSENSUS.md); the review of the current
> version (six tied causal Transformers, N = 432) is in
> [`ROUND4_SIX_MODELS.md`](ROUND4_SIX_MODELS.md).

Three expert reviewers, simulated by independent agents,
reviewed the paper (version 2.2.0, commit c9be343) and the code in two
rounds: an independent review and a discussion in which each one read,
contested and incorporated the points of the other two. The rules were those of an
IEEE conference review: point to the exact passage, cite an open public
source, distinguish error from weakness and from suggestion, and verify numbers
by running code on the embeddings. The full texts are in
[`reviewers/`](reviewers/).

## 1. Reviewers

| Reviewer | Expertise | Recommendation (rounds 1 and 2) |
|---|---|---|
| A | Evaluation of dimensionality reduction (co-ranking, trustworthiness, R_NX, stress, densMAP) | Major revisions |
| B | Geometry of language model embeddings (anisotropy, hubs, frequency, tokenisation) | Major revisions |
| C | Scientific visualisation, descriptive statistics and reproducibility | Major revisions |

All three confirmed, by recomputing from the embeddings, that the
co-ranking implementation is correct (formulas checked against Lee and
Verleysen 2009, with the U_N/U_X name swap of the 2008 version, and the
α* error in the preprint by Smelser et al.).

## 2. Points of consensus after the discussion

| # | Problem | Who raised it | Consensus | What changed |
|---|---|---|---|---|
| 1 | SNS measures only the uniformity of the projected distances: with concentrated original distances, its optimum is √(1 − c²); random projections give 0.383 to 0.392 | A (round 1), confirmed by B and C | Remove SNS from the conclusions | H3 reread through r_D, ρ_D and R_NX; SNS kept with the baseline and the explanation |
| 2 | "Every projection inflates the separation" came from incomparable Silhouettes | B, C; A with a reservation | Global separation increases (rank AUC), local coherence barely changes; the Silhouette exaggerates | h_10 and A_sep in both spaces; text rewritten |
| 3 | Ordering of the models fragile and dependent on the measure | A (Q_NX vs M_T), C (subsampling) | Take the ranking out of the Abstract; require a paired interval | table comparing the models; Abstract talks about geometry, not ranking |
| 4 | Cosine is not translation invariant; centring changes 8% to 29% of the 10 neighbours and undoes the BERT hubs | A, B | Keep the uncentred canonical version and publish the variant | robustness table (centred reference with the same layout; reprojected) |
| 5 | Hubs in the original space (BERT 178, Gemma 2 135) | A, B, C | Describe, without asserting a cause | Table of the original space; Discussion |
| 6 | Frequency as a confounder (sample uneven by construction) | B | Simple control and declared limitation | purity across frequency terciles (0.64 to 0.74 against 1/3) |
| 7 | t-SNE and Isomap with metric "cosine" in scikit-learn (t-SNE squares it) | A, B | Keep cosine, correct the text and show robustness | "euclidean" variant in the robustness table; sign of the Isomap B_NX not interpreted |
| 8 | Point ejected by t-SNE with p=5 dominates SNS and Pearson r_dens | C, B (they are hubs of the original space) | Report Spearman first and explain | ρ_dens by Spearman; Discussion cites "in" (GPT-2) and "analysts"/"disclosed" (BERT) |
| 9 | Figures: perspective, clipped points, Procrustes reflections called rotations, palette not colour-blind safe | C; B disagrees with forcing det = +1 | Orthographic camera, all points in frame, text "rotated or reflected", Okabe-Ito palette with distinct markers and line styles | `docs/make_projection_gif.py`, `docs/update_results.py` and probing colours in the frontend |
| 10 | CI that never fails | C, confirmed by A | `--strict`, `pipefail`, compare sensitivity | `experiment.yml` |
| 11 | One unit in the last decimal place changes the t-SNE layout as much as a seed does | B (round 2), verified | Declare: reproducing bit for bit is not stability | Limitations |

## 3. Disagreements that were recorded

- **Procrustes with reflection:** C asked to force pure rotation; B showed that
  this makes the alignment much worse (residual 0.68 against 0.98 in the Qwen
  Isomap). The reflection stayed, with the text corrected.
- **Centring by the sample mean or the vocabulary mean:** B argues that,
  because of the softmax invariance to translations in shared matrices, the
  vocabulary mean would be more justifiable. The paper uses the mean of the
  438 words and declares the choice; the vocabulary mean remains an
  extension.
- **Subsampling with a fixed layout:** B showed that reprojecting within
  each subsample increases the variation. The paper declares that the intervals
  measure robustness to the choice of words with the layouts fixed.

## 4. New results the review produced

All come from the canonical run 51245184233 and are checked by
`docs/check_claims.py`:

1. **The most faithful technique depends on K.** R_NX(1) of t-SNE is 0.769 to 0.904
   against 0.240 to 0.346 for UMAP; UMAP is the best at K = 30 in all four
   models; Isomap or PCA, at K = 100.
2. **The sign of t-SNE with perplexity 30 is robust:** B_NX(10) negative in
   every model, seed and variant (−0.068 to −0.021). With perplexity 5
   the sign is small and drops to +0.000 in Qwen with the exact gradient.
3. **The categories are already coherent in the original space:** 77% to 84% of the 10
   neighbours share the category; only UMAP increases this purity in every
   model.
4. **BERT has the geometry most concentrated in hubs** and the lowest Q_NX under
   every projection (tied with Gemma 2 in t-SNE and UMAP); centred and
   reprojected, it moves to second in t-SNE with perplexity 30.

## 5. Recommendations not implemented

| Recommendation | Reason |
|---|---|
| Robustness with 5 seeds per variant (B) | CI cost; declared in the Limitations |
| Reproject within each word subsample (B) | cost; declared |
| Vocabulary mean for centring (B) | would require downloading each model's entire matrix |
| External frequency source and lemmatisation (B) | data extension |
| Supplementary table in 2D (A, C) | the 2D Silhouette values exist in the JSON files; they were not tabulated |
| Bisection of the UMAP difference on AVX-512 (C) | open; CI refuses those machines |
