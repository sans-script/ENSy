# Peer review, Reviewer B, round 2: discussion with Reviewers A and C

Expertise: geometry of embedding spaces (anisotropy, frequency, hubness, input vs. contextual embeddings, tokenizers), distributional semantics and grammatical categories.

Material: my round 1 (`reviewerB_round1.md`), my colleagues' rounds 1 and 2 (`reviewerA_round1.md`, `reviewerA_round2.md`, `reviewerC_round1.md`, `reviewerC_round2.md`); repository `/home/claude/ensy` on the `dev` branch (HEAD `c5b40dc`); canonical layouts `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`; embeddings `/mnt/user-data/uploads/embeddings/*.npy`. Nothing in `/home/claude/ensy` was changed. New scripts in `/home/claude/review/reviewers/scriptsB/` (`r2_metric.py`, `r2_stats.py`, `r2_centre.py`, `r2_ulp.py`), run with `/home/claude/venv/bin/python -I`.

## 0. Preliminary remarks

**0.1 State of the repository.** The diff `c9be343..c5b40dc` only touches `README.md`, `docs/AUDIT.md`, `ensy/models.py` and l. 1009 to 1015 of `docs/DOCS.tex` (Gemma 2 also reproduced on the i9-13900K). No claim criticised by the three reviewers changed. The working tree, however, has **uncommitted** changes in `ensy/coranking.py`, `ensy/experiment.py`, `ensy/projection.py` and `ensy/quality.py` (`git status --short`), which already implement part of what we asked for: `experiment.centred()`, descriptors of the original space with hubness and `run_robustness()` with the variants `centred`, `euclidean` and `exact`. I did not evaluate this code as part of the paper (it is neither in the PDF nor in a commit), but I comment in Section 3 on one concrete correction it needs (seeds).

**0.2 Correction of an error of mine from round 1.** In round 1 I wrote that "PCA, t-SNE and Isomap reproduce the canonical run on this machine". For t-SNE this was false **in my scripts**: I normalised the vectors in float64 and converted to float32, whereas ENSy normalises in float32 (`ensy/models.py`, `l2_normalise`). The difference is at most 2.98·10⁻⁸ per coordinate (1 ulp), but it changes the entire t-SNE layout (`r2_ulp.py`):

| t-SNE p=5, seed 42 | M_T(10) | Q_NX(10) | B_NX(10) | farthest point (radius/p90) | max. difference from the canonical layout |
|---|---|---|---|---|---|
| GPT-2, ENSy's `l2_normalise` | 0.896 | 0.444 | +0.0151 | `in` (6.2) | 0 |
| GPT-2, float64 → float32 | 0.899 | 0.464 | +0.0304 | `itself` (1.2) | 142 units |
| BERT, ENSy's `l2_normalise` | 0.877 | 0.433 | −0.0062 | `analysts` (6.1) | 0 |
| BERT, float64 → float32 | 0.878 | 0.427 | −0.0027 | `purchasing` (6.3) | 171 units |

Consequences: (a) the t-SNE and UMAP values of my Analysis 3 of round 1 are not canonical; the purity table of Reviewer C (round 2, 1.9), made with the layouts of the CI artefact, replaces mine (the differences are up to 0.02); (b) the numbers for PCA, Isomap and the original space remain valid (they are deterministic and not chaotic); (c) this is, in itself, a relevant finding for the paper, discussed in 1.6.

## 1. Position on my colleagues' points

### 1.1 Uninformative SNS and H3 "not their proportions" (A, P1; C, C8): **I agree**

I did not recompute the identity SNS = √(1 − c²); it was verified independently by A (20 configurations) and by C (six configurations, all printed decimal places). My "relative contrast" of round 1 (SD/mean of the distances: 0.036 / 0.051 / 0.052 / 0.058) is exactly the CV that A uses. From the point of view of embedding geometry, this is to be expected: in high-dimensional unit vectors the distances concentrate (Beyer et al. 1999, https://link.springer.com/chapter/10.1007/3-540-49257-7_15 , opened in round 1), and any measure based on distance values, not on ranks, inherits the compression. SNS, Silhouette and DB in the original space suffer from the same problem, which is why the correction of H3 and that of "every projection inflates" (1.2) should be written together, with the same justification.

### 1.2 Separation of the categories (my B1, C10; A, reservation of round 2): **I accept A's reservation**

A is right that I went too far in saying that "is largely produced by the projection" does not hold. The within/between rank AUC (A, round 2, 1.1) measures **global** separation without depending on scale and shows a real increase in 19 of 20 configurations (strong in UMAP, moderate in PCA). I confirm the other half with the same baseline as A and C: the 10-NN purity of 20 random orthogonal projections is 0.358 ± 0.014 (Qwen), 0.382 ± 0.024 (GPT-2), 0.366 ± 0.023 (Gemma 2), 0.367 ± 0.029 (BERT), against 0.768 to 0.836 in the original (`r2_metric.py`). The consensus wording becomes: locally the projections barely change the cohesion; globally the separation does grow; the Silhouette exaggerates the size of this growth because it compresses the starting value. I also agree with C (round 2, 1.7, reservation 2) that the random projection is a lower bound of structure and not a control of the scale compression; both things need to appear.

### 1.3 `metric="cosine"` inside t-SNE, Isomap and UMAP (A, P3): **I agree with the diagnosis, with a reservation about the remedy**

I checked in the installed scikit-learn (1.6.1): with Barnes-Hut, `sklearn/manifold/_t_sne.py` l. 1009 to 1014 squares the k-NN distance ("knn return the euclidean distance but we need it squared ... Not sure of the implication of using a different metric"); in the exact branch, l. 957 to 958, `if self.metric != "euclidean": distances **= 2`. The geometric reading I add: on unit vectors, chord² = 2(1 − cos θ). Hence

- t-SNE with `metric="euclidean"` uses the kernel exp(−(1 − cos)/σ²), that is, the **linear** cosine distance in the exponent, which is what an NLP reader expects from "t-SNE with cosine";
- t-SNE with `metric="cosine"` (the canonical one) uses exp(−(1 − cos)²/2σ²), a kernel over the **square** of the cosine distance (the fourth power of the chord);
- Isomap with cosine sums 1 − cos = chord²/2 along the graph; UMAP with cosine uses 1 − cos linearly (chord²/2), with Euclidean it would use the chord.

That is, today each algorithm sees a different transformation of the same geometry, and the sentence of Section II-A (l. 169 to 173) only holds for the evaluation metrics. I measured the effect in the four models (seed 42, K = 10, vectors from the float64 → float32 path of 0.2, the same in both arms; t-SNE is chaotic, so I read the differences against the SD between seeds, ~0.005 in B_NX and ~0.007 in Q_NX):

| Model | t-SNE p5 B_NX cos → euc | t-SNE p30 B_NX cos → euc | Isomap B_NX cos → euc | Isomap Q_NX cos → euc |
|---|---|---|---|---|
| Qwen | +0.008 → +0.007 | −0.043 → −0.038 | +0.028 → +0.006 | 0.248 → 0.234 |
| GPT-2 | +0.030 → +0.028 | −0.037 → −0.027 | +0.008 → +0.004 | 0.266 → 0.250 |
| Gemma 2 | +0.021 → +0.024 | −0.041 → −0.034 | +0.012 → **−0.008** | 0.238 → 0.222 |
| BERT | −0.003 → **+0.003** | −0.029 → −0.033 | +0.012 → **−0.004** | 0.201 → 0.184 |

Points of agreement with A: the sign of the Isomap B_NX is not robust (it flips in Gemma 2 and BERT); the central t-SNE pattern holds. New points or points of disagreement:

1. The B_NX of BERT in t-SNE p=5 also changes sign (−0.003 → +0.003). With Euclidean, p=5 is positive in all four models, as A found with the centred data. The "BERT exception" in the Abstract and in the caption of Fig. 6 is, therefore, a value within the null (C, round 2, 1.7: ±0.005), not a behaviour.
2. I did not reproduce the drop in M_C of Gemma t-SNE p=30 reported by A (0.909 → 0.874); I obtained 0.908 → 0.898. Nor the change of sign of the p=30 B_TC in three models: I obtained it in two (Qwen −0.001 → +0.004; Gemma +0.003 → −0.001), and all these values are within ±0.005. The difference between us probably comes from the normalisation path (0.2); the diagnosis does not change.
3. **Reservation about the remedy.** The canonical cosine gives a **larger** Q_NX than Euclidean in 11 of the 12 t-SNE and Isomap pairs (Isomap: −0.014 to −0.017 with Euclidean in all four models, and Isomap is deterministic, so this difference is real). Switching to Euclidean is not "fixing an error": it is choosing another kernel, slightly worse on these data. That is why I disagree with treating the switch as the preferred option at this point. I recommend keeping the canonical one, correcting the sentence, publishing the robustness table and marking the sign of Isomap as not robust (C, M10).

### 1.4 Centring the reference space (A, round 2, 1.4): **I agree with a reservation**

A showed the strongest finding of the round: with centred vectors, BERT's hubs disappear and "BERT's lower fidelity" ceases to exist. I reproduced it and tested the question a reviewer of embeddings would ask next: **which mean?** The mean of the 438 words depends on the composition of the sample (one third function words, which are all the available ones). I compared four variants (`r2_centre.py`): uncentred; sample mean (A's); mean of the content words only; and *all-but-the-top* (Mu and Viswanath 2018, https://arxiv.org/abs/1702.01417 , opened in round 1) with D = 1 and 3.

| Model | variant | 10-NN overlap with the uncentred | 10-NN purity | k-occurrence skewness | largest hub |
|---|---|---|---|---|---|
| Qwen | uncentred | 1.000 | 0.830 | 1.36 | `in` (39) |
| | sample mean | 0.923 | 0.832 | 2.65 | `in` (54) |
| | content mean | 0.853 | 0.808 | **4.67** | `in` (81) |
| | ABTT D=1 | 0.793 | 0.815 | 0.57 | `despite` (24) |
| Gemma 2 | uncentred | 1.000 | 0.822 | 5.21 | `in` (135) |
| | sample mean | 0.779 | 0.849 | 3.34 | `in` (74) |
| | content mean | 0.887 | 0.811 | 5.08 | `in` (125) |
| | ABTT D=1 | 0.696 | 0.861 | 0.93 | `get` (29) |
| BERT | uncentred | 1.000 | 0.768 | 6.85 | `disclosed` (178) |
| | sample mean | 0.711 | 0.826 | 1.58 | `in` (37) |
| | content mean | 0.649 | 0.793 | 2.56 | `and` (60) |
| | ABTT D=1 | 0.599 | 0.827 | 0.43 | `business` (23) |

(GPT-2: low hubness in all variants, 1.25 to 2.68.) And the projections redone, evaluated against the reference of the variant itself (seed 42, K = 10):

| | t-SNE p5 M_T / Q_NX / B_NX | t-SNE p30 M_T / Q_NX / B_NX |
|---|---|---|
| BERT uncentred | 0.878 / 0.427 / −0.003 | 0.866 / 0.408 / −0.029 |
| BERT sample mean | 0.900 / 0.480 / +0.006 | 0.909 / 0.481 / −0.045 |
| BERT content mean | 0.898 / 0.471 / +0.009 | 0.900 / 0.472 / −0.050 |
| Qwen uncentred | 0.881 / 0.481 / +0.008 | 0.892 / 0.469 / −0.043 |
| Qwen sample mean | 0.886 / 0.484 / +0.009 | 0.899 / 0.482 / −0.028 |
| Qwen content mean | 0.875 / 0.475 / +0.015 | 0.883 / 0.455 / −0.048 |
| GPT-2 sample mean | 0.907 / 0.477 / +0.013 | 0.926 / 0.516 / −0.053 |

Reading:

1. **BERT's gain is robust to the choice of mean** (+0.03 to +0.04 in M_T and +0.06 to +0.07 in Q_NX in t-SNE p=30, far beyond the SD between seeds), and the t-SNE sign pattern (p5 > 0, p30 < 0) holds in all variants. This confirms A.
2. **"Centring undoes the hubs" is not robust outside BERT.** In Qwen, centring with the content mean **increases** the hubness (1.36 → 4.67) and worsens the projections; in Gemma 2 it barely changes (5.21 → 5.08). What removes hubs consistently is *all-but-the-top* (skewness ≤ 0.93 in all four), which also removes the global categorical structure (round 1, Analysis 1: Silhouette ≈ 0 with D = 3).
3. The source A cited without opening it confirms the phenomenon and needs to be read with the right reservation: Suzuki et al. (EMNLP 2013, https://aclanthology.org/D13-1058.pdf , opened in this round) state that "the classical method of centering ... provides an effective way to reduce hubs" and use the sample mean as the centroid (Section 3). That is, A's result is what the literature expects, and it does not guarantee independence from the sample used to compute the mean, which is my point 2.
4. **Geometric justification, in A's favour, if the mean is that of the vocabulary.** The four models use the input matrix also as the output matrix: Qwen 2.5 with `tie_word_embeddings: true` (round 1, `config.json` opened); Gemma 2 with `tie_word_embeddings: bool = True` by default in `Gemma2Config` (https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma2/configuration_gemma2.py , opened); BERT with the MLM decoder tied to `bert.embeddings.word_embeddings.weight` (`_tied_weights_keys` in https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/bert/modeling_bert.py , opened); GPT-2 not verified in this round. In the output role, adding the same vector c to all rows adds h·c to all logits, and the softmax is invariant to this. Therefore the common component **of the entire vocabulary** carries no information for prediction (except for non-linearities in the logits, such as a possible *soft-capping* in Gemma 2, **not verified**). It is an argument from the model itself, not only a statistical one, for centring. But it holds for the vocabulary mean, not for the mean of 438 chosen words.

Position: the robustness to centring **must** go into the paper before the defence, because it changes a conclusion of the Abstract (A is right). The canonical space should remain uncentred (it is the space the model reads at the input, and common practice), and the centred variant should use, preferably, the mean of the full vocabulary, which costs one line in the extraction (`E.mean(0)` over the whole matrix, now accessible on the workstation for the four models). If there is no time, use the sample mean and declare that it depends on the composition of the sample, with the "content mean" variant as a check.

### 1.5 Hubness (my B5; C, round 2, 1.11; A, 1.5): **I accept C's reformulation and add a mechanism**

C showed that hub tokens preserve their own neighbourhood better and that the loss appears in the columns of co-ranking (missing neighbours); A showed that the 5 largest hubs account for 16% to 24% of BERT's missing neighbours. I withdraw from my proposal the sentence "a property known to hinder neighbourhood preservation" as the explanation of the ordering: the correct mechanism is C's. I add a datum that links hubness to the t-SNE p=5 artefact (C8) and that none of us had seen: **the ejected points in the canonical layouts are hubs of the original space** (`r2_stats.py misc`, k-occurrence K = 10 with cosine):

| Model | farthest point in the canonical t-SNE p=5 | radius / p90 | k-occurrence in the original (rank) |
|---|---|---|---|
| GPT-2 | `in` | 6.2 | 44 (2nd of 438) |
| BERT | `analysts` | 6.1 | 99 (3rd) |
| BERT, 2nd farthest | `disclosed` | 4.2 | 178 (1st) |
| Qwen, Gemma 2 | no point above 1.3 × p90 | | |

With perplexity 5, a hub is a close neighbour of dozens of points that, in 3D, cannot all be beside it; the hub ends up outside the cloud. This is a mechanistic hypothesis with three cases, not a test. But it is consistent with two facts: centring, which undoes BERT's hubs, also eliminates the ejected point (centred BERT, t-SNE p=5: maximum radius 1.3 × p90, `r2_centre.py`); and the ejected point depends on the draw (in GPT-2 it disappears with the 1-ulp perturbation of 0.2). Proposed text for l. 887: "At perplexity 5, a hub of the original space (GPT-2 `in`, among the 10 nearest neighbours of 44 words; BERT `analysts`, 99) can be ejected far from the cloud; whether it happens depends on the run (it occurs in n of the 5 seeds, to be counted), and it determines SNS and r_dens of that cell."

### 1.6 Paired word subsampling to decide orderings (C, round 2, M1): **I agree with a reservation**

I agree that orderings between models need two sources of variation, and that the Abstract should not carry "the most faithful / the least faithful". I have three reservations, the last one with evidence:

1. **The lexicon is not a random sample.** The 146 function words are all the available ones; nouns and verbs are the 146 most frequent (round 1, B2). The subsampling interval is not a CI for a population of words; it is a measure of **robustness to the selection of words**. It should be called that in the text.
2. **Stratify by category.** Subsampling 80% without stratifying changes the proportion of the categories, and with it the mean frequency (the categories have different frequencies). I repeated C's evaluation stratified (100 repetitions, 80% per category, K = 10, canonical layouts fixed): the conclusions coincide with C's (e.g. UMAP BERT − Qwen ΔQ_NX −0.067 [−0.081, −0.051]; t-SNE p30 GPT-2 − Gemma ΔQ_NX +0.064 [+0.049, +0.082]); stratification does not change the reading, but it avoids the objection.
3. **Evaluating a fixed layout underestimates the variation, and this changes conclusions.** The canonical t-SNE layout is one draw of a chaotic process (0.2: 1 ulp at the input changes the GPT-2 Q_NX from 0.444 to 0.464). I repeated the stratified subsampling **reprojecting** t-SNE in each subsample (12 repetitions per algorithm, seed 42; with 12 repetitions the percentile interval is practically the range, so it is a rough reading):

| t-SNE | pair | ΔQ_NX, fixed layout (100) | ΔQ_NX, reprojected (12) | ΔM_T, fixed layout | ΔM_T, reprojected |
|---|---|---|---|---|---|
| p=5 | GPT-2 − Qwen | **−0.028 [−0.042, −0.014]** | −0.004 [−0.019, +0.021] | **+0.016 [+0.009, +0.024]** | **+0.026 [+0.019, +0.036]** |
| p=5 | GPT-2 − Gemma | +0.010 [−0.003, +0.019] | **+0.036 [+0.017, +0.048]** | +0.006 [−0.002, +0.014] | **+0.012 [+0.001, +0.023]** |
| p=5 | BERT − Qwen | **−0.049 [−0.062, −0.036]** | **−0.047 [−0.068, −0.027]** | −0.004 [−0.012, +0.005] | −0.002 [−0.015, +0.008] |
| p=30 | BERT − Qwen | **−0.054 [−0.070, −0.034]** | **−0.066 [−0.085, −0.050]** | −0.009 [−0.018, +0.001] | **−0.023 [−0.029, −0.009]** |
| p=30 | GPT-2 − Gemma | **+0.064 [+0.049, +0.082]** | **+0.079 [+0.063, +0.094]** | **+0.011 [+0.005, +0.020]** | **+0.015 [+0.003, +0.030]** |

The decisive case is the first row: the divergence "Q_NX says Qwen > GPT-2, M_T says the opposite" in t-SNE p=5, which A and C use as evidence for H1, **does not survive reprojection** in Q_NX. It comes largely from the canonical GPT-2 p=5 layout being a low draw (that of the ejected point `in`; the mean over seeds is 0.453 ± 0.007, A's round 1). In the opposite direction, GPT-2 > Gemma at p=5 becomes robust. Proposal: C's decision rule stays, but with reprojection: for t-SNE (bit-for-bit identical on any x86-64, hence cheap and verifiable), reproject in each subsample and combine with the 5 seeds (for example, 5 seeds × 20 stratified subsamples); for UMAP, do the same on the CI runner without AVX-512, or declare that the UMAP interval is conditional on the canonical layout. What survives everything, in my and my colleagues' calculations: BERT below Qwen in Q_NX (without centring), GPT-2 above Gemma 2 in t-SNE p=30. And, as 1.4 shows, even the first of these depends on the preprocessing.

### 1.7 Clipping, perspective and Procrustes reflections in the figures (C, C7): **I agree with C7.1 and C7.2; I agree with a reservation on C7.3**

Perspective, depth-linked radius and points outside the frame are real problems and they affect precisely the density readings that the captions make; I agree with the high priority. I add the link with 1.5: what is outside the frame in GPT-2 t-SNE p=5 very probably includes the ejected hub `in` (radius 6.2 × p90 with zoom calibrated on p90; I did not check point by point). The figure hides exactly the token that determines the SNS and the r_dens of that cell.

On the reflection, I disagree with C's alternative correction ("`Vt[-1] *= sign(det)` to obtain a pure rotation"). t-SNE, UMAP and Isomap only define the layout up to an isometry (their objectives depend only on distances), and a reflection is as arbitrary as a rotation; there is no true "handedness" to preserve. Forcing det = +1 makes much worse the alignment that justifies the use of Procrustes. Relative residual ‖AR − B‖/‖B‖ of the alignment to the model's PCA (`r2_stats.py misc`, median/p90 normalisation, which is an approximation of the viewer's):

| | O(3) (reflection allowed) | SO(3) (rotation only) |
|---|---|---|
| Qwen Isomap | 0.681 | 0.980 |
| GPT-2 Isomap | 0.634 | 1.044 |
| GPT-2 t-SNE p=30 | 0.925 | 1.044 |
| BERT t-SNE p=5 | 1.111 | 1.300 |

I counted det = −1 in 11 of the 16 alignments with this normalisation (C counted 10 with the exact geometry of `render_frame`; the difference comes from the normalisation). The right correction is only one of text: l. 794 "rotated or reflected onto the model's PCA layout (an orthogonal Procrustes alignment, which preserves every distance)", and the README likewise; the code already says this (`docs/make_projection_gif.py` l. 65). I agree with A that it is low priority.

### 1.8 Null baseline of B_NX (C, round 2, 1.7): **I agree**

C's distinction between the null without structure (B_NX ≈ 0 ± 0.003) and a random linear projection (+0.006 ± 0.003) has a simple geometric reason worth writing down: an orthogonal projection is 1-Lipschitz (‖Pu − Pv‖ ≤ ‖u − v‖), it only brings points closer, never pushes them apart, and is therefore intrusive by construction. The reference for "neutral" is the i.i.d. null; the random projection is the reference for "typical linear behaviour". With this, BERT t-SNE p=5 (−0.006 canonical; −0.003 to +0.003 in my draws) is neutral.

### 1.9 Frequency and per-token fidelity (C, round 2, 1.10; A, 1.2): **I agree**

C's and A's result (in BERT, rare words are projected worse, ρ ≈ −0.5 with log ID) completes my B2 and has a geometric explanation consistent with round 1: in BERT the raw norm correlates with the ID (ρ = +0.88) and it is the norm that L2 normalisation discards; the rare words are the ones that form the hubs (`disclosed`, `expects`, IDs > 20000), consistent with the degeneration of rare words of Gao et al. 2019 (https://arxiv.org/abs/1907.12009 , opened in round 1). I agree that this should go into the frequency subsection, and that the independence of B_NX,i from frequency (|ρ| ≤ 0.13, C) is good news that should be stated.

### 1.10 Ordering of models in the Abstract (A, adjusted P2; C, M1): **I agree with C**

Removing the ranking from the Abstract, as C proposes, is right; A's proposal (round 2, 3.1, item 3) still states "GPT-2 has the highest trustworthiness and overall quality under t-SNE at perplexity 30", which is robust (1.6) and can stay in the Discussion. The sentence about BERT's hubs should say "centring the vectors removes them" only for BERT (1.4, point 2).

### 1.11 Other points

- A, P5 (r_dens with projected vs. original neighbours) and C8 (Spearman): **I agree**; my B3 mechanism explains the "apparent density" variant, and I accept the qualifier.
- A, P6 (R_NX(K), AUC_lnK) and C, M4 (figure with uncertainty): **I agree**; the figure should show the band of the 5 seeds, not only seed 42, because of 0.2.
- A, P9 (unfalsifiable H1): **I agree**; C's rank map is a good way out, provided the ranks are computed over seed means (1.6).
- A, P10 (initialisation): **I agree**; it is already partially in the uncommitted code (`"init": "spectral"`).
- C1 (palette), C3 (captions), C6 (font size), C11 (CI without `--strict`), C12 (Appendix A "AVX2"): **I agree**; outside my area, but I checked that they remain the same on `dev` (l. 1065 and `experiment.yml` l. 99).

## 2. My points revised

| Round 1 point | Decision | Reason |
|---|---|---|
| B1. Separation and distance concentration | **Adjust** (I accept A) | The global inflation is real (rank AUC); what is an artefact is its size in the Silhouette and the comparison of values between spaces. |
| B2. Frequency as a confounder | **Keep and reinforce** | C and A show that the per-token fidelity depends on frequency in BERT; it links B2 to B5. |
| B3. Mechanism of the PCA density inversion | **Keep, with A's qualifier** | "apparent density"; fix the reference to Fig. 7 (consensus of all three). |
| B4. Anisotropy, centring, normalisation | **Reinforce** | A showed that centring changes a conclusion of the Abstract; I add that the effect depends on the mean used outside BERT (1.4) and the justification by the invariance of the softmax with shared weights. |
| B5. Hubness and fidelity between models | **Reformulate** (I accept C) | Hubs do not directly explain M_T; they explain where the missing neighbours concentrate and, as a new hypothesis, which points t-SNE p=5 ejects (1.5). |
| B6. Lexical noise of the partition | Keep, low | No colleague disagreed. |
| B7. Shared weights | **Update: verified for 3 of 4** | Qwen, Gemma 2 (default `True`) and BERT (MLM decoder) verified in open sources; GPT-2 not verified. It now has a methodological consequence (1.4, point 4). |
| B8. BERT word table only | Keep, low | |
| B9. Wording | Keep | (a) "in three of the four models" for the density inversion, checked by A in the JSON. |
| Analysis 3 of round 1 | **Correct** | t-SNE and UMAP values were not canonical (0.2); use C's table. |

## 3. Final prioritised list (my view)

### 3.1 MUST change before the defence

1. **Conclusion 2 of the Abstract (separation) and H2** (B1, C10, A7/P8). Abstract l. 68 to 70; Discussion l. 891 to 897 and 934 to 935. Text: "Second, projections inflate the global separation of the linguistic categories, but far less than the Silhouette suggests: in the original space the distances are concentrated (coefficient of variation 0.04 to 0.06), which compresses Silhouette and Davies-Bouldin; by nearest neighbours the categories are already coherent (77% to 84% of the 10 nearest neighbours share the category, chance 33%, random projection 36% to 38%), and projections change this by −0.03 to +0.08, consistently upwards only under UMAP." Table: columns 10-NN purity and within/between rank AUC (A's code, round 2, 3.1 item 2), an ℝ^d row and a random projection row, from the canonical layouts.

2. **H3 without SNS** (A, P1; C, M3). A's text (round 2, 3.1 item 1), with the common justification of item 1: distance concentration. Identity SNS = √(1 − c²) in Section II-E.

3. **Preprocessing declared and tested** (B4, A P3 and 1.4). Section II-A, l. 169 to 173. Text: "Static input embeddings are anisotropic (Gao et al. 2019; Mu & Viswanath 2018): in our sample the mean unit vector has norm 0.22 (Qwen), 0.27 (Gemma 2), 0.48 (BERT) and 0.51 (GPT-2). L2 normalisation does not remove this common component and discards the norm, which in GPT-2 and BERT correlates with token frequency (ρ ≈ 0.85). Cosine similarity is not invariant to translation, so the common component shapes both the reference neighbourhoods and the projections. Normalisation makes cosine and Euclidean ranks coincide, which is what the evaluation uses; the projection algorithms, however, consume distance values: scikit-learn's t-SNE squares 1 − cos θ and Isomap sums it along graph paths." Plus a robustness table with the canonical, centred and Euclidean variants, M_T, Q_NX, B_NX at K = 10. **Concrete correction in the uncommitted code:** `run_robustness()` (`ensy/experiment.py`, working tree) runs each variant with a single seed; since t-SNE is chaotic (0.2), each cell needs to be the mean ± SD of the 5 seeds (`for seed in SEEDS: ov = {..., "random_state": seed}`), otherwise differences of 0.01 between variants are not interpretable. In the centred variant, use preferably the mean of the full vocabulary (1.4) and record in the JSON which mean was used.

4. **Ordering between models out of the Abstract** (A P2, C M1, 1.6, 1.4). Abstract l. 70 to 72: replace by C's sentence, adding "and on whether the common direction is removed: centring removes BERT's hubs and its deficit". Discussion l. 906 to 913: only orderings that survive seeds **and** stratified subsampling **with reprojection** of t-SNE; replace "the oldest and smallest" by "the oldest decoder" (B9c).

5. **Frequency as a covariate** (B2; C M6). A short subsection (one paragraph and a four-row table): ρ(PC1, ID) 0.83 to 0.90; Silhouette with [log ID, length] only ≈ 0; purity after regressing out log ID and length 0.82 to 0.86; per-token fidelity vs. log ID (BERT ≈ −0.5) and independent B_NX,i (|ρ| ≤ 0.13). I mark it as mandatory because it is the first question of an NLP member of the examination panel, and the answer is favourable to the work.

6. **Density inversion** (B3, A P5, C M5). l. 76 and 943 to 951: "PCA inverts the apparent local density in three of the four models", mechanism in one sentence (the 3 PCs capture 0.13 to 0.17 of the variance of the function words against 0.05 to 0.11 of the content words), r_dens also by Spearman, reference to the Qwen figure (or example switched to Gemma 2, where the inversion also occurs).

7. **t-SNE p=5 artefact quantified** (C8, 1.5). l. 887: replace "occasionally" by the number of seeds with a point beyond 3 × p90, name the token and say that it is a hub of the original; mark the GPT-2 and BERT t-SNE p=5 cells of SNS and r_dens in Table VI.

8. **Figures** (C1, C3, C7.1, C7.2). Palette and markers of Figs. 5 and 6; caption of Fig. 1; orthographic projection and constant radius in the static figures; a scale that contains all points or a count of the points outside the frame in the caption. Procrustes: **text only** ("rotated or reflected"), without forcing det = +1 (1.7).

9. **CI that really fails and Appendix A** (C11, C12): `shell: bash`, `--strict` with declared tolerances, `sensitivity_*` included; "AVX2 and without AVX-512".

### 3.2 Recommended

1. Figure B_NX(K) and R_NX(K) with a seed band and a null band (A P6, C M4), replacing Fig. 4.
2. Table of descriptors of the original space (B5, C R4): d, TwoNN (7.2 / 10.8 / 8.8 / 10.5), participation ratio, norm of the mean vector, CV of the distances, 10-NN purity, k-occurrence skewness and largest hub, with and without centring. Already partially in the uncommitted code (`original_space`).
3. "tied input/output" column in Table I (B7; three of four verified above) and a sentence linking this to the invariance of the softmax (1.4, point 4).
4. A sentence on BERT using only the word table, before position, segment and LayerNorm (B8).
5. Decomposition by column in the viewer (A P11, C R5): "times this token is a missing/false neighbour", which is where the hubs show up.
6. Main table repeated without the forms with `category_share` < 0.8 (B6, C R10).
7. Rank map for H1 with Kendall's τ (A P9, C R3), over seed means.
8. Euclidean variant as robustness, not as a replacement for the canonical one (1.3).

### 3.3 May remain as a declared limitation

1. Token ID as a proxy for frequency in the training corpus; no frequency-matched sample (B2d).
2. Reference partition as an approximation of the dominant class in the PTB; heterogeneous function subclasses (B6).
3. With four models, hubness, intrinsic dimension and anisotropy are descriptive; centring is an intervention, but on one space at a time.
4. **Bit-for-bit reproducibility is not stability.** Declare that t-SNE with a fixed seed reproduces exactly, but that a 1-ulp perturbation at the input produces another layout equivalent to another seed (0.2), and that therefore only differences larger than the dispersion between seeds are interpreted. This protects the work from an obvious question from the examination panel ("if you swap float32 for float64, does the result change?").
5. The centred variant with the sample mean depends on the composition of the sample, if the vocabulary mean is not used (1.4).
6. UMAP bit for bit only without AVX-512 (already declared); UMAP subsampling intervals conditional on the canonical layout, if they are not reprojected in CI.
7. A single static view per 3D layout (C7.4), after the corrections of item 8 of 3.1.

## 4. Analyses carried out in this round

All with `/home/claude/venv/bin/python -I`, from `/tmp`.

1. `r2_metric.py`: CV of 1 − cos, of (1 − cos)² and of the chord; 10-NN purity in 20 random orthogonal projections per model; t-SNE p5, p30, Isomap and UMAP with `metric="cosine"` vs `"euclidean"` (overrides of `ensy.projection.project`), M_T, M_C, Q_NX, B_NX, B_TC and purity at K = 10. Note: it uses the float64 → float32 path (0.2), the same in both arms; UMAP here is not canonical (AVX-512).
2. `r2_stats.py eval`: subsampling stratified by category, 100 × 80%, canonical layouts fixed, ΔM_T and ΔQ_NX between pairs of models (t-SNE p5, p30, UMAP).
3. `r2_stats.py reproj`: the same with reprojection of t-SNE p5 and p30 in each subsample (12 repetitions, seed 42).
4. `r2_stats.py misc`: Procrustes residual with O(3) and SO(3) and the sign of the determinant in the 16 alignments; farthest point of the canonical t-SNE p=5 and its k-occurrence in the original.
5. `r2_centre.py proj`: centring variants (sample mean, content mean, *all-but-the-top* D = 1 and 3) with 10-NN overlap, purity, k-occurrence skewness and largest hub; t-SNE p5 and p30 redone for Qwen, GPT-2 and BERT in the variants, evaluated against the reference of the variant itself, with maximum radius.
6. `r2_ulp.py`: t-SNE p=5 of GPT-2 and BERT with ENSy's normalisation and with float64 → float32; comparison with the canonical layout.
7. Reading of `sklearn/manifold/_t_sne.py` (l. 940 to 958 and 1009 to 1014), `ensy/experiment.py` and `ensy/projection.py` of the working tree (`git status`, `git diff --stat`), `docs/make_projection_gif.py` l. 64 to 67.

**Sources opened in this round:** Suzuki et al., EMNLP 2013, https://aclanthology.org/D13-1058.pdf (abstract and Section 3; centroid = sample mean); `configuration_gemma2.py` of transformers, https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma2/configuration_gemma2.py (`tie_word_embeddings: bool = True`); `modeling_bert.py` of transformers, https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/bert/modeling_bert.py (`_tied_weights_keys`). The two transformers pages came from a copy stored by the tool (dated 2026-11-15 and 2026-10-27), from the `main` branch, not from the revision pinned by ENSy: **not verified** that the pinned revisions have the same default. Round 1 sources reused without reopening: Beyer et al. 1999, Mu and Viswanath 2018, Gao et al. 2019. Not verified: logit *soft-capping* in Gemma 2 and the weight sharing of GPT-2.

## 5. Recommendation after the discussion

**Major revisions**, maintained. The discussion strengthened the central finding: the sign of the t-SNE B_NX follows the perplexity with cosine, with Euclidean, without and with centring (any of the means), and the "BERT exception" at p=5 is a value within the null. The other two conclusions of the Abstract have to be rewritten, and the three reviewers converge on the common reason (concentrated distances and an uncentred space with a strong common component). The point this round adds is that **several fine differences that all of us talked about, including the M_T vs Q_NX divergence between Qwen and GPT-2, are at the level of the variation of a single t-SNE draw**; the decision rule for orderings needs to include reprojection. All the mandatory corrections are of text, tables or an additional run of the pipeline with the 5 seeds.

Items of the user's memory used: none.
