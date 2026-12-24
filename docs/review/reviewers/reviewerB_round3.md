# Peer review, Reviewer B, round 3: decisions on every open point

Expertise: geometry of language-model embeddings (anisotropy, common directions and mean removal, hubness, frequency effects, tokenisation, encoder vs decoder training objectives).

Material: `docs/review/round3_brief.md`; my rounds 1 and 2 and `scriptsB/`; `PEER_REVIEW_REPORT.md`; `docs/DOCS.tex` and `ensy/` at HEAD `0d261f4` (branch `dev`); `results/*_c2416895b599.json` (four-model canonical run; the six-model run does not exist yet, so every ENSy number below is about Qwen 2.5 0.5B-Instruct, GPT-2, Gemma 2 2B and BERT base). Embeddings: `/mnt/user-data/uploads/embeddings/*.npy` on the dataset of commit `898e451` (N = 438, 146 words per category).

New scripts, all in `/home/claude/review_round3/B/` (not in the repository), run with `/home/claude/venv312/bin/python -I` from `/tmp`; outputs in the `.out` file of the same name:

| Script | What it computes |
|---|---|
| `b3_lex.py` | Lemma control (WordNet via NLTK 3.9.1), wordfreq 3.1.1 Zipf frequency, unambiguous subset (share >= 0.9), frequency-only baselines, correct chance levels, a combined control; uncentred and sample-centred |
| `b3_centre.py` | Dependence of the centred variant on the words the mean is taken from (sample, content words, function words, 20 random halves); t-SNE p = 30 re-projected under each mean, seeds 0, 1, 2; Spearman between 10-occurrence and cosine to the mean |
| `b3_hubs.py`, `b3_badhubs.py` | Frequency of the hubs; share of cross-category 10-NN slots taken by hubs |
| `b3_isomap_sub.py` | Isomap graph disconnections on the 50 subsets of `run_resampling`; percentile resolution with 50 values |

wordfreq was installed into `B/pylib` (it is pinned in `requirements.txt` but missing from the venv); the WordNet data into `B/nltk_data`. Rule of this round: a statement below about a paper or a method carries the source I opened in this session; where I could not find one, the statement is marked withdrawn or "not verified".

---

## A1. Procrustes with reflection in the figures

The figures align each 3-D layout to the model's PCA layout by orthogonal Procrustes. Two facts decide this.

1. The layouts are defined only up to an isometry. t-SNE's map affinities are q_ij = (1 + ||y_i − y_j||²)⁻¹ / Σ_{k≠l}(1 + ||y_k − y_l||²)⁻¹ (van der Maaten and Hinton 2008, Sec. 3.3, Eq. 4), UMAP's are w_ij = (1 + a||y_i − y_j||^{2b})⁻¹ (McInnes et al. 2018, Sec. 4.1, Eq. 17): both costs depend on the layout only through pairwise distances, and a reflection preserves every distance. PCA and classical MDS scores are "unique up to a sign flip" (James et al. 2021, Sec. 12.2.2, "Uniqueness of the Principal Components"), and a sign flip of one component is itself a reflection. So a reflected layout is the same solution of the same objective, not a different view.
2. The orthogonal Procrustes problem asks for the orthogonal matrix that best maps one configuration to another (Schönemann 1966, as summarised in the Wikipedia article "Orthogonal Procrustes problem", sections "Solution" and "Generalized/constrained Procrustes problems"); the restriction to determinant +1 is a separate, constrained variant (same article: "one might constrain it by only allowing rotation matrices", with the smallest singular value replaced by ±1; Kabsch, Wahba). That constraint matters when handedness is physical (rigid molecules, attitude); here it is not.

My round-2 residuals (Qwen Isomap 0.681 with O(3) vs 0.980 with SO(3); `scriptsB/r2_stats.py misc`) show the constraint costs most of the alignment. McInnes et al. (2018, Sec. 5.4.1) align embeddings with "translation, uniform scaling, and rotation" for their stability measure; that wording does not settle the question either way, and I do not use it as support.

**Decision:** keep O(3) (reflection allowed). The paper and README must say "rotated or reflected onto the model's PCA layout (orthogonal Procrustes, which preserves all pairwise distances)", with one sentence that t-SNE, UMAP, Isomap and PCA define a layout only up to such a transformation. No change to `docs/make_projection_gif.py`.

**Sources:** van der Maaten, L., Hinton, G. (2008), "Visualizing data using t-SNE", JMLR 9, Sec. 3.3, Eq. 4, p. 2584 (main notebook answer, quoted). McInnes, L., Healy, J., Melville, J. (2018), "UMAP", arXiv:1802.03426, Sec. 4.1, Eq. 17, p. 20; Sec. 5.4.1, p. 32 (main notebook answer). James, G. et al. (2021), An Introduction to Statistical Learning, 2nd ed., Sec. 12.2.2, p. 514 (main notebook answer). Wikipedia, "Orthogonal Procrustes problem", https://en.wikipedia.org/wiki/Orthogonal_Procrustes_problem (fetched; attributes the solution to Schönemann, Psychometrika 1966; rotation-only variant described in the same article). The main notebook has no primary Procrustes source (its answer says so).

---

## A2. Centring by the sample mean vs the vocabulary mean (my field; I argued for the vocabulary mean in round 2)

### What Mu and Viswanath actually do

Their mean is over the whole vocabulary of the embedding they post-process: "μ is the average of all v(w)'s, i.e., μ = 1/|V| Σ_{w∈V} v(w)" (Mu and Viswanath 2018, Sec. 2), and the PCA of Algorithm 1 (Sec. 2.1) is over {ṽ(w), w ∈ V}. Their V is large (Table 1: e.g. 3,000,000 for word2vec, 68,430 for RAND-WALK). They also remove the top D principal directions, which "encode the frequency of the word to a significant degree" (Sec. 2.1; Fig. 2), and their motivation is isotropy in the sense of Arora et al.'s partition function, I({v}) = min Z(c) / max Z(c) (Sec. 2.2, Eq. 1; Table 2). So: (a) ENSy's centred variant is not ABTT (no PCs removed), and (b) Mu and Viswanath compute the mean over the set of vectors they analyse, which for them is the vocabulary. They give no guidance for a 438-word sample.

The other centring source is explicit about which mean: Suzuki et al. (2013, Sec. 1.2, p. 613) define centring as moving the origin "to the data centroid (sample mean)" and advocate it "as a means of reducing hubs", motivated by "the observation that the objects similar to the data centroid tend to become hubs (Radovanović et al., 2010a)". Radovanović et al. (2010, Sec. 4.3, p. 2497) report that hubs "tend to be closer than other points to their respective cluster centers", with the correlation between N_k and the distance to the data-set mean growing with intrinsic dimensionality. Both define the centre as the mean of the data set under study. Two differences from ENSy must be stated: Suzuki et al. use the raw inner product after centring and explicitly "do not normalize these vectors" (Sec. 5.1.1, p. 617), whereas ENSy renormalises (`ensy/experiment.py`, `centred`) and uses the cosine.

### My round-2 argument, re-examined

In round 2 (Sec. 1.4, point 4) I argued that with tied matrices a vocabulary-wide translation c adds h·c to every logit and leaves the softmax unchanged, so the vocabulary mean carries no information. The algebra is correct (softmax(z + s·1) = softmax(z)), but it concerns the **output** role of the matrix. ENSy studies the **input** role, and adding c to every input row is not a no-op for the network. The argument therefore does not single out the vocabulary mean for the question ENSy asks (what neighbourhoods do these 438 words have, and how do projections distort them). I withdraw it as a reason to require the vocabulary mean. The cost reason the author gave in round 2 ("would require downloading each model's entire matrix", `PEER_REVIEW_REPORT.md`, Sec. 5) is not, on its own, a scientific reason, and the paper should not give it.

### What the sample mean does on these data (`b3_centre.py`)

| Model | norm of the mean of unit vectors | Spearman(N10, cos to sample mean), uncentred | random halves: cos(half mean, sample mean) | random halves: 10-NN overlap with sample-centred |
|---|---|---|---|---|
| Qwen | 0.216 | +0.517 | 0.974 to 0.980 | 0.954 to 0.974 |
| GPT-2 | 0.514 | +0.721 | 0.996 to 0.997 | 0.960 to 0.981 |
| Gemma 2 | 0.267 | +0.173 | 0.980 to 0.987 | 0.940 to 0.976 |
| BERT | 0.480 | +0.260 | 0.994 to 0.997 | 0.939 to 0.975 |

1. Hubs sit near the sample mean in all four models (positive Spearman), which is what Radovanović et al. (Sec. 4.2 to 4.4) and Suzuki et al. (Sec. 1.2) predict for the data-set mean. The sample mean is therefore the centre relevant to the hubness that ENSy measures.
2. The sample mean is a stable property of this lexicon, not of a particular draw: any random half gives nearly the same direction and 94% to 98% of the same 10-NN sets.
3. Because the sample has 146 words per category, the sample mean equals the average of the three category means. It is category-balanced by construction; this should be said, because it answers the "which words?" objection.

What it depends on is the **composition** of the word list. Means from one category only (t-SNE p = 30, seeds 0, 1, 2, each layout judged against its own centred reference):

| Model | uncentred Q_NX(10) | sample mean | content-word mean | function-word mean |
|---|---|---|---|---|
| Qwen | 0.476 | 0.470 | 0.461 | 0.453 |
| GPT-2 | 0.490 | 0.525 | 0.505 | 0.513 |
| Gemma 2 | 0.417 | 0.449 | 0.417 | 0.422 |
| BERT | 0.412 | 0.494 | 0.463 | 0.463 |

BERT's gain (+0.05 to +0.08) and the disappearance of its deficit hold for all three means (BERT is second or tied second in every column). Gemma 2's gain is specific to the sample mean. Hub skewness also moves with the mean (Qwen: 2.65 sample, 4.67 content, 2.28 function; Gemma 2: 3.34, 5.08, 5.81). So "centring removes the hubs" is a statement about the sample mean, and only BERT's result survives the alternatives.

### Decision

**The sample mean is a defensible final choice**, for reasons that are about the question, not the cost: the analysis is of a fixed, category-balanced lexical sample; hubs and neighbourhoods are properties of that sample; the cited hub-reduction literature centres on the data-set mean (Suzuki et al. 2013, Sec. 1.2; Radovanović et al. 2010, Sec. 4.3); and Mu and Viswanath's mean is likewise the mean of the vectors they analyse (their whole vocabulary). The vocabulary mean answers a different question (the model's global common direction, relevant to the output role) and is not needed for the paper's claims, provided the claims are restricted as below. Nothing is deferred: the following text changes close the point.

1. Section II-A (l. 182 to 186, "removing their mean vector is a standard correction \cite{r34}"): replace by "Mu and Viswanath remove the mean of their whole vocabulary and the leading principal directions [r34, Sec. 2]; for hub reduction, Suzuki et al. centre on the mean of the data set analysed [Suzuki 2013, Sec. 1.2]. ENSy's centred variant removes the mean of the 438 word vectors (146 per category, so it is the average of the three category means) and renormalises; it is neither the model's vocabulary mean nor all-but-the-top." Add Suzuki et al. 2013 to the bibliography.
2. Caption of the robustness table: "Centred: mean of the 438 word vectors removed, then renormalised."
3. Results and Discussion: write "the common direction of the sample", not "of the model"; and add one sentence with the check above: "With the mean of the content words or of the function words only, BERT still gains 0.05 in Q_NX(10) under t-SNE at perplexity 30 and is no longer the lowest model; Gemma 2's gain disappears and hub skewness changes in Qwen and Gemma 2. Only BERT's result is robust to the choice of words for the mean." (Values to be recomputed in the six-model run with five seeds; the code needs the two extra means as variants of `run_robustness`, about 20 lines.)
4. `ensy/experiment.py`, docstring of `centred`: "MU; VISWANATH, 2018 remove the mean of their full vocabulary (Sec. 2) before removing top principal directions; here the mean is that of the sample."
5. Do not state anything about a vocabulary mean (no "would be similar"): it was not computed.

**Sources:** Mu, J., Bhat, S., Viswanath, P. (2018), "All-but-the-top", ICLR, arXiv:1702.01417, https://arxiv.org/pdf/1702.01417 (fetched): Sec. 2 (definition of μ over V; norm of μ 1/6 to 1/2 of the average norm, Table 1), Sec. 2.1 (Algorithm 1; frequency in top PCs, Fig. 2), Sec. 2.2 (isotropy, Eq. 1, Table 2), Appendix A. The complementary notebook holds only the abstract (its answer says so). Suzuki, I., Hara, K., Shimbo, M., Matsumoto, Y., Saerens, M. (2013), "Centering similarity measures to reduce hubs", EMNLP, https://aclanthology.org/D13-1058.pdf, Sec. 1.2 p. 613 to 614, Sec. 5.1.1 p. 617, Sec. 8 p. 622 (complementary notebook answer, quoted). Radovanović, M., Nanopoulos, A., Ivanović, M. (2010), "Hubs in space", JMLR 11, Sec. 4.2 p. 2494, Sec. 4.3 p. 2496 to 2497, Sec. 4.4 p. 2498 (complementary notebook answer, quoted). ENSy numbers: `b3_centre.out`.

---

## A3. Subsampling with re-projection (`run_resampling`)

Design as implemented (`ensy/experiment.py` l. 522 to 573): 50 repetitions, the same random 80% of the words for all models, re-projection with seed = repetition index, paired differences, 2.5 to 97.5 percentile range, plus `share_positive`.

1. **Pairing.** The pairing that matters is the word subset, and it is right. Using the same seed for two models adds nothing (t-SNE on different data with the same seed gives unrelated draws) but does no harm.
2. **50 repetitions and the percentile range.** With 50 values, `np.percentile` puts the 2.5% and 97.5% points at order positions 1.225 and 47.775 (`b3_isomap_sub.out`), i.e. the interval is set by the two or three most extreme repetitions. That is coarse, but it is honest if it is described as what it is. I found no source in either notebook on how many resamples a percentile interval needs (the complementary notebook says so explicitly), so I do not impose a number. The lexicon is not a random sample (all available function words, the most frequent nouns and verbs; round 1, B2), so this is a robustness range, not a confidence interval.
3. **Isomap removing points.** On the 50 subsets of the old dataset, the k = 15 cosine graph never disconnects in any of the four models (`b3_isomap_sub.out`), so the paired differences are over the same words. The code records `N_evaluated_min`; the paper must report it for the six-model run, and if it is below 350 for any model, the pair must be evaluated on the intersection.
4. **Stratification.** Unstratified 80% subsets change the category shares slightly; in round 2 stratification did not change any reading (`scriptsB/r2_stats.py`). Acceptable as is.
5. **Multiplicity.** 15 pairs × 5 projections × 3 measures = 225 intervals in the six-model run. Demšar (2006, abstract and Sec. 5) recommends Wilcoxon or Friedman/Nemenyi for comparisons over multiple data sets; ENSy has one data set, so those tests do not apply, and the honest consequence is that no individual interval is read as a test.

**Which analysis for model differences:** the re-projected one, for every statement. The fixed-layout analysis omits the projection's own variability, and that omission changed a conclusion in round 2 (GPT-2 − Qwen, t-SNE p = 5: ΔQ_NX −0.028 [−0.042, −0.014] with the layout fixed, −0.004 [−0.019, +0.021] re-projected; `scriptsB/r2_stats.py`). This matches the method's own description: the solutions "may be different each time t-SNE is run" (van der Maaten and Hinton 2008, Sec. 6, "Non-convexity of the t-SNE cost function").

**Decision:** adopt `run_resampling` as the analysis for model differences, with 50 repetitions, and report for each pair the mean difference, the central 95% range of the 50 repetitions, the count of repetitions with the same sign (k/50, already in `share_positive`), and `N_evaluated_min`. Call it "robustness to word selection and to the projection's seed", not a confidence interval. The fixed-layout table (`model_comparison`) moves to the appendix as "word-selection robustness of the canonical layouts", or is removed; it may not support any ordering in the text.

**Sources:** van der Maaten and Hinton (2008), JMLR 9, Sec. 6 (complementary notebook answer, quoted). Demšar, J. (2006), "Statistical comparisons of classifiers over multiple data sets", JMLR 7, abstract and Sec. 5, https://jmlr.org/papers/volume7/demsar06a/demsar06a.pdf (complementary notebook answer, quoted). ENSy: `ensy/experiment.py` l. 522 to 573; `b3_isomap_sub.out`; my round 2, Sec. 1.6.

---

## B4. Six models instead of four (my field)

### Is the RoBERTa claim true?

Partly. Liu et al. (2019), Sec. 4.4, say: "Following Radford et al. (2019), we instead consider training BERT with a larger byte-level BPE vocabulary", "a subword vocabulary of a modest size (50K units)". The section does **not** say the vocabulary is GPT-2's, and gives neither 50,257 nor 50,265. The identity of the vocabulary is documented elsewhere: fairseq's RoBERTa pretraining recipe downloads `gpt2_bpe/encoder.json` and `gpt2_bpe/vocab.bpe`, says "encode it with the GPT-2 BPE", and binarises "using the GPT-2 fairseq dictionary" (`dict.txt`). So the subword inventory is GPT-2's, re-indexed by a fairseq dictionary. ENSy's own dataset confirms the re-indexing: the token ids differ (e.g. `action`: GPT-2 2223, RoBERTa 814; `data/dataset.json` at HEAD), with no constant offset.

What the pair holds fixed is therefore the tokeniser (and, by `results/main_*.json`, the GPT-2 width 768; RoBERTa's width not verified here). It does not hold fixed the corpus: RoBERTa trained on BookCorpus + Wikipedia (16 GB), CC-News (76 GB), OpenWebText (38 GB, "an open-source recreation of the WebText corpus described in Radford et al. (2019)") and Stories (31 GB) (Liu et al., Sec. 3.2), nor the recipe (dynamic masking, Sec. 4.1; no NSP, Sec. 4.2; 500K steps over all data, Sec. 5). "The vocabulary held fixed" is correct; "contrasts the training objective" must read "contrasts objective, corpus and recipe with the tokeniser held fixed".

### ModernBERT as the 2024 encoder

Defensible. ModernBERT base has 149M parameters (Warner et al. 2024, Sec. 2.1.3), 2 trillion training tokens "of primarily English data" including code (Sec. 2.2.1), MLM with 30% masking and no NSP (Sec. 2.2.2). Two confounds must be declared: it brings a third tokeniser ("a modified version of the OLMo tokenizer", vocabulary 50,368, "a multiple of 64", 83 unused tokens; Sec. 2.2.1, Table 4), and its weight tying is only implied in the paper (footnote 2, Sec. 2.1.1, "weight tying's negative effects"), so the Tied column must come from its `config.json`, as ENSy already does.

### Size imbalance and what three vs three can support

Sizes from sources I opened: ModernBERT-base 149M, RoBERTa-base 125M, DeBERTaV3-base 183M (Warner et al., Table 2); Gemma 2 "from 2 billion to 27 billion parameters" (Gemma Team 2024, abstract). I did not open sources for GPT-2's or BERT's parameter counts and do not state them. For static input embeddings the relevant size is the matrix, vocabulary × width, not the network: widths are 896 (Qwen), 768 (GPT-2, BERT), 2304 (Gemma 2) (`results/main_c2416895b599.json`, `original_space.*.config`). "Balance by count" is meaningful as a count only. The decoders are also not one kind of objective: Gemma 2 2B was trained "with knowledge distillation ... instead of next token prediction" (Gemma Team 2024, abstract), and Qwen is an instruction-tuned checkpoint (`data/dataset.json`, `Qwen2.5-0.5B-Instruct`; the paper says so, l. 382).

What three vs three can support, exactly: if the six models were exchangeable, the probability that the three encoders take the three lowest (or highest) places on a measure is 3!·3!/6! = 1/20 = 0.05 for a stated direction, 0.10 for either. That is the strongest evidence any single measure can give, and it would still be confounded with scale and era. The paper may report "in these six models, the three encoders rank below the three decoders on X" when it happens, and may not write "encoders are ..." or attribute anything to the objective. The one pair that isolates something is GPT-2 vs RoBERTa (same tokeniser); within-pair differences can be described as "objective, corpus and recipe differ, the tokeniser does not".

### Alternatives

- DeBERTa-v3: worse for this purpose. Its pre-training replaces MLM by replaced-token detection, and its input embeddings are shared between generator and discriminator through "gradient-disentangled embedding sharing" because the two losses "pull token embeddings in different directions" (He et al. 2021, abstract). Its static matrix is shaped by two objectives, which muddies exactly the contrast the author wants. Reject.
- ModernBERT-large (395M; Warner et al., Sec. 2.1.3): does not close a gap up to 2B and changes nothing about tokeniser or recipe. Reject.
- A decoder of encoder size: the set already has one (GPT-2, same width as BERT and RoBERTa; Qwen 0.5B is also small). No change needed.

**Decision:** adopt the six models, with these statements in Section III-B (Models) and Table I: tokeniser and vocabulary size per model; width d; training objective as published (Gemma 2 2B: distillation; Qwen: instruction-tuned; RoBERTa: GPT-2's byte-level BPE re-indexed by fairseq, citing Liu et al. Sec. 4.4 and the fairseq recipe; ModernBERT: OLMo-derived tokeniser, 30% MLM); tied flag from `config.json`. One sentence: "With three models per family, a complete separation of encoders and decoders on a measure has probability 1/20 under exchangeability; we describe such orderings and do not attribute them to the architecture or the objective." Replace "the vocabulary held fixed contrasts the training objective" by "the tokeniser held fixed; objective, corpus and recipe differ". The replacement of `appropriations` and `yen` by `value` and `world` must be listed in the dataset section with their PTB counts and category shares.

**Sources:** Liu, Y. et al. (2019), "RoBERTa", arXiv:1907.11692, https://arxiv.org/pdf/1907.11692 (fetched): Sec. 3.2, 4.1, 4.2, 4.4, 5; Table 8. The complementary notebook holds only the abstract (its answer says so). fairseq, `examples/roberta/README.pretraining.md`, https://raw.githubusercontent.com/facebookresearch/fairseq/main/examples/roberta/README.pretraining.md (fetched; main branch, not a dated release). Warner, B. et al. (2024), "Smarter, Better, Faster, Longer (ModernBERT)", arXiv:2412.13663, https://arxiv.org/pdf/2412.13663 (fetched): Sec. 2.1.1 fn. 2, 2.1.3, 2.2.1, 2.2.2, Tables 2 and 4. He, P., Gao, J., Chen, W. (2021), "DeBERTaV3", arXiv:2111.09543, abstract (complementary notebook answer, quoted). Gemma Team (2024), "Gemma 2", arXiv:2408.00118, abstract (complementary notebook answer, quoted). The ENSy scope document (main notebook, `ENSy_v2.1.2_plano_implementacao.md`, Sec. 2) froze three models (Qwen, Gemma, BERT); the extension to six is the author's later decision and should be stated as such.

---

## B5. Cross-machine reproducibility

Checks of method preservation:

1. **Isomap, `eigen_solver="dense"`.** Tenenbaum et al. (2000, Table 1, step 3, p. 2321) set the coordinates from the top eigenvalues and eigenvectors of τ(D_G); the text says the global minimum "is achieved by setting the coordinates y_i to the top d eigenvectors of the matrix τ(D_G)" (p. 2320). The paper prescribes no eigensolver (main notebook answer). scikit-learn 1.6.1 builds G = −0.5·D_G² and passes it to `KernelPCA` (`sklearn/manifold/_isomap.py` l. 308 to 310, 331 to 333), whose centring gives τ(D_G). The dense solver computes this exactly; ARPACK approximates it. The change makes the implementation closer to the definition, not further.
2. **UMAP a, b.** In the pinned environment on this AVX-512 machine, `find_ab_params(1.0, 0.1)` returns (1.57694346046584, 0.8950608779639974), exactly the values written in `ensy/projection.py`; with `ENSY_NATIVE_KERNELS=1` it returns (1.5769434602697652, 0.8950608778515733), the AVX-512 values in the comment. When a and b are given, umap-learn 0.5.7 skips the fit (`umap/umap_.py` l. 2382 to 2383, `if self.a is None or self.b is None`). McInnes et al. (2018, Sec. 4.1, Eq. 17) call a and b "user-defined positive values" with a fitting procedure in Definition 11. So the written values are the fit for spread 1, min_dist 0.1; the method is unchanged.
3. **numba.** The numba documentation says `NUMBA_CPU_NAME=generic` makes the feature list default to empty, and features are given as `+f,-f`. It does not say what a named CPU does to the feature list; the author's statement that a name alone keeps the host's features is an observation of theirs, and the paper must word it as measured, not as documented behaviour.
4. **Scope of the claim.** umap-learn's reproducibility page promises exact reproduction only "provided that the platform and dependency versions are the same", and it notes that a fixed `random_state` makes the layout optimisation single-threaded. ENSy's bit-identity across an AVX-512 Xeon and an AVX2 i9 is therefore beyond the library's guarantee; it is an empirical result for two machines.

**Decision:** accept all four fixes as method-preserving. Text: "bit-identical on the two machines tested (2-core AVX-512 Xeon, 32-thread AVX2 i9-13900K); umap-learn guarantees exact reproduction only on the same platform and dependency versions". Keep my round-2 caveat in the Limitations: bit-identity is not stability (a 1-ulp input change gives another t-SNE layout; round 2, Sec. 0.2).

**Sources:** Tenenbaum, J. B., de Silva, V., Langford, J. C. (2000), "A global geometric framework for nonlinear dimensionality reduction", Science 290, p. 2320, Table 1 step 3 p. 2321, note 19 p. 2323 (main notebook answer, quoted). McInnes et al. (2018), Sec. 4.1, Eq. 17 (main notebook answer). umap-learn documentation, "UMAP Reproducibility" (complementary notebook answer, quoted). Numba documentation, "Environment variables", `NUMBA_CPU_NAME` / `NUMBA_CPU_FEATURES` (complementary notebook answer, quoted). Local code: `umap/umap_.py` 0.5.7, `sklearn/manifold/_isomap.py` 1.6.1 (read in the venv).

---

## B6. New analyses: lemma control, wordfreq, unambiguous subset (my field)

All numbers from `b3_lex.out` (old dataset, four models, original space, K = 10).

### Lemma control (WordNet lemmatizer via NLTK)

NLTK's `WordNetLemmatizer.lemmatize` uses WordNet's `_morphy`, takes a part of speech (default noun) and "Returns the input word unchanged if it cannot be found in WordNet" (NLTK API page). ENSy lemmatises nouns as nouns and verbs as verbs and leaves function words as their own lemma (`ensy/lexical.py`). On the 438 words this gives 105 same-lemma pairs, 88 within a category (`bank`/`banks`, `came`/`come`) and 17 across categories (`increase` noun / `increased` verb, `plan` / `planned`).

| Model | 10-NN purity | share of 10-NN that are same-lemma (within category) | purity, all same-lemma excluded | purity, only within-category same-lemma excluded |
|---|---|---|---|---|
| Qwen | 0.830 | 0.040 | 0.824 | 0.820 |
| GPT-2 | 0.836 | 0.039 | 0.830 | 0.826 |
| Gemma 2 | 0.822 | 0.040 | 0.809 | 0.805 |
| BERT | 0.768 | 0.040 | 0.760 | 0.756 |

Inflections explain about 1 point of purity. One design flaw: `lemma_control` excludes all same-lemma pairs, including the 17 cross-category ones, which are wrong-category neighbours; removing them raises purity. The strict control excludes only within-category partners (last column; 0.004 to 0.006 lower). Note also that the lemmatizer is POS-conditioned by the label it is supposed to control for; this is unavoidable for English and should be stated.

### Frequency: PTB counts vs wordfreq

wordfreq's Zipf value is "the base-10 logarithm of the number of times it appears per billion words"; the large English list covers words seen "at least once per 100 million words" from Wikipedia, subtitles, news, Google Books, OSCAR web text, Twitter and Reddit, and is "a snapshot of language usage through about 2021" (wordfreq README). On the 438 words, Spearman(PTB count, Zipf) = 0.497 only. More important, the two frequencies behave very differently as predictors of category:

- 10-NN category purity of a "frequency-only" neighbourhood (neighbours by |difference in log frequency|): 0.661 with log PTB counts, 0.455 with Zipf (chance 0.333).

The PTB counts carry category information because of how the sample was built (all available function words, the most frequent nouns and verbs of a 100,676-token sample; `ensy/dataset.py` docstring), so a PTB-tercile control removes part of the category signal itself. Zipf is the appropriate control; the PTB control may stay as a second row.

The chance level of the reported quantity is wrong in the paper's framing. `frequency_controls` reports "category purity across terciles" (only neighbours from another tercile counted), and the paper compares tercile purity to 1/3. The chance level of the across-tercile purity is the same-category share among cross-tercile pairs: 0.254 with PTB terciles, 0.288 with Zipf terciles, not 1/3.

| Model | across PTB terciles | across Zipf terciles | combined control* |
|---|---|---|---|
| chance | 0.254 | 0.288 | 0.283 |
| Qwen | 0.732 | 0.792 | 0.741 |
| GPT-2 | 0.739 | 0.793 | 0.712 |
| Gemma 2 | 0.714 | 0.782 | 0.726 |
| BERT | 0.640 | 0.740 | 0.643 |

\* 380 unambiguous words, same-lemma partners excluded, only neighbours from a different Zipf tercile.

### Unambiguous subset (category share >= 0.9)

380 of 438 words (126 nouns, 125 verbs, 129 function words; chance 0.333). Purity rises to 0.869 / 0.871 / 0.854 / 0.796 (Qwen, GPT-2, Gemma 2, BERT): words whose PTB category is mixed account for part of the impure neighbours, as expected. The 0.9 threshold is a choice; it is acceptable if stated with the counts.

**Decision:** adopt the three controls, with these corrections: (1) `lemma_control` excludes only within-category same-lemma pairs (or reports both); (2) every across-tercile purity is printed next to its own chance level (0.25 to 0.29 here), computed in the code; (3) wordfreq Zipf is the primary frequency control, PTB the secondary, with the Spearman between them and the frequency-only purity (0.455 vs 0.661) reported in one sentence that explains why; (4) the paper reports the combined control (one row per model). The wordfreq version (3.1.1) and the "snapshot through about 2021" caveat go in the Methods. `requirements.txt` pins wordfreq, but the review venv lacked it: the CI must install it.

**Sources:** NLTK API, `nltk.stem.wordnet`, https://www.nltk.org/api/nltk.stem.wordnet.html (fetched). wordfreq README, https://raw.githubusercontent.com/rspeer/wordfreq/master/README.md (fetched); the Zenodo record in the complementary notebook holds only release notes (its answer says so). ENSy: `ensy/lexical.py`, `ensy/experiment.py` l. 188 to 252, `b3_lex.out`.

---

## B7. Frame rate with a GPU

Browsers call `requestAnimationFrame` at a frequency that "will generally match the display refresh rate" (60 Hz common, 75, 120, 144 Hz also widely used), and pause it "in background tabs or hidden iframes" (MDN). An FPS figure is therefore capped by the display, and a measurement in an unfocused tab is invalid. The scope document fixes what to profile: "FPS / frame time, CPU time do loop de seleção por reticle, Número de draw calls, Memória aproximada de GPU" (Sec. 8.4), and the success criterion says thresholds are "fixados somente após medição em hardware/navegador real" (Sec. 12).

**Decision:** a fair report gives, at N = 438 and at the 3,000-point import limit, with labels on and off: median and 95th/99th percentile frame time (ms) over a stated number of frames, not FPS alone; the display refresh rate and whether the result is at the cap; reticle-selection CPU time, draw calls and approximate GPU memory (the four metrics of the plan); browser and version, the ANGLE backend string and GPU/driver as reported by the browser, OS (WSL2), canvas resolution and devicePixelRatio; foreground tab. The software-rendering numbers stay next to the GPU ones. No threshold is called "met" unless it was stated before the measurement (Sec. 12 of the plan).

**Sources:** MDN, `Window.requestAnimationFrame()`, https://developer.mozilla.org/en-US/docs/Web/API/Window/requestAnimationFrame (fetched). ENSy scope document, `ENSy_v2.1.2_plano_implementacao.md`, Sec. 8.4 and 12 (main notebook answer, quoted).

---

## B8. Deferred by decision: user evaluation and the physical DualShock 4

The scope document lists among the non-objectives "Interface para usuários externos ao laboratório" (Sec. 3), and it does not mention a gamepad at all (main notebook answer). User evaluation is therefore out of scope by the original plan, and the gamepad is an addition beyond it. The W3C Gamepad specification defines the "standard" mapping as controls "mapped to the Standard Gamepad layout" and recommends that user agents remap recognised devices to it (Sec. 14); it is a Working Draft (19 November 2026).

**Decision:** move both items out of the Limitations (l. 1316 to 1319) into a "Scope" paragraph in Section I or IV: "As planned, the viewer is a laboratory instrument; it was not evaluated with users, and no claim in this paper depends on its usability (Sec. 3 of the plan). Gamepad input reads the W3C standard mapping (a Working Draft) and was verified with a simulated DualShock 4 in Chromium; physical controllers were not part of the tests." Then check that no sentence elsewhere claims ease of use or exploration benefits (the current text at l. 618 to 622 already says the measures carry the conclusions, which is correct). Table "Gamepad Controls (DualShock 4 Labels)" stays, with "labels of the standard mapping" in the caption.

**Sources:** ENSy scope document, Sec. 3 (main notebook answer, quoted). W3C, "Gamepad", Working Draft 19 November 2026, https://www.w3.org/TR/gamepad/ (fetched, first 100,000 characters), GamepadMappingType and Sec. 14.

---

## C1. The most faithful technique depends on K

ENSy (`results/main_c2416895b599.json`, `curves_full.R_NX`): at K = 1, t-SNE is best in all four models (p = 5: 0.812 to 0.904); at K = 30 UMAP is best in all four (0.346 to 0.459); at K = 100 Isomap in three (0.364 to 0.491) and PCA in BERT (0.370 vs Isomap 0.360).

Published support: Lee and Verleysen (2009, Sec. 5, p. 1440) show that the ranking of methods changes with K ("the crossing of CCA and NLM curves for K ≈ 500 in Fig. 3") and argue for reading Q_NX and B_NX "over the whole range 1 ≤ K ≤ N − 1" (p. 1442). They did not include t-SNE (Fig. 10 lists the ten methods). For t-SNE specifically: van der Maaten and Hinton (2008, Sec. 6) say t-SNE "reduces the dimensionality of data mainly based on local properties"; Kobak and Linderman (2021) show that UMAP's apparent global advantage over t-SNE "can be entirely attributed to different choices of initialization"; Böhm et al. (2022, Sec. 8) recommend default t-SNE for "fine clusters and the local neighborhood structure" and UMAP or more exaggeration for global structure. ENSy's t-SNE uses PCA initialisation and UMAP spectral (`ensy/projection.py`), so the UMAP vs t-SNE ordering at K = 30 is a statement about the configured implementations (the paper already says so for H3).

**Decision:** keep, worded: "On these data, the best configuration changes with K: t-SNE at K = 1, UMAP at K = 30, Isomap (PCA in BERT) at K = 100. That the ranking of methods depends on the neighbourhood size is known (Lee and Verleysen 2009, Fig. 3), and t-SNE's local emphasis is the method's design (van der Maaten and Hinton 2008, Sec. 6); the UMAP vs t-SNE order depends on initialisation (Kobak and Linderman 2021)." Recompute for six models; no generalisation beyond them.

**Sources:** Lee, J. A., Verleysen, M. (2009), "Quality assessment of dimensionality reduction: rank-based criteria", Neurocomputing 72, Sec. 3 Eq. 23 p. 1437, Sec. 5 p. 1440 to 1442, Figs. 3 and 10 (complementary notebook answer, quoted). van der Maaten and Hinton (2008), Sec. 6 p. 2596. Kobak, D., Linderman, G. C. (2021), "Initialization is critical for preserving global data structure in both t-SNE and UMAP", Nat. Biotechnol. 39 (bioRxiv preprint abstract, complementary notebook answer, quoted). Böhm, J. N., Berens, P., Kobak, D. (2022), "Attraction-repulsion spectrum in neighbor embeddings", JMLR 23, abstract and Sec. 8 p. 17 (complementary notebook answer, quoted).

---

## C2. t-SNE perplexity 30 extrusive; perplexity 5 small and not robust

ENSy: B_NX(10) at p = 30 is −0.049 to −0.026 over the five seeds in all four models (`results/sensitivity_*.json`) and −0.068 to −0.021 over the variants (paper, robustness table). At p = 5, BERT's seed range is −0.009 to +0.002.

Published results: I found no published measurement of B_NX for t-SNE. Lee and Verleysen (2009) define the sign ("positive for intrusive embeddings and negative for extrusive ones", Eq. 23, p. 1437) and show a behaviour reversal with scale for CCA: "This method is known to be 'extrusive' and it indeed tears the sphere. Locally, however, noise must be flattened, what corresponds to an intrusive behavior" (Sec. 5). So a sign that depends on the scale has precedent, but not for t-SNE or perplexity. Venna et al. (2010, Sec. 4.6.3) show that t-SNE's cost is the λ = 1 case of NeRV, "a method that maximizes recall"; a recall-maximising method avoids missing neighbours, so this interpretation does not by itself predict extrusive behaviour, and it must not be cited as support. (The complementary notebook's answer offered an "extrusive on global scales" reading of t-SNE without a quotation; I do not use it.) Wattenberg et al. (2016) note that "at low perplexity, local effects and meaningless 'clumping' take center stage", consistent with p = 5 being fragile.

**Decision:** reword to claim only what ENSy measured: "On these data, B_NX(10) of t-SNE is negative at perplexity 30 in every model, seed and variant tested (−0.068 to −0.021); at perplexity 5 it is small and its sign changes with the seed (BERT) and the gradient approximation (Qwen). We know of no published measurement of t-SNE's B_NX; Lee and Verleysen (2009) report a comparable change of sign with scale for CCA." Remove any sentence that presents extrusiveness as a known property of t-SNE.

**Sources:** Lee and Verleysen (2009), Eq. 23 p. 1437, Sec. 5 (complementary notebook answer, quoted). Venna, J., Peltonen, J., Nybo, K., Aidos, H., Kaski, S. (2010), "Information retrieval perspective to nonlinear dimensionality reduction for data visualization", JMLR 11, Sec. 2.2.3 p. 456, Sec. 4.6.3 p. 476 to 477, Sec. 6 p. 488 (complementary notebook answer, quoted). Wattenberg, M., Viégas, F., Johnson, I. (2016), "How to use t-SNE effectively", Distill (complementary notebook answer, quoted).

---

## C3. Categories already coherent in the original space; only UMAP increases purity everywhere (my field)

### Is the coherence real, and is it lexical, inflectional or frequency-driven?

ENSy's 10-NN purity in the original spaces is 0.768 to 0.836 (chance 0.333; `results/main_*.json`). Section B6 shows it survives every lexical control I could build: within-category lemma exclusion (0.756 to 0.826), the 380 unambiguous words (0.796 to 0.871), neighbours from another Zipf tercile only (0.740 to 0.793, chance 0.288), and all three together (0.643 to 0.775, chance 0.283).

Published support that word-class information is present in non-contextual input embeddings: Tenney et al. (2019, Sec. 4 and Table 2) train probes on a "lexical" baseline that for GPT and BERT uses "the learned subword embeddings from the full model", and obtain part-of-speech F1 of 88.4 (BERT base), 88.1 (BERT large) and 88.2 (GPT), against 94.9 to 97.0 with context; they attribute the small gain from context on POS "to the strength of word-level priors" (Sec. 5). That is a trained probe on token occurrences, not k-NN purity on word types, so it supports the existence of the information, not ENSy's numbers. Mu and Viswanath (2018, Sec. 2.1, Fig. 2) and Gao et al. (2019, Sec. 1, 4.2) show that frequency organises static embeddings, which is why the frequency control is needed; the controls above show frequency does not explain the purity here.

### Why purity is lowest in BERT, and why projections raise it there

Radovanović et al. (2010, Sec. 7.1.1) define "bad" k-occurrences (a point in the k-NN list of a point of another class) and show that "strong regular hubs are now more prone to 'pick up' bad k-occurrences than non-hub points" (p. 2515). In ENSy's spaces (`b3_badhubs.out`), the share of cross-category 10-NN slots taken by hubs (N10 >= 30) is 5.2% (Qwen), 16.4% (GPT-2), 35.0% (Gemma 2) and **51.8% (BERT, 17 hubs)**. Projections to 3-D have almost no hubs (paper: largest 10-occurrence 18 to 24), so they free those slots. This explains why every projection raises BERT's purity (0.768 → 0.783 to 0.852) and why centring does (→ 0.826).

### "Only UMAP increases purity in every model"

ENSy (`results/main_*.json`, `quality.knn_purity`): UMAP raises purity in all four (+0.018 to +0.084); PCA, t-SNE and Isomap raise it in some models and lower it in others. I found no published measurement of category purity before and after projection for these methods. Böhm et al. (2022, abstract) relate UMAP to t-SNE with stronger attraction and report that "stronger repulsion can better represent discrete cluster structures and yields higher kNN recall"; that concerns cluster representation and kNN recall, not label purity, and gives no prediction for this result. It stays an ENSy measurement.

**Decision:** keep both parts, with the controls reported and the wording restricted: "In the original spaces, 77% to 84% of the 10 nearest neighbours share the category (chance 33%). With inflections of the same lemma excluded, restricted to the 380 words whose PTB category is unambiguous and counting only neighbours of a different wordfreq frequency tercile, 64% to 78% (chance 28%). Word-class information in non-contextual embeddings is known from probing (Tenney et al. 2019, Table 2). In BERT, 52% of the cross-category neighbour slots are taken by 17 hubs, which the projections do not reproduce; this is why every projection raises BERT's purity. On these data only UMAP raises purity in every model; we know of no published comparison."

**Sources:** Tenney, I. et al. (2019), "What do you learn from context? Probing for sentence structure in contextualized word representations", ICLR, arXiv:1905.06316, https://arxiv.org/pdf/1905.06316v1.pdf (fetched): Sec. 4, Sec. 5, Table 2. Radovanović et al. (2010), Sec. 7.1.1 p. 2514 to 2515, Sec. 7.1.2 p. 2515 (complementary notebook answer, quoted). Mu and Viswanath (2018), Sec. 2.1, Fig. 2 (fetched). Gao, J. et al. (2019), "Representation degeneration problem in training natural language generation models", ICLR, arXiv:1907.12009, https://arxiv.org/pdf/1907.12009 (fetched): Sec. 1, 3.2, 4, 4.2. Böhm et al. (2022), abstract. A web search for further work on POS information in static input embeddings returned Tenney et al. and the survey arXiv:2010.01063, which I did not open and do not cite.

---

## C4. BERT has the most hub-concentrated geometry and the lowest Q_NX (my field)

ENSy (`results/main_c2416895b599.json`): hubness skewness 6.85 and largest 10-occurrence 178 in BERT (Gemma 2: 5.21, 135; GPT-2 1.58, 47; Qwen 1.36, 39); Q_NX(10) lowest for BERT under every projection (PCA 0.182, t-SNE p5 0.433, p30 0.416, UMAP 0.425, Isomap 0.201), with Gemma 2 within the paired range for t-SNE and UMAP (paper, model-comparison table).

What the literature says, and what it does not:

1. **Radovanović et al. (2010).** Hubness is the skewness of N_k (Sec. 3.2, p. 2492); it "depends on the intrinsic rather than embedding dimensionality" (Sec. 4.3, p. 2496); hubs are close to the data-set mean (Sec. 4.2 to 4.4). In ENSy, Spearman(N10, cos to the sample mean) is positive in all four models (+0.17 to +0.72, `b3_centre.out`), as predicted, and centring cuts BERT's skewness from 6.85 to 1.58 (`results/main_*.json`), as Suzuki et al. (2013, Sec. 8) report for centring in general. The literature supports the mechanism "hubs near the centre, removed by centring"; it does not say BERT should have more hubs than the others.
2. **Gao et al. (2019).** Tied-weight generation models learn embeddings that "degenerate into a narrow cone" (Sec. 1, 3.2, Fig. 1a: a Transformer on WMT14 En-De; an LSTM translation model in Sec. 3.1); the mechanism pushes rare words "towards the negative directions of most hidden states" (Sec. 1), with rarely seen words behaving like unseen ones (Sec. 4.2). The paper does not study BERT. In ENSy the BERT hubs are exactly rare words: 16 of its 17 hubs (N10 >= 30) are in the lowest wordfreq tercile, median Zipf 3.97 against a sample median of 5.23; in the three decoders the hubs are frequent, mostly function words (median Zipf 6.52 to 7.07; 4 of 5, 8 of 14 and 14 of 17 function words) (`b3_hubs.out`). The top BERT hubs are `disclosed` 178, `expects` 176, `analysts` 99, `purchasing` 94, `priced` 79 (`b3_lex.out`). This is consistent with Gao et al.'s rare-word mechanism, but it is an extrapolation from generation models to a masked-LM with a tied decoder; it must be worded as consistency, not as an explanation. Zipf is a proxy for frequency in BERT's training corpus, not that frequency.
3. **Mu and Viswanath (2018).** The common mean has norm 1/6 to 1/2 of the average word-vector norm in classical embeddings (Sec. 2, Table 1), and top directions encode frequency (Sec. 2.1, Fig. 2). ENSy's mean of unit vectors has norm 0.480 in BERT and 0.514 in GPT-2, so a strong common direction alone does not single out BERT (GPT-2 has the same and few hubs). Hubness is not a function of anisotropy alone on these data.
4. **Ethayarajh (2019).** Includes "the input layer of each contextualizing model as its 0th layer" as a non-contextual baseline (Sec. 3.1) and adjusts all measures by an anisotropy baseline, the average cosine of uniformly sampled words (Sec. 3.4, Eq. 4). The main notebook's answer reads Fig. 1 as about 0.11 for BERT and 0.62 for GPT-2 at layer 0; I could not verify that reading against the figure, and whether layer 0 includes position embeddings is not stated in what I read, so I do not compare it with ENSy's 0.229 and 0.263. Ethayarajh does not discuss hubs. Cite him only for the anisotropy baseline.
5. **Q_NX link.** Round 2 (C, accepted by all) showed hubs explain where missing neighbours concentrate, not the ordering by themselves; the paired ranges (Section A3) now decide whether BERT is the lowest. The four-model result is BERT ≤ Gemma 2 < Qwen, GPT-2; for six models, RoBERTa and ModernBERT must be measured before any sentence about "BERT" generalises to encoders (Section B4).

**Decision:** keep, worded as a description with the consistent literature: "BERT's input embeddings have the strongest hubs (10-occurrence skewness 6.85; one word among the 10 nearest neighbours of 178 of 438 words). Unlike the decoders, whose hubs are frequent function words, BERT's hubs are rare content words (16 of 17 in the lowest frequency tercile), consistent with the degeneration of rare-word embeddings that Gao et al. describe for tied-weight generation models. Hubs lie near the sample mean, as Radovanović et al. predict, and centring removes BERT's hubs (skewness 1.58) and its Q_NX deficit; the latter holds with means from content or function words only. Under every projection BERT has the lowest Q_NX(10) or is not distinguished from Gemma 2." All six-model numbers to be recomputed; no causal verb.

**Sources:** Radovanović et al. (2010), Sec. 1 p. 2488, Sec. 3.2 p. 2492, Sec. 4.2 to 4.4 p. 2494 to 2498, Sec. 7.1 p. 2514 to 2515 (complementary notebook answer, quoted). Suzuki et al. (2013), Sec. 8 p. 622. Gao et al. (2019), arXiv:1907.12009 (fetched), Sec. 1, 3.1, 3.2, 4, 4.1, 4.2, Fig. 1. Mu and Viswanath (2018), arXiv:1702.01417 (fetched), Sec. 2, 2.1, Table 1, Fig. 2. Ethayarajh, K. (2019), "How contextual are contextualized word representations?", EMNLP, arXiv:1909.00512, Sec. 3.1, 3.4 Eq. 4 (main notebook answer, quoted; the complementary notebook has only the abstract).

---

## Summary of decisions

| Item | Decision |
|---|---|
| A1 | Keep reflection (O(3)); text "rotated or reflected", layouts defined up to isometry |
| A2 | Sample mean accepted as final; restate it as the mean of the 438 words (category-balanced), not ABTT nor the vocabulary mean; report the content/function-mean check; only BERT's result is robust to it; I withdraw my round-2 softmax argument (it concerns the output role) |
| A3 | Re-projected resampling is the analysis for all model differences; 50 repetitions with sign count k/50, `N_evaluated_min`, "robustness range"; fixed-layout table to the appendix or removed |
| B4 | Six models accepted; RoBERTa = GPT-2's BPE re-indexed (fairseq recipe, not Liu Sec. 4.4 alone); tokeniser fixed, corpus/recipe not; 3 vs 3 supports description only (complete separation has p = 1/20); DeBERTa-v3 and ModernBERT-large rejected |
| B5 | All four fixes preserve the method; claim bit-identity for the two machines tested only |
| B6 | Adopt with fixes: within-category lemma exclusion, correct chance for across-tercile purity, wordfreq as primary frequency control, combined control reported |
| B7 | Frame-time percentiles, refresh rate, the plan's four metrics, full environment string, foreground tab |
| B8 | Move to a Scope paragraph citing the plan's non-objectives; gamepad = W3C standard mapping, simulated controller |
| C1 | Keep, cite Lee and Verleysen 2009 and Kobak and Linderman 2021 |
| C2 | Reword to ENSy's measurement; no published B_NX for t-SNE; CCA precedent only |
| C3 | Keep with lexical controls (64% to 78% vs 28%) and Tenney et al. 2019; BERT's low purity is 52% hub-taken bad slots; "only UMAP" is ENSy-only |
| C4 | Keep as description; BERT hubs are rare content words (consistent with Gao et al.), decoder hubs are function words; no causal claim |

**Recommendation:** minor revisions, conditional on the six-model run reproducing the four-model patterns; every number above must be regenerated from it.

Items of the user's memory used: none.

---

## Round 3 consensus

Material: `docs/review/round3_consensus_brief.md`; `reviewerA_round3.md` and `reviewerC_round3.md`; the committed six-model results `results/*_ec2845ada9e9.json` (dataset hash `ec2845ada9e9...`, run 51364677911). New scripts in `/home/claude/review_round3/B/`: `b3_consensus.py` (decision rules on `resampling_*.json` and `main_*.json["model_comparison"]`) and `b3_c_check.py` (C1 to C4 against all four result files), outputs in the `.out` files of the same names. Every number below comes from those outputs. RoBERTa and ModernBERT embeddings are not on this machine, so the analyses I ran on vectors (lemma, hubs by frequency, bad hubs) stay four-model; I mark each such case.

### 1. Model differences (A3): one rule

What the three rules give on the 75 Q_NX(10) cells (15 pairs × 5 configurations; `b3_consensus.out`):

| Rule | cells where zero is excluded |
|---|---|
| A: fixed layout (200 subsets) and re-projection (50), both at ±1.96 SD | 41 |
| B (mine): re-projection, mean ± 1.96 SD, k/50 reported | 43 |
| C: re-projection, mean ± 2.94 SD (Bonferroni over 15 pairs) | 29 |
| re-projection, delete-d jackknife interval | 25 |
| sign identical in all 50 repetitions | 39 |

Two facts settle it. First, adding the fixed-layout condition (A) removes only 2 of 43 cells: it adds little, and it brings back an analysis that omits projection variability, so I keep my objection to requiring it. Second, 14 cells pass at 1.96 and fail at 2.94, and in 9 of them all 50 repetitions have the same sign (for example PCA Qwen − BERT, 50/50 positive, mean +0.025, SD 0.011). With 225 intervals, Demšar (2006, Sec. 3.2, quoted by C from notebook d811) says listing the cells that pass "makes little sense" without control of the family-wise error. That holds whether or not the cell has a unanimous sign. I therefore accept C's threshold for any ordering stated in words. The point estimate also matters: in t-SNE p = 30 Qwen − RoBERTa the full-sample difference is −0.005 while the subsample mean is −0.033 (`b3_consensus.out`). So the rule must also require that the full-sample difference has the same sign.

**Final rule I accept:** the paper states an ordering between two models (Abstract, Discussion, Conclusion) only if, in the re-projection analysis (`resampling_*.json`), mean ± 2.94 SD excludes zero and the full-sample difference has the same sign. Otherwise the pair is "not distinguished". The table reports, for every cell, the full-sample difference, mean ± 1.96 SD, k/50 and a mark for cells that pass at 2.94. The wording is "robust to the choice of words in this list and to the seed", never "significant". The fixed-layout table goes to the appendix as a decomposition of the variance, as C proposes. In this run, Isomap skipped no repetition in any pair (`skipped` = 0 for every pair).

### 2. Reproducibility wording (B5)

I checked C's two findings in the installed sources. umap-learn 0.5.7 sets `self._input_distance_func = dist.named_distances[self.metric]` (`umap/umap_.py` l. 1881). For fewer than 4,096 dense points it calls `pairwise_distances(X[index], metric=_m)` with that callable (l. 2550 to 2555), so UMAP's cosine distances are not a BLAS product. numba 0.68.0 `core/config.py` l. 306 to 309 defaults `NUMBA_CPU_FEATURES` to `""` only for `NUMBA_CPU_NAME=generic` and to `None` otherwise. That confirms the author's observation that a name alone keeps the host's features, so my round-3 note that this was undocumented is superseded: it is documented in the source, though not in the documentation page. I did not repeat C's BLAS thread experiment.

Agreed claims the paper may make:
1. **BLAS.** "The float32 cosine-distance matrix that scikit-learn computes for t-SNE depends on the BLAS thread count; BLAS runs single-threaded." Withdraw "caps at the core count" and "identical with 1 or 2 threads" (not reproduced by C), and remove UMAP from this cause.
2. **NumPy SIMD.** "NumPy's AVX-512 loops change the last digits of umap-learn's `find_ab_params` (a = 1.5769434602697652 vs 1.57694346046584 for spread 1, min_dist 0.1, verified on this machine). a and b are written out with the AVX2 fit, which is umap-learn's own fit for these parameters." The NumPy pin is a second guard, redundant for UMAP once a and b are fixed.
3. **numba.** "numba compiles for the host unless both `NUMBA_CPU_NAME` and `NUMBA_CPU_FEATURES` are set (numba 0.68.0 `core/config.py` l. 306 to 309)."
4. **Isomap.** "ARPACK started from a random vector on every call; the dense solver computes Tenenbaum et al.'s step 3 exactly."
5. **t-SNE OpenMP.** "The Barnes-Hut normalisation term is a parallel reduction whose combination order is not fixed; t-SNE runs single-threaded." Present this as the fix that removed the last observed difference, not as a proven sole cause (C's wording).
6. **Scope.** "The 30 main layouts were bit-identical on the processors tested (the CI runner of run 51364677911 and an i9-13900K) with the pinned versions; umap-learn guarantees exact reproduction only on the same platform and dependency versions. Bit-identity is not stability."

### 3. Other points where decisions differed

- **Lemma control:** A, C and I agree on within-category exclusion as the control. Now implemented (`knn_purity_excluding_lemma_within`). Accepted.
- **Frequency control:** all three accept Zipf as primary and PTB as secondary, with the cross-tercile chance level. Now implemented (`chance_across_terciles` 0.289 Zipf, 0.255 PTB in BERT; `main_*.json`). Accepted. I withdraw my request for the "combined control" as a required table row: it is not in the code, and the separate controls carry the conclusion. It may go in one sentence with the four-model values marked as such.
- **0.9 threshold:** no reviewer asked for a change. Kept, with the counts (126/125/129).
- **C2 wording:** A requires the K range in the claim and C requires the five-seed check. I accept both. The six-model numbers change my round-3 sentence (see 4, C2).
- **A3 percentile vs mean ± SD:** A and C reject a percentile range from 50 values. The code now uses mean ± 1.96 SD. Accepted; my "central 95% range" wording is withdrawn.
- **B4 RoBERTa:** the coordinator reports a test (`tests/test_models.py::test_roberta_uses_gpt2_tokens_and_merges`) asserting that RoBERTa's vocabulary contains every GPT-2 token plus 8 others, with an identical `merges.txt`. I read the test but could not run it here (it needs the Hub). The configured vocabulary sizes 50,257 and 50,265 (`main_*.json`, `original_space.*.config`) agree with "+8". I accept "shares GPT-2's tokens and merges, re-indexed, verified in `tests/test_models.py`", which supersedes my fairseq-based wording. "Balance" is dropped as a justification, as C requires; I agree.
- **C4 mechanism:** C cites Radovanović's intrinsic-dimension argument (GPT-2 has the same width and weak hubs); I cite Gao's rare-word degeneration. Both are "consistent with", and neither may be causal. I accept C's sentence plus one clause on the frequency of BERT's hubs (marked four-model, below).

### 4. C1 to C4 against the six-model results (`b3_c_check.out`)

**C1 (supported, one refinement).** At K = 1 the best configuration is t-SNE p = 5 in all six models (0.810 to 0.899). At K = 30 it is UMAP in all six (0.353 to 0.464). At K = 100 it is Isomap in Gemma 2, GPT-2 and ModernBERT and PCA in BERT; in Qwen (0.360/0.360) and RoBERTa (0.390/0.390) PCA and Isomap are equal to three decimals. Wording: "Isomap or PCA at K = 100 (equal in two models)".

**C2 (my round-3 wording needs a correction).** With perplexity 30, B_NX(10) < 0 in all six models over the five seeds (−0.053 to −0.029; `sensitivity_*.json`) and in every robustness variant over five seeds (−0.068 to −0.018; `robustness_*.json`), at K = 10. With perplexity 5 the sign is now **positive in all six models and all five seeds** (+0.0005 to +0.034). It crosses zero only in BERT with the exact gradient (−0.0021 to +0.0064). It no longer "drops to zero in Qwen with the exact gradient" (Qwen exact: +0.0055 to +0.0162), and "the sign changes with the seed in BERT" (my round-3 text) is withdrawn. New wording: "At K = 10, t-SNE is extrusive with perplexity 30 (B_NX −0.068 to −0.018 over six models, five seeds and three variants) and weakly intrusive with perplexity 5 (+0.0005 to +0.034 over six models and five seeds; BERT's range includes zero with the exact gradient). We know of no published B_NX values for t-SNE."

**C3 (supported, extended to six models).** Original-space 10-NN purity is 0.768 (BERT) to 0.859 (RoBERTa), chance 0.333. Under the controls:

| Control | range over the six models |
|---|---|
| within-category lemma exclusion | 0.758 to 0.850 |
| unambiguous subset | 0.797 to 0.900 |
| neighbours from another Zipf tercile only (chance 0.289) | 0.742 to 0.819 |

UMAP raises purity in all six models and in all five seeds: its lowest seed exceeds the original in every model (BERT 0.840 vs 0.768; RoBERTa 0.895 vs 0.859). The claim "only UMAP" still holds. Isomap raises purity in five of six models (not Qwen, 0.813 vs 0.831, one seed), and t-SNE p = 30 lowers it in BERT (0.762) and GPT-2 (0.813). My sentence that every projection raises BERT's purity is wrong for t-SNE p = 30 (0.762 vs 0.768) and is withdrawn. The 52% share of BERT's cross-category slots taken by hubs is a four-model, old-dataset number (`b3_badhubs.out`) and must be recomputed before it goes in the paper. The `original_space` block does not store it.

**C4 (supported for BERT; must not be extended to encoders).** BERT has the strongest hubs of the six (skewness 6.83, largest 10-occurrence 177), then Gemma 2 (5.22, 135) and ModernBERT (3.73, 69). RoBERTa has the weakest (1.26, 41) despite sharing GPT-2's tokens; its mean cosine is 0.043 against GPT-2's 0.263. BERT has the lowest Q_NX(10) under all five configurations, and Gemma 2 is second lowest in all five. Under the agreed rule (item 1), BERT is below Qwen, GPT-2, RoBERTa and ModernBERT in 16 of the 20 cells (not below Qwen in PCA; not below GPT-2 in t-SNE p = 5; not below RoBERTa or ModernBERT in PCA). It is never distinguished from Gemma 2. RoBERTa is among the three highest under all five configurations and ModernBERT under four (all but PCA, where it is fourth of six); under UMAP they are the highest two (0.511, 0.500). So the low-fidelity result is BERT's, not the encoders'. Centring cuts BERT's skewness to 1.61 (largest hub 37). The statement that BERT's hubs are rare content words (16 of 17 in the lowest Zipf tercile) was measured on the four-model dataset. One of the two replaced words, `appropriations`, was itself one of those hubs (10-occurrence 34 in BERT on the old dataset; `yen` 9), so the count must be recomputed on the six-model dataset before it is printed.

Wording: "BERT's input space has the strongest hubs of the six models (skewness 6.83; one word among the 10 nearest neighbours of 177 of 438 words), and BERT has the lowest Q_NX(10) under every configuration. By the paired rule it is not distinguished from Gemma 2, and it is below the other four models in 16 of the 20 paired cells (5 configurations × 4 models). The other two encoders are not low: RoBERTa, which shares GPT-2's tokens, and ModernBERT are among the most faithfully projected. Centring removes BERT's hubs (skewness 1.61). We describe these associations; we do not claim that hubs cause the lower Q_NX, nor anything about encoders as a class."

**Sources added in this step:** umap-learn 0.5.7 `umap/umap_.py` l. 1881, 2548 to 2556 and numba 0.68.0 `numba/core/config.py` l. 300 to 312, read in `/home/claude/venv312`. `tests/test_models.py` l. 82 to 92 (read, not run). Demšar (2006), Sec. 3.2, as quoted in C's round-3 report from notebook d811 (my own notebook answer covered the abstract and Sec. 5). All numbers: `b3_consensus.out`, `b3_c_check.out`.
