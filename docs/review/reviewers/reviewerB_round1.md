# Peer review, Reviewer B, round 1

Expertise: geometry of language model embedding spaces (anisotropy, frequency, hubness, input vs. contextual embeddings, tokenizers), distributional semantics and grammatical categories.

Material read: the whole of `docs/DOCS.tex` (1282 lines), `docs/figures/projections_gemma2_print.png`, `docs/figures/curves_bnx.png`, `ensy/dataset.py`, `ensy/models.py`, `ensy/projection.py` (parameters), `ensy/quality.py` (header), `data/dataset.json`, `results/main_c2416895b599.json`, and the matrices `/mnt/user-data/uploads/embeddings/*.npy`.

## 1. Summary of the work

The paper presents ENSy, an instrument that projects to 3D the rows of the static *input embedding* matrix of four models (Qwen 2.5 0.5B, Gemma 2 2B, GPT-2, BERT base) for 438 Penn Treebank words (146 nouns, 146 verbs, 146 function words, all single tokens in the four tokenizers), with PCA, t-SNE (p=5 and p=30), UMAP and Isomap, and measures the distortion with the co-ranking framework (M_T, M_C, Q_NX, B_NX, B_NX,i) and with Silhouette, Davies-Bouldin, SNS, ρ_D and r_dens. The main conclusions: the sign of the t-SNE B_NX follows the perplexity; every projection "inflates" the separation of the categories; fidelity differs between models independently of dimension; PCA inverts the local density.

## 2. Strengths

- Correct and well-justified delimitation of the object: static input matrix, not contextual states (Section II-A), which makes the four models comparable.
- Exemplary care with tokenisation: word-initial form with a space for BPE and SentencePiece (`models.py`, `surface_form`), requirement of a single, non-special token that decodes back to the word. The example `run` vs. `␣run` in Qwen (Section III-B) shows command of the problem.
- Extraction verified bit for bit against `get_input_embeddings()`, pinned revisions, dataset hash.
- Co-ranking implementation validated against scikit-learn and synthetic permutations, with an honest discussion of the sign convention of B_NX and of the divergence between the 2008 and 2009 versions of Lee and Verleysen.
- Use of SNS (Smelser et al.) instead of non-normalised stress, and report of the sensitivity analysis to seeds.
- Very frank limitations section on reproducibility on different hardware.

## 3. Problems

### Problem 1. The conclusion "every projection inflates the separation of the categories" is largely an artefact of distance concentration in the original space

- Category: error (methodological, of interpretation)
- Priority: high
- Passages: Abstract ("Second, every projection inflates the separation of the linguistic categories relative to the original space"); Section VI, paragraph "Projections inflate category separation" ("In the original spaces the reference categories are barely separated (Silhouette 0.025--0.048) ... A visually clean separation ... is thus weak evidence about the embedding space itself"); Section VI, "The hypothesis, part by part" ("every projection lowers DB far below its original-space value ... the separation H2 refers to is largely produced by the projection"); Table V (highdim).
- Explanation: Silhouette and Davies-Bouldin are ratios between means of distances. In the original space (unit vectors in 768 to 2304 dimensions) the pairwise distances are concentrated: I measured the relative contrast (standard deviation / mean of the pairwise distances) at 0.036 (Qwen), 0.051 (GPT-2), 0.052 (Gemma 2) and 0.058 (BERT), against 0.38 to 0.61 in the 3D projections, that is, about ten times smaller. With distances almost equal to one another, a(i) and b(i) become almost equal and the Silhouette is mechanically compressed towards zero, even if the neighbourhood structure is clearly categorical. This is the phenomenon described by Beyer et al. (1999): as dimension increases, the distance to the nearest neighbour approaches the distance to the farthest. A rank-based measure, insensitive to this compression, tells another story: the categorical purity of the 10 nearest neighbours (fraction of the 10-NN with the same category, chance = 0.33) is already **0.830 (Qwen), 0.836 (GPT-2), 0.822 (Gemma 2) and 0.768 (BERT) in the original space**, and the projections change it by only −0.030 to +0.079 (table in Section 4, analysis 3). PCA and t-SNE even reduce the purity in Qwen. Therefore the categories are **not** "barely separated" in the original space in the sense that matters to whoever reads a projection (neighbourhoods); what changes is the global scale of the distances. The claim that the separation "is largely produced by the projection" does not hold as it stands, and the reading of H2 inherits the problem.
- Sources: Beyer, Goldstein, Ramakrishnan, Shaft, "When Is 'Nearest Neighbor' Meaningful?", ICDT 1999, https://link.springer.com/chapter/10.1007/3-540-49257-7_15 (opened; the abstract states that the distance to the nearest neighbour approaches the distance to the farthest from 10 to 15 dimensions on). Radovanović, Nanopoulos, Ivanović, "Hubs in Space", JMLR 11, 2010, https://www.jmlr.org/papers/v11/radovanovic10a.html (opened).
- Proposed correction: (a) Rewrite conclusion 2 as "Silhouette and DB are not comparable between the original space and the projection, because the distances in the original space are concentrated (relative contrast 0.04 to 0.06 against 0.4 to 0.6 in 3D)". (b) Add a neighbourhood-based measure of separation, comparable across spaces: categorical purity of the K-NN (or cross-validated k-NN accuracy) in both spaces, next to s and DB, in Table IV/V. (c) Reread H2 with this measure: UMAP increases the purity in all models (+0.026 to +0.079); PCA and t-SNE stay close to the original. (d) If the Silhouette is to be kept as a reference in the original space, also report the relative contrast so that the reader understands the compression.

### Problem 2. Frequency (and length) is a structural confounder of the partition and of the neighbourhoods, and it is not discussed

- Category: weakness (high probability of being exploited by the examination panel)
- Priority: high
- Passages: Section III-C ("each category is cut to the size of the smallest one, keeping its most frequent forms"); Table II; Limitations, "Single-tokenisation bias" (the only mention of frequency in the paper, lines 1032 to 1034 of the .tex).
- Explanation:
  1. **Sample design.** The 146 function words are *all* the available function words (limiting category), with PTB frequency from 1 to 4759 (including `notwithstanding`, `whereby`, `aboard`), while nouns and verbs are the 146 most frequent of each class (nouns 24 to 260, verbs 12 to 628). The mean lengths differ (function words 4.4 letters, nouns 6.3, verbs 5.8). The token IDs (a proxy for frequency in the training corpus, since BPE and WordPiece vocabularies are approximately ordered by frequency; this is an approximation, not verified here for each tokenizer) have very different medians: in Qwen, 1360 for function words against 5713 for verbs; in Gemma 2, 1431 against 6194. Category, frequency and length vary together.
  2. **The main axis is frequency.** The Spearman correlation between the 1st principal component (centred data) and the token ID is |ρ| = 0.83 (Qwen), 0.88 (GPT-2), 0.88 (Gemma 2) and 0.90 (BERT); with length, |ρ| = 0.54 to 0.62. This reproduces, in current language models, the finding of Mu and Viswanath (2018) that the dominant directions encode frequency.
  3. **The neighbourhoods are matched by frequency, even within each category.** The frequency rank of a word and the mean rank of its 10 nearest neighbours of the same category have ρ = 0.75 to 0.90 in all models and categories. That is, the K-neighbourhoods that co-ranking measures are to a large extent frequency bands (Gong et al., 2018: frequent and rare words occupy different subregions).
  4. **But the category does not reduce to frequency.** I tested the confounder in the opposite direction: categories separated using only [log ID, length] give a Silhouette ≈ 0 (−0.005 to +0.007), and regressing log ID and length out of the vectors keeps the 10-NN purity at 0.82 to 0.86. This is a good result for the work, but it needs to be in the paper, because it is the first objection of a reviewer in distributional semantics.
- Sources: Mu and Viswanath, "All-but-the-Top", ICLR 2018, https://arxiv.org/pdf/1702.01417 (Section 2.1: "these few coefficients encode the frequency of the word to a significant degree"; Fig. 2: "The top two PCA directions ... encode frequency"). Gong et al., "FRAGE: Frequency-Agnostic Word Representation", https://arxiv.org/abs/1809.06858 ("the embeddings of high-frequency and low-frequency words lie in different subregions of the embedding space"). Li et al., "On the Sentence Embeddings from Pre-trained Language Models" (EMNLP 2020), https://arxiv.org/pdf/2011.05864v1, Section 2.2 and Table 1 (in BERT, "high-frequency words are all close to the origin, while low-frequency words are far away from the origin"; "low-frequency words disperse sparsely").
- Proposed correction: (a) A new short subsection in Results, "Frequency as a covariate", with: ρ(PC1, ID) per model; ρ(rank, mean rank of the neighbours); Silhouette/purity of the categories using only frequency and length; purity after regressing out frequency and length (numbers in Section 4 below). (b) Record in `dataset.json` the frequency of the token in the training corpus when available, or at least the ID as a proxy, and declare the limitation of the proxy. (c) In the Limitations, replace "Single-tokenisation bias" by a paragraph that says explicitly that category, frequency and length covary by construction of the sample, and that the effect was controlled as above. (d) Optional and stronger: a secondary sample matched by frequency (for example, pairing each function word with a noun and a verb of close ID) to replicate Table IV.

### Problem 3. "PCA inverts the local density" has an identifiable mechanism (frequency and dominant directions) that the paper does not give, and the current explanation rests on the wrong figure

- Category: weakness + writing error
- Priority: medium/high
- Passage: Section VI, "PCA inverts local density" ("In Qwen, function words form the densest region of the original space and nouns the sparsest; the three leading components spread the function words into the long tail visible in Fig.~\ref{fig:projections-gemma}").
- Explanation: (i) The text speaks of Qwen and refers to the **Gemma 2** figure (Fig. `projections_gemma2_print.png`). (ii) The fact described is correct: in Qwen, the mean log of the local radius R_10 is 0.324 for function words, 0.374 for verbs and 0.437 for nouns. But the mechanism is measurable: the fraction of the (centred) variance of each point captured by the first 3 PCs is about twice as large for function words (0.13 to 0.17) as for nouns and verbs (0.05 to 0.11) in all models. The principal components are dominated by the directions of frequent/function words (see Problem 2), so they spread these words out and project the content words, whose variance lies outside these axes, all close to the origin of the 3D subspace, where they look dense. In the original space, the local density falls with rarity (ρ(log R_10, ID) = +0.38 in GPT-2, +0.60 in Gemma 2, +0.14 in Qwen, consistent with Li et al. 2020), and in PCA this relation inverts (ρ = −0.21 to −0.63). In BERT the original pattern is the opposite (ρ = −0.27) and the PCA r_dens is positive (+0.143), which is also explained this way. Without the mechanism, the finding remains a curiosity; with it, it becomes a geometric conclusion about embeddings.
- Sources: Mu and Viswanath 2018 (above); Li et al. 2020, Section 2.2, Table 1 (above).
- Proposed correction: fix the reference to the figure (or use the Qwen figure, `projections_qwen_print.png`, which already exists); add a sentence with the fraction of the variance per category captured by the 3 PCs and with ρ(log R, ID) in the original and in PCA, and cite Mu and Viswanath as the explanation of why the first PCs favour the frequent words.

### Problem 4. The statement about anisotropy cites sources on contextual representations and does not measure the anisotropy of the sample; normalisation discards frequency information

- Category: error (of citation) + suggestion
- Priority: medium
- Passage: Section II-A, "Normalisation does not remove the anisotropy of embedding spaces \cite{r4}, \cite{r5}; it only makes cosine and Euclidean neighbourhoods coincide."
- Explanation: (i) Ethayarajh (2019) and Cai et al. (2021) study **contextual** representations; Ethayarajh's own abstract speaks of "contextualized representations of all words are not isotropic in any layer", and uses static embeddings only as a point of comparison. For the static input matrix, the primary reference is Gao et al. (2019, "representation degeneration": embeddings collapse into a narrow cone in models with shared input and output weights, and rare words are pushed towards similar directions) and Mu and Viswanath (2018). (ii) The statement is trivially true (cosine is scale invariant); what removes the common component is **centring**, not normalisation. I measured: mean pairwise cosine in the sample (L2-normalised vectors, without centring) = 0.044 (Qwen), 0.069 (Gemma 2), 0.229 (BERT), 0.263 (GPT-2); norm of the mean vector of unit vectors = 0.22 / 0.27 / 0.48 / 0.51; after centring and renormalising, ≈ −0.002 in all four. These numbers do not appear in the paper and would be the minimum characterisation expected of a work on embedding geometry. As a caveat, the mean cosine is criticised as a measure of isotropy (Rudman et al., 2022), so it is better presented as a descriptor, not as "isotropy". (iii) L2 normalisation discards the norm, and the norm encodes frequency in two of the models: ρ(raw norm, ID) = +0.85 (GPT-2) and +0.88 (BERT), against −0.04 (Qwen) and −0.35 (Gemma 2), which reproduces Observation 1 of Li et al. for BERT. This should be stated as a consequence of the preprocessing choice. (iv) The fact that the original space is anisotropic (common component of norm 0.48 to 0.51 in GPT-2 and BERT) directly explains the PCA-NC ablation: Euclidean distances are translation invariant, so the mean direction carries no information about distances, and the non-centred PCA spends its 1st component on it. Table VIII is presented without this interpretation.
- Sources: Ethayarajh 2019, https://arxiv.org/abs/1909.00512; Gao et al., "Representation Degeneration Problem in Training Natural Language Generation Models", ICLR 2019, https://arxiv.org/abs/1907.12009 and https://arxiv.org/pdf/1907.12009 (Introduction: "the embeddings of most words in the vocabulary will be pushed towards similar directions"; Section 4.1: "the rare words behave similarly to a non-appeared word"); Mu and Viswanath 2018, https://arxiv.org/abs/1702.01417; Rudman et al., "IsoScore", Findings of ACL 2022, https://arxiv.org/abs/2108.07344 (the mean cosine and the partition score "are not appropriate for measuring isotropy"); Li et al. 2020, https://arxiv.org/pdf/2011.05864v1.
- Proposed correction: replace the sentence by something like "Static input embeddings are anisotropic: they share a common direction (representation degeneration, Gao et al. 2019; Mu & Viswanath 2018). In our sample the norm of the mean unit vector is 0.22 (Qwen), 0.27 (Gemma 2), 0.48 (BERT) and 0.51 (GPT-2). L2 normalisation does not remove this component (centring does) and discards the vector norm, which in GPT-2 and BERT correlates with token frequency (ρ ≈ 0.85)." Keep r4/r5 only for the sentence about contextual spaces. In the ablation, add a sentence explaining the result through translation invariance.

### Problem 5. "Faithfulness differs between models, independently of dimension": the original space needs to be characterised (intrinsic dimension, hubness) before attributing the difference to "training"

- Category: weakness
- Priority: medium
- Passage: Section VI, "Faithfulness differs between models, independently of dimension ... Whatever makes an input-embedding space easier to project faithfully, it is not its dimension alone."
- Explanation: "dimension" here is the ambient dimension d. The property relevant for projecting is the geometry of the sample. I measured three descriptors: TwoNN intrinsic dimension (Qwen 7.2; GPT-2 10.8; Gemma 2 8.8; BERT 10.5), participation ratio of the centred spectrum (151 / 110 / 112 / 103) and skewness of the k-occurrence distribution at K=10 (hubness: 1.36 / 1.58 / 5.21 / 6.85). GPT-2 and BERT have almost equal intrinsic dimension, which **reinforces** the paper's sentence; but they differ strongly in hubness: in BERT, the word `disclosed` appears in 178 of the 438 10-NN lists and `expects` in 176, both relatively rare content words (IDs > 20000), consistent with the collapse of rare words of Gao et al. Hubs cannot be neighbours of 40% of the points in 3D, which is an obvious candidate to explain BERT's lower trustworthiness (the original purity is also the lowest, 0.768). Honest caveat: with 4 models there is no way to test the relation (Gemma 2 has high hubness and intermediate M_T), and I do not claim causality.
- Sources: Radovanović et al., JMLR 2010, https://www.jmlr.org/papers/v11/radovanovic10a.html (the k-occurrence distribution "becomes considerably skewed as dimensionality increases, causing the emergence of hubs"). Gao et al. 2019 (above). TwoNN: Facco et al., Sci. Rep. 2017 (not verified in this review; I only used the estimator).
- Proposed correction: add a table "Original-space descriptors" (d, intrinsic dimension, norm of the mean vector, skewness of the k-occurrence, largest hub) and rewrite the sentence as: "the difference is not explained by ambient or intrinsic dimension (GPT-2 10.8, BERT 10.5); BERT's space has strong hubs (skewness 6.9 vs 1.6), a property known to hinder neighbourhood preservation; with four models this remains descriptive".

### Problem 6. The reference partition has lexical noise that the paper should acknowledge

- Category: weakness
- Priority: medium/low
- Passage: Section III-C (mapping rules); `data/dataset.json`.
- Explanation: (i) The class `content_verb` includes forms used mostly as prepositions or connectives in the WSJ: `according`, `following`, `including`, `based`, `compared`; and forms very ambiguous between noun and verb such as `result`, `yield`, `face`, `lead`, `cut`, `set`, `put`. Among the nouns, `fall`, `move`, `increase`, `offer`, `return`, `trade`, `fine`, `right` are also frequent verbs. The *input embedding* is a single one per form, so it mixes all the uses; the majority rule in the PTB (a sample of 100 thousand tokens from a single genre) does not guarantee the dominant class in the models' training corpus. (ii) The function class mixes very heterogeneous subclasses (determiners, prepositions, pronouns, modals, *be/have/do* auxiliaries, `half`, `plus`, `per`, `versus`), which inflates the internal variance of the class and interacts with frequency (Problem 2). (iii) Many inflectional pairs (`bank/banks`, `buy/buying`, `say/says/said`) make part of the neighbourhoods morphological; I measured that only about 4% of the 10-NN share the 4-letter prefix, so the effect is small, which is worth saying.
- Source: Marcus et al. 1993 (already cited) defines the tags; the observation is about the data (no additional external source).
- Proposed correction: report the minimum `category_share` per class (the field already exists in the JSON), list in an appendix the forms with `category_share` < 0.8, and repeat Table IV/V without them as a robustness check; call the partition an "approximation of the dominant class" in the text.

### Problem 7. The role of input and output weight sharing is not mentioned

- Category: suggestion
- Priority: low/medium
- Passage: Section III-A (Table I) and Section II-A.
- Explanation: The degeneration described by Gao et al. occurs in models with *weight tying*, in which the input matrix is also the output matrix of the softmax. I verified that `tie_word_embeddings` is `true` in the `config.json` of Qwen2.5-0.5B-Instruct. In GPT-2 the key does not appear in the `config.json` (the library default applies); Gemma 2 and BERT I did not verify (Hugging Face access blocked in this session). If all four share weights, the "input embedding" studied is also the output layer, and the geometry reflects both roles. This should be checked and declared in Table I, because it affects the interpretation and is exactly the kind of question a reviewer in the area would ask.
- Sources: Gao et al. 2019, https://arxiv.org/pdf/1907.12009 (Introduction: the matrix "has a dual role in the model, serving as the input in the first layer and the weights in the last layer"); https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json (opened); https://huggingface.co/openai-community/gpt2/blob/main/config.json (opened). Gemma 2 and BERT: not verified.
- Proposed correction: add a "tied input/output" column in Table I and a sentence in II-A.

### Problem 8. BERT: the "input embedding" is only the word table

- Category: wording
- Priority: low
- Passage: Section II-A ("the lookup table applied before any contextual layer").
- Explanation: In BERT, the input of the first layer is the sum of the *word*, *position* and *token type embeddings* followed by LayerNorm; the code reads only `embeddings.word_embeddings.weight` (`models.py`). In the decoders, the position is applied later (learned in GPT-2, RoPE in Qwen and Gemma). The choice is the right one for comparison, but it should be explicit so as not to suggest that it is the representation actually seen by BERT's 1st layer. It is also worth noting that Gemma multiplies the embeddings by √d at the input, irrelevant after L2 normalisation.
- Source: Devlin et al. 2019 (already cited, r18), Section 3, "Input/Output Representations" (not reopened in this review; section number not verified).
- Proposed correction: one sentence: "For BERT we use the word-embedding table only, before the addition of position and segment embeddings and LayerNorm."

### Problem 9. Small wording issues related to my area

- Category: wording; low priority.
- (a) Abstract and Conclusion: "PCA inverts the relative density of the space" is too general: it holds in 3 of the 4 models (BERT r_dens = +0.143, Table VI). Correct to "in three of the four models".
- (b) Limitations, "Single-tokenisation bias ... favours frequent, short words, whose embeddings are typically better trained": the second part is a claim without a source. Suggestion: either cite Gao et al. 2019 (rare words degenerate), or remove "typically better trained".
- (c) Section VI, "GPT-2, the oldest and smallest of the four models": in parameters, GPT-2 (124M) is smaller than Qwen 0.5B and Gemma 2B, but BERT base has about 110M; "smallest" is wrong if the comparison is by parameters. Correct to "the oldest decoder".

## 4. Analyses carried out

All scripts are in `/home/claude/review/reviewers/scriptsB/` and were run with `/home/claude/venv/bin/python` on `/mnt/user-data/uploads/embeddings/{qwen,gpt2,gemma2,bert}_*.npy` (438 × d, order of `data/dataset.json`). Projections recomputed with `ensy.projection.project` (PCA, t-SNE and Isomap reproduce the canonical run on this machine; UMAP is not bit-for-bit identical because of AVX-512, according to CONTEXT, but the purity numbers serve as an order of magnitude). Proxy for frequency in the training corpus: token ID (approximation; BPE and WordPiece vocabularies are approximately ordered by frequency). PTB frequency: `frequency` field of the JSON.

### Analysis 1 (`anal1.py`): anisotropy, norm vs. frequency, PCs vs. frequency, centring

| Model | mean cos (L2, uncentred) | ‖mean‖ | mean cos after centring | ρ(norm, ID) | ρ(PC1, ID) | ρ(PC1, length) | var. PC1 |
|---|---|---|---|---|---|---|---|
| Qwen | 0.044 | 0.216 | −0.002 | −0.04 | +0.83 | +0.55 | 4.5% |
| GPT-2 | 0.263 | 0.514 | −0.002 | +0.85 | −0.88 | −0.54 | 5.0% |
| Gemma 2 | 0.069 | 0.267 | −0.002 | −0.35 | −0.88 | −0.62 | 7.0% |
| BERT | 0.229 | 0.480 | −0.002 | +0.88 | −0.90 | −0.57 | 6.7% |

(the sign of the PC is arbitrary). Cosine Silhouette of the categories: original 0.031 / 0.048 / 0.044 / 0.025 (matches Table V); after centring 0.032 / 0.055 / 0.047 / 0.040; after *all-but-the-top* with D = 3, ≈ 0.000 in all four (the global separation of the classes lives in the dominant PCs).

### Analysis 2 (`anal2.py`): neighbourhood, frequency, hubness, intrinsic dimension

| Model | 10-NN purity | ρ(rank, mean rank of the neighbours) | k-occurrence skewness | largest hub (k-occ) | TwoNN | PR | s with [log ID, length] only | purity after regressing out log ID + length |
|---|---|---|---|---|---|---|---|---|
| Qwen | 0.830 | +0.85 | 1.36 | `in` (39) | 7.2 | 151 | −0.003 | 0.819 |
| GPT-2 | 0.836 | +0.87 | 1.58 | `have` (47) | 10.8 | 110 | +0.003 | 0.850 |
| Gemma 2 | 0.822 | +0.90 | 5.21 | `in` (135) | 8.8 | 112 | +0.007 | 0.862 |
| BERT | 0.768 | +0.92 | 6.85 | `disclosed` (178) | 10.5 | 103 | −0.005 | 0.816 |

Original local density (mean of log R_10 per class, noun / verb / function word): Qwen 0.437 / 0.374 / 0.324; GPT-2 0.131 / −0.002 / −0.067; Gemma 2 0.437 / 0.353 / 0.183; BERT 0.123 / 0.065 / 0.109. ρ(log R_10, ID): +0.14 / +0.38 / +0.60 / −0.27.

### Analysis 3 (`anal3.py`): 10-NN purity and relative contrast, original vs. projections

Relative contrast of the distances (deviation/mean): original 0.036 / 0.051 / 0.052 / 0.058; projections 0.38 to 0.61.

| Model | original | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap |
|---|---|---|---|---|---|---|
| Qwen | 0.830 | 0.800 | 0.805 | 0.811 | 0.863 | 0.818 |
| GPT-2 | 0.836 | 0.817 | 0.839 | 0.839 | 0.862 | 0.849 |
| Gemma 2 | 0.822 | 0.832 | 0.821 | 0.832 | 0.862 | 0.844 |
| BERT | 0.768 | 0.810 | 0.812 | 0.795 | 0.847 | 0.800 |

ρ(log R_10 in the PCA projection, ID): −0.34 / −0.29 / −0.21 / −0.63 (inversion of the original relation in the first three models). The recomputed 3D Silhouettes match Table IV for PCA and t-SNE (e.g. Qwen PCA +0.161).

### Analysis 4 (`anal4.py`): mechanism of the density inversion and hubs

Fraction of the centred variance of each point in the 3 PCs (noun / verb / function word): Qwen 0.051 / 0.053 / 0.131; GPT-2 0.071 / 0.105 / 0.155; Gemma 2 0.089 / 0.076 / 0.169; BERT 0.084 / 0.077 / 0.166. Matching by frequency within each class (ρ between the rank of a word and the mean rank of its 10 neighbours of the same class): 0.75 to 0.90 in all combinations. BERT hubs: `disclosed` 178, `expects` 176, `analysts` 99, `purchasing` 94 (all content words with ID > 13000).

Reproduction command: `cd /tmp && for s in anal1 anal2 anal3 anal4; do /home/claude/venv/bin/python /home/claude/review/reviewers/scriptsB/$s.py; done` (anal1 must run first; it writes `/tmp/U_*.npy`; anal3 writes `/tmp/pca_*.npy` used by anal4).

## 5. Recommendation

**Major revision.**

Justification: the instrumentation and the validation of co-ranking are solid and above what is expected for a TCC (undergraduate thesis), and conclusion 1 (the sign of B_NX follows the perplexity) and the reproducibility conclusions are not affected by what I found. However, two of the four headline conclusions depend on readings that do not withstand a reviewer from the area of embedding geometry: (i) "every projection inflates the separation of the categories" comes from comparing Silhouette and DB between a space with concentrated distances and 3D spaces, and a neighbourhood measure shows that the categories are already 77% to 84% pure locally in the original; (ii) the paper does not deal with frequency, which is the dominant axis (|ρ| ≈ 0.83 to 0.90 with PC1), organises the neighbourhoods and explains PCA's "density inversion". The good news is that the corrections are feasible with the data that already exist, and the control analysis (purity after regressing out frequency and length) **strengthens** the work, because it shows that the categorical structure is not just frequency. With Problems 1 to 4 corrected and the descriptors of the original space (Problem 5) added, the paper becomes defensible.

Items of the user's memory used: none (the review is based only on the files of the repository and on the opened sources).
