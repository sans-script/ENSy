# Mock examination panel: Examiner 2 (NLP, computational linguistics, embedding geometry)

Document evaluated: `/home/claude/ensy/docs/DOCS.tex` (version 2.2.0), data `data/dataset.json` (hash c2416895b599), code `ensy/dataset.py`, `ensy/models.py`, results `results/*.json`, figures in `docs/figures/`.

## Opinion

The instrument is careful on the dimensionality reduction side (validated co-ranking, frozen protocol, reproducibility documented with an honesty rare in a TCC (undergraduate thesis)). The weakness is on the linguistic side, which is exactly what gives meaning to the title "Representação Geométrica do Conhecimento" (geometric representation of knowledge). Three points worry me: (1) the conclusion that "the projections inflate the separation of the categories" rests on comparing Silhouettes between 768 to 2304 dimensions and 3 dimensions, and a local measure (purity of the 10 neighbours) that I computed shows that the categories are already well separated locally in the original space; (2) the reference partition is a type label by majority in the WSJ corpus, confounded with frequency and with inflectional morphology, and the reference space is not centred, despite the strong anisotropy of BERT and GPT-2; (3) nothing that is measured is "knowledge": it is the geometry of the lookup table (which, in at least one of the models, is also the output matrix through weight tying). The work is defensible as a study of the fidelity of projections; it is not defensible, as it stands, as a study of knowledge or of linguistic categories. I recommend approval conditional on framing adjustments and on two or three cheap control analyses, described below.

## Checks I ran (declared, as per the rules)

All with `/home/claude/venv/bin/python -I`, on `/mnt/user-data/uploads/embeddings/*.npy` (438 rows in the order of `data/dataset.json`), L2-normalised as in `ensy/models.py` (`l2_normalise`). Temporary scripts in `/tmp/ex2/` (outside the repository; nothing in `/home/claude/ensy` was changed).

| Model | mean cos between pairs | overlap of the 10-NN, raw vs centred | 10-NN purity in the original space (chance 0.333) | 10-NN purity in 3D: PCA / t-SNE p5 / t-SNE p30 / UMAP | original Silhouette (cos) | Spearman(raw norm, log freq.) | 10-NN purity by frequency terciles |
|---|---|---|---|---|---|---|---|
| Qwen 2.5 | 0.044 | 0.923 | 0.830 | 0.800 / 0.805 / 0.808 / 0.868 | 0.031 | +0.001 | 0.510 |
| Gemma 2 | 0.069 | 0.779 | 0.822 | 0.832 / 0.815 / 0.831 / 0.853 | 0.044 | +0.299 | 0.525 |
| GPT-2 | 0.263 | 0.854 | 0.836 | 0.817 / 0.841 / 0.836 / 0.861 | 0.048 | −0.370 | 0.525 |
| BERT | 0.229 | 0.711 | 0.768 | 0.810 / 0.812 / 0.783 / 0.848 | 0.025 | −0.401 | 0.529 |

Remarks: the projections were generated with `ensy.projection.project` (frozen parameters). The 3D Silhouettes of PCA and t-SNE match Table `tab:main`; those of UMAP differ a little (machine with AVX-512, a limitation already documented), which does not change the conclusion. A random Gaussian projection to 3D gives a mean Silhouette between −0.018 and −0.011 (20 draws), that is, not every reduction to 3D "inflates" the Silhouette. Ranking by cos² instead of cos, the 10-NN are identical in BERT and GPT-2 (overlap 1.000), 0.995 in Qwen and 0.973 in Gemma 2 (pairs with negative cosine: 0.1%, 0.0%, 17.7% and 14.7%).

Frequency in the PTB by category (log of the frequency, mean and deviation): nouns 3.71 (0.49), verbs 3.04 (0.55), function words 3.83 (1.85). Of the 146 function words, 33 have a frequency below 12 (the minimum of the verbs) and 16 below 5, including 9 with frequency 1 (`aboard`, `herself`, `notwithstanding`, `till`, `versus`, `whenever`, `whereas`, `whereby`, `whichever`).

---

## Questions (from hardest to easiest)

### Q1. Is the "inflation of separation" due to the projections or to the Silhouette? (type a, high priority)

**Question as it would be put.** "You state that in the original space the categories are 'barely separated', with a Silhouette of 0.025 to 0.048, and that every projection inflates this separation. But the Silhouette in 896 or 2304 dimensions with cosine and the Silhouette in 3 Euclidean dimensions are not on the same scale: in high dimension the distances concentrate and the Silhouette tends to zero even with clear local structure. I computed the fraction of the 10 nearest neighbours that are of the same category: in the original space it is 0.77 to 0.84, against 0.33 by chance, and in the projections it lies between 0.78 and 0.87. PCA even reduces this purity in Qwen and GPT-2. Where is the inflation?"

**Passage that motivates it.** Discussion section, paragraph "Projections inflate category separation" (DOCS.tex, lines 891 to 897): "In the original spaces the reference categories are barely separated (Silhouette 0.025--0.048), while every projection raises the score..."; also H2 (lines 929 to 936): "the separation H2 refers to is largely produced by the projection"; Table `tab:highdim`; and the Abstract, lines 69 and 70 ("every projection inflates the separation of the linguistic categories relative to the original space").

**Good answer.** Acknowledge that the Silhouette and DB are not comparable across different dimensionalities and metrics; distinguish global separation of convex groupings (Silhouette, DB) from local separation (purity of the k neighbours, or k-NN accuracy), which is the notion coherent with the rest of the work, which is entirely based on neighbourhoods. Reformulate: "the categories are already locally separated in the original space; the projections turn this local separation into visible compact groupings (high Silhouette), and UMAP slightly increases the local purity". Propose including the k-NN purity in Table `tab:highdim` and in the main tables, computed in both spaces with the same K. The inverse result I found (PCA reduces purity in 2 models) should be included.

**Source.** No external reference is needed; the objection is empirical and reproducible with the work's own embeddings (check above). The Silhouette reference already cited (Rousseeuw 1987, [r14]) defines the index over mean distances, which makes the scale metric dependent; I did not reopen that paper, so "not verified" regarding any textual statement in it.

---

### Q2. Where is the "knowledge" in the input embedding matrix? (type b, high priority)

**Question as it would be put.** "The TCC is called 'Representação Geométrica do Conhecimento', but the paper does not use the word 'knowledge' a single time outside the bibliography. What is measured is the geometry of a lookup table of 438 rows, before any layer. The literature that looks for knowledge in language models queries the whole model, for example with fill-in queries (Petroni et al.), or locates patterns in the feed-forward layers (Geva et al.). In what sense does the input matrix represent knowledge, and not merely surface distributional similarity?"

**Passage that motivates it.** Title of the paper (DOCS.tex, lines 40 and 41: "ENSy: An Interactive Instrument for Measuring How Dimensionality Reduction Distorts the Input-Embedding Geometry...") versus the research line declared in README.md, line 6 ("Representação Geométrica do Conhecimento"); Section 2.1, lines 149 to 153 ("ENSy studies exclusively the static input-embedding matrix... the lookup table applied before any contextual layer"); Introduction, lines 101 to 106 ("ENSy... is not the object of study of the thesis but the instrument that produces its evidence").

**Good answer.** Be honest: the paper measures projection fidelity, and the empirical object is static lexical similarity. Either the title of the TCC is adjusted (for example, "Geometry of input embeddings and the distortions of dimensionality reduction"), or "knowledge" needs a narrow operational definition (distributional lexical knowledge: which words the model treats as interchangeable at the input), with the explicit caveat that factual and relational knowledge is outside the scope. Cite why the input layer was chosen (comparability, absence of context and pooling choices) and admit that it is the layer where the least "knowledge" in the usual sense is expected.

**Sources.** Petroni et al., "Language Models as Knowledge Bases?", https://arxiv.org/abs/1909.01066 (the abstract describes probing relational knowledge through cloze queries in pre-trained models). Geva et al., "Transformer Feed-Forward Layers Are Key-Value Memories", https://arxiv.org/abs/2012.14913 (the abstract says that the feed-forward layers work as key-value memories linked to textual patterns of the training data; it does not literally say "factual knowledge", so I do not attribute that to them).

---

### Q3. Anisotropy: why is the reference space not centred? (type b, high priority)

**Question as it would be put.** "You write that L2 normalisation does not remove anisotropy, and cite Ethayarajh. Correct, but then why are the reference neighbourhoods computed with cosine over uncentred vectors? In BERT the mean cosine between pairs is 0.23 and in GPT-2 0.26. When I subtract the mean vector before normalising, 29% of the 10 neighbours of each word change in BERT and 22% in Gemma 2. The ablation you did centres only the PCA, not the reference space. Does the result 'BERT is the least faithful' survive centring? And Ethayarajh measures contextual representations per layer, not the input matrix: does the citation support what you claim?"

**Passage that motivates it.** Section 2.1, lines 168 to 173 ("Normalisation does not remove the anisotropy of embedding spaces [r4], [r5]; it only makes cosine and Euclidean neighbourhoods coincide"); Table `tab:ablation` (only PCA vs PCA-NC); Discussion, lines 906 to 913 ("Faithfulness differs between models, independently of dimension").

**Good answer.** Distinguish the two centrings: that of PCA (already treated) and that of the original space (not treated). Justify the choice without centring as "the geometry the model actually uses" (the inner product with the matrix is what enters the network), but acknowledge that analyses of lexical similarity usually remove the mean vector and dominant directions (Mu et al.; Timkey and van Schijndel). Propose a second ablation: repeat the main matrix with a centred reference (or standardised per dimension) and check whether the ordering between models and the sign of B_NX hold. Correct the citation: Ethayarajh deals with contextual layers; for the input matrix, cite work on the embedding matrix (Gao et al. on degeneration with weight tying; Biś et al. on drift towards common components).

**Sources.** Ethayarajh, https://arxiv.org/abs/1909.00512 (the abstract says that "the contextualized representations of all words are not isotropic in any layer of the contextualizing model": it is about contextual layers). Mu, Bhat and Viswanath, "All-but-the-Top", https://arxiv.org/abs/1702.01417 (removing the mean vector and a few dominant directions improves lexical tasks). Timkey and van Schijndel, "All Bark and No Bite", https://arxiv.org/abs/2109.04404 (1 to 3 "rogue dimensions" dominate cosine and Euclidean distance; standardisation corrects it). Biś, Podkorytov and Liu, NAACL 2021, https://aclanthology.org/2021.naacl-main.403 (embeddings drift and share common components; isotropy recoverable by a simple transformation). Gao et al., https://arxiv.org/abs/1907.12009 (degeneration into a "narrow cone" with weight tying).

---

### Q4. The reference partition: a type label by majority in a financial corpus (type b, high priority)

**Question as it would be put.** "Your partition is the majority label of each form in the WSJ. This produces 'trading' as a noun (89% of the occurrences), and the neighbours of 'trading' in the four models are 'traded', 'trade', 'traders'. 'fall' and 'increase' are nouns and the neighbours are 'fell', 'rise', 'increased'. 'today' and 'yesterday' are nouns and lie close to 'this', 'these', 'ago'. 'according', 'including', 'following', 'based' are verbs, but work as prepositions, and the neighbours of 'according' are 'as', 'by', 'despite'. 'vice', 'chief', 'executive' are nouns because they come from 'vice president', 'chief executive officer'. And 'rose' is a verb with 100% certainty only because in the WSJ stocks rise: the static vector of ' rose' also carries the flower and the colour. How many of the separation 'errors' are errors of the label, and not of the geometry?"

**Passage that motivates it.** Section 3.3, lines 403 to 414 ("Tags map to a reference linguistic partition... Each form receives its majority category over all its occurrences"); `ensy/dataset.py`, function `disambiguate` (lines 99 to 115) and the mapping `TAG_TO_CATEGORY` (lines 25 to 34); `data/dataset.json`, field `category_share` (25 items below 0.75, for example `plans` 0.53, `use` 0.54, `offering` 0.58, `ago` 0.58, `up` 0.68).

**Good answer.** Admit that the partition is "majority grammatical class in the 1989 WSJ", not the lexical class in English, and call it that in the text. Show that the work uses it only as a colour layer and reference, not as truth. Propose a sensitivity analysis: repeat Silhouette, DB and purity only with items of `category_share` ≥ 0.9 and check whether the conclusions (H2) hold; mark the ambiguous items in the viewer. Discuss type polysemy: a static vector is a superposition of senses (Arora et al.), so no type partition is clean for forms such as 'rose', 'right', 'like'. The sample also contains no words from the semantic field of "flower", so the alternative sense of 'rose' cannot even appear in the neighbourhoods.

**Sources.** Arora et al., "Linear Algebraic Structure of Word Senses", https://arxiv.org/abs/1601.03764 (senses "reside in linear superposition within the word embedding"). Marcus et al. 1993 ([r20]) for the PTB tag set: I did not reopen it, "not verified" regarding textual quotations. Neighbourhoods cited above: computed by me with the work's embeddings.

---

### Q5. Frequency is a confounder of the partition (type b, high priority)

**Question as it would be put.** "The balancing cuts nouns and verbs at the 146 most frequent, but keeps all the 146 available function words, including 'notwithstanding', 'whereby', 'whichever' with frequency 1 in the PTB. Verbs have a mean log-frequency of 3.04, nouns 3.71, and the function words have a deviation almost four times larger. We know that embeddings encode frequency (FRAGE). In your data, the raw norm correlates with log-frequency (Spearman −0.40 in BERT, −0.37 in GPT-2, +0.30 in Gemma 2) and, if I replace the categories by frequency terciles, 52% of the 10 neighbours fall in the same tercile, against 33% by chance. How do you separate 'category' from 'frequency'? And why is a sample of 100 thousand WSJ tokens a good indicator of the frequency in the pre-training of models trained on trillions of tokens?"

**Passage that motivates it.** Section 3.3, lines 415 and 416 ("each category is cut to the size of the smallest one, keeping its most frequent forms"); `ensy/dataset.py`, function `balance` (lines 136 to 149); Limitations, lines 1032 to 1034 ("Restricting to single-token words favours frequent, short words, whose embeddings are typically better trained": the limitation is declared, but the confounding between categories is not).

**Good answer.** Acknowledge that the design does not control frequency between categories and that L2 normalisation discards the norm, which is where part of the frequency is encoded, but not the direction (the projection onto the mean direction also correlates with frequency). Propose: (i) estimate frequency with a broad external source, not with the PTB; (ii) match items by frequency band between categories, or report Silhouette and purity within bands; (iii) report the purity by frequency terciles as a baseline for the purity by category (0.77 to 0.84 vs 0.51 to 0.53 suggests that category explains more than frequency, which would be a good argument in favour of the work, if it is shown).

**Sources.** Gong et al., "FRAGE: Frequency-Agnostic Word Representation", https://arxiv.org/abs/1809.06858 ("the embeddings of high-frequency and low-frequency words lie in different subregions of the embedding space"). Gao et al., https://arxiv.org/abs/1907.12009 (degeneration of the matrix with weight tying; the abstract does not mention frequency, so I only use it for anisotropy).

---

### Q6. Comparability between models: is it "the same word" in four tokenizers? (type b, medium priority)

**Question as it would be put.** "You say that the input matrix is 'directly comparable across decoder-only and encoder-only architectures'. But in Qwen, GPT-2 and Gemma the item is ' word' with a space, case sensitive; in BERT it is lower-case 'word' with no word-initial distinction. In BERT what the first layer receives is the sum of the token embedding with the segment and position embeddings, followed by normalisation; in GPT-2 the position is added. Qwen is the Instruct version, Gemma is base. And the single-token filter removes 932 forms in Qwen against 61 in GPT-2. What property of the 'geometry of the model' survives these differences? And with only two models of 768 dimensions, the sentence 'independently of dimension' is a generalisation with n = 2."

**Passage that motivates it.** Section 2.1, lines 150 to 153; Section 3.2, lines 380 to 387; Table `tab:model-checkpoints` (Qwen with "Vocabulary 151,665", while the `config.json` declares `vocab_size` 151936: the table should say whether the column is the size of the tokenizer or the number of rows of the matrix); Table `tab:dataset`, row "Dropped as multi-token"; Discussion, lines 906 to 913.

**Good answer.** Acknowledge that the comparability is one of procedure (same set of words, same rank-based metric), not of object. Explain that co-ranking is invariant to scale and dimension only in the sense of using ranks, but that intrinsic dimension, hubness and anisotropy differ. Explain that the 932 drops attributed to Qwen stem from the order of attribution (Qwen is checked first) and show how many forms each tokenizer would reject in isolation. Replace "independently of dimension" by "not explained by dimension alone in this sample of four models". Justify or replace Qwen Instruct by base, for consistency with the others.

**Sources.** Devlin et al., BERT, https://aclanthology.org/N19-1423.pdf (Section 3, "Input/Output Representations", Figure 2: the input representation is the sum of the token, segment and position embeddings; consulted, paraphrase). Qwen configuration: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json (`vocab_size` 151936, `hidden_size` 896). GPT-2 configuration: https://huggingface.co/openai-community/gpt2/blob/main/config.json (`vocab_size` 50257, `n_embd` 768). Gemma 2: the `config.json` could not be opened (gated repository), "not verified".

---

### Q7. Input or output? The effect of weight tying (type b, medium priority)

**Question as it would be put.** "In Qwen 2.5 0.5B, `tie_word_embeddings` is true: your 'input matrix' is also the matrix that projects the final state onto the vocabulary. Press and Wolf showed that the shared matrix evolves during training more like the output matrix than like the input one. So is the geometry you measure that of 'how the word enters' or that of 'when the word is predicted'? This changes the interpretation, for example, of the proximity between 'today' and 'this'."

**Passage that motivates it.** Section 2.1, lines 149 and 150 ("the lookup table applied before any contextual layer"); `ensy/models.py`, `MODELS` (lines 37 to 55), which reads `embed_tokens.weight`, `wte.weight`, `embeddings.word_embeddings.weight` without recording whether the matrix is shared.

**Good answer.** Check and record, per model, whether there is weight tying (Qwen: yes, verified in the `config.json`; GPT-2, Gemma 2 and BERT: confirm in the modelling code and cite). Discuss that, with tying, the matrix is shaped mainly by the prediction objective, which explains the link with frequency and anisotropy (Gao et al.). This does not invalidate the study, but it should appear in Section 2.1 and in the Limitations.

**Sources.** Press and Wolf, https://arxiv.org/abs/1608.05859 (the shared matrix "changes during training more like the output embedding than the input embedding of an untied model", according to the abstract). Qwen config: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json (`tie_word_embeddings: true`). GPT-2: the `config.json` does not have the key `tie_word_embeddings`; the default behaviour of the library was not verified by me.

---

### Q8. Size and representativeness of the sample (type b, medium priority)

**Question as it would be put.** "There are 438 types from a single domain (financial news from 1989), English only, and the function category practically exhausts the available closed class. All the differences between models come from a single sample, without resampling of items: you vary seeds, but never words. Is the difference in trustworthiness between UMAP on GPT-2 (0.917) and on BERT (0.895) stable if I swap 50 words? And the K = 10 neighbourhoods in a sample of 438 are neighbourhoods of the sample, not of the vocabulary: the neighbour of 'rose' in the full Qwen vocabulary is probably not among the 438."

**Passage that motivates it.** Limitations, lines 988 to 993 ("the results describe these 438 frequent English word types... no hypothesis tests are performed"); Table `tab:sensitivity` (varies seeds, not items); Section 3.6, lines 480 to 483 (K = 10 justified by the human analyst of Venna and Kaski).

**Good answer.** Say that the scope is descriptive and declared, and propose a bootstrap over words (resample the 438 items, or balanced subsamples) for intervals of the differences between models and algorithms. Explain explicitly that the neighbourhoods are relative to the sample, that changing the sample changes what "neighbour" means, and that this is a choice (comparability) with a cost (the neighbourhoods are not those of the model). Mention the natural extension with a second sample from another domain.

**Sources.** Methodological objection without a mandatory external reference. Venna and Kaski 2006 ([r23]) was not reopened by me: "not verified" regarding the cited page.

---

### Q9. The note on complex Hilbert spaces: what does it add? (type c and d, medium priority)

**Question as it would be put.** "The section on complex Hilbert spaces has no measurement and is not linked to the hypotheses. The only consequence you draw for the geometry studied is that, with fidelity |⟨u, v⟩|² = cos²θ, a vector and its opposite become the same state and 'the neighbourhoods would be different'. This is testable today, without a quantum simulator: it suffices to rank by cos². I did it: in BERT and GPT-2 the 10 neighbours are identical, because there are almost no negative cosines (a consequence of the anisotropy itself); in Qwen 99.5% and in Gemma 97.3% coincide. The note's prediction is, for these data, practically null. And the abstract of Wang et al. speaks of complex vectors and non-linear composition, but does not speak of phase: where does 'whose phases allow' come from?"

**Passage that motivates it.** Section 5.1 (`sec:hilbert`), lines 953 to 981, in particular 958 to 961 ("whose phases allow non-linear composition of meaning") and 975 to 981 ("Neighbourhoods built from fidelities would therefore differ...").

**Good answer.** Either remove the section (it supports no hypothesis of the work), or turn it into a short paragraph of future work with the classical cos² check included, showing that the loss of sign only matters when there are negative cosines between neighbours, which depends on the anisotropy of the model. Check in the full text of Wang et al. whether the role of the phase is described before keeping the sentence.

**Sources.** Wang et al., "Semantic Hilbert Space for Text Representation Learning", https://arxiv.org/abs/1902.09802 (the abstract mentions "a complex-valued vector word representation" and non-linear semantic composition; it does not mention phase; full text not verified by me). Other references of the section (Havlíček, McClean, Preskill, Wootters and Zurek) not reopened: "not verified".

---

### Q10. Morphological neighbourhoods: is the "verb" category a category or an inflectional family? (type b, medium priority)

**Question as it would be put.** "Your list of verbs has 'continue, continued, continues, continuing', 'say, said, says, saying', 'include, included, includes, including', and the nouns have 'analyst/analysts', 'bank/banks', 'market/markets'. In 21% to 26% of the words, the nearest neighbour starts with the same four characters. Part of the cohesion of the categories, and part of what the projections preserve at K = 10, is lemma cohesion. Was this considered?"

**Passage that motivates it.** `data/dataset.json`, list of `content_verb` and `content_noun`; Section 3.3 (there is no lemmatisation rule nor grouping by lemma); Figure `fig:projections-gemma` (pairs 'make' and 'made', 'say' and 'said' side by side).

**Good answer.** Acknowledge that the unit is the form, not the lemma, as required by the single-token criterion, and that this creates families of close neighbours. Propose reporting the purity and the co-ranking metrics also in a version with a single representative per lemma, or disregarding pairs of the same lemma, to measure how much of the result depends on this.

**Sources.** My own measurement (four-character prefix as a rough approximation of the lemma; declared as a heuristic).

---

### Q11. Is the "function word" class homogeneous? (type c, low priority)

**Question as it would be put.** "Under 'function_word' there are articles, prepositions, conjunctions, personal and reflexive pronouns, modals, be/have/do auxiliaries, interrogative pronouns and 'half', 'plus', 'ago', 'per'. Linguistically, these are several classes. Does it make sense to expect them to form a single cluster, and to measure this with a three-class Silhouette?"

**Passage that motivates it.** Section 3.3, lines 404 to 409 (tag mapping) and `AUXILIARIES` in `ensy/dataset.py`, lines 38 to 42; Figure `fig:umap-models` ("In GPT-2 the function words form a separate island").

**Good answer.** Justify the content vs function division as the most robust and most studied distinction, and acknowledge that the class is heterogeneous; offer an optional colour layer with the majority PTB tag (DT, IN, PRP, MD...) in the viewer, which costs little and answers the objection visually.

**Sources.** Not applicable.

---

### Q12. Why a single token, and what is lost? (type c, low priority)

**Question as it would be put.** "Explain to the examination panel why the single-token criterion is necessary and what the alternative would be for words of several tokens. Why not use the mean of the subwords?"

**Passage that motivates it.** Section 3.2, lines 384 to 387; Limitations, lines 1032 to 1034.

**Good answer.** A row of the matrix is a representation of the model; the mean of subwords is a representation built by the researcher, which does not exist in the model, and whose geometry mixes in that of the tokenizer. The cost is a bias towards short and frequent forms, and a sample whose composition is decided by the most restrictive tokenizer (here, the effect on the function class is that it limits N to 146 per category). The answer should mention that this bias interacts with Q5 (frequency).

**Sources.** Not applicable.

---

## Minor writing issues (type d, low priority)

1. The title of the paper, the title of the TCC and the research line of the README need to converge (see Q2).
2. Table `tab:model-checkpoints`: say whether "Vocabulary" is the tokenizer or the rows of the matrix (Qwen: 151,665 in the text vs `vocab_size` 151936 in the config).
3. Section 2.1: "This representation is directly comparable across... architectures" is too strong (see Q6).
4. Citation [r4] used for the anisotropy of the input matrix, when the paper deals with contextual layers (see Q3).
5. Figures: I checked `projections_gemma2_print.png` and `curves_bnx.png`; the mathematical notation appears rendered (B_NX(K) with subscript), with no raw LaTeX visible.

## For the user's memory

Nothing new about the user to record; no memory data was used in this examination.
