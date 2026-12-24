# Reviewer B, round 5: sources, related work, citations

Reviewed: branch `dev`, commit `87929c7` (it landed during the review; the
related-work section, Table `tab:related`, the dataset paragraph and the
bibliography are the same as in `d6a41be`). Line numbers refer to `87929c7`.
`docs/check_claims.py` gives `0 failed check(s)`.

NotebookLM answers are from notebook `d811b20c-6b4c-4180-b568-69712548f632`
("NB"), each query in its own new conversation. Web sources were read with
WebFetch.

## 1. Verdict: minor revision

The related-work section is a real improvement and most of it checks out
against the sources: Espadoto, Smilkov, Ning, Cai, Kobak and Linderman, and
Jo and Choi are described correctly in substance, and the new bibliography
entries r59, r60 and r61 are accurate. But one table cell is wrong (the
projections of Lee and Verleysen 2009). The table note says every paper was
read from a NotebookLM copy, and that is false for two rows. The novelty
paragraph leaves out the closest earlier work I could verify: Liu et al.,
IEEE TVCG 24(1), which shows t-SNE layouts of word embeddings coloured by a
per-point rank-based neighbourhood-preservation measure taken from Lee and
Verleysen. The Brown tag mapping in the text also leaves out a rule
(`PN` goes to nouns) that put five words into the confirmatory noun sample.
None of this changes a result. All of it is something an examiner checking
the sources would catch.

## 2. Findings

### B5-1 (major): Lee and Verleysen 2009 row lists the wrong projections
- Location: Table `tab:related`, row "Lee & Verleysen 2009", column
  "Projections" (DOCS.tex l. 219).
- What is wrong: the cell says "Sammon mapping, CCA, CDA". On the hollow
  sphere the paper uses NLM and CCA. On the face images it uses ten methods.
  CDA appears only in the face experiment, together with nine others.
- Evidence: NB, Lee and Verleysen 2009, Sec. 5.1: "the manifold has been
  embedded in a two-dimensional space with Sammon's NLM and curvilinear
  component analysis (CCA)". Sec. 5.2: "The considered NLDR methods are PCA,
  Isomap, Sammon's NLM (with both Euclidean and geodesic distances, NLM and
  GNLM), CCA, cuvilinear distance analysis (CDA), Kohonen's SOM, locally
  linear embedding (LLE), Laplacian eigenmaps (LE), and Isotop." The Fig. 10
  caption names the same ten.
- Fix: "Sammon NLM, CCA (sphere); PCA, Isomap, NLM, geodesic NLM, CCA, CDA,
  SOM, LLE, Laplacian eigenmap, Isotop (faces)". In the prose (l. 189 to
  191), "apply it over all K to a hollow sphere and to face images" can stay.

### B5-2 (major): no mention of Liu et al., the closest earlier work on word embeddings
- Location: Related work, l. 196 to 207 ("visual tools display embeddings
  ... with no measure or with one measure at one K"; "What this work
  adds").
- What is wrong: there is an earlier visual-analytics paper on word
  embeddings that measures how faithful the projection is, per point and by
  rank. The paragraph's division ("benchmarks without language embeddings"
  versus "embedding tools without measures") leaves it out.
- Evidence: Shusen Liu, Peer-Timo Bremer, Jayaraman J. Thiagarajan, Vivek
  Srikumar, Bei Wang, Yarden Livnat, Valerio Pascucci, "Visual Exploration of
  Semantic Relationships in Neural Word Embeddings", IEEE TVCG vol. 24, no. 1
  (OSTI record https://www.osti.gov/biblio/1416496; author PDF
  https://www.sci.utah.edu/~shusenl/publications/paper157.pdf). The PDF uses
  300-D GloVe and word2vec. Its "Global t-SNE View" colours points "based on
  how well their high-dimensional neighbors are preserved in the 2D space",
  with a ranking measure from Lee and Verleysen. Its abstract says that t-SNE
  and PCA "often produce mediocre or even misleading results". The year is
  not printed on the author PDF; check it on IEEE Xplore (document 8019864)
  before citing.
- Fix: add a row: "Liu et al. [new] | GloVe, word2vec (static word
  embeddings) | t-SNE, PCA, linear analogy projections | per-point
  rank-based neighbourhood preservation | 2". In the prose, after
  "\cite{r40,r60}", add: "Liu et al. \cite{rNN} colour a t-SNE layout of
  word2vec and GloVe vectors by how well each word keeps its neighbours, a
  rank-based measure at one neighbourhood size, and show that PCA and t-SNE
  can mislead about analogies." Then "What this work adds" still holds:
  several projections, all K, seeds, six language models, a tested
  hypothesis.

### B5-3 (major): the table note claims sources that are not in the notebook
- Location: note under Table `tab:related` (l. 228): "Read from each paper
  (copies in the NotebookLM notebook of the study)". Also the comment on
  l. 208.
- What is wrong: Cai et al. 2021 and Jo and Choi 2026 are not in notebook
  d811b20c. `docs/AUDIT.md` l. 535 to 540 says "and on the publishers'
  pages", so the paper and the audit trail disagree.
- Evidence: NB answers: "The paper ... Cai, Huang, Bian, and Church (ICLR
  2021) is not present in this notebook" and "Jo and Choi (2026) ... is not
  present in this notebook". Both rows are correct in substance when checked
  on the web (see "Checked and correct" below).
- Fix: "Read from each paper (NotebookLM notebook of the study; Cai et al.
  and Jo and Choi from the publishers' pages, OpenReview xYGNO86OWDH and
  doi:10.3390/app16073307)". Or add the two PDFs to the notebook.

### B5-4 (minor): the Brown tag mapping in the text is incomplete
- Location: Sec. "The confirmatory sample", l. 633 to 638.
- What is wrong: the text gives `NN`, `NNS` to nouns. The code also maps
  `PN` (nominal pronoun) to nouns, and five such words are in the 216
  confirmatory nouns. The text also says nothing about the other
  function-word tags, or about negated, contracted and foreign tags, which
  are excluded.
- Evidence: `ensy/dataset.py` l. 57 (`"PN": "content_noun"`), l. 60 to 66
  (AT, ABN, ..., RP to function words), and l. 84 to 86 (tags with `*` or
  `+`, and `FW-` tags, set to OTHER). Command:
  `python -c "import json;w=[i['word'] for i in json.load(open('data/dataset_brown.json'))['items']];print([x for x in ['nothing','something','everything','anything','anyone'] if x in w])"`
  gives `['nothing', 'something', 'everything', 'anything', 'anyone']`.
  Brown manual, List of Tags (https://icame.info/icame_static/manuals/BROWN/INDEX.HTM):
  "PN: nominal pronoun (everybody, nothing)".
- Fix: "(`NN`, `NNS` and the nominal pronouns `PN`, e.g. *nothing*, to
  nouns, since PTB tags them `NN`; `VB*` to verbs; the forms of *be*, *have*
  and *do* (`BE*`, `HV*`, `DO*`) and the closed-class tags (articles,
  determiners, pronouns, prepositions, conjunctions, modals, wh-words) to
  function words; negated, contracted and foreign-word tags outside the
  partition)". I could not check the PTB side here (no NLTK data offline),
  so the clause "since PTB tags them NN" rests on the code comment at l. 52
  and should be checked.

### B5-5 (minor): Venna and Kaski, "eleven methods" and "K = 5 to 50"
- Location: l. 188 and 189; Table row "Venna & Kaski 2006".
- What is wrong: the paper compares ten methods (PCA, LLE, Laplacian
  eigenmap, Isomap, SOM, CCA, CDA, SNE, geodesic SNE, and the average of 100
  random projections) with its own local MDS, which comes in two variants
  (Euclidean and geodesic). That is eleven or twelve, depending on how you
  count, and one of them is a random baseline. For K, the figure ticks run
  from 5 to 50; the text gives no range. NotebookLM's claim that the curves
  start at k = 1 is read from a plot and I could not confirm it.
- Evidence: NB, Fig. 1 caption ("PCA ... SNEG: SNE using geodesic
  distances. Rproj is the average value of 100 linear random projections");
  Sec. 4.1 ("we will present results for both versions"); Fig. 4 uses "a
  neighborhood of size 10"; Figs. 1, 2 and 5 have ticks "5 10 ... 50".
- Fix: prose: "compare their local MDS with nine methods and a random
  baseline on synthetic and gene-expression data, with trustworthiness and
  continuity for K up to 50". Table: "\(K \le 50\)".

### B5-6 (minor): Kobak and Linderman, data and measures
- Location: Table row "Kobak & Linderman 2021"; l. 193.
- What is wrong: two of the three data sets are cytometry, not
  transcriptomes, and there are two measures, not one.
- Evidence: NB (bioRxiv version): "all three datasets analyzed in the
  original publication (sample sizes from 320 000 to 820 000 cells)",
  namely T-cell and Samusik_01 cytometry and the Microwell-seq mouse cell
  atlas. Global structure is measured by "Pearson correlation between
  pairwise distances", and reproducibility by the correlation of
  coordinates between subsample and full embeddings. The Nature page
  (https://www.nature.com/articles/s41587-020-00809-z) lists the same.
- Fix: Data: "single-cell transcriptomic and cytometry data". Measures:
  "correlation of distances; reproducibility across subsamples".

### B5-7 (minor): Jo and Choi, "one measure at one K"
- Location: l. 199 and 200; Table row "Jo & Choi 2026".
- What is wrong: the paper reports trustworthiness at k = 15 (0.92 at
  N = 5000) and also a top-10 nearest-neighbour overlap above 89%. Its
  layout is a "surrogate 3D layout calibrated to emulate overlap patterns
  observed after manifold projection". The paper does not say that UMAP was
  run on the 128-D synthetic vectors.
- Evidence: MDPI page https://www.mdpi.com/2076-3417/16/7/3307, Table 1 and
  Secs. 4.1, 4.2: "we computed the Trustworthiness metric (k = 15)",
  "nearest-neighbor overlap (Top-10 cosine similarity consistency)
  remained above 89%".
- Fix: Measures: "\(M_T\) (\(K=15\)), 10-NN overlap". Projections: "UMAP
  (surrogate layout)". Prose: "with no measure or with one or two measures at
  one \(K\)".

### B5-8 (minor): no source for the confirmatory/exploratory distinction
- Location: Sec. 1 (l. 134 to 145) and "Confirmatory protocol" (l. 770 to
  789).
- What is wrong: the paper leans on the difference between prediction and
  postdiction, including the case where the hypothesis was drafted after the
  first sample was seen, but it cites nothing for it.
- Evidence: Nosek, Ebersole, DeHaven, Mellor, "The preregistration
  revolution", PNAS 115(11):2600 to 2606, 2018, doi:10.1073/pnas.1708274114
  (PubMed 29531091). The abstract says: "Preregistration distinguishes
  analyses and outcomes that result from predictions from those that result
  from postdictions", and it discusses cases "when the data already exist".
- Fix: cite it at "What makes the test confirmatory is the order of the next
  steps" (l. 136).

### B5-9 (minor): section of Demšar for Bonferroni; how the jackknife is computed
- Location: l. 736 to 741.
- Evidence: Demšar 2006 PDF (jmlr.org/papers/volume7/demsar06a). Sec. 3.2
  ("Comparisons of Multiple Classifiers") mentions Bonferroni only in
  passing. The procedure is in Sec. 3.2.2: "The Bonferroni-Dunn test ...
  controls the family-wise error rate by dividing α by the number of
  comparisons made". That is for comparisons with a control; the paper
  applies it to all 15 pairs, which still controls the family-wise error,
  only more conservatively. 2.935 is correct:
  `python -c "from scipy.stats import norm; print(norm.ppf(1-0.05/30))"`
  gives `2.935199468866699`. McIntosh (arXiv:1606.00497, Sec. 2) gives the
  delete-d jackknife and its consistency for √n < d < n − 1. Here d = 86 and
  √432 ≈ 20.8, so the condition holds. The paper uses 50 random subsets, not
  all C(N, d).
- Fix: `\cite[Sec.~3.2.2]{r45}`, and add "(estimated from the 50 random
  subsets)" after "delete-\(d\) jackknife standard error".

## 3. Checked and found correct
- Espadoto et al. 2021: 44 techniques, 18 real data sets, five metrics,
  K = 7 for M_T and M_C, 2-D (NB, Secs. 2, 6.1, 9).
- Smilkov et al. 2016: PCA, t-SNE and custom linear projections, no UMAP,
  2-D and 3-D, no faithfulness measure (NB, Sec. 3). Authors match arXiv
  1611.05469, and the NIPS 2016 workshop is named in the NB arXiv record.
- Cai et al. 2021: PCA only ("the 3-D plots are obtained using PCA"),
  2-D and 3-D, no faithfulness measure, contextual embeddings of BERT,
  D-BERT, GPT, GPT-2, ELMo (OpenReview PDF id xYGNO86OWDH). Authors and
  venue confirmed on mlanthology.
- Ning et al. 2025 (r59): authors Alex Ning, Vainateya Rangaraju, Yen-Ling
  Kuo; title and arXiv 2511.21594 confirmed (submitted 2025-11-26). GPT-2
  Large and LLaMa-7B, PCA and UMAP, 2-D, no quantitative measure (NB). They
  also project GPT-2 positional embeddings, so "hidden states" is slightly
  narrow but not wrong.
- Jo and Choi 2026 (r60): Junghee Jo and Junho Choi, Appl. Sci. 16(7) 3307,
  2026, synthetic data, 3-D (MDPI page).
- Brown manual (r61): title "Manual of Information to accompany A Standard
  Corpus of Present-Day Edited American English, for use with Digital
  Computers", Francis and Kučera, Dept. of Linguistics, Brown University,
  Providence, 1964, revised 1971, revised and amplified 1979. The corpus
  has 1,014,312 words, 500 samples, text "printed in the United States
  during the calendar year 1961", and 15 categories A to R, so "about a
  million words ... fifteen text categories" is correct. The table's
  1,161,192 tokens is NLTK's count, which includes punctuation; it matches
  `data/dataset_brown.json` `counts.corpus_tokens`.
- Kobak and Linderman: the conclusion "initialisation drives much of the
  global structure" is fair, and the source says it more strongly
  ("entirely attributed").
- Venna and Kaski: data (two synthetic, two gene-expression), M_T and M_C,
  2-D. Lee and Verleysen: co-ranking criteria over 1 ≤ K ≤ N − 1, 2-D.
- r46 McIntosh (title, author, 2016) and r45 Demšar (JMLR 7, 1 to 30,
  2006) match their sources. `check_claims.py`: 0 failures.
- Not verified (publisher pages blocked): the volume and page numbers of r1
  and r37. Lee and Verleysen's own citation of r23 (Neural Networks
  19:889 to 899, 2006) matches the bibliography.
