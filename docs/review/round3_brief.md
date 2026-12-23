# Round 3 brief: consensus on every open point

This round closes the review. Nothing may be left "for future work": every
point ends in a decision (adopt, reject, or adopt with a stated limit), with
the source that justifies it.

## Material

- Repository (branch `dev`): `/home/claude/ensy`. Paper: `docs/DOCS.tex`
  (results regions are regenerated from `results/*.json` by
  `docs/update_results.py`; the current numbers are from the four-model
  canonical run and will be replaced by a six-model run). Code: `ensy/`.
- Earlier rounds: `docs/review/reviewers/reviewer{A,B,C}_round{1,2}.md`,
  summary `docs/review/PEER_REVIEW_REPORT.md`, panel `docs/review/panel/`.
- Embeddings of the four original models (previous dataset, N = 438, same words
  except `appropriations`, `yen`): `/mnt/user-data/uploads/embeddings/*.npy`
  (load with `ensy.models.EmbeddingCache("/mnt/user-data/uploads/embeddings")`
  on the dataset of commit 898e451: `git show 898e451:data/dataset.json`).
  Python with the pinned stack: `/home/claude/venv312/bin/python`. The
  Hugging Face Hub is not reachable from this machine.
- Sources:
  1. NotebookLM, the project's main notebook "Matemática para Machine Learning:
     Fundamentos e Aplicações", id `8bbb7633-51e1-45ad-9663-b02bcbc67191`
     (74 sources: Lee & Verleysen 2009 and 2008, Venna & Kaski 2006, van der
     Maaten & Hinton 2008, McInnes et al. 2018, Tenenbaum et al. 2000,
     Ethayarajh 2019, Jeon et al. 2023 (ZADU), Pearson 1901, Hotelling, the
     scope document, textbooks).
  2. NotebookLM, complementary notebook "TCC ENSy: Redução de
     Dimensionalidade e Embeddings (fontes)", id
     `d811b20c-6b4c-4180-b568-69712548f632` (Radovanović et al. 2010; Mu &
     Viswanath 2018; Gao et al. 2019; Venna et al. 2010; Lee & Verleysen 2008;
     Kobak & Linderman 2021; Wattenberg et al. 2016; Wang et al. 2021 (JMLR,
     "Understanding how DR tools work"); Smelser et al. 2024; Demšar 2006;
     Radovanović-style hubness work; Liu et al. 2019 (RoBERTa); Warner et al.
     2024 (ModernBERT); He et al. 2021 (DeBERTaV3); Devlin et al. 2019;
     Qwen2.5 and Gemma 2 reports; wordfreq (Speer, Zenodo); Smilkov et al.
     2016; umap-learn reproducibility docs; numba environment variables;
     scikit-learn TSNE docs).
  Query them with the tools `mcp__remote-devices__gemini-notebook-mcp__notebook_query`
  (one notebook) or `..._cross_notebook_query` (both); load the schemas first with
  ToolSearch (`select:mcp__remote-devices__gemini-notebook-mcp__notebook_query,mcp__remote-devices__gemini-notebook-mcp__cross_notebook_query`).
  A web source may be used only if its URL is accessible (fetch it with
  WebFetch) and the claim can be checked in it.

## Rules

1. No claim from memory. Every factual statement about a method, a paper or a
   number carries its source: author, year, title, and the section, equation,
   page or figure, with the URL or DOI, or the NotebookLM answer that quotes
   it. Every number about ENSy comes from a file in `results/`, from the paper,
   or from a script you ran (give the script and its output).
2. If a source does not support a claim, say so; if you cannot find a source,
   the claim is withdrawn, not kept.
3. Be critical of everyone, the author included: the points below come from
   the author and must be judged on their merits.
4. English. No em dashes.
5. Do not edit the repository except your own output file. Do not commit.

## A. Divergences recorded in round 2 (decide each one)

1. **Procrustes with reflection in the figures.** C wanted pure rotation
   (det = +1); B showed the reflection gives a much better alignment (residual
   0.68 vs 0.98, Qwen Isomap). Decide, with a source on orthogonal Procrustes
   and on whether a reflected 3-D layout is an equally valid view of the same
   projection.
2. **Centring by the sample mean vs the vocabulary mean.** The author has
   decided **not** to use the vocabulary mean. The paper's robustness variant
   centres by the mean of the 438 words. Decide whether that is a defensible
   final choice (and what exactly the paper must say so that no "future work"
   remains), with sources (Mu & Viswanath 2018 remove the mean of their
   vocabulary sample; check what they actually do and what follows for a
   438-word sample).
3. **Subsampling with fixed layouts.** Now implemented as an additional
   analysis (`ensy/experiment.py`, `run_resampling`): each of 50 repetitions
   draws the same 80% of the words for every model and re-projects them with
   seed = repetition index; paired differences, 2.5 to 97.5 percentile range.
   Decide whether this design is adequate (number of repetitions, percentile
   interval from 50 values, pairing, Isomap removing points) and which of the
   two analyses the paper should use for statements about model differences.

## B. Changes made since round 2 (check them)

4. **Six models instead of four.** The author asked for balance: three
   decoders (GPT-2, Qwen 2.5 0.5B-Instruct, Gemma 2 2B) and three encoders
   (BERT base uncased, and new: RoBERTa base, ModernBERT base). Rationale given:
   RoBERTa keeps GPT-2's byte-level BPE vocabulary at a similar size, so GPT-2
   vs RoBERTa contrasts the training objective with the vocabulary held fixed;
   ModernBERT is a 2024 encoder, of the same generation as Qwen 2.5 and Gemma 2.
   All 438 words stay single tokens in RoBERTa; ModernBERT splits two
   (`appropriations`, `yen`), replaced by the next most frequent nouns (`value`,
   `world`). Judge the choice critically: is "balance" by count meaningful when
   decoder sizes are 124M to 2.6B and encoder sizes 110M to 150M? Is the RoBERTa
   claim true (check Liu et al. 2019, Section 4.4)? What can and cannot be
   concluded about "encoders vs decoders" from three of each? Would another
   choice (e.g. DeBERTa-v3, ModernBERT-large, a decoder of encoder size) be
   better? Decide.
5. **Cross-machine reproducibility.** The "UMAP on AVX-512" difference was
   bisected: (i) OpenBLAS caps its thread count at the core count, and the float32
   Gram matrix in the cosine distances changed with the actual thread count;
   (ii) NumPy's AVX-512 `exp`/`power` loops changed the last digits of UMAP's
   curve fit `find_ab_params` (a = 1.5769434602697652 on AVX-512 vs
   1.57694346046584 on AVX2); (iii) numba compiled UMAP for the host CPU
   (`NUMBA_CPU_NAME` alone keeps the host feature list); (iv) Isomap's
   `eigen_solver="auto"` used ARPACK with a random start on every call. Fixes:
   BLAS single-threaded, `NPY_DISABLE_CPU_FEATURES` for the AVX-512 groups,
   `NUMBA_CPU_NAME=haswell` plus an explicit `NUMBA_CPU_FEATURES`, UMAP `a`, `b`
   written out (the AVX2 values), Isomap `eigen_solver="dense"`. Result: all 20
   layouts bit-identical on a 2-core AVX-512 Xeon and a 32-thread AVX2 i9.
   See `ensy/__init__.py`, `ensy/projection.py`. Check that none of these
   changes alters the method (e.g. is the dense Isomap solution the one
   Tenenbaum et al. define; are the written-out a, b what umap-learn fits for
   spread 1, min_dist 0.1).
6. **New analyses**: robustness variants with five seeds; 2-D co-ranking and
   category measures; the unambiguous-category subset (PTB category share
   >= 0.9: 380 of 438 words); 10-NN purity with inflections of the same lemma
   excluded (WordNet lemmatizer via NLTK); frequency control with an external
   source (wordfreq Zipf frequency) next to the PTB counts. Check each design
   against a source and say what the paper must report.
7. **Frame rate with a GPU.** The workstation renders through an NVIDIA RTX 4070
   Ti (WSL2, ANGLE over D3D12); measurements at N = 438 and at the 3,000-point
   import limit will be reported. Say what a fair report contains.
8. **Deferred by the author, by decision:** evaluation with users and tests with
   a physical DualShock 4. Say how the paper must word these so that they are
   scope decisions, not loose ends.

## C. The four "new results" of round 2 need external support

Each must be backed by published work (not only by ENSy's numbers), or be
reworded so that it claims only what ENSy measured:

1. The most faithful technique depends on K (t-SNE best at the nearest
   neighbours, UMAP around K = 30, Isomap or PCA at large K).
2. t-SNE with perplexity 30 is extrusive (B_NX(10) < 0) in every model, seed
   and variant; with perplexity 5 the sign is small and not robust.
3. The categories are already coherent in the original space (77% to 84% of
   the 10 neighbours share the category); only UMAP increases purity in every
   model.
4. BERT has the geometry most concentrated in hubs and the lowest Q_NX under
   every projection (tied with Gemma 2 in t-SNE and UMAP).

For each: the closest published results (supporting or contradicting), what
they show, and the wording the paper may use.

## Output

Write `docs/review/reviewers/reviewer<X>_round3.md` with: one section per item
(A1 to A3, B4 to B8, C1 to C4), each ending in **Decision:** and **Sources:**
(full references with locators). Keep it focused: the decision and the
evidence, not a restatement of the brief.
