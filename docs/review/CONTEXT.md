# Shared context for the agents (examination panel and reviewers)

Work: TCC (undergraduate thesis) by Alexandre (BICT / Computer Engineering, UFMA, São Luís), title
"Representação Geométrica do Conhecimento" (geometric representation of knowledge) / system **ENSy (Embedding Navigation System)**.
ENSy projects the (static) *input embedding* matrices of four language models
(Qwen 2.5 0.5B-Instruct, Gemma 2 2B, GPT-2, BERT base uncased) over a lexical set of
438 words derived from the Penn Treebank (nouns, verbs and function words), with
five projection configurations to 3D (PCA, t-SNE perplexity 5, t-SNE perplexity 30,
UMAP, Isomap), and measures fidelity with the co-ranking framework (Lee & Verleysen 2009:
trustworthiness/continuity M_T and M_C, Q_NX, B_NX, per-token B_NX), plus Silhouette,
Davies-Bouldin, scale-normalised stress, Spearman correlation of distances and
local density preservation. Hypotheses H1 to H3 are in the paper.

## Where everything is (read only)

- Repository (branch `production`, commit c9be343): `/home/claude/ensy`
- Paper: `/home/claude/ensy/docs/DOCS.tex` (source) and `/home/claude/ensy/docs/DOCS.pdf` (17 pages)
- Paper figures: `/home/claude/ensy/docs/figures/` (the `_print.png` versions are in the paper)
- Canonical results: `/home/claude/ensy/results/main_c2416895b599.json`,
  `ablation_...json`, `sensitivity_...json`
- Scientific code: `/home/claude/ensy/ensy/` (coranking.py, quality.py, projection.py,
  experiment.py, dataset.py, models.py)
- Tests: `/home/claude/ensy/tests/`
- README: `/home/claude/ensy/README.md`
- Previous audit report: `/home/claude/ensy/docs/AUDIT.md`
- Test plan: `/home/claude/ensy/docs/TEST_PLAN.md`
- Python with the dependencies: `/home/claude/venv/bin/python` (no torch/transformers; the
  raw embeddings are in `/mnt/user-data/uploads/embeddings/*.npy`, 438 rows each, in the
  order of `data/dataset.json`). Note: this machine has AVX-512, so t-SNE matches the
  canonical run but UMAP does not match bit for bit (documented limitation).

## Rules

- **Do not change anything in `/home/claude/ensy`.** Write only to the indicated output file.
- Every criticism must point to the exact passage (file and line, section of the paper, table or figure).
- Every statement about the literature must have a consultable public source that you **opened**
  (DOI, arXiv, official page), with URL. Do not invent references, numbers or quotations. If you
  could not verify it, say "not verified".
- Distinguish: (a) factual or methodological error, (b) weakness the examination panel would exploit,
  (c) suggestion for improvement, (d) writing issue. Give a priority (high/medium/low).
- You may run code to check numbers (e.g. recompute a metric from the
  embeddings), but state what you ran.
- Write in Brazilian Portuguese, without em dashes (use a comma, a colon or parentheses).
