# Licensing and third-party material

**Source code** (everything except the documents listed below): MIT License,
see [`LICENSE`](LICENSE). Copyright (c) 2026 Alexandre da Silva Santos.

**Documents** (the paper `docs/DOCS.tex` and `docs/DOCS.pdf`, the figures and
screenshots in `docs/figures/` and `docs/screenshots/`, and the Markdown texts
in `docs/`, including `docs/review/` and `docs/notes/`): Creative Commons
Attribution 4.0 International (CC BY 4.0), see
[`docs/LICENSE-CC-BY-4.0.txt`](docs/LICENSE-CC-BY-4.0.txt). Scripts in
`docs/` (`*.py`) are source code under the MIT License.

**Third-party material is not covered by these licenses** and keeps its own terms:

- **Model weights and tokenizers** (GPT-2, Qwen 2.5 0.5B, Gemma 2B, OLMo 1B,
  SmolLM2 360M, BLOOM 560M) are not redistributed: ENSy downloads the rows it
  needs from the Hugging Face Hub at run time, under each model's own license
  (Gemma requires accepting Google's terms on the Hub).
- **The lexical dataset** (`data/dataset.json`) lists words, part-of-speech
  categories and counts derived from the Penn Treebank sample distributed with
  NLTK; the treebank's own terms apply to that source.
- **The confirmatory sample** (`data/dataset_brown.json`) lists words, categories and
  counts derived from the Brown corpus distributed with NLTK; the corpus's own terms
  apply to that source.
- **Word frequencies** come from the `wordfreq` package at run time; its data
  has its own license (see the package's README).
- JavaScript and Python dependencies keep their licenses (`package.json`,
  `requirements.txt`).
