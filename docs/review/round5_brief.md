# Round 5 brief: review of the reframed paper (24 December 2026)

The paper was reframed after round 4. Review the version on branch `dev`
(commit `d6a41be` or later) as an examiner would. ENSy is the instrument that
produces the thesis evidence; it is not itself the object of study. Judge the
paper as a study of embedding geometry under dimensionality reduction.

## What changed since round 4

- Title of the TCC proposal: *Geometric Analysis of Embedding Spaces Through
  Dimensionality Reduction*.
- The proposal's hypothesis (Sec. 1.4 of the proposal) is tested as claims C1
  to C3 with criteria frozen in `docs/PROTOCOL.md` (commit `22150c9`) before a
  confirmatory sample was built (Brown corpus, 216 nouns + 216 verbs, disjoint
  from the PTB sample; `data/dataset_brown.json`, commit `033d5b5`). Evaluated
  by `docs/confirmatory.py`. The earlier H2/H3 are now exploratory E1/E2.
- New: related-work section and table; 95% intervals including word sampling
  (Table "intervals", "intervals-brown"); 2-D over five seeds; a paragraph on
  the end of the R_NX curves (`scripts/r_nx_tail.py`); Hilbert section trimmed
  to future work; CI reproduces the confirmatory sample.
- History of the change: `docs/AUDIT.md`, section 13.

## Material

- Repository: `/home/claude/ensy` (do not edit anything except your own
  output file; do not commit). Paper source `docs/DOCS.tex`, PDF
  `docs/DOCS.pdf`. Results `results/*_37ad3d560734.*` (exploratory) and
  `results/*_cd8ff9c81179.*` (confirmatory). Prose checks:
  `docs/check_claims.py` (0 failures expected).
- Python with the pinned stack: `/home/claude/venv312/bin/python` (run from
  the repo root; `import ensy` before numpy). The Hugging Face Hub is not
  reachable; the embeddings are not available here, only the result files.
- The TCC proposal (Portuguese PDF):
  `/mnt/user-data/uploads/72e4cf25-Escopo_Pesquisa_TCC_An_lise_Geom_trica_do_Espa_o_Sem_ntico_de_Modelos_de_Linguagem_atrav_s_de_T_cnicas_de_Redu__o_de_Dimensionalidade.pdf`
- Earlier rounds: `docs/review/ROUND3_CONSENSUS.md`,
  `docs/review/ROUND4_SIX_MODELS.md`, `docs/review/reviewers/`.
- Sources (NotebookLM): notebook "Matemática para Machine Learning", id
  `8bbb7633-51e1-45ad-9663-b02bcbc67191`; notebook "TCC ENSy: Redução de
  Dimensionalidade e Embeddings (fontes)", id
  `d811b20c-6b4c-4180-b568-69712548f632` (includes Espadoto et al. 2021,
  Smilkov et al. 2016, Ning et al. 2025, Venna & Kaski 2006, Lee & Verleysen
  2009, Kobak & Linderman 2021). Load the tools with ToolSearch:
  `select:mcp__remote-devices__gemini-notebook-mcp__notebook_query,mcp__remote-devices__gemini-notebook-mcp__cross_notebook_query`.
  Use `new_conversation: true` and `timeout: 240`; run your queries one at a
  time (other reviewers query the same notebooks; on RESOURCE_EXHAUSTED or a
  timeout, wait a minute and retry once, then fall back to the web). A web
  source may be used only if you fetched its URL with WebFetch and the claim
  is in it.

## Rules

1. No claim from memory. Every statement about a method or a paper carries
   its source (author, year, section/equation/page, URL/DOI or the NotebookLM
   answer). Every number about ENSy comes from `results/`, the paper, or a
   script you ran (give the command and its output).
2. If a source does not support a claim in the paper, say so. If you cannot
   find a source for one of your own points, drop the point.
3. Be critical of everyone, the author and the previous reviewers included.
   Do not simulate physical tests (the gamepad tests are known to be pending).
4. English, no em dashes.
5. Write your report to `docs/review/reviewers/reviewer<X>_round5.md`.

## Report format

1. Verdict (accept / minor revision / major revision) with one paragraph.
2. Findings, numbered, each with: severity (blocking / major / minor),
   location (section, table, line of DOCS.tex), what is wrong, evidence
   (source or script output), the concrete fix (exact wording when it is
   text).
3. What you checked and found correct (short list), so the consensus knows
   the coverage.
