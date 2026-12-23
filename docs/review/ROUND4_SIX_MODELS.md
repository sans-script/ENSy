# Round 4: review of version 2.3.0 (six tied causal Transformers)

Three reviewers, simulated by independent agents that did not write the text,
reviewed `docs/DOCS.tex`, the results of dataset `37ad3d560734`, the code and the
documentation on 23 December 2026, after the change of model set. They were asked
to be critical, including of the author's choices, to verify numbers against the
result files and facts against primary sources, and not to invent results or
references.

- **A**: dimensionality reduction and evaluation methodology.
- **B**: language models, embedding geometry and bibliography (checked against the
  arXiv / ACL Anthology / OpenAI reports and the Hugging Face configurations).
- **C**: reproducibility, software engineering and visual analytics (ran the fast
  test suites and the TypeScript check).

Verdicts: A, major revision (the paper broke its own decision rule in several
places, and the rule for model differences was too permissive); B, minor
corrections of facts and citations; C, several inconsistencies between the paper,
README, audit, test plan and the code.

## What was changed (all accepted points)

| Point | Reviewer | Change |
|---|---|---|
| The rule for model differences used the SD of 80 % subsamples, which understates the error of the full-sample difference by the delete-d factor (2 here) | A | Rule now requires both the re-projection interval and the full-sample difference +- 2.935 jackknife SE to exclude zero. 7 of 75 comparisons by Q_NX (was 34), 9 by M_T, 0 by B_NX. Tables, text, limitations and `check_claims.py` updated |
| "Gemma and BLOOM are the two lowest" stated as an ordering | A | Stated as point estimates; only the 7 supported orderings are claims |
| AUC, R_NX(5), R_NX(100) and h10 statements made from the canonical seed against the seed-range rule | A | Rewritten by seed range: R_NX(5) tied in Gemma; R_NX(100) UMAP above t-SNE p=30 only in Qwen and OLMo; t-SNE purity above the original by seed range in two models at p=5, none at p=30 |
| Centring ranks read from seed means | A | Rewritten with overlapping seed ranges; BLOOM's gain stated |
| Perplexity-5 sign: two more zero crossings (SmolLM2 centred, Gemma Euclidean) | A | All four cases listed |
| Abstract did not name the measure for "least faithful" | A | Names Q_NX and the rule |
| 2-D results rest on one seed | A | Stated in the text and the limitations |
| Numbers from scripts outside the result files | A | The Results introduction names them |
| Untested "hub surplus" explanation | A | Removed; stated as not tested |
| UMAP range "10 to 50" | A | "about 10 to 50 or more"; the per-model end (51 to 87) given |
| Density: Pearson defined, Spearman reported first | A | Background defines both and names Spearman as primary |
| SNS identity wording | A | Reworded |
| Qwen also has fewer tokens than rows (151,665 / 151,936) | B | Added; BLOOM 250,880 attributed to `config.json` |
| Gemma 8,192 cited to Table 1, which has no such row | B | Cited to the report's text |
| "124M to about 2B" | B | "about 2.5B" (Gemma: 2B non-embedding parameters) |
| OLMo-1B-hf model card says 3 T tokens; the report's Table 1 says 2 T | B | Both given, with sources |
| SmolLM2 360M sequence length inferred from the 1.7B table | B | "not reported for 360M; 8,192 in the checkpoint's configuration" |
| Criterion "one per laboratory" with BigScience coordinated by Hugging Face | B | Criterion restated as releasing organisation, with the relation disclosed |
| "No distillation" broader than the exclusion | B | Restated: no distillation loss in place of next-token prediction; synthetic data not excluded |
| BLOOM's embedding LayerNorm and Gemma's sqrt(d) scaling | B | Both stated (Gemma's from the Transformers implementation); rows taken before them |
| Tying evidence uneven (GPT-2 by library default) | B | Sources per model stated |
| Citations: Qwen Sec. 3.1, BLOOM Sec. 3.1, Gemma 2 Abstract; r55/r58 volume; r17 URL | B | Added |
| Leftovers: comments in `ensy/models.py`, `ensy/projection.py`, `ensy/dataset.py` | B | Updated |
| "72 layouts" are 36 layouts (72 arrays) | C | Corrected in the paper, README and audit |
| Machines listed as bit-identical without evidence | C | Only documented ones listed; CI processors per job named |
| Wrong cross-reference for the one-ulp instability | C | Points to `reviewerB_round2.md`, item 0.2, and its script |
| "any x86-64 processor with AVX2" in the appendix and workflow | C | "Linux x86-64 with AVX2 and FMA" |
| Where the results come from stated three ways | C | One statement: workstation run, reproduced by CI 51451412015 |
| Compare job could pass with missing files | C | Fails on a missing committed or CI result; checks the number of saved layouts |
| Bit-level claim read as covering all analyses | C | Scoped to the saved layouts |
| Kernel settings not in effect in tests that import NumPy first | C | `tests/conftest.py` imports `ensy` first; `ensy` warns if imported late |
| TEST_PLAN AUT-8, FLX-5, OBJ-1/2 stale; no workbench criteria | C | Updated; UI-8 to UI-10 added |
| README section 12 without robustness and resampling; Python/ARM note | C | Added |
| Benchmarks README: N = 438 header, 62 to 64 FPS above the stated ceiling | C | Labelled; the unexplained excess stated |
| `lucide-react` unused | C | Removed (package.json, lock, README) |
| Workbench: stored sizes not validated, saved on every pointer move; separators and tabs not keyboard-accessible; fullscreen promise; pointer capture target; `select-none` on the whole app | C | All fixed |
| `docs/CONTINUE.md` full of finished items | C | Rewritten as the closing state |

## Points not adopted, with the reason

| Point | Reviewer | Reason |
|---|---|---|
| H1 is nearly unfalsifiable | A | The paper already presents H1 as a premise fixed in the research proposal; the proposal cannot be changed after the fact, and the text says so |
| Run the 2-D analysis over five seeds | A | Not done in this round; the single seed is stated where the 2-D results are reported and in the limitations |
| Store AUC minimum and maximum over seeds | A | The seed SD is stored and the text uses it explicitly for the AUC statement ("more than two seed SDs") |
| Pin threads in the evaluation to remove the 3.7e-9 differences | C | Below the 1e-5 tolerance and not affecting any reported digit; the source is stated as not traced |
| SmolLM2 at COLM 2025 | B | Not verified; the arXiv version is cited |
| package.json scripts mixing path styles | C | Documented in README section 15 (Windows paths) |

## Check of reviewer B's corrections in NotebookLM

The reviewers worked without NotebookLM (reviewer B fetched the primary sources on
the web). The facts behind B's corrections were then checked in the NotebookLM
notebook of the project, on the full-text reports: Gemma's 8,192 context length is
in the text, not in Table 1; Gemma's Table 1 gives a vocabulary of 256,128 and Table
2 gives 524,550,144 embedding and 1,981,884,416 non-embedding parameters for the 2B
model; the SmolLM2 report gives no sequence length for the 360M model (Table 6
describes the 1.7B model); BLOOM Sec. 3.3 gives 250,680 vocabulary items with 200
reserved, and ROOTS has about 341 billion tokens (Sec. 3.5 and Table 3, not Sec. 3.1,
which the text had cited and was corrected); Qwen2.5 Sec. 3.1 describes the data and
the 18 trillion tokens, and Table 1 gives tied embeddings for 0.5B; GPT-2 Sec. 2.3
says the model largely follows GPT. All nine statements were confirmed.

Raw reports were returned to the session that ran the review and are summarised
here; every numerical claim in the text is checked by `docs/check_claims.py`.
