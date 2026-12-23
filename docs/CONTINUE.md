# Where we stopped (23 December 2026)

## Done on 23 December, evening

- `final.sh` finished: results of the six-model run committed (0af8417), tables and
  curves regenerated. CI 51451412015 dispatched on dev with them: extract, main,
  sensitivity and robustness passed; check that resampling and compare pass.
- Notebook (Ryzen 5 5500U, Radeon iGPU, Edge 159) benchmarks on mains power with the
  new workbench and N = 432 (c1dcadb, 3cc6764); battery runs set aside, not deleted.
- Equal top gap for the editor and bottom-panel tab strips (d0fdae1).
- Text centring (CSS text-box) confirmed in Edge 159. Screenshots recaptured on the
  workstation (Linux, so the numbers match the committed results) with Chromium from
  Playwright 1.66 in a separate venv `.cache/venv-shot` (project pins unchanged): 0342d5c.
- Cross-platform finding: on Windows (notebook) with the same packages and pins, Isomap
  is identical, PCA differs by <= 2.1e-15, and t-SNE/UMAP give different layouts
  (Qwen 2.5, K = 10: T up to 0.0013, B_NX up to 0.009; UMAP +0.014 vs +0.023).
  Linux workstation reproduces the committed layouts bit for bit. Claim scoped to
  Linux in `ensy/__init__.py` and README section 7 (43a4176, bc0c685). Cause of the
  PCA last-bit difference not isolated. The paper (DOCS.tex) must state this.

## Done on 23 December, afternoon (no academic sources needed)

- Dependency bump validated: CI 51399839262 reproduced every number and layout of
  the four-model run with the new pins; `ensy/compare.py` now ignores the library
  version strings recorded under `lexical`.
- Six-model set implemented: `ensy/models.py`, tests (tying, ranged rows), UI,
  docs scripts, README scope/data flow/model table. Dataset rebuilt on the
  workstation with transformers 5.27.1: N = 432, hash 37ad3d560734.
- Interface: editor-like workbench (title bar with command box, activity bar,
  resizable side bars, tabs per model and projection, resizable bottom panel with
  the metrics; sizes remembered per browser). Screenshot script clips to the
  editor area.
- README GIF: title fades with the metrics card (regenerate after the new run).
- Workstation benchmarks (labels on/off) committed; notebook runs excluded.
- Workstation: new venv `.venv-new` (current pins); `~/nltk_data` made private
  (nltk 3.10 refuses world-writable data folders) and re-downloaded.

## Still to do that depends on sources (NotebookLM / papers)

- DOCS.tex rewrite for the six models (methods, results, discussion, model
  descriptions with citations), check_claims.py, reviewers and source audit.
- README findings section (numbers + claims).

# Earlier state (23 December 2026, 15:00 BRT)

Paused because the notebook "alex" is on battery (12%). Work branch: `dev`.

## State at the pause

- **Dependency security bump** (commits 1463a98, 255c9e2): Pillow 13.0.0, nltk 3.10.4,
  transformers 5.27.1, huggingface_hub 2.8.0, tokenizers 0.23.3, torch 2.16.0,
  pytest 9.2.0, pytest-asyncio 1.5.0, pytest-playwright 0.10.0, requests 2.34.2
  (now explicit), accelerate removed, vite 6.4.6 + `npm audit fix` (0 npm
  vulnerabilities; three and react unchanged). Dependabot listed 168 alerts on
  `production` (150 pip, 18 npm) before this bump.
- **CI run 51399839262** (experiment.yml on dev, new pins): extract passed; the
  four analysis jobs were running. Check that the compare job passes (numbers and
  layout bits). If only `lexical.lemmatizer` ("NLTK 3.9.1" string) differs, take the
  new run's results as canonical and update the table footers (commit/versions).
  If the dataset hash or numbers change, transformers 5 changed tokenization:
  investigate before accepting.
- **DOCS.tex** rewritten for six models: abstract, limitations (scope), conclusion,
  reproducibility appendix (`sec:app-reproducibility`), projection parameters,
  global structure, 2-D paragraph, sensitivity, robustness, discussion, cos^2 note,
  ejected-word note (only BERT p=5: "disclosed", 11.4x median radius).
  New source r53 (umap-learn reproducibility page, checked in NotebookLM).
- New scripts: `scripts/behaviour_scale_coverage.py` (97% median, 84% min),
  `scripts/sign_and_outliers.py`.
- **Benchmarks (labels on/off)**:
  - Workstation files are written in `/home/alexandre/manifold/docs/benchmarks/`
    (not committed). `fps_llvmpipe-i9-13900k_chromium_n438_labels-off.json` was
    being re-run (the first run overlapped another job); log `/tmp/fps_rerun.log`,
    ends in RERUNDONE. This session's RTX numbers (26 to 35 FPS at N = 438) are
    lower than the earlier session (52 to 55): WSL session variation, report as is.
  - Notebook runs from today are INVALID (battery saver capped frames at 35.5 ms).
    Repeat the 4 notebook runs on mains power, then commit from each machine
    (`git pull --rebase`, no stash drop).

## Checklist to finish the current round

- [ ] CI 51399839262 green; adopt its results if identical (see above)
- [ ] Rewrite `docs/check_claims.py` for the new text (was being written); 0 failures
- [ ] Rendering/FPS section of DOCS.tex with the labels on/off data
- [ ] Rebuild PDF (`build_pdf.sh`), check overfull boxes and every `\ref`
- [ ] Regenerate figures (projection GIF, curves) and screenshots
- [ ] README: findings for six models with `$...$`, FPS, reproducibility text
- [ ] AUDIT.md canonical-run sentence; MOCK_DEFENCE / PEER_REVIEW point to ROUND3_CONSENSUS
- [ ] `docs/benchmarks/README.md` with the new runs
- [ ] Source-audit agent pass; final CI; merge dev -> production
- [ ] Dependabot alerts on production close after the merge (verify)

## Next round (requested 23 December)

1. **README GIF**: animate the title in the top corner (e.g. UMAP -> Isomap) with the
   same transition as the top-left box, and the other changing elements below it.
2. **Models (decided 23 December, option A)**. Criterion: pure causal Transformer,
   pre-trained from scratch by next-token prediction, base checkpoint (no SFT, no
   distillation), input matrix tied to the output layer; one model per lab, each with
   its own pre-training data and tokenizer. Encoders and Mamba leave the study
   (declared as scope). Training context length is recorded as a descriptive column,
   not a criterion (it does not touch the static input rows).

   | # | Checkpoint | Lab | Pre-training data | Tokenizer | Tied |
   |---|---|---|---|---|---|
   | 1 | `openai-community/gpt2` | OpenAI | WebText | byte-level BPE, 50,257 | yes (checked) |
   | 2 | `Qwen/Qwen2.5-0.5B` (base, replaces Instruct) | Alibaba | own corpus | BPE, 151k | yes (checked) |
   | 3 | `google/gemma-2b` (Gemma v1, replaces distilled Gemma 2) | Google | own corpus | SentencePiece, 256k | yes (AutoConfig, 23 Dec) |
   | 4 | `allenai/OLMo-1B-hf` | AI2 | Dolma (open) | GPT-NeoX-derived, 50,304 | yes (`tie_word_embeddings: true` in the -hf config; the native `allenai/OLMo-1B` config calls it `weight_tying`; paper Table 1) |
   | 5 | `HuggingFaceTB/SmolLM2-360M` | Hugging Face | FineWeb-Edu, DCLM, The Stack, others | own, 49,152 | yes (config) |
   | 6 | `bigscience/bloom-560m` | BigScience | ROOTS (open; 1.61 TB, 46 natural + 13 programming languages, BLOOM paper Sec. 3.1) | own, 250,880 | yes (key absent in config.json; AutoConfig gives True, 23 Dec) |

   **N check done (23 Dec, `scripts/probe_model_set.py` on the workstation,
   transformers 4.49, latest revisions): the six-model set gives N = 432
   (144 per category; function words still bind). Single-token PTB forms per model:
   GPT-2 4,916; Qwen base 4,860; Gemma v1 5,256; OLMo 1B 4,601; SmolLM2 4,812;
   BLOOM 3,986. Any five without BLOOM, and plan B, give 438; BLOOM costs two
   function words. Tying is true for all six. Decision: six models, N = 432.**
   Training sequence length (from papers/cards, checked 23 Dec):
   GPT-2 1,024; Qwen 2.5 4,096 then 32,768 in the final pre-training stage
   (Qwen2.5 report Sec. 3.3); Gemma v1 8,192 (Gemma report); OLMo 1B 2,048 (config;
   confirm in paper); SmolLM2 2,048 extended to 8,192 at the end of pre-training
   (SmolLM2 paper Sec. 4.6, described for the 1.7B; the 360M config says 8,192;
   confirm for 360M); BLOOM 560M 2,048 (model card; ALiBi, no position table).
   Vocabulary vs embedding rows: OLMo tokenizer 50,280 vs 50,304 rows; BLOOM
   tokenizer 250,680 (card) vs 250,880 rows (padding rows are never looked up).
   BLOOM applies a LayerNorm right after the embedding layer (StableEmbedding):
   the rows studied are before it (same treatment as BERT's word-piece table).
   Vocabulary overlap (`scripts/vocab_overlap.py`, tokens compared as text, 23 Dec):
   GPT-2, OLMo and SmolLM2 share about 36-37k forms (Jaccard 0.57-0.59); all other
   pairs 0.12-0.32. Raw strings gave Gemma 0.04-0.07 only because of the space
   marker. For the paper: describe this, do not build a "tokenizer regime" factor
   (the 432 words are one token in every model, and the trio also differs in
   scale, positions and training tokens).
   Re-run the probe with the pinned transformers 5.27 and fixed revisions when
   the specs go into ensy/models.py.
   Rejected and why: Llama 3 8B / Mistral 7B (untied and 7-8B, confound tying with
   scale; Mistral's 32k vocabulary shrinks N), OLMo 2 1B (untied), Llama 3.2 1B
   (distilled), Gemma 2 2B (distilled), XLNet (permutation LM), encoders and Mamba
   (other question).
2b. **Methodology changes for the six-model set (proposed 23 Dec)**
   - Question: how much do projection faithfulness and category geometry vary
     across six families of tied causal Transformers (base checkpoints)? Scope
     sentence lists what is out (encoders, SSMs, untied, distilled, instruction-tuned).
   - Selection criteria as a numbered inclusion list + rejection table (appendix).
   - Checkpoint table columns: lab, params, d, tokenizer type, vocab / rows,
     training tokens, training sequence length, position scheme (learned / RoPE /
     ALiBi), extra ops on the embedding (BLOOM LayerNorm after it; Gemma multiplies
     by sqrt(d) in the forward pass: irrelevant after L2 normalisation, say so),
     revision.
   - Dataset: unchanged procedure, 6 tokenizers, N = 432; state that the studied
     words are one token in every model (segmentation of the items is identical),
     tokenizer effects can only be indirect; vocabulary-overlap table as description.
   - Analyses unchanged (6 x 5 configurations, 15 pairs, z = 2.935, lexical controls,
     centring, 2-D, resampling). Remove: decoder/encoder framing (UI labels, tables),
     the GPT-2/RoBERTa shared-token paragraph, the "three per family / 1/20" argument.
   - Model properties (hubs, mean cosine, d, vocabulary size, training tokens) are
     listed next to the results, never fitted (6 points): descriptions, no correlations.
   - Limitations: no causal attribution; 124M to 2B; GPT-2/OLMo/SmolLM2 tokenizers
     overlap (Jaccard ~0.58); only English single-token words.
3. **Interface**: VS Code-like layout (sketch: `docs/design/panel-layout-sketch.png`):
   activity bar + resizable left side bar, central editor area with tabs
   (e.g. "gpt2-t-sne"), resizable bottom panel, resizable right panel, title bar
   with a central command/search box, drag handles between panels.
