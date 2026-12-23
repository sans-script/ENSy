# Where we stopped (23 December 2026, 15:00 BRT)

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
   Context column: config `max_position_embeddings` is a position limit, not
   always the training sequence length (GPT-2 1,024; Qwen 32,768; Gemma 8,192;
   OLMo 2,048; SmolLM2 8,192). BLOOM has no such field: ALiBi biases attention by
   distance instead of adding position embeddings (BLOOM paper Sec. 3.2.3); the
   model card gives training sequences of 2,048 tokens (checked for the 176B card;
   confirm for 560M). Report "training sequence length" from papers/cards instead.
   BLOOM also applies a LayerNorm right after the embedding layer: the rows studied
   are before it (same treatment as BERT's word-piece table).
   Re-run the probe with the pinned transformers 5.27 and fixed revisions when
   the specs go into ensy/models.py.
   Rejected and why: Llama 3 8B / Mistral 7B (untied and 7-8B, confound tying with
   scale; Mistral's 32k vocabulary shrinks N), OLMo 2 1B (untied), Llama 3.2 1B
   (distilled), Gemma 2 2B (distilled), XLNet (permutation LM), encoders and Mamba
   (other question).
3. **Interface**: VS Code-like layout (sketch: `docs/design/panel-layout-sketch.png`):
   activity bar + resizable left side bar, central editor area with tabs
   (e.g. "gpt2-t-sne"), resizable bottom panel, resizable right panel, title bar
   with a central command/search box, drag handles between panels.
