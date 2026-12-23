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
2. **Models**: keep GPT-2, Qwen 2.5 0.5B, Gemma 2 2B (decoders, three families) and
   BERT base; replace RoBERTa and ModernBERT with
   - FNet base (`google/fnet-base`): Fourier token mixing instead of self-attention;
   - XLNet base (`xlnet/xlnet-base-cased`): permutation language modelling, Transformer-XL.
   Points to settle first:
   - XLNet is usually classed as generalised autoregressive, not encoder-only
     (masked); the paper must describe it as such, or the "3 + 3" framing changes.
   - Both use SentencePiece; XLNet is cased. The single-token intersection will
     change, so N, the dataset hash and every result change: full rerun, text,
     tables, figures, check_claims, reviewers.
   - Check that both checkpoints expose a safetensors input matrix for range
     extraction (key names) and whether it is tied to the output layer.
   - The GPT-2/RoBERTa shared-token comparison leaves the paper.
3. **Interface**: VS Code-like layout (sketch: `docs/design/panel-layout-sketch.png`):
   activity bar + resizable left side bar, central editor area with tabs
   (e.g. "gpt2-t-sne"), resizable bottom panel, resizable right panel, title bar
   with a central command/search box, drag handles between panels.
