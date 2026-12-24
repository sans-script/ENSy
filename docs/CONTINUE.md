# State of the project (24 December 2026)

Branch `dev`, merged into `production` (`2ccdbc1`) after CI run 51647308066 passed (72 layouts bit for bit, hash-locked dependencies). The thesis is *Geometric Analysis of Embedding Spaces Through
Dimensionality Reduction*; ENSy is the instrument that produces its evidence, not
the object of study.

## What is in place

- **Models.** Six tied causal Transformers, base checkpoints, one per releasing
  organisation: GPT-2, Qwen 2.5 0.5B, Gemma 2B (v1, gated), OLMo 1B, SmolLM2 360M,
  BLOOM 560M (`ensy/models.py`; tying tested in `tests/test_models.py`).
- **Samples.** Exploratory: PTB, N = 432 (144 per category), hash `37ad3d560734`.
  Confirmatory: Brown, 216 nouns + 216 verbs, disjoint, hash `cd8ff9c81179`, built
  after `docs/PROTOCOL.md` was committed.
- **Hypothesis.** The proposal's hypothesis, tested as C1 to C3
  (`docs/PROTOCOL.md`, `docs/confirmatory.py`). Brown: C1 28/36 and C2 30/36 partly
  supported, C3 supported (weak); with word sampling 21 and 18 of 36 cells resolved, so C2 sits at its threshold. E1/E2 are exploratory. Details: `docs/AUDIT.md`, section 13.
- **Results.** Main matrix, ablation, sensitivity (now with 2-D over five seeds),
  robustness and resampling on both samples (on Brown, ablation and robustness
  were added after the confirmatory analysis and are exploratory).
  Computed on the workstation (i9-13900K, Linux). CI reproduces all of them,
  including the confirmatory sample (`.github/workflows/experiment.yml`).
- **Paper** (`docs/DOCS.tex`, `docs/DOCS.pdf`). Reframed: abstract, contributions,
  related-work section and table, two-sample dataset table, confirmatory results,
  95% intervals with word sampling, 2-D seed ranges, 3-D justification, Hilbert as
  future work. `docs/check_claims.py`: 0 failures. Sources checked in NotebookLM or on the publishers' pages (AUDIT section 13).
- **Interface, frame rate, dependencies, licences.** Unchanged since 23 December
  (see `docs/AUDIT.md`, section 12).

## Open items

| Item | Why it is open | How to close it |
|---|---|---|
| DualShock 4 with a physical controller (GP-1 to GP-13) | Bluetooth on Windows 11 reported working by the author on 24 December, without per-item records; USB and GP-12 not run; the simulated controller passes 16/16 | record GP-1 to GP-13 one by one over USB and Bluetooth (`docs/TEST_PLAN.md`, section 6) |
| Pillow 13.0.0, CVE-2026-137940 | no fixed release yet; ENSy does not use `ImageMath` (AUDIT, Dependencies) | bump Pillow when a fix is released |
| Review of the reframed paper | done (rounds 5 and 6, `docs/review/ROUND5_REFRAMED.md`, `docs/review/ROUND6_CONSENSUS.md`) | -- |

## Security notes

- The Hugging Face token lives in the workstation's `~/.cache/huggingface/token`;
  rotating it is recommended.
- The workstation has SSH access to GitHub only (no API token).
