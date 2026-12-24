# State of the project (23 December 2026, closing)

Branch `dev`, merged into `production` at the end of the day. Everything planned for
this round is done; the only open items are the ones listed at the end, each with
the reason it is open.

## What is in place

- **Models.** Six tied causal Transformers, base checkpoints, one per releasing
  organisation: GPT-2, Qwen 2.5 0.5B, Gemma 2B (v1, gated), OLMo 1B, SmolLM2 360M,
  BLOOM 560M (`ensy/models.py`; tying tested in `tests/test_models.py`).
- **Dataset.** N = 432 (144 per category), hash `37ad3d560734`, rebuilt with
  transformers 5.27.1.
- **Results.** Main matrix, ablation, sensitivity, robustness and resampling,
  computed on the workstation (i9-13900K, Linux) and reproduced by CI run
  51451412015 on three other processors; the 36 saved layouts identical bit for
  bit. Windows does not reproduce t-SNE/UMAP layouts (paper, limitations).
- **Paper** (`docs/DOCS.tex`, `docs/DOCS.pdf`). Rewritten for the six models with
  sources checked in NotebookLM (notebook "TCC ENSy: Redução de Dimensionalidade e
  Embeddings (fontes)") and on the ACL Anthology; `docs/check_claims.py` 0 failures;
  round-4 review applied (`docs/review/ROUND4_SIX_MODELS.md`), including the stricter
  rule for differences between models.
- **Interface.** Editor-like workbench with own icons, Chrome-style tabs, resizable
  and keyboard-accessible panels; screenshots and the README GIF regenerated.
- **Frame rate.** Notebook (native): 60 Hz at N = 432; 45 to 54 FPS at 3,000 points.
  Workstation (WSL): see `docs/benchmarks/README.md`.
- **Dependencies.** Security bump validated by CI with identical numbers; the
  Dependabot alerts of `production` close with the merge.
- **Licences.** MIT (code), CC BY 4.0 (documents), `NOTICE.md` for third-party
  material.

## Open items

| Item | Why it is open | How to close it |
|---|---|---|
| DualShock 4 over USB and Bluetooth with a physical controller (GP-1 to GP-13) | needs the controller in hand; the simulated controller passes 16/16 | `docs/TEST_PLAN.md`, section 6 |
| Cause of the last-bit PCA difference on Windows | found on 23 December; results are reproduced on Linux and the limit is stated | compare the LAPACK/OpenBLAS paths of the Windows and Linux wheels stage by stage |
| 2-D analysis over five seeds (reviewer suggestion) | optional; the single seed is stated | add the 2-D layouts to the sensitivity run |

## Security notes

- The Hugging Face token lives in the workstation's `~/.cache/huggingface/token`;
  rotating it is recommended.
- The workstation has SSH access to GitHub only (no API token).
