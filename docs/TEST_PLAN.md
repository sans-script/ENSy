# ENSy: test plan and validation criteria

This document defines, for each objective, functionality, algorithm and interaction
mechanism, **how** to verify that it works. It does not record results: what
has already been run, and with which result, is in the audit report
([`AUDIT.md`](AUDIT.md), section 8).

Each test has a type:

| Type | Meaning |
|---|---|
| **INS** | Inspection of code or of a document. Runs nothing. |
| **AUT** | Automated test (Pytest or script). Reproducible by command. |
| **MAN** | Manual test in the interface, with a browser. |
| **HW** | Depends on physical hardware (DualShock 4). |

Commands assume the repository root and the virtual environment in `.venv/`
(`.venv\Scripts\python` on Windows, `.venv/bin/python` on Linux).

---

## 1. Automated suites

| ID | What | Preconditions | Command | Pass criterion |
|---|---|---|---|---|
| AUT-1 | Co-ranking: Q, M_T, M_C, Q_NX, B_NX, B_NX,i, sign, local/global consistency | none | `pytest tests/test_coranking.py -p no:playwright` | all pass |
| AUT-2 | Scope metrics: Davies-Bouldin, scale-normalised stress, distance correlation, local density | none | `pytest tests/test_quality.py -p no:playwright` | all pass |
| AUT-3 | Dataset: PTB and Brown rules, disambiguation, exclusion, balancing, hash | `nltk` installed; the `requires_hub` tests download tokenizers (skipped when huggingface.co cannot be reached) | `pytest tests/test_dataset.py -p no:playwright` | all pass |
| AUT-4 | Extraction: rows via HTTP Range identical to the full matrix; bf16; L2; PCA; Isomap | access to Hugging Face (`network`) | `pytest tests/test_models.py -p no:playwright` | all pass |
| AUT-5 | Interoperability with the TF Embedding Projector (formats and round trip) | none | `pytest tests/test_projector.py tests/test_interop_api.py -p no:playwright` | all pass; the round trip reproduces the metrics to 1e-9 |
| AUT-6 | API contract | server at `http://localhost:3000` | `npm run test:api` | all pass |
| AUT-7 | Frontend typing | `npm install` | `npm run lint` | zero errors |
| AUT-8 | Canonical reproducibility | `HF_TOKEN` secret on GitHub | *ENSy Experiment* workflow (Actions, `workflow_dispatch`) | both samples rebuilt at the recorded tokenizer revisions with hashes equal to the versioned ones; every committed result file of both samples reproduced (`ensy.compare --strict --tol 1e-5`); the 72 saved layouts (main matrix and ablation of both samples) identical bit for bit |
| AUT-9 | Confirmatory claims | AUT-8 artefacts | same workflow, `docs/confirmatory.py` on the committed and on the CI results of both samples | outcomes of C1 to C3 identical |
| AUT-10 | Paper numbers come from the results | committed results | same workflow: `docs/update_results.py`, then `git diff --exit-code docs/DOCS.tex`; `docs/check_claims.py` | no diff; 0 failed checks |

Typical failures: AUT-3/AUT-4 fail without network or without `HF_TOKEN` (Gemma is
restricted), and this does not indicate a code error. AUT-8 runs on Linux runners, where the
pinned kernels reproduce the results on any x86-64 processor with AVX2 and FMA; a run on
Windows does not (see FLX-5).

---

## 2. Objectives of the TCC (undergraduate thesis)

The objectives are those of the research proposal (an unreviewed working draft by the author). ENSy is the current name of the
"Semantic Manifold Vector Visualizer".

| ID | Objective | Type | Procedure | Pass criterion |
|---|---|---|---|---|
| OBJ-1 | Visual analytics platform for inspection and diagnosis of embeddings | MAN | Open ENSy, switch between the 6 models and the 6 projections, activate the behaviour map and probing | Every combination loads without error; the panel shows metrics; probing paints true, false and missing neighbours |
| OBJ-2 | Compare PCA, t-SNE, UMAP and Isomap by trustworthiness and continuity | AUT | AUT-1 and AUT-8; `GET /api/compare` | 30 configurations (6 models × 5) with curves over K ∈ {5, 10, 15, 20} |
| OBJ-3 | Evaluate the preservation of semantic groupings | AUT | AUT-2; result `main_*.json` | 10-NN purity $h_{10}$ and rank separation $A_{\mathrm{sep}}$ in the original space and in each projection; Silhouette and Davies-Bouldin in each projection |
| OBJ-4 | Highlight false neighbours and missing neighbours | MAN | Activate *Probing*, aim at a token | Green = N_K ∩ n_K, red = n_K \ N_K, blue = N_K \ n_K; counts equal to the lists in the right panel |
| OBJ-5 | Metrics of the evaluation framework (scope, 5.3) | AUT | AUT-1, AUT-2 | Each concept has its metric computed: neighbourhood (M_T, M_C), separation (Silhouette, DB), local density, global structure (stress, distance correlation) |
| OBJ-6 | Isomap with filtering of disconnected components | AUT | `test_isomap_keeps_only_giant_component` | Only the giant component is projected; the removed words are listed |

---

## 3. Algorithms and transformations

| ID | Algorithm | Type | Procedure | Expected result |
|---|---|---|---|---|
| ALG-1 | L2 normalisation | AUT | `test_l2_normalisation` | ‖x‖ = 1 for every row; a zero row raises an error |
| ALG-2 | Centred PCA | AUT | `test_pca_matches_centered_svd` | Equal to the SVD of centred X; sign fixed by the largest loading |
| ALG-3 | PCA-NC (ablation) | INS | `ensy/projection.py`, `PARAMS["pca_nc"]` | No centring; never enters the main matrix |
| ALG-4 | t-SNE p = 5 and p = 30 | AUT | `test_projection_is_deterministic` | Same seed and same platform give the same output |
| ALG-5 | UMAP | AUT | same | same |
| ALG-6 | Isomap | AUT | OBJ-6 | same |
| ALG-7 | Ranks (ties broken by index, reflexive = 0) | AUT | AUT-1 | Each non-reflexive row is a permutation of 1..N−1 |
| ALG-8 | Scale-normalised stress | AUT | `test_optimal_alpha_minimises_normalised_stress` | Closed-form α* coincides with the numerical minimiser |
| ALG-9 | Local density | AUT | `test_density_detects_a_crushed_cluster` | Isometry gives correlation 1; an inflated cluster brings the correlation down |

---

## 4. Processing flow and integration

| ID | What | Type | Procedure | Criterion |
|---|---|---|---|---|
| FLX-1 | Frozen dataset loads and the hash matches | AUT | `GET /api/health` | `dataset_loaded: true`, `frozen: true`, `N: 432` |
| FLX-2 | Extraction without downloading the whole checkpoint | AUT | AUT-4 | Rows identical bit for bit |
| FLX-3 | Projection served with all quantities | AUT | AUT-6 | `meta.metrics`, `meta.metrics_all` (K = 1..50), `meta.quality`, `nodes[].b_nx_local` |
| FLX-4 | Honest error when a model or dataset is missing | AUT | `test_unknown_model_is_400`, `test_invalid_engine_returns_http_error` | HTTP 4xx/5xx with a message; no example data |
| FLX-5 | Reproducibility across platforms | AUT | AUT-8 and `python -m ensy.compare` | Linux x86-64 machines (AVX2 + FMA, with or without AVX-512): every layout identical bit for bit. Windows: Isomap identical, PCA within about 1e-15, t-SNE and UMAP different (documented limitation; the paper explains it) |

---

## 5. Interface and interaction (mouse and keyboard)

| ID | What | Type | Procedure | Expected result |
|---|---|---|---|---|
| UI-1 | Keyboard flight | MAN | Click on the viewport (pointer lock); W/A/S/D, R/F, mouse | The camera moves and turns; Esc releases |
| UI-2 | Reticle selection | MAN | Aim at a token | The token closest to the centre (25 px radius) appears in the right panel |
| UI-3 | K slider | MAN | Drag from 1 to 50 | Map, probing and panel follow without waiting for the server; snaps to 5, 10, 15, 20 |
| UI-4 | Camera presets and modes | MAN | Front, Top, Side, Iso; perspective, parallel, two-point | Smooth transition; the final view corresponds to the preset |
| UI-5 | Deep links | MAN | Open `?model=bloom&algorithm=tsne&k=15&focus=time` | Opens in that state; with `camX..camRZ`, the pose is exact |
| UI-6 | Settings persist | MAN | Change layer, K and camera; move and stop; reload | Everything restored, including the pose after stopping the camera |
| UI-7 | Performance in flight | AUT | `python docs/bench_frontend.py` with the server running | `App` renders at most ~15 times/s with the camera moving; compare `script_ms_per_s` and `layout_ms_per_s` with the previous measurement on the **same** machine |
| UI-8 | Workbench panels | MAN | Drag each handle between the panels; hide and show the side bars and the bottom panel from the title bar; reload | Sizes stay within their limits and are restored after reloading (`ensy.workbench.v1`); a corrupted stored value falls back to the default |
| UI-9 | Workbench keyboard | MAN | Tab to a handle and use the arrow keys; Tab to the tabs and use the arrow keys, Enter and Delete | A handle resizes its panel by 16 px per key press; arrows move between tabs, Enter opens one, Delete closes it |
| UI-10 | Tabs per model and projection | MAN | Change model or projection; press +; middle-click or × a tab | A tab exists for each pair opened; + opens the next projection of the current model; closing selects the neighbouring tab |
| UI-11 | Tabs do not move | MAN | Switch between tabs several times; hover each inactive tab | The labels (title case, e.g. "Qwen 2.5 · UMAP") stay at the same height in both states; the hover background is inset and never touches a neighbour; no underline |
| UI-12 | Maximise | MAN | Top-right button, or double-click a tab; then the button again or Esc | The projection takes the whole window; the panels come back as they were |
| UI-13 | Orbit | MAN | Press O; drag in all directions; use the wheel; click a word; press O again | The camera turns to face the origin, then turns about it like a 3-D model; the wheel moves toward or away from the origin; a click pins the word without capturing the cursor; O returns to flight |
| UI-14 | Presentation tour | MAN | Press P; Start with fewer than two saved views; wait; ←, →, Space, Esc. Then save three views and Start again | Automatic tour of eight spread words, one every 6 s, looping; arrows step, Space pauses, Esc stops; with three saved views the tour visits them in order |
| UI-15 | Export figure | MAN | Activity bar, *Export figure*: edit title, caption, legend title and an entry, hide an entry, move the legend; export PNG at 2×, JPEG, WebP, PDF and GIF | The preview follows each edit; the files open; the PNG is twice the viewport size; the GIF turns once about the vertical axis; the HUD is never in the figure |
| UI-16 | Loading state | MAN | Switch to a model and projection not computed yet | After 0.3 s a *Computing ...* box covers the old cloud until the new one arrives |

---

## 6. Gamepad control (DualShock 4)

Reference device: DualShock 4 (CUH-ZCT1 or CUH-ZCT2). Browser:
up-to-date Chrome or Edge, which apply the W3C standard mapping to the DS4 over
USB and over Bluetooth. The Gamepad API does not report the connection type, so
each test below is run **twice**: once over USB and once over Bluetooth.
Record the mode, the operating system and the browser in each run.

Mapping (code in `src/gamepad.ts`):

| Input (DS4) | Standard index | Action |
|---|---|---|
| Left stick | axes 0 and 1 | move (speed proportional to the tilt) |
| Right stick | axes 2 and 3 | look (yaw and pitch, pitch limited) |
| R2 | button 7 (analogue) | rise |
| L2 | button 6 (analogue) | descend |
| Triangle | button 3 | start and stop the presentation tour |
| L1 | button 4 | previous stop (presentation mode) |
| R1 | button 5 | next stop (presentation mode) |

Radial dead zone of 0.18 on both sticks; triggers below 0.1 count
as released.

| ID | What | Procedure | Expected result | Possible failures |
|---|---|---|---|---|
| GP-1 | Detection | Connect the DS4 and press any button (the browser only exposes the controller after a button) | The *Presentation* panel opens and shows "controller connected" and "DualShock 4 (054c:05c4)" or "(054c:09cc)" | "controller without standard mapping": browser without support (e.g. Firefox on Windows); use Chrome/Edge |
| GP-2 | No controller | Open without a controller | "no controller"; keyboard and mouse work normally | n/a |
| GP-3 | Rest | Release everything for 10 s | The camera stays still (no drift) | Drift: increase `STICK_DEADZONE` |
| GP-4 | Move | Left stick in 8 directions, half travel and full travel | Moves in the expected direction; half travel ≈ half the speed | Inverted direction on the Y axis |
| GP-5 | Look | Right stick | Turns; pitch stops before the vertical | Too fast or too slow: adjust `GAMEPAD_LOOK_SPEED` |
| GP-6 | Rise and descend | R2 and L2 | Rises and descends along the world's vertical axis | n/a |
| GP-7 | Keyboard and controller together | With the DS4 connected and idle, fly with W/A/S/D | The keyboard moves the camera normally | Keyboard locked (this was the defect fixed in this stage) |
| GP-8 | Presentation mode | Save 3 views in the panel; Triangle; R1, R1, L1; Triangle | Enters, advances 2, goes back 1, leaves; in presentation mode the sticks do not move the camera | Skipped step: duplicated command |
| GP-9 | Held button | Hold R1 for 3 s | Advances **one** view only | Repeated advance |
| GP-10 | Disconnection | During flight, switch the controller off (USB: pull the cable; BT: hold PS for 10 s) | The camera stops; the panel shows "no controller"; no stuck movement | Movement continues |
| GP-11 | Reconnection | Reconnect and press a button | Works again without reloading the page | Requires reloading |
| GP-12 | Two controllers | Connect the DS4 over USB and over BT, or with DS4Windows active | Only one controller is in command; each press counts once | Doubled actions |
| GP-13 | Background tab | Switch tabs with the stick tilted and come back | The camera does not "jump" on return | Large jump |

Gamepad pass criterion: GP-1 to GP-11 pass over USB **and** over
Bluetooth in Chrome or in Edge. GP-12 and GP-13 are desirable.

**Run of 24 December 2026 (physical controller).** DualShock 4 ("Wireless
Controller") over Bluetooth, Windows 11 notebook (Ryzen 5 5500U), ENSy started
with `start.py`, page at `http://localhost:5173`. The author operated the
controller and reported that it works. This is the author's report: the
browser-side event log prepared for the run recorded no events (the pane in
which it ran had no focus while the controller was used and was then closed), so
no item from GP-1 to GP-13 has an instrumented result, and the individual items
were not recorded one by one. Not run: USB, and GP-12 (Windows also listed an
"XBOX Synthetic Gamepad Bus" device, which is the case GP-12 checks). The pass
criterion above is therefore not yet met.

---

## 7. Performance

The observed slowness came from React re-renders every frame (see
`AUDIT.md`). To measure:

```bash
npm run build
python app.py                       # http://127.0.0.1:3000
python docs/bench_frontend.py --repeat 3 --json bench.json
python docs/bench_frontend.py --repeat 1 --profile   # most expensive functions
```

The script measures FPS, busy time of the main thread (script, layout,
style recalculation) and `App` renders per second with the camera
moving. Compare only runs on the same machine and the same browser. In
headless Chromium without a GPU (SwiftShader), the absolute FPS does not represent a
machine with a graphics card; the script and layout times remain
comparable between versions.
