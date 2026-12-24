# Frame-rate measurements of the ENSy viewer

Engineering telemetry, not a scientific result (scope document, Sec. 8.4).
Produced by `docs/bench_frontend.py`: the page is opened in a browser driven by
Playwright, the camera is kept moving with the app's own `window.__focusCamera`
over eight fixed tokens (one call every 0.7 s), and over 15 s the script counts
`requestAnimationFrame` callbacks (FPS), records the time between consecutive
callbacks (frame time: median, 95th and 99th percentile, share of frames longer
than 33 ms) and reads the main-thread busy time from the Chrome DevTools
Protocol. Three runs per condition; the JSON files hold every run with the
WebGL renderer string and the browser version. Viewport 1600 × 900, headless
browser, served by `app.py` with the built frontend (`npm run build`).
`requestAnimationFrame` runs at most at the display rate (60 Hz on both
machines), so 60 FPS and a 16.7 ms median frame time are the ceiling. The first notebook
session below counted slightly more (62.7 to 64.8 FPS); the cause (the counting window or
the display timing in that session) was not determined, and later sessions stayed at or below 60.

| Machine | Renderer (ANGLE backend) | N = 438 (the earlier four-model dataset, Qwen, UMAP; old interface) | N = 3,000 (synthetic import, the import limit) |
|---|---|---|---|
| Notebook: AMD Ryzen 5 5500U, Radeon iGPU, Windows, Edge 159 | Radeon, Direct3D 11 | 62.7 to 64.8 FPS; frame time median 17.7 ms, p95 21.7 to 24.6 ms, p99 35.8 to 36.5 ms | 45.4 to 45.9 FPS; median 19.5 to 20.1 ms, p95 36.5 to 37.8 ms, p99 40.3 to 43.5 ms |
| Workstation: Intel Core i9-13900K, NVIDIA RTX 4070 Ti, WSL2, Chromium 130 | RTX 4070 Ti through Mesa D3D12 (`GALLIUM_DRIVER=d3d12`) | 52.2 to 54.7 FPS; median 16.7 ms, p95 33.3 ms, p99 33.4 to 48.7 ms | 35.7 to 36.5 FPS; median 16.7 ms, p95 50.0 ms, p99 126 to 150 ms |
| Workstation, software rendering | llvmpipe (CPU) | 25.4 to 26.1 FPS; median 33.3 ms, p95 83.3 ms | 11.7 to 12.1 FPS; median 83.3 ms, p95 133 to 150 ms |

Reading:

- With a GPU the viewer reaches the display rate at the paper's N on the
  native Windows path; at 3,000 points the main thread is busy almost the whole
  time (about 1 s of work per second on the notebook), so the limit there is
  JavaScript on the CPU, not the GPU.
- WSL adds a translation layer (ANGLE over EGL to Mesa's D3D12 driver to the
  Windows GPU), so the workstation's numbers understate what the RTX 4070 Ti
  does natively; they are reported as measured.
- **Variation between sessions on the WSL path.** A first session on the same
  workstation, about two hours earlier, gave 25.1 to 27.3 FPS at N = 438 and
  14.3 to 15.3 FPS at N = 3,000 on the RTX, and 9.5 to 10.3 FPS on llvmpipe,
  with the main thread about twice as busy (commit 5c4517b holds those files).
  Restarting the server and measuring at once, as in that session, gave
  53.3 to 53.9 FPS, so the server's start-up is not the cause; the cause was
  not identified (the workstation is shared, and load on the Windows host is
  not visible from WSL). The native notebook measurements did not vary between
  their two sessions (62.6 to 63.6 and 62.7 to 64.8 FPS at N = 438).

**Labels on and off (23 December 2026, workstation only).** The same protocol,
run with the word labels drawn (`--labels on`) and hidden (`--labels off`), in one
session, on the interface of commit a198b54 (before the editor-like layout) and
the four-model dataset (Qwen, UMAP). Files `fps_*_labels-{on,off}.json`.

| Renderer | N | Labels on | Labels off |
|---|---|---|---|
| RTX 4070 Ti (D3D12, WSL) | 438 | 26.3 to 29.4 FPS; median 33.3 ms | 33.0 to 35.0 FPS; median 33.3 ms |
| RTX 4070 Ti (D3D12, WSL) | 3,000 | 14.4 to 15.4 FPS; median 50.0 ms | 19.4 to 20.5 FPS; median 33.4 ms |
| llvmpipe (CPU) | 438 | 9.5 to 10.7 FPS; median 83 ms | 12.1 to 13.6 FPS; median 66.7 ms (repeated run) |
| llvmpipe (CPU) | 3,000 | 4.2 to 5.2 FPS; median 167 to 233 ms | 4.8 to 5.0 FPS; median 167 to 200 ms |

Drawing the labels costs about a quarter of the frame rate with the GPU; this
session was again one of the slower WSL sessions (compare the table above), so
only the on/off contrast within the session is read. The llvmpipe run with
labels off at N = 438 was repeated alone, because its first run overlapped
another job on the machine. The notebook runs of that afternoon were discarded:
the laptop was on battery (12 %) and the browser held every frame at 35.5 ms.

**Notebook on mains power (23 December 2026, evening).** Ryzen 5 5500U with its
Radeon iGPU, Edge 159 (ANGLE, Direct3D 11), on the editor-like workbench (canvas
854 x 596 px, smaller than the 940 x 900 px canvas of the workstation runs above)
and the six-model dataset (N = 432, Qwen, UMAP). Files
`fps_radeon-5500u_edge_n{432,3000}_labels-{on,off}.json`.

| N | Labels on | Labels off |
|---|---|---|
| 432 | 57.8 to 58.8 FPS; median 16.7 ms, p95 16.8 ms | 59.1 to 59.2 FPS; median 16.7 ms, p95 16.8 ms |
| 3,000 | 44.8 to 46.2 FPS; median 16.7 ms, p95 33.4 ms | 52.9 to 53.9 FPS; median 16.7 ms, p95 33.3 ms |

At N = 432 the viewer holds the 60 Hz display rate with or without labels; at
N = 3,000 drawing the labels costs about 8 FPS. The canvas and dataset differ from
the workstation runs, so the two tables are not compared with each other.

**Workstation on the same workbench (23 December 2026, evening).** Same
interface, dataset and canvas (854 x 596 px) as the notebook runs above, Chromium
130 under WSL2. Files `fps_{rtx-4070ti-wsl-d3d12,llvmpipe-i9-13900k}_chromium_n432_labels-{on,off}.json`
and `..._n3000-wb_labels-{on,off}.json` (`-wb`: workbench, to keep the earlier
N = 3,000 files of the old interface).

| Renderer | N | Labels on | Labels off |
|---|---|---|---|
| RTX 4070 Ti (D3D12, WSL) | 432 | 21.1 to 22.3 FPS; median 33.4 ms | 30.4 to 31.8 FPS; median 33.3 ms |
| RTX 4070 Ti (D3D12, WSL) | 3,000 | 13.1 to 14.2 FPS; median 50.0 to 66.6 ms | 18.3 to 19.1 FPS; median 33.4 to 49.9 ms |
| llvmpipe (CPU) | 432 | 4.4 to 5.0 FPS; median 183 to 217 ms | 6.4 to 7.0 FPS; median 150 ms |
| llvmpipe (CPU) | 3,000 | 4.8 to 5.1 FPS; median 183 ms | 4.3 to 5.4 FPS; median 167 to 217 ms |

This was again one of the slow WSL sessions (compare the first table), so the
workstation numbers say little about the viewer and much about the WSL path on a
shared machine; the native notebook is the reference for the paper. Within the
session, hiding the labels gains about a third of the frame rate with the GPU.

Reproduce:

    npm run build && python app.py           # http://127.0.0.1:3000
    python docs/bench_frontend.py --repeat 3 --seconds 15 --json out.json
    python docs/bench_frontend.py --repeat 3 --seconds 15 --import-n 3000 --json out3000.json
    python docs/bench_frontend.py --repeat 3 --seconds 15 --labels off --json off.json
    # Windows with an installed Edge: add --channel msedge
    # WSL with a Windows GPU: GALLIUM_DRIVER=d3d12 python docs/bench_frontend.py ...
