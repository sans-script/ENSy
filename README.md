# ENSy: Embedding Navigation System

**The instrument of the thesis *Geometric Analysis of Embedding Spaces Through Dimensionality Reduction*: it measures how dimensionality reduction preserves or distorts the input-embedding geometry of language models**

Undergraduate thesis (TCC), B.Sc. in Science and Technology, Computer Engineering track, Federal University of Maranhão (UFMA), 2026.
Author: Alexandre da Silva Santos. Research line: *Representação Geométrica do Conhecimento* (geometric representation of knowledge).

![ENSy workspace](docs/screenshots/fig01_workspace.png)

The thesis is written as a scientific article, *Geometric Analysis of Embedding Spaces Through Dimensionality Reduction*: [`docs/DOCS.pdf`](docs/DOCS.pdf) (source [`docs/DOCS.tex`](docs/DOCS.tex)). Its object of study is the geometry of the embedding spaces and what projections preserve of it; ENSy is the instrument that produces the evidence. This README is the technical documentation of the software. ENSy was called *Semantic Manifold Vector Visualizer* in the scope document; it is the same platform.

---

## Contents

1. [Problem](#1-problem)
2. [Objectives](#2-objectives)
3. [Scope and delimitations](#3-scope-and-delimitations)
4. [What ENSy does](#4-what-ensy-does)
5. [Architecture](#5-architecture)
6. [Data flow](#6-data-flow)
7. [Dimensionality reduction algorithms](#7-dimensionality-reduction-algorithms)
8. [Quality measures](#8-quality-measures)
9. [Visualisation and interaction](#9-visualisation-and-interaction)
10. [Gamepad (DualShock 4)](#10-gamepad-dualshock-4)
11. [Installation and running](#11-installation-and-running)
12. [Reproducing the results](#12-reproducing-the-results)
13. [Repository layout](#13-repository-layout)
14. [Validation and tests](#14-validation-and-tests)
15. [Known limitations](#15-known-limitations)
16. [License](#16-license)
17. [References](#17-references)

---

<p align="center">
  <img src="docs/figures/projections_qwen.gif" alt="The 432 tokens of Qwen 2.5 moving from PCA to t-SNE (perplexity 5 and 30), UMAP and Isomap" width="100%" />
</p>
<p align="center"><em>The same 432 Qwen 2.5 input embeddings under each projection. Every token moves from its place in one layout to its place in the next; colours are the reference partition. The camera orbits a 3D layout; layouts are rotated or reflected onto PCA by orthogonal Procrustes, so the triad's axes are the model's first three principal components. The numbers are computed in 3D on the layout shown and equal the paper's tables at <i>K</i> = 10 (<code>docs/make_projection_gif.py</code> checks them against <code>results/</code>; the layouts come from the <em>ENSy Figure layouts</em> workflow); ↑ higher is better, ↓ lower is better.</em></p>

## 1. Problem

The embedding spaces of language models have hundreds or thousands of dimensions, so they are usually inspected through two- or three-dimensional projections. No projection can keep every neighbourhood: points far apart can be drawn together (**intrusions**, false neighbours) and true neighbours can be pulled apart (**extrusions**, missing neighbours). Without measuring this, a reader cannot tell which clusters in a picture belong to the model and which were created by the projection.

ENSy projects the **static input-embedding matrices** of six language models with **PCA, t-SNE, UMAP and Isomap**, measures how faithful each projection is, and shows the distortions token by token in a navigable 3D viewer. ENSy is the instrument that produces the thesis evidence; it is not itself the object of study.

**Research question** (research proposal): how do PCA, t-SNE, UMAP and Isomap reveal or distort the geometric structure of the semantic space of language models?

**Hypothesis** (research proposal, translated; the proposal exists in two unreviewed working drafts by the author, both with a Section 1.4 "Hipótese"; this is the one tested, the draft held in the project's NotebookLM notebook, written after the exploratory sample had been measured): neighbourhood-preserving methods are expected to show higher trustworthiness and continuity, while linear methods preserve global properties better; different dimensionality reduction techniques preserve different aspects of the semantic structure of the embeddings, and no technique is universally superior. It is tested as three claims, C1 to C3, whose criteria were frozen in [`docs/PROTOCOL.md`](docs/PROTOCOL.md) before an independent confirmatory sample was built (432 nouns and verbs from the Brown corpus, disjoint from the first sample). The other draft states two specific predictions instead, that t-SNE and UMAP reveal more consistent semantic groupings than PCA (E1) and that UMAP balances the global structure better than t-SNE (E2); the protocol fixed no criteria for them, so they are reported as exploratory on both samples (see the addendum of [`docs/PROTOCOL.md`](docs/PROTOCOL.md)).

**Confirmatory result** ([`docs/confirmatory.py`](docs/confirmatory.py), reported as it came out):

| Claim | Exploratory sample (PTB) | Confirmatory sample (Brown) |
|---|---|---|
| C1: t-SNE and UMAP above PCA in trustworthiness and continuity at $K = 10$ (lowest of five seeds) | 34 of 36 cells, partly supported | 28 of 36, partly supported (all exceptions t-SNE) |
| C2: PCA above them in the order of all distances ($\rho_D$) and in $R_{NX}(\lfloor N/4 \rfloor)$ (highest of five seeds) | 22 of 36, partly supported | 30 of 36, partly supported (GPT-2 fails $\rho_D$ on both) |
| C3: no configuration best on all five measures | 6 of 6 models, supported | 6 of 6, supported (weak: UMAP leads on trustworthiness and continuity, t-SNE on the area under $R_{NX}$, in every model) |

With the sampling of the words included (paired re-projections of 80% subsamples, `docs/update_results.py` table *contrasts*), 21 of the 36 C1 cells and 18 of the 36 C2 cells of the confirmatory sample are resolved in the claimed direction, so the label of C2 sits at the threshold. The hypothesis was written after the exploratory sample had been measured; what makes the test confirmatory is that its criteria were frozen before the held-out sample was built. C2 compares PCA with t-SNE and UMAP only; Isomap keeps the order of all distances best in 4 (exploratory) and 3 (confirmatory) of the six models.

**Exploratory findings** (paper, Sections VI and VII; first sample unless stated; Section VI-K of the paper checks each on the confirmatory sample):

1. The most faithful technique depends on the neighbourhood size $K$: t-SNE keeps the nearest few neighbours, UMAP neighbourhoods from about 10 words, Isomap or PCA the large-scale arrangement on the first sample (PCA in five models and UMAP in GPT-2 on the confirmatory one). A ranking at one $K$ is a statement about that scale.
2. t-SNE at perplexity 30 is extrusive ($B_{NX}(10) < 0$) in every model, seed and preprocessing variant in 3D (in four of six models over the seeds in 2D, five on the confirmatory sample); once the sampling of the words is included, its 95% interval excludes zero in only two models on the first sample but in all six on the confirmatory one. At perplexity 5 its behaviour is small and its sign is not stable: not robust in Gemma and SmolLM2 on the first sample, in GPT-2 and SmolLM2 on the second, and extrusive in 2D in two models of the second.
3. Nouns, verbs and function words are already coherent among nearest neighbours in the original spaces (80% to 85% of the 10 nearest neighbours share the category, chance 33%), beyond what inflection and frequency explain. Projections increase the global separation; only UMAP raises the local purity in every model, and the Silhouette exaggerates the change.
4. Gemma 2B and BLOOM 560M, the two spaces with the strongest common direction (mean cosine 0.767 and 0.319), keep the fewest neighbours under every nonlinear configuration on both samples (between models the conservative rule states 7 of 75 differences on the first sample and 16 on the second, nearly all placing one of these two below another model); removing the mean vector lifts Gemma to second but not BLOOM. OLMo 1B, with the second strongest hubs, is among the best projected, so the association is partial and descriptive.

## 2. Objectives

**General.** Analyse, quantitatively and qualitatively, how the main projection techniques shape the geometric interpretation of the semantic spaces of modern language models.

| | Specific objective (research proposal) | Where it is met |
|---|---|---|
| **O1** | Build a visual-analytics platform for inspecting and diagnosing embeddings | the whole repository; Sections 4, 9 |
| **O2** | Compare PCA, t-SNE, UMAP and Isomap with trustworthiness and continuity | `ensy/coranking.py`; Section 8.1 |
| **O3** | Evaluate how well each projection preserves the semantic groups | `ensy/quality.py` ($k$-NN purity and rank separation in both spaces; Davies-Bouldin), `ensy/experiment.py` (Silhouette); Section 8.2 |
| **O4** | Show where a projection is reliable, by diagnosing false and missing neighbours | neighbourhood probing and behaviour map; Section 9 |

Supporting requirements derived from the scope's measurement table and methodology:

| | Requirement | Where |
|---|---|---|
| R1 | One established measure per concept: neighbourhood, cluster separation, local density, global structure | Section 8 |
| R2 | Isomap: disconnected components of the neighbourhood graph are filtered out | `ensy/projection.py` |
| R3 | Reproducible protocol: frozen dataset with hash, pinned models and libraries, fixed parameters and seeds | Sections 6, 12 |

The full traceability matrix (objective → requirement → feature → algorithm → code → state → test) is in [`docs/AUDIT.md`](docs/AUDIT.md).

## 3. Scope and delimitations

- **Static input embeddings only.** The token-to-vector lookup before any attention layer (`get_input_embeddings().weight`; for BLOOM, the table before its embedding LayerNorm). Contextual hidden states would require choosing layer, context and pooling; they are future work.
- **Six causal Transformers from six organisations, compared descriptively.** Every model is pre-trained from scratch by next-token prediction, is a base checkpoint (no instruction tuning, no distillation) and has its input matrix tied to the output layer. The models differ in lab, corpus, tokenizer, size and training recipe at once, so the study observes whether distortion patterns hold or vary across families; it does not attribute causes. Encoders, state-space models, untied, distilled and instruction-tuned checkpoints are out of scope.
- **Two frozen lexical samples**, not the full vocabulary: $N = 432$ English word types from the Penn Treebank (exploratory) and $N = 432$ nouns and verbs from the Brown corpus, disjoint from the first (confirmatory) (Section 6).
- **A local laboratory tool**: a browser client and a local FastAPI server on one machine, not a hosted multi-user service.
- **Future work only:** the scope's discussion of quantum (complex Hilbert) representations is a short future-work subsection of the paper, with no implementation.

## 4. What ENSy does

| Feature | Description |
|---|---|
| Embedding extraction | Reads only the needed rows of each model's input-embedding matrix from the checkpoint's safetensors file (HTTP range requests); bit-identical to the full matrix |
| Lexical samples | Penn Treebank sample → 432 single-token word types balanced across nouns, verbs and function words (exploratory); Brown corpus → 216 nouns and 216 verbs disjoint from it (confirmatory); each frozen with a SHA-256 hash |
| Projections | PCA, PCA without centring (ablation), t-SNE at perplexity 5 and 30, UMAP, Isomap, all to 3D |
| Quality measures | Co-ranking curves (trustworthiness, continuity, $Q_{NX}$, $B_{NX}$, $B_{TC}$, LCMC, $R_{NX}$) for $K = 1, \dots, 50$, and $Q_{NX}$, $R_{NX}$, $B_{NX}$ for every $K$ up to $N - 2$; Silhouette and Davies-Bouldin; scale-normalised stress and distance correlation; density preservation |
| 3D viewer | WebGL point cloud, flight camera, camera presets, perspective/parallel/two-point cameras, octant filter, minimap |
| Diagnosis layers | Reference partition colours; behaviour map (per-token $B_{NX,i}$); neighbourhood probing (true, false, missing neighbours of the aimed token) |
| Inspector | Coordinates, category, $B_{NX,i}$, neighbour lists with cosine similarity, CSV export |
| Interoperability | Export to and import from the TensorFlow Embedding Projector, with exact layouts as bookmarks |
| Presentation | Automatic looping tour of saved views or of words spread over the cloud; keyboard, mouse or gamepad as remote |
| Figures | Export of the view with an editable title, caption and legend: PNG, JPEG, WebP, PDF, animated GIF |
| Deep links | URL parameters reopen a model, algorithm, $K$, token or exact camera pose |

The frontend never shows placeholder data: if the server is unreachable or a projection fails, it says so.

## 5. Architecture

```
Browser (React 19 + TypeScript + Three.js)            Local server (FastAPI + Uvicorn, port 3000)
───────────────────────────────────────────           ─────────────────────────────────────────────
App.tsx            state, URL deep links,     HTTP     app.py         API, caches, warm-up
                   settings persistence      ◀──────▶ ensy/dataset    Penn Treebank → frozen dataset
SpaceVisualizer    WebGL scene, camera,       JSON     ensy/models    tokenizers, row extraction, L2
                   colour layers, labels               ensy/projection PCA · t-SNE · UMAP · Isomap
SidebarLeft/Right  controls, inspector                 ensy/coranking  co-ranking matrix and metrics
MetricsPanel       curves and measures                 ensy/quality    DB, stress, distance corr., density
PresentationRemote gamepad walkthrough                 ensy/projector  TF Projector import/export
src/gamepad.ts     gamepad mapping                     ensy/experiment batch runs → results/*.json
```

- **Frontend:** React 19, TypeScript, Vite 6, Three.js, Tailwind CSS 4, an own line-icon set (`src/components/icons.tsx`), MathJax 3 (formulas).
- **Backend:** Python 3.12, FastAPI, Uvicorn, NumPy, SciPy, scikit-learn, umap-learn, Transformers (tokenizers), huggingface_hub, safetensors, NLTK.
- **Tests:** Pytest; Playwright (frontend benchmark). **Paper:** LaTeX (IEEEtran), built with Tectonic.

The server keeps the extracted rows on disk (`.cache/embeddings/`) and every computed projection in memory. At start-up a background thread loads the embeddings and computes the default projection. Each projection response carries every $K$ from 1 to 50, so the $K$ slider never waits for the server.

### API

| Endpoint | Description |
|---|---|
| `GET /api/health` | dataset path, $N$, frozen flag, load error |
| `GET /api/models` | models, gating, whether the dataset covers them |
| `GET /api/dataset` · `POST /api/dataset` | dataset metadata · rebuild (refuses to overwrite a frozen one without `force`) |
| `GET /api/projection/{model}/{algorithm}` | 3D coordinates, co-ranking curves ($K = 1, \dots, 50$), $B_{NX,i}(K)$, 50 neighbours per token in both spaces, Silhouette, scope measures (`meta.quality`); `?silhouette_2d=true` adds the 2D Silhouette |
| `GET /api/compare` | curves and measures of every configuration of the main matrix |
| `GET /api/export/projector?model=…` | zip for the TF Embedding Projector |
| `POST /api/import/projector` · `GET /api/external` | import Projector files as a non-frozen dataset · list imports |

`model` ∈ `gpt2`, `qwen`, `gemma`, `olmo`, `smollm2`, `bloom` (or an imported `ext-…`); `algorithm` ∈ `pca`, `pca_nc`, `tsne`, `tsne_p30`, `umap`, `isomap` (or a bookmark `bm0`, `bm1`, … of an import).

## 6. Data flow

1. **Dataset** (`ensy/dataset.py`, run once and frozen). NLTK's Penn Treebank sample (100,676 tokens) → lower-cased alphabetic types, proper nouns removed → tags mapped to a *reference linguistic partition* (`content_noun`, `content_verb`, `function_word`; auxiliaries of *be/have/do* count as function words) → two fixed artefact rules (clitic stems, name-internal forms) → majority category per form, ties excluded → kept only if the form is **exactly one valid token in all six tokenizers** → balanced to the smallest category, most frequent first. Result: `data/dataset.json`, $N = 432$ (144 per category), with rules, model revisions and SHA-256 hash (the exploratory sample). The confirmatory sample (`data/dataset_brown.json`) follows the same steps on the tagged Brown corpus, after leaving out every word of the exploratory sample, keeping nouns and verbs only and the 216 most frequent of each ($N = 432$); see [`docs/PROTOCOL.md`](docs/PROTOCOL.md).
2. **Extraction** (`ensy/models.py`). Word-initial surface form (`" " + word`; every tokenizer marks a word-initial token by its leading space) → token id → that row of the input-embedding matrix, fetched with HTTP range requests → `float32` → **L2 normalisation**. On the unit sphere, Euclidean distance is a monotone function of cosine distance, so both give the same neighbour ranks.
3. **Projection** (`ensy/projection.py`) to 3D with the frozen parameters of Section 7.
4. **Evaluation**: ranks in the original space with the cosine distance, in the projection with the Euclidean distance → co-ranking matrix → curves and per-token values (`ensy/coranking.py`); the remaining scope measures (`ensy/quality.py`).
5. **Rendering**: one similarity transform (median centre, one isotropic scale), so the cloud on screen keeps every ratio of distances of the projection.

| Model | Hugging Face id | Organisation | d | Tokenizer: vocabulary / matrix rows |
|---|---|---|---|---|
| GPT-2 (124M) | `openai-community/gpt2` | OpenAI | 768 | byte-level BPE, 50,257 |
| Qwen 2.5 0.5B (base) | `Qwen/Qwen2.5-0.5B` | Alibaba | 896 | byte-level BPE, 151,665 / 151,936 |
| Gemma 2B (v1, gated) | `google/gemma-2b` | Google | 2,048 | SentencePiece, 256,000 |
| OLMo 1B | `allenai/OLMo-1B-hf` | AI2 | 2,048 | GPT-NeoX-derived BPE, 50,280 / 50,304 |
| SmolLM2 360M | `HuggingFaceTB/SmolLM2-360M` | Hugging Face | 960 | byte-level BPE, 49,152 |
| BLOOM 560M | `bigscience/bloom-560m` | BigScience | 1,024 | byte-level BPE (multilingual), 250,680 / 250,880 |

All six tie the input matrix to the output layer (`tests/test_models.py::test_input_matrix_is_tied`). GPT-2, OLMo and SmolLM2 have similar tokenizers (about 37k shared tokens, Jaccard about 0.58, `scripts/vocab_overlap.py`); the studied words are one token in every model, so their segmentation is identical everywhere.

## 7. Dimensionality reduction algorithms

All algorithms receive the $L_2$-normalised $N \times d$ matrix and return $N \times 3$ coordinates. Every parameter is written out in `ensy/projection.py` (`PARAMS`), including library defaults, so results do not depend on an installed version's defaults. Parameters were fixed before the results were collected.

| Algorithm | Idea | Parameters | What it preserves / known limits |
|---|---|---|---|
| **PCA** (Pearson, 1901; Hotelling, 1933) | Linear projection onto the 3 directions of maximum variance: SVD of the centred data, $X_c = U \Sigma V^\top$, $Y = X_c V_{:,1:3}$ | centred; full SVD; sign of each component fixed so its largest loading is positive | Global linear structure; 3 components keep only a small share of the variance here (Table IX of the paper), so local neighbourhoods suffer |
| **PCA-NC** | As PCA, without centring | ablation only, never in the main matrix | Shows the effect of the mean vector of anisotropic embedding spaces |
| **t-SNE** (van der Maaten & Hinton, 2008) | Matches neighbour probabilities: Gaussian kernel in the original space, Student-t in the projection, minimising $\mathrm{KL}(P \,\Vert\, Q)$ | perplexity **5** and **30**; cosine; PCA init; learning rate "auto"; 1000 iterations; early exaggeration 12; Barnes-Hut, $\theta = 0.5$; seed 42 | Local neighbourhoods; global distances and cluster sizes are not meaningful; the sign of $B_{NX}$ depends on perplexity, so both are reported |
| **UMAP** (McInnes et al., 2018) | Fuzzy $k$-NN graph in the original space, layout optimised by cross-entropy | 15 neighbours; min. distance 0.1; cosine; seed 42; curve parameters $a$, $b$ written out | Local structure with more global arrangement than t-SNE |
| **Isomap** (Tenenbaum et al., 2000) | Geodesic distances as shortest paths in a $k$-NN graph, embedded by classical MDS | 15 neighbours; cosine; exact (dense) eigendecomposition | Points outside the graph's giant component have no finite geodesic distance and are **removed** (the authors' note 19), never bridged; removed words are reported |

**Reproducibility across machines.** With a fixed seed, t-SNE and UMAP still depend on the processor's numerical kernels and on the number of threads. ENSy pins both (`ensy/__init__.py`, `ensy/projection.py`): OpenBLAS and OpenMP run single-threaded inside the projections, OpenBLAS with its Haswell kernels, NumPy's AVX-512 loops are disabled, numba compiles for a fixed x86-64 target, UMAP's curve parameters are given explicitly, and Isomap uses the deterministic dense eigensolver. The 66 saved layouts of the six-model set (main matrix and ablation of the exploratory sample, main matrix of the confirmatory one) are bit-identical on an Intel Core i9-13900K without AVX-512, where the committed results were computed, and on the CI runners (Intel Xeon Platinum 8573C with AVX-512, Intel Xeon 6975P-C) (`scripts/layout_fingerprint.py`; the CI checks every layout bit for bit against the committed ones). This holds on Linux only. On Windows (Ryzen 5 5500U, same package versions, pins active), Isomap is identical and PCA differs by at most $2.1 \times 10^{-15}$, but t-SNE and UMAP, started from these slightly different inputs, converge to different layouts: for Qwen 2.5 at $K = 10$, $M_T(K)$ differs by up to 0.0013 and $B_{NX}$ by up to 0.009 (UMAP: +0.014 on Windows, +0.023 on Linux). The PCA difference starts in the singular value decomposition (the input, mean and centred matrix are bit-identical): on the same Ryzen processor, NumPy's Linux build under WSL reproduces the Linux singular values exactly and its Windows build does not, although both bundle OpenBLAS 0.3.27 with the Haswell kernels, so it lies in the two builds of that library, not in the processor (`scripts/pca_stages.py`). The published numbers come from Linux; the app run on Windows shows its own, slightly different values. The seed analysis (robustness) gives the scale of variation that a single layout carries.

![Quality and behaviour curves over all neighbourhood sizes](docs/figures/curves_rnx_bnx.png)

*Exploratory sample. $R_{NX}(K)$ (rows 1 and 3) and $B_{NX}(K)$ (rows 2 and 4) for $K = 1, \dots, N - 2$ (log scale), three models per pair of rows; bands: range over five seeds for t-SNE and UMAP; horizontal grey band: $\pm 2$ SD of $B_{NX}(10)$ over i.i.d. random layouts. Near $K = N - 2$ every curve falls towards zero because $R_{NX}$ then measures whether each word's farthest words agree in both spaces, not neighbourhoods; no comparison is made at a single $K$ above $\lfloor N/4 \rfloor = 108$, and the area under $R_{NX}$ (used in C3) gives 10% of its weight to $K > N/2$ (paper, Section VI-D; `scripts/r_nx_tail.py`).*

![The five projections of Gemma 2B](docs/figures/projections_gemma.png)

*Exploratory sample. Gemma 2B under the five projection configurations, orthographic view of each 3D layout, every point in the panel; the card gives the values at $K = 10$. The picture alone does not show how faithful a layout is: read the numbers. The same figure for every model: [GPT-2](docs/figures/projections_gpt2.png), [Qwen](docs/figures/projections_qwen.png), [OLMo](docs/figures/projections_olmo.png), [SmolLM2](docs/figures/projections_smollm2.png), [BLOOM](docs/figures/projections_bloom.png).*

![UMAP across the six models](docs/figures/umap_models.png)

*Exploratory sample. The same algorithm (UMAP, same parameters) on the six models; colours are the reference partition.*

## 8. Quality measures

Each concept of the research proposal's measurement table has its measure. $K$ is the neighbourhood size; the main tables use $K \in \{5, 10, 15, 20\}$, with $K = 10$ as the reference value (Venna & Kaski, 2006), and $Q_{NX}$, $R_{NX}$ and $B_{NX}$ are also computed for every $K$ from 1 to $N - 2$. Every measure is also computed on random layouts (i.i.d. Gaussian points and random linear projections) as a reference.

### 8.1 Neighbourhood: co-ranking framework (`ensy/coranking.py`)

$\rho_{ij}$ is the rank of $j$ among the neighbours of $i$ in the original space and $r_{ij}$ its rank in the projection (self = 0, ties broken by index). The co-ranking matrix $Q$ (Lee & Verleysen, 2009) has entries $q_{kl} = \lvert\{(i, j) : \rho_{ij} = k,\ r_{ij} = l\}\rvert$ for $k, l = 1, \dots, N-1$.

| Measure | Definition | Reading |
|---|---|---|
| Trustworthiness $M_T(K)$ (Venna & Kaski, 2001) | $1 - \dfrac{2}{G_K} \displaystyle\sum_{k > K,\ l \le K} (k - K)\, q_{kl}$ | penalises false neighbours (hard intrusions) |
| Continuity $M_C(K)$ | $1 - \dfrac{2}{G_K} \displaystyle\sum_{k \le K,\ l > K} (l - K)\, q_{kl}$ | penalises missing neighbours (hard extrusions) |
| $Q_{NX}(K)$ | $\dfrac{1}{KN} \displaystyle\sum_{k \le K,\ l \le K} q_{kl}$ | average fraction of shared $K$-neighbours |
| $B_{NX}(K)$ | $U_X(K) - U_N(K)$, with $U_X = \dfrac{1}{KN}\displaystyle\sum_{k < l \le K} q_{kl}$ and $U_N = \dfrac{1}{KN}\displaystyle\sum_{l < k \le K} q_{kl}$ (Lee & Verleysen, 2009, Eqs. 22 and 23) | $> 0$ intrusive, $< 0$ extrusive, $\approx 0$ balanced |
| $B_{TC}(K)$ | $M_C(K) - M_T(K)$ (Eq. 27) | second behaviour indicator, weighting hard events |
| $B_{NX,i}(K)$ | the same masks applied to the counts of one point | per-token contribution; $\frac{1}{N}\sum_i B_{NX,i} = B_{NX}$ exactly |
| $R_{NX}(K)$ | $\dfrac{(N-1)\,Q_{NX}(K) - K}{N - 1 - K}$, $1 \le K \le N-2$ (Lee et al., 2013, Eq. 44) | 0 for a random layout, 1 for a perfect one |
| $\mathrm{AUC}_{\ln K}$ | $\dfrac{\sum_{K=1}^{N-2} R_{NX}(K)/K}{\sum_{K=1}^{N-2} 1/K}$ (Lee, Peluffo-Ordóñez & Verleysen, ESANN 2014) | quality at every scale; the area weights small $K$ most |
| LCMC | $Q_{NX}(K) - \dfrac{K}{N-1}$ (Chen & Buja, 2009) | served by the API |

with $G_K = NK(2N - 3K - 1)$ for $K < N/2$ and $G_K = N(N-K)(N-K-1)$ otherwise.

### 8.2 Cluster separation (reference partition)

| Measure | Definition | Reading |
|---|---|---|
| 10-NN purity $h_{10}$ (neighbourhood hit, Espadoto et al., 2021) | $\dfrac{1}{10N}\displaystyle\sum_i \lvert\{ j \in \mathcal{N}_{10}(i) : c_j = c_i \}\rvert$ | local coherence; chance $1/3$; computed the same way in both spaces |
| Rank separation $A_{\mathrm{sep}}$ | $P(d_{ij} < d_{kl})$ for a random within-category pair $(i,j)$ and a random between-category pair $(k,l)$ (area under the ROC curve of the pairwise distances) | global separation; 0.5 = chance; scale-free, so comparable between spaces |
| Silhouette $s$ (Rousseeuw, 1987) | $\dfrac{1}{N}\displaystyle\sum_i \dfrac{b(i) - a(i)}{\max\{a(i), b(i)\}}$ | in the projection only: its value depends on the spread of the distances, which differs by an order of magnitude between $\mathbb{R}^d$ and 3-D |
| Davies-Bouldin $DB$ (Davies & Bouldin, 1979) | $\dfrac{1}{C}\displaystyle\sum_{i} \max_{j \ne i} \dfrac{S_i + S_j}{M_{ij}}$ | lower = better separated; in the projection |

All measure separation, not its cause. Two lexical controls check that cause: $h_{10}$ recomputed with inflections of the same lemma removed from the candidate neighbours (WordNet lemmatizer), and $h_{10}$ counted only over neighbours from a different frequency tercile (PTB counts and the external `wordfreq` Zipf frequency).

### 8.3 Global structure (`ensy/quality.py`)

| Measure | Definition | Reading |
|---|---|---|
| Scale-normalised stress SNS (Smelser, Miller & Kobourov, 2024) | $\min_{\alpha > 0} \sqrt{\dfrac{\sum_{i<j} (d_{ij} - \alpha\,\delta_{ij})^2}{\sum_{i<j} d_{ij}^2}}$, minimised at $\alpha^\ast = \dfrac{\sum d_{ij}\delta_{ij}}{\sum \delta_{ij}^2}$ | 0 = scaled isometry. On these data it does not discriminate: the original distances are concentrated, its optimum is $\sqrt{1 - c^2}$ ($c$ the cosine between the two distance vectors), and random layouts reach the same values |
| Distance correlations $r_D$, $\rho_D$ | Pearson and Spearman correlation of all $N(N-1)/2$ original and projected distances ($\rho_D$ is ZADU's `srho`, Jeon et al., 2023) | 1 = proportions ($r_D$) or order ($\rho_D$) of all distances kept |

$d_{ij}$ is the Euclidean distance between $L_2$-normalised vectors (monotone in cosine) and $\delta_{ij}$ the projected distance. Both are dominated by large distances: they describe the arrangement of the whole cloud.

### 8.4 Local density (`ensy/quality.py`)

Local radius $R_K(i) = \frac{1}{K}\sum_{j \in \mathcal{N}_K(i)} d_{ij}^2$, the mean squared distance from $i$ to its $K$ nearest neighbours, in each space. Density preservation is the Spearman ($\rho_{\mathrm{dens}}$) and Pearson ($r_{\mathrm{dens}}$) correlation of $\log R_K$ in the original space and in the projection; the Spearman value is read first, because a single point ejected far from the cloud dominates the Pearson one (Narayan, Berger & Cho, 2021, the densMAP evaluation). ENSy uses uniform weights on the $K$ nearest neighbours instead of the paper's t-SNE/UMAP kernel weights, so the same number is comparable across all algorithms. 1 = relative densities kept.

## 9. Visualisation and interaction

**Colour layers** (precedence: probing > behaviour map > reference partition; they never mix on one token):

| Layer | Colours |
|---|---|
| Reference partition (default) | indigo = noun · ochre = verb · magenta = function word |
| Behaviour map: $B_{NX,i}(K)$ | seven fixed steps (nearest 0.1, capped at $\pm 0.3$) on a colour-blind-safe diverging scale: blue = extrusive · grey = neutral · red = intrusive; larger dots for larger $\lvert B_{NX,i} \rvert$. The scale is fixed, never normalised per frame |
| Neighbourhood probing (aimed token) | green = true neighbours $\mathcal{N}_K \cap n_K$ · red = false $n_K \setminus \mathcal{N}_K$ · translucent blue = missing $\mathcal{N}_K \setminus n_K$ |

**Navigation and inspection**

- Flight camera: click the viewport for pointer lock, then W/A/S/D, R/F, mouse; or the gamepad (Section 10), which needs no pointer lock.
- **Orbit** (`O`): drag to turn the projection about the origin, like a 3-D model in a viewer; the wheel moves toward or away from the origin. A click still pins a word; `O` again returns to flight.
- **Presentation** (`P` shows the panel): an automatic, looping tour. The camera flies to each stop and frames the word's $K$-neighbourhood, waits a few seconds (4, 6, 10 or 15) and moves on. The stops are the saved views (aim at a word, *+ Save current view*), or, with fewer than two, eight words spread over the cloud (farthest-point sampling of the 3-D layout). Start and stop with the button or Triangle/Y, step with ←/→ or L1/R1, pause with Space, leave with `Esc`. The gamepad is an optional remote, not required.
- **Export figure** (activity bar): the view as it is (scene, words and axis labels, without the HUD) with an editable title, caption and legend (title, entry names, which entries, position), as PNG, JPEG or WebP at 1×–3×, PDF, or an animated GIF of one full turn about the vertical axis.
- **Maximise** (top right, or double-click a tab): the projection takes the whole window; the same button or `Esc` restores the panels.
- Camera presets Front, Top, Side, Isometric with smooth transitions; perspective, parallel and two-point cameras; adaptive grid, minimap, depth fog; octant filter (all, positive, negative).
- **Reticle selection**: the token nearest the screen centre (within 25 px) is inspected in the right sidebar.
- **$K$ slider** 1–50, snapping to 5, 10, 15, 20; layers, probe and panel follow while dragging.
- Labels follow the TF Embedding Projector strategy: every token is a dot; words are placed nearest first wherever they do not overlap, each with a white halo. Click a word to pin it.
- Settings and the last camera pose persist in `localStorage`.
- **Deep links**: `?model=`, `?algorithm=`, `?k=`, `?focus=<word or id>` with `&zoom=` and `&animate=false`, or an exact pose with all six of `camX camY camZ camRX camRY camRZ` (takes priority over `focus`). The address bar is kept in sync once the camera stops.

| Key | Action |
|---|---|
| Click viewport | engage pointer lock (flight) |
| `W` / `S` | forward / backward along the aim |
| `A` / `D` | strafe left / right |
| `R` / `F` | up / down |
| Mouse | look (pitch clamped) |
| Wheel | zoom |
| `O` | orbit mode on or off |
| `P` | show or hide the presentation panel |
| `←` / `→`, Space | previous / next stop, pause (while presenting) |
| `H` | toggle the navigation HUD |
| `Shift`+`P` | print point-cloud diagnostics to the console |
| `Esc` | release pointer lock; stop presenting; leave the maximised view |

<table align="center">
  <thead><tr><th>Front (XY)</th><th>Top (XZ)</th></tr></thead>
  <tbody><tr>
    <td><img src="docs/screenshots/fig11_front.png" alt="Front view" /></td>
    <td><img src="docs/screenshots/fig12_top.png" alt="Top view" /></td>
  </tr></tbody>
</table>

## 10. Gamepad (DualShock 4)

Reference device: Sony DualShock 4, over **USB or Bluetooth**, in Chrome or Edge, which apply the W3C *standard* gamepad layout to it on both connections. A controller the browser does not remap (e.g. Firefox on Windows) is shown as "controller without standard mapping" and ignored rather than guessed. Code: `src/gamepad.ts`.

| DualShock 4 | Standard index | Action |
|---|---|---|
| Left stick | axes 0, 1 | move (speed proportional to deflection) |
| Right stick | axes 2, 3 | look (pitch clamped) |
| R2 | button 7 (analog) | ascend |
| L2 | button 6 (analog) | descend |
| Triangle | button 3 | start / stop the presentation tour |
| L1 / R1 | buttons 4 / 5 | previous / next stop (presentation mode) |

- Radial dead zone of 0.18 on both sticks, rescaled so movement starts smoothly; triggers below 0.1 count as released.
- Gamepad and keyboard flight are independent and add up; an idle controller never blocks W/A/S/D.
- Buttons act on the press only: holding R1 advances one view.
- Only one controller is read, so the same DualShock 4 seen twice (e.g. with DS4Windows) never doubles a command.
- On disconnect, movement stops at once; on reconnect, control resumes without reloading.
- **Presentation** (Section 9): the controller is a remote for the automatic tour, useful when presenting from a distance; the tour also runs from the keyboard and the mouse. While it runs the sticks do not move the camera. Saved views persist in `localStorage`; connecting a controller opens the panel.

The browser does not report whether a controller uses USB or Bluetooth, so both modes are verified by the manual procedure in [`docs/TEST_PLAN.md`](docs/TEST_PLAN.md#6-gamepad-control-dualshock-4). **Physical tests are pending** (see `docs/AUDIT.md`).

## 11. Installation and running

Requirements: Python 3.12, Node.js 20 or newer, about 2 GB of disk for the Python packages. A GPU is not needed.

```bash
git clone https://github.com/sans-script/ENSy.git
cd ENSy
npm install

python -m venv .venv
# Windows
.venv\Scripts\pip install -r requirements.txt
# Linux / macOS
.venv/bin/pip install -r requirements.txt
```

**Gemma is a gated model.** Accept its licence at [huggingface.co/google/gemma-2b](https://huggingface.co/google/gemma-2b), copy `.env.example` to `.env` (git-ignored) and set `HF_TOKEN=hf_...`. Without a token the other five models still work.

```bash
python start.py                  # backend (http://localhost:3000) + frontend (http://localhost:5173)
python start.py --backend-only   # backend only; it also serves the built frontend (npm run build)
```

`start.py` loads `.env`, checks that ports 3000 and 5173 are free, waits for the backend before starting Vite, prefixes each log with `[backend]` / `[frontend]`, and stops both on Ctrl+C. The first start downloads the embedding rows (a few MB per model) into `.cache/embeddings/`.

| npm script (Windows paths) | Purpose |
|---|---|
| `npm start` | `start.py` |
| `npm run dev` · `npm run dev:backend` | frontend only · backend only |
| `npm run build` | production frontend in `dist/` |
| `npm run lint` | TypeScript type check |
| `npm test` | Pytest suite except the API contract tests |
| `npm run test:api` | API contract tests (server running) |
| `npm run dataset` · `npm run experiment` | rebuild the dataset · run the main matrix |
| `npm run docs:results` · `npm run docs:pdf` · `npm run docs:figures` · `npm run docs:claims` | paper tables · PDF · screenshots · check numbers quoted in the text |

## 12. Reproducing the results

The canonical run is the GitHub Actions workflow [`.github/workflows/experiment.yml`](.github/workflows/experiment.yml) (*ENSy Experiment*, run manually or on pushes to `ensy-*` branches): clean checkout, pinned dependencies, CPU-only PyTorch. It runs the validation suite, rebuilds both samples and checks their hashes, runs the main matrix with the PCA-NC ablation, the sensitivity, robustness and resampling analyses, and the main, sensitivity and resampling analyses of the confirmatory sample in parallel jobs, evaluates claims C1 to C3, and fails if any number differs from the committed `results/` by more than $10^{-5}$ or any saved layout by a single bit. The committed results were computed with the same commands on an Intel Core i9-13900K (Linux) and reproduced by the workflow (run 51451412015) on an Intel Xeon Platinum 8573C, an Intel Xeon 6973P-C and an AMD EPYC 7763; run 51568897140 reproduced them again with the confirmatory sample (66 layouts bit for bit) on an Intel Xeon Platinum 8573C, an AMD EPYC 9V74 and an Intel Xeon 6975P-C. Run 51647308066, with the robustness and ablation of the confirmatory sample added, the actions pinned by SHA and the dependencies hash-locked (`requirements-ci.lock`), reproduced every number once more (largest difference $7.5 \times 10^{-9}$) and all 72 layouts bit for bit.

All six models are needed, Gemma included: accept its licence on Hugging Face and set `HF_TOKEN` first. The commands below write to `repro/` and `/tmp`, so the committed `data/` and `results/` stay untouched for the comparison (the same targets as CI).

```bash
python -m ensy.dataset --revisions-from data/dataset.json --out /tmp/dataset.json        # hash must equal data/dataset.json's
python -m ensy.experiment --out repro                    # main matrix → repro/main_<hash>.json
python -m ensy.experiment --ablation --out repro         # PCA-NC
python -m ensy.experiment --sensitivity --out repro      # seeds {0,1,2,3,42}
python -m ensy.experiment --robustness --out repro       # centred, Euclidean, exact t-SNE
python -m ensy.experiment --resampling --out repro       # re-projection of word subsamples
python -m ensy.dataset --corpus brown --exclude data/dataset.json --content-only --n-per-category 216 \
       --revisions-from data/dataset_brown.json --out /tmp/dataset_brown.json           # hash must equal data/dataset_brown.json's
python -m ensy.experiment --dataset data/dataset_brown.json --out repro                  # confirmatory sample (also --ablation, --sensitivity, --robustness, --resampling)
python docs/confirmatory.py --hash cd8ff9c81179 --results-dir repro                      # claims C1 to C3 (docs/PROTOCOL.md)
python -m ensy.compare results/main_37ad3d560734.json repro/main_37ad3d560734.json --strict --tol 1e-5   # likewise for every file
python docs/update_results.py                # regenerate the paper's tables and plots from results/
python docs/check_claims.py                  # check the numbers quoted in the prose
python docs/build_pdf.py                     # build docs/DOCS.pdf
```

Python 3.12 is used everywhere (3.12.3 on the workstation, 3.12.14 in CI); the kernel settings apply only on x86-64 processors with AVX2 and FMA (not on ARM, including Apple silicon), where nothing is pinned and the layouts may differ. Every result file records the processor, kernels and threads. Which runs reproduce bit for bit (Linux x86-64 with AVX2 and FMA, AVX-512 included) and which do not (Windows) is described under **Reproducibility across machines** in [section 7](#7-dimensionality-reduction-algorithms); the history of the investigation is in [`docs/AUDIT.md`](docs/AUDIT.md#4-reproducibility-what-was-found).

## 13. Repository layout

```
app.py                  FastAPI server
start.py                starts backend + frontend
ensy/                   scientific pipeline (no web code)
  dataset.py            Penn Treebank or Brown corpus → frozen lexical sample
  models.py             model specs, tokenizers, row extraction, L2
  projection.py         PCA, PCA-NC, t-SNE, UMAP, Isomap with frozen parameters
  coranking.py          co-ranking matrix, M_T, M_C, Q_NX, B_NX, B_TC, B_NX,i, probing
  quality.py            Davies-Bouldin, scale-normalised stress, distance correlation, density
  experiment.py         batch runs (main, ablation, sensitivity, robustness, resampling) → results/*.json
  compare.py            compare two result files
  projector.py          TensorFlow Embedding Projector formats
src/                    React + Three.js client
  App.tsx               state, data loading, URL sync, settings
  gamepad.ts            DualShock 4 / standard-gamepad mapping
  components/           SpaceVisualizer (WebGL), sidebars, MetricsPanel, PresentationRemote, …
data/dataset.json       exploratory sample (hash-checked on load)
data/dataset_brown.json confirmatory sample (docs/PROTOCOL.md)
results/                committed results (workstation run, reproduced by the CI workflow)
tests/                  Pytest suites
docs/
  DOCS.tex / DOCS.pdf   the thesis article
  TEST_PLAN.md          verifiable criteria and procedures
  AUDIT.md              audit report and traceability matrix
  update_results.py     tables and plots from results/*.json
  check_claims.py       checks the numbers quoted in the prose
  confirmatory.py       evaluates claims C1 to C3 (docs/PROTOCOL.md)
  PROTOCOL.md           frozen protocol of the confirmatory test
  capture_screenshots.py, build_pdf.py, bench_frontend.py
  notes/                development plans and the scientific review (Portuguese, historical)
notebooks/              Colab notebook
.github/workflows/      canonical experiment run
```

## 14. Validation and tests

| Suite | Checks |
|---|---|
| `tests/test_coranking.py` | $M_T$, $M_C$ equal to `sklearn.manifold.trustworthiness` to $10^{-12}$ (the only comparison with an independent implementation); row/column sums of $Q$; synthetic rank permutations with exact $B_{NX,i}$ values; sign anchors (crushed sphere intrusive, torn sphere extrusive); mean of $B_{NX,i}$ equals $B_{NX}$; $R_{NX}(N-2)$ equals the agreement of farthest points; vectorised curves over all $K$ equal the per-$K$ computation |
| `tests/test_quality.py` | isometry scores perfectly; stress, distance correlation and density are scale-invariant; the stress scale $\alpha^\ast$ is the numerical minimiser; local radius by brute force; Davies-Bouldin by its definition; purity, rank separation and hubness on hand-built cases |
| `tests/test_compare.py` | the comparison of two result files: identical files have no difference, a changed number is found at its path, metadata is ignored and structure is checked |
| `tests/test_projection_threads.py` | an outer BLAS/OpenMP thread limit does not change a t-SNE layout |
| `tests/test_dataset.py`, `tests/test_models.py` | dataset rules and hash; single-token criterion; range-request rows bit-identical to the full matrix; PCA, Isomap policy (the tests marked `requires_hub` are skipped when huggingface.co cannot be reached) |
| `tests/test_projector.py`, `tests/test_interop_api.py` | Projector formats; export → import reproduces the metrics to $10^{-9}$ |
| `tests/test_api.py` | REST contract (server running) |
| `docs/bench_frontend.py` | frame rate and main-thread time while the camera moves |

[`docs/TEST_PLAN.md`](docs/TEST_PLAN.md) lists every verification criterion, marked as code inspection, automated, manual or hardware.

## 15. Known limitations

- Static, context-free embeddings only; no causal attribution across models.
- 432 frequent English word types per sample: the single-token filter favours short, frequent words, whose embeddings are typically better trained; the 144 function words that are single tokens in all six tokenizers bound the exploratory sample, and the confirmatory sample has nouns and verbs only (44 disjoint single-token function words remained), so the confirmatory outcome (C1 and C2 partly supported, C3 supported) concerns content words.
- Descriptive statistics: five seeds, 50 paired re-projections of word subsamples (also the 95% intervals) and 200 subsamples with the layouts fixed give coarse ranges; no significance tests. Only C1 to C3 are confirmatory, with fixed descriptive criteria.
- Layouts are bit-identical across the Linux x86-64 machines tested, not across operating systems: on Windows, t-SNE and UMAP reach different layouts (Section 7). One unit in the last place of the input can move a t-SNE layout as much as a change of seed, so seed ranges, not single runs, carry the conclusions.
- The reference partition is the majority class of each form in the WSJ sample, and frequency is not matched between categories (the paper reports a control).
- The viewer was not evaluated with users; its frame rate is engineering telemetry on two machines ([`docs/benchmarks/README.md`](docs/benchmarks/README.md)).
- Local radius uses uniform $k$-NN weights, a simplification of densMAP's kernel weights (Section 8.4).
- Gamepad support is verified by code and a simulated controller only; tests with a physical DualShock 4 over USB and Bluetooth are pending.
- The npm scripts use Windows paths; on Linux/macOS use `python start.py` and `.venv/bin/…` directly.

## 16. License

Source code: [MIT License](LICENSE). The paper, figures and documentation texts: [CC BY 4.0](docs/LICENSE-CC-BY-4.0.txt). Model weights, the Penn Treebank sample, the Brown corpus and word-frequency data are not covered and keep their own terms; see [NOTICE.md](NOTICE.md). Security issues: see [SECURITY.md](SECURITY.md).

## 17. References

- Beyer, K.; Goldstein, J.; Ramakrishnan, R.; Shaft, U. When is "nearest neighbor" meaningful? *ICDT'99*, LNCS 1540:217–235, 1999. doi:[10.1007/3-540-49257-7_15](https://doi.org/10.1007/3-540-49257-7_15)
- Espadoto, M. et al. Toward a quantitative survey of dimension reduction techniques. *IEEE TVCG*, 27(3):2153–2173, 2021. doi:[10.1109/TVCG.2019.2944182](https://doi.org/10.1109/TVCG.2019.2944182)
- Gao, J. et al. Representation degeneration problem in training natural language generation models. *ICLR*, 2019. [arXiv:1907.12009](https://arxiv.org/abs/1907.12009)
- Kobak, D.; Linderman, G. C. Initialization is critical for preserving global data structure in both t-SNE and UMAP. *Nature Biotechnology*, 39:156–157, 2021. doi:[10.1038/s41587-020-00809-z](https://doi.org/10.1038/s41587-020-00809-z)
- Lee, J. A.; Peluffo-Ordóñez, D. H.; Verleysen, M. Multiscale stochastic neighbor embedding: Towards parameter-free dimensionality reduction. *Proc. ESANN 2014*, Bruges, 177–182.
- Lee, J. A.; Renard, E.; Bernard, G.; Dupont, P.; Verleysen, M. Type 1 and 2 mixtures of Kullback–Leibler divergences as cost functions in dimensionality reduction based on similarity preservation. *Neurocomputing*, 112:92–108, 2013 ($R_{NX}$, Eq. 44).
- Mu, J.; Viswanath, P. All-but-the-top: simple and effective postprocessing for word representations. *ICLR*, 2018. [arXiv:1702.01417](https://arxiv.org/abs/1702.01417)
- Radovanović, M.; Nanopoulos, A.; Ivanović, M. Hubs in space: popular nearest neighbors in high-dimensional data. *JMLR*, 11:2487–2531, 2010. [jmlr.org](https://jmlr.org/papers/v11/radovanovic10a.html)
- Davies, D. L.; Bouldin, D. W. A cluster separation measure. *IEEE TPAMI*, 1(2):224–227, 1979. doi:[10.1109/TPAMI.1979.4766909](https://doi.org/10.1109/TPAMI.1979.4766909)
- Hotelling, H. Analysis of a complex of statistical variables into principal components. *J. Educ. Psychol.*, 24, 1933.
- Jeon, H. et al. ZADU: a Python library for evaluating the reliability of dimensionality reduction embeddings. *IEEE VIS*, 2023. [arXiv:2308.00282](https://arxiv.org/abs/2308.00282)
- Lee, J. A.; Verleysen, M. Quality assessment of dimensionality reduction: rank-based criteria. *Neurocomputing*, 72(7–9):1431–1443, 2009.
- McInnes, L.; Healy, J.; Melville, J. UMAP. [arXiv:1802.03426](https://arxiv.org/abs/1802.03426), 2018.
- Narayan, A.; Berger, B.; Cho, H. Assessing single-cell transcriptomic variability through density-preserving data visualization. *Nature Biotechnology*, 39:765–774, 2021. doi:[10.1038/s41587-020-00801-7](https://doi.org/10.1038/s41587-020-00801-7)
- Pearson, K. On lines and planes of closest fit to systems of points in space. *Philos. Mag.*, 2(11), 1901.
- Rousseeuw, P. J. Silhouettes. *J. Comput. Appl. Math.*, 20:53–65, 1987.
- Smelser, K.; Miller, J.; Kobourov, S. "Normalized stress" is not normalized: how to interpret stress correctly. *IEEE BELIV*, 2024. [arXiv:2408.07724](https://arxiv.org/abs/2408.07724)
- Tenenbaum, J. B.; de Silva, V.; Langford, J. C. A global geometric framework for nonlinear dimensionality reduction. *Science*, 290(5500):2319–2323, 2000.
- van der Maaten, L.; Hinton, G. Visualizing data using t-SNE. *JMLR*, 9:2579–2605, 2008.
- Venna, J.; Kaski, S. Neighborhood preservation in nonlinear projection methods. *ICANN*, LNCS 2130, 2001.
- Venna, J.; Kaski, S. Local multidimensional scaling. *Neural Networks*, 19(6–7):889–899, 2006.
- W3C. Gamepad, standard gamepad layout. [w3.org/TR/gamepad](https://www.w3.org/TR/gamepad/#remapping)

The full bibliography is in the paper.
