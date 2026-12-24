# Confirmatory protocol (frozen 24 December 2026, before the confirmatory sample was built)

This file is committed before the confirmatory dataset is built and before any
analysis is run on it. Its commit hash and date are the record that the
hypotheses, the sample rule, the measures and the decision criteria were fixed in
advance. It is not edited afterwards; corrections, if any, go in a dated addendum
at the end.

## 1. Object of study and instrument

The object of study is the geometry of the static input-embedding matrices of
language models and how dimensionality reduction preserves or distorts it. ENSy
is the instrument that produces the evidence (projections, co-ranking measures,
inspection); it is not itself the object of study.

## 2. Research question (TCC proposal, Section 1.3)

> Como diferentes técnicas de redução de dimensionalidade (PCA, t-SNE, UMAP e
> Isomap) revelam ou distorcem a estrutura geométrica do espaço semântico de
> modelos de linguagem?

## 3. Confirmatory hypothesis (TCC proposal, Section 1.4, verbatim)

> Espera-se que métodos baseados em preservação de vizinhança apresentem maiores
> índices de Trustworthiness e Continuity, enquanto métodos lineares preservem
> melhor propriedades globais. Diferentes técnicas de redução dimensional
> preservam distintos aspectos da estrutura semântica dos embeddings, não
> existindo uma técnica universalmente superior.

Operationalised as three claims, each with a fixed criterion. Neighbourhood-based
configurations: t-SNE with perplexity 5, t-SNE with perplexity 30, UMAP. Linear
configuration: PCA. Isomap (geodesic, associated with global structure in the
proposal's metric table) belongs to neither group; it enters only C3.

| Claim | Measure(s) | Criterion, per model and per neighbourhood configuration |
|---|---|---|
| **C1** neighbourhood methods have higher trustworthiness and continuity than the linear method | $M_T(10)$ and $M_C(10)$ | the minimum over the five seeds is above PCA's value, for $M_T$ and for $M_C$ separately |
| **C2** the linear method preserves global properties better | $\rho_D$ (Spearman correlation of all pairwise distances) and $R_{NX}(K_g)$ with $K_g = \lfloor N/4 \rfloor$ | PCA's value is above the maximum over the five seeds, for each measure separately |
| **C3** no technique is universally superior | $M_T(10)$, $M_C(10)$, $\rho_D$, $R_{NX}(K_g)$, $\mathrm{AUC}_{\ln K}$ | no configuration (of the five) has the highest value on all five measures, at the canonical seed |

Reporting: for C1 and C2, the number of cells (6 models x 3 configurations, per
measure) that meet the criterion. A claim is **supported** if every cell meets it,
**partly supported** if at least half do, **not supported** otherwise. C3 is
supported if it holds in all six models. These outcomes are reported as stated,
whatever they are. The confidence intervals (below) are reported next to them but
do not change the outcome.

## 4. Confirmatory sample

- **Source:** the Brown corpus distributed with NLTK (`ensy.dataset --corpus brown`),
  tags mapped to the PTB decisions (`BROWN_TAG_TO_CATEGORY` in `ensy/dataset.py`).
- **Independence:** no word in common with the exploratory dataset
  (`data/dataset.json`, PTB, N = 432, hash `37ad3d560734`).
- **Content words only.** A feasibility count (no embeddings read) found only 44
  function words disjoint from the exploratory set that are single tokens in all six
  tokenizers, several of them not ordinary English words; the closed class is
  exhausted by the exploratory set. The confirmatory hypothesis does not involve
  the categories, so the sample has nouns and verbs only.
- **Size and selection:** N = 432, 216 nouns and 216 verbs, the most frequent forms
  of each category (ties alphabetical), after the same normalisation,
  disambiguation and single-token rules as the exploratory dataset.
- Saved as `data/dataset_brown.json` with its own hash.

## 5. Fixed analysis

Models, revisions, extraction, preprocessing and the parameters of every algorithm
are those of the exploratory run (`ensy/models.py`, `ensy/projection.py`), not
changed for the confirmatory run. Runs: the main matrix (3-D, canonical seed 42,
with the 2-D repetition), the sensitivity analysis (seeds 0, 1, 2, 3, 42, now also
aggregating the 2-D layouts) and the resampling analysis (50 subsamples of 80%,
projection recomputed). Same commands as the canonical workflow, on Linux x86-64.

**Intervals.** For each configuration, a 95% interval for $M_T(10)$, $Q_{NX}(10)$ and
$B_{NX}(10)$: the full-sample value $\pm 1.96$ times the delete-$d$ jackknife standard
error from the 50 re-projections (SD x 2 at 80%). Seed ranges for the stochastic
configurations.

## 6. Exploratory analyses (not confirmatory)

Formulated during the work, on the exploratory sample, and reported as
exploratory wherever they appear:

- **E1** (formerly H2): t-SNE and UMAP separate the linguistic categories more than
  PCA (rank separation $A_{\mathrm{sep}}$, 10-NN purity). Not testable on the
  confirmatory sample in its three-category form.
- **E2** (formerly H3): UMAP preserves the global arrangement better than t-SNE.
- The sign of $B_{NX}$ per configuration; differences between models; the effect of
  centring; two versus three dimensions; the category structure of the original
  spaces. On the confirmatory sample these are reported as a replication of the
  exploratory findings where they apply, not as tests.

## 7. Same criteria on the exploratory sample

C1 to C3 are also evaluated on the exploratory sample with the same criteria and
reported side by side, labelled as such: that sample was seen before this protocol
was written.

## 8. Script

`docs/confirmatory.py` evaluates C1 to C3 from the result files of a dataset hash
and writes the table used in the paper; it is committed with this protocol and
not changed in its criteria afterwards.

---

## Addendum (24 December 2026, after the review of round 5; criteria unchanged)

This addendum records facts found after the protocol was frozen. Sections 1 to 8
above are unchanged.

1. **Two drafts of the proposal.** The TCC proposal exists in two working drafts by
   the author, neither reviewed or approved by anyone (the author confirmed this on
   24 December 2026). The draft quoted in Section 3 (held in the project's NotebookLM
   notebook) names $B_{NX}(K)$, so it was written after the exploratory sample had
   been measured. The other draft (the PDF "Escopo_Pesquisa_TCC_...", Section 1.4)
   states: no technique is universally superior; t-SNE and UMAP reveal more
   consistent semantic groupings than PCA; UMAP balances the preservation of the
   global topological structure better than t-SNE. Its last two statements are E1
   and E2. The statement in Section 6 that E1 and E2 were "formerly H2/H3" and the
   paper's earlier sentence that they had been "wrongly" attributed to the proposal
   are withdrawn: they are part of the other draft. The test remains confirmatory in
   the sense that matters here: its criteria were committed before the confirmatory
   sample existed.
2. **External timestamps.** GitHub's activity log records the push of `22150c9`
   (this protocol and `docs/confirmatory.py`) at 2026-12-24T09:49:32Z. The
   confirmatory dataset's `created_utc` is 2026-12-24T09:49:58Z (workstation clock),
   and its results were pushed in `033d5b5` at 10:41:43Z.
3. **E1 on the confirmatory sample** is evaluated between nouns and verbs only, as an
   exploratory replication.
4. **Known weaknesses of the criteria**, reported in the paper: C3 cannot fail on these
   data (UMAP leads on trustworthiness and continuity and t-SNE at perplexity 30 on
   the area under $R_{NX}$ in every model of both samples); C2 compares PCA with
   t-SNE and UMAP only, not with Isomap; $\lfloor N/4 \rfloor$ was chosen after the
   exploratory curves had been seen; 8 of the 72 confirmatory cells of C1 and C2 are
   decided by less than 0.01.
5. **Section numbers and labels** (round 6). Both drafts of the proposal number their
   hypothesis Section 1.4; the heading of Section 3 above refers to the draft held in
   NotebookLM. The outcome labels of Section 3 were read both per measure and with the
   measures of a claim pooled. On the confirmatory sample the two readings agree. On the
   exploratory sample they differ in one place: trustworthiness alone would be
   "supported" (18 of 18), while C1 pooled is "partly supported" (34 of 36).
6. **Hand-corrected metadata** (round 6). Two metadata strings of
   `data/dataset_brown.json` (`rules.disambiguation` and
   `rules.auxiliaries_as_function_words`; rules, not items) were corrected by hand in
   commit `033d5b5`, before the code that writes them was fixed (`66bb30f`). Items
   and hash are unchanged.
7. **Feasibility count before the freeze** (round 6). The Brown pipeline was run, in
   `8479f2c` five minutes before this protocol, to count the single-token words
   available after the exclusion (Section 4); no embedding was extracted and no
   measure computed on it.
