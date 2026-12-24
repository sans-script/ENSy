# Reviewer A, round 5: research design and statistics

Version reviewed: branch `dev`, HEAD `d6a41be`. Focus: confirmatory design, operationalisation of the hypothesis, counts, intervals, end of the curves.

## 1. Verdict: major revision

The protocol is in order as a record. `docs/PROTOCOL.md` and `docs/confirmatory.py` are byte-identical to commit `22150c9`, which comes before the Brown sample. The script reproduces every count in Table `tab:confirmatory`. The jackknife construction matches its cited source, and the `R_NX(N-2)` identity holds. One problem goes to the root of the confirmatory framing, though. The proposal PDF named in the brief does not contain the hypothesis that the protocol quotes "verbatim". That PDF's Sec. 1.4 states the two hypotheses (category clusters, UMAP vs t-SNE globally) that the paper now says an earlier version attributed to the proposal "wrongly". A second version of the proposal, held in NotebookLM, does contain the protocol's wording. Until the author shows which version was the registered one and when each was written, the paper cannot say the hypothesis "was stated in the research proposal before any measurement". There are also two smaller problems. The paper's explanation of why C3 is weak is wrong (the real reason is that C3 cannot fail on these data). And excluding Isomap from C2 hides the fact that PCA is often not the best preserver of global structure. The other items are wording and count fixes.

## 2. Findings

### A5.1 (blocking): two versions of the proposal with different hypotheses
**Location:** `PROTOCOL.md` §3 ("verbatim"); DOCS.tex l.125-131 ("stated in the research proposal before any measurement"), l.138-139 ("An earlier version of this paper presented E1 and E2, wrongly, as part of the proposal's hypothesis"); AUDIT §13 "Why".

**Evidence:**
- The PDF named in the brief (`pdftotext`, Sec. 1.4) reads: "Diferentes técnicas de redução dimensional preservam diferentes aspectos da estrutura semântica dos embeddings, não existindo uma técnica universalmente superior; especificamente, métodos baseados em preservação de vizinhança local (t-SNE e UMAP) revelam agrupamentos semânticos mais consistentes do que métodos lineares (PCA). Contudo, espera-se que o UMAP apresente um melhor equilíbrio na preservação da estrutura topológica global em comparação ao t-SNE." It contains no "Trustworthiness e Continuity" clause and no "propriedades globais" clause (`grep` finds neither).
- NotebookLM, notebook `8bbb7633...`, source `5065e825...` ("Escopo_Pesquisa_TCC_...", which has "Autor: Alexandre da Silva Santos Ano: 2026" and a different Contributions section that mentions `B_NX(K)`), Sec. 1.4: "Espera-se que métodos baseados em preservação de vizinhança apresentem maiores índices de Trustworthiness e Continuity, enquanto métodos lineares preservem melhor propriedades globais. Diferentes técnicas ... não existindo uma técnica universalmente superior." This is the text the protocol quotes.
- Notebook `d811b20c...` has no copy of the proposal (NotebookLM answer: "there is no TCC proposal document").
- The PDF still has template placeholders ("[Inserir modelo, ex.: BERT, RoBERTa]"). The NotebookLM version uses ENSy vocabulary (`B_NX(K)`). This suggests, but does not prove, that the NotebookLM version is the later one. If it is, the hypothesis may have been reworded after the PTB analysis was seen. On PTB, C1 came out 34/36, and E1 and E2 came out mixed.

**Fix:**
1. Establish both versions' dates (Google Docs revision history, or the version submitted to the advisor) and say which is the registered proposal. Record this in a dated addendum to `PROTOCOL.md`, since §0 of the protocol allows corrections only that way.
2. If the PDF version is the earlier or registered one:
   - Delete l.138-139.
   - Replace "stated in the research proposal before any measurement" with "stated in the revised research proposal (version of <date>), after the exploratory analysis had begun".
   - State that the earlier proposal's specific hypotheses are E1 and E2, tested only exploratorily.
3. In either case, quote both versions in an appendix.

The Brown sample still protects C1 to C3 against overfitting their criteria. It does not protect against the choice of which hypothesis to test.

### A5.2 (major): C3 cannot fail on these data, and the paper gives the wrong reason why it is weak
**Location:** l.2150-2153; abstract l.76-77; conclusion l.2284.

**Evidence:** Output of `confirmatory.evaluate()` (the per-measure winners in the C3 rows). On both samples, in all six models:
- UMAP is best on `M_T(10)` and on `M_C(10)`.
- t-SNE at p=30 is best on `AUC_lnK`.

So C3 never depends on a trade-off between trustworthiness and continuity, as l.2151-2153 claims. A single configuration wins both of those measures every time. C3 holds because `AUC_lnK` and `M_T(10)` always pick different configurations. The paper's own PTB text (l.1372-1376) already recorded this before the protocol was written, so the outcome was predictable.

**Fix:**
- Replace l.2150-2153 with: "As a test, C3 is weak by construction: on both samples UMAP has the highest trustworthiness and continuity at K = 10 and t-SNE at perplexity 30 the highest area under R_NX in every model, which the exploratory sample had already shown, so C3 could only have failed if this pattern had reversed."
- Add "(a weak test, Section VII)" after "(supported)" in the abstract and in the conclusion.

### A5.3 (major): Isomap is excluded from C2, which hides that PCA is often not the best global preserver
**Location:** l.767-770, l.2143-2149; `PROTOCOL.md` §3.

**Evidence:**
- The proposal's metric table (PDF §5.3) lists "Estrutura global ... Isomap, PCA".
- At the canonical seed, Isomap is best on `R_NX(108)` in 5 of 6 PTB models and on `rho_D` in 4 of 6. On Brown, Isomap is best on `rho_D` in 3 of 6 models (GPT-2, Qwen, SmolLM2). Source: C3 winner table from `confirmatory.py`.
- `K_g = floor(N/4) = 108` was fixed after the paper had already reported that "Isomap or PCA [have] the highest R_NX(100) in all six" (l.1369). The threshold was therefore chosen in view of the exploratory curves.

C2 as tested ("PCA above the neighbourhood methods") is narrower than "linear methods preserve global properties better". `R_NX(N/4)` is a defensible mid-to-large scale, but it is one choice among many, and it is not a measure of global structure in the sense of `rho_D`.

**Fix:**
- Keep the frozen C2. In the results text, add: "Isomap, outside C2, exceeds PCA's ρ_D in three Brown models (GPT-2, Qwen, SmolLM2) and in four PTB models, and R_NX(108) in five PTB models; PCA is the best global preserver among the five configurations only in some models."
- In §VI-A, state that `K_g` was chosen after the exploratory curves had been seen.

### A5.4 (major): "confirmed" overstates two partly supported claims
**Location:** l.1106-1107 ("so it confirms the claims for nouns and verbs"); l.2225 ("the hypothesis is therefore confirmed for content words").

**Evidence:** C1 is 28/36 and C2 is 30/36, both "partly supported" (script output below).

**Fix:**
- l.1107: "so it tests the claims for nouns and verbs only."
- l.2225: "the hypothesis was therefore tested on content words only (partly supported in its first two parts, supported in its third)".

### A5.5 (minor): wrong share of C2 exceptions in the abstract
**Location:** l.75-76, "half of the exceptions in GPT-2".

**Evidence:** The C2 exceptions on Brown are `rho_D` in gpt2/tsne, gpt2/tsne_p30, gpt2/umap, smollm2/tsne_p30 and bloom/tsne_p30, plus `R_NX` in gpt2/umap. That is 4 of the 6 in GPT-2.

**Fix:** "four of the six exceptions in GPT-2".

### A5.6 (minor): Brown B_NX intervals that exclude zero are reported incompletely
**Location:** l.1437-1439; AUDIT §13 says "The paper states this".

**Evidence:** Recomputed full ± 1.96·2·sd from `results/resampling_cd8ff9c81179.json`. Besides p=30 in all six models, Isomap in Qwen [+0.010, +0.066] and Isomap in OLMo [+0.005, +0.078] also exclude zero. The paper never mentions this (`grep`). PTB: only p=30 in GPT-2 and SmolLM2, which is correct as stated.

**Fix:** add "and, positive, Isomap in Qwen and OLMo".

### A5.7 (minor): "No comparison uses K above 108" is false as worded
**Location:** l.1403-1405.

**Evidence:** C3 uses `AUC_lnK` over K = 1 to 430. `r_nx_tail.py` reports a weight of 0.103 above N/2.

**Fix:** "No comparison in this paper uses R_NX at a single K above 108; AUC_lnK, used in C3, gives the sizes above N/2 10 % of its weight (1 % from K = 400)."

### A5.8 (minor): several cell counts are decided by margins smaller than the sampling error of the words
**Location:** Table `tab:confirmatory` and its text.

**Evidence:** 8 of the 72 C1/C2 cells have a margin below 0.01:
- gpt2/umap `R_NX(108)`: +0.0009
- gpt2/tsne `M_C`: -0.0017
- gpt2/tsne `rho_D`: +0.0022
- olmo/tsne `M_T`: +0.0086
- bloom/tsne `M_C`: -0.0082
- bloom/tsne_p30 `M_C`: +0.0079
- qwen/tsne_p30 `rho_D`: -0.0085
- bloom/tsne `rho_D`: -0.0073

For comparison, the jackknife SE of PCA's `M_T` alone is 0.010 to 0.015. The protocol rightly makes the intervals non-binding. Still, readers should know that the counts (not the outcome labels) would move under resampling of the words.

**Fix:** add one sentence: "Eight of the 72 cells are decided by less than 0.01, below the sampling error of the words; the counts are therefore approximate, though no plausible change would move a claim across the half-way threshold."

### A5.9 (minor): jackknife citation and construction
**Location:** l.735-742, l.2042.

**Evidence:**
- McIntosh (2016, arXiv:1606.00497, Sec. 2, p.4, WebFetch) gives the delete-d SE with factor (n−d)/d over all C(n,d) subsets, and consistency for √n < d < n−1. Here d = 86 and √432 ≈ 20.8, so the condition holds and the factor √4 = 2 is right.
- McIntosh does not discuss using a random subset of the C(n,d) deletions. The 50 random subsets are a Monte Carlo approximation that the cited source does not cover.
- The stored SD uses ddof = 1 (checked: 0.0072567 vs 0.0071838 for ddof = 0). This is negligible.
- The factor 2 also multiplies the seed variance of the stochastic configurations, which does not shrink with n. For those configurations the interval is conservative.
- The subsample mean (K = 8) differs from the full-sample value (K = 10) by up to 0.013 (OLMo Isomap: +0.0414 vs +0.0282; BLOOM PCA: −0.0197 vs −0.0089). This supports the paper's word "approximate".

**Fix:**
- After "\cite{r46}", add: "approximated with 50 random subsets rather than all of them; the factor also enlarges the seed variance, so the intervals of the stochastic configurations are conservative".
- l.2042: replace "(McINTOSH)" with `\cite{r46}`.

### A5.10 (minor): small differences between the protocol and the paper, and missing table sources
**Location:**
- l.774-776: omits "at the canonical seed" for C3, which is in the protocol.
- `confirmatory.py` defines a "partly supported" outcome for C3 that the protocol does not define. It is harmless.
- l.1041 says "every table states its source file and commit", but `tab:confirmatory`, `tab:intervals`, `tab:intervals-brown` and `tab:twod-seeds` give no file or commit.

**Fix:**
- Add "at the canonical seed" to the C3 definition.
- Add source lines to those four tables, for example `results/resampling_cd8ff9c81179.json`, commit `22150c98`.

### A5.11 (minor): the order of events rests on local timestamps only
**Location:** l.764-767; AUDIT §13.

**Evidence:**
- Commit `22150c9`: 06:49:30 −03 = 09:49:30 UTC. `dataset_brown.json` `created_utc`: 09:49:58 UTC, 28 s later. The reflog of this clone agrees.
- All of these timestamps are written by the committer's own machine.
- `main_cd8ff9c81179.json` carries the same `created_utc` as the dataset (09:49:58), so it is not an independent record.
- The Brown builder (`8479f2c`, 06:44) and a function-word feasibility count on Brown existed before the freeze. The protocol discloses the count.

**Fix:** cite an external timestamp for `22150c9` (the GitHub push event, or a CI run on that commit) in the AUDIT and in a footnote.

## 3. Checked and found correct

- `PROTOCOL.md` and `confirmatory.py` are unchanged since `22150c9` (`git diff` is empty). The main/sensitivity/resampling Brown results are stamped commit `22150c98` (clean tree), from 09:49:58 to 10:06:59 UTC.
- The paper's description of C1/C2 (configurations, `M_T(10)`/`M_C(10)`, `rho_D`, `R_NX(floor(N/4))`, min/max over five seeds, the "at least half" threshold, 18 cells per measure) matches the protocol and the script. `curves_full` starts at K = 1 (430 values), so index `Kg-1` is K = 108.
- `confirmatory.py --hash cd8ff9c81179` gives C1 16/18, 12/18 → 28/36; C2 13/18, 17/18 → 30/36; C3 6/6. `--hash 37ad3d560734` gives 18/18, 16/18 → 34/36; 9/18, 13/18 → 22/36; 6/6. Every exception named in l.1087-1103 and in the abstract is correct, except A5.5. "UMAP exceeds PCA on both measures in all six" is correct.
- `check_claims.py`: 0 failures.
- PTB intervals: 28 of 30 B_NX intervals include zero, and only p=30 in GPT-2 and SmolLM2 excludes it (recomputed). Brown: p=30 excludes zero in all six models (recomputed). The 3-D Brown p=30 seed ranges are all negative (−0.056 to −0.029).
- 2-D five-seed statements (l.1718-1731) match `two_d` in `sensitivity_37ad3d560734.json`: p5 from +0.001 to +0.023; p30 at most −0.006 in four models, with the range including zero in Gemma and BLOOM; AUC p30 > p5 beyond the ranges in GPT-2, OLMo and SmolLM2.
- End of the curves: `scripts/r_nx_tail.py` reproduces every number in l.1382-1405 (null SD 0.0021 to 0.0034; PCA Qwen 0.385 at K = 416, SmolLM2 0.670 at K = 415; weight 0.103 and 0.011). I derived the identity independently: at K = N−2 each neighbourhood leaves out one point, so Σ|intersection| = N(N−2) − m, Q = 1 − m/(N(N−2)), and R = (N−1)Q − (N−2) = 1 − (N−1)m/(N(N−2)). I checked it numerically against `ensy.coranking` (N = 40: 0.153289 vs 0.153289; N = 432: 0.006955 vs 0.006955).
- The decision rule's factor √((N−d)/d) = 2 and the d condition agree with McIntosh (2016) p.4.
