# Reviewer A, round 6: research design and statistical validity

Version reviewed: branch `dev`, HEAD `a1b8002` (DOCS.tex last changed in
`201d6c5`, DOCS.pdf rebuilt in `aaf7a71`). Working tree clean except the
untracked brief. I did not take part in earlier rounds; I read
`ROUND5_REFRAMED.md` and do not repeat its findings except where the fix is
incomplete.

## 1. Verdict: minor revision

Every number I recomputed from `results/*.json` agrees with the paper, the
abstract and `check_claims.py` (0 failures), and the confirmatory script
reproduces Table `tab:confirmatory` on both hashes. The protocol body and
`docs/confirmatory.py` are unchanged since `22150c9` (only the addendum was
added). The remaining problems are in how the design is described and in a
few statements that are stronger than the statistics behind them. The word
"confirmatory" can stay, in the split-sample sense of Nosek et al. (2018),
but only if the abstract, the list of contributions and the conclusion say
what the introduction already says: the hypothesis was written after the
first sample had been measured. One sentence about the intervals is
factually wrong (A6.2). Nothing here changes an outcome label.

## 2. Findings

### A6.1 (major) The abstract, contributions and conclusion describe a standard confirmatory design

**Location.** Abstract, DOCS.tex l. 64-71. Contributions item 1, l. 156-158.
Conclusion, l. 2393-2395. README l. 49.

**What is wrong.** The introduction (l. 127-140) says correctly that the
tested draft "was written after the first, exploratory sample had been
measured (it names \(B_{NX}\)), so it is not a prediction made before any
data". The abstract, contribution 1 and the conclusion do not say this. Each
gives only "criteria committed before an independent confirmatory sample was
built", which a reader takes to mean a hypothesis stated a priori. These are
the parts an examiner reads first.

**Is "confirmatory" justified?** Yes, in one precise sense. Nosek et al. 2018
(PNAS 115(11), PMC5856500, "Challenge 7: Few a Priori Expectations") describe
splitting the data: "One part is used for exploratory analysis to develop the
models and predictions", "the other part is sealed until exploration is
complete", which "converts postdictions from the initial dataset to
predictions for the holdout dataset". The same paper defines preregistration
as "committing to analytic steps without advance knowledge of the research
outcomes" (fetched with WebFetch from https://pmc.ncbi.nlm.nih.gov/articles/PMC5856500).
The ENSy design meets this standard for the Brown sample. GitHub's push time
of `22150c9` is 09:49:32Z and the `created_utc` of
`data/dataset_brown.json` is 09:49:58Z. It does not meet it for the
hypothesis or for parts of the operationalisation. The draft, the choice of
\(\lfloor N/4\rfloor\) (already stated) and the label thresholds were all
fixed by someone who had seen the PTB results. One example: on PTB, C2's
\(\rho_D\) meets its criterion in exactly 9 of 18 cells, which is the
"partly supported" threshold of "at least half". Two further departures from
Nosek's split: the holdout is not a random half of one dataset but another
corpus and a different population (content words only), and the Brown
pipeline existed and was run for a feasibility count before the freeze
(`8479f2c`, 5 min before `22150c9`; PROTOCOL Sec. 4). Neither of these is
fatal, but the paper does not state either.

**Fix.**
- Abstract l. 64-69, replace "The hypothesis of the research proposal (...)
  was tested as three claims whose criteria were committed before an
  independent confirmatory sample was built:" with: "The hypothesis of the
  research proposal (...), written after a first, exploratory sample had been
  measured, was tested as three claims whose criteria were committed before a
  second, held-out sample was built:".
- Contribution 1: "**A held-out test of the proposal's hypothesis**: the
  hypothesis was formulated after the exploratory sample, and its criteria
  were frozen before a word-disjoint sample from another corpus was built,
  evaluated by a script and reported as they came out."
- Introduction l. 135-137: cite the specific mechanism, "What makes the test
  confirmatory is the split of the data: postdictions from the first sample
  become predictions for a sample built later \cite[Challenge 7]{r62}".
- Add to Limitations (Statistics): "The hypothesis, the size
  \(\lfloor N/4\rfloor\) and the outcome thresholds were set with knowledge of
  the exploratory sample. The held-out sample comes from another corpus, not
  from a random split, and its building code was run for a count of available
  words (no embeddings) before the protocol was frozen. The commit record
  shows the order of the steps, not the absence of unrecorded runs."
- Conclusion l. 2393-2394: "tested on a sample built after its criteria were
  fixed (the hypothesis itself was formulated after the first sample)".

### A6.2 (major) "within the intervals of Table intervals-brown" is false for 7 of the 8 cells

**Location.** l. 1125-1129.

**What is wrong.** The 8 confirmatory cells decided by less than 0.01 are as
follows (my script, output below): \(M_T\) OLMo t-SNE p5 (+0.0086);
\(M_C\) GPT-2 p5 (-0.0017), BLOOM p5 (-0.0082), BLOOM p30 (+0.0079);
\(\rho_D\) GPT-2 p5 (-0.0022), Qwen p30 (+0.0085), BLOOM p5 (+0.0073);
\(R_{NX}(108)\) GPT-2 UMAP (-0.0009). The table gives intervals only for
\(M_T\), \(Q_{NX}\) and \(B_{NX}\). For \(M_C\), \(\rho_D\) and
\(R_{NX}(108)\) no word-sampling interval was computed at all, because the
resampling files hold only those three measures. So the word-sampling
uncertainty of 3 of the 4 measures that decide C1 and C2 is unknown.

**Extra evidence.** I ran a paired delete-d jackknife of (configuration
minus PCA) on the stored subsample values, assuming that repetition *i* uses
the same subset in every configuration of a model (`seed_subsets` is a
single seed). On \(M_T(8)\) it puts 3 of the 18 Brown C1 cells within
±1.96 SE: Gemma UMAP (z = 1.32), OLMo p5 (1.16) and OLMo p30 (1.11). On PTB
it puts 2 of 18 within: Gemma p5 (0.60) and p30 (0.44). The \(M_T\) count
could therefore be anywhere from 13 to 16 of 18 on Brown, and the label
stays "partly supported". \(Q_{NX}\) is resolved in all 18 cells on both
samples.

**Fix.** "Eight of the 72 cells of C1 and C2 on the confirmatory sample (four
on the exploratory one) are decided by less than 0.01. For \(M_T\) this is
below the word-sampling half-widths of Table~\ref{tab:intervals-brown}.
\(M_C\), \(\rho_D\) and \(R_{NX}(108)\) have no word-sampling interval. The
counts are therefore approximate, although no outcome label would change
with them." Add the missing intervals to Limitations, or compute them.

### A6.3 (major) B_NX interval statements use unadjusted 95% intervals, which is inconsistent with the paper's own multiplicity policy

**Location.** Abstract l. 81-82 ("an effect that sampling the words makes
uncertain on that sample but not on the second"), l. 1482-1485, README l. 64.

**What is wrong.** The paper applies a Bonferroni allowance to the model
comparisons. Here it reads 30 unadjusted per-configuration intervals per
sample. The Brown z-values of the six p30 intervals are -2.42, -2.29, -2.34,
-2.06, -2.27 and -2.27. With a Bonferroni allowance over the six models
(z = 2.64), none of them excludes zero. The two Isomap intervals (Qwen
z = 2.67, OLMo 2.24) are 2 of 30 intervals, about the 1.5 that would be
expected to exclude zero by chance. The six p30 intervals are also not
independent replications, because they share the words. What is robust is
that the sign agrees in all six models and at every seed. The claim that
each effect individually escapes word-sampling uncertainty is not robust.

**Fix.** Abstract: "(on that sample its 95% interval excludes zero in two of
the six models; on the second in all six, each by a small margin and without
a multiplicity allowance)". After l. 1485 add: "These are 30 unadjusted
intervals per sample; with a Bonferroni allowance over the six models
(z = 2.64) none of the p30 intervals excludes zero on either sample. The
evidence for the sign is its agreement over models and seeds. The Isomap
intervals of Qwen and OLMo are two of 30 and are not read as a finding."

### A6.4 (minor) The conclusion's "at least as much as on the embeddings" is not measured

**Location.** l. 2403-2405.

**What is wrong.** No analysis compares the share of variation due to the
embeddings with the shares due to K, hyperparameters, dimension,
preprocessing or word sampling. **Fix:** "...depend on the neighbourhood
size, the hyperparameters, the number of dimensions, the preprocessing and
the words sampled, and not only on the embeddings."

### A6.5 (minor) Two discussion headings are still general, and one is contradicted by the data

**Location.** l. 2198-2199 and l. 2278-2284.

**What is wrong.**
- "Projections exaggerate category separation globally, not locally". UMAP
  raises 10-NN purity above the original space beyond its seed range in
  every model of both samples (by 0.02 to 0.06, against 0.15 to 0.29 for
  \(A_{\mathrm{sep}}\); script below). **Fix:** "Projections raise category
  separation more globally than locally".
- "PCA tends to reverse local density ... A dense cluster in a PCA picture of
  an embedding space is therefore weak evidence". Section VI-K classes this
  finding as "not holding" (Gemma +0.171). **Fix:** "In five or six of the
  six models of each sample, PCA reverses local density... in these models a
  dense cluster in a PCA picture is weak evidence...".

### A6.6 (minor) E2 "turn round" is wrong for one of the two comparisons

**Location.** l. 2270-2271.

**What is wrong.** For \(\rho_D\), UMAP is better than p30 in 2 models and
worse in 1 on PTB, and better in 1 and worse in 4 on Brown, so that
comparison does turn round. For \(R_{NX}(100)\), UMAP is better beyond the
seed ranges in 2 models on PTB and in 6 on Brown: that is the same
direction, only stronger. **Fix:** "On the confirmatory sample the
\(\rho_D\) comparison turns round (better in one model, worse in four),
while UMAP's lead at \(K = 100\) extends to all six models".

### A6.7 (minor) Exploratory-only results in the discussion carry no sample label

**Location.** l. 2187-2194, l. 2213-2216.

**What is wrong.** The ejected hubs (*junk*, *the*, *in*), the effect of
centring on Gemma and the hub counts of the 3-D layouts come from the PTB
sample only. The robustness analysis was not run on Brown, and *the* and
*in* are function words. **Fix:** add "(exploratory sample)" to each.

### A6.8 (minor) The intervals use K = 8 for a K = 10 statistic, and the shift is not small

**Location.** l. 1485-1488 and the Table intervals note.

**What is wrong.** The mean of the subsample statistic differs from the
full-sample value by up to 1.7 jackknife SE (\(M_T\)) and 1.9 SE
(\(Q_{NX}\)). The median shifts are 0.60/0.41 SE on PTB and 0.75/0.47 SE on
Brown. The delete-d formula assumes that the same functional is computed at
both sizes. "Approximate" is the right word; the paper should give the size
of the shift. The per-configuration factor is exactly 2 (sqrt(f/(1-f)),
`update_results.py` l. 616), while the pairs use sqrt(346/86) = 2.006
(`ensy/experiment.py` l. 345). This difference is negligible but should be
stated, or one formula should be used for both. **Fix:** "the subsample mean
lies up to 1.9 jackknife SE from the full-sample value (median 0.4 to 0.75),
so the intervals are approximate".

### A6.9 (minor) The unit of replication is not stated

**Location.** Limitations, "Samples".

**What is wrong.** The held-out sample replicates over words, inside the
same six embedding matrices. It does not replicate over models, and the
counts of 36 cells are not independent (the cells share words and models).
**Fix:** "The second sample replicates the findings over words, not over
models: both use the same six matrices. Its cells share words and models
and are not independent pieces of evidence."

### A6.10 (minor) The protocol does not say whether the labels are per measure or pooled

**Location.** PROTOCOL Sec. 3; Table `tab:confirmatory`.

**What is wrong.** The protocol reports cells "per measure", but the label is
defined on "every cell" without saying whether the measures are pooled. On
these data the label is the same either way. **Fix:** a sentence in the
addendum saying that the labels were read both ways and agree.

## 3. Checked and found correct

- `confirmatory.py --hash cd8ff9c81179`: C1 T 16, C 12 (28/36); C2 rho 13,
  R_NX 17 (30/36); C3 6/6. `--hash 37ad3d560734`: 18, 16 (34); 9, 13 (22);
  6. The failing cells match the text. My own recomputation
  (`/tmp/rA/recompute.py`, logic below) gives identical counts.
- `check_claims.py`: 0 failed checks.
- Abstract: "every exception being t-SNE"; "four of the six exceptions in
  GPT-2"; 7 (7/7 Gemma or BLOOM) and 16 (15/16) of 75; p30 B_NX intervals
  exclude zero in 2 of 6 (PTB) and 6 of 6 (Brown); Gemma and BLOOM have the
  lowest Q_NX(10) under all four nonlinear configurations on both samples
  (point estimates).
- Section VI-K: UMAP leads from K = 9 to 10 until K = 53 to 109 (Brown);
  51 to 109 over both samples (Discussion); t-SNE is top for K <= 8 to 12.
  R_NX(100): PCA in 5, UMAP in GPT-2. p30 is extrusive at every 3-D seed in
  all models; in 2-D in 5 (Brown) and 4 (PTB). The 2-D Q range lies below
  the 3-D range in 16/18 (PTB 18/18). p30 A_sep rises in 2-D in 4 models by
  the min > max rule (PTB 6). E1: UMAP's A_sep and purity are beyond the
  seed range in all six; t-SNE p5 only in Qwen and SmolLM2, p30 in none. E2:
  R_NX(100) in 6 of 6; rho better in 1, worse in 4. The p5 3-D range
  includes zero in GPT-2 and SmolLM2; in 2-D, p5 is extrusive in GPT-2 and
  OLMo. B_TC p30 ranges from -0.025 to +0.013, negative in 4. PCA density is
  negative in 5, Gemma +0.171. Model rule: 16/23/0 (Brown), 7/9/0 (PTB);
  Isomap has the best rho in 3 and the best R_NX(108) in 0 (Brown), 4 and 5
  (PTB). Q_NX of t-SNE is above PCA at every seed in every cell of both
  samples.
- Bonferroni z(1 - 0.05/30) = 2.9352 (scipy); the rule implementation
  (`update_results._ordered`) matches the text; the interval in Table
  intervals-brown is reproduced (for example GPT-2 PCA 0.806 ± 1.96 × 2 ×
  0.00589 = [0.783, 0.829]).
- The protocol body and `confirmatory.py` are byte-unchanged since
  `22150c9`; the order of commits matches the addendum.

## Appendix: commands and outputs

`/home/claude/venv312/bin/python /tmp/rA/recompute.py cd8ff9c81179` (key lines):
```
trustworthiness 16 of 18; fails ['gemma/tsne', 'gemma/tsne_p30']
continuity 12 of 18; fails ['gpt2/tsne', 'gemma/tsne', 'gemma/tsne_p30', 'olmo/tsne', 'olmo/tsne_p30', 'bloom/tsne']
rho 13 of 18; rnx 17 of 18
cells |margin|<0.01: 8 [('trustworthiness','olmo','tsne',0.0086), ('continuity','gpt2','tsne',-0.0017), ('continuity','bloom','tsne',-0.0082), ('continuity','bloom','tsne_p30',0.0079), ('rho','gpt2','tsne',-0.0022), ('rho','qwen','tsne_p30',0.0085), ('rho','bloom','tsne',0.0073), ('rnx','gpt2','umap',-0.0009)]
E2 R_NX(100) UMAP>p30 beyond seeds: all six; rho better: ['olmo'] worse: ['qwen','gemma','smollm2','bloom']
Q_NX passes 16 of 75; trustworthiness 23; B_NX 0
```
Same script on `37ad3d560734`: 18, 16, 9, 13; 4 cells < 0.01; Q_NX 7, M_T 9, B_NX 0.

`/tmp/rA/jk.py` (B_NX z = full / (2 × SD) where |z| > 1.96; shift = (subsample mean - full) / jackknife SE):
```
37ad3d560734 trustworthiness shift median 0.60 range -0.69..1.73; Q_NX 0.41 (-0.90..1.91)
   gpt2 tsne_p30 -2.44 ; smollm2 tsne_p30 -2.68
cd8ff9c81179 trustworthiness shift median 0.75 range -0.54..1.68; Q_NX 0.47 (-0.51..1.64)
   gpt2 p30 -2.42, qwen p30 -2.29, qwen isomap 2.67, gemma p30 -2.34, olmo p30 -2.06, olmo isomap 2.24, smollm2 p30 -2.27, bloom p30 -2.27
```
`/tmp/rA/c1jk.py` (paired configuration minus PCA, M_T at K = 8, |diff|/jkSE < 1.96):
```
37ad3d560734: gemma tsne 0.6, gemma tsne_p30 0.44 (2 of 18); Q_NX 0 of 18
cd8ff9c81179: gemma umap 1.32, olmo tsne 1.16, olmo tsne_p30 1.11 (3 of 18); Q_NX 0 of 18
```
Script logic: C1 = seed min (sensitivity, K = 10) > PCA (main); C2 = PCA
(main) > seed max of `quality.distance_spearman` and
`curves_full.R_NX[K=108]`; C3 = argmax over the 5 configurations of the
canonical values; model rule = |mean| > 2.935 SD and |full| > 2.935 × jkSE
(jkSE = (jk_hi - jk_lo)/3.92), same sign. The scripts are in `/tmp/rA/`
(not in the repository, per the brief).
