# Examiner 2: evaluation of the candidate's answers (E2-Q1 to E2-Q12)

Document evaluated: `/home/claude/review/panel/candidate_answers.md` (section "Examiner 2", l. 171 to 313, and summary table, l. 479 to 490). I also checked the candidate's scripts and outputs in `/tmp/cand/` (`t1.py`, `t4.py`, `t4.out`, `t5.out`, `t6.out`).

## Checks I ran in this stage

I ran everything with `/home/claude/venv/bin/python -I` and scripts in `/tmp/ex2/` (`e.py`, `f.py`, `g.py`, `h.py`). I used the embeddings from `/mnt/user-data/uploads/embeddings/*.npy` L2-normalised and the canonical layouts from `layouts-f49da0f/layouts_*.npz`, which the candidate themself showed to match `results/main_c2416895b599.json` (`t0.py`). The metrics came from `ensy.coranking.evaluate`. Nothing in `/home/claude/ensy` was changed.

1. **Centred reference with the projections actually frozen.** I subtracted the mean, renormalised and re-evaluated the canonical layouts without reprojecting. Result with K = 10:

   | Model | t-SNE p5: M_T / B_NX | t-SNE p30: M_T / B_NX | UMAP: M_T / B_NX |
   |---|---|---|---|
   | Qwen | 0.881 / +0.012 | 0.887 / −0.035 | 0.902 / +0.030 |
   | GPT-2 | 0.907 / +0.001 | 0.925 / −0.040 | 0.934 / +0.003 |
   | Gemma 2 | 0.898 / +0.025 | 0.911 / −0.037 | 0.918 / +0.007 |
   | BERT | 0.888 / −0.012 | 0.887 / −0.050 | 0.904 / +0.004 |

   Centring the raw vectors, before normalisation, gives numbers equal to within ±0.004.
2. **The candidate's `t4.py` does not do what its header says.** The header announces "same frozen projections", but the code calls `P.project(Xc, a)`, that is, it **reprojects** the centred data. That is where the numbers cited in the answer come from (BERT t-SNE p30 0.915, UMAP 0.922). Both experiments are legitimate, but they measure different things.
3. **Purity with `category_share ≥ 0.9`.** The candidate uses the 380 items as evaluated points and all 438 as possible neighbours. I recomputed it that way and matched their numbers. Restricting the neighbours to the 380 as well, I obtain 0.869, 0.871, 0.854 and 0.796 (Qwen, GPT-2, Gemma 2, BERT). The conclusion does not change.
4. **Purity without neighbours of the same prefix.** I reproduced it exactly: 0.829, 0.836, 0.817 and 0.762.
5. **Frequency against category, cross-tabulation.** The lower frequency tercile has 99 verbs, 46 function words and **no** nouns. The middle tercile has 93 nouns. The upper one has 80 function words and 53 nouns. The terciles, therefore, almost reproduce the partition.
6. **Category purity conditional on frequency.** Among neighbours of the **same** tercile, the category purity is 0.92 (BERT 0.88). Among neighbours of a **different** tercile, it is 0.73, 0.74, 0.71 and 0.64 (Qwen, GPT-2, Gemma 2, BERT), against 0.33 by chance. About 47% of the 10 neighbours are from another tercile.

Correcting myself: in the examination (Q5) I compared the purity by category (0.77 to 0.84) with the purity by tercile (0.51 to 0.53). Item 5 shows that this comparison is weak, because the two partitions are confounded. The correct argument is that of item 6. It favours the candidate, but they did not make it.

---

## Evaluation question by question

### E2-Q1. Inflation of separation: grade 8
**Classification "conceded": fair.** The candidate reproduced the numbers, accepted the reformulation and extended the reading to H2 with their own data (only UMAP increases the purity in all four models). It is the right answer. All that is missing is to fix in the text the operational definition of purity (K, metric in each space, how ties enter) and put it in the reference table of the original space. No rejoinder is needed.

### E2-Q2. "Knowledge" in the title: grade 6
**Classification "partial": fair, perhaps generous.** The distinction between the title of the paper and that of the TCC (undergraduate thesis) is correct, and the definition of "static distributional lexical similarity" is the one I expected. The weak point is leaving the decision open ("decision of the author with the supervisor").

**Rejoinder.** "The examination panel evaluates the TCC, not only the paper. If the deposited document is called 'Representação Geométrica do Conhecimento', this needs to be resolved before deposit, and it is not left to anyone's discretion afterwards. Choose now: either the title changes, or the Introduction defines distributional lexical knowledge and excludes factual and relational knowledge in writing. Either of the two will do for me; neither of the two will not."

### E2-Q3. Uncentred reference; citation of Ethayarajh: grade 4
**Classification "conceded": fair as regards the concession, but the evidence is wrong.** The candidate says they ran "the centred reference" and that BERT "moves from last to second". The script, however, reprojects the centred data (item 2 above). With the frozen projections, which is the ablation I asked for, the numbers are different:
- **t-SNE p30:** BERT is tied for last with Qwen (0.887 and 0.887).
- **UMAP:** BERT is third (0.904, above Qwen with 0.902 and below Gemma 2 with 0.918).
- **Sign of B_NX at p = 5:** the candidate says it "holds in all four models", with +0.003 in BERT. But the canonical BERT value is already −0.006, and, with the centred reference and the frozen projection, it is −0.012. In BERT p = 5 is neutral, with an unstable sign, as the paper itself says.

The robust pattern is only that of p = 30 (negative in all four models, in both versions). The part about the citation is correct: r4 and r5 deal with contextual representations.

**Rejoinder.** "Your `t4.py` says in its header 'same frozen projections' and on the next line calls `project(Xc, a)`. That is another experiment: the whole pipeline on the centred space. With the frozen projections, BERT remains tied for last in t-SNE p30 and only rises to third in UMAP. Both analyses are of interest and should be included, but each with the right name. And, in BERT at p = 5, the sign does not 'hold': it is noise around zero. A number with a wrong label at a defence costs more than the absence of the number."

### E2-Q4. Partition by majority label in the WSJ: grade 7
**Classification "partial": fair.** The candidate renames the partition, does the requested sensitivity analysis and reports the result honestly (the purity rises by 0.02 to 0.03 and the order does not change). This reproduces. There is one caveat: "no co-ranking metric depends on it" is true, but H2 depends on it entirely, and that should have been said. The definition used in the subset is also not declared: only the evaluated points are filtered, and the neighbours still come from the 438. No rejoinder is needed, only the correction in the text.

### E2-Q5. Frequency as a confounder: grade 5
**Classification "partial": fair.** The concession is right (the limitation is missing, and the PTB frequency is a poor indicator). The quantitative argument, however, repeats the weak comparison I made myself. The terciles are confounded with the category: no nouns in the lower tercile and 99 of the 146 verbs there. Therefore "frequency explains less than category" does not follow from 0.52 against 0.80.

**Rejoinder.** "Check the cross-tabulation: your lower tercile has no nouns, and two thirds of the verbs are in it. Comparing the purity by tercile with the purity by category is comparing two versions of the same partition. The test that separates the effects is conditional: category purity among neighbours of **different** terciles. I ran it: it gives 0.64 to 0.74, against 0.33 by chance. That is the number that defends your work, and it is the one that should go into the text, together with the limitation."

### E2-Q6. Comparability between tokenizers: grade 6
**Classification "partial": fair.** The candidate is right on "comparable in procedure", on the downgrading of "independently of dimension", on the vocabulary column and in admitting that there is no justification for Qwen Instruct. But they ignored the part of the question about BERT: what enters the network is the sum of the token embedding with the segment and position embeddings, followed by normalisation, and in GPT-2 the position is added. Nor did they present the count of rejections by each tokenizer in isolation, which they only promise.

**Rejoinder.** "You did not answer half of the question. The sentence 'the lookup table applied before any contextual layer' suggests that this matrix is what the network sees. In BERT it is not: the network sees the sum with position and segment, normalised. This needs to be in Section 2.1, even if in a single sentence."

### E2-Q7. Weight tying: grade 6
**Classification "conceded": fair.** The answer is honest and the interpretation is right (matrix shaped by the prediction objective, consistent with the anisotropy and the frequency). The grade is not higher because the check is trivial and was not done. The proxy block explains the session, but not the paper. The proposed correction (a `tied_output` field read from the `config.json` of the pinned revision) is the right one and should be done, not promised.

### E2-Q8. Size and representativeness of the sample: grade 7
**Classification "partial": fair.** The resampling of words was done, and the result for t-SNE p30 and UMAP is solid: GPT-2 stays above BERT in the 10 subsamples, with a minimum difference of 0.032 and 0.027. There are two omissions:
- The candidate's own `t5.out` shows that in PCA the difference between GPT-2 and BERT is **not** robust (mean 0.002, minimum −0.004), and the answer does not mention this.
- Ten subsamples of 80% without replacement are not a bootstrap. They serve as a stability check, not as a confidence interval.

There is also a tension to resolve in the text: the order GPT-2 above BERT withstands the swap of words, but does not fully withstand the centring of the reference (E2-Q3).

**Short rejoinder.** "Report PCA too, where the difference disappears. And do not call ten subsamples a bootstrap; call it a subsampling stability analysis."

### E2-Q9. Note on Hilbert spaces: grade 8
**Classification "conceded": fair.** The candidate reproduced the cos² test, accepted that the prediction is practically null on these data and proposed to shorten the section and remove "whose phases allow" until the source is checked. That is exactly what is expected. No rejoinder is needed.

### E2-Q10. Inflectional families: grade 7
**Classification "partial": fair.** The answer is good: the candidate tested the purity without neighbours of the same prefix (I reproduced it: 0.829, 0.836, 0.817, 0.762) and showed that the separation of categories is not lemma cohesion. They also honestly declared what they did not test: how much of M_T depends on these pairs. The control with a lemmatiser remains a recommendation, not a condition.

### E2-Q11. Heterogeneity of the function words: grade 7
**Classification "partial": fair.** The argument that the three-class Silhouette treats the class as convex, and that this reinforces the use of local purity, is good and consistent with E2-Q1. The sentence in Section 3.3 is sufficient; the colour layer by PTB tag is desirable, not mandatory.

### E2-Q12. Single-token criterion: grade 8
**Classification "defended": fair.** The answer is correct and concise, and links the single-token bias to the frequency question.

---

## Summary table

| Question | Candidate's classification | Fair? | Grade |
|---|---|---|---|
| E2-Q1 | Conceded | Yes | 8 |
| E2-Q2 | Partial | Yes (a little generous) | 6 |
| E2-Q3 | Conceded | Yes on the concession; evidence wrongly labelled | 4 |
| E2-Q4 | Partial | Yes | 7 |
| E2-Q5 | Partial | Yes; invalid quantitative argument | 5 |
| E2-Q6 | Partial | Yes; half of the question unanswered | 6 |
| E2-Q7 | Conceded | Yes | 6 |
| E2-Q8 | Partial | Yes; omitted PCA | 7 |
| E2-Q9 | Conceded | Yes | 8 |
| E2-Q10 | Partial | Yes | 7 |
| E2-Q11 | Partial | Yes | 7 |
| E2-Q12 | Defended | Yes | 8 |

Mean of the answers: 6.6.

General comment on the posture: the candidate was honest, ran almost all the requested checks and did not try to defend the indefensible. That weighs in their favour. The most serious problem of this stage is not one of content, it is one of rigour in the answer itself: in E2-Q3 a result was presented with the label of another experiment. This needs to be corrected before any new number goes into the text.

---

## Final opinion

**Approved with reservations.**

**Final grade of the work: 7.5 (seven and a half).**

**Justification.** On the dimensionality reduction side, the work is of a quality above the average for a TCC: co-ranking validated against an independent implementation and synthetic permutations, frozen protocol, sensitivity analysis and a discussion of cross-platform reproducibility rarely seen at this level. That is why the grade is not below 7. It does not go above 8 because the linguistic framing, which is what the title of the TCC promises, has three central claims that did not survive the examination:
- "the projections inflate the separation" is, to a large extent, an artefact of the Silhouette;
- "BERT is the least faithful, independently of dimension" depends on the centring of the reference;
- the reference partition is confounded with frequency and is a domain label.

None of these points invalidates the instrument. All of them require rewriting and one or two new tables, and the candidate has already shown that they can produce them.

### Mandatory conditions for correction (before deposit)

1. **Title and scope.** Change the title of the TCC or include in the Introduction the operational definition of "static distributional lexical knowledge", excluding factual and relational knowledge in writing (E2-Q2).
2. **Separation of the categories.** Rewrite the Abstract (l. 69 and 70), the Discussion (l. 891 to 897) and the reading of H2 (l. 929 to 936) with the k-NN purity computed in both spaces, with the definition declared. The Silhouette between spaces of different dimensions cannot support the conclusion (E2-Q1, E2-Q11).
3. **Ablation of the centred reference, correctly labelled.** Report two separate variants:
   - (a) frozen projections evaluated against the centred reference;
   - (b) the whole pipeline on the centred space.

   Rewrite the sentences about BERT and about dimension according to what holds in both. Do not claim the stability of the sign of B_NX at p = 5 in BERT. Replace or complement r4 and r5 with references on the input matrix, verified (E2-Q3, E2-Q6).
4. **Partition and frequency.**
   - Rename the partition as majority grammatical class in the WSJ.
   - Include the analysis with `category_share ≥ 0.9`.
   - Include the tercile × category cross-tabulation and the category purity among neighbours of different terciles.
   - Add the limitation "frequency not matched across categories" (E2-Q4, E2-Q5).
5. **Nature of the matrix.**
   - Record, per model, the weight tying verified in the `config.json` of the pinned revision.
   - One sentence on the input representation of BERT (sum with position and segment, followed by normalisation) and of GPT-2 (sum with position).
   - Replace "directly comparable" by a formulation of procedural comparability.
   - Correct the "Vocabulary" column of Table `tab:model-checkpoints` (E2-Q6, E2-Q7).
6. **Hilbert section.** Reduce it to a paragraph of future work, or move it to an appendix, with the cos² check. Remove "whose phases allow" if it is not confirmed in the text of Wang et al. (E2-Q9).
7. **Stability under word subsampling.** Report it for all algorithms, including PCA, where the difference between GPT-2 and BERT does not hold, and with the correct name (not "bootstrap") (E2-Q8).

### Recommendations (desirable, not binding)

- Repeat with base `Qwen/Qwen2.5-0.5B`.
- Use an external frequency source instead of the PTB.
- Do the lemma control with a lemmatiser for purity, M_T and Q_NX.
- Create the colour layer by PTB tag in the viewer.
- Count the rejections of each tokenizer in isolation.
