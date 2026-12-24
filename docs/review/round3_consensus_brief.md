# Round 3, final step: consensus

The six-model canonical results are now committed: `results/*_ec2845ada9e9.json`
(CI run 51364677911; main matrix on an AMD EPYC 9V74 with AVX-512, sensitivity
on an EPYC 7763, resampling on a Xeon 6975P-C; all 30 main layouts bit-identical
to the i9-13900K). `docs/DOCS.tex` tables were regenerated from them; the prose
is not yet rewritten. Already implemented after round 3: K scaled inside
subsamples (K = 8 of 350), full-sample difference as estimate, mean +- 1.96 SD
and delete-d jackknife intervals in both subsampling analyses, Isomap pairs
checked, within-category lemma control, chance level of the frequency control,
OpenMP single-threaded for t-SNE.

Read the other two reviewers' round-3 reports (`reviewer{A,B,C}_round3.md`) and
answer only:

1. **Model differences (A3).** A: state an ordering only when both analyses
   (fixed layout, 200 subsets; re-projection, 50 subsets) exclude zero. B: use the
   re-projection analysis only, as a robustness range with k/50 sign counts;
   fixed-layout table to the appendix. C: re-projection, mean +- 1.96 SD, and
   z = 2.94 (Bonferroni over 15 pairs) for any ordering in the Abstract or
   Conclusion; never "significant". Give your final position on one rule the
   paper will apply, using the committed `resampling_*.json` and
   `main_*.json["model_comparison"]`.
2. **Reproducibility wording (B5).** C could not reproduce "OpenBLAS gives
   identical Gram matrices with 1 or 2 threads" (5 thread counts, 5 matrices on
   the cloud Xeon) and found that umap-learn 0.5.7 does not compute its cosine
   distances through BLAS (`umap_.py` l. 1881, 2550 to 2555). Agree on the exact
   claims the paper may make about the causes and the fixes.
3. **Any other point where your decision differs from another reviewer's**
   (for example the frequency control, the lemma control, C2 wording, the
   0.9 threshold). One line each: the point, the final decision you accept.
4. **Check your C1 to C4 wording against the six-model results** and correct
   any statement they no longer support (give the numbers from the JSON files).

Rules as before (sources consulted in this session, numbers from files or
scripts, English, no em dashes). Append a section `## Round 3 consensus` to
your own `reviewer<X>_round3.md`. Do not edit other files; do not commit.
