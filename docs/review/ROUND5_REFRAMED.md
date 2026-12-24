# Round 5: review of the reframed paper (24 December 2026)

Three independent reviewers read the paper after the confirmatory round
(brief: `round5_brief.md`; reports: `reviewers/reviewer{A,B,C}_round5.md`).
Verdicts: A major revision, B minor, C minor. Every finding was checked
against the sources or the result files before it was applied; the decisions
below are the consensus. Commits: `87929c7` (A and C), next commit (B).

## Decisions

| Finding | Decision | Where |
|---|---|---|
| A5.1 Two drafts of the proposal; the "wrongly attributed" sentence is false | **Adopted.** Verified: the PDF draft (Sec. 1.4) states E1 and E2. The author confirmed that no draft was reviewed or approved and chose to keep the frozen design. Both drafts quoted; the drafted-after-the-first-sample fact stated; protocol addendum with GitHub's push time of `22150c9` (09:49:32Z) | DOCS.tex introduction; PROTOCOL.md addendum; AUDIT.md section 13 |
| A5.2 C3 cannot fail on these data | **Adopted.** Verified (UMAP top on M_T and M_C, t-SNE p30 top on AUC in every model of both samples). Stated in the abstract, results and discussion; the earlier reason (trade-off between T and C) withdrawn | DOCS.tex |
| A5.3 / C5 Isomap outside C2; N/4 chosen after the PTB curves | **Adopted.** Isomap best rho_D in 4 and 3 models, best R_NX(108) in 5 and 0; conclusion now says "than t-SNE and UMAP" | DOCS.tex, README |
| A5.4 / C3 "confirmed" overstates partly supported claims | **Adopted.** Replaced by the outcome labels | DOCS.tex, README |
| A5.5 / C1 "half of the exceptions in GPT-2" | **Adopted.** "Four of the six"; now checked | abstract, check_claims.py |
| A5.6 Isomap B_NX intervals on Brown | **Adopted** | DOCS.tex |
| A5.7 / C6 "No comparison uses K > 108" | **Adopted.** "At a single K"; AUC covers every K, 10% of its weight above N/2 | DOCS.tex, README |
| A5.8 / C7 8 of 72 cells decided by < 0.01 | **Adopted** (4 on PTB); counts approximate, labels unchanged | DOCS.tex, PROTOCOL addendum |
| A5.9 jackknife from 50 subsets; intervals conservative; "(McINTOSH)" | **Adopted** | DOCS.tex, update_results.py |
| A5.10 C3 canonical seed; tables without source | **Adopted** (confirmatory, intervals, 2-D seeds) | update_results.py |
| A5.11 timestamps only from the author's machine | **Adopted.** GitHub activity log cited | PROTOCOL addendum, AUDIT |
| C2 exploratory statements read as general; some fail on Brown | **Adopted.** Results sections labelled; new subsection "The exploratory findings on the confirmatory sample" (holding / in part / not holding); discussion made sample-bound | DOCS.tex, README, check_claims.py |
| C4 Brown model comparison not reported | **Adopted.** 16/75 by Q_NX (15 Gemma/BLOOM below), 23 by M_T, 0 by B_NX | DOCS.tex, README |
| C8 "fewer but larger in rank" | **Adopted** with the identity hard intrusions = NK(1 - Q_NX) | DOCS.tex |
| C9 Fig. 5 caption | **Adopted** (rows, band colours, sample, end of the curves) | update_results.py |
| C10 dataset table "Excluded: 432" | **Adopted** (row relabelled: words left out wherever they occur) | update_results.py |
| C11 framing leftovers ("ENSy studies", "ENSy observes", "agree in direction"); reproducibility limitation | **Adopted.** The gamepad and API appendices stay: they document the instrument and are out of the main text | DOCS.tex |
| C12, C13 README and AUDIT leftovers, raw math | **Adopted** (Table IX, 66 layouts, AUDIT matrix rows marked superseded, $K$, $L_2$, $k$-NN; HTML caption uses `<i>K</i>`) | README, AUDIT |
| B5-1 Lee & Verleysen projections | **Adopted** | related-work table |
| B5-2 Liu et al. 2018 (TVCG 24(1) 553-562, doi:10.1109/TVCG.2017.2745141) missing | **Adopted.** Verified on IEEE Xplore and OSTI; row and sentence added | DOCS.tex r63 |
| B5-3 table note claims NotebookLM copies for every paper | **Adopted** | table note |
| B5-4 Brown mapping incomplete (PN) | **Adopted.** The clause "since PTB tags them NN" was not added (not verified) | DOCS.tex |
| B5-5, B5-6, B5-7 Venna & Kaski counts, Kobak & Linderman data and measures, Jo & Choi measures | **Adopted** | related work |
| B5-8 source for prediction vs postdiction | **Adopted.** Nosek et al. 2018, PNAS 115(11) 2600-2606, verified on PMC | DOCS.tex r62 |
| B5-9 Demšar Sec. 3.2.2; jackknife from 50 subsets | **Adopted** | DOCS.tex |

Not verified by anyone this round: the volume and page numbers of r1 and r37
(publisher pages blocked); they are unchanged from earlier rounds.
