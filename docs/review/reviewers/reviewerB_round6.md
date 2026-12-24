# Reviewer B, round 6: citations, literature and definitions

Reviewed: branch `dev`, HEAD `501ea4f` plus the uncommitted working tree
present during the review (other reviewers' fixes were landing; `DOCS.tex`
grew from 2834 to 2905 lines while I read it). Line numbers refer to the
working tree at the end of my review. `docs/check_claims.py`: `0 failed
check(s)`.

Sources: "NB" = NotebookLM notebook `d811b20c-6b4c-4180-b568-69712548f632`,
"NB8" = notebook `8bbb7633-51e1-45ad-9663-b02bcbc67191`, each query in its own
new conversation, run one at a time. Web sources were fetched with WebFetch
(URL given).

## 1. Verdict: minor revision

The bibliography is in good shape: every entry I could check (list in
section 3) has the right authors, title, venue, year, volume and pages, and
the two left open by round 5 (r1, r37) are now confirmed on Crossref. The
formulas of the co-ranking section match Lee and Verleysen 2009 equation by
equation, and the model claims (tying, data, tokens, positions, vocabulary)
match the model reports. One gap matters for an examiner: R_NX, a decision
measure of C2 and C3, is never defined in the paper and has no primary
source, and its area under the curve is cited to a paper whose full text
nobody in this review has read. The rest are small attribution errors
(Hesterberg, the hubness centring, one section number, one page number).
None changes a result.

## 2. Findings

### B6-1 (major): R_NX is used to decide C2 and C3 but is not defined or sourced
- Location: Background, Sec. "The co-ranking framework" (l. 309 to 390, no
  R_NX); Evaluation protocol l. 723 to 724 (AUC cited to r38); C2/C3
  (l. 795 to 799 in the protocol paragraph); `ensy/coranking.py` l. 113
  docstring (also cites the 2015 paper).
- What is wrong: Q_NX, B_NX, M_T, M_C and B_TC are defined with equations
  and sources; R_NX is not. Its definition appears only indirectly
  ("removes the chance agreement K/(N-1) and divides by what remains",
  l. 1462). The AUC_lnK is attributed to Lee, Peluffo-Ordonez and Verleysen
  2015 (r38), but the round-3 audit states that its full text was not read
  (reviewerA_round3.md l. 192: "record and abstract ... (full text not
  read)"), and the Crossref record of r38 (https://api.crossref.org/works/10.1016/j.neucom.2014.12.095)
  has no abstract to confirm it. An examiner will ask where R_NX and the AUC
  come from.
- Evidence: R_NX is Eq. (44), Sec. 5.2, of J. A. Lee, E. Renard, G. Bernard,
  P. Dupont, M. Verleysen, "Type 1 and 2 mixtures of Kullback-Leibler
  divergences as cost functions in dimensionality reduction based on
  similarity preservation", Neurocomputing 112 (2013) 92 to 108
  (https://perso.uclouvain.be/michel.verleysen/papers/neurocomputing13jl.pdf,
  WebFetch): R_NX(K) = ((N-1)Q_NX(K) - K)/(N-1-K), 1 <= K <= N-2, "A value
  of zero for this criterion corresponds to a random embedding". That paper
  does not define the AUC. The AUC is defined in J. A. Lee,
  D. H. Peluffo-Ordonez, M. Verleysen, "Multiscale stochastic neighbor
  embedding: Towards parameter-free dimensionality reduction", ESANN 2014,
  pp. 177 to 182
  (https://www.esann.org/sites/default/files/proceedings/legacy/es2014-64.pdf,
  WebFetch): AUC_logK = (sum_{K=1}^{N-2} R_NX(K)/K)/(sum_{K=1}^{N-2} 1/K),
  "The AUC assesses DR quality at all scales". Both match the code
  (`ensy/coranking.py` l. 91, 124, 126) and the range K = 1 to N-2 used in
  the paper.
- Fix: after Eq. for B_NX add
  "\textbf{Rescaled quality.} \(R_{NX}(K) = \frac{(N-1)\,Q_{NX}(K) - K}{N-1-K}\),
  \(1 \le K \le N-2\) \cite[Eq.~44]{r64}, is 0 for a random layout and 1 for
  perfect agreement of the \(K\)-ary neighbourhoods; its area on a log scale,
  \(\mathrm{AUC}_{\ln K} = \sum_{K=1}^{N-2} R_{NX}(K)/K \,/\, \sum_{K=1}^{N-2} 1/K\)
  \cite{r65}, weights small \(K\) most." Cite r65 (not r38) at l. 724, or
  keep r38 only if someone reads its full text. New entries:
  r64 = Lee, Renard, Bernard, Dupont, Verleysen, Neurocomputing 112,
  pp. 92-108, 2013; r65 = Lee, Peluffo-Ordonez, Verleysen, Proc. ESANN
  2014, Bruges, pp. 177-182. Update the docstring in `coranking.py`.

### B6-2 (minor): Hesterberg does not say percentile ranges are biased inwards "with few replicates"
- Location: Evaluation protocol, l. 767 to 769.
- What is wrong: Hesterberg attributes the narrowness of percentile
  intervals to a small sample size n, not to the number of replicates; the
  replicate count governs Monte Carlo variability.
- Evidence: T. Hesterberg, arXiv:1411.5279 (https://arxiv.org/pdf/1411.5279,
  WebFetch): Sec. 3.2, bootstrap distributions "tend to be too narrow, by a
  factor of" sqrt((n-1)/n); Sec. 5.3, the percentile interval "performs
  poorly in small samples, because of the narrowness bias"; Sec. 3.6,
  "r >= 15000 for simulation variability to have only a small effect on the
  percentile" endpoints, against "r >= 5000 for the t with bootstrap SE".
- Fix: "rather than a percentile range: with 50 replicates the 0.17 % tails
  of a Bonferroni range cannot be read from the replicates, and percentile
  endpoints need far more replicates than a standard error \cite[Sec.~3.6]{r47}."

### B6-3 (minor): the centring is not "as in the hubness literature [r35, r51]"
- Location: l. 2099 to 2100 and l. 2402 to 2404.
- What is wrong: Radovanovic et al. do not centre the data; Suzuki et al.
  centre on the data mean but then use the inner product, explicitly "not
  distance or cosine". ENSy centres and renormalises, then uses the cosine
  (`ensy/experiment.py` l. 155 to 159).
- Evidence: NB, Radovanovic et al. 2010: no centring; Sec. 4.2 relates hubs
  to closeness to the data-set mean. NB, Suzuki et al. 2013, Sec. 1.2:
  centring moves "the origin of the space ... to the data centroid (sample
  mean)", and "we propose to measure the similarity of objects by the inner
  product (not distance or cosine) in the centered feature space".
- Fix (both places): "uses the mean of the 432 words, the data at hand, as
  Suzuki et al.\ do \cite{r51} (who then use the inner product, not the
  cosine); hubs lie close to the data mean \cite[Sec.~4.2]{r35}".

### B6-4 (minor): page of the B_NX quotation not settled; cite the equation
- Location: l. 366, "\cite[p. 1434]{r1}".
- What is wrong: two NB queries on the same PDF gave p. 1435 and p. 1434;
  round 3 (reviewerA_round3.md l. 216) used p. 1435. The page cannot be
  settled here (publisher and author pages blocked to scripts).
- Evidence: NB, Lee and Verleysen 2009: the sentence "Its value is positive
  for intrusive embeddings and negative for extrusive ones" follows Eq. (23)
  directly.
- Fix: "\cite[Eq.~23]{r1}" instead of the page.

### B6-5 (minor): OLMo sequence length cited to the wrong section
- Location: Table `tab:model-training`, l. 525, "2,048 \cite[Sec.~3.1]{r55}".
- Evidence: NB (arXiv 2402.00838): Sec. 3.3 "Data": "we group consecutive
  chunks of 2048 tokens to form training instances"; Sec. 3.1 is the
  distributed-training framework. r55 is the ACL version
  (https://aclanthology.org/2024.acl-long.841/, pp. 15789 to 15809,
  verified); its section numbers were not checked.
- Fix: "Sec.~3.3", after checking the ACL PDF; or note that section numbers
  refer to arXiv:2402.00838.

### B6-6 (minor): Tenney et al. figure is BERT-base
- Location: l. 1348 to 1350.
- Evidence: arXiv:1905.06316 (https://arxiv.org/pdf/1905.06316, WebFetch),
  Table 2, POS, lexical baselines: GPT 88.2, BERT-base 88.4, BERT-large
  88.1; baselines defined in Sec. 4 ("learned subword embeddings" for GPT
  and BERT).
- Fix: "of GPT and BERT-base".

### B6-7 (minor): UMAP quotation without location, and clipped
- Location: l. 298 to 301.
- Evidence: NB8, McInnes et al., Sec. 4.3: "One can interpret the number of
  neighbors n as the local scale at which to approximate the manifold as
  roughly flat".
- Fix: "``the local scale at which to approximate the manifold as roughly
  flat'' \cite[Sec.~4.3]{r9}".

## 3. Checked and correct

Bibliography (how verified):
- r1 Lee & Verleysen 2009, Neurocomputing 72(7-9) 1431-1443: Crossref query
  via WebFetch (DOI 10.1016/j.neucom.2008.12.017) and NB header. Open since
  round 5, now closed.
- r37 Espadoto et al., TVCG 27(3) 2153-2173, 2021: Crossref
  (api.crossref.org/works/10.1109/TVCG.2019.2944182). Open since round 5,
  now closed. Row content (44 techniques, 18 datasets, five scalar measures
  in the text, K = 7, neighbourhood hit in the projection): NB.
- r3 Nonato & Aupetit, TVCG 25(8) 2650-2673, 2019: elmi.hbku.edu.qa record.
- r4 Ethayarajh, EMNLP-IJCNLP 2019, pp. 55-65; r19 Wolf et al., EMNLP demos
  2020, pp. 38-45; r20 Marcus et al., CL 19(2) 313-330; r58 Press & Wolf,
  EACL 2017 vol. 2, pp. 157-163; r55 OLMo, ACL 2024, pp. 15789-15809:
  ACL Anthology pages.
- r12 Chen & Buja, JASA 104(485) 209-219, 2009: ideas.repec.org.
- r13 Lee & Verleysen, JMLR W&CP 4: 21-35: NB header; its swapped U_N/U_X
  names with the same B_NX (Eqs. 11, 14) match the paper's remark.
- r23 Venna & Kaski, Neural Netw. 19(6-7) 889-899: Crossref; quotation "a
  human analyst ... (say 10)" in Sec. 3.3, p. 894 (NB8); Eqs. 14, 15.
- r11 ICANN 2001 pp. 485-491: reference list of r23 (NB8).
- r36 Beyer et al., LNCS 1540, 217-235: Crossref. r41 Martins et al.,
  Comput. Graph. 41, 26-42: Crossref. r42 Sedlmair et al., TVCG 19(12)
  2634-2643: Crossref; "interactive 3D rarely helps" (Tableau Research page).
- r27 Narayan et al., Nat. Biotechnol. 39, 765-774 (issue 6): PMC8195812;
  local radius and correlation of log radii match the text.
- r25 Smelser, Miller, Kobourov, BELIV 2024: NB; arXiv v2 (Nov 2025) still
  prints the high-dimensional sum of squares in the denominator of alpha
  (WebFetch), so the remark at l. 434 to 436 holds for both versions;
  "any desired ordering", Sec. 2.3.
- r26 ZADU, IEEE VIS 2023 short paper, lists "Spearman's rank correlation
  coefficient rho" (arXiv PDF).
- r33 Gao et al., ICLR 2019, narrow cone "with the weight tying trick" (NB).
- r34 Mu & Viswanath: the arXiv PDF prints two authors (the arXiv listing
  adds Suma Bhat); mean of the vocabulary and top D directions, Sec. 2.1.
  The ICLR 2018 venue was not confirmed (OpenReview blocked).
- r35 JMLR 11, 2487-2531; r51 EMNLP 2013, 613-623 (NB).
- r46 McIntosh (arXiv listing: Avery McIntosh, 2016). r47 Hesterberg (above).
- r52 W3C Gamepad is a Working Draft (dated 19 Nov 2026 on w3.org/TR/gamepad).
- r62 Nosek et al.: "Challenge 7: Few a Priori Expectations" contains the
  cross-validation passage ("converts postdictions from the initial dataset
  to predictions for the holdout dataset"), PMC5856500; the new
  \cite[Challenge~7]{r62} at l. 133 and l. 865 is correct.
- r54 Gemma 2 abstract quotation, r59 Ning et al. (GPT-2 Large, LLaMA-7B;
  PCA, UMAP; no faithfulness measure): NB.

Formulas against sources: co-ranking matrix and blocks (r13 Eq. 1, block
definitions); M_T, M_C and G_K (r1 Sec. 3, r23 Eqs. 14, 15); U_N, U_X Eq. 22,
B_NX Eq. 23, U_P Eq. 24, Q_NX and LCMC Eq. 25, B_TC Eq. 27 (r1, NB);
R_NX(N-2) = 1 - (N-1)m/(N(N-2)) re-derived by hand; the 10 % and 1 % AUC
weights above N/2 and from K = 400 re-derived (H_430 approx. 6.64).

Methods: Isomap note 19 (NB8); t-SNE perplexity quotation (verified in
round 3); Kobak & Linderman (round 5).

Models: tying stated in Qwen Table 1, Gemma Sec. "Model Architecture", OLMo
Table 1, BLOOM Table 3, SmolLM2 Table 6 with Sec. 6 ("share the same
architecture as SmolLM2-1.7B"); GPT-2 report silent on tying and positions;
WebText 8 M documents, 40 GB (Sec. 2.1), context 1,024 (Sec. 2.3); Gemma 3 T
tokens, 8,192 context, vocabulary 256,128 (Table 1), 1.98 B non-embedding
parameters (Table 2); Qwen 4,096 then 32,768 (Sec. 3.3), RoPE (Sec. 2);
OLMo RoPE and vocabulary 50,280/50,304 (Sec. 2.1); BLOOM embedding
LayerNorm and ALiBi (Sec. 3.2.3), 341 B tokens, 2,048 (Table 3). All NB.

Not verified: the full text of r38; the ICLR venue of r34; the ACL section
numbers of r55; the printed page of the B_NX quotation (B6-4).
