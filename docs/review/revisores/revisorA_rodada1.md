# Revisão por pares, Revisor A (rodada 1)

**Especialidade:** avaliação de qualidade de redução de dimensionalidade (co-ranking, T&C, LCMC, R_NX, stress, correlação de distâncias, densidade) e os algoritmos PCA, t-SNE, UMAP e Isomap.

**Material revisado:** `/home/claude/ensy/docs/DOCS.tex` (commit c9be343, branch `production`), `ensy/coranking.py`, `ensy/quality.py`, `ensy/projection.py`, `ensy/experiment.py`, `tests/test_coranking.py`, `tests/test_quality.py`, `results/main_c2416895b599.json`, `results/sensitivity_c2416895b599.json`, embeddings em `/mnt/user-data/uploads/embeddings/*.npy` e layouts canônicos em `/mnt/user-data/uploads/embeddings/layouts-f49da0f/layouts_*.npz`.

---

## 1. Resumo do trabalho

O ENSy projeta para 3D as matrizes de *input embeddings* estáticas de Qwen 2.5 0.5B, Gemma 2 2B, GPT-2 e BERT base, restritas a 438 palavras do Penn Treebank (146 substantivos, 146 verbos, 146 palavras funcionais), com PCA, t-SNE (perplexidades 5 e 30), UMAP e Isomap. A fidelidade é medida pelo arcabouço de co-ranking de Lee e Verleysen (M_T, M_C, Q_NX, B_NX, B_TC e uma decomposição exata B_NX,i por token), complementado por Silhouette, Davies-Bouldin, stress normalizado por escala (SNS), correlação de Spearman das distâncias (ρ_D) e correlação de densidade local (r_dens). Os resultados principais são: o sinal de B_NX do t-SNE depende da perplexidade; toda projeção infla a separação das categorias; e nenhuma técnica vence em todas as medidas. O trabalho inclui um visualizador WebGL e um pipeline reprodutível.

## 2. Pontos fortes

1. **Implementação do co-ranking correta e bem validada.** Conferi `coranking.py` linha a linha contra a fonte primária (Lee e Verleysen 2009, Eqs. 9, 22 a 27) e contra a versão de conferência de 2008: definição de Q, blocos LT/UT/LL/UR, G_K para K < N/2 e K ≥ N/2, U_N sobre LT_K, U_X sobre UT_K, B_NX = U_X − U_N, B_TC = M_C − M_T, Q_NX, LCMC e R_NX estão corretos. A observação de que a versão de 2008 troca os nomes U_N/U_X mas produz o mesmo B_NX está correta (verifiquei nas duas fontes).
2. **A explicação do sinal de B_NX é correta e didática** (DOCS.tex l. 258 a 262): uma intrusão dura no posto l ≤ K empurra os vizinhos de postos l..K−1 um posto para baixo, gerando exatamente K − l extrusões brandas. Conferi algebricamente e pelo teste `test_hard_intrusion_shows_up_as_mild_extrusions`.
3. **Casos sintéticos por permutação de postos** (e não por movimento de pontos) são a forma certa de testar a aritmética dos triângulos; as âncoras de sinal (esfera esmagada vs. rasgada) com B_TC independente são um bom controle.
4. **Correção do α\* de Smelser et al.** está certa: o preprint imprime Σd² (distâncias originais) no denominador, o que não minimiza o resíduo; o teste `test_optimal_alpha_minimises_normalised_stress` demonstra isso numericamente.
5. **Reprodutibilidade de fato verificável.** Reproduzi PCA, t-SNE (p=5 e p=30) e Isomap do resultado canônico com diferença máxima de 1,06×10⁻⁶ em todas as métricas (ver Seção 4). A seção de limitações sobre AVX-512, threads e UMAP é honesta e rara em trabalhos deste nível.
6. **O achado central sobre t-SNE é robusto.** O padrão "B_NX > 0 em p=5 (exceto BERT) e B_NX < 0 em p=30" se mantém com 5 sementes (Tabela de sensibilidade) e, no meu teste, também ao trocar a métrica de entrada de cosseno para euclidiana (Problema 3).

---

## 3. Problemas

### Problema 1. O SNS é praticamente não informativo nestes dados, e a conclusão "UMAP preserva a ordem, mas não as proporções" (H3) é um artefato

- **Categoria:** erro metodológico. **Prioridade:** alta.
- **Trechos:** Resumo, DOCS.tex l. 74 a 76 ("keeps the rank order of distances better than t-SNE in three of the four models, but not their proportions"); Seção II-E, l. 308 a 328 (definição e justificativa do SNS); Discussão, l. 926 ("t-SNE at perplexity 30 has the lowest stress in every model") e l. 936 a 941 ("its scale-normalised stress is higher than t-SNE's in all four. UMAP preserves the order of large distances somewhat better, not their proportions"); Tabela `tab:scope`, coluna SNS; `ensy/quality.py` l. 56 a 81.
- **Explicação.** Com o α\* ótimo, o SNS tem forma fechada: SNS = √(1 − c²), onde c = (d·δ)/(‖d‖‖δ‖) é o cosseno (correlação **não centrada**) entre o vetor das N(N−1)/2 distâncias originais d e o das projetadas δ. Conferi numericamente: a identidade bate em todas as 20 configurações até a 3ª casa. Nos quatro modelos, as distâncias originais (cordas na esfera unitária) estão fortemente concentradas: coeficiente de variação de d = 0,036 (Qwen), 0,051 (GPT-2), 0,052 (Gemma), 0,058 (BERT). Quando d é quase constante, c ≈ 1/√(1 + CV_δ²), e portanto **SNS ≈ CV_δ/√(1 + CV_δ²)**: o SNS mede essencialmente quão uniformes são as distâncias **projetadas**, não se elas acompanham as originais. Evidências que calculei:
  - Um layout de "distâncias constantes" (não realizável em 3D, mas é o limite da métrica) teria SNS = 0,036 a 0,058, muito melhor que qualquer projeção real.
  - Projeção ortogonal **aleatória** para 3D (20 repetições): SNS = 0,386 a 0,388 (DP ≤ 0,006). Pontos i.i.d. gaussianos 3D, **sem qualquer relação com os dados**: SNS = 0,391 a 0,397. Pontos i.i.d. uniformes numa bola: SNS = 0,346 a 0,350.
  - As projeções do artigo têm SNS = 0,332 a 0,490. Ou seja: o t-SNE p=30 (0,332 a 0,349) empata com uma **bola aleatória uniforme**, e UMAP (0,404 a 0,472), PCA (0,390 a 0,432) e Isomap (0,375 a 0,490) ficam **iguais ou piores que layouts aleatórios**. A própria legenda da Fig. `fig:projections-gemma` descreve o t-SNE p=30 como "an evenly filled ball", o que explica o "melhor" SNS.
  - A ordem do SNS dentro de cada modelo segue a ordem do CV das distâncias projetadas com Spearman 0,90 (Qwen, GPT-2, Gemma) e 1,00 (BERT).
  - Em contraste, ρ_D é informativo: projeção aleatória dá ρ_D = 0,058 a 0,106, contra 0,25 a 0,76 nas projeções.
  - A afirmação "não as proporções" é diretamente contrariada por uma medida de proporção invariante a escala e deslocamento: a correlação de **Pearson** das distâncias (a medida de Becht et al. usada por Kobak e Linderman, e a `pr` do ZADU) dá UMAP > t-SNE p=30 em Qwen (0,424 vs 0,412), Gemma (0,577 vs 0,527) e BERT (0,521 vs 0,440), e o inverso só em GPT-2 (0,376 vs 0,523), exatamente o mesmo padrão do Spearman. Linha de base aleatória de Pearson: 0,079 a 0,124.
  - O SNS também é instável entre sementes: t-SNE p=5 tem SNS = 0,419 ± 0,112 (Gemma) e 0,500 ± 0,092 (BERT) em `sensitivity_c2416895b599.json`, porque uma única palavra ejetada (o artefato descrito em l. 886 a 889) domina a soma de quadrados. Com métrica euclidiana, o SNS do BERT t-SNE p=5 vai a 0,777 na mesma semente.
- **Fontes consultadas:** Smelser, Miller, Kobourov, arXiv:2408.07724, https://arxiv.org/pdf/2408.07724 (Sec. 3.2.3, Eq. 4; o artigo usa um layout aleatório RND como referência e **não** afirma que SNS ∈ [0,1]); Kobak e Linderman, "Initialization is critical...", https://dkobak.github.io/pdfs/kobak2021initialization.pdf (estrutura global medida pela correlação de Pearson das distâncias par a par); lista de medidas do ZADU, https://hyeonword.com/zadu/measures/ (`pr`, `srho`, `sn_stress`).
- **Correção proposta.**
  1. Não usar o SNS para decidir H3. Substituir, no Resumo, "but not their proportions" por: "and the linear correlation of the distances agrees in the same three models; the scale-normalised stress is not informative here, because the original distances are concentrated (coefficient of variation below 0.06) and random layouts reach the same stress."
  2. Na Discussão (l. 936 a 941), substituir o trecho de H3 por: "*H3 is partly supported*: UMAP keeps both the rank order (ρ_D) and the linear correlation (r_D) of the pairwise distances better than t-SNE at perplexity 30 in three models, but not in GPT-2. The scale-normalised stress cannot decide the question on these data: since the original distances are almost constant (CV 0.04 to 0.06), SNS ≈ CV_δ/√(1+CV_δ²) rewards layouts with uniform distances, and a random uniform ball (SNS ≈ 0.35) scores as well as t-SNE at perplexity 30."
  3. Na Seção II-E, acrescentar a identidade SNS = √(1 − c²) (ela também justifica o intervalo [0,1], que hoje é afirmado sem demonstração na l. 321) e uma frase sobre concentração de distâncias.
  4. Código: acrescentar a Pearson e uma linha de base aleatória em `quality.global_structure`:
     ```python
     from scipy.stats import pearsonr
     ...
     out["distance_pearson"] = float(pearsonr(d_high, d_low).statistic)
     out["distance_cv_low"] = float(d_low.std() / d_low.mean())

     def random_projection_baseline(X, n_rep=20, seed=0, dim=3):
         """Same measures for random orthonormal projections of X (null reference)."""
         rng = np.random.default_rng(seed)
         rows = []
         for _ in range(n_rep):
             R, _ = np.linalg.qr(rng.normal(size=(X.shape[1], dim)))
             rows.append(global_structure(X, X @ R))
         return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
                 for k in rows[0]}
     ```
     e reportar a linha de base na Tabela `tab:scope` (uma linha "random orthogonal projection" por modelo).

### Problema 2. "GPT-2 has the most faithful t-SNE and UMAP projections" só vale para M_T; pelo critério global do próprio arcabouço (Q_NX) é falso

- **Categoria:** erro (afirmação do Resumo não sustentada). **Prioridade:** alta.
- **Trechos:** Resumo, l. 70 a 72 ("GPT-2 has the most faithful t-SNE and UMAP projections and BERT, with the same 768 dimensions, the least"); Discussão, l. 906 a 913.
- **Explicação.** Lee e Verleysen (2009) propõem Q_NX como a medida de qualidade global ("overall quality") e B_NX como o indicador de comportamento; M_T sozinho mede apenas intrusões duras. Pela Tabela `tab:main` e pela sensibilidade (5 sementes, K=10):
  - t-SNE p=5: Q_NX Qwen 0,482 ± 0,002 > GPT-2 0,453 ± 0,007; M_C Gemma 0,907 (semente 42) > GPT-2 0,898.
  - UMAP: Q_NX Qwen 0,491 ± 0,004 > GPT-2 0,476 ± 0,002.
  - Só no t-SNE p=30 GPT-2 lidera também em Q_NX (0,493 ± 0,003).
  As diferenças em Q_NX excedem várias vezes o DP entre sementes, então não é ruído: o "modelo mais fiel" muda com a medida. A parte "BERT the least" se sustenta melhor (menor Q_NX no p=30 e UMAP; no p=5, Gemma 0,435 e BERT 0,429 ficam a 2 DP).
- **Fonte:** Lee e Verleysen 2009, https://perso.uclouvain.be/michel.verleysen/papers/neurocomputing09jl.pdf (Eqs. 22 a 25, p. 1434; Q_NX como qualidade global).
- **Correção proposta.** Resumo: "Third, faithfulness differs between models independently of dimension: by trustworthiness, GPT-2 has the most faithful t-SNE and UMAP projections and BERT, with the same 768 dimensions, the least; by the overall quality Q_NX, Qwen leads under t-SNE (perplexity 5) and UMAP, and BERT remains among the least faithful." Discussão: trocar "has the highest trustworthiness" por uma frase que cite as duas medidas e diga explicitamente que o ordenamento entre modelos depende da medida, o que reforça H1.

### Problema 3. O uso de `metric="cosine"` dentro do t-SNE e do Isomap não é neutro, ao contrário do que sugere a Seção II-A

- **Categoria:** fragilidade metodológica. **Prioridade:** média-alta.
- **Trechos:** DOCS.tex l. 168 a 173 ("the neighbour ranks used by every metric below are identical whichever of the two metrics is used"); Tabela `tab:projection-parameters`, l. 464 e 468 ("cosine"); `ensy/projection.py` l. 21 a 33.
- **Explicação.** A equivalência cosseno/euclidiana após normalização vale para **postos** (portanto para as métricas de avaliação), mas os algoritmos de projeção consomem **valores** de distância, e 1 − cos θ = ‖û − v̂‖²/2 (quadrado da corda).
  - **t-SNE:** no scikit-learn 1.6.1 instalado (`sklearn/manifold/_t_sne.py`, l. 957 a 958 no ramo exato e l. 1009 a 1015 no Barnes-Hut), qualquer métrica não euclidiana é **elevada ao quadrado** antes do núcleo gaussiano. Com cosseno, o núcleo de entrada vira exp(−(‖û−v̂‖²/2)²/2σ²) = exp(−‖û−v̂‖⁴/8σ²), que não é o núcleo gaussiano em distância euclidiana da Eq. 1 de van der Maaten e Hinton. O próprio código da biblioteca comenta: "the method was derived using the euclidean method as in the input space. Not sure of the implication of using a different metric."
  - **Isomap:** o grafo k-NN recebe pesos 1 − cos = corda²/2 e as geodésicas viram somas de quadrados de cordas; como (a+b)² ≥ a²+b², caminhos com muitos saltos curtos são favorecidos, e a estimativa deixa de aproximar a distância geodésica que justifica o método.
  - **Efeito medido** (mesma semente 42, K=10, métrica euclidiana em vez de cosseno sobre os mesmos vetores L2-normalizados): o B_NX do Isomap **troca de sinal** em Gemma (+0,012 → −0,008) e BERT (+0,012 → −0,004) e cai de +0,028 para +0,006 no Qwen; o B_TC do t-SNE p=30 troca de sinal em Qwen, Gemma e BERT; M_C do Gemma t-SNE p=30 cai de 0,909 para 0,874. O padrão principal de B_NX do t-SNE (positivo em p=5 exceto BERT, negativo em p=30) **se mantém**, o que é uma boa notícia para o achado central.
- **Fontes:** van der Maaten e Hinton 2008, https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf (Eq. 1, p. 2581: Gaussiana sobre ‖x_i − x_j‖²); código-fonte do scikit-learn 1.6.1 instalado em `/home/claude/venv/lib/python3*/site-packages/sklearn/manifold/_t_sne.py` (lido localmente). A afirmação sobre a construção geodésica de Tenenbaum et al. (Science 2000) é dedução minha; **não verifiquei** o texto do artigo (paywall).
- **Correção proposta.** Opção preferida: usar `metric="euclidean"` em t-SNE e Isomap sobre os vetores já L2-normalizados (mesmos postos, núcleo e geodésicas canônicos) e manter cosseno no UMAP, ou euclidiana em todos por uniformidade. Opção mínima: manter a configuração e (a) trocar a frase da l. 171 a 173 por "As a consequence, the neighbour ranks used by every metric below are identical whichever of the two metrics is used in the original space; the projection algorithms, however, consume distance values, and with `metric="cosine"` scikit-learn's t-SNE squares 1 − cos θ and Isomap sums it along graph paths, which is not equivalent to the Euclidean versions."; (b) reportar a robustez à métrica numa tabela curta e (c) não interpretar o sinal de B_NX do Isomap (l. 904 e Tabela `tab:main`), que não é robusto.

### Problema 4. Afirmações comparativas que não sobrevivem à dispersão entre sementes, e o SNS/r_dens ausentes da análise de sensibilidade

- **Categoria:** fragilidade. **Prioridade:** média.
- **Trechos:** l. 899 a 900 ("UMAP reaches the highest trustworthiness in every model"); l. 492 a 494 (o protocolo diz que H3 compara SNS e ρ_D "against the seed-to-seed spread"); Tabela `tab:sensitivity` (não tem SNS nem r_dens); Resumo l. 75 ("better than t-SNE in three of the four models", sem dizer qual perplexidade).
- **Explicação.** Em GPT-2, M_T do UMAP = 0,917 ± 0,003 e do t-SNE p=30 = 0,915 ± 0,003: indistinguíveis. O protocolo promete comparar H3 contra a dispersão das sementes, mas a tabela de sensibilidade não mostra SNS nem r_dens, embora o JSON os contenha (SNS do t-SNE p=5 com DP de até 0,112). Para ρ_D em GPT-2, UMAP 0,347 ± 0,031 vs t-SNE p=5 0,354 ± 0,021 também é empate. O Resumo diz "better than t-SNE in three of the four models", mas isso só vale contra p=30; contra p=5 seria "quatro de quatro" pela semente 42, e um empate em GPT-2 pelas sementes.
- **Fonte:** dados do próprio trabalho (`results/sensitivity_c2416895b599.json`).
- **Correção proposta.** (a) Acrescentar à Tabela `tab:sensitivity` as colunas Q_NX, SNS (ou o substituto do Problema 1) e r_dens(10). (b) Adotar uma regra explícita, por exemplo: "a difference is reported as an ordering only when the two means differ by more than twice the larger SD", e aplicá-la ao texto. (c) l. 899: "UMAP reaches the highest trustworthiness in every model, tied with t-SNE at perplexity 30 in GPT-2 (0.917 ± 0.003 vs 0.915 ± 0.003)". (d) Resumo: "better than t-SNE at perplexity 30 in three of the four models".

### Problema 5. O sinal de r_dens do PCA depende da escolha do conjunto de vizinhos; documentar a escolha e a sensibilidade

- **Categoria:** fragilidade. **Prioridade:** média.
- **Trechos:** Seção II-E, l. 330 a 343; Discussão, l. 943 a 951 ("PCA inverts local density"); `ensy/quality.py` l. 106 a 143.
- **Explicação.** O ENSy calcula R_K^Y com os K vizinhos **do espaço projetado**. Isso é coerente com o densMAP, em que o raio no embedding usa pesos do próprio embedding (Q_ij, ou um núcleo P′ calibrado no embedding). Conferi a afirmação sobre o Qwen: as palavras funcionais são a categoria mais densa no espaço original (média de log R = 0,324 contra 0,437 dos substantivos) e a mais esparsa no PCA (−4,73 contra −6,36), e a correlação também é negativa **dentro** de cada categoria (−0,10 a −0,36), então não se trata só de um efeito entre categorias. Porém, se o raio projetado for medido sobre os **vizinhos originais** de cada ponto (a variante "quanto os vizinhos verdadeiros se espalharam"), a correlação do PCA vira +0,03 (Qwen), +0,13 (GPT-2), +0,16 (Gemma), +0,69 (BERT), e a do Isomap sobe de 0,17 para 0,65 no Qwen. As duas variantes respondem a perguntas diferentes: densidade aparente na figura vs. dispersão dos vizinhos verdadeiros. A frase "regions that are dense in the original space are sparse in the PCA projection" vale para a primeira. Além disso, o densMAP reporta R² (Pearson ao quadrado); o ENSy reporta r para manter o sinal, o que é melhor, mas isso só aparece no docstring, não no artigo.
- **Fonte:** Narayan, Berger, Cho, preprint bioRxiv do densMAP, https://www.biorxiv.org/content/10.1101/2020.05.12.077776v1.full (R_e com pesos do embedding; "Pearson correlation coefficient (R²) between log R ...").
- **Correção proposta.** Na l. 341 a 343, acrescentar: "R_K^Y uses the K nearest neighbours in the projection, as densMAP uses the embedding's own affinities, so r_dens compares the apparent density of the picture with the original density. densMAP reports R²; ENSy reports r to keep the sign." Na l. 943, qualificar: "PCA inverts the apparent local density...", e informar numa nota que com os vizinhos originais a correlação do PCA fica entre +0,03 e +0,69.

### Problema 6. Faltam R_NX(K) e AUC sobre toda a faixa de K, que o código já calcula e que testam H3 sem depender de escala

- **Categoria:** sugestão. **Prioridade:** média.
- **Trechos:** l. 479 a 482 (K ∈ {5, 10, 15, 20} "presented as curves"); `ensy/coranking.py` l. 90 a 91 (R_NX calculado e nunca reportado).
- **Explicação.** Quatro valores de K entre 1% e 5% de N não formam uma curva, e o arcabouço de co-ranking é justamente a ferramenta que responde a "estrutura global" sem as ambiguidades de escala do Problema 1: basta olhar K grande. R_NX(K) = ((N−1)Q_NX − K)/(N−1−K) remove a linha de base aleatória K/(N−1) (0 = aleatório, 1 = perfeito) e AUC_lnK = Σ_K R_NX(K)/K ÷ Σ_K 1/K resume a curva. Calculei, com os layouts canônicos (incluindo UMAP):
  - AUC_lnK: t-SNE p=30 é o maior nos quatro modelos (0,448 a 0,507), t-SNE p=5 vem em segundo (0,439 a 0,478), UMAP 0,360 a 0,381, PCA e Isomap 0,198 a 0,273.
  - R_NX(100): UMAP > t-SNE p=30 nos quatro modelos, por margens pequenas (Qwen 0,344 vs 0,323; GPT-2 0,394 vs 0,386; Gemma 0,421 vs 0,412; BERT 0,310 vs 0,305). R_NX(200): UMAP > t-SNE p=30 em três (não em GPT-2: 0,259 vs 0,342); em Gemma e BERT, Isomap e PCA são os melhores em K=200 (Gemma Isomap 0,547; BERT PCA 0,466).
  Isso dá a H3 uma leitura rank-based, coerente com ρ_D, e mostra que a resposta depende da escala K, o que é exatamente o ponto de H1.
- **Fontes:** Kraemer, Reichstein, Mahecha, "dimRed and coRanking", R Journal 2018, https://journal.r-project.org/archive/2018/RJ-2018-039/RJ-2018-039.pdf (Eqs. 14, 15, 18, 19; R_NX atribuído a Lee et al. 2013); Lee e Verleysen 2009 (link acima), que recomendam ler as curvas sobre uma faixa ampla de K.
- **Correção proposta.** Acrescentar uma figura com R_NX(K) para K = 1..N−2 em eixo logarítmico (uma por modelo) e uma coluna AUC_lnK na Tabela `tab:main`; no protocolo, definir H3 também como "R_NX(K) for K ≥ N/4". O `server` já calcula até K=50; para a figura basta um laço sobre `metrics_from_q(Q, K)`.

### Problema 7. Faltam linhas de base nulas para todas as medidas

- **Categoria:** sugestão (que fortalece afirmações existentes). **Prioridade:** média.
- **Trechos:** l. 891 a 897 ("Projections inflate category separation"); Tabelas `tab:main` e `tab:scope`.
- **Explicação.** Uma banca perguntará se a "inflação" da Silhouette não seria um efeito trivial de reduzir a dimensão (concentração de distâncias em alta dimensão). Calculei projeções ortogonais aleatórias para 3D (20 por modelo): Silhouette = −0,009 a −0,018 e DB = 7,2 a 9,4, isto é, **piores** que no espaço original (Silhouette 0,025 a 0,048; DB 5,5 a 7,2). Portanto a inflação **não** é efeito de dimensão; ela vem das direções escolhidas pelos algoritmos. Isso reforça a conclusão dos autores e deveria estar no artigo. A mesma linha de base qualifica o B_NX: projeções aleatórias têm B_NX(10) = +0,006 a +0,009 (DP 0,002 a 0,004), Q_NX ≈ 0,05 e M_T ≈ 0,55. Valores reportados como Gemma UMAP (+0,005), GPT-2 Isomap (+0,008) e Gemma/BERT Isomap (+0,012) são da mesma ordem que o de uma projeção sem estrutura, e não deveriam ser lidos como "intrusivos".
- **Fonte:** Smelser et al. (link acima) usam um layout aleatório como referência pelo mesmo motivo.
- **Correção proposta.** Acrescentar uma linha "random orthogonal projection (mean ± SD of 20)" por modelo nas Tabelas `tab:main` e `tab:scope`, e na Discussão: "A random orthogonal projection to three dimensions lowers the Silhouette below its original-space value (−0.01 to −0.02), so the inflation is produced by the algorithms' choice of directions, not by the reduction in dimension." Também declarar que |B_NX| ≲ 0,01 é indistinguível de uma projeção aleatória.

### Problema 8. Silhouette do espaço original com métrica diferente da projeção

- **Categoria:** fragilidade. **Prioridade:** média-baixa.
- **Trechos:** l. 296 a 297 ("Silhouette with the cosine metric, DB with the Euclidean distance on the unit sphere"); Tabela `tab:highdim`; `ensy/experiment.py` l. 135.
- **Explicação.** A Silhouette usa valores de distância, não postos; logo a equivalência cosseno/euclidiana não se aplica. 1 − cos = corda²/2, e a Silhouette com cosseno é a Silhouette sobre a corda ao quadrado. A comparação "original vs projetado" (l. 891 a 894) mistura cosseno (original) com euclidiana (projeção). Com a corda euclidiana, a Silhouette original é ainda menor: 0,016 (Qwen), 0,026 (GPT-2), 0,023 (Gemma), 0,014 (BERT). A conclusão não muda, mas a comparação fica coerente, e o DB já é euclidiano.
- **Fonte:** cálculo próprio com `sklearn.metrics.silhouette_score`.
- **Correção proposta.** Reportar a Silhouette original com `metric="euclidean"` (corda) como valor principal e o cosseno entre parênteses; atualizar "Silhouette 0.025--0.048" na l. 892 para "0.014 to 0.026 (Euclidean chord; 0.025 to 0.048 with cosine)".

### Problema 9. H1 é quase infalsificável como formulada

- **Categoria:** fragilidade. **Prioridade:** baixa-média.
- **Trechos:** l. 111 a 112 e l. 490 a 491 ("H1 holds if no configuration is best on every measure").
- **Explicação.** Com sete medidas que capturam propriedades sabidamente conflitantes (vizinhança local, separação, distâncias globais, densidade), a chance de uma única configuração vencer em todas é desprezível; a "confirmação" de H1 é pouco informativa. Uma banca vai apontar isso.
- **Correção proposta.** Reformular H1 de forma testável, por exemplo: "the ranking of the five configurations by neighbourhood preservation (Q_NX at K=10) differs from their ranking by global structure (ρ_D) in every model", medida por Kendall τ entre os dois ordenamentos, com o resultado reportado (e, se possível, comparado à dispersão das sementes). Ou assumir explicitamente que H1 é uma hipótese descritiva.

### Problema 10. Inicialização como confundidor de H3 e parâmetros "escritos por extenso" incompletos

- **Categoria:** sugestão / redação. **Prioridade:** baixa-média.
- **Trechos:** l. 449 a 451 ("library defaults are written out"); Tabela `tab:projection-parameters`; `projection.py` l. 31 a 32.
- **Explicação.** O t-SNE usa inicialização PCA e o UMAP usa, por padrão, inicialização espectral (Laplacian eigenmaps), que não está escrita na tabela nem em `PARAMS`. Kobak e Linderman mostram que a suposta vantagem global do UMAP sobre o t-SNE é atribuível à inicialização; o próprio artigo do UMAP (Sec. 6) reconhece isso. Como os dois usam inicializações informativas aqui, isso é defensável, mas deve ser dito ao discutir H3. Também faltam na tabela: `init`, `n_epochs`, `spread`, `negative_sample_rate` do UMAP; `early_exaggeration=12` do t-SNE (está no código, não na tabela); `path_method` e `eigen_solver` do Isomap.
- **Fontes:** Kobak e Linderman (link acima); McInnes, Healy, Melville, arXiv:1802.03426, https://arxiv.org/pdf/1802.03426 (Secs. 4.3, 5.1, 6).
- **Correção proposta.** Acrescentar `"init": "spectral"` (e os demais) em `PARAMS["umap"]` e na tabela; na Discussão de H3: "Both methods start from an informative initialisation (PCA for t-SNE, spectral for UMAP), which Kobak and Linderman identify as the main source of differences in global structure between them."

### Problema 11. A decomposição B_NX,i é só por linha; a interpretação "contribution of the token" é parcial

- **Categoria:** sugestão. **Prioridade:** baixa.
- **Trechos:** l. 266 a 280; l. 589 a 599; `coranking.py` l. 110 a 122.
- **Explicação.** B_NX,i contabiliza os eventos na vizinhança **do ponto i** (i como consulta). Um token que é intruso em muitas vizinhanças alheias (um *hub* da projeção) não aparece no próprio B_NX,i. Como Q = Σ_j q^(·,j) também se decompõe exatamente por coluna (j como vizinho), existe uma segunda decomposição exata, igualmente barata.
- **Correção proposta.** Trocar "the token's net contribution to intrusive or extrusive behaviour" por "the intrusive or extrusive behaviour of the token's own neighbourhood"; opcionalmente, oferecer no visualizador a contagem de vezes em que o token é falso vizinho (coluna de LL_K), que é o que o usuário costuma procurar visualmente.

### Problema 12. Redação e precisão de citações

- **Categoria:** redação. **Prioridade:** baixa.
  1. **l. 308, "Normalised (Kruskal) stress".** Kruskal (1964) é associado ao stress **não métrico** e o stress-1 de Kruskal normaliza pelas distâncias do layout, não pelas originais. Smelser et al. dizem que o stress normalizado é "perhaps often confused" com o stress não métrico de Kruskal, e o ZADU cita Kruskal só para `nm_stress`. Corrigir para "Normalised stress \cite{r25}". Fontes: https://arxiv.org/pdf/2408.07724 e https://hyeonword.com/zadu/measures/.
  2. **l. 185 a 186, citação de van der Maaten e Hinton.** O texto original é "typical values are between 5 and 50" (p. 2582); entre aspas, a frase deve ser literal. Fonte: https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf.
  3. **l. 513 a 515, "to 10⁻¹² for every K".** O teste cobre K ∈ {5, 10, 15, 20} numa nuvem sintética euclidiana; escrever "for K ∈ {5, 10, 15, 20} on a synthetic cloud".
  4. **l. 945 a 948.** O parágrafo fala do **Qwen** ("In Qwen, function words form the densest region...") e remete à Fig. `fig:projections-gemma`, que mostra o **Gemma 2**. Conferi que a inversão também ocorre no Gemma (funcionais: log R original 0,183, a mais densa; no PCA −4,91, a mais esparsa), então basta dizer "as in Gemma 2 (Fig. ...)" ou apontar a animação do Qwen.
  5. **Isomap.** Informar que o grafo k-NN foi conexo nos quatro modelos (N_evaluated = 438 em todas as linhas do JSON, nenhuma palavra removida); hoje o leitor fica sem saber se a política de componente gigante teve efeito.
  6. **l. 482 a 483, citação de Venna e Kaski 2006, p. 894.** Confirmei a frase literal ("a human analyst usually looks at a handful (say 10) data points around it") na versão preprint em https://research.cs.aalto.fi/pml/papers/wsom05-nn.pdf; o número da página no periódico **não verificado**.
  7. **l. 197, "[note 19]" de Tenenbaum et al.:** **não verificado** (paywall).
  8. Acrescentar DOIs onde faltam: r1 (10.1016/j.neucom.2008.12.017), r8, r10, r11, r12, por padrão IEEE.

---

## 4. Verificações executadas

Todos os scripts estão em `/tmp/revA/` (fora do repositório; nada em `/home/claude/ensy` foi alterado). Python: `/home/claude/venv/bin/python -I`.

1. **Testes do repositório:** `pytest tests/test_coranking.py tests/test_quality.py` → 38 passed.
2. **Revisão de código vs. fonte primária:** `coranking.py` (rank_matrix, coranking_matrix, _blocks, _g_k, metrics_from_q, local_b_nx) e `quality.py` (scale_normalised_stress, global_structure, local_radius, local_density) conferidos contra Lee e Verleysen 2009 (Eqs. 9, 22 a 27), Lee e Verleysen 2008 (FSDM), Venna e Kaski (Eq. 14 do preprint), Smelser et al. (Sec. 3.2.3) e o densMAP. Sem erro de implementação encontrado. Conferi à mão: promoção do posto m para 1 → B_NX,i = (m−2)/K; |B_NX,i| ≤ (K−1)/K; intrusão dura no posto l gera K−l extrusões brandas.
3. **Reprodução do resultado canônico** (`/tmp/revA/recompute.py`): `experiment.run_config` sobre os `.npy` L2-normalizados, comparando M_T, M_C, Q_NX, B_NX, B_TC (K=5,10,15,20), SNS, ρ_D, DB e Silhouette com `results/main_c2416895b599.json`. Diferença máxima: PCA ≤ 4,4×10⁻¹⁶; t-SNE p=5 e p=30 ≤ 5,6×10⁻¹⁷; Isomap ≤ 1,06×10⁻⁶; UMAP 3,1×10⁻² a 5,1×10⁻² (esperado nesta máquina com AVX-512). Os layouts em `layouts-f49da0f/*.npz` reproduzem as métricas canônicas, inclusive do UMAP, e foram usados nas análises seguintes.
4. **Identidade e linhas de base do SNS** (`analysis.py`, `sns2.py`): SNS = √(1−c²) confirmado nas 20 configurações; CV das distâncias originais 0,036 a 0,058; SNS de distâncias constantes 0,036 a 0,058; projeção ortogonal aleatória 0,386 a 0,388; gaussiana i.i.d. 0,391 a 0,397; bola uniforme i.i.d. 0,346 a 0,350; Spearman(SNS, CV_δ) por modelo 0,90 a 1,00; Pearson das distâncias por configuração e linha de base aleatória 0,079 a 0,124.
5. **Linhas de base aleatórias** (20 projeções ortogonais por modelo): ρ_D 0,058 a 0,106; Silhouette −0,009 a −0,018; DB 7,2 a 9,4; M_T 0,55 a 0,57; Q_NX 0,046 a 0,055; B_NX +0,006 a +0,009; r_dens 0,01 a 0,09.
6. **R_NX(K) e AUC_lnK** para K = 1..436 com os layouts canônicos (valores no Problema 6).
7. **Densidade:** r_dens com vizinhos do próprio espaço (reproduz o canônico) vs. vizinhos originais (Problema 5); log R médio por categoria no Qwen e no Gemma, original vs PCA, e correlação dentro de cada categoria.
8. **Robustez à métrica de entrada** (`metric.py`): t-SNE p=5, p=30 e Isomap com `metric="euclidean"` vs `"cosine"`, semente 42 (Problema 3).
9. **Fonte da biblioteca:** leitura de `sklearn/manifold/_t_sne.py` (1.6.1 instalado) confirmando que métricas não euclidianas são elevadas ao quadrado.
10. **Afirmações do texto conferidas contra o JSON e passaram:** UMAP com maior M_T e melhor Silhouette/DB em todos os modelos; Isomap com M_T abaixo do PCA em três modelos (não GPT-2) e B_TC entre +0,057 e +0,117; t-SNE p=30 com maior DB que PCA em três modelos (não Gemma); ρ_D máximo do Isomap em três modelos e do t-SNE p=30 no GPT-2; r_dens máximo do t-SNE p=30 em três modelos (Gemma: Isomap 0,607 vs 0,597); legenda da Fig. `fig:curves-bnx` (BERT p=5: |B_NX| ≤ 0,0119 em todos os K; p=30 negativo em todos os K e modelos); "mediana de 98% dos tokens com |B_NX,i| ≤ 0,3, mínimo 85% em K=5" (obtive mediana 98,4% e mínimo 86,1%, em K=5); nenhuma palavra removida pelo Isomap.

## 5. Recomendação

**Revisões maiores.**

A parte instrumental, que é a contribuição declarada (implementação do co-ranking, decomposição por token, validação e reprodutibilidade), está correta e acima do padrão para o nível; não encontrei erro de implementação. O achado sobre o sinal de B_NX do t-SNE é sólido e robusto às verificações que fiz. Porém, duas conclusões que aparecem no **Resumo** não se sustentam como estão: (1) o veredito sobre H3 ("not their proportions") se apoia no SNS, que nestes dados mede a uniformidade das distâncias projetadas e é atingido por layouts aleatórios (Problema 1); (2) "GPT-2 has the most faithful t-SNE and UMAP projections" vale só para M_T e é contrariado por Q_NX além da dispersão entre sementes (Problema 2). Além disso, a escolha `metric="cosine"` dentro de t-SNE e Isomap altera resultados (o sinal de B_NX do Isomap não é robusto), e faltam linhas de base nulas que a banca certamente pedirá. As correções são diretas (texto, duas colunas, uma figura de R_NX e uma linha de base aleatória) e não exigem refazer o experimento principal; feitas essas mudanças, eu recomendaria aceitação.
