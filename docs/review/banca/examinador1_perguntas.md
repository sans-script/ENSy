# Examinador 1: arguição (aprendizado de máquina, redução de dimensionalidade e avaliação de projeções)

Material lido: `/home/claude/review/CONTEXTO.md`; `docs/DOCS.tex` inteiro; `ensy/coranking.py`, `ensy/quality.py`, `ensy/projection.py`, `ensy/experiment.py` (linhas 1 a 130), `docs/make_projection_gif.py` (alinhamento das figuras); `results/main_c2416895b599.json`; figuras `projections_gemma2_print.png` e `curves_bnx.png`.

Cálculos que rodei (scripts em `/tmp/ex1.py` e `/tmp/ex2.py`, Python `-I`, sobre `/mnt/user-data/uploads/embeddings/*.npy`, normalizados em L2, rótulos de `data/dataset.json`). Nada em `/home/claude/ensy` foi alterado.
- Silhouette no espaço original com cosseno vs. euclidiana: BERT 0,025 vs 0,014; Gemma 0,044 vs 0,023; GPT-2 0,048 vs 0,026; Qwen 0,031 vs 0,016.
- Hubness (Radovanović et al., 2010): assimetria da k-ocorrência com K=10 (cosseno) igual a 6,85 no BERT ("disclosed" aparece em 178 das 438 listas de 10-NN, "expects" em 176), 5,21 no Gemma ("in": 135), 1,58 no GPT-2 (máximo 47) e 1,36 no Qwen (máximo 39).
- Fragilidade das ordens perto da fronteira K: a diferença relativa mediana entre a 10ª e a 11ª distância de vizinho fica entre 0,34% e 0,63%; a razão d1/d10 mediana fica em torno de 0,65 a 0,71.
- Linha de base nula (layout gaussiano 3D aleatório, 3 repetições, K=10): M_T ≈ 0,50 a 0,51, Q_NX ≈ 0,023 a 0,025 (≈ K/(N−1)), B_NX ≈ 0.
- Do JSON principal: R_NX(10) e LCMC estão calculados mas não aparecem no artigo; a Silhouette 2D (`silhouette_projected_2d`) também está calculada e não aparece. A Isomap não removeu nenhum ponto (1 componente).
- TwoNN (estimativa grosseira, N=438): dimensão intrínseca entre ≈ 3,6 (Qwen) e ≈ 5,4 (GPT-2). É só uma indicação, não uma medida confiável com este N.

---

## 1. Parecer (curto)

**Mais forte.** A implementação do co-ranking é cuidadosa: confere com o `sklearn.manifold.trustworthiness`, tem testes sintéticos de sinal e a decomposição B_NX,i é exata. A convenção de sinal de B_NX bate com a versão de conferência (Lee & Verleysen 2008, eq. 14), que conferi. O SNS foi usado no lugar do stress não normalizado, e o artigo é honesto sobre a reprodutibilidade (AVX-512, threads). O relato de t-SNE nas duas perplexidades e a seção de limitações também são pontos maduros.

**Mais fraco.** As conclusões comparativas (H1 a H3, "UMAP tem a maior trustworthiness em todos os modelos", "GPT-2 é o mais fiel") se apoiam numa única semente, sem teste inferencial e sem variação sobre a amostra de palavras. A faixa de K (5 a 20 em N=438) é estreita e favorece os métodos locais. Não há linha de base nula que dê escala a M_T e Q_NX. As grandezas de B_NX (0,01 a 0,04) estão na ordem do erro da aproximação Barnes-Hut. H1 é praticamente infalsificável, e H3 está confundida pela inicialização. O espaço original tem hubness forte em BERT e Gemma, que não foi medida e é um candidato óbvio a explicar a diferença "entre modelos". A escolha de 3D para a avaliação não tem justificativa empírica, e as figuras são vistas únicas de layouts 3D alinhados à PCA.

---

## 2. Perguntas (da mais difícil para a mais fácil)

### P1. "GPT-2 é o mais fiel e BERT o menos fiel": isso é propriedade do modelo ou da hubness do espaço original?
**Prioridade: alta. Tipo: (a) e (b).**

**Como seria dita.** "Você conclui que a fidelidade difere entre modelos 'independentemente da dimensão'. Eu calculei a k-ocorrência com K=10 nos seus embeddings: no BERT, duas palavras ('disclosed' e 'expects') estão entre os 10 vizinhos de cerca de 40% de todos os pontos, e a assimetria é 6,85. No GPT-2 ela é 1,58. Um hub não pode ser vizinho de 178 pontos num layout 3D. Você não estaria medindo a hubness do espaço original, e não algo sobre o 'treinamento' do modelo?"

**Por que pergunto.** `DOCS.tex` l. 906–913 ("Faithfulness differs between models, independently of dimension ... GPT-2 ... has the highest trustworthiness, and BERT the lowest") e o resumo, l. 70–72. O artigo não mede nenhuma propriedade do espaço original além da Silhouette e da variância da PCA (Tabela `tab:highdim`), mas a métrica é toda baseada em listas de K-NN. Pelos meus cálculos, a ordem da hubness (BERT > Gemma > GPT-2 ≈ Qwen) acompanha boa parte da ordem de M_T na t-SNE e na UMAP. Qwen é a exceção parcial, o que já mostra que a explicação não é trivial.

**Boa resposta.** Reconhecer o confundidor e relatar a distribuição da k-ocorrência (assimetria e N_k máximo) e uma estimativa de dimensão intrínseca por modelo. Idealmente, repetir as métricas após uma redução de hubness (por exemplo, centralização ou remoção das direções dominantes, como em Mu, Bhat & Viswanath, "All-but-the-top") e verificar se a ordem entre modelos se mantém. Se não houver tempo, rebaixar a frase para "a fidelidade difere entre modelos; a dimensão nominal não explica a diferença, e a hubness do espaço original é uma explicação candidata não testada".

**Fontes.** Radovanović, Nanopoulos & Ivanović (2010), "Hubs in Space", JMLR 11: https://jmlr.org/papers/v11/radovanovic10a.html (o resumo diz que a distribuição da k-ocorrência "becomes considerably skewed as dimensionality increases, causing the emergence of hubs"). Mu, Bhat & Viswanath, "All-but-the-Top": https://arxiv.org/abs/1702.01417.

---

### P2. Uma semente, nenhum teste e nenhuma variação sobre a amostra: quais afirmações comparativas resistem?
**Prioridade: alta. Tipo: (a) metodológico.**

**Como seria dita.** "A matriz principal usa só a semente 42. Na sua própria Tabela de sensibilidade, a UMAP no GPT-2 tem M_T = 0,917 ± 0,003 e a t-SNE p=30 tem 0,915 ± 0,003. Com que base você escreve que 'UMAP reaches the highest trustworthiness in every model'? E o B_NX da UMAP no Gemma é +0,004 ± 0,011: qual é o sinal dele?"

**Por que pergunto.**
- l. 899–900 ("UMAP reaches the highest trustworthiness in every model") contra a Tabela `tab:sensitivity`, l. 842–843.
- l. 66–68 do resumo ("by margins well beyond the seed-to-seed variation"): afirmação de significância sem teste.
- l. 991–993 admite "no hypothesis tests are performed", mas a Discussão faz comparações ordinais, modelo a modelo, como se fossem firmes.
- No valor da semente 42, o B_NX do GPT-2 t-SNE p=5 é +0,015 na Tabela `tab:main`, mas a média em 5 sementes é +0,024. A semente única nem sequer é representativa da média.
- Há duas fontes de variância e só uma foi considerada. A semente cobre a variância do algoritmo; a amostra de 438 palavras é fixa, e nenhuma reamostragem (bootstrap de palavras) foi feita.

**Boa resposta.** Rodar a matriz principal com as 5 sementes (ou mais, por exemplo 10 a 20, já que N=438 é barato) e relatar média ± DP ou IC por configuração. Para ordenações de várias configurações em vários "conjuntos" (modelos), usar Friedman com post-hoc e diagrama de diferença crítica, ou Wilcoxon pareado entre pares, como recomenda Demšar. Acrescentar um bootstrap sobre palavras para a comparação entre modelos. Reescrever toda frase "em todo modelo" como "na semente 42" ou como "em média, com DP x".

**Fonte.** Demšar (2006), "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7: https://jmlr.org/papers/v7/demsar06a.html (recomenda Wilcoxon para dois métodos, e Friedman com post-hoc e diagramas CD para vários).

---

### P3. B_NX da ordem de 0,01 a 0,04 com Barnes-Hut: isso é sinal da t-SNE ou erro da aproximação?
**Prioridade: alta. Tipo: (a) e (b).**

**Como seria dita.** "Seu achado principal é o sinal de B_NX da t-SNE. Os valores são ±0,01 a ±0,04, ou seja, um saldo de 1 a 4% dos pares K·N. A documentação do scikit-learn diz que o método exato deve ser usado quando os erros de vizinho mais próximo precisam ser menores que 3%. Com N=438, o método exato custa nada. Por que Barnes-Hut? E por que a taxa de aprendizado 'auto', que com N=438 vale o piso de 50, abaixo do valor que Kobak & Berens mantêm para conjuntos pequenos (200)? Você verificou a convergência (KL final) com 1000 iterações?"

**Por que pergunto.** Tabela `tab:projection-parameters`, l. 464–466 ("learning rate 'auto'; 1000 iterations; Barnes–Hut, θ=0.5"), e `projection.py` l. 20–29. Conta: learning_rate = max(N/early_exaggeration/4, 50) = max(438/12/4, 50) = max(9,1; 50) = 50. Na Discussão, l. 886–889, há ainda um "numerical artefact" (uma palavra ejetada com p=5) que não foi investigado; isso é compatível com otimização mal condicionada.

**Boa resposta.** Repetir t-SNE com `method="exact"` (ou θ menor) e learning rate 200 e/ou N/12, relatar a KL final e mostrar que o sinal de B_NX(K) se mantém. Se se mantiver, o achado fica muito mais forte. O artefato da palavra ejetada deveria ser diagnosticado (variância σ_i obtida pela busca binária da perplexidade para aquele ponto, gradiente).

**Fontes.**
- scikit-learn 1.6, `TSNE`: https://scikit-learn.org/1.6/modules/generated/sklearn.manifold.TSNE.html ("The 'auto' option sets the learning_rate to max(N / early_exaggeration / 4, 50)"; "The exact algorithm should be used when nearest-neighbor errors need to be better than 3%").
- Kobak & Berens (2019), Nat. Commun.: https://pmc.ncbi.nlm.nih.gov/articles/PMC6882829 (learning rate n/12 adotado só quando passa de 200; o padrão 200 é mantido para conjuntos menores).

---

### P4. H3 compara UMAP e t-SNE em "estrutura global", mas a diferença não seria da inicialização?
**Prioridade: alta. Tipo: (a) desenho experimental.**

**Como seria dita.** "A t-SNE começa da PCA e a UMAP da inicialização espectral (padrão do umap-learn). Kobak & Linderman mostraram que a vantagem global atribuída à UMAP vem da inicialização, não da otimização. O que H3 testa, então: os algoritmos ou as inicializações? E por que o protocolo diz que H3 compara 'with t-SNE at both perplexities', mas a Discussão compara só com p=30?"

**Por que pergunto.**
- l. 115 (H3) e l. 492–494 (critério: "at both perplexities ... against the seed-to-seed spread").
- l. 936–941: a conclusão de H3 usa só p=30, e a Tabela de sensibilidade não traz SNS. Logo, o critério "against the seed-to-seed spread" não pode ser aplicado ao SNS.
- A Tabela de parâmetros (l. 467) não declara `init` da UMAP. `projection.py` l. 30–31 também não declara, então vale o padrão da biblioteca, em contradição com a promessa da l. 450–451 ("library defaults are written out").

**Boa resposta.** Declarar `init="spectral"` da UMAP. Rodar uma condição controlada (mesma inicialização para ambas, por exemplo PCA escalonada) e relatar SNS e ρ_D com DP nas 5 sementes. Reformular H3 como "sob inicializações padrão".

**Fonte.** Kobak & Linderman, "Initialization is critical for preserving global data structure in both t-SNE and UMAP", Nat. Biotechnol. 2021: https://www.nature.com/articles/s41587-020-00809-z. A pré-publicação está em https://www.biorxiv.org/content/10.1101/2019.12.19.877522v1.full.pdf ("t-SNE and UMAP with random initializations perform similarly poorly", "with LE/PCA initializations perform similarly well").

---

### P5. Por que K ∈ {5, 10, 15, 20} em N = 438, e por que Q_NX em vez de R_NX e da área sob a curva em log K?
**Prioridade: alta. Tipo: (b) e (c).**

**Como seria dita.** "Lee & Verleysen traçam as curvas em toda a faixa 1 ≤ K ≤ N−1. Você olha até K=20, menos de 5% de N. Nessa faixa, t-SNE (p=30, ~30 vizinhos efetivos) e UMAP (15 vizinhos) estão no regime para o qual foram otimizados, e a PCA é penalizada por construção. Seu código já calcula R_NX e LCMC; por que eles não estão no artigo? E qual é o valor de M_T de um layout aleatório? Sem isso, como o leitor interpreta 0,82 vs 0,92?"

**Por que pergunto.**
- l. 479–484 (justificativa de K=10 por uma frase de Venna & Kaski sobre "a handful (say 10)").
- `coranking.py` l. 90–91 (R_NX e LCMC calculados) e `results/main_*.json` (por exemplo, Qwen UMAP R_NX(10) = 0,474).
- Pelos meus cálculos, um layout gaussiano aleatório dá M_T ≈ 0,50 e Q_NX ≈ 0,024, nenhum dos dois relatado.
- O sinal de B_NX muda com K na própria Fig. `curves_bnx`: GPT-2 UMAP e Isomap negativos em K=5 e positivos a partir de 10; BERT PCA muda de sinal entre 10 e 15. Ou seja, "o sinal" não é uma propriedade escalar da projeção.

**Boa resposta.** Relatar R_NX(K) para K de 1 a N−2 em eixo log e o escalar AUC_lnK. Mostrar as linhas de base (K/(N−1) para Q_NX, ~0,5 para M_T aleatório). Restringir as afirmações de sinal de B_NX à faixa em que ele é estável.

**Fontes.**
- Lee & Verleysen (2008), JMLR W&CP 4: http://proceedings.mlr.press/v4/lee08a/lee08a.pdf (curvas para 1 ≤ K ≤ N−1; Q_NX = LCMC + K/(N−1), eq. 13; B_NX, eq. 14).
- Documentação de `AUC_ln_K` (pacote coRanking), que cita Lee, Peluffo-Ordóñez & Verleysen (2015), Neurocomputing 169, 246–261: https://rdrr.io/cran/coRanking/man/AUC_ln_K.html. Não abri o artigo de 2015 em si: a referência primária não foi verificada.

---

### P6. H1 é falsificável? E o protocolo foi de fato fixado antes da medição?
**Prioridade: média-alta. Tipo: (b).**

**Como seria dita.** "H1 diz que nenhuma configuração é a melhor em todas as medidas. Com cinco configurações e uns nove critérios que medem propriedades sabidamente em tensão (local vs. global, densidade), que resultado refutaria H1? E você escreve que as hipóteses foram fixadas antes de qualquer medição, mas a configuração t-SNE p=30 entrou na matriz principal porque a análise de sensibilidade mostrou que o sinal mudava. Isso não é uma decisão tomada depois de ver os dados?"

**Por que pergunto.**
- l. 110–112 ("fixed in the research proposal before any measurement").
- l. 473–475 ("t-SNE is reported at both perplexities because the sensitivity analysis ... shows that the sign of its behaviour indicator depends on this choice").
- l. 490–491 (critério de H1).

**Boa resposta.** Admitir que H1, como formulada, é quase tautológica (o teorema "no free lunch" das projeções é conhecido), e reformulá-la como hipótese ordinal específica, ou apresentá-la como premissa. Separar explicitamente o que foi pré-especificado (p=5) do que é exploratório (p=30), rotulando o segundo como análise pós-hoc.

**Fonte.** Sem fonte externa: a objeção é lógica, sobre o próprio texto.

---

### P7. A "inflação da separação das categorias" compara Silhouettes comparáveis?
**Prioridade: média-alta. Tipo: (a) e (b).**

**Como seria dita.** "No espaço original você calcula a Silhouette com cosseno; na projeção, com distância euclidiana. A distância de cosseno é d²/2 da distância de corda, e a Silhouette não é invariante a transformações monótonas, porque usa médias. Eu recalculei: com distância euclidiana no espaço original, a Silhouette cai pela metade (BERT 0,025 → 0,014). Além disso, Silhouettes calculadas em 768 a 2304 dimensões e em 3 dimensões estão sob regimes de concentração de distâncias muito diferentes. A Silhouette de uma t-SNE é sequer interpretável, se a t-SNE não preserva tamanhos e distâncias entre grupos?"

**Por que pergunto.**
- l. 296–298 (cosseno no original, euclidiana na projeção; `experiment.py` l. 135 vs l. 120).
- l. 891–897 ("Projections inflate category separation"); l. 934–936 sobre H2.
- A Silhouette 2D calculada (`silhouette_projected_2d`) inverte ordens relatadas em 3D. Exemplos: no Qwen, t-SNE p=5 vs p=30 dá 0,247 > 0,203 em 3D e 0,295 < 0,318 em 2D; a Isomap do BERT cai de 0,166 em 3D para 0,056 em 2D. Esses números estão no JSON e não no artigo.

**Boa resposta.** Usar a mesma métrica dos dois lados. Interpretar a Silhouette da t-SNE e da UMAP como medida de agrupamento produzido pelo layout, não de estrutura do dado. Para H2, preferir uma medida baseada em vizinhança e independente da escala, por exemplo a pureza de rótulos dos K-NN (acurácia kNN) no original e na projeção, que é comparável entre dimensões. Relatar a Silhouette 2D ou justificar a omissão.

**Fonte.** Wattenberg, Viégas & Johnson (2016), "How to Use t-SNE Effectively", Distill: https://distill.pub/2016/misread-tsne/ ("you cannot see relative sizes of clusters in a t-SNE plot"; "distances between well-separated clusters in a t-SNE plot may mean nothing").

---

### P8. Por que 3D? A literatura empírica não sustenta 3D para separação de classes
**Prioridade: média. Tipo: (b) e (c).**

**Como seria dita.** "Toda a avaliação é em 3D, mas a maior parte da literatura de avaliação de projeções, e o seu próprio documento de escopo, segundo o comentário em `experiment.py`, trabalha em 2D. Sedlmair, Munzner & Tory concluíram que scatterplots 3D interativos raramente ajudam e frequentemente atrapalham a separação de classes. Qual é o argumento científico para 3D? E as métricas que você relata (todas em 3D) correspondem ao que o usuário vê na tela, que é sempre uma vista 2D?"

**Por que pergunto.**
- `projection.py` l. 14 (`N_COMPONENTS = 3`) e `experiment.py` l. 112–113 ("the scope document's setting" é 2D, e mesmo assim o artigo relata só o 3D).
- l. 796–798 admite que cada painel é uma vista única de um layout 3D.

**Boa resposta.** Justificar 3D pelo instrumento (navegação imersiva), mas relatar também M_T, M_C e B_NX em 2D, que já são baratos de calcular, porque é a comparação que a literatura usa. Discutir que a fidelidade medida em 3D é um limite superior para o que uma vista 2D mostra.

**Fonte.** Sedlmair, Munzner & Tory (2013), IEEE TVCG (InfoVis): https://www.cs.ubc.ca/labs/imager/tr/2013/ScatterplotEval/ (3D interativo "rarely helps but often hurts in terms of poorer class separation and usability"; 2D é frequentemente "good enough").

---

### P9. B_NX e B_TC discordam: em qual você acredita, e o que B_NX realmente mede?
**Prioridade: média. Tipo: (b).**

**Como seria dita.** "Você mesmo mostra que, com p=30, B_NX é claramente negativo (extrusivo) enquanto B_TC é positivo em três modelos (+0,005, +0,001, +0,010 na Tabela principal). B_NX só conta eventos brandos dentro do bloco K×K. Ele chega a 'ver' as intrusões duras, que são o que o usuário percebe como falsos vizinhos? A frase do resumo 'extrusive at 30 in all four models' não deveria ser 'B_NX negativo'?"

**Por que pergunto.**
- l. 66–68 (resumo).
- l. 915–921 ("Two behaviour indicators, two views").
- Tabela `tab:main`, coluna B_TC para t-SNE p=30.
- l. 258–262 (o argumento de que uma intrusão dura gera K−r extrusões brandas é um argumento, não uma identidade: um par de trocas também gera eventos brandos sem nenhuma intrusão dura).

**Boa resposta.** Explicar que B_NX é um saldo de eventos brandos e um indicador indireto do tipo de erro. Relatar as contagens brutas de intrusões e extrusões duras ponderadas (os somandos de M_T e M_C) ou, melhor, precisão e recuperação de vizinhança (Venna et al., 2010), que correspondem diretamente a "falsos vizinhos" e "vizinhos perdidos". Trocar "intrusive/extrusive" por "B_NX positivo/negativo" onde não houver concordância dos dois indicadores.

**Fontes.**
- Lee & Verleysen (2008): http://proceedings.mlr.press/v4/lee08a/lee08a.pdf (verifiquei: U_N e U_X são somados sobre os triângulos que o artigo diz, e B_NX = U_N − U_X com "positivo = intrusivo"; a afirmação do artigo, l. 253–256, de que a versão de 2008 dá o mesmo valor está correta).
- Venna, Peltonen, Nybo, Aidos & Kaski (2010), JMLR 11: https://jmlr.org/papers/v11/venna10a.html (equilíbrio entre precisão e recuperação na visualização).
- Não consegui abrir Lee & Verleysen (2009) em Neurocomputing (ScienceDirect recusou): a citação da l. 257–258 não foi verificada por mim.

---

### P10. O que as figuras alinhadas por Procrustes à PCA podem e não podem mostrar?
**Prioridade: média. Tipo: (b) e (d).**

**Como seria dita.** "Você rotaciona todo layout para a PCA do modelo e desenha os eixos PC1, PC2 e PC3. Mas a t-SNE já é inicializada pela PCA, então o alinhamento favorece a semelhança visual da t-SNE com a PCA. E, num layout de t-SNE rotacionado, os eixos 'PC1' a 'PC3' não significam nada. Além disso, o texto diz que a cauda de palavras funcionais do Qwen está 'visível na Fig. projections-gemma', que é a figura do Gemma. Que afirmações do texto se apoiam em impressão visual de uma única vista 2D de uma nuvem 3D?"

**Por que pergunto.**
- l. 792–801 (o alinhamento "changes neither the neighbour ranks nor any measure", o que é correto, porque Procrustes ortogonal com reflexão preserva distâncias; ver `make_projection_gif.py` l. 64–67).
- Legendas das Figs. `projections-gemma` e `umap-models` (l. 809–823), com afirmações qualitativas: "evenly filled ball", "separate island", "overlap the most".
- l. 945–948: incoerência entre o Qwen no texto e a figura do Gemma.
- Escalas diferentes: o viewer usa o percentil 99 e as figuras o percentil 90 (`make_projection_gif.py` l. 5–8).

**Boa resposta.** Rotular os eixos como "orientação da PCA de referência" ou retirá-los dos painéis não-PCA. Corrigir a referência Qwen/Gemma. Ancorar cada afirmação visual de legenda num número (por exemplo, "ilha" ↔ acurácia kNN das palavras funcionais), ou marcar como ilustrativa. Mostrar 2 a 3 vistas ortogonais ou a vista 2D nativa.

**Fonte.** Sem fonte externa: a crítica é sobre o próprio texto e o código.

---

### P11. Perplexidade 5 "congelada" e UMAP/Isomap com 15 vizinhos: as escalas de vizinhança são comparáveis?
**Prioridade: média. Tipo: (c).**

**Como seria dita.** "Qual foi o critério para congelar p=5 na proposta? Kobak & Berens sugerem combinar 30 com perplexidade ≈ N/100 em amostras pequenas. A UMAP com n_neighbors=15 e a Isomap com 15 operam em outra escala. Comparar 'algoritmos' com escalas de vizinhança diferentes não mistura algoritmo com hiperparâmetro, exatamente o problema que você denuncia para a t-SNE? Por que não há varredura de n_neighbors e min_dist da UMAP, se a própria documentação diz que n_neighbors controla o equilíbrio local/global e que min_dist controla o empacotamento (e, portanto, sua medida de densidade)?"

**Por que pergunto.** Tabela `tab:projection-parameters`; l. 882–885 ("a statement ... is a statement about a hyperparameter as much as about the algorithm"), que vale igualmente para UMAP e Isomap. A Discussão sobre densidade (l. 943–951) compara UMAP com min_dist=0,1 sem variar min_dist.

**Boa resposta.** Justificar p=5 e reconhecer a assimetria. Acrescentar uma pequena grade (por exemplo, UMAP n_neighbors ∈ {5, 15, 30} e min_dist ∈ {0,01; 0,1; 0,5}) ou ao menos limitar as conclusões a "nos parâmetros padrão".

**Fontes.**
- Documentação da UMAP: https://umap-learn.readthedocs.io/en/latest/parameters.html ("This parameter controls how UMAP balances local versus global structure"; min_dist "controls how tightly UMAP is allowed to pack points together").
- Kobak & Berens (2019): https://pmc.ncbi.nlm.nih.gov/articles/PMC6882829.

---

### P12. As ordens de vizinhos no espaço original são estáveis o suficiente para a métrica?
**Prioridade: baixa-média. Tipo: (b) e (c).**

**Como seria dita.** "Com distâncias de cosseno tão concentradas, a diferença mediana entre o 10º e o 11º vizinho é de 0,3 a 0,6% da distância. Pequenas perturbações trocariam quem está dentro de N_K. Você desempata por índice. Quanto de M_T(10) é ruído de ordenação perto da fronteira? Você testou a estabilidade de ρ, por exemplo com float32 vs float64 ou com pequeno ruído?"

**Por que pergunto.** `coranking.py` l. 24–33 (desempate por índice) e l. 202–203 do artigo; meus cálculos de gap relativo e d1/d10 ≈ 0,7. Os embeddings são convertidos para float32 (l. 394), mas as distâncias são calculadas em float64.

**Boa resposta.** Mostrar que M_T e Q_NX mudam muito pouco sob ruído pequeno e reamostragem, ou relatar a métrica num intervalo de K (AUC) que é menos sensível à fronteira exata. Citar a concentração de distâncias como limitação.

**Fonte.** Radovanović et al. (2010): https://jmlr.org/papers/v11/radovanovic10a.html, sobre o comportamento do K-NN em alta dimensão.

---

## Observações menores (para a ata, não para arguição oral)
- (d) l. 450–451 promete escrever todos os padrões, mas `init`, `n_epochs`, `spread` e `negative_sample_rate` da UMAP, e `eigen_solver`/`path_method` da Isomap, não estão na Tabela de parâmetros.
- (c) As curvas da Fig. `curves_bnx` não têm faixas de DP, embora as 5 sementes existam para t-SNE e UMAP.
- (d) A legenda da Fig. `curves_bnx` diz "|B_NX| ≤ 0.015" para BERT p=5. Na figura, o valor em K=20 parece próximo de −0,012, dentro do limite, mas o limite foi ajustado depois (l. 1026–1028). Isso deveria ser dito explicitamente como reformulação pós-hoc.
- (c) A Isomap com métrica de cosseno no grafo k-NN merece uma frase: a geodésica é calculada sobre distâncias de cosseno, que não são uma métrica (falha a desigualdade triangular). A distância de corda, que é monótona e métrica, seria mais limpa.
