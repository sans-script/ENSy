# Revisão por pares, Revisor A (rodada 2): discussão com os Revisores B e C

**Especialidade:** avaliação de qualidade de redução de dimensionalidade (co-ranking, T&C, LCMC, R_NX, stress, correlação de distâncias, densidade) e os algoritmos PCA, t-SNE, UMAP e Isomap.

**Material:** minhas notas da rodada 1 (`revisorA_rodada1.md`), `revisorB_rodada1.md`, `revisorC_rodada1.md`; repositório em `/home/claude/ensy`, agora na branch `dev` (commit c5b40dc); layouts canônicos `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`; embeddings `/mnt/user-data/uploads/embeddings/*.npy`. Nada em `/home/claude/ensy` foi alterado. Scripts novos em `/tmp/revA2/` (`r2.py`, `r3.py`, `r4.py`), rodados com `/home/claude/venv/bin/python -I`.

## 0. O que mudou entre `production` (c9be343) e `dev` (c5b40dc)

`git diff c9be343 HEAD --stat`: só `README.md`, `docs/AUDIT.md`, `ensy/models.py` (token do Hugging Face para downloads) e 7 linhas de `docs/DOCS.tex` (l. 1009 a 1015: o Gemma 2 agora também foi reproduzido no i9-13900K). Nenhuma afirmação criticada nas três revisões foi alterada. As referências de linha da rodada 1 continuam válidas até a l. 1008; depois disso, deslocam-se uma linha para cima. O Apêndice A (l. 1064 a 1066) ainda diz "processors with AVX2, the package fixes the kernels that t-SNE and UMAP need to match bit for bit", portanto C12 continua de pé.

## 1. Posicionamento sobre os pontos dos colegas

### 1.1 Separação das categorias: B1 e C10 (sobreposição com meus Problemas 7 e 8)

**Concordo com ressalva.** B e C mostram, com medidas de posto (pureza dos 10-NN em B; *neighbourhood hit* com K=7 em C), que as categorias já são localmente coesas no espaço original (0,77 a 0,85, contra 1/3 ao acaso). As duas tabelas coincidem entre si e com o que recalculei (pureza 10-NN original: 0,830 / 0,836 / 0,822 / 0,768, idêntica à de B). O contraste relativo das distâncias que B mede (0,036 a 0,058) é exatamente o CV que usei no meu Problema 1: três revisores, por caminhos diferentes, chegaram ao mesmo diagnóstico de concentração de distâncias.

A ressalva: B escreve que a separação "is largely produced by the projection" **não se sustenta** e que a inflação é "em grande parte um artefato". Isso vai longe demais na direção oposta. A Silhouette mistura duas coisas: a escala (comprimida pela concentração) e a ordem (quem fica mais perto de quem). Para separar as duas, calculei uma medida **global, de posto e livre de escala**: a probabilidade de um par da mesma categoria estar mais próximo que um par de categorias diferentes (AUC de Mann-Whitney entre distâncias intra e inter-categoria; 0,5 = acaso). Ela é comparável entre ℝ^d e 3D porque não depende da escala das distâncias (`/tmp/revA2/r2.py`):

| Modelo | ℝ^d | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap | projeção ortogonal aleatória (20) |
|---|---|---|---|---|---|---|---|
| Qwen | 0,693 | 0,700 | 0,784 | 0,757 | 0,870 | 0,824 | 0,513 ± 0,006 |
| GPT-2 | 0,687 | 0,745 | 0,783 | 0,775 | 0,833 | 0,836 | 0,521 ± 0,012 |
| Gemma 2 | 0,703 | 0,761 | 0,781 | 0,789 | 0,840 | 0,794 | 0,521 ± 0,015 |
| BERT | 0,656 | 0,701 | 0,744 | 0,723 | 0,799 | 0,695 | 0,518 ± 0,012 |

Pureza 10-NN das projeções aleatórias: 0,358 a 0,374 (acaso 0,333).

Leitura conjunta, que a meu ver é a posição consensual correta:
1. **Localmente** (vizinhança), as projeções quase não mudam a coesão das categorias (−0,03 a +0,08; B e C).
2. **Globalmente**, a separação aumenta de fato, mesmo com uma medida livre de escala, em 19 das 20 configurações (Qwen PCA empata: 0,700 vs 0,693; BERT Isomap sobe pouco: 0,695 vs 0,656). O aumento é grande no UMAP (+0,13 a +0,18) e moderado no PCA (+0,01 a +0,06).
3. **Não é efeito de reduzir a dimensão**: projeções aleatórias para 3D derrubam as duas medidas a quase o acaso (meu Problema 7, agora com a pureza e a AUC também).
4. O **tamanho** da inflação reportada pela Silhouette (de 0,03 para 0,15 a 0,40, um fator de 5 a 10) é exagerado pela concentração de distâncias no original. A AUC de posto sobe por um fator muito menor.

Portanto a frase do Resumo deve ser qualificada, não invertida. Meu Problema 8 (Silhouette com cosseno no original e euclidiana na projeção) fica subsumido por este ponto: C confirmou meus números euclidianos (0,016 / 0,026 / 0,023 / 0,014), mas a incompatibilidade de métrica é secundária diante da incompatibilidade de escala. Retiro-o como problema isolado (ver Seção 2).

### 1.2 Frequência como confundidor: B2

**Concordo.** É a objeção mais provável de um membro da banca de PLN, e o controle que B fez (pureza 0,82 a 0,86 após regredir log ID e comprimento; Silhouette ≈ 0 só com frequência e comprimento) é uma boa notícia que precisa estar no artigo. Acrescento a leitura do lado da avaliação: a fidelidade **por token** (fração dos 10-NN originais preservados) quase não depende da frequência em Qwen, GPT-2 e Gemma 2 (|ρ| com log ID ≤ 0,34, em geral ≤ 0,2), mas depende no BERT (ρ = −0,45 a −0,51 com log ID em t-SNE, t-SNE p30, UMAP e Isomap): no BERT, os tokens raros são os mal projetados. Isso conecta B2 a B5 (os hubs do BERT são palavras raras; ver 1.5). Ressalva: o ID como proxy de frequência é uma aproximação, como B declara; a correlação com a frequência PTB (`frequency` do JSON) dá o mesmo sinal no BERT (ρ = +0,20 a +0,33), mas o PTB é uma amostra de 100 mil tokens de um gênero.

### 1.3 Mecanismo da inversão de densidade do PCA: B3 (sobreposição com meu Problema 5)

**Concordo, e os dois pontos se complementam.** Meu Problema 5 mostrou que o sinal de r_dens do PCA depende de onde se mede o raio projetado (vizinhos do próprio layout: −0,39 a −0,55 em três modelos; vizinhos originais: +0,03 a +0,69). O mecanismo de B (os 3 CPs capturam o dobro da variância das palavras funcionais, que são as frequentes) explica a primeira variante: as palavras de conteúdo, com variância fora desses eixos, colapsam perto da origem do subespaço e **parecem** densas. A frase correta é "PCA inverte a densidade **aparente**", com o mecanismo de B e a variante de vizinhos originais numa nota. B, C e eu apontamos de forma independente que o parágrafo fala do Qwen e remete à figura do Gemma 2 (l. 945 a 948): consenso unânime, correção trivial.

### 1.4 Anisotropia, centralização e normalização: B4 (sobreposição com meu Problema 3)

**Concordo, e reforço com uma evidência nova que considero o achado mais importante desta rodada.** B observa que a normalização L2 não remove a componente comum (a centralização remove) e que o vetor médio dos vetores unitários tem norma 0,22 (Qwen), 0,27 (Gemma 2), 0,48 (BERT) e 0,51 (GPT-2). A consequência metodológica que falta: **o cosseno não é invariante a translação**. Como o ENSy usa cosseno sobre vetores **não centrados** tanto para a referência (os postos ρ_ij do co-ranking) quanto dentro de t-SNE, UMAP e Isomap, a componente comum entra nas vizinhanças. Medi (`r2.py`, `r3.py`, `r4.py`):

- **Sobreposição dos 10-NN de referência** sem e com centralização (seguida de renormalização): 0,923 (Qwen), 0,854 (GPT-2), 0,779 (Gemma 2), **0,711 (BERT)**. No BERT, 29% das vizinhanças de referência mudam.
- **Hubness** (assimetria da k-ocorrência, K=10): BERT 6,85 → **1,58** (maior hub 178 → 37); Gemma 2 5,21 → 3,34; GPT-2 1,58 → 1,60; Qwen 1,36 → 2,65. A centralização desfaz os hubs do BERT.
- **Projeções refeitas sobre dados centrados** (t-SNE e Isomap reproduzem o canônico nesta máquina; o UMAP aqui não é bit a bit idêntico por causa do AVX-512, então seus valores são indicativos), avaliadas contra a referência centrada, K=10:

| Modelo | t-SNE p5 M_T / Q_NX / B_NX | t-SNE p30 M_T / Q_NX / B_NX | UMAP M_T / Q_NX (indicativo) | Isomap B_NX |
|---|---|---|---|---|
| Qwen | 0,886 / 0,484 / +0,008 (canônico 0,880 / 0,481 / +0,013) | 0,884 / 0,479 / −0,041 (0,885 / 0,472 / −0,036) | 0,910 / 0,494 (0,899 / 0,486) | +0,037 (+0,028) |
| GPT-2 | 0,909 / 0,479 / +0,013 (0,896 / 0,444 / +0,015) | 0,926 / 0,521 / −0,051 (0,912 / 0,491 / −0,032) | 0,943 / 0,514 (0,917 / 0,474) | +0,026 (+0,008) |
| Gemma 2 | 0,897 / 0,448 / +0,024 (0,885 / 0,438 / +0,024) | 0,918 / 0,449 / −0,032 (0,899 / 0,426 / −0,040) | 0,924 / 0,458 (0,911 / 0,428) | +0,006 (+0,012) |
| BERT | **0,902 / 0,479 / +0,006** (0,877 / 0,433 / −0,006) | **0,917 / 0,502 / −0,040** (0,876 / 0,416 / −0,046) | **0,919 / 0,489** (0,895 / 0,425) | +0,018 (+0,012) |

Consequências:
1. **O achado central sobrevive e fica até mais limpo**: B_NX do t-SNE p5 é positivo nos quatro modelos (a exceção do BERT desaparece) e o do p30 é negativo nos quatro.
2. **O achado "BERT é o menos fiel" não sobrevive**: com dados centrados, o BERT passa à frente do Qwen em M_T e Q_NX no t-SNE p30 (0,917 vs 0,884; 0,502 vs 0,479) e empata com Gemma 2 e Qwen no UMAP. A menor fidelidade do BERT no artigo é, em boa parte, produzida pelos hubs que a componente comum cria (ver 1.5), não por uma propriedade intrínseca da geometria das palavras.
3. Isso junta B4, B5, meu Problema 2 e C9 num só ponto: o ordenamento entre modelos depende de uma escolha de pré-processamento que o artigo não discute.

Não digo que o artigo deva passar a centralizar; não centralizar é defensável (é o espaço que o modelo usa, e cosseno não centrado é a prática comum). Mas a escolha precisa ser declarada e a robustez reportada, porque muda uma das três conclusões do Resumo. Fonte para "centralizar reduz hubs" em similaridades de texto: Suzuki, Hara, Shimbo, Saerens, Fukumizu, "Centering Similarity Measures to Reduce Hubs", EMNLP 2013, pp. 613 a 623, https://aclanthology.org/D13-1058/ (abri a página do registro: autores, evento e páginas conferidos; o texto integral **não verificado** nesta rodada, porque atingi o limite de acesso à web; o efeito no BERT foi medido por mim, acima).

### 1.5 Hubness: B5 (sobreposição com meu Problema 11)

**Concordo, e reforço com uma medida de impacto.** B mostrou os hubs do BERT (`disclosed` em 178 listas de 10-NN, `expects` em 176) e fez a ressalva correta de que, com 4 modelos, não se testa causalidade. Eu medi o que esses hubs fazem com as métricas do co-ranking (`r2.py`):
- **Em 3D, nenhum ponto aparece em mais de 24 listas de 10-NN** em nenhuma das 20 projeções (máximo observado 18 a 24). Os hubs do BERT caem para 0 a 19 ocorrências. Logo, por construção, a maior parte das vizinhanças em que eles estavam vira "vizinho ausente".
- **Fração dos vizinhos ausentes** (vizinho original fora do 10-NN projetado) atribuível aos 5 maiores hubs (1,1% dos tokens): BERT 16% a 24%, Gemma 2 11% a 15%, GPT-2 e Qwen 4% a 7%.
- A intervenção do item 1.4 (centralizar) desfaz os hubs do BERT e com eles o déficit de fidelidade. Isso não é prova causal, mas é mais forte que uma correlação entre 4 modelos: é uma manipulação do mesmo espaço com o efeito previsto.

Isto também fortalece meu Problema 11: B_NX,i descreve a vizinhança **do token i** e não enxerga um hub, que é o token intruso/ausente nas vizinhanças alheias. A decomposição por coluna (k-ocorrência original vs. projetada) é exatamente o que o visualizador precisaria para mostrar ao usuário "esta palavra estava perto de 178 outras e o layout não pode manter isso".

### 1.6 B6 (ruído lexical), B7 (pesos compartilhados), B8 (BERT só tabela de palavras), B9 (redação)

- **B6: concordo**, prioridade baixa; reportar `category_share` mínimo e uma réplica sem as formas ambíguas é barato.
- **B7: concordo** que a coluna "tied input/output" deve constar na Tabela I. Não consegui verificar Gemma 2 e BERT (acesso ao Hugging Face bloqueado nesta sessão e limite de web atingido): **não verificado**.
- **B8: concordo**; uma frase.
- **B9: concordo** com (a), conferido no JSON (r_dens do PCA no BERT = +0,143); com (b); e com (c), "the oldest decoder" é correto independentemente do número exato de parâmetros do BERT base, que não reconferi.

### 1.7 Figuras: C1 a C7

- **C1 (paleta das curvas): concordo, prioridade alta.** Conferi a luminosidade CIELAB das cores de `docs/update_results.py` l. 117: t-SNE p5 `#d73a49` L* = 49,4; t-SNE p30 `#22863a` L* = 49,1. Em cinza as duas linhas que sustentam o achado principal são a mesma. A correção de C (marcador e traço diferentes, mesma matiz com luminosidades distintas para as duas perplexidades) é a certa.
- **C2: concordo**, prioridade média, fora da minha especialidade.
- **C3: concordo**, alta. O item 3 de C (Fig. 7 é Gemma) é o mesmo do meu 12.4 e do B3.
- **C4: concordo.** Uma diferença de 0,013 em B_NX, 2,6 vezes o desvio entre sementes, não é "slightly". Isso também afeta minha área: um leitor que olhe a Fig. 1 lê B_NX = +0,019 para um layout cujo valor canônico é +0,032.
- **C5: concordo**: a Fig. 4 deve dar lugar à figura de B_NX(K) e R_NX(K) com faixa de sementes (meu Problema 6 e C13; ver 1.9).
- **C6: concordo.**
- **C7: concordo com ressalva.** Perspectiva e raio dependente da profundidade são problemas reais nas figuras estáticas, sobretudo porque as legendas fazem leituras de densidade ("evenly filled ball"); essa parte é alta. A reflexão de Procrustes (det = −1) não altera nenhuma medida (transformações ortogonais preservam todas as distâncias), e o próprio código já documenta isso (`docs/make_projection_gif.py` l. 65: "rotation or reflection"); só o texto (DOCS.tex l. 794) diz "rotated". É questão de redação, prioridade baixa.

### 1.8 SNS e o token ejetado: C8 (sobreposição forte com meu Problema 1)

**Concordo integralmente, e os dois pontos são a mesma causa vista de lados diferentes.** Reproduzi os números de C com os layouts canônicos: GPT-2 t-SNE p5, token 354 a 6,2 raios p90 da mediana, SNS 0,455 → 0,363 sem ele; BERT t-SNE p5, token 4 a 6,1 raios p90, SNS 0,469 → 0,390. Pela identidade da rodada 1 (SNS = √(1 − c²), com c o cosseno não centrado entre os vetores de distâncias), um único ponto distante aumenta o CV das distâncias projetadas e domina c. Para r_dens, calculei a versão de Spearman nas 20 configurações: ela difere da de Pearson em menos de 0,05 em quase todas, exceto exatamente nas células com ponto ejetado (GPT-2 t-SNE p5: Pearson 0,282, Spearman 0,464; BERT t-SNE p5: 0,145 vs 0,305) e em Gemma t-SNE (0,491 vs 0,367) e t-SNE p30 (0,597 vs 0,470). Conclusão comum: SNS e r_dens de Pearson são as duas medidas frágeis do conjunto; as de posto (M_T, M_C, Q_NX, B_NX, ρ_D) não são.

### 1.9 Estatística descritiva: C9 (sobreposição com meus Problemas 2, 4 e 6)

**Concordo.** C fez subamostragem pareada de tokens para M_T; eu repeti para Q_NX, que é a medida em que baseei meu Problema 2 (`r3.py --boot`, 100 subamostras de 80% sem reposição, mesma subamostra nos quatro modelos, layouts canônicos fixos, K=10; IC 95% percentil das diferenças):

| Configuração | Qwen − GPT-2 | GPT-2 − Gemma 2 | Gemma 2 − BERT | Qwen − BERT |
|---|---|---|---|---|
| t-SNE p5 | +0,026 [+0,014; +0,041] | +0,011 [−0,002; +0,021] | +0,013 [−0,009; +0,029] | +0,051 [+0,033; +0,066] |
| t-SNE p30 | −0,025 [−0,040; −0,012] | +0,063 [+0,050; +0,079] | +0,018 [−0,003; +0,037] | +0,056 [+0,040; +0,073] |
| UMAP | +0,002 [−0,010; +0,016] | +0,048 [+0,034; +0,065] | +0,016 [−0,007; +0,036] | +0,066 [+0,050; +0,082] |

Isso **ajusta** meu Problema 2: "Qwen lidera em Q_NX" vale para t-SNE p5, mas no UMAP Qwen e GPT-2 empatam. O que é robusto à amostra de palavras: GPT-2 lidera em t-SNE p30 por qualquer medida; Qwen e GPT-2 superam Gemma 2 e BERT em Q_NX; Gemma 2 e BERT não se distinguem. Somado ao item 1.4, nem esse último ponto é robusto ao pré-processamento. Sobre a dependência de K apontada por C (UMAP só lidera M_T a partir de K=10): conferi no JSON (K=5: t-SNE p30 0,945 / 0,957 / 0,943 / 0,929 contra UMAP 0,931 / 0,937 / 0,934 / 0,928), e isso é o mesmo fenômeno que meu Problema 6 mostra com R_NX(K) em K grande. As duas coisas cabem numa figura só (C13 + meu Problema 6): B_NX(K) e R_NX(K) em K log, com faixa de ±1 DP entre sementes, um painel por modelo.

### 1.10 Reprodutibilidade: C11 a C15

- **C11: concordo, alta.** Conferi `.github/workflows/experiment.yml` l. 94 a 103 (`python -m ensy.compare "$ref" "$f" --markdown | tee -a ...`, sem `--strict`, sem `shell: bash`, só `main_*` e `ablation_*`) e `ensy/compare.py` l. 72 (`if args.strict and worst > args.tol`). A etapa nunca falha. Para quem avalia métricas, uma comparação que não falha não é teste de aceitação.
- **C12: concordo**; o texto do Apêndice A continua igual na `dev` (l. 1065 a 1066).
- **C13: concordo** (ver 1.9).
- **C14 e C15: concordo**, prioridade baixa. Acrescento a C15.6 que, se as Tabelas IV e VI forem fundidas, convém incluir Q_NX e a AUC de posto da Seção 1.1 na mesma linha.

## 2. Revisão dos meus próprios pontos

| Ponto da rodada 1 | Decisão | Motivo |
|---|---|---|
| P1. SNS não informativo; H3 "not their proportions" é artefato | **Reforço** | C8 chega ao mesmo resultado pelo lado do token ejetado; B mede o mesmo CV (0,036 a 0,058). Três evidências independentes. |
| P2. "GPT-2 most faithful" só vale para M_T | **Ajusto** | A subamostragem (1.9) mostra que Qwen > GPT-2 em Q_NX é robusto no t-SNE p5, mas no UMAP é empate. E o item 1.4 mostra que "BERT the least" depende da centralização. A correção do Resumo muda (ver 3.1, item 3). |
| P3. `metric="cosine"` dentro de t-SNE e Isomap | **Mantenho e amplio** | Junta-se a B4 numa única tabela de robustez ao pré-processamento (métrica e centralização). O sinal de B_NX do Isomap continua não robusto: troca com a métrica (rodada 1) e muda de magnitude com a centralização (Gemma +0,012 → +0,006; GPT-2 +0,008 → +0,026). |
| P4. Comparações dentro da dispersão entre sementes | **Fundo com C9** | Mesma correção: colunas na Tabela VII e uma regra explícita de ordenamento. |
| P5. Sinal de r_dens do PCA depende do conjunto de vizinhos | **Mantenho, complementado por B3** | B dá o mecanismo; eu dou a qualificação ("densidade aparente"). Acrescento: reportar r_dens também por Spearman (C8). |
| P6. R_NX(K) e AUC_lnK | **Fundo com C13 e C5** | Uma figura substitui a Fig. 4. |
| P7. Linhas de base nulas | **Reforço** | Agora com pureza 10-NN (0,36 a 0,37) e AUC de posto (0,51 a 0,52) para projeções aleatórias; é o que permite dizer que a separação global medida é das escolhas dos algoritmos. |
| P8. Silhouette com métricas diferentes nos dois espaços | **Retiro como ponto isolado** | Subsumido por B1/C10: o problema principal é a escala, não a métrica. Fica como detalhe dentro da correção 3.1, item 2. |
| P9. H1 quase infalsificável | **Mantenho, prioridade baixa** | Nenhum colega discordou; aceitável como limitação declarada se não for reformulada. |
| P10. Inicialização e parâmetros não escritos | **Mantenho, prioridade baixa** | |
| P11. B_NX,i só por linha | **Reforço (média)** | B5 e o item 1.5 mostram que o fenômeno que a decomposição por linha não vê (hubs) é justamente o que explica o BERT. |
| P12. Redação e citações | **Mantenho**; 12.4 é consenso dos três | |

## 3. Lista final priorizada (minha proposta de consenso)

### 3.1 DEVE mudar antes da defesa

1. **H3 e o SNS** (meu P1, C8). Resumo l. 74 a 76 e Discussão l. 936 a 941. Retirar "but not their proportions". Texto proposto para o Resumo: "UMAP separates the categories best and keeps the rank order and the linear correlation of the distances better than t-SNE at perplexity 30 in three of the four models; the scale-normalised stress cannot decide this on these data, because the original distances are concentrated (coefficient of variation below 0.06) and random layouts reach the same stress." Na Seção II-E, acrescentar a identidade SNS = √(1 − c²). Código: `distance_pearson` em `quality.global_structure` (trecho da rodada 1).

2. **"Every projection inflates category separation"** (B1, C10, meus P7 e P8). Resumo l. 68 a 70, Discussão l. 891 a 897 e l. 934 a 935. Texto proposto: "Second, projections inflate the global separation of the linguistic categories (Silhouette, DB) far more than they change their local coherence: the categories are already coherent among nearest neighbours in the original space (80% to 84% of the 10 nearest neighbours share the category, against 33% by chance), and a scale-free rank measure of separation rises moderately (from 0.66 to 0.70 in the original space to 0.70 to 0.87), most in UMAP." Análise: acrescentar à Tabela V (ou a uma tabela nova) a pureza 10-NN e a AUC intra/inter de posto em ℝ^d, nas cinco projeções e numa projeção aleatória. Código mínimo:
   ```python
   from scipy.stats import rankdata
   def separation_auc(D, labels):
       """P(within-category pair closer than between-category pair); 0.5 = chance, scale-free."""
       iu = np.triu_indices(len(labels), 1)
       w = (labels[:, None] == labels[None, :])[iu]
       r = rankdata(D[iu]); n1, n0 = w.sum(), (~w).sum()
       return 1 - (r[w].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

   def knn_purity(D, labels, K=10):
       D = D.copy(); np.fill_diagonal(D, np.inf)
       nn = np.argsort(D, axis=1, kind="stable")[:, :K]
       return float((labels[nn] == labels[:, None]).mean())
   ```

3. **Ordenamento entre modelos** (meu P2 ajustado, C9, B5, item 1.4). Resumo l. 70 a 72 e Discussão l. 906 a 913. Texto proposto: "Third, how faithfully a model's input-embedding space can be projected depends on the measure, the projection and the preprocessing: GPT-2 has the highest trustworthiness and overall quality under t-SNE at perplexity 30; under UMAP and t-SNE at perplexity 5 the leading model changes with the measure; and BERT's lower faithfulness is tied to strong hubs (one word is among the 10 nearest neighbours of 178 of the 438 words) that centring the vectors removes." Trocar "the oldest and smallest" por "the oldest decoder" (B9c).

4. **Declarar e testar o pré-processamento** (B4, meu P3, item 1.4). Seção II-A, l. 168 a 173: substituir "Normalisation does not remove the anisotropy ... it only makes cosine and Euclidean neighbourhoods coincide" pelo texto de B4 e acrescentar: "Cosine similarity is not invariant to translation, so the common direction shapes both the reference neighbourhoods and the projections; centring changes 8% (Qwen) to 29% (BERT) of the reference 10-NN sets. Table X reports the main measures with centred vectors and with the Euclidean metric inside t-SNE and Isomap." Código: uma opção `centre: bool` em `experiment.run_config` (`X = l2_normalise(X); if centre: X = l2_normalise(X - X.mean(0))`), aplicada ao mesmo tempo à referência e à projeção, e uma tabela curta de robustez (M_T, Q_NX, B_NX em K=10 para t-SNE p5, p30, UMAP e Isomap; canônico, centrado, euclidiano). Isto é prioridade alta porque muda uma conclusão do Resumo; o custo é uma execução do pipeline.

5. **Tabela VII de sensibilidade completa e regra de ordenamento** (meu P4, C9). Acrescentar Q_NX, SNS, DB e r_dens (os dados já estão em `results/sensitivity_c2416895b599.json`); declarar no protocolo: "an ordering is reported only when the two means differ by more than twice the larger SD across seeds and the paired token-subsample interval excludes zero". Aplicar ao texto: l. 899 ("UMAP reaches the highest trustworthiness in every model for K ≥ 10; at K = 5 t-SNE at perplexity 30 is higher"); Resumo ("better than t-SNE at perplexity 30").

6. **r_dens e células com ponto ejetado** (C8, meu P1). Reportar r_dens também por Spearman (ou só por Spearman) e marcar na Tabela VI as células de t-SNE p5 de GPT-2 e BERT, com o valor sem o ponto ejetado. Na Discussão (l. 886 a 889), trocar "occasionally" por números (quantos pontos com raio > 3 × p90 por modelo e semente).

7. **Figura do achado central legível** (C1). `docs/update_results.py` l. 117 e l. 138: marcadores e traços distintos por técnica; t-SNE p5 e p30 na mesma matiz com luminosidades bem diferentes.

8. **Referências e legendas erradas** (C3, B3, meu 12.4). Fig. 7 citada para o Qwen (l. 947); legenda da Fig. 1 ("curves" e "true, false and missing neighbours" que a figura não mostra); versão da interface na captura.

9. **CI que não falha** (C11). `.github/workflows/experiment.yml` l. 94 a 103: `shell: bash`, `--strict` com tolerância declarada por algoritmo, e incluir `sensitivity_*`. No texto (Seção III-E), dizer o que acontece quando a comparação falha. Apêndice A l. 1065: "with AVX2 and without AVX-512" (C12).

### 3.2 Recomendável

1. **Figura B_NX(K) e R_NX(K)** em K log, K = 1 a N−2, com faixa de sementes, um painel por modelo, substituindo a Fig. 4 (meu P6, C5, C13); coluna AUC_lnK na Tabela IV.
2. **Descritores do espaço original** (B5): d, dimensão intrínseca, norma do vetor médio, assimetria da k-ocorrência e maior hub, com e sem centralização; mais a fração de vizinhos ausentes atribuível aos 5 maiores hubs (item 1.5).
3. **Frequência como covariável** (B2): ρ(PC1, ID), controle por regressão, e fidelidade por token vs. log ID (item 1.2).
4. **Mecanismo da inversão de densidade** (B3, meu P5): "densidade aparente", fração da variância por categoria nos 3 CPs, nota com a variante de vizinhos originais; dizer que densMAP reporta R² e o ENSy reporta r.
5. **Linhas de base aleatórias** numa linha por modelo nas Tabelas IV e VI (meu P7), incluindo |B_NX| ≈ 0,006 a 0,009 de uma projeção sem estrutura.
6. **Figuras estáticas ortográficas**, raio constante, contagem de pontos fora do quadro (C7 a, b); "rotated or reflected" na l. 794.
7. **Hubs no visualizador** (meu P11): k-ocorrência original vs. projetada por token.
8. **Subamostragem de tokens** para as comparações entre modelos (C9, item 1.9).
9. Parâmetros de inicialização e demais padrões na Tabela III (meu P10); coluna "tied input/output" na Tabela I (B7); frase sobre a tabela de palavras do BERT (B8); paleta da sondagem (C2); recaptura de telas a partir dos layouts canônicos (C4); legibilidade em tamanho final (C6).

### 3.3 Pode ficar como limitação declarada

1. Partição de referência como "aproximação da classe dominante" no PTB, com ruído lexical e subclasses funcionais heterogêneas (B6), e o ID de token como proxy imperfeito de frequência (B2).
2. Com quatro modelos, qualquer relação entre propriedades do espaço (hubness, dimensão intrínseca) e fidelidade é descritiva (B5), mesmo com a evidência da centralização.
3. Cinco sementes dão uma estimativa grosseira do desvio (C9.5); suficiente para os sinais de B_NX do t-SNE, não para diferenças finas.
4. UMAP bit a bit só em processadores sem AVX-512 (já declarado; manter).
5. Uma única vista estática por layout 3D (C7 d) e a animação (C14), desde que as figuras não sejam usadas para afirmar densidade sem número.
6. H1 como hipótese descritiva, se não for reformulada com τ de Kendall entre ordenamentos (meu P9).
7. Uso só da tabela de *word embeddings* do BERT (B8), como escolha de comparabilidade.

## 4. Verificações executadas nesta rodada

1. `git diff c9be343 HEAD --stat` e diff de `docs/DOCS.tex` (Seção 0).
2. `r2.py`: AUC de posto intra/inter-categoria e pureza 10-NN em ℝ^d, nas 20 projeções canônicas e em 20 projeções ortogonais aleatórias por modelo; sobreposição dos 10-NN sem e com centralização; métricas do co-ranking dos layouts canônicos contra a referência centrada; k-ocorrência e hubs no original e em 3D; fração dos vizinhos ausentes atribuível aos 5 maiores hubs; ρ de Spearman entre fidelidade por token e log ID / log frequência PTB; r_dens por Pearson e Spearman (os valores de Pearson reproduzem o canônico em todas as 20 configurações).
3. `r3.py --centre`: t-SNE p5, p30 e Isomap refeitos com `ensy.projection.project` sobre vetores centrados e renormalizados, avaliados contra a referência centrada.
4. `r3.py --boot`: 100 subamostras pareadas de 80% dos tokens, Q_NX(10) de t-SNE p5, p30 e UMAP, diferenças entre modelos com IC 95% percentil.
5. `r4.py`: assimetria da k-ocorrência com e sem centralização; UMAP sobre dados centrados (indicativo, máquina com AVX-512).
6. Conferência dos números de C8 (SNS com e sem o ponto ejetado) e de C9.2 (M_T por K no JSON canônico); luminosidade L* das cores das curvas (C1); leitura de `.github/workflows/experiment.yml` l. 94 a 103, `ensy/compare.py` l. 72 e `docs/make_projection_gif.py` l. 64 a 67.

**Fontes abertas nesta rodada:** página do registro ACL de Suzuki et al. 2013, https://aclanthology.org/D13-1058/ (metadados; texto integral não verificado por limite de acesso). As demais fontes citadas são as da rodada 1, abertas por mim (Lee e Verleysen 2009; Smelser et al.; Kobak e Linderman; van der Maaten e Hinton; McInnes et al.; densMAP; Kraemer et al.) ou pelos colegas, com URL nas revisões deles (Beyer et al. 1999, Mu e Viswanath 2018, Gao et al. 2019, Radovanović et al. 2010, Espadoto et al. 2021, IEEE Author Center, GitHub Docs); não as reabri.

## 5. Recomendação

**Revisões maiores**, mantida. A rodada de discussão fortaleceu o achado central (o sinal de B_NX do t-SNE segue a perplexidade, agora também nos dados centrados, nos quatro modelos) e a contribuição instrumental. Ao mesmo tempo, mostrou que as outras duas conclusões do Resumo precisam ser reescritas: a inflação da separação é real na escala global, mas exagerada pela Silhouette e ausente na escala local; e o ordenamento entre modelos, em especial o BERT como menos fiel, depende da medida, da amostra de palavras e da centralização, que desfaz os hubs do BERT. Todas as correções da Seção 3.1 são de texto, de tabela ou de uma execução adicional do pipeline; nenhuma exige refazer o experimento principal.
