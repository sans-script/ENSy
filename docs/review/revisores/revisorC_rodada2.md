# Revisor C, rodada 2: discussão com os Revisores A e B

Especialidade: visualização científica, estatística descritiva e reprodutibilidade.

Material: repositório na branch `dev` (HEAD `c5b40dc`), revisões da rodada 1 (`revisorA_rodada1.md`, `revisorB_rodada1.md`, `revisorC_rodada1.md`), layouts canônicos `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`, embeddings `/mnt/user-data/uploads/embeddings/*.npy`, `results/*_c2416895b599.json`. Nada foi alterado em `/home/claude/ensy`. Scripts desta rodada: `/tmp/rc/r2.py`, `/tmp/rc/r2b.py`, `/tmp/rc/r2c.py` (rodados com `/home/claude/venv/bin/python -I`).

## 0. O que mudou entre `production` (c9be343) e `dev` (c5b40dc)

`git diff --stat c9be343 HEAD` mostra só quatro arquivos: `README.md`, `docs/AUDIT.md`, `docs/DOCS.tex` (l. 1009 a 1014) e `ensy/models.py` (leitura do token salvo por `hf auth login`). A Seção VI-B agora diz que o i9-13900K reproduziu as cinco configurações dos **quatro** modelos (Gemma 2 incluído, máx. 8,4·10⁻⁸ segundo o AUDIT). Isso fecha a lacuna do Gemma que a rodada 1 tratava como limitação, e eu considero o ponto resolvido.

Nenhum dos problemas da rodada 1 (dos três revisores) foi tocado nesse intervalo. Em particular, continuam como estavam: o passo de comparação da CI sem `--strict` e com `tee` (`.github/workflows/experiment.yml` l. 99, meu C11); o Apêndice A, passo 4, prometendo reprodução com "AVX2" (`DOCS.tex` l. 1065, meu C12); as notas das Tabelas IV, VI e VII citando o commit `62263974` e "seed 42" numa tabela de cinco sementes (l. 705, 768, 852); "Version 2.2.0" no título (l. 46) com capturas em v2.1.2.

## 1. Posição sobre os pontos principais dos colegas

Convenção: **Concordo**, **Concordo com ressalva**, **Discordo**. Todos os números novos abaixo vêm dos layouts canônicos do artefato de CI (que reproduzem as tabelas, inclusive UMAP), não de reprojeção local.

### 1.1 Revisor A, Problema 1 (SNS é não informativo; H3 "não as proporções" é artefato): **Concordo**

Evidência que reproduzi (`/tmp/rc/r2c.py`, `r2.py`):

- A identidade SNS = √(1 − c²), com c o cosseno não centrado entre o vetor das distâncias originais e o das projetadas, bate em **todas** as casas decimais impressas: GPT-2 t-SNE p=5, 0,4551 = 0,4551; GPT-2 UMAP, 0,4718 = 0,4718; BERT t-SNE p=30, 0,3317 = 0,3317. A aproximação SNS ≈ CV_δ/√(1+CV_δ²) erra por 0,01 a 0,03, o suficiente para preservar a ordem.
- Linhas de base (20 repetições por modelo, semente 0): projeção ortogonal aleatória SNS = 0,387 a 0,390 (DP ≤ 0,007); gaussiana i.i.d. 3D 0,389 a 0,392; bola uniforme i.i.d. 0,346 a 0,348 (DP ≈ 0,001). Números iguais aos do Revisor A. O t-SNE p=30 (0,332 a 0,349) empata com uma bola aleatória.

Acréscimo meu, que une A1 ao meu C8: o mesmo mecanismo explica a instabilidade do SNS do t-SNE p=5 entre sementes. Uma única palavra ejetada a ~6 raios-p90 (GPT-2 "in", BERT "analysts") aumenta muito o CV das distâncias projetadas, e o SNS acompanha o CV: retirá-la baixa o SNS de 0,455 para 0,363 (GPT-2) e de 0,469 para 0,390 (BERT), enquanto M_T, B_NX e ρ_D quase não mudam (rodada 1, C8). Ou seja, o SNS aqui mede "quão uniforme é a nuvem 3D", e o ponto ejetado é a maior fonte de não uniformidade.

Como deve aparecer: a coluna SNS sai das tabelas principais (ou fica, mas com uma linha "random uniform ball / random orthogonal projection" logo abaixo, para o leitor ver que ela não separa projeções de ruído). A decisão de H3 passa para ρ_D, a correlação de Pearson das distâncias r_D (Kobak e Linderman, como propõe A) e R_NX em K grande (ver 1.6). A identidade entra na Seção II-E em uma linha, porque também demonstra o intervalo [0, 1] que hoje é só afirmado.

### 1.2 Revisor A, Problema 2 (Q_NX vs M_T para ranquear modelos): **Concordo com ressalva**

Concordo que o ordenamento entre modelos muda com a medida e que isso não é ruído de semente. Fiz a subamostragem pareada de tokens (100 repetições, 80% sem reposição, mesma subamostra para os quatro modelos, K escalado para 8 para manter K/N) também para Q_NX (`/tmp/rc/r2b.py`). Diferenças pareadas, IC 95% percentil:

| Algoritmo | Par | ΔQ_NX | ΔM_T |
|---|---|---|---|
| t-SNE p=5 | Qwen − GPT-2 | **+0,033 [+0,018; +0,050]** | **−0,016 [−0,022; −0,006]** |
| t-SNE p=5 | BERT − Qwen | **−0,050 [−0,064; −0,033]** | −0,004 [−0,013; +0,007] |
| t-SNE p=5 | BERT − Gemma | −0,009 [−0,028; +0,008] | −0,009 [−0,018; +0,002] |
| t-SNE p=30 | Qwen − GPT-2 | **−0,020 [−0,036; −0,004]** | **−0,027 [−0,035; −0,016]** |
| t-SNE p=30 | GPT-2 − Gemma | **+0,062 [+0,048; +0,075]** | **+0,012 [+0,004; +0,020]** |
| t-SNE p=30 | BERT − Gemma | −0,013 [−0,031; +0,011] | **−0,025 [−0,035; −0,015]** |
| UMAP | Qwen − GPT-2 | +0,011 [−0,003; +0,025] | **−0,018 [−0,024; −0,008]** |
| UMAP | GPT-2 − Gemma | **+0,046 [+0,028; +0,063]** | +0,004 [−0,003; +0,012] |
| UMAP | BERT − Qwen | **−0,065 [−0,085; −0,046]** | −0,006 [−0,015; +0,003] |

Leitura:

1. A divergência que A aponta é real e forte no t-SNE p=5: Q_NX diz Qwen > GPT-2 e M_T diz o oposto, ambos com IC excluindo zero. Isso não é um erro de uma das medidas: M_T pondera as intrusões pelo quanto o intruso vem de longe, Q_NX só conta a sobreposição; o Qwen mantém mais vizinhos, mas os que perde são substituídos por intrusos mais distantes. Essa frase, com o número, é melhor evidência para H1 do que a formulação atual de H1.
2. **Ressalva:** a correção que A propõe para o Resumo ("by Q_NX, Qwen leads under t-SNE (perplexity 5) and UMAP") troca um ordenamento frágil por outro. Em UMAP, Qwen − GPT-2 em Q_NX tem IC [−0,003; +0,025]: a diferença excede o DP entre sementes (0,491 ± 0,004 vs 0,476 ± 0,002), mas não sobrevive à variação da amostra de palavras. E "BERT among the least" em Q_NX não se distingue do Gemma em nenhum dos três algoritmos.
3. O que é robusto nas duas medidas: BERT abaixo do Qwen em Q_NX nos três algoritmos estocásticos; GPT-2 acima do Gemma no t-SNE p=30 (nas duas medidas) e em Q_NX no UMAP; GPT-2 acima do Qwen no t-SNE p=30 (nas duas medidas).

Proposta: o Resumo não deve trazer "o modelo mais fiel / menos fiel". Deve dizer "the ranking of models depends on the measure (trustworthiness vs overall quality Q_NX) and, for most pairs, lies within the variation over word samples", e a evidência vai para uma **figura de diferenças pareadas** (ver 3, item D2). A regra de A no Problema 4 ("ordenamento só se as médias diferem mais que 2 DP de semente") é necessária, mas não suficiente: as duas fontes de variação (semente e amostra de palavras) devem ser exigidas juntas.

### 1.3 Revisor A, Problema 3 (`metric="cosine"` dentro de t-SNE e Isomap): **Concordo**

Confirmei no código instalado (`sklearn/manifold/_t_sne.py`, l. 1009 a 1011: "knn return the euclidean distance but we need it squared ... the method was derived using the euclidean method as in the input space") que a distância é elevada ao quadrado. Não reexecutei a comparação euclidiana vs cosseno. Consequência visual: o sinal de B_NX do Isomap não pode aparecer na Fig. 6 nem na Tabela IV como achado; se a configuração for mantida, ele deve vir marcado (por exemplo com † e nota "sign not robust to the input metric") e fora da discussão de comportamento.

### 1.4 Revisor A, Problema 4 (comparações dentro da dispersão de sementes; SNS e r_dens fora da tabela de sensibilidade): **Concordo**

É o mesmo achado do meu C9.3. Acrescento que o JSON de sensibilidade guarda só média, DP, mínimo e máximo, não os valores por semente; para desenhar os cinco pontos (recomendação de mostrar dados brutos quando n é pequeno) o `experiment.py` precisa gravá-los. Ver 3, item R7.

### 1.5 Revisor A, Problema 5 (r_dens depende do conjunto de vizinhos): **Concordo**, e junto com meu C8

São dois problemas independentes da mesma medida: (a) qual vizinhança define o raio projetado (A5) e (b) correlação de Pearson sobre log-raios, sensível a um único ponto ejetado (C8: r_dens do GPT-2 t-SNE p=5 vai de 0,282 a 0,484 sem "in"). A correção conjunta: reportar r_dens com Spearman, declarar que R_K^Y usa os vizinhos projetados ("densidade aparente") e dar a variante com vizinhos originais em nota.

### 1.6 Revisor A, Problema 6 (R_NX(K) e AUC_lnK): **Concordo**

Conferi a definição na fonte (Kraemer et al., R Journal 2018, Eq. 18 e 19: R_NX = ((n−1)Q_NX − K)/(n−1−K), 0 = aleatório, 1 = perfeito; AUC com K em escala log, que "favors methods that preserve local distances"), https://journal.r-project.org/archive/2018/RJ-2018-039/RJ-2018-039.pdf .

Testei se a vantagem do UMAP sobre t-SNE p=30 em K grande, que A usa para dar a H3 uma leitura por postos, sobrevive à amostra de palavras: R_NX(K ≈ 100) UMAP − t-SNE p=30, 40 subamostras pareadas: Qwen +0,022 [+0,015; +0,031]; GPT-2 +0,009 [+0,002; +0,015]; Gemma +0,012 [+0,002; +0,023]; BERT +0,004 [−0,006; +0,017]. Robusta em três modelos, não no BERT. Isso deve estar no texto de H3 com essa ressalva.

Sobre a figura: R_NX(K) para K = 1..N−2 em eixo log é a representação padrão do arcabouço (a própria função `plot_R_NX` do pacote faz isso, segundo o artigo acima). Para t-SNE as faixas de semente podem ser calculadas em qualquer máquina (t-SNE é bit a bit idêntico inclusive em AVX-512, README §12); para UMAP, só no runner sem AVX-512 da CI. Ver 3, item D1.

### 1.7 Revisor A, Problema 7 (linhas de base aleatórias): **Concordo com ressalva**

Concordo que as tabelas precisam de uma linha de base nula e reproduzo os números de A (`/tmp/rc/r2.py`, 20 repetições): projeção ortogonal aleatória B_NX(10) = +0,005 a +0,007 (DP 0,003 a 0,004), Q_NX 0,045 a 0,050, M_T 0,55 a 0,56, ρ_D 0,07 a 0,11.

**Ressalva 1 (B_NX).** A projeção ortogonal aleatória não é a linha de base "neutra" de B_NX: uma projeção linear só colapsa, nunca rasga, então é intrusiva por construção. Um layout sem estrutura nenhuma (gaussiana i.i.d. ou bola uniforme em 3D) dá B_NX(10) = 0,000 ± 0,002 a 0,003 nos quatro modelos, como esperado pela simetria de LT_K e UT_K num co-ranking uniforme. Então a frase proposta por A, "|B_NX| ≲ 0,01 é indistinguível de uma projeção aleatória", mistura duas referências. Proponho duas referências explícitas: (i) nulo sem estrutura, faixa ±0,005 (2 DP) em K = 10, para decidir "neutro"; (ii) projeção linear aleatória, +0,006 ± 0,003, como referência de "comportamento linear típico". Com isso, Gemma UMAP (+0,005 na semente 42; −0,006 a +0,023 nas sementes) e GPT-2 UMAP em K ≤ 10 (−0,009 a +0,014) são neutros, e Isomap Gemma/BERT (+0,012) fica acima do nulo, mas próximo da referência linear, o que reforça não interpretá-lo (ver 1.3).

**Ressalva 2 (Silhouette).** A usa a projeção aleatória para concluir que "a inflação vem das direções escolhidas pelos algoritmos, não da redução de dimensão". É verdade, mas não responde à objeção do Revisor B: a projeção aleatória também destrói a coesão por vizinhança (neighbourhood hit com K = 10: 0,36 a 0,38, contra 0,77 a 0,84 no espaço original e 0,33 ao acaso). Ela é um limite inferior de estrutura, não um controle para a compressão de escala que comprime a Silhouette em ℝ^d. A e B estão ambos certos e a solução é a mesma: comparar espaços com uma medida de posto (1.9).

### 1.8 Revisor A, Problemas 8 a 12: **Concordo**

P8 é o meu C10 (Silhouette com métricas diferentes). P9: concordo que H1 é quase infalsificável; do ponto de vista de visualização, a forma natural de mostrar H1 é um **mapa de postos** (configurações × medidas, célula = posto 1 a 5 dentro do modelo) com o τ de Kendall entre pares de medidas; ver 3, item R3. P11: os meus números de hubness (1.11) mostram que a decomposição por coluna é exatamente onde a perda dos hubs aparece. P12.4 coincide com meu C3.3.

### 1.9 Revisor B, Problema 1 ("toda projeção infla a separação" é artefato de concentração): **Concordo**

Chegamos independentemente à mesma conclusão (meu C10 com neighbourhood hit K = 7; B com pureza K = 10). Recalculei com K = 10 sobre os layouts canônicos:

| Modelo | ℝ^d | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap | ortogonal aleatória |
|---|---|---|---|---|---|---|---|
| Qwen | 0,830 | 0,800 | 0,805 | 0,808 | 0,870 | 0,818 | 0,361 |
| GPT-2 | 0,836 | 0,817 | 0,841 | 0,836 | 0,854 | 0,849 | 0,368 |
| Gemma 2 | 0,822 | 0,832 | 0,815 | 0,831 | 0,852 | 0,844 | 0,379 |
| BERT | 0,768 | 0,810 | 0,812 | 0,783 | 0,852 | 0,800 | 0,362 |

As colunas ℝ^d, PCA e Isomap coincidem com a tabela de B; t-SNE e UMAP diferem em até 0,012 porque B reprojetou localmente (UMAP não é bit a bit nesta máquina). Recomendo que todas as novas análises usem os layouts do artefato de CI, como já fazem as figuras.

A única "inflação" robusta de coesão local é a do UMAP (+0,016 a +0,084). No BERT todas as projeções aumentam a coesão (0,768 no original), o que é coerente com a hubness forte do BERT (1.11): hubs de outra categoria contaminam vizinhanças no original e desaparecem em 3D. Como deve aparecer: uma coluna NH(10) na tabela unificada (meu C15.6), com a linha ℝ^d e a linha "ortogonal aleatória", e a frase do Resumo reformulada (3, item M2).

### 1.10 Revisor B, Problema 2 (frequência como confundidor): **Concordo**, e acrescento um efeito sobre a fidelidade por token

Não recalculei ρ(PC1, ID) nem o emparelhamento por frequência; aceito os números de B (script dele em `scriptsB/`). Usando o ID do token como proxy de frequência (a mesma aproximação de B, também não verificada por mim para cada tokenizador), medi se a **fidelidade por token** depende da frequência: preservação da vizinhança de cada token (fração dos 10-NN originais mantidos em 3D) contra log ID, Spearman (`/tmp/rc/r2.py`):

- BERT: −0,31 (PCA), −0,51 (t-SNE p5), −0,45 (p30), −0,50 (UMAP), −0,45 (Isomap). Palavras raras são sistematicamente pior projetadas.
- Gemma 2: +0,02, +0,16, +0,18, +0,34, +0,06. O oposto, mais fraco.
- Qwen e GPT-2: −0,24 a +0,04.
- Já o B_NX,i por token tem |ρ| ≤ 0,13 com log ID em todas as 20 configurações.

Duas consequências para o artigo. (a) A comparação entre modelos (1.2) pode estar confundida pela frequência: a menor fidelidade do BERT concentra-se nas palavras raras, e a amostra tem frequências diferentes por categoria (B2.1). (b) O mapa de comportamento por token (Fig. 2) **não** é um mapa de frequência disfarçado, o que é uma boa notícia e deve ser dito. Como deve aparecer: ver 3, item M6 (tabela por tercil de frequência e gráfico de dispersão), e um modo de cor "log token ID" no visualizador.

### 1.11 Revisor B, Problema 5 (hubness e dimensão intrínseca): **Concordo com ressalva**

Reproduzi a assimetria da k-ocorrência (K = 10): Qwen 1,36, GPT-2 1,58, Gemma 5,21, BERT 6,85; maior hub do BERT "disclosed" com 178. Fonte para o fenômeno: Radovanović et al., JMLR 11, 2010 ("this distribution becomes considerably skewed as dimensionality increases"), https://www.jmlr.org/papers/v11/radovanovic10a.html .

Ressalva: os dados não sustentam hubness como explicação do M_T mais baixo do BERT, e é preciso dizer o mecanismo certo.

1. Em **todas** as 20 projeções a assimetria cai para −0,19 a +0,37 e a maior k-ocorrência fica entre 18 e 24. A hubness é removida por qualquer projeção para 3D, de modo que ela não discrimina técnicas.
2. Os hubs perdem quase todas as suas entradas: "disclosed" 178 → 0 (t-SNE p5), 5 (p30), 11 (UMAP), 3 (Isomap); Gemma "in" 135 → 6 a 20. Isso aparece como vizinhos ausentes (extrusões) nas **colunas** do co-ranking, isto é, na decomposição por coluna que A sugere no Problema 11, e não no B_NX,i por linha que o artigo mostra.
3. Por linha, tokens com k-ocorrência alta preservam **melhor** a própria vizinhança: ρ(preservação_i, k-ocorrência) = +0,22 a +0,57 em 19 das 20 configurações (Gemma UMAP +0,05). Os mal projetados são os anti-hubs, não os hubs.
4. Contraexemplo entre modelos: o GPT-2, com o melhor M_T, tem mais anti-hubs (10 tokens com k-ocorrência 0) que o BERT (7); o Gemma tem hubness alta e M_T intermediário.

Então concordo com B que é descritivo, e proponho reformular o mecanismo: "hubs of the original space lose almost all their in-links in every projection (BERT 'disclosed': 178 → 0 to 11), so hubness explains where missing neighbours concentrate, not which model projects best". Figura: ver 3, item R5.

### 1.12 Revisor B, Problemas 3, 4, 6 a 9: **Concordo**

P3 (mecanismo da inversão de densidade do PCA): concordo e combina com A5: a inversão é de densidade **aparente**, e o mecanismo de B (palavras de conteúdo comprimidas perto da origem do subespaço dos 3 CPs) é exatamente o que uma figura de distribuição por categoria mostraria. A Fig. 7 citada errado (meu C3.3, A12.4, B3) deve ser trocada por essa figura (3, item M5). P4 (anisotropia com citação de representações contextuais): fora da minha área, concordo; tabela de descritores do espaço original (3, item R4). P6 (ruído da partição): concordo; no visualizador, tokens com `category_share` < 0,8 podem ganhar contorno. P7 a P9: concordo; baixa prioridade.

## 2. Pontos meus revistos à luz dos colegas

1. **C9.1 (ordenamento entre modelos).** Estendi a subamostragem a Q_NX (1.2). A conclusão fica mais forte que na rodada 1: além de "GPT-2 mais fiel" valer só para M_T em t-SNE p=30, as duas medidas discordam com IC excluindo zero no t-SNE p=5. Mudo a correção proposta: em vez de reescrever o ranking, retirá-lo do Resumo e mostrar as diferenças pareadas numa figura. Com K escalado (8 em 350 palavras), os IC de M_T mudaram um pouco em relação à rodada 1 (UMAP GPT-2 − Gemma: +0,004 [−0,003; +0,012], antes +0,001 [−0,006; +0,008]); a leitura é a mesma.
2. **C9.4 (critério de "próximo de zero" para BERT t-SNE p=5).** Na rodada 1 eu disse que seria negativo nas cinco sementes. Com mínimo e máximo do JSON: em K = 10, BERT p=5 vai de −0,009 a +0,002 (inclui zero), e em K = 5 de −0,003 a +0,008. Só em K = 20 é negativo nas cinco (−0,012 a −0,003). Retiro a acusação de assimetria de leitura para K ≤ 10: "close to zero" é defensável ali. Mantenho o pedido de critério explícito, agora concreto: neutro se o intervalo das sementes contém zero ou se |média| < 0,005 (2 DP do nulo sem estrutura, 1.7).
3. **C10 (Silhouette vs medida de posto).** Unifico com B1 usando K = 10 (o K principal do co-ranking) em vez de K = 7. Corrijo uma frase minha: em K = 10 o t-SNE p=5 não reduz a coesão no GPT-2 (0,841 vs 0,836); a redução vale para PCA e t-SNE no Qwen e para PCA no GPT-2. Acrescento a linha de base aleatória (0,36 a 0,38) à tabela.
4. **C8 (ponto ejetado).** Para SNS, o ponto perde importância porque o SNS deve sair da decisão de H3 de qualquer modo (1.1); o ponto ejetado vira a explicação da instabilidade do SNS. Para r_dens continua alta prioridade (1.5). O pedido de quantificar o artefato (quantos pontos com raio > 3× p90 por modelo e semente) se mantém, porque ele também corta pontos nas figuras (C7.2).
5. **C13 (figura do achado central com incerteza).** Amplio para uma figura de duas linhas, B_NX(K) e R_NX(K), com faixa entre sementes e faixa do nulo (3, item D1). Ela substitui a Fig. 4 (C5) e incorpora A6.
6. **C11 e C12.** Mantidos sem mudança: continuam presentes na `dev`. A reprodução do Gemma na workstation melhora a evidência de independência de processador, mas a CI continua sem falhar quando os números divergem.
7. **C1, C3, C7.** Mantidos. Acrescento que todas as figuras novas propostas abaixo devem nascer com a codificação de C1 (Okabe-Ito, marcador por técnica, traço tracejado para t-SNE, rótulo direto), senão a revisão cria figuras novas com o mesmo defeito.

## 3. Lista final priorizada

Regra geral para todas as análises novas: rodar num script versionado (por exemplo `docs/review_analyses.py`) que lê os layouts do artefato de CI, grava um JSON em `results/` e é consumido por `docs/update_results.py`, como já acontece com as tabelas. Isso mantém a regra 1 e a regra 9 de Sandve et al. (2013), https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003285 .

### DEVE mudar antes da defesa

**M1. Ordenamento de modelos no Resumo e na Discussão** (A2, C9.1). Correção: remover "GPT-2 has the most faithful ... BERT ... the least" e escrever: "The ranking of models depends on the measure: trustworthiness and the overall quality Q_NX disagree under t-SNE (perplexity 5), and most pairwise differences lie within the variation over word samples. BERT is below Qwen 2.5 in Q_NX under t-SNE and UMAP." Regra de decisão declarada na Seção III-E: uma diferença só é reportada como ordenamento se o IC 95% pareado por subamostragem de palavras exclui zero **e** |Δ média| > 2 × o maior DP entre sementes.
- Figura nova (D2): *forest plot* de diferenças pareadas. Linhas = pares de modelos (6), colunas de painéis = algoritmo (t-SNE p5, p30, UMAP), dois marcadores por linha (M_T círculo, Q_NX quadrado), barra = IC 95%, linha vertical em zero. É a forma de estimação recomendada em vez de comparar médias pontuais (Ho et al., "estimation instead draws the analyst's attention to the question of 'How much?'", preprint em https://www.biorxiv.org/content/10.1101/377978v2.full ; título e autores não confirmados na página aberta).

**M2. "Every projection inflates category separation"** (B1, C10, A7, A8). Correção do Resumo: "Projections inflate the global separation of the categories (Silhouette, Davies-Bouldin), whose values in the original space are compressed by distance concentration; local category coherence, already 0.77 to 0.84 in the original space (chance 0.33, random projection 0.36 to 0.38), changes by −0.03 to +0.08 and increases consistently only under UMAP."
- Tabela: coluna NH(10) na tabela de resultados, com linha "ℝ^d" e linha "random orthogonal projection (mean ± SD, 20)" por modelo; Silhouette do espaço original com a corda euclidiana como valor principal e o cosseno entre parênteses; contraste relativo das distâncias (DP/média) na linha ℝ^d.
- Figura opcional: *dot plot* por modelo, eixo x = NH(10), um ponto por configuração, linha vertical no valor ℝ^d e faixa cinza da projeção aleatória.

**M3. H3 sem SNS** (A1, C8). Correção: Discussão e Resumo conforme A1 (texto proposto por A), mais a ressalva do BERT em R_NX (1.6). Seção II-E com a identidade SNS = √(1 − c²).
- Tabela: substituir a coluna SNS pela correlação de Pearson das distâncias r_D (manter ρ_D); SNS vai para o apêndice com as três linhas de base (ortogonal 0,387 a 0,390; gaussiana 0,389 a 0,392; bola 0,346 a 0,348).

**M4. Incerteza do achado central e figura de comportamento** (C13, A6, 1.7). Correção: substituir a Fig. 4 por uma figura de 2 × 4 painéis (D1). Linha de cima: B_NX(K), K = 5..20 (ou 1..50 se rodar o laço), t-SNE p5, t-SNE p30, UMAP, linha = média das 5 sementes, faixa = mínimo a máximo das sementes (com n = 5 é mais honesto que ±1 DP), faixa cinza horizontal = nulo sem estrutura (±0,005 em K = 10, recalculada por K). Linha de baixo: R_NX(K), K = 1..436, eixo x log, cinco técnicas, faixa por subamostragem de palavras, AUC_lnK na legenda. Um painel por modelo, mesma ordem de modelos das tabelas (C15.2), cores e marcadores de C1. A legenda define "neutro" com o critério do item 2 da Seção 2.
- Tabela: coluna AUC_lnK na tabela principal.

**M5. Inversão de densidade do PCA** (B3, A5, C3.3, C8). Correção: texto "PCA inverts the apparent local density in three of the four models", r_dens com Spearman (Pearson entre parênteses), mecanismo de B3 em uma frase, e a referência à figura corrigida.
- Figura nova: para Qwen e Gemma (ou os quatro), *box/violin plots* de log R_10 por categoria, lado a lado "ℝ^d" e "PCA", com os pontos individuais sobrepostos. Substitui o apoio atual na Fig. 7, que é uma vista 3D única e do modelo errado.

**M6. Frequência como covariável** (B2, 1.10). Correção mínima: subseção "Frequency as a covariate" com (a) os números de B (ρ(PC1, ID), Silhouette só com [log ID, comprimento], pureza após regredir log ID e comprimento) e (b) a dependência da fidelidade por token na frequência (BERT ρ ≈ −0,5; Gemma até +0,34) e a independência de B_NX,i (|ρ| ≤ 0,13).
- Tabela nova: linhas = modelo × tercil de log ID (raras, médias, frequentes), colunas = preservação média dos 10-NN e B_NX médio por tercil, para t-SNE p30 e UMAP.
- Figura (suplementar): dispersão preservação_i × log ID por modelo, cor por categoria, com curva suavizada.

**M7. Figuras de projeção honestas** (C7). Correção: projeção ortográfica e raio constante nas figuras estáticas; escala que contém todos os pontos ou setas na borda com contagem na legenda; `procrustes_rotation` com correção de determinante ou texto "rotated or reflected". Sem isso, as leituras de densidade das legendas (Fig. 7) não se sustentam.

**M8. Paleta e legendas** (C1, C3). Correção: Okabe-Ito, marcador por técnica, t-SNE p5 e p30 com a mesma matiz e luminosidades distintas, tracejado para t-SNE, rótulo direto; teste de simulação de CVD em `update_results.py`. Legenda da Fig. 1 reescrita; versão da interface igual à do título.

**M9. Reprodutibilidade verificável** (C11, C12). Correção: `shell: bash` no passo de comparação, `--strict` com tolerância declarada no artigo (1e−6 para PCA, PCA-NC e Isomap; zero para t-SNE e UMAP no runner sem AVX-512), incluir `sensitivity_*`; Apêndice A passo 4 "with AVX2 and without AVX-512"; notas das tabelas com o commit que gerou os números e "seeds {0, 1, 2, 3, 42}" na Tabela VII.

**M10. Sinal do Isomap** (A3, 1.3, 1.7). Correção mínima: marcar o B_NX do Isomap com † ("not robust to the input metric; within the linear-projection reference") na tabela e na Fig. 6, e retirar a interpretação da Discussão (l. 904). A correção preferida de A (rodar com `metric="euclidean"`) é recomendável (R1), porque muda os números canônicos e exige refazer CI, figuras e texto.

### Recomendável

- **R1.** `metric="euclidean"` em t-SNE e Isomap sobre os vetores normalizados (A3), com tabela curta de robustez cosseno vs euclidiana.
- **R2.** Tabela VII ampliada: Q_NX, DB, r_D, r_dens (Spearman), NH(10), média ± DP e [mín; máx] (A4, C9.3). O JSON já tem DB e SNS.
- **R3.** H1 testável (A9): **mapa de postos** (*heatmap*), linhas = cinco configurações, colunas = medidas (M_T, Q_NX, AUC_lnK, ρ_D, r_D, NH(10), r_dens), célula = posto dentro do modelo, um painel por modelo, com o τ de Kendall entre Q_NX e ρ_D no título de cada painel.
- **R4.** Tabela de descritores do espaço original (B4, B5): d, dimensão intrínseca TwoNN, razão de participação, norma do vetor médio, contraste relativo das distâncias, NH(10), assimetria da k-ocorrência, maior hub, número de anti-hubs (Qwen 2, GPT-2 10, Gemma 3, BERT 7).
- **R5.** Figura de hubness (B5, 1.11): histograma de k-ocorrência em eixo y log, original vs as cinco projeções, um painel por modelo; no texto, o mecanismo reformulado. No visualizador, a decomposição por coluna (A11) como modo "times this token is a false / missing neighbour".
- **R6.** Linhas de base como função do código (`random_projection_baseline` e layout i.i.d.) e expostas nas tabelas e figuras, não só no texto (A7).
- **R7.** Gravar os valores por semente em `sensitivity_*.json` (hoje só média, DP, mín, máx), para que as figuras mostrem os cinco pontos.
- **R8.** C2 (cores e forma na sondagem), C4 (recapturar telas com os layouts canônicos), C6 (tamanho de fonte final 9 pt), C14 (GIF com transição e órbita separadas), C15 (redação).
- **R9.** Parâmetros completos (init espectral do UMAP, `early_exaggeration`, etc.) na tabela de parâmetros (A10); coluna "tied input/output" na Tabela I (B7); frase sobre BERT só com a tabela de palavras (B8).
- **R10.** Robustez da partição (B6): repetir a tabela principal sem as formas com `category_share` < 0,8, uma linha por modelo com a diferença.

### Pode ficar como limitação declarada

- **L1.** UMAP não reproduz bit a bit em processadores com AVX-512 (já declarado; com o Gemma resolvido, a frase da Seção VI-B está completa).
- **L2.** Cinco sementes estimam o DP grosseiramente (IC do DP de ~0,6× a ~2,9×); a subamostragem de palavras avalia layouts fixos, não reprojeta. Declarar as duas coisas junto com a regra de decisão de M1.
- **L3.** ID do token como proxy de frequência no corpus de treino, e ausência de uma amostra pareada por frequência (B2d).
- **L4.** Quatro modelos: hubness, dimensão intrínseca e anisotropia ficam descritivas, sem afirmação causal sobre por que um modelo projeta melhor.
- **L5.** Ruído lexical da partição (classe de maioria no PTB), caso R10 não seja feito.
- **L6.** Figuras estáticas mostram uma vista de um layout 3D; a medida é sempre calculada em 3D (já declarado; manter após M7).

## 4. Verificações executadas nesta rodada

1. `git log`, `git status` e `git diff c9be343 HEAD` na `dev`; leitura de `experiment.yml` l. 99 e `DOCS.tex` l. 46, 705, 768, 852, 1006 a 1014, 1065.
2. `/tmp/rc/r2.py`: para os quatro modelos, linhas de base (20 projeções ortogonais aleatórias, 20 gaussianas i.i.d., 20 bolas uniformes) de B_NX(10), Q_NX, M_T, SNS, ρ_D e NH(10); k-ocorrência original e nos 20 layouts canônicos; destino dos três maiores hubs; Spearman da preservação por token e de B_NX,i com log ID e com k-ocorrência; NH(10) original e projetado.
3. `/tmp/rc/r2b.py`: anti-hubs; subamostragem pareada de palavras (100 × 80%, K = 8) para ΔQ_NX e ΔM_T entre pares de modelos em t-SNE p5, p30 e UMAP; ΔR_NX(K ≈ 100) UMAP − t-SNE p30 (40 subamostras, K = 80).
4. `/tmp/rc/r2c.py`: identidade SNS = √(1 − c²) e aproximação por CV_δ em seis configurações.
5. Leitura de média, DP, mínimo e máximo de B_NX por K em `results/sensitivity_c2416895b599.json`.
6. Leitura de `sklearn/manifold/_t_sne.py` (l. 940 a 945 e 1009 a 1011) no ambiente instalado.
7. Fontes abertas nesta rodada: Kraemer et al. 2018 (R Journal, PDF); Radovanović et al. 2010 (página JMLR); preprint de estimation plots no bioRxiv (texto aberto, título e autores não confirmados na página). As demais fontes citadas foram abertas na rodada 1 (minha ou dos colegas, conforme indicado em cada revisão).
8. Não reexecutei t-SNE, UMAP nem Isomap; não verifiquei o efeito de `metric="euclidean"` (número de A) nem ρ(PC1, ID) e o controle por regressão (números de B).

## 5. Recomendação após a discussão

Mantenho **revisões maiores**. Os três revisores convergem em três pontos que atingem o Resumo: H3 apoiada no SNS (A1, confirmado), "toda projeção infla a separação" (B1, C10, convergência independente) e o ordenamento de modelos (A2, C9, agora com evidência de que nem M_T nem Q_NX sustentam um ranking único). As três correções usam dados e layouts que já existem. O achado central sobre o sinal de B_NX do t-SNE resiste a tudo que os três testamos (sementes, métrica de entrada, nulo sem estrutura: p=30 fica de −0,018 a −0,043, muito fora da faixa ±0,005), e deve ser apresentado com a figura de incerteza proposta em M4.

Itens da memória do usuário usados: nenhum.
