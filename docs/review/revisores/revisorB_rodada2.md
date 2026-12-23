# Revisão por pares, Revisor B, rodada 2: discussão com os Revisores A e C

Especialidade: geometria de espaços de embeddings (anisotropia, frequência, hubness, embeddings de entrada vs. contextuais, tokenizadores), semântica distribucional e categorias gramaticais.

Material: minha rodada 1 (`revisorB_rodada1.md`), as rodadas 1 e 2 dos colegas (`revisorA_rodada1.md`, `revisorA_rodada2.md`, `revisorC_rodada1.md`, `revisorC_rodada2.md`); repositório `/home/claude/ensy` na branch `dev` (HEAD `c5b40dc`); layouts canônicos `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`; embeddings `/mnt/user-data/uploads/embeddings/*.npy`. Nada em `/home/claude/ensy` foi alterado. Scripts novos em `/home/claude/review/revisores/scriptsB/` (`r2_metric.py`, `r2_stats.py`, `r2_centre.py`, `r2_ulp.py`), rodados com `/home/claude/venv/bin/python -I`.

## 0. Observações preliminares

**0.1 Estado do repositório.** O diff `c9be343..c5b40dc` só toca `README.md`, `docs/AUDIT.md`, `ensy/models.py` e as l. 1009 a 1015 de `docs/DOCS.tex` (Gemma 2 reproduzido também no i9-13900K). Nenhuma afirmação criticada pelos três revisores mudou. A árvore de trabalho, porém, tem alterações **não commitadas** em `ensy/coranking.py`, `ensy/experiment.py`, `ensy/projection.py` e `ensy/quality.py` (`git status --short`), que já implementam parte do que pedimos: `experiment.centred()`, descritores do espaço original com hubness e `run_robustness()` com as variantes `centred`, `euclidean` e `exact`. Não avaliei esse código como parte do artigo (não está no PDF nem num commit), mas comento na Seção 3 uma correção concreta que ele precisa (sementes).

**0.2 Correção de um erro meu da rodada 1.** Na rodada 1 escrevi que "PCA, t-SNE e Isomap reproduzem o canônico nesta máquina". Para o t-SNE isso era falso **nos meus scripts**: eu normalizava os vetores em float64 e convertia para float32, enquanto o ENSy normaliza em float32 (`ensy/models.py`, `l2_normalise`). A diferença é de no máximo 2,98·10⁻⁸ por coordenada (1 ulp), mas muda o layout do t-SNE inteiro (`r2_ulp.py`):

| t-SNE p=5, semente 42 | M_T(10) | Q_NX(10) | B_NX(10) | ponto mais afastado (raio/p90) | máx. diferença do layout canônico |
|---|---|---|---|---|---|
| GPT-2, `l2_normalise` do ENSy | 0,896 | 0,444 | +0,0151 | `in` (6,2) | 0 |
| GPT-2, float64 → float32 | 0,899 | 0,464 | +0,0304 | `itself` (1,2) | 142 unidades |
| BERT, `l2_normalise` do ENSy | 0,877 | 0,433 | −0,0062 | `analysts` (6,1) | 0 |
| BERT, float64 → float32 | 0,878 | 0,427 | −0,0027 | `purchasing` (6,3) | 171 unidades |

Consequências: (a) os valores de t-SNE e UMAP da minha Análise 3 da rodada 1 não são canônicos; a tabela de pureza da Revisora C (rodada 2, 1.9), feita com os layouts do artefato de CI, substitui a minha (as diferenças são de até 0,02); (b) os números de PCA, Isomap e do espaço original continuam válidos (são determinísticos e não caóticos); (c) isso é, por si, um achado relevante para o artigo, discutido em 1.6.

## 1. Posição sobre os pontos dos colegas

### 1.1 SNS não informativo e H3 "not their proportions" (A, P1; C, C8): **Concordo**

Não recalculei a identidade SNS = √(1 − c²); ela foi verificada de forma independente por A (20 configurações) e por C (seis configurações, todas as casas impressas). O meu "contraste relativo" da rodada 1 (DP/média das distâncias: 0,036 / 0,051 / 0,052 / 0,058) é exatamente o CV que A usa. Do ponto de vista da geometria de embeddings, isto é o esperado: em vetores unitários de alta dimensão as distâncias se concentram (Beyer et al. 1999, https://link.springer.com/chapter/10.1007/3-540-49257-7_15 , aberto na rodada 1), e qualquer medida baseada em valores de distância, não em postos, herda a compressão. SNS, Silhouette e DB no espaço original sofrem do mesmo problema, e por isso a correção de H3 e a de "every projection inflates" (1.2) devem ser escritas juntas, com a mesma justificativa.

### 1.2 Separação das categorias (meu B1, C10; A, ressalva da rodada 2): **Aceito a ressalva de A**

A tem razão em que fui longe demais ao dizer que "is largely produced by the projection" não se sustenta. A AUC de posto intra/inter (A, rodada 2, 1.1) mede separação **global** sem depender da escala e mostra aumento real em 19 de 20 configurações (forte no UMAP, moderado no PCA). Confirmo a outra metade com a mesma linha de base de A e C: a pureza 10-NN de 20 projeções ortogonais aleatórias é 0,358 ± 0,014 (Qwen), 0,382 ± 0,024 (GPT-2), 0,366 ± 0,023 (Gemma 2), 0,367 ± 0,029 (BERT), contra 0,768 a 0,836 no original (`r2_metric.py`). A redação de consenso fica: localmente as projeções quase não mudam a coesão; globalmente a separação cresce de fato; a Silhouette exagera o tamanho desse crescimento porque comprime o valor de partida. Concordo também com C (rodada 2, 1.7, ressalva 2) que a projeção aleatória é um limite inferior de estrutura e não um controle da compressão de escala; as duas coisas precisam aparecer.

### 1.3 `metric="cosine"` dentro de t-SNE, Isomap e UMAP (A, P3): **Concordo com o diagnóstico, com ressalva sobre o remédio**

Conferi no scikit-learn instalado (1.6.1): com Barnes-Hut, `sklearn/manifold/_t_sne.py` l. 1009 a 1014 eleva ao quadrado a distância do k-NN ("knn return the euclidean distance but we need it squared ... Not sure of the implication of using a different metric"); no ramo exato, l. 957 a 958, `if self.metric != "euclidean": distances **= 2`. A leitura geométrica que acrescento: em vetores unitários, corda² = 2(1 − cos θ). Logo

- t-SNE com `metric="euclidean"` usa o núcleo exp(−(1 − cos)/σ²), isto é, a distância de cosseno **linear** no expoente, que é o que um leitor de PLN espera de "t-SNE com cosseno";
- t-SNE com `metric="cosine"` (o canônico) usa exp(−(1 − cos)²/2σ²), um núcleo sobre o **quadrado** da distância de cosseno (a quarta potência da corda);
- Isomap com cosseno soma 1 − cos = corda²/2 ao longo do grafo; o UMAP com cosseno usa 1 − cos linearmente (corda²/2), com euclidiana usaria a corda.

Ou seja, hoje cada algoritmo vê uma transformação diferente da mesma geometria, e a frase da Seção II-A (l. 169 a 173) só vale para as métricas de avaliação. Medi o efeito nos quatro modelos (semente 42, K = 10, vetores do caminho float64 → float32 de 0.2, igual nos dois braços; t-SNE é caótico, então leio as diferenças contra o DP entre sementes, ~0,005 em B_NX e ~0,007 em Q_NX):

| Modelo | t-SNE p5 B_NX cos → euc | t-SNE p30 B_NX cos → euc | Isomap B_NX cos → euc | Isomap Q_NX cos → euc |
|---|---|---|---|---|
| Qwen | +0,008 → +0,007 | −0,043 → −0,038 | +0,028 → +0,006 | 0,248 → 0,234 |
| GPT-2 | +0,030 → +0,028 | −0,037 → −0,027 | +0,008 → +0,004 | 0,266 → 0,250 |
| Gemma 2 | +0,021 → +0,024 | −0,041 → −0,034 | +0,012 → **−0,008** | 0,238 → 0,222 |
| BERT | −0,003 → **+0,003** | −0,029 → −0,033 | +0,012 → **−0,004** | 0,201 → 0,184 |

Pontos de acordo com A: o sinal de B_NX do Isomap não é robusto (troca em Gemma 2 e BERT); o padrão central do t-SNE se mantém. Pontos novos ou de desacordo:

1. O B_NX do BERT em t-SNE p=5 também troca de sinal (−0,003 → +0,003). Com euclidiana, p=5 é positivo nos quatro modelos, como A encontrou com os dados centrados. A "exceção do BERT" no Resumo e na legenda da Fig. 6 é, portanto, um valor dentro do nulo (C, rodada 2, 1.7: ±0,005), não um comportamento.
2. Não reproduzi a queda de M_C do Gemma t-SNE p=30 relatada por A (0,909 → 0,874); obtive 0,908 → 0,898. Nem a troca de sinal de B_TC do p=30 em três modelos: obtive em dois (Qwen −0,001 → +0,004; Gemma +0,003 → −0,001), e todos esses valores estão dentro de ±0,005. A diferença entre nós provavelmente vem do caminho de normalização (0.2); o diagnóstico não muda.
3. **Ressalva sobre o remédio.** O cosseno canônico dá Q_NX **maior** que a euclidiana em 11 dos 12 pares t-SNE e Isomap (Isomap: −0,014 a −0,017 com euclidiana nos quatro modelos, e o Isomap é determinístico, então essa diferença é real). Trocar para euclidiana não é "corrigir um erro": é escolher outro núcleo, um pouco pior nestes dados. Por isso discordo de tratar a troca como opção preferida a esta altura. Recomendo manter o canônico, corrigir a frase, publicar a tabela de robustez e marcar o sinal do Isomap como não robusto (C, M10).

### 1.4 Centralizar o espaço de referência (A, rodada 2, 1.4): **Concordo com ressalva**

A mostrou o achado mais forte da rodada: com vetores centrados, os hubs do BERT desaparecem e a "menor fidelidade do BERT" deixa de existir. Reproduzi e testei a pergunta que um revisor de embeddings faria em seguida: **qual média?** A média das 438 palavras depende da composição da amostra (um terço de palavras funcionais, que são todas as disponíveis). Comparei quatro variantes (`r2_centre.py`): sem centrar; média da amostra (a de A); média só das palavras de conteúdo; e *all-but-the-top* (Mu e Viswanath 2018, https://arxiv.org/abs/1702.01417 , aberto na rodada 1) com D = 1 e 3.

| Modelo | variante | sobreposição 10-NN com o não centrado | pureza 10-NN | assimetria k-ocorrência | maior hub |
|---|---|---|---|---|---|
| Qwen | não centrado | 1,000 | 0,830 | 1,36 | `in` (39) |
| | média da amostra | 0,923 | 0,832 | 2,65 | `in` (54) |
| | média do conteúdo | 0,853 | 0,808 | **4,67** | `in` (81) |
| | ABTT D=1 | 0,793 | 0,815 | 0,57 | `despite` (24) |
| Gemma 2 | não centrado | 1,000 | 0,822 | 5,21 | `in` (135) |
| | média da amostra | 0,779 | 0,849 | 3,34 | `in` (74) |
| | média do conteúdo | 0,887 | 0,811 | 5,08 | `in` (125) |
| | ABTT D=1 | 0,696 | 0,861 | 0,93 | `get` (29) |
| BERT | não centrado | 1,000 | 0,768 | 6,85 | `disclosed` (178) |
| | média da amostra | 0,711 | 0,826 | 1,58 | `in` (37) |
| | média do conteúdo | 0,649 | 0,793 | 2,56 | `and` (60) |
| | ABTT D=1 | 0,599 | 0,827 | 0,43 | `business` (23) |

(GPT-2: hubness baixa em todas as variantes, 1,25 a 2,68.) E as projeções refeitas, avaliadas contra a referência da própria variante (semente 42, K = 10):

| | t-SNE p5 M_T / Q_NX / B_NX | t-SNE p30 M_T / Q_NX / B_NX |
|---|---|---|
| BERT não centrado | 0,878 / 0,427 / −0,003 | 0,866 / 0,408 / −0,029 |
| BERT média da amostra | 0,900 / 0,480 / +0,006 | 0,909 / 0,481 / −0,045 |
| BERT média do conteúdo | 0,898 / 0,471 / +0,009 | 0,900 / 0,472 / −0,050 |
| Qwen não centrado | 0,881 / 0,481 / +0,008 | 0,892 / 0,469 / −0,043 |
| Qwen média da amostra | 0,886 / 0,484 / +0,009 | 0,899 / 0,482 / −0,028 |
| Qwen média do conteúdo | 0,875 / 0,475 / +0,015 | 0,883 / 0,455 / −0,048 |
| GPT-2 média da amostra | 0,907 / 0,477 / +0,013 | 0,926 / 0,516 / −0,053 |

Leitura:

1. **O ganho do BERT é robusto à escolha da média** (+0,03 a +0,04 em M_T e +0,06 a +0,07 em Q_NX no t-SNE p=30, muito além do DP entre sementes), e o padrão de sinal do t-SNE (p5 > 0, p30 < 0) vale em todas as variantes. Isso confirma A.
2. **"Centralizar desfaz os hubs" não é robusto fora do BERT.** No Qwen, centrar com a média do conteúdo **aumenta** a hubness (1,36 → 4,67) e piora as projeções; no Gemma 2 quase não muda (5,21 → 5,08). Quem remove hubs de forma consistente é o *all-but-the-top* (assimetria ≤ 0,93 nos quatro), que também remove a estrutura categorial global (rodada 1, Análise 1: Silhouette ≈ 0 com D = 3).
3. A fonte que A citou sem abrir confirma o fenômeno e precisa ser lida com a ressalva certa: Suzuki et al. (EMNLP 2013, https://aclanthology.org/D13-1058.pdf , aberto nesta rodada) afirmam que "the classical method of centering ... provides an effective way to reduce hubs" e usam como centróide a média da amostra (Seção 3). Ou seja, o resultado de A é o esperado pela literatura, e ela não garante independência da amostra usada para calcular a média, que é o meu ponto 2.
4. **Justificativa geométrica, a favor de A, se a média for a do vocabulário.** Os quatro modelos usam a matriz de entrada também como matriz de saída: Qwen 2.5 com `tie_word_embeddings: true` (rodada 1, `config.json` aberto); Gemma 2 com `tie_word_embeddings: bool = True` por padrão em `Gemma2Config` (https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma2/configuration_gemma2.py , aberto); BERT com o decodificador do MLM ligado a `bert.embeddings.word_embeddings.weight` (`_tied_weights_keys` em https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/bert/modeling_bert.py , aberto); GPT-2 não verificado nesta rodada. No papel de saída, somar o mesmo vetor c a todas as linhas soma h·c a todos os logits, e o softmax é invariante a isso. Portanto a componente comum **do vocabulário inteiro** não carrega informação para a predição (salvo não linearidades nos logits, como um eventual *soft-capping* do Gemma 2, **não verificado**). É um argumento do próprio modelo, não só estatístico, para centrar. Mas ele vale para a média do vocabulário, não para a média de 438 palavras escolhidas.

Posição: a robustez à centralização **deve** entrar no artigo antes da defesa, porque muda uma conclusão do Resumo (A tem razão). O espaço canônico deve continuar não centrado (é o espaço que o modelo lê na entrada, e a prática comum), e a variante centrada deve usar, de preferência, a média do vocabulário completo, que custa uma linha na extração (`E.mean(0)` sobre a matriz inteira, agora acessível na workstation para os quatro modelos). Se não der tempo, usar a média da amostra e declarar que ela depende da composição da amostra, com a variante "média do conteúdo" como verificação.

### 1.5 Hubness (meu B5; C, rodada 2, 1.11; A, 1.5): **Aceito a reformulação de C e acrescento um mecanismo**

C mostrou que os tokens hub preservam melhor a própria vizinhança e que a perda aparece nas colunas do co-ranking (vizinhos ausentes); A mostrou que os 5 maiores hubs respondem por 16% a 24% dos vizinhos ausentes do BERT. Retiro da minha proposta a frase "a property known to hinder neighbourhood preservation" como explicação do ordenamento: o mecanismo correto é o de C. Acrescento um dado que liga hubness ao artefato do t-SNE p=5 (C8) e que nenhum de nós tinha visto: **os pontos ejetados nos layouts canônicos são hubs do espaço original** (`r2_stats.py misc`, k-ocorrência K = 10 com cosseno):

| Modelo | ponto mais afastado no t-SNE p=5 canônico | raio / p90 | k-ocorrência no original (posto) |
|---|---|---|---|
| GPT-2 | `in` | 6,2 | 44 (2.º de 438) |
| BERT | `analysts` | 6,1 | 99 (3.º) |
| BERT, 2.º mais afastado | `disclosed` | 4,2 | 178 (1.º) |
| Qwen, Gemma 2 | nenhum ponto acima de 1,3 × p90 | | |

Com perplexidade 5, um hub é vizinho próximo de dezenas de pontos que, em 3D, não podem estar todos a seu lado; o hub acaba fora da nuvem. Isto é uma hipótese de mecanismo com três casos, não um teste. Mas ela é coerente com dois fatos: a centralização, que desfaz os hubs do BERT, também elimina o ponto ejetado (BERT centrado, t-SNE p=5: raio máximo 1,3 × p90, `r2_centre.py`); e o ponto ejetado depende do sorteio (no GPT-2 ele some com a perturbação de 1 ulp de 0.2). Proposta de texto para a l. 887: "At perplexity 5, a hub of the original space (GPT-2 `in`, among the 10 nearest neighbours of 44 words; BERT `analysts`, 99) can be ejected far from the cloud; whether it happens depends on the run (it occurs in n of the 5 seeds, to be counted), and it determines SNS and r_dens of that cell."

### 1.6 Subamostragem pareada de palavras para decidir ordenamentos (C, rodada 2, M1): **Concordo com ressalva**

Concordo que ordenamentos entre modelos precisam de duas fontes de variação, e que o Resumo não deve trazer "o mais fiel / o menos fiel". Tenho três ressalvas, a última com evidência:

1. **O léxico não é uma amostra aleatória.** As 146 palavras funcionais são todas as disponíveis; substantivos e verbos são os 146 mais frequentes (rodada 1, B2). O intervalo por subamostragem não é um IC para uma população de palavras; é uma medida de **robustez à seleção de palavras**. Deve ser chamado assim no texto.
2. **Estratificar por categoria.** Subamostrar 80% sem estratificar muda a proporção das categorias, e com ela a frequência média (as categorias têm frequências diferentes). Repeti a avaliação de C estratificada (100 repetições, 80% por categoria, K = 10, layouts canônicos fixos): as conclusões coincidem com as de C (ex.: UMAP BERT − Qwen ΔQ_NX −0,067 [−0,081; −0,051]; t-SNE p30 GPT-2 − Gemma ΔQ_NX +0,064 [+0,049; +0,082]); a estratificação não muda a leitura, mas evita a objeção.
3. **Avaliar um layout fixo subestima a variação, e isso muda conclusões.** O layout canônico do t-SNE é um sorteio de um processo caótico (0.2: 1 ulp na entrada muda Q_NX do GPT-2 de 0,444 para 0,464). Repeti a subamostragem estratificada **reprojetando** o t-SNE em cada subamostra (12 repetições por algoritmo, semente 42; com 12 repetições o intervalo percentil é praticamente a amplitude, então é uma leitura grosseira):

| t-SNE | par | ΔQ_NX, layout fixo (100) | ΔQ_NX, reprojetado (12) | ΔM_T, layout fixo | ΔM_T, reprojetado |
|---|---|---|---|---|---|
| p=5 | GPT-2 − Qwen | **−0,028 [−0,042; −0,014]** | −0,004 [−0,019; +0,021] | **+0,016 [+0,009; +0,024]** | **+0,026 [+0,019; +0,036]** |
| p=5 | GPT-2 − Gemma | +0,010 [−0,003; +0,019] | **+0,036 [+0,017; +0,048]** | +0,006 [−0,002; +0,014] | **+0,012 [+0,001; +0,023]** |
| p=5 | BERT − Qwen | **−0,049 [−0,062; −0,036]** | **−0,047 [−0,068; −0,027]** | −0,004 [−0,012; +0,005] | −0,002 [−0,015; +0,008] |
| p=30 | BERT − Qwen | **−0,054 [−0,070; −0,034]** | **−0,066 [−0,085; −0,050]** | −0,009 [−0,018; +0,001] | **−0,023 [−0,029; −0,009]** |
| p=30 | GPT-2 − Gemma | **+0,064 [+0,049; +0,082]** | **+0,079 [+0,063; +0,094]** | **+0,011 [+0,005; +0,020]** | **+0,015 [+0,003; +0,030]** |

O caso decisivo é a primeira linha: a divergência "Q_NX diz Qwen > GPT-2, M_T diz o contrário" no t-SNE p=5, que A e C usam como evidência para H1, **não sobrevive à reprojeção** em Q_NX. Ela vem em boa parte de o layout canônico do GPT-2 p=5 ser um sorteio baixo (o do ponto ejetado `in`; a média por sementes é 0,453 ± 0,007, rodada 1 de A). Em sentido contrário, GPT-2 > Gemma no p=5 passa a ser robusto. Proposta: a regra de decisão de C fica, mas com reprojeção: para t-SNE (bit a bit idêntico em qualquer x86-64, então barato e verificável), reprojetar em cada subamostra e combinar com as 5 sementes (por exemplo, 5 sementes × 20 subamostras estratificadas); para UMAP, fazer o mesmo no runner sem AVX-512 da CI, ou declarar que o intervalo do UMAP condiciona no layout canônico. O que sobrevive a tudo, nas minhas e nas contas dos colegas: BERT abaixo do Qwen em Q_NX (sem centralizar), GPT-2 acima do Gemma 2 no t-SNE p=30. E, como mostra 1.4, mesmo o primeiro deles depende do pré-processamento.

### 1.7 Recorte, perspectiva e reflexões de Procrustes nas figuras (C, C7): **Concordo com C7.1 e C7.2; concordo com ressalva em C7.3**

Perspectiva, raio ligado à profundidade e pontos fora do quadro são problemas reais e afetam justamente as leituras de densidade que as legendas fazem; concordo com a prioridade alta. Acrescento a ligação com 1.5: o que fica fora do quadro no GPT-2 t-SNE p=5 inclui, muito provavelmente, o hub ejetado `in` (raio 6,2 × p90 com zoom calibrado no p90; não conferi ponto a ponto). A figura esconde exatamente o token que determina o SNS e o r_dens daquela célula.

Sobre a reflexão, discordo da correção alternativa de C ("`Vt[-1] *= sign(det)` para ter rotação pura"). t-SNE, UMAP e Isomap só definem o layout a menos de uma isometria (seus objetivos dependem só de distâncias), e uma reflexão é tão arbitrária quanto uma rotação; não há "lateralidade" verdadeira a preservar. Forçar det = +1 piora muito o alinhamento que justifica o uso de Procrustes. Resíduo relativo ‖AR − B‖/‖B‖ do alinhamento ao PCA do modelo (`r2_stats.py misc`, normalização mediana/p90, que é uma aproximação da do visualizador):

| | O(3) (reflexão permitida) | SO(3) (só rotação) |
|---|---|---|
| Qwen Isomap | 0,681 | 0,980 |
| GPT-2 Isomap | 0,634 | 1,044 |
| GPT-2 t-SNE p=30 | 0,925 | 1,044 |
| BERT t-SNE p=5 | 1,111 | 1,300 |

Contei det = −1 em 11 dos 16 alinhamentos com essa normalização (C contou 10 com a geometria exata do `render_frame`; a diferença é da normalização). A correção certa é só de texto: l. 794 "rotated or reflected onto the model's PCA layout (an orthogonal Procrustes alignment, which preserves every distance)", e o README idem; o código já diz isso (`docs/make_projection_gif.py` l. 65). Concordo com A que é prioridade baixa.

### 1.8 Linha de base nula de B_NX (C, rodada 2, 1.7): **Concordo**

A distinção de C entre nulo sem estrutura (B_NX ≈ 0 ± 0,003) e projeção linear aleatória (+0,006 ± 0,003) tem uma razão geométrica simples que vale escrever: uma projeção ortogonal é 1-Lipschitz (‖Pu − Pv‖ ≤ ‖u − v‖), só aproxima pontos, nunca afasta, e por isso é intrusiva por construção. A referência para "neutro" é o nulo i.i.d.; a projeção aleatória é a referência de "comportamento linear típico". Com isso, BERT t-SNE p=5 (−0,006 canônico; −0,003 a +0,003 nos meus sorteios) é neutro.

### 1.9 Frequência e fidelidade por token (C, rodada 2, 1.10; A, 1.2): **Concordo**

O resultado de C e A (no BERT, palavras raras são pior projetadas, ρ ≈ −0,5 com log ID) completa o meu B2 e tem explicação geométrica coerente com a rodada 1: no BERT a norma bruta correlaciona com o ID (ρ = +0,88) e é a norma que a normalização L2 descarta; as palavras raras são as que formam os hubs (`disclosed`, `expects`, IDs > 20000), coerente com a degeneração de palavras raras de Gao et al. 2019 (https://arxiv.org/abs/1907.12009 , aberto na rodada 1). Concordo que isso vá para a subseção de frequência, e que a independência de B_NX,i em relação à frequência (|ρ| ≤ 0,13, C) é uma boa notícia que deve ser dita.

### 1.10 Ordenamento de modelos no Resumo (A, P2 ajustado; C, M1): **Concordo com C**

Retirar o ranking do Resumo, como propõe C, é o certo; a proposta de A (rodada 2, 3.1, item 3) ainda afirma "GPT-2 has the highest trustworthiness and overall quality under t-SNE at perplexity 30", o que é robusto (1.6) e pode ficar na Discussão. A frase sobre os hubs do BERT deve dizer "centring the vectors removes them" só para o BERT (1.4, ponto 2).

### 1.11 Demais pontos

- A, P5 (r_dens com vizinhos projetados vs. originais) e C8 (Spearman): **concordo**; o meu mecanismo de B3 explica a variante "densidade aparente", e aceito o qualificativo.
- A, P6 (R_NX(K), AUC_lnK) e C, M4 (figura com incerteza): **concordo**; a figura deve mostrar a faixa das 5 sementes, não só a semente 42, por causa de 0.2.
- A, P9 (H1 infalsificável): **concordo**; o mapa de postos de C é uma boa saída, desde que os postos sejam calculados sobre médias de sementes (1.6).
- A, P10 (inicialização): **concordo**; já está parcialmente no código não commitado (`"init": "spectral"`).
- C1 (paleta), C3 (legendas), C6 (tamanho de fonte), C11 (CI sem `--strict`), C12 (Apêndice A "AVX2"): **concordo**; fora da minha área, mas conferi que continuam iguais na `dev` (l. 1065 e `experiment.yml` l. 99).

## 2. Pontos meus revistos

| Ponto da rodada 1 | Decisão | Motivo |
|---|---|---|
| B1. Separação e concentração de distâncias | **Ajusto** (aceito A) | A inflação global é real (AUC de posto); o que é artefato é o tamanho dela na Silhouette e a comparação de valores entre espaços. |
| B2. Frequência como confundidor | **Mantenho e reforço** | C e A mostram que a fidelidade por token depende da frequência no BERT; liga B2 a B5. |
| B3. Mecanismo da inversão de densidade do PCA | **Mantenho, com o qualificativo de A** | "densidade aparente"; corrigir a referência à Fig. 7 (consenso dos três). |
| B4. Anisotropia, centralização, normalização | **Reforço** | A mostrou que a centralização muda uma conclusão do Resumo; eu acrescento que o efeito depende da média usada fora do BERT (1.4) e a justificativa pela invariância do softmax com pesos compartilhados. |
| B5. Hubness e fidelidade entre modelos | **Reformulo** (aceito C) | Hubs não explicam diretamente o M_T; explicam onde se concentram os vizinhos ausentes e, como hipótese nova, quais pontos o t-SNE p=5 ejeta (1.5). |
| B6. Ruído lexical da partição | Mantenho, baixa | Nenhum colega discordou. |
| B7. Pesos compartilhados | **Atualizo: verificado para 3 de 4** | Qwen, Gemma 2 (padrão `True`) e BERT (decodificador do MLM) verificados em fontes abertas; GPT-2 não verificado. Agora tem consequência metodológica (1.4, ponto 4). |
| B8. BERT só tabela de palavras | Mantenho, baixa | |
| B9. Redação | Mantenho | (a) "in three of the four models" para a inversão de densidade, conferido por A no JSON. |
| Análise 3 da rodada 1 | **Corrijo** | Valores de t-SNE e UMAP não eram canônicos (0.2); usar a tabela de C. |

## 3. Lista final priorizada (minha visão)

### 3.1 DEVE mudar antes da defesa

1. **Conclusão 2 do Resumo (separação) e H2** (B1, C10, A7/P8). Resumo l. 68 a 70; Discussão l. 891 a 897 e 934 a 935. Texto: "Second, projections inflate the global separation of the linguistic categories, but far less than the Silhouette suggests: in the original space the distances are concentrated (coefficient of variation 0.04 to 0.06), which compresses Silhouette and Davies-Bouldin; by nearest neighbours the categories are already coherent (77% to 84% of the 10 nearest neighbours share the category, chance 33%, random projection 36% to 38%), and projections change this by −0.03 to +0.08, consistently upwards only under UMAP." Tabela: colunas pureza 10-NN e AUC de posto intra/inter (código de A, rodada 2, 3.1 item 2), linha ℝ^d e linha de projeção aleatória, a partir dos layouts canônicos.

2. **H3 sem SNS** (A, P1; C, M3). Texto de A (rodada 2, 3.1 item 1), com a justificativa comum do item 1: concentração de distâncias. Identidade SNS = √(1 − c²) na Seção II-E.

3. **Pré-processamento declarado e testado** (B4, A P3 e 1.4). Seção II-A, l. 169 a 173. Texto: "Static input embeddings are anisotropic (Gao et al. 2019; Mu & Viswanath 2018): in our sample the mean unit vector has norm 0.22 (Qwen), 0.27 (Gemma 2), 0.48 (BERT) and 0.51 (GPT-2). L2 normalisation does not remove this common component and discards the norm, which in GPT-2 and BERT correlates with token frequency (ρ ≈ 0.85). Cosine similarity is not invariant to translation, so the common component shapes both the reference neighbourhoods and the projections. Normalisation makes cosine and Euclidean ranks coincide, which is what the evaluation uses; the projection algorithms, however, consume distance values: scikit-learn's t-SNE squares 1 − cos θ and Isomap sums it along graph paths." Mais uma tabela de robustez com as variantes canônica, centrada e euclidiana, M_T, Q_NX, B_NX em K = 10. **Correção concreta no código não commitado:** `run_robustness()` (`ensy/experiment.py`, árvore de trabalho) roda cada variante com uma só semente; como o t-SNE é caótico (0.2), cada célula precisa ser média ± DP das 5 sementes (`for seed in SEEDS: ov = {..., "random_state": seed}`), senão diferenças de 0,01 entre variantes não são interpretáveis. Na variante centrada, usar de preferência a média do vocabulário completo (1.4) e gravar no JSON qual média foi usada.

4. **Ordenamento entre modelos fora do Resumo** (A P2, C M1, 1.6, 1.4). Resumo l. 70 a 72: substituir pela frase de C, acrescentando "and on whether the common direction is removed: centring removes BERT's hubs and its deficit". Discussão l. 906 a 913: só ordenamentos que sobrevivam a sementes **e** a subamostragem estratificada **com reprojeção** do t-SNE; trocar "the oldest and smallest" por "the oldest decoder" (B9c).

5. **Frequência como covariável** (B2; C M6). Uma subseção curta (um parágrafo e uma tabela de quatro linhas): ρ(PC1, ID) 0,83 a 0,90; Silhouette só com [log ID, comprimento] ≈ 0; pureza após regredir log ID e comprimento 0,82 a 0,86; fidelidade por token vs. log ID (BERT ≈ −0,5) e B_NX,i independente (|ρ| ≤ 0,13). Coloco como obrigatório porque é a primeira pergunta de um membro da banca de PLN, e a resposta é favorável ao trabalho.

6. **Inversão de densidade** (B3, A P5, C M5). l. 76 e 943 a 951: "PCA inverts the apparent local density in three of the four models", mecanismo em uma frase (os 3 CPs capturam 0,13 a 0,17 da variância das palavras funcionais contra 0,05 a 0,11 das de conteúdo), r_dens também por Spearman, referência à figura do Qwen (ou exemplo trocado para o Gemma 2, onde a inversão também ocorre).

7. **Artefato do t-SNE p=5 quantificado** (C8, 1.5). l. 887: trocar "occasionally" pelo número de sementes com ponto a mais de 3 × p90, nomear o token e dizer que é um hub do original; marcar as células GPT-2 e BERT t-SNE p=5 de SNS e r_dens na Tabela VI.

8. **Figuras** (C1, C3, C7.1, C7.2). Paleta e marcadores das Figs. 5 e 6; legenda da Fig. 1; projeção ortográfica e raio constante nas figuras estáticas; escala que contenha todos os pontos ou contagem dos pontos fora do quadro na legenda. Procrustes: **só texto** ("rotated or reflected"), sem forçar det = +1 (1.7).

9. **CI que falha de verdade e Apêndice A** (C11, C12): `shell: bash`, `--strict` com tolerâncias declaradas, `sensitivity_*` incluído; "AVX2 and without AVX-512".

### 3.2 Recomendável

1. Figura B_NX(K) e R_NX(K) com faixa de sementes e faixa do nulo (A P6, C M4), substituindo a Fig. 4.
2. Tabela de descritores do espaço original (B5, C R4): d, TwoNN (7,2 / 10,8 / 8,8 / 10,5), razão de participação, norma do vetor médio, CV das distâncias, pureza 10-NN, assimetria da k-ocorrência e maior hub, com e sem centralização. Já parcialmente no código não commitado (`original_space`).
3. Coluna "tied input/output" na Tabela I (B7; três de quatro verificados acima) e uma frase ligando isso à invariância do softmax (1.4, ponto 4).
4. Frase sobre BERT usar só a tabela de palavras, antes de posição, segmento e LayerNorm (B8).
5. Decomposição por coluna no visualizador (A P11, C R5): "vezes em que este token é vizinho ausente/falso", que é onde os hubs aparecem.
6. Tabela principal repetida sem as formas com `category_share` < 0,8 (B6, C R10).
7. Mapa de postos para H1 com τ de Kendall (A P9, C R3), sobre médias de sementes.
8. Variante euclidiana como robustez, não como troca do canônico (1.3).

### 3.3 Pode ficar como limitação declarada

1. ID do token como proxy de frequência no corpus de treino; sem amostra pareada por frequência (B2d).
2. Partição de referência como aproximação da classe dominante no PTB; subclasses funcionais heterogêneas (B6).
3. Com quatro modelos, hubness, dimensão intrínseca e anisotropia são descritivas; a centralização é uma intervenção, mas sobre um espaço por vez.
4. **Reprodutibilidade bit a bit não é estabilidade.** Declarar que o t-SNE com semente fixa reproduz exatamente, mas que uma perturbação de 1 ulp na entrada produz outro layout equivalente a outra semente (0.2), e que por isso só diferenças maiores que a dispersão entre sementes são interpretadas. Isto protege o trabalho de uma pergunta óbvia da banca ("se vocês trocarem float32 por float64, o resultado muda?").
5. A variante centrada com média da amostra depende da composição da amostra, se a média do vocabulário não for usada (1.4).
6. UMAP bit a bit só sem AVX-512 (já declarado); intervalos por subamostragem do UMAP condicionados no layout canônico, se não forem reprojetados na CI.
7. Uma única vista estática por layout 3D (C7.4), depois das correções do item 8 de 3.1.

## 4. Análises executadas nesta rodada

Todas com `/home/claude/venv/bin/python -I`, a partir de `/tmp`.

1. `r2_metric.py`: CV de 1 − cos, de (1 − cos)² e da corda; pureza 10-NN em 20 projeções ortogonais aleatórias por modelo; t-SNE p5, p30, Isomap e UMAP com `metric="cosine"` vs `"euclidean"` (overrides de `ensy.projection.project`), M_T, M_C, Q_NX, B_NX, B_TC e pureza em K = 10. Atenção: usa o caminho float64 → float32 (0.2), igual nos dois braços; o UMAP aqui não é canônico (AVX-512).
2. `r2_stats.py eval`: subamostragem estratificada por categoria, 100 × 80%, layouts canônicos fixos, ΔM_T e ΔQ_NX entre pares de modelos (t-SNE p5, p30, UMAP).
3. `r2_stats.py reproj`: idem com reprojeção do t-SNE p5 e p30 em cada subamostra (12 repetições, semente 42).
4. `r2_stats.py misc`: resíduo de Procrustes com O(3) e SO(3) e sinal do determinante nos 16 alinhamentos; ponto mais afastado do t-SNE p=5 canônico e sua k-ocorrência no original.
5. `r2_centre.py proj`: variantes de centralização (média da amostra, média do conteúdo, *all-but-the-top* D = 1 e 3) com sobreposição dos 10-NN, pureza, assimetria da k-ocorrência e maior hub; t-SNE p5 e p30 refeitos para Qwen, GPT-2 e BERT nas variantes, avaliados contra a referência da própria variante, com raio máximo.
6. `r2_ulp.py`: t-SNE p=5 de GPT-2 e BERT com a normalização do ENSy e com float64 → float32; comparação com o layout canônico.
7. Leitura de `sklearn/manifold/_t_sne.py` (l. 940 a 958 e 1009 a 1014), `ensy/experiment.py` e `ensy/projection.py` da árvore de trabalho (`git status`, `git diff --stat`), `docs/make_projection_gif.py` l. 64 a 67.

**Fontes abertas nesta rodada:** Suzuki et al., EMNLP 2013, https://aclanthology.org/D13-1058.pdf (resumo e Seção 3; centróide = média da amostra); `configuration_gemma2.py` do transformers, https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/gemma2/configuration_gemma2.py (`tie_word_embeddings: bool = True`); `modeling_bert.py` do transformers, https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/bert/modeling_bert.py (`_tied_weights_keys`). As duas páginas do transformers vieram de cópia armazenada pela ferramenta (datas de 2026-11-15 e 2026-10-27), do ramo `main`, não da revisão fixada pelo ENSy: **não verificado** que as revisões fixadas tenham o mesmo padrão. Fontes da rodada 1 reutilizadas sem reabrir: Beyer et al. 1999, Mu e Viswanath 2018, Gao et al. 2019. Não verificado: *soft-capping* de logits do Gemma 2 e o compartilhamento de pesos do GPT-2.

## 5. Recomendação após a discussão

**Revisões maiores**, mantida. A discussão fortaleceu o achado central: o sinal de B_NX do t-SNE segue a perplexidade com cosseno, com euclidiana, sem e com centralização (qualquer das médias), e a "exceção do BERT" em p=5 é um valor dentro do nulo. As outras duas conclusões do Resumo têm de ser reescritas, e os três revisores convergem no motivo comum (distâncias concentradas e um espaço não centrado com componente comum forte). O ponto que esta rodada acrescenta é que **várias diferenças finas de que todos nós falamos, inclusive a divergência M_T vs Q_NX entre Qwen e GPT-2, estão no nível da variação de um único sorteio do t-SNE**; a regra de decisão para ordenamentos precisa incluir reprojeção. Todas as correções obrigatórias são de texto, tabela ou uma execução adicional do pipeline com as 5 sementes.

Itens da memória do usuário usados: nenhum.
