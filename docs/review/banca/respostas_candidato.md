# Respostas do candidato à banca (defesa simulada do TCC, ENSy)

Repositório conferido: `/home/claude/ensy`, branch `dev`, commit `c5b40dc` (dois commits depois do `c9be343` lido pela banca; a única mudança de conteúdo é a reprodução do Gemma 2 na workstation e a correção da leitura do token do Hugging Face em `ensy/models.py` l. 58 a 69). Por causa disso, as linhas do `DOCS.tex` depois da l. 1009 estão deslocadas uma linha para cima em relação às citadas pela banca; uso aqui as linhas atuais. Nada em `/home/claude/ensy` foi alterado.

## Verificações que rodei para preparar as respostas

Todas com `/home/claude/venv/bin/python`, scripts meus em `/tmp/cand/` (fora do repositório), importando `ensy` sem modificá-lo, sobre `/mnt/user-data/uploads/embeddings/*.npy` normalizados em L2. Os layouts "canônicos" usados são os do workflow de figuras (`/mnt/user-data/uploads/embeddings/layouts-f49da0f/layouts_*.npz`, código posterior à fixação de threads). As saídas estão em `/tmp/cand/t*.out`.

| Script | O que faz | Resultado principal |
|---|---|---|
| `t0.py` | Recalcula M_T e B_NX(10) dos 20 layouts do workflow de figuras e compara com `results/main_c2416895b599.json` | diferença 0 (até 9 casas) nas 20 configurações, inclusive UMAP |
| `t1.py` | Linha de base nula (layout gaussiano 3D, 5 sorteios), hubness, Silhouette euclidiana no original, pureza 10-NN, R_NX(K) para K = 1 a 436 e AUC em log K, empates, sinal de B_NX(K) para K = 1 a 50 | ver respostas E1-P1, E1-P5, E1-P7, E2-P1, E2-P4, E3-P6 |
| `t3.py` | t-SNE com Barnes-Hut θ = 0,5, θ = 0,2 e `method="exact"`, ambas as perplexidades, semente 42, KL final | ver E1-P3 |
| `t4.py` | (A) referência centralizada (X menos a média, depois L2) com as projeções congeladas; (B) H3 com a mesma inicialização para UMAP e t-SNE | ver E1-P1, E1-P4, E2-P3 |
| `t5.py` | Reamostragem de palavras: 10 subamostras balanceadas de 351 itens (117 por categoria, sem reposição), PCA, t-SNE p30 e UMAP | ver E1-P2, E2-P8 |
| `t6.py`, `t7.py` | cos versus cos², prefixo de 4 letras, pureza por tercil de frequência, pureza sem vizinhos do mesmo prefixo, ruído na referência, float32 versus float64 | ver E1-P12, E2-P5, E2-P9, E2-P10 |
| `t8.py` | As 20 configurações em 2D genuíno (`n_components=2`) | ver E1-P8, E3-P8 |
| `t9.py` | Grade da UMAP: n_neighbors ∈ {5, 15, 30} × min_dist ∈ {0,01; 0,1; 0,5} | ver E1-P11 |
| `pytest` | `tests/test_coranking.py` e `tests/test_quality.py` | 38 passaram |

Ressalva: esta máquina tem AVX-512 e 2 núcleos. t-SNE e PCA batem com o canônico; as execuções novas de UMAP (t4, t5, t9) não batem bit a bit com o canônico (por exemplo, UMAP do Qwen M_T 0,903 aqui contra 0,899 no artigo), o que é a limitação já declarada. Por isso uso essas execuções só para conclusões qualitativas, nunca para substituir números do artigo. Não consegui abrir páginas externas nesta sessão (o Hugging Face está bloqueado pelo proxy e a busca web atingiu o limite); onde precisei de uma fonte externa que não abri, escrevo "não verificado".

---

## Examinador 1 (redução de dimensionalidade e avaliação de projeções)

### E1-P1. GPT-2 mais fiel e BERT menos fiel: propriedade do modelo ou hubness?

**Resposta oral.** "O senhor tem razão, e eu fiz a verificação que faltava. Confirmo a hubness: assimetria da k-ocorrência com K = 10 de 6,85 no BERT ('disclosed' em 178 listas), 5,21 no Gemma, 1,58 no GPT-2 e 1,36 no Qwen. Depois repeti a matriz com a referência centralizada (subtraio o vetor médio e renormalizo). A hubness do BERT cai para 1,58, e o BERT deixa de ser o menos fiel: t-SNE p30 vai de 0,876 para 0,915 e UMAP de 0,895 para 0,922, acima de Qwen e Gemma. O GPT-2 continua o mais alto. Então a frase 'BERT é o menos fiel' descreve o espaço não centralizado, e a direção média, que cria os hubs, é a explicação mais provável. O que sobrevive é: a fidelidade difere entre modelos e a dimensão nominal não explica essa diferença. Vou reescrever a frase do resumo e da Discussão."

**Evidência.** `DOCS.tex` l. 70 a 72 e l. 906 a 913. `t1.out` (hubness). `t4.out`, parte A: com referência centralizada, M_T(10) t-SNE p30: Qwen 0,893, GPT-2 0,936, Gemma 0,908, BERT 0,915; UMAP: 0,907, 0,937, 0,927, 0,922; assimetria N_10: Qwen 2,65, GPT-2 1,60, Gemma 3,34, BERT 1,58.

**Classificação.** Concedida.

**Correção proposta.** (1) Acrescentar à Tabela `tab:highdim` a assimetria e o N_k máximo da k-ocorrência e o cosseno médio entre pares. (2) Nova ablação "referência centralizada" ao lado da PCA-NC, com M_T, B_NX e a ordem entre modelos. (3) Trocar l. 906 a 913 por: "A fidelidade difere entre modelos, e a dimensão nominal não explica a diferença. A ordem entre modelos muda quando o vetor médio é removido da referência (BERT passa de último a segundo), o que aponta a anisotropia e a hubness do espaço original como explicação candidata." Mesma troca no resumo, l. 70 a 72.

---

### E1-P2. Uma semente, nenhum teste, nenhuma variação sobre a amostra

**Resposta oral.** "Separo o que resiste do que não resiste. Resiste o achado principal: as faixas de B_NX(10) sobre as cinco sementes em p = 5 e em p = 30 não se tocam em nenhum modelo; no Qwen, por exemplo, p5 vai de +0,006 a +0,016 e p30 de −0,037 a −0,026. Também resiste a diferença GPT-2 contra BERT quando reamostro as palavras: em 10 subamostras balanceadas a menor diferença foi 0,032 na t-SNE p30 e 0,027 na UMAP. Não resiste 'UMAP tem a maior trustworthiness em todo modelo': no GPT-2, UMAP vai de 0,913 a 0,919 e t-SNE p30 de 0,912 a 0,920. E o sinal do B_NX da UMAP no GPT-2 e no Gemma não está determinado, porque a faixa cruza o zero. Vou reescrever essas frases com média e desvio, e rodar a matriz principal com as cinco sementes."

**Evidência.** `results/sensitivity_c2416895b599.json`, campos `min` e `max` de B_NX e M_T em K = 10 (lidos agora): GPT-2 UMAP B_NX de −0,009 a +0,014; Gemma UMAP de −0,006 a +0,023; GPT-2 t-SNE p5 B_NX de +0,015 a +0,032 (a semente 42 é o mínimo). `t5.out`: t-SNE p30, GPT-2 0,907 ± 0,007 contra BERT 0,862 ± 0,007, GPT-2 melhor em 10 de 10 e BERT pior em 9 de 10; UMAP, GPT-2 melhor em 7 de 10 (Gemma em 3), BERT pior em 10 de 10. `DOCS.tex` l. 66 a 68, l. 899 a 900, l. 991 a 993.

**Classificação.** Parcial.

**Correção proposta.** (1) Rodar a matriz principal para as cinco sementes (já existe `run_sensitivity`, `ensy/experiment.py` l. 158 a 195; basta estender a grade a todas as medidas) e reportar média ± DP e amplitude. (2) Bootstrap de palavras para as comparações entre modelos. (3) Teste pareado (Wilcoxon) sobre sementes para pares de configurações; com só quatro modelos, um Friedman com diagrama de diferença crítica teria pouco poder, então prefiro intervalos. (4) Reescrever l. 899 a 900 como "UMAP tem a maior trustworthiness em três modelos; no GPT-2 empata com a t-SNE p30 dentro da variação entre sementes". (5) O "by margins well beyond the seed-to-seed variation" do resumo fica restrito explicitamente ao contraste p5 contra p30.

---

### E1-P3. B_NX de 0,01 a 0,04 com Barnes-Hut: sinal ou erro da aproximação? Taxa de aprendizado

**Resposta oral.** "Sobre a taxa de aprendizado, há uma questão de unidades: o scikit-learn define a taxa quatro vezes maior que as outras implementações, e a própria documentação diz que o 200 dele equivale a 800 no openTSNE. O 'auto' dá max(N/48, 50) = 50, que corresponde a 200 nas unidades de Kobak e Berens, exatamente o padrão que eles mantêm para conjuntos pequenos. Sobre o Barnes-Hut, rodei agora o método exato. Com p = 30 o B_NX continua negativo em K = 5, 10, 15 e 20 nos quatro modelos. Com p = 5 o exato dá positivo no GPT-2 e no Gemma, mas praticamente zero no Qwen (0,000 em K = 10) e no BERT. Ou seja, o contraste entre perplexidades resiste; a 'leve intrusão em três modelos' com p = 5 está na ordem do erro da aproximação. O exato também baixa o M_T em 0,01 a 0,03. A palavra ejetada eu não diagnostiquei."

**Evidência.** `sklearn/manifold/_t_sne.py` instalado (1.6.1), l. 610 a 611 ("our learning_rate=200 corresponds to learning_rate=800") e l. 876 a 877 (fórmula do "auto"). `t3.out`, K = 10: Qwen p5 BH +0,013, exato +0,000; GPT-2 p5 +0,015 contra +0,024; Gemma p5 +0,024 contra +0,008; BERT p5 −0,006 contra +0,001; p30 exato: −0,041, −0,021, −0,040, −0,023. KL final: exato sempre menor (por exemplo, Qwen p5 0,437 contra 0,734). GPT-2 p30 com BH parou em 799 iterações. `DOCS.tex` l. 464 a 466, l. 878 a 889.

**Classificação.** Parcial.

**Correção proposta.** (1) Explicar na Tabela `tab:projection-parameters` a convenção de unidades da taxa do scikit-learn. (2) Acrescentar uma tabela de robustez (BH contra exato, KL final e número de iterações). (3) Reescrever l. 878 a 881: "com p = 30, B_NX negativo nos quatro modelos, também com o gradiente exato; com p = 5, positivo ou próximo de zero, com magnitude da ordem da diferença entre Barnes-Hut e o método exato". (4) Diagnosticar a palavra ejetada (σ_i da busca binária, gradiente) ou retirar a frase das l. 886 a 889.

---

### E1-P4. H3: diferença dos algoritmos ou da inicialização? Por que só p = 30 na Discussão?

**Resposta oral.** "Fiz o controle que Kobak e Linderman sugerem: mesma inicialização para os dois métodos, PCA e depois aleatória. A conclusão de H3 não muda: com qualquer das três inicializações, o SNS da UMAP é maior que o da t-SNE p30 nos quatro modelos, e o ρ_D da UMAP é maior em Qwen, Gemma e BERT e menor no GPT-2. Então, neste conjunto, H3 não é um artefato da inicialização. Mas o senhor tem razão em duas coisas do texto. A inicialização da UMAP não está declarada, o que contradiz a promessa de escrever os padrões. E o protocolo diz 'nas duas perplexidades' enquanto a Discussão usa só p = 30. Contra p = 5 o quadro é outro: o SNS da UMAP é maior em três modelos e menor no BERT, e o ρ_D empata no GPT-2."

**Evidência.** `t4.out`, parte B (execução nesta máquina): por exemplo, GPT-2 SNS t-SNE p30 com PCA 0,349 e aleatória 0,348, UMAP espectral 0,441, PCA 0,465, aleatória 0,457. `ensy/projection.py` l. 31 a 32 (UMAP sem `init`). `DOCS.tex` l. 492 a 494 contra l. 936 a 941. Tabela `tab:scope` e `results/sensitivity_*.json`: BERT SNS t-SNE p5 0,500 ± 0,092 contra UMAP 0,412 ± 0,010; GPT-2 ρ_D p5 0,354 ± 0,021 contra UMAP 0,347 ± 0,031.

**Classificação.** Parcial (o resultado se mantém; o texto precisa mudar).

**Correção proposta.** Declarar `init="spectral"` em `PARAMS` e na Tabela. Incluir a condição de inicialização comum como análise de robustez. Reescrever a conclusão de H3 comparando com as duas perplexidades, com média ± DP do SNS e do ρ_D, e reformular H3 como "sob as inicializações padrão; o resultado se mantém com inicialização comum".

---

### E1-P5. Por que K de 5 a 20? Por que não R_NX, AUC em log K e linha de base?

**Resposta oral.** "K = 10 segue Venna e Kaski, mas aceito que a faixa de 5 a 20 é estreita e que eu não dei escala às medidas. Calculei agora. Um layout aleatório dá M_T de cerca de 0,50 e Q_NX de cerca de 0,023, que é K/(N−1). E o resultado mais importante: com a curva R_NX completa, de K = 1 a 436, e a AUC em log K, a ordem muda. A t-SNE p30 tem a maior AUC nos quatro modelos, cerca de 0,45 a 0,51, e a UMAP fica abaixo das duas t-SNE, cerca de 0,36 a 0,38. Então 'UMAP é a mais fiel' é uma afirmação sobre K perto de 10. Também confirmo que o sinal de B_NX da t-SNE p30 vira positivo a partir de K de 34 a 39 em três modelos. Vou relatar as curvas completas e restringir as afirmações de sinal à faixa em que ele é estável."

**Evidência.** `t1.out`: linha de base M_T 0,502 a 0,507, Q_NX 0,022 a 0,025, R_NX ≈ 0, B_NX ≈ 0. AUC_lnK(R_NX): Qwen PCA 0,217, p5 0,478, p30 0,487, UMAP 0,381, Isomap 0,235; GPT-2 0,198, 0,462, 0,507, 0,368, 0,245; Gemma 0,237, 0,472, 0,485, 0,379, 0,273; BERT 0,227, 0,439, 0,448, 0,360, 0,224. `t2.py`: K com B_NX > 0 para t-SNE p30: Qwen e Gemma de 39 a 50, GPT-2 de 34 a 50, BERT nenhum. R_NX e LCMC já estão no JSON (`ensy/coranking.py` l. 90 a 91). `DOCS.tex` l. 479 a 484.

**Classificação.** Concedida.

**Correção proposta.** Figura nova com R_NX(K) em eixo log para K = 1 a N−2 e a AUC na Tabela `tab:main`; linhas de base nas tabelas; reescrever "UMAP reaches the highest trustworthiness" como "na vizinhança de referência K = 10"; legenda da Fig. `curves_bnx` dizendo "para K de 5 a 20" e citando a mudança de sinal em K maiores.

---

### E1-P6. H1 é falsificável? O protocolo foi fixado antes da medição?

**Resposta oral.** "Concordo. Como está escrita, H1 só seria refutada se uma configuração ganhasse em todas as medidas, e as medidas foram escolhidas justamente por medirem propriedades em tensão; ela funciona mais como premissa do que como hipótese. Sobre o protocolo: a perplexidade 5 estava fixada no plano, e o plano justifica só pelo tamanho pequeno da amostra. A perplexidade 30 entrou depois de ver a análise de sensibilidade; é o padrão da biblioteca, mas a decisão de colocá-la na matriz principal é posterior aos dados. Isso precisa estar rotulado como exploratório, e a frase 'fixed before any measurement' precisa dizer o que foi fixado."

**Evidência.** `DOCS.tex` l. 110 a 112, l. 473 a 475, l. 490 a 491. `docs/notes/v2.1.2_plano_implementacao.md` l. 178 (perplexidade 5 "adotada devido ao pequeno tamanho amostral").

**Classificação.** Concedida.

**Correção proposta.** Reescrever H1 como hipótese ordinal específica (por exemplo, "o método com maior M_T(10) não tem o menor SNS em nenhum modelo") ou apresentá-la como premissa. Na Seção `sec:evaluation-protocol`, uma frase separando o pré-especificado (p = 5, medidas, K = 10) do exploratório (p = 30, ablação de centralização).

---

### E1-P7. A "inflação da separação" compara Silhouettes comparáveis?

**Resposta oral.** "Não compara, e a crítica procede. Confirmo os números: com distância euclidiana no espaço original a Silhouette cai pela metade, de 0,025 para 0,014 no BERT. E, como a Silhouette depende da escala e da concentração de distâncias, comparar 768 dimensões com 3 não é legítimo. A medida coerente com o resto do trabalho é de vizinhança: a pureza dos 10 vizinhos já é de 0,77 a 0,84 no espaço original, contra 0,33 do acaso, e nas projeções fica entre 0,78 e 0,87. A PCA até reduz a pureza no Qwen e no GPT-2. Então a frase correta é: as categorias já estão separadas localmente no original; as projeções transformam essa separação local em grupos compactos, e a UMAP aumenta um pouco a pureza. Também omiti a Silhouette 2D, que inverte ordens; ela vai para o suplemento."

**Evidência.** `t1.out`: Silhouette original cosseno contra euclidiana: Qwen 0,031/0,016, GPT-2 0,048/0,026, Gemma 0,044/0,023, BERT 0,025/0,014. Pureza 10-NN original: 0,830, 0,836, 0,822, 0,768; UMAP 0,870, 0,854, 0,852, 0,852; PCA 0,800 (Qwen) e 0,817 (GPT-2). `results/main_*.json`, `silhouette_projected_2d` (por exemplo, Qwen p5 0,295 contra p30 0,318; BERT Isomap 0,056). `ensy/experiment.py` l. 135 contra l. 120. `DOCS.tex` l. 296 a 298, l. 891 a 897, l. 934 a 936.

**Classificação.** Concedida.

**Correção proposta.** Calcular a Silhouette do original também com a distância euclidiana na esfera (a mesma métrica dos dois lados) e acrescentar a pureza de k-NN, nos dois espaços e com o mesmo K, às Tabelas `tab:main` e `tab:highdim`. Reescrever o parágrafo "Projections inflate category separation" e a frase do resumo (l. 69 a 70) conforme a resposta. Reportar a Silhouette 2D numa tabela suplementar.

---

### E1-P8. Por que 3D?

**Resposta oral.** "O 3D é uma escolha do instrumento, que é de navegação, e não foi validado empiricamente; aceito o resultado de Sedlmair, Munzner e Tory como limitação. O que posso dizer agora com números: rodei as 20 configurações em 2D genuíno. O M_T(10) cai em todas as 20, de 0,005 a 0,09, e o B_NX da t-SNE p30 continua negativo nos quatro modelos. Ou seja, a fidelidade medida em 3D é um limite superior para o 2D, e o achado de sinal se mantém no 2D. Uma vista da tela, que é sempre 2D, não é medida, e isso precisa ser dito."

**Evidência.** `t8.out`: por exemplo, GPT-2 PCA M_T 0,827 → 0,741; GPT-2 t-SNE p5 0,896 → 0,890; B_NX t-SNE p30 em 2D: −0,021, −0,013, −0,016, −0,019. `ensy/projection.py` l. 15; `ensy/experiment.py` l. 110 a 113; `DOCS.tex` l. 796 a 798.

**Classificação.** Parcial.

**Correção proposta.** Tabela suplementar com M_T, M_C, B_NX e Silhouette em 2D; uma frase nas Limitações: "as medidas são do layout 3D; a imagem na tela é uma segunda projeção, não medida; em 2D a trustworthiness é menor em todas as configurações". Citar Sedlmair et al. (2013).

---

### E1-P9. B_NX e B_TC discordam: o que B_NX mede?

**Resposta oral.** "B_NX é um saldo de eventos brandos dentro do bloco K por K; ele não vê as intrusões duras diretamente, e o argumento da l. 259 é uma intuição, não uma identidade. Concordo que o resumo deveria dizer 'B_NX negativo' em vez de 'extrusive', porque o B_TC não confirma. Sobre contar intrusões e extrusões duras: as contagens brutas são sempre iguais por construção, porque cada linha tem exatamente K vizinhos nos dois espaços; o próprio artigo diz isso na validação. As versões ponderadas já são M_T e M_C. Precisão e recuperação com vizinhanças do mesmo tamanho K também coincidem, ambas iguais a Q_NX; para separá-las seria preciso usar raios diferentes ou as versões suavizadas de Venna et al., o que posso acrescentar."

**Evidência.** `DOCS.tex` l. 66 a 68, l. 256 a 262, l. 517 a 518 ("hard intrusions equal hard extrusions"), l. 915 a 921. `ensy/coranking.py` l. 105 a 106. Tabela `tab:main`, coluna B_TC (t-SNE p30: +0,005, +0,001, +0,010, −0,025).

**Classificação.** Parcial.

**Correção proposta.** Resumo: "B_NX negativo em p = 30 nos quatro modelos" e usar "intrusivo/extrusivo" só onde B_NX e B_TC concordam. Trocar o "so the number of mild extrusions measures the severity of the intrusions" por uma formulação condicional. Opcional: precisão e recuperação suavizadas (Venna et al., 2010; não reabri o artigo, então a forma exata fica a verificar).

---

### E1-P10. O que as figuras alinhadas por Procrustes podem mostrar?

**Resposta oral.** "O alinhamento é ortogonal, então não muda nenhuma distância nem medida; isso está correto. Mas concordo com o resto: nos painéis que não são PCA, os eixos 'PC1 a PC3' são só a orientação de referência e não têm significado; e a t-SNE começa da PCA, o que favorece a semelhança visual. Há também um erro meu: o texto fala da cauda de palavras funcionais do Qwen e aponta para a figura do Gemma. E as legendas fazem afirmações visuais, como 'ilha' e 'sobreposição', sem número. Vou ancorar cada uma num número, como a pureza de k-NN das palavras funcionais, ou marcá-las como ilustrativas."

**Evidência.** `DOCS.tex` l. 792 a 801, legendas l. 809 a 824, l. 945 a 948 (Qwen no texto, Fig. `projections-gemma`). `docs/make_projection_gif.py` (percentil 90 nas figuras contra 99 no visualizador, `DOCS.tex` l. 570).

**Classificação.** Parcial.

**Correção proposta.** Rotular a tríade como "orientação da PCA de referência"; corrigir l. 945 a 948 (citar a figura certa ou incluir a do Qwen); acrescentar à legenda um número por afirmação visual; uniformizar ou declarar o percentil de escala; incluir uma segunda vista ortogonal.

---

### E1-P11. Escalas de vizinhança diferentes; nenhuma varredura de UMAP

**Resposta oral.** "A perplexidade 5 veio do plano, justificada só pelo tamanho da amostra; é uma justificativa fraca e eu digo isso. Rodei agora uma grade pequena da UMAP, n_neighbors 5, 15 e 30 e min_dist 0,01, 0,1 e 0,5. A conclusão de H3 sobre SNS se mantém em toda a grade: o menor SNS da UMAP, cerca de 0,36 a 0,38, ainda é maior que o da t-SNE p30. Mas 'UMAP tem a maior trustworthiness' depende do padrão de 15 vizinhos: com 5 vizinhos o M_T cai para 0,87 a 0,90, abaixo da t-SNE p30 nos quatro modelos. E o min_dist mexe na densidade, como o senhor disse. Então as afirmações sobre a UMAP ficam restritas aos parâmetros padrão."

**Evidência.** `t9.out` (UMAP nesta máquina com AVX-512, uso qualitativo): menor SNS da grade: Qwen 0,381, GPT-2 0,369, Gemma 0,367, BERT 0,364, contra t-SNE p30 0,345, 0,349, 0,334, 0,332 (`tab:scope`); M_T com n_neighbors = 5: Qwen 0,878 a 0,882, GPT-2 0,887 a 0,891, Gemma 0,882 a 0,895, BERT 0,866 a 0,871. r_dens varia de 0,09 a 0,45 no Qwen ao longo da grade. `docs/notes/v2.1.2_plano_implementacao.md` l. 178; `DOCS.tex` l. 882 a 885.

**Classificação.** Parcial.

**Correção proposta.** Acrescentar a grade como análise de sensibilidade da UMAP (com as cinco sementes no ponto padrão) e uma frase em `sec:evaluation-protocol` dizendo que as comparações entre algoritmos valem para as escalas de vizinhança padrão; declarar a justificativa real da perplexidade 5.

---

### E1-P12. As ordens de vizinhos no original são estáveis?

**Resposta oral.** "Testei agora. Com ruído gaussiano de norma 0,03 nos vetores originais, cinco a dez vezes a diferença típica entre o 10º e o 11º vizinho, o M_T(10) dos layouts canônicos da t-SNE p30 e da UMAP muda no máximo 0,0003 nos quatro modelos. Trocar float32 por float64 não muda nada, e não há nenhum empate de distância nos 20 layouts, então o desempate por índice nunca é acionado no espaço projetado. Isso acontece porque M_T pondera os erros pela distância ao limite K: trocas na fronteira custam quase nada. Fica como frase nas Limitações, com a concentração de distâncias citada."

**Evidência.** `t7.out` (ε = 0,01 e 0,03: máx |ΔM_T| ≤ 3·10⁻⁴); `t6.out` (float64: ΔM_T = 0; ruído 10⁻³: < 10⁻⁴); `t1.out` (empates: 0 em todas as configurações). `ensy/coranking.py` l. 24 a 33.

**Classificação.** Defendida (com verificação nova; o artigo ainda não traz esse número).

**Correção proposta.** Uma frase e o número na Seção `sec:validation-implementation`.

---

## Examinador 2 (PLN e linguística)

### E2-P1. A inflação é das projeções ou da Silhouette?

**Resposta oral.** "É da Silhouette, e eu aceito a reformulação que o senhor propôs. Reproduzi seus números: pureza dos 10 vizinhos de 0,77 a 0,84 no original e de 0,78 a 0,87 nas projeções, com a PCA reduzindo a pureza no Qwen e no GPT-2. Também reproduzi que uma projeção aleatória não infla a Silhouette; quem produz os grupos compactos é a projeção estruturada. A frase passa a ser: as categorias já estão separadas localmente; as projeções as transformam em grupos compactos, e a UMAP aumenta ligeiramente a pureza local. Isso também muda a leitura de H2."

**Evidência.** `t1.out` (pureza original e projetada); ver E1-P7. `DOCS.tex` l. 69 a 70, l. 891 a 897, l. 929 a 936.

**Classificação.** Concedida.

**Correção proposta.** A mesma de E1-P7, mais: reler H2 com a pureza (a UMAP é a única que aumenta a pureza nos quatro modelos; t-SNE e Isomap aumentam em alguns e reduzem em outros, segundo `t1.out`).

---

### E2-P2. Onde está o "conhecimento"?

**Resposta oral.** "O artigo não afirma medir conhecimento, e por isso o título dele fala de geometria dos input embeddings. O problema é o título do TCC, herdado da linha de pesquisa, e aí a crítica procede. O que eu meço é similaridade lexical distribucional estática: quais palavras o modelo trata como próximas na entrada. Conhecimento factual ou relacional, no sentido de Petroni et al., não está no escopo, e a camada de entrada é onde menos se espera encontrá-lo. A escolha da camada de entrada é deliberada: é a única representação comparável entre os quatro modelos sem escolher camada, contexto e pooling. Proponho ajustar o título do TCC ou definir 'conhecimento' de forma operacional e estreita na introdução."

**Evidência.** `DOCS.tex` l. 40 a 41 (título do artigo), l. 149 a 153; `README.md` l. 6 ("Representação Geométrica do Conhecimento").

**Classificação.** Parcial.

**Correção proposta.** Título do TCC, por exemplo: "Geometria dos embeddings de entrada de modelos de linguagem e as distorções da redução de dimensionalidade"; ou um parágrafo na Introdução definindo "conhecimento lexical distribucional" e excluindo explicitamente o conhecimento factual. Decisão do autor com o orientador.

---

### E2-P3. Por que a referência não é centralizada? A citação de Ethayarajh

**Resposta oral.** "Defendo a escolha como 'a geometria que o modelo usa', porque é essa matriz que entra na rede. Mas a crítica é procedente em dois pontos. Primeiro, a ablação centraliza só a PCA, não a referência; rodei agora a referência centralizada e a ordem entre modelos muda, com o BERT passando de último a segundo, enquanto o sinal de B_NX da t-SNE (positivo em p = 5, negativo em p = 30) se mantém nos quatro modelos. Segundo, Ethayarajh e Cai et al. tratam de representações contextuais; para a matriz de entrada eu devo citar trabalho sobre ela, como Gao et al. sobre degeneração e Mu et al. sobre o vetor médio. Não reabri esses artigos nesta sessão, então confirmo as citações antes de mudar o texto."

**Evidência.** `t4.out`, parte A: B_NX(10) com referência centralizada, t-SNE p5: +0,008, +0,008, +0,023, +0,003; p30: −0,048, −0,068, −0,038, −0,057. `DOCS.tex` l. 168 a 173; bibliografia l. 1195 a 1200 (r4 e r5, ambos sobre espaços contextuais).

**Classificação.** Concedida.

**Correção proposta.** Ablação "referência centralizada" (ver E1-P1). Reescrever l. 168 a 173 para separar a anisotropia (que a normalização L2 não remove) da centralização (que muda as vizinhanças) e trocar ou complementar r4 e r5 por referências sobre a matriz de entrada, depois de verificá-las.

---

### E2-P4. Partição por rótulo majoritário num corpus financeiro

**Resposta oral.** "A partição é 'classe gramatical majoritária no WSJ de 1989', e vou chamá-la assim. No trabalho ela é camada de cor e referência para Silhouette, DB e pureza; nenhuma métrica de co-ranking depende dela. Fiz a análise de sensibilidade que o senhor sugeriu, com os 380 itens cuja categoria majoritária tem pelo menos 90% das ocorrências: a pureza sobe um pouco em todos os casos, de 0,02 a 0,03, e a ordem entre projeções não muda. Os casos que o senhor citou, como 'trading', 'according' e 'rose', são reais; a polissemia de tipo é inevitável num vetor estático."

**Evidência.** `t1.out`: pureza com `category_share ≥ 0,9` (n = 380): original Qwen 0,859, GPT-2 0,864, Gemma 0,848, BERT 0,789 (contra 0,830, 0,836, 0,822, 0,768 com todos); UMAP 0,899, 0,881, 0,879, 0,874. `ensy/dataset.py` l. 99 a 115; `DOCS.tex` l. 403 a 414.

**Classificação.** Parcial.

**Correção proposta.** Renomear a partição no texto; acrescentar a análise com `category_share ≥ 0,9`; marcar os itens ambíguos no visualizador; uma frase sobre polissemia de tipo nas Limitações (Arora et al. citado pelo examinador; não reabri).

---

### E2-P5. Frequência como confundidor

**Resposta oral.** "O desenho não controla a frequência entre categorias, e isso tem de estar nas Limitações; hoje só está o viés do token único. Mas a sua própria verificação, que eu reproduzi, ajuda a separar os dois efeitos: a pureza dos 10 vizinhos por categoria é de 0,77 a 0,84, e por tercil de frequência é de 0,51 a 0,53, contra 0,33 do acaso nos dois casos. A frequência explica uma parte da vizinhança, mas bem menos que a categoria. Também concordo que a frequência do PTB, com 100 mil tokens, é um indicador pobre da frequência de pré-treino."

**Evidência.** `t6.out` (pureza por tercil: 0,510, 0,525, 0,525, 0,529); `t1.out` (pureza por categoria). `ensy/dataset.py` l. 136 a 149; `DOCS.tex` l. 415 a 416, l. 1031 a 1033.

**Classificação.** Parcial.

**Correção proposta.** Incluir as duas purezas como linha de base; reportar Silhouette e pureza dentro de faixas de frequência; trocar a fonte de frequência por uma lista externa ampla; nova limitação "frequência não pareada entre categorias".

---

### E2-P6. É "a mesma palavra" nos quatro tokenizadores?

**Resposta oral.** "A comparabilidade é de procedimento, não de objeto: mesmo conjunto de palavras, mesma métrica baseada em postos. 'Directly comparable' é forte demais e vou trocar. Os 932 descartes do Qwen vêm da ordem de atribuição, que o artigo declara: o Qwen é verificado primeiro. E 'independently of dimension' é uma generalização com dois modelos de 768 dimensões; depois da análise com referência centralizada (E1-P1), a frase fica ainda mais fraca e será rebaixada. Sobre Qwen Instruct contra os outros modelos base, não tenho justificativa melhor do que a herança do escopo; o certo é repetir com o Qwen base. A coluna 'Vocabulary' é o tamanho do tokenizador; o README já diz 151.665 tokens e 151.936 linhas da matriz, e o artigo deve dizer o mesmo."

**Evidência.** `DOCS.tex` l. 150 a 153, l. 360 a 365, l. 432, l. 667 a 670, l. 906 a 913; `README.md` l. 141.

**Classificação.** Parcial.

**Correção proposta.** Trocar "directly comparable" por "comparable in procedure"; acrescentar uma linha com quantas formas cada tokenizador rejeitaria isoladamente; repetir com `Qwen/Qwen2.5-0.5B` base; corrigir a coluna da Tabela `tab:model-checkpoints`; frase do resumo como em E1-P1.

---

### E2-P7. Input ou output? Weight tying

**Resposta oral.** "Não registrei isso, e deveria. No Qwen 2.5 0.5B a matriz é compartilhada com a saída, segundo o config.json que o senhor abriu. Para GPT-2, BERT e Gemma 2 eu acredito que também é compartilhada pela configuração padrão da biblioteca, mas não verifiquei nesta preparação, então não afirmo. Se for o caso nos quatro, a geometria medida é a de uma matriz moldada principalmente pelo objetivo de previsão, o que é coerente com a anisotropia e com a ligação à frequência. Isso não invalida a comparação, mas muda a interpretação e entra na Seção 2.1 e nas Limitações."

**Evidência.** `ensy/models.py` l. 37 a 55 (nenhum campo de tying). Verificação de tying: não verificado por mim (o proxy desta sessão bloqueia huggingface.co).

**Classificação.** Concedida.

**Correção proposta.** Campo `tied_output` por modelo, lido do `config.json` da revisão fixada e gravado em `data/dataset.json` e na Tabela `tab:model-checkpoints`; um parágrafo na Seção 2.1 citando Press e Wolf (citado pelo examinador; eu não reabri).

---

### E2-P8. Tamanho e representatividade da amostra

**Resposta oral.** "O escopo é descritivo e as Limitações dizem que os resultados descrevem estas 438 formas. Mas eu variei sementes e nunca palavras, e fiz isso agora: 10 subamostras balanceadas de 351 palavras. A diferença entre GPT-2 e BERT resiste: GPT-2 acima de BERT em todas as subamostras, com diferença mínima de 0,027 na UMAP e 0,032 na t-SNE p30. Concordo também que as vizinhanças são relativas à amostra: o vizinho de 'rose' no vocabulário inteiro provavelmente não está entre as 438. Isso é uma escolha por comparabilidade, com esse custo, e precisa estar escrito."

**Evidência.** `t5.out` (PCA, t-SNE p30 e UMAP, média ± DP sobre subamostras; UMAP desta máquina). `DOCS.tex` l. 988 a 993.

**Classificação.** Parcial.

**Correção proposta.** Bootstrap de palavras no pipeline e intervalos nas comparações entre modelos; frase nas Limitações sobre vizinhanças relativas à amostra; segunda amostra de outro domínio como extensão.

---

### E2-P9. A nota sobre espaços de Hilbert complexos

**Resposta oral.** "A nota atende ao documento de escopo, não às hipóteses, e o senhor mostrou que a única consequência que eu tiro dela é testável hoje. Reproduzi: ranqueando por cos², os 10 vizinhos coincidem 100% no BERT e no GPT-2, 99,5% no Qwen e 97,3% no Gemma, porque quase não há cossenos negativos. A previsão é praticamente nula nestes dados. Sobre 'phases', não consegui verificar no texto completo de Wang et al. nesta preparação. Proponho reduzir a seção a um parágrafo de trabalhos futuros, com essa verificação clássica, ou movê-la para um apêndice."

**Evidência.** `t6.out` (sobreposição cos contra cos²: 0,995, 1,000, 0,973, 1,000). `DOCS.tex` l. 953 a 981, em especial l. 960 a 961 e l. 975 a 981. Wang et al.: não verificado.

**Classificação.** Concedida.

**Correção proposta.** Cortar a seção para um parágrafo em Trabalhos futuros (ou apêndice), com o número acima; retirar "whose phases allow" até conferir o texto de Wang et al.

---

### E2-P10. "Verbo" é categoria ou família flexional?

**Resposta oral.** "A unidade é a forma, por causa do critério de token único, e isso cria famílias como 'say, said, says'. Confirmo que em 21% a 26% das palavras o primeiro vizinho tem o mesmo prefixo de quatro letras. Testei se a coesão das categorias depende disso: refiz a pureza ignorando os vizinhos com o mesmo prefixo, e ela praticamente não muda, por exemplo 0,830 para 0,829 no Qwen e 0,768 para 0,762 no BERT. Então a separação de categorias não é coesão de lema. O que não testei é quanto do M_T preservado depende desses pares."

**Evidência.** `t6.out` (primeiro vizinho com mesmo prefixo: 0,26, 0,21, 0,25, 0,23; pureza sem mesmo prefixo: 0,829, 0,836, 0,817, 0,762). Prefixo é heurística grosseira de lema.

**Classificação.** Parcial.

**Correção proposta.** Acrescentar o controle por lema (com lematizador, não prefixo) para a pureza e para M_T e Q_NX, descontando pares do mesmo lema.

---

### E2-P11. A classe "palavra funcional" é homogênea?

**Resposta oral.** "Não é, e eu não espero um aglomerado único. A divisão conteúdo contra função é a mais robusta e a mais estudada, e com 146 itens não dá para subdividir sem ficar com grupos de dez palavras. Mas a Silhouette de três classes trata a classe como um grupo convexo, o que reforça o argumento de usar a pureza local em vez dela. Proponho uma camada de cor opcional com a etiqueta PTB majoritária, que custa pouco."

**Evidência.** `DOCS.tex` l. 404 a 409; `ensy/dataset.py` l. 25 a 42; legenda da Fig. `umap-models` (l. 821 a 823).

**Classificação.** Parcial.

**Correção proposta.** Camada de cor por etiqueta PTB no visualizador; frase na Seção 3.3 reconhecendo a heterogeneidade; pureza por subclasse como dado suplementar.

---

### E2-P12. Por que token único?

**Resposta oral.** "Uma linha da matriz é uma representação do modelo. A média das subpalavras é uma representação construída por mim, que não existe no modelo e mistura a geometria do tokenizador. O custo está declarado: viés para formas curtas e frequentes, e a classe funcional limita N a 146 por categoria. Acrescento que esse viés interage com a frequência, que é a pergunta E2-P5."

**Evidência.** `DOCS.tex` l. 384 a 387, l. 441, l. 1031 a 1033.

**Classificação.** Defendida.

**Correção proposta.** Só ligar a limitação do token único à limitação nova de frequência (E2-P5).

---

## Examinador 3 (engenharia, reprodutibilidade, interação)

### E3-P1. Qual é a contribuição de engenharia frente ao estado da arte?

**Resposta oral.** "O artigo não tem seção de ferramentas relacionadas, e deveria ter. Probing de vizinhos verdadeiros, falsos e ausentes já existe, por exemplo em Martins et al. 2014. O que eu reivindico de novo é mais estreito: a decomposição exata B_NX,i com média igual a B_NX, testada e usada como camada visual; o mesmo código produzindo as tabelas e os números da tela; a ida e volta com o TF Projector medindo layouts externos; e a aplicação a input embeddings de quatro modelos com protocolo congelado. Vou escrever isso assim, com uma tabela comparando recursos."

**Evidência.** `DOCS.tex` l. 101 a 106, l. 121 a 143, Seção 2 (l. 145 a 343) sem ferramentas relacionadas; l. 266 a 280 e l. 530 a 531 (decomposição e teste); l. 652 a 653 (ida e volta a 10⁻⁹).

**Classificação.** Concedida.

**Correção proposta.** Subseção "Related tools" com Martins et al. (2014), ZADU (r26), TF Projector e o survey r3, e uma tabela de recursos; reescrever a contribuição 3 delimitando a novidade.

---

### E3-P2. Onde está a avaliação da ferramenta? Por que 3D?

**Resposta oral.** "Não há avaliação com usuários, e eu não vou fingir que há. Os critérios do plano de testes para a interface são funcionais. A saída honesta é rebaixar a contribuição 3: o ENSy é o instrumento que eu usei para produzir e auditar a evidência, e as métricas são calculadas sem a interface. No modelo aninhado de Munzner, validei os níveis de algoritmo e de codificação, não o de tarefa. Se houver tempo antes da versão final, faço uma avaliação pequena com tarefas definidas, com e sem as camadas de diagnóstico, mais o SUS. Sobre o 3D, ver E1-P8: agora tenho os números 2D, e o 3D fica declarado como escolha não validada."

**Evidência.** `DOCS.tex` l. 96 a 99, l. 135 a 138, l. 626 a 640 (nenhuma avaliação); `docs/TEST_PLAN.md` (critérios UI e OBJ funcionais, segundo o examinador); `t8.out`.

**Classificação.** Concedida.

**Correção proposta.** Reescrever a contribuição 3 e acrescentar nas Limitações "a interface não foi avaliada com usuários"; opcionalmente, estudo de 5 a 8 participantes com protocolo pré-registrado.

---

### E3-P3. O que "reproduzível" significa? As afirmações valem para os números publicados?

**Resposta oral.** "No vocabulário da ACM, afirmo repetibilidade e reprodutibilidade com os mesmos artefatos, não replicabilidade. Sobre o item principal, tenho uma evidência que o senhor não viu: os layouts do workflow de figuras, gerados com o código atual, já com threads fixas, reproduzem as 20 configurações canônicas com diferença zero; e a workstation, com o código atual, reproduziu os quatro modelos. Então os números publicados são os que o pipeline atual produz numa CPU sem AVX-512. Mas aceito o resto: o JSON canônico vem do commit 62263974 e não registra threads nem kernels, apesar do que diz a l. 1010; 'bit for bit' e 'exactly' convivem com 2,1·10⁻⁶ no Isomap; o CI não usa `--strict`; e os padrões da UMAP e do Isomap não estão escritos por extenso."

**Evidência.** `t0.py`: |ΔM_T| = |ΔB_NX| = 0 nas 20 configurações (layouts `layouts-f49da0f`). `git merge-base --is-ancestor 62263974 c0df84a` confirma que o commit canônico é anterior à fixação de threads. Os três JSON canônicos: sem `projection_threads` e `kernel_env`, com pools OpenMP de 2 e 4 threads e OpenBLAS 0.3.27 e 0.3.28. `.github/workflows/experiment.yml` (passo de comparação sem `--strict`; suíte sem `test_quality.py`). `docs/AUDIT.md` (tabela da workstation: Isomap ≤ 2,1·10⁻⁶; Gemma máx. 8,4·10⁻⁸). `DOCS.tex` l. 449 a 451, l. 996, l. 1009 a 1011, l. 1064 a 1067.

**Classificação.** Parcial.

**Correção proposta.** (1) Regerar os três JSON canônicos no commit atual, num runner sem AVX-512, para que registrem threads e kernels (a verificação acima indica que os números não mudam). (2) "bit for bit" → "idênticos para t-SNE e UMAP; Isomap a 2·10⁻⁶" e corrigir a l. 996. (3) `--strict` no CI para PCA, PCA-NC e Isomap, e para t-SNE e UMAP quando o runner não expuser AVX-512; incluir `test_quality.py`, `test_projector.py` e `test_projection_threads.py`. (4) Escrever em `PARAMS` `init`, `n_epochs`, `learning_rate`, `negative_sample_rate`, `spread` da UMAP e `eigen_solver` e `path_method` do Isomap. (5) Regerar as capturas de tela.

---

### E3-P4. H1 e H2 resistem à variação entre sementes e plataformas?

**Resposta oral.** "Em parte. Usei os desvios e amplitudes do JSON de sensibilidade. Resistem: o SNS de H3; o contraste de sinal de B_NX entre perplexidades; t-SNE p30 com a maior correlação de densidade no Qwen, GPT-2 e BERT; e o DB da t-SNE p30 pior que o da PCA no Qwen e no GPT-2 (no BERT, por pouco mais de um desvio). Não resistem as frases que dependem de diferenças menores que um desvio: no Gemma, 'Isomap 0,01 acima' contra um desvio de 0,164, e o DB da t-SNE p30 contra a PCA, 1,456 ± 0,101 contra 1,409. E a frase 'comparable to the seed-to-seed spread' está errada para a UMAP do Qwen em AVX-512: o B_NX foi 0,0087, fora da faixa de 0,020 a 0,032 das cinco sementes. Vou reescrever H1 e H2 com média e desvio e acrescentar DB, SNS e r_dens à tabela de sensibilidade."

**Evidência.** `results/sensitivity_c2416895b599.json` (lido agora): Gemma t-SNE p30 r_dens 0,468 ± 0,164, DB 1,456 ± 0,101; BERT p30 DB 2,302 ± 0,420; Qwen p30 r_dens 0,604 ± 0,028; GPT-2 p30 0,727 ± 0,019. `python -m ensy.compare results/main_c2416895b599.json .../ci-51204333839/.../main_c2416895b599.json`: UMAP Qwen ΔB_NX = 3,65·10⁻²; valor AVX-512 0,0087. `DOCS.tex` l. 923 a 941, l. 999 a 1001.

**Classificação.** Parcial.

**Correção proposta.** Reescrever "The hypothesis, part by part" só com afirmações que resistem à amplitude das cinco sementes, marcando as indeterminadas; acrescentar DB, SNS e r_dens à Tabela `tab:sensitivity`; corrigir l. 999 a 1001 com os números (até 3 vezes a amplitude entre sementes na UMAP em AVX-512).

---

### E3-P5. Causa da diferença da UMAP em AVX-512; papel das threads na UMAP

**Resposta oral.** "A causa não foi isolada, e o artigo diz isso. Concordo que a estratégia certa é bissecção por etapas, não mais variáveis de ambiente: comparar nas duas CPUs o grafo de k vizinhos, a inicialização espectral e o layout após as épocas. Se o grafo divergir, testo com vizinhos exatos pré-computados, o que elimina o PyNNDescent; se divergir só no SGD, a suspeita é aritmética dependente de vetorização no código compilado. Isso é hipótese. Sobre as threads, o comentário do código justifica o número 4 com medições da t-SNE; na UMAP, com semente fixa, a otimização do layout roda numa thread só, então as 4 threads só podem afetar BLAS e etapas anteriores. O comentário precisa dizer isso. Enquanto a causa não for isolada, a estimativa principal da UMAP deve ser a distribuição sobre sementes."

**Evidência.** `ensy/projection.py` l. 36 a 43 (comentário só sobre t-SNE) e l. 96 a 104; `docs/AUDIT.md`, seção 4; `DOCS.tex` l. 1015 a 1022. Documentação da UMAP sobre reprodutibilidade: citada pelo examinador, não reaberta por mim.

**Classificação.** Concedida.

**Correção proposta.** Script de bissecção que salva os intermediários (grafo fuzzy, embedding inicial, embedding final) e os compara entre execuções; corrigir o comentário de `N_THREADS`; tratar a UMAP como "reprodutível em distribuição" no texto e usar média ± DP como valor principal.

---

### E3-P6. Validação independente só de M_T e M_C?

**Resposta oral.** "O senhor tem razão sobre a redação. Só M_T e M_C são comparados com código de terceiros, o `sklearn.manifold.trustworthiness`. Q_NX é conferido contra uma segunda definição escrita por mim, e B_NX e B_NX,i contra permutações sintéticas e uma âncora de sinal: isso é verificação interna. O seu recálculo independente, que bateu em seis casas, reforça, mas não substitui um teste versionado. Sobre empates no espaço projetado, conferi: não há nenhum empate de distância nos 20 layouts, então o desempate por índice não atua. Para layouts importados do TF Projector ele pode atuar, e isso deve ser declarado."

**Evidência.** `tests/test_coranking.py` l. 81 a 86 (único teste contra biblioteca externa) e l. 89 a 100; `t1.out` (empates = 0); `DOCS.tex` l. 63 a 64, l. 121 a 126, l. 513 a 531, l. 1038 a 1039.

**Classificação.** Parcial.

**Correção proposta.** Redação: "M_T e M_C idênticos a uma implementação independente; Q_NX, B_NX e B_NX,i verificados contra a definição de Lee e Verleysen por permutações sintéticas e uma âncora de sinal" (resumo, contribuição 1, Conclusão). Teste versionado contra o pacote R `coRanking` ou contra um laço par a par independente. Contar empates na importação e avisar o usuário.

---

### E3-P7. Natureza e cobertura dos testes; frontend sem testes

**Resposta oral.** "O backend científico tem testes com oráculos; o frontend não tem teste unitário, e isso é uma lacuna real, porque funções com semântica científica foram reimplementadas em TypeScript, como `probeSets`, `heatStep` e `heatScale`. Também há testes que pulam em silêncio quando o servidor não responde, e restos do template com o nome antigo e a dimensão 896 fixa. Não medi cobertura. Proponho o mínimo: testes com Vitest para essas funções usando o backend como oráculo, um teste de contrato que confira a API contra os JSON canônicos nas configurações determinísticas, `--cov` no pytest e testes de API que falhem, não pulem, quando marcados."

**Evidência.** `src/components/SpaceVisualizer.tsx` l. 59 a 60 e l. 69 a 73; `tests/test_api.py` l. 30 a 38 (`pytest.skip`), l. 2 ("SMVV") e l. 79 a 83 (`test_embedding_dim_is_896`); `tests/conftest.py` l. 3; `package.json` sem executor de testes.

**Classificação.** Concedida.

**Correção proposta.** A da resposta, mais limpar os restos do template.

---

### E3-P8. "Renderização fiel" é fiel ao quê?

**Resposta oral.** "A transformação de semelhança preserva as razões de distância no espaço 3D do mundo, e só lá. A tela é uma segunda projeção, perspectiva, com névoa e rótulos selecionados, e não é medida. O próprio texto admite que pontos próximos na imagem podem estar longe em profundidade. Vou renomear a seção para algo como 'Undistorted placement'. Sobre o 2D: a Silhouette 2D está calculada e não está no artigo, e agora tenho também as métricas de co-ranking 2D das 20 configurações; vão para uma tabela suplementar."

**Evidência.** `DOCS.tex` l. 566 a 582, l. 796 a 798; `ensy/experiment.py` l. 110 a 121; `results/main_*.json` (`silhouette_projected_2d`); `t8.out`.

**Classificação.** Parcial.

**Correção proposta.** Renomear a seção e dizer que a fidelidade é do posicionamento 3D; tabela suplementar 2D (ver E1-P8).

---

### E3-P9. Desempenho e escala

**Resposta oral.** "O artigo não reporta desempenho, e o único número medido, de 3,7 a 8,7 quadros por segundo, é com WebGL por software, porque o WSL não expôs a GPU. Antes da defesa preciso rodar o `bench_frontend.py` com GPU e reportar mediana e percentil 5, com hardware e navegador. O 'uma draw call independente de N' vale para os pontos; o limite prático vem dos rótulos e do co-ranking, que é N por N em memória, por isso o servidor limita importações a 3.000 pontos, e esse limite não está no artigo. Os 0,25 s por projeção também precisam de um benchmark versionado, e o nome do renderizador por software tem de ser uniformizado."

**Evidência.** `docs/AUDIT.md`, seção 6 (1,3 a 1,4 → 3,7 a 8,7 FPS, Chromium sem GPU); `app.py` l. 58 e l. 370 a 371 (`EXT_MAX_POINTS = 3000`); `DOCS.tex` l. 543 a 546, l. 572 a 573.

**Classificação.** Concedida.

**Correção proposta.** Tabela pequena de desempenho com GPU (ou apêndice); declarar o limite de 3.000 pontos e a memória O(N²); benchmark versionado do tempo por projeção.

---

### E3-P10. Propósito científico do gamepad

**Resposta oral.** "O gamepad não responde a nenhuma pergunta de pesquisa; é recurso de apresentação. O teste atual simula o controle já com mapeamento padrão, então testa a lógica do ENSy, não a premissa de que o navegador aplica esse mapeamento ao DualShock 4, e a especificação W3C só recomenda o remapeamento. O README já diz que os testes físicos estão pendentes. Vou mover a descrição para o README, ou manter o apêndice marcado como não verificado em hardware e retirar a afirmação sobre o que o Chromium faz até testar por USB e Bluetooth."

**Evidência.** `README.md` l. 270 e l. 377 ("Physical tests are pending"); `DOCS.tex` l. 635 a 638 e apêndice do gamepad.

**Classificação.** Concedida.

**Correção proposta.** A da resposta; registrar GP-1 a GP-11 no AUDIT quando houver o controle físico.

---

### E3-P11. Probing em verde e vermelho

**Resposta oral.** "A paleta do behaviour map é segura para daltônicos, mas o probing usa verde `#16a34a` e vermelho `#dc2626`, que é o par problemático para protanopes e deuteranopes. Não testei com simulador. Troco por um par de Okabe e Ito, verde azulado e vermelhão, e acrescento uma codificação redundante para 'falso', como contorno ou forma, e confiro num simulador."

**Evidência.** `src/components/SpaceVisualizer.tsx` l. 59 a 60; `DOCS.tex` l. 591 a 603 e legenda da Fig. `probing` (l. 618 a 622).

**Classificação.** Concedida.

**Correção proposta.** A da resposta, com a legenda da figura atualizada.

---

### E3-P12. Escopo: o que ficou de fora e o que deveria ter ficado de fora

**Resposta oral.** "Embeddings contextuais ficaram de fora porque exigiriam escolher camada, contexto e pooling, o que muda o objeto medido; avaliação com usuários e empacotamento desktop não eram objetivos do plano. No sentido inverso, concordo: a nota sobre espaços de Hilbert atende ao documento de escopo, não à pergunta de pesquisa, e vai para um apêndice ou trabalhos futuros; o gamepad vai para o README. E vou alinhar versão e nome em todos os artefatos: o `package.json` diz 1.0.0, o artigo 2.2.0, e o nome antigo persiste nos testes."

**Evidência.** `DOCS.tex` l. 149 a 153, l. 953 a 981; `package.json` l. 4; `tests/conftest.py` l. 3; `README.md` l. 10.

**Classificação.** Parcial.

**Correção proposta.** Mover a nota teórica e o gamepad; versão 2.2.0 no `package.json`; trocar "SMVV" e "Semantic Manifold Vector Visualizer" por ENSy nos testes (mantendo no README só a frase histórica).

---

## Tabela-resumo

| Pergunta | Tema | Classificação |
|---|---|---|
| E1-P1 | Hubness como explicação da diferença entre modelos | Concedida |
| E1-P2 | Uma semente, sem teste, sem reamostrar palavras | Parcial |
| E1-P3 | Barnes-Hut e taxa de aprendizado da t-SNE | Parcial |
| E1-P4 | H3 e a inicialização | Parcial |
| E1-P5 | Faixa de K, R_NX, AUC e linha de base | Concedida |
| E1-P6 | Falsificabilidade de H1; p = 30 pós-hoc | Concedida |
| E1-P7 | Silhouettes não comparáveis entre espaços | Concedida |
| E1-P8 | Justificativa do 3D | Parcial |
| E1-P9 | B_NX contra B_TC | Parcial |
| E1-P10 | Figuras alinhadas por Procrustes | Parcial |
| E1-P11 | Escalas de vizinhança e grade da UMAP | Parcial |
| E1-P12 | Estabilidade das ordens de vizinhos | Defendida |
| E2-P1 | Inflação da separação | Concedida |
| E2-P2 | "Conhecimento" no título | Parcial |
| E2-P3 | Referência não centralizada; citação de Ethayarajh | Concedida |
| E2-P4 | Partição por rótulo majoritário no WSJ | Parcial |
| E2-P5 | Frequência como confundidor | Parcial |
| E2-P6 | Comparabilidade entre tokenizadores | Parcial |
| E2-P7 | Weight tying | Concedida |
| E2-P8 | Tamanho e representatividade da amostra | Parcial |
| E2-P9 | Nota sobre espaços de Hilbert | Concedida |
| E2-P10 | Famílias flexionais | Parcial |
| E2-P11 | Heterogeneidade das palavras funcionais | Parcial |
| E2-P12 | Critério de token único | Defendida |
| E3-P1 | Novidade frente às ferramentas existentes | Concedida |
| E3-P2 | Avaliação da ferramenta; 3D | Concedida |
| E3-P3 | Significado de "reproduzível" | Parcial |
| E3-P4 | H1 e H2 contra a variância medida | Parcial |
| E3-P5 | Causa da diferença da UMAP em AVX-512; threads | Concedida |
| E3-P6 | Validação independente só de M_T e M_C | Parcial |
| E3-P7 | Testes do frontend e cobertura | Concedida |
| E3-P8 | "Renderização fiel" e a segunda projeção | Parcial |
| E3-P9 | Desempenho e escala | Concedida |
| E3-P10 | Gamepad | Concedida |
| E3-P11 | Cores do probing | Concedida |
| E3-P12 | Escopo, versão e nome | Parcial |

Totais: 2 defendidas, 19 parciais, 15 concedidas.

Prioridade de correção, na minha avaliação de candidato: (1) rebaixar ou reescrever "BERT é o menos fiel" e "independently of dimension" (E1-P1, E2-P3, E2-P6); (2) reescrever a inflação da separação com a pureza de k-NN (E1-P7, E2-P1); (3) curvas R_NX completas e AUC, que mudam a ordem entre UMAP e t-SNE (E1-P5); (4) matriz principal com cinco sementes e frases ordinais com média ± DP (E1-P2, E3-P4); (5) consistência das afirmações de reprodutibilidade e regeração dos JSON no commit atual (E3-P3).
