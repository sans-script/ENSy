# Revisor C, rodada 1: visualização, figuras, estatística descritiva e reprodutibilidade

Artigo: "ENSy: An Interactive Instrument for Measuring How Dimensionality Reduction Distorts the Input-Embedding Geometry of Language Models" (`docs/DOCS.tex`, `docs/DOCS.pdf`, 17 p., branch `production`, commit c9be343).

## Resumo

O trabalho é sólido no que mede (co-ranking validado, parâmetros explícitos, tabelas geradas por script, proveniência em cada tabela) e é honesto em vários pontos difíceis (limitação de reprodutibilidade de UMAP, aviso de que cada painel é uma vista de um layout 3D). Os problemas estão em três frentes. (1) Figuras: a paleta das curvas torna indistinguíveis, para deuteranopes e em escala de cinza, justamente as duas linhas (t-SNE p=5 e p=30) que sustentam o achado principal; há legendas de figura que descrevem algo que a figura não mostra; o texto cita a Fig. 7 (Gemma) para um fenômeno do Qwen; as figuras de projeção usam câmera em perspectiva e cortam pontos. (2) Estatística: várias comparações entre modelos e entre técnicas ficam dentro da variação entre sementes ou da variação por amostra de palavras que eu medi, e SNS/DB não aparecem na tabela de sensibilidade embora H2 e H3 dependam deles; um único token ejetado pelo t-SNE (p=5) responde por até 0,20 de r_dens e 0,09 de SNS. (3) Reprodutibilidade: a etapa de CI que "compara com os resultados versionados" não falha nunca, e o Apêndice A promete reprodução bit a bit que a Seção VI-B nega.

## Pontos fortes

1. Tabelas IV a VIII regeneradas por `docs/update_results.py` a partir de `results/*.json`, com nota de proveniência (commit, versões, CPU, kernels). Isso atende diretamente às regras 1, 3, 6 e 9 de Sandve et al. (2013) ("For Every Result, Keep Track of How It Was Produced", "Archive the Exact Versions...", "Note Underlying Random Seeds", "Connect Textual Statements to Underlying Results"), https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003285.
2. Reconferi os números: com os layouts canônicos (`layouts-f49da0f/*.npz`) e os embeddings, recalculei SNS, ρ_D, DB, M_T e B_NX de t-SNE p=5 em GPT-2 e BERT e obtive exatamente os valores das Tabelas IV e VI (GPT-2: 0,455 / 0,337 / 1,335; BERT: 0,469 / 0,322 / r_dens 0,145).
3. A escala do mapa de comportamento (ColorBrewer RdBu de 7 classes, `src/components/SpaceVisualizer.tsx` l. 49 a 55) é fixa entre projeções e segura para daltonismo: na minha simulação, a menor diferença ΔE*ab entre passos adjacentes sob deuteranopia é 16 e entre extremos simétricos é ≥ 52.
4. Reportar t-SNE em duas perplexidades segue a recomendação de Wattenberg et al. ("Getting the most from t-SNE may mean analyzing multiple plots with different perplexities"), https://distill.pub/2016/misread-tsne/.
5. O texto da Seção V-D avisa que cada painel é uma vista única de um layout 3D e que toda medida é calculada em 3D; não há plano de chão sugerindo uma referência inexistente. É a atitude correta.
6. O check automatizado `check_against_results()` em `docs/make_projection_gif.py` garante que os números desenhados nas figuras/GIF são os das tabelas.

## Problemas

### C1. Paleta das curvas (Figs. 5 e 6) confunde t-SNE p=5 e p=30 para deuteranopes e em escala de cinza
- Categoria: erro (de codificação visual). Prioridade: **alta**.
- Trecho: `docs/update_results.py` l. 117, `COLORS = {"pca": "#2b5797", "tsne": "#d73a49", "tsne_p30": "#22863a", "umap": "#e36209", "isomap": "#6f42c1"}`; l. 138, todas as linhas com `marker="o"` e traço contínuo. Figs. 5 e 6.
- Explicação: simulei as cores com as matrizes de Machado et al. (2009), severidade 1,0, e medi ΔE*ab (CIELAB 1976). Sob deuteranopia, t-SNE p=5 vs p=30 dá ΔE = 8,6 (praticamente a mesma cor; gerei a imagem simulada da Fig. 6, as duas linhas ficam ambas oliva); PCA vs Isomap dá 18,8 (ambas azuis). Sob protanopia, t-SNE p=30 vs UMAP dá 15,9. Em escala de cinza, L* de t-SNE p=5 = 49,4 e de p=30 = 49,1: idênticas. A Fig. 6 existe para mostrar que p=5 fica acima e p=30 abaixo de zero; para cerca de 8% dos homens de ascendência norte-europeia (Wong 2011) e para qualquer impressão em P&B o leitor só separa as linhas pela posição. O próprio texto (Seção IV-C) se preocupa com daltonismo no mapa de comportamento, mas não aqui.
- Fontes: Machado, Oliveira, Fernandes, IEEE TVCG 15(6):1291-1298, 2009 (matrizes conferidas), https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/CVD_Simulation.html ; Wong, "Points of view: Color blindness", Nat. Methods 8:441, 2011, https://nature.berkeley.edu/garbelottoat/wp-content/uploads/nmeth.1618.pdf-WT.pdf ; IEEE Author Center, "Improve your graphics" ("Evaluate your graphs by checking whether they can be interpreted correctly from a greyscale printout"; usar "solid and dashed lines" e rótulos diretos), https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/
- Correção: (a) codificação redundante: um marcador por técnica (o, s, ^, D, v) e traço tracejado para as duas variantes de t-SNE, com p=5 e p=30 na mesma matiz e luminosidades bem distintas (p.ex. claro/escuro); (b) paleta Okabe-Ito/Wong; (c) rótulo direto na extremidade direita de cada linha em vez de depender só da legenda; (d) rodar a simulação de CVD como teste no `update_results.py` (o código acima, ~30 linhas, é suficiente).

### C2. Cores de sondagem verde/vermelho coincidem com o tripé de eixos e são fracas para deuteranopes
- Categoria: fragilidade. Prioridade: média.
- Trecho: Fig. 3 e Seção IV-C; `SpaceVisualizer.tsx` l. 59 a 61 (`#16a34a` verdadeiro, `#dc2626` falso, `#3b82f6` ausente).
- Explicação: verdadeiro vs falso tem ΔE = 20,6 sob deuteranopia e 26,8 sob protanopia, em pontos pequenos. Além disso, na Fig. 3 o token sondado ("loss") fica na origem do tripé RGB (eixo vermelho, verde, azul), exatamente as cores semânticas da sondagem, e o tripé cobre vizinhos (recorte que fiz de `fig06_probing.png`, região central). A legenda afirma que os demais tokens estão "opaque in neutral grey", mas os vizinhos ausentes são "translúcidos": a distinção depende de transparência sobre fundo branco.
- Fonte: IEEE Author Center (link acima), que cita explicitamente "red and green" como par problemático.
- Correção: usar forma além de cor (p.ex. anel para "ausente", x para "falso", disco cheio para "verdadeiro"), trocar verde/vermelho por azul/laranja, e ocultar ou mover o tripé durante a sondagem.

### C3. Legendas que não correspondem ao conteúdo das figuras
- Categoria: erro. Prioridade: **alta** (banca lê legendas primeiro).
- Trechos e explicação:
  1. Fig. 1: "Bottom right: the co-ranking curves of the current projection". O canto inferior direito mostra uma **tabela** K × (M_T, M_C, Q_NX, B_NX), não curvas.
  2. Fig. 1: "Right: the inspector ... with its true, false and missing neighbours". O painel direito (recorte de `fig01_workspace.png`, x ≥ 2400) mostra apenas "NEAREST NEIGHBOURS (COSINE, ℝⁿ)" com cinco palavras e valores; não há verdadeiros/falsos/ausentes (a sondagem estava desligada). Além disso o painel usa ℝⁿ enquanto o artigo usa ℝ^d, e não diz se 0,1974 é similaridade ou distância de cosseno.
  3. Seção VI (Discussion, "PCA inverts local density"), DOCS.tex l. 945 a 948: "In Qwen, function words form the densest region ... the long tail visible in Fig. 7". A Fig. 7 é **Gemma 2**. A cauda de palavras funcionais do Qwen aparece em `projections_qwen_print.png` e no GIF, que não estão no PDF.
  4. Fig. 1 mostra ENSy "v2.1.2" no rodapé, o título diz "Version 2.2.0".
- Correção: reescrever a legenda da Fig. 1 ("Bottom right: co-ranking table at K = 5..20; Right: inspector with the token's projected coordinates and its five nearest neighbours by cosine similarity in ℝ^d"), recapturar a tela com a versão atual, e na Discussão citar uma figura do Qwen (substituir a Fig. 7 pela versão Qwen, ou mudar o exemplo para Gemma e conferir o fenômeno nela).

### C4. "Slightly differ": as capturas de tela divergem dos valores canônicos mais que a variação entre sementes
- Categoria: fragilidade / redação. Prioridade: média.
- Trecho: Seção IV-A, "the t-SNE and UMAP values visible in their panels can therefore differ slightly from the canonical values".
- Explicação: Fig. 1 (Qwen, UMAP, K=10) mostra M_T 0,906, B_NX +0,019, s +0,362; a Tabela IV dá 0,899, +0,032, +0,370. A diferença em B_NX (0,013) é 2,6 vezes o desvio entre sementes da Tabela VII (0,005) e 40% do próprio valor. Fig. 2: B_NX +0,017 vs +0,013 canônico. "Slightly" não descreve isso.
- Correção: recapturar as telas a partir do servidor alimentado pelos resultados canônicos (o servidor pode carregar os layouts do artefato de CI, como já faz `make_projection_gif.py --layouts`), ou dizer quanto difere e por quê, em número.

### C5. Fig. 4 é uma linha da Tabela IV em forma de imagem
- Categoria: sugestão. Prioridade: baixa.
- Trecho: Fig. 4 ("Co-ranking panel for GPT-2 with Isomap"), valores K=10 idênticos à linha GPT-2/Isomap da Tabela IV (0,829 / 0,927 / 0,266 / +0,008 / s +0,315).
- Explicação: ocupa meia página e não acrescenta evidência; os rótulos de K=5,15,20 já estão nas curvas.
- Correção: remover, ou substituir por uma figura que falta (ver C10).

### C6. Legibilidade impressa: texto das capturas a 3 a 4 pt e das curvas a ~6 pt
- Categoria: fragilidade. Prioridade: média.
- Trecho: Figs. 1, 2, 3, 9, 10, 11 (capturas 3200 px de largura reduzidas a ~513 pt), Figs. 5 a 8.
- Explicação (estimativa medida em pixels): rótulos de tokens nas capturas têm ~19 px de corpo ⇒ ≈ 3 pt impressos; a barra lateral da Fig. 1, ≈ 4 pt; o cartão de co-ranking e a legenda do mapa de comportamento na Fig. 2, ≈ 3 pt. Figs. 5 e 6: `figsize=(10, 5.625)` com `font.size 9` reduzidas para ~7,1 pol. ⇒ ≈ 6,4 pt. Rótulos do tripé na Fig. 7 ≈ 5 pt. O IEEE pede "approximately 9-10 point when viewed at full size".
- Fonte: https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/improve-your-graphics/
- Correção: gerar as curvas em `figsize=(7.16, 4)` com fonte 9 pt (tamanho final, sem redução); recortar as capturas para a região relevante (Fig. 2 só a nuvem e a barra de cores, ampliadas) e, quando a interface inteira importar (Fig. 1), anotar 4 a 6 regiões com rótulos grandes A, B, C... explicados na legenda.

### C7. Figuras de projeção: câmera em perspectiva, tamanho de ponto ligado à profundidade, pontos cortados, "rotação" que é reflexão
- Categoria: fragilidade (honestidade gráfica do 3D num plano). Prioridade: **alta**.
- Trecho: Seção V-D ("each layout is centred on its median, given one isotropic scale ... and rotated onto the model's PCA layout by orthogonal Procrustes, then drawn from the same camera; this changes neither the neighbour ranks nor any measure"); Figs. 7 e 8; `docs/make_projection_gif.py` l. 57 a 67 e 164 a 192.
- Explicação, com o que verifiquei:
  1. **Perspectiva.** `render_frame` divide por `depth` (câmera a 3,6, `sx = W/2 + f*xr/depth`), e o raio do ponto também é `4.6*3/depth`. Nos layouts canônicos a profundidade vai de 2,64 a 4,47 (Gemma, t-SNE p=30): pontos próximos aparecem ~1,7 vez ampliados e maiores. A escala isotrópica descrita no texto vale em 3D, não na imagem; tamanho de ponto passa a codificar profundidade sem que a legenda diga. Isso interfere nas leituras de densidade que a própria legenda da Fig. 7 faz ("wide, sparse region", "dense blocks", "evenly filled ball").
  2. **Pontos fora do quadro.** A normalização usa o raio do percentil 90 (`viewer_frame`), com `zoom=1.25`. Contei os pontos projetados fora do painel 1200×675: Gemma t-SNE p=5, 2 pontos (visíveis cortados na borda inferior do painel na Fig. 7); GPT-2 PCA, 10 pontos; GPT-2 t-SNE p=5, 10 pontos, e nesse layout um ponto tem profundidade **negativa** (−1,41), isto é, está atrás da câmera e é desenhado espelhado. As figuras do GPT-2 não estão no PDF, mas estão no README como "the same figure for every model". Uma figura que diz mostrar "the 438 tokens" não pode omitir pontos sem aviso.
  3. **Reflexão.** `procrustes_rotation` devolve `U @ Vt` sem corrigir o determinante. Medi det(R) nos 16 alinhamentos: 10 são reflexões (det = −1; todos os do Qwen e do GPT-2). As medidas não mudam, mas o texto diz "rotated" e o README diz "(rotation only)"; é inexato.
  4. A vista escolhida (yaw −0,6, pitch 18°) é uma entre infinitas; Sedlmair, Munzner e Tory (2013) concluem que "interactive 3D rarely helps but often hurts" para julgar separação de classes, e que 2D costuma ser "good enough". O artigo justifica 3D pelo instrumento interativo, o que é legítimo, mas a figura estática herda os problemas do 3D sem as vantagens da interação.
- Fontes: Sedlmair, Munzner, Tory, IEEE TVCG 19(12), 2013, https://eprints.cs.univie.ac.at/3992/4/sedlmair2013infovis.pdf ; Nonato e Aupetit, IEEE TVCG 2019, doi:10.1109/TVCG.2018.2846735 (página do registro aberta: https://qcai.qcri.org/publications/multidimensional-projection-for-visual-analytics-linking-techniques-with-distortions-tasks-and-layout-enrichment ; texto integral não aberto por limite de acesso).
- Correção: (a) nas figuras estáticas, projeção **ortográfica** e raio de ponto constante (a interface já tem câmera paralela, Figs. 10 e 11); (b) escala que contenha todos os pontos (máximo, ou p99 como no visualizador) ou marcar com seta na borda os pontos fora do quadro e informar o número na legenda; (c) corrigir o sinal (`Vt[-1] *= sign(det)`) para ter rotação pura, ou escrever "rotated or reflected"; (d) para cada painel, mostrar três vistas ortogonais pequenas (PC1×PC2, PC1×PC3, PC2×PC3), ou ao menos acrescentar uma segunda vista em material suplementar.

### C8. Uma palavra ejetada pelo t-SNE (p=5) determina SNS e r_dens de duas linhas da Tabela VI
- Categoria: erro de interpretação / fragilidade. Prioridade: **alta**.
- Trecho: Discussão, "Low perplexity also showed a numerical artefact: ... a single word was occasionally ejected far from the cloud"; Tabela VI, linhas GPT-2 e BERT t-SNE (p=5).
- Explicação: o artefato não é "ocasional" no resultado canônico: com semente 42, em GPT-2 o token "in" está a 6,2 raios-p90 da mediana e em BERT "analysts" a 6,0. Recalculei sem esse único ponto (mesmo layout canônico):

  | Configuração | SNS com / sem | ρ_D com / sem | r_dens(10) com / sem | M_T(10) com / sem |
  |---|---|---|---|---|
  | GPT-2, t-SNE p=5 ("in") | 0,455 / 0,363 | 0,337 / 0,342 | 0,282 / 0,484 | 0,896 / 0,898 |
  | BERT, t-SNE p=5 ("analysts") | 0,469 / 0,390 | 0,322 / 0,333 | 0,145 / 0,255 | 0,877 / 0,879 |

  As medidas de posto (M_T, B_NX, ρ_D) quase não mudam; SNS (dominada por grandes distâncias) e r_dens (correlação de **Pearson** de log-raios, sensível a um valor extremo) mudam muito. Confirma isso o arquivo de sensibilidade: SNS de t-SNE p=5 tem desvio 0,085 a 0,112 entre sementes, contra 0,002 a 0,013 nas demais configurações. Uma tabela com três casas decimais sugere uma precisão que essas duas células não têm.
- Correção: (a) quantificar o artefato (quantos pontos com raio > 3×p90, por modelo e semente); (b) para r_dens, usar correlação de Spearman ou reportar ambas; (c) marcar na Tabela VI as células afetadas e dar o valor sem o ponto ejetado; (d) incluir SNS na Tabela VII (ver C9).

### C9. Estatística descritiva insuficiente para algumas afirmações comparativas
- Categoria: fragilidade. Prioridade: **alta**.
- Trechos: Resumo e Discussão ("GPT-2 has the most faithful t-SNE and UMAP projections and BERT ... the least"; "UMAP reaches the highest trustworthiness in every model"; H2 e H3, "against the seed-to-seed spread"); Tabela VII.
- Explicação:
  1. **Duas fontes de variação, só uma reportada.** A Tabela VII cobre sementes; a amostra de palavras (N = 438) é a outra. Fiz subamostragem pareada de tokens (100 repetições, 80% sem reposição, a mesma subamostra para os quatro modelos, layouts canônicos fixos, M_T(10)). Diferenças com IC 95% percentil:
     - UMAP, GPT-2 − Gemma: +0,001 [−0,006; +0,008] (GPT-2 maior em 63% das repetições).
     - t-SNE p=5, GPT-2 − Gemma: +0,006 [−0,003; +0,014].
     - UMAP, BERT − Qwen: −0,007 [−0,016; +0,001]; t-SNE p=5, BERT − Qwen: −0,004 [−0,011; +0,005].
     - t-SNE p=30: todas as diferenças excluem zero (GPT-2 − Gemma +0,011 [+0,005; +0,018]; BERT − Qwen −0,010 [−0,022; −0,000]).
     Ou seja, "GPT-2 é o mais fiel e BERT o menos" é sustentado em t-SNE p=30, mas em UMAP e t-SNE p=5 o primeiro lugar do GPT-2 e o último do BERT não se distinguem, respectivamente, do Gemma e do Qwen. As médias por semente da Tabela VII concordam (UMAP: GPT-2 0,917 ± 0,003 vs Gemma 0,914 ± 0,002). Ressalva: a subamostragem avalia o mesmo layout (não reprojeta), então mede a variabilidade da avaliação, e os valores absolutos mudam com N; as diferenças pareadas são a leitura válida.
  2. **Dependência de K não dita.** "UMAP reaches the highest trustworthiness in every model" vale de K = 10 em diante; em K = 5 t-SNE p=30 supera UMAP em Qwen (0,945 vs 0,931), GPT-2 (0,957 vs 0,937), Gemma (0,943 vs 0,934) e empata em BERT. A Fig. 5 mostra isso, mas o texto não.
  3. **H2 e H3 sem o desvio das medidas que usam.** A Tabela VII traz M_T, B_NX, s e ρ_D, mas não DB nem SNS, embora `results/sensitivity_*.json` os tenha. Com eles: DB de t-SNE p=30 tem desvio 0,08 a 0,42 (BERT 2,302 ± 0,420, contra 1,922 com semente 42); em Gemma, DB p=30 (1,456 ± 0,101) vs PCA (1,409) fica dentro de meio desvio, e a média por sementes inverte o sinal da comparação da Tabela VI (1,345 < 1,409). Para H3, SNS UMAP vs t-SNE p=30 em Gemma: 0,400 ± 0,004 vs 0,360 ± 0,039, cerca de um desvio. O protocolo (Seção III-E) promete comparar "against the seed-to-seed spread"; para SNS e DB isso não está no artigo.
  4. **Assimetria de leitura em B_NX.** A legenda da Fig. 6 chama t-SNE p=5 de "above zero" no GPT-2 (B_NX = +0,005 em K = 5 e 15) e de "close to zero" no BERT, que tem magnitude igual ou maior e negativa em todo K (−0,002 a −0,012, e −0,006 ± 0,004 por sementes, que é negativo nas cinco sementes se a média e o desvio forem representativos). O critério de "próximo de zero" deveria ser explícito (p.ex. |média| < 2 desvios entre sementes).
  5. Cinco sementes dão uma estimativa grosseira do desvio (IC 95% do desvio padrão com n = 5 vai de ~0,6× a ~2,9× o valor estimado, pela distribuição qui-quadrado com 4 g.l.). Para as afirmações de sinal, que têm margens de 5 a 10 desvios, isso basta; para as comparações finas acima, não.
- Fontes: Espadoto et al. reconhecem que não rodam múltiplas execuções e listam isso como limitação ("Toward a Quantitative Survey of Dimension Reduction Techniques", IEEE TVCG 27(3), 2021, https://webspace.science.uu.nl/~telea001/uploads/PAPERS/TVCG19/paper.pdf ), o que reforça que o ENSy está à frente da prática comum ao reportar sementes; a sugestão é ir um passo além. Wattenberg et al. sobre ruído em t-SNE ("Recognizing these clumps as random noise is an important part of reading t-SNE plots"), https://distill.pub/2016/misread-tsne/
- Correção: (a) acrescentar à Tabela VII as colunas SNS e DB (os dados já existem); (b) acrescentar intervalos por subamostragem/bootstrap de tokens às comparações entre modelos (o código é ~25 linhas sobre `coranking.evaluate`); (c) reescrever o Resumo e a Discussão: "GPT-2 has the highest trustworthiness under t-SNE (p = 30); under UMAP and t-SNE (p = 5) GPT-2 and Gemma 2 are indistinguishable"; "UMAP has the highest M_T for K ≥ 10"; (d) definir o critério de "neutro".

### C10. A afirmação "every projection inflates category separation" depende da escolha do Silhouette
- Categoria: fragilidade metodológica. Prioridade: **alta**.
- Trecho: Resumo ("every projection inflates the separation of the linguistic categories"), Discussão ("Projections inflate category separation"), Tabela V.
- Explicação: o Silhouette em ℝ^d é calculado com cosseno e o de 3D com Euclidiana; com Euclidiana na esfera em ℝ^d ele cai à metade (Qwen 0,031 → 0,016; GPT-2 0,048 → 0,026; Gemma 0,044 → 0,023; BERT 0,025 → 0,014). Mais importante: Silhouette depende da magnitude das distâncias, que se concentram em alta dimensão, então valores baixos em ℝ^d não significam necessariamente categorias misturadas. Medi o *neighbourhood hit* (fração dos 7 vizinhos mais próximos com a mesma categoria; definição de Espadoto et al., K = 7), que é de posto e comparável entre espaços:

  | Modelo | ℝ^d (cosseno) | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap |
  |---|---|---|---|---|---|---|
  | Qwen | 0,842 | 0,811 | 0,816 | 0,833 | 0,872 | 0,825 |
  | GPT-2 | 0,854 | 0,827 | 0,849 | 0,859 | 0,860 | 0,856 |
  | Gemma 2 | 0,837 | 0,842 | 0,827 | 0,845 | 0,864 | 0,852 |
  | BERT | 0,791 | 0,821 | 0,821 | 0,806 | 0,866 | 0,808 |

  As categorias já são localmente coesas no espaço original (≈ 0,79 a 0,85, contra 1/3 ao acaso), e várias projeções **reduzem** essa coesão (PCA e t-SNE p=5 em Qwen e GPT-2). O que as projeções inflam é a separação **global** medida por Silhouette e DB. A conclusão do artigo ("a visually clean separation ... is weak evidence") ainda vale, mas a frase "every projection inflates" é forte demais e pode ser contestada pela banca com exatamente esta tabela.
- Fonte: Espadoto et al. 2021 (link acima), definição de neighbourhood hit e K = 7.
- Correção: reportar neighbourhood hit em ℝ^d e em 3D (mesmo K), usar a mesma métrica para o Silhouette nos dois espaços (ou explicar a escolha), e reformular: "projections inflate the global separation (Silhouette, DB) while local category coherence, already high in the original space, changes little".

### C11. A verificação de reprodutibilidade na CI não falha, e o artigo sugere que falha
- Categoria: erro (afirmação de reprodutibilidade). Prioridade: **alta**.
- Trecho: Seção III-E, "Reproducibility ... compares its numbers with the committed results"; Contribuição 2 ("a continuous-integration run that rebuilds the dataset and reproduces the results"); `.github/workflows/experiment.yml`, passo "Compare with the committed results".
- Explicação: (1) `python -m ensy.compare ... --markdown | tee -a $GITHUB_STEP_SUMMARY` é chamado **sem `--strict`**; `ensy/compare.py` só sai com código 1 se `--strict` for dado. (2) Mesmo com `--strict`, o passo usa o shell padrão, que no Linux é `bash -e {0}` **sem `-o pipefail`**, então o código de saída seria o do `tee` (0). (3) Os resultados de sensibilidade não são comparados (o laço só cobre `main_*` e `ablation_*`). Resultado: uma divergência aparece no resumo com "⚠", mas a execução termina verde. O artigo e o README dão a entender um teste de aceitação.
- Fonte: GitHub Docs, workflow syntax: shell não especificado roda `bash -e {0}`; `shell: bash` roda `bash --noprofile --norc -eo pipefail {0}`, https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax
- Correção: `shell: bash` no passo, `--strict --tol 1e-6` para PCA/PCA-NC/Isomap e tolerância separada (declarada no artigo) para t-SNE/UMAP; incluir `sensitivity_*`; e escrever no artigo o que acontece quando falha.

### C12. O Apêndice A promete reprodução bit a bit que a Seção VI-B nega; resultados gerados num commit anterior ao código atual
- Categoria: erro / redação. Prioridade: média.
- Trechos: Apêndice A, passo 4 ("on x86-64 processors with AVX2, the package fixes the kernels that t-SNE and UMAP need to match bit for bit"); Seção VI-B ("bit-for-bit reproduction of UMAP is established here only for processors without AVX-512"); notas das Tabelas IV, VI, VII ("commit 62263974 (clean working tree)").
- Explicação: processadores com AVX-512 também têm AVX2; o passo 4 diz que bastará AVX2, e a Seção VI-B diz o contrário para UMAP. Além disso, `git diff 62263974 HEAD -- ensy/` mostra mudanças em `ensy/__init__.py` (fixação de OPENBLAS_CORETYPE na importação), `ensy/projection.py` (limitação a 4 threads) e `ensy/experiment.py` (novos campos de ambiente). Os resultados versionados vêm do commit anterior a essas mudanças; a equivalência é afirmada pelo teste no i9-13900K, mas o leitor que clona o HEAD roda outro código do que o que gerou as tabelas. A nota da Tabela VII também diz "seed 42" numa tabela de cinco sementes.
- Fonte: Sandve et al. 2013, regra 1 ("For Every Result, Keep Track of How It Was Produced"), link acima.
- Correção: no passo 4, "on x86-64 processors with AVX2 and without AVX-512"; rodar a CI no commit final e atualizar as notas, ou declarar explicitamente que o código do HEAD foi verificado como equivalente e em qual máquina; corrigir a nota da Tabela VII ("seeds {0, 1, 2, 3, 42}").

### C13. Falta a figura que sustenta o achado central, com incerteza
- Categoria: sugestão. Prioridade: média.
- Trecho: Fig. 6 e Tabela VII.
- Explicação: o primeiro achado do Resumo ("the sign ... follows the perplexity ... by margins well beyond the seed-to-seed variation") é mostrado numa figura sem incerteza (Fig. 6, semente 42) e numa tabela sem K (Tabela VII, só K = 10). Os dados de K = 5..20 com média e desvio por sementes já existem.
- Correção: substituir a Fig. 4 por uma figura B_NX(K) de t-SNE p=5, t-SNE p=30 e UMAP com faixa ±1 desvio (ou os cinco pontos por semente), um painel por modelo, com as cores de C1. Opcionalmente, uma figura da própria matriz de co-ranking (log de q_kl) para um caso, que é a representação canônica do arcabouço de Lee e Verleysen e ajuda a banca a entender LT_K/UT_K.

### C14. GIF: rotação da câmera simultânea à transição entre layouts; cartão de métricas durante a interpolação
- Categoria: sugestão. Prioridade: baixa.
- Trecho: Seção V-D e README (`docs/figures/projections_qwen.gif`, 1280×720, 285 quadros, 19 s, 7,9 MB).
- Explicação: a câmera orbita enquanto os pontos se movem, de modo que movimento de dados e movimento de ponto de vista se somam. Nos quadros de transição (título "Isomap → PCA") o cartão já mostra os valores do layout de destino enquanto os pontos estão em posições interpoladas, que não são projeção alguma. Heer e Robertson (2007) recomendam transições simples e separar mudanças (o exemplo deles separa reescala de eixos da mudança de valores) e observam que rotação é mais difícil de acompanhar que translação.
- Fonte: Heer, Robertson, "Animated Transitions in Statistical Data Graphics", IEEE TVCG 13(6), 2007, https://homes.cs.washington.edu/~jheer/files/2007-AnimatedTrans-InfoVis.pdf
- Correção: em cada etapa, primeiro transicionar com a câmera parada, depois orbitar; ocultar o cartão (ou mostrar "interpolação") durante a transição.

### C15. Questões menores de redação e organização
- Categoria: redação. Prioridade: baixa.
  1. Seções V-E e V-F são só títulos no PDF (p. 8); as tabelas flutuaram para a p. 10. Acrescentar uma frase de leitura a cada uma, e o mesmo para os Apêndices B a D (títulos isolados na p. 14, figuras e tabelas em outras páginas).
  2. Ordem dos modelos: tabelas em Qwen, GPT-2, Gemma, BERT; Figs. 5 e 6 em Qwen, Gemma, GPT-2, BERT. Unificar.
  3. Tabela V usa "2304"; Tabela I usa "2,304".
  4. Fig. 6: dizer na legenda que B_NX ∈ [−1, 1] e que o eixo mostra só ±0,045, para não exagerar visualmente diferenças de 0,01.
  5. Fig. 8 ("in BERT nouns and verbs overlap the most"): ancorar num número (Silhouette ou neighbourhood hit por par de categorias), já que é uma vista única de 3D.
  6. Tabelas IV e VI repetem as colunas Model/Algorithm com 20 linhas cada; podem ser fundidas numa tabela com M_T, M_C, Q_NX, B_NX, B_TC, s, DB, SNS, ρ_D, r_dens (mais compacta, e o leitor compara tudo numa linha), com a Tabela V como linha "ℝ^d" por modelo.

## Verificações executadas

Nada foi alterado em `/home/claude/ensy`; scripts auxiliares ficaram em `/tmp/rc/`.

1. Leitura integral de `docs/DOCS.tex` (1282 linhas) e das 17 páginas de `docs/DOCS.pdf`, de `README.md` (trechos de figuras e reprodutibilidade), `docs/AUDIT.md` (sumário), `.github/workflows/experiment.yml` e `figures.yml`, `ensy/compare.py`, `docs/update_results.py` (figuras de curvas), `docs/make_projection_gif.py` (normalização, Procrustes, câmera).
2. Inspeção visual de todas as figuras do PDF, de `projections_gemma2_print.png` em resolução total, de recortes de `fig01_workspace.png` e `fig06_probing.png`, e de quatro quadros do GIF (0, 60, 140, 284). Dimensões de todas as imagens em `docs/figures` e `docs/screenshots`.
3. Simulação de deficiência de cor (matrizes de Machado et al. 2009, severidade 1,0, conferidas na página dos autores) e ΔE*ab CIELAB 1976 para as paletas das curvas, das categorias, da sondagem e do RdBu; imagem simulada (deuteranopia) da Fig. 6; luminosidade L* para leitura em cinza.
4. Contagem de pontos fora do quadro, profundidade mínima/máxima e det(R) de Procrustes nos layouts canônicos `/mnt/user-data/uploads/embeddings/layouts-f49da0f/*.npz`, reproduzindo a geometria de `render_frame` (W = 1200, zoom 1,25, yaw −0,6, pitch 18°).
5. Recalculo de SNS, ρ_D, DB, r_dens, M_T e B_NX para GPT-2 e BERT t-SNE p=5 com e sem o ponto mais distante, usando `ensy.quality.evaluate` e `ensy.coranking.evaluate` sobre os layouts canônicos e os embeddings brutos; os valores "com" coincidem com as Tabelas IV e VI.
6. Subamostragem pareada de tokens (100 × 80%, semente 0) para M_T(10) de UMAP, t-SNE p=5 e p=30 nos quatro modelos.
7. Silhouette (cosseno e Euclidiana) em ℝ^d e neighbourhood hit (K = 7) em ℝ^d e nos cinco layouts 3D de cada modelo.
8. Leitura de `results/sensitivity_*.json` para SNS e DB por sementes; leitura das curvas B_NX(K) e M_T(K) de `results/main_*.json` para conferir as legendas das Figs. 5 e 6.
9. `git log` e `git diff 62263974 HEAD -- ensy/`.
10. Não reexecutei t-SNE nem UMAP (usei os layouts do artefato de CI); portanto não verifiquei independentemente a reprodução bit a bit.

Fontes abertas: Distill (Wattenberg et al. 2016); Espadoto et al. 2021 (PDF do autor); Sedlmair et al. 2013 (PDF institucional); página de Machado et al. 2009; Wong 2011 (PDF espelhado); IEEE Author Center "Improve your graphics"; GitHub Docs (workflow syntax); Sandve et al. 2013 (PLOS); Heer e Robertson 2007 (PDF do autor); registro de Nonato e Aupetit 2019 (só metadados e resumo, texto integral não verificado). Não verificado: se ColorBrewer marca RdBu-7 como "colorblind safe" (a página não carregou o esquema; a afirmação de segurança acima vem da minha simulação).

## Recomendação

**Aceitar com revisões maiores (major revision).** O instrumento e o protocolo são bons e, em vários aspectos (proveniência, sensibilidade a sementes, honestidade sobre UMAP), estão acima da prática da área. Mas, do ponto de vista de visualização e estatística, quatro pontos precisam ser corrigidos antes da defesa porque atingem afirmações do Resumo ou a credibilidade das figuras: C1 (a figura do achado principal não é legível para daltônicos nem em cinza), C8 e C9 (duas células da Tabela VI são determinadas por um único ponto, e o ranking "GPT-2 mais fiel / BERT menos fiel" só se sustenta em t-SNE p=30), C10 ("every projection inflates separation" não resiste a uma medida de posto) e C11 (a CI não falha quando os números divergem). C3 e C7 são correções rápidas mas visíveis para a banca. Todas são tratáveis com os dados e o código que já existem, sem novos experimentos caros.
