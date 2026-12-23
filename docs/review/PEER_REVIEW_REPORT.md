# Relatório da revisão por pares simulada (ENSy)

Três revisores especialistas, simulados por agentes independentes,
revisaram o artigo (versão 2.2.0, commit c9be343) e o código em duas
rodadas: uma revisão independente e uma discussão em que cada um leu,
contestou e incorporou os pontos dos outros dois. As regras eram as de uma
revisão de conferência IEEE: apontar o trecho exato, citar fonte pública
aberta, distinguir erro de fragilidade e de sugestão, e verificar números
rodando código sobre os embeddings. Os textos completos estão em
[`revisores/`](revisores/).

## 1. Revisores

| Revisor | Especialidade | Recomendação (rodadas 1 e 2) |
|---|---|---|
| A | Avaliação de redução de dimensionalidade (co-ranking, trustworthiness, R_NX, stress, densMAP) | Revisões maiores |
| B | Geometria de embeddings de modelos de linguagem (anisotropia, hubs, frequência, tokenização) | Revisões maiores |
| C | Visualização científica, estatística descritiva e reprodutibilidade | Revisões maiores |

Os três confirmaram, recalculando a partir dos embeddings, que a
implementação do co-ranking está correta (fórmulas conferidas contra Lee e
Verleysen 2009, com a troca de nomes U_N/U_X da versão de 2008, e o erro de
α* no preprint de Smelser et al.).

## 2. Pontos de consenso depois da discussão

| # | Problema | Quem levantou | Consenso | O que mudou |
|---|---|---|---|---|
| 1 | O SNS mede só a uniformidade das distâncias projetadas: com distâncias originais concentradas, seu ótimo é √(1 − c²); projeções aleatórias dão 0,383 a 0,392 | A (rodada 1), confirmado por B e C | Retirar o SNS das conclusões | H3 relida por r_D, ρ_D e R_NX; SNS mantido com a linha de base e a explicação |
| 2 | "Toda projeção infla a separação" vinha de Silhouettes incomparáveis | B, C; A com ressalva | A separação global aumenta (AUC de posto), a coerência local quase não muda; a Silhouette exagera | h_10 e A_sep nos dois espaços; texto reescrito |
| 3 | Ordem entre modelos frágil e dependente da medida | A (Q_NX vs M_T), C (subamostragem) | Tirar o ranking do Resumo; exigir intervalo pareado | tabela de comparação entre modelos; Resumo fala de geometria, não de ranking |
| 4 | Cosseno não é invariante a translação; centralizar muda 8% a 29% dos 10 vizinhos e desfaz os hubs do BERT | A, B | Manter o canônico não centralizado e publicar a variante | tabela de robustez (referência centralizada com o mesmo layout; reprojetado) |
| 5 | Hubs no espaço original (BERT 178, Gemma 2 135) | A, B, C | Descrever, sem afirmar causa | Tabela do espaço original; Discussão |
| 6 | Frequência como confundidor (amostra desigual por construção) | B | Controle simples e limitação declarada | pureza entre tercis de frequência (0,64 a 0,74 contra 1/3) |
| 7 | t-SNE e Isomap com métrica "cosine" no scikit-learn (o t-SNE eleva ao quadrado) | A, B | Manter o cosseno, corrigir o texto e mostrar a robustez | variante "euclidean" na tabela de robustez; sinal de B_NX do Isomap não interpretado |
| 8 | Ponto ejetado pelo t-SNE com p=5 domina SNS e r_dens de Pearson | C, B (são hubs do espaço original) | Relatar Spearman primeiro e explicar | ρ_dens por Spearman; Discussão cita "in" (GPT-2) e "analysts"/"disclosed" (BERT) |
| 9 | Figuras: perspectiva, pontos cortados, reflexões de Procrustes chamadas de rotação, paleta não segura para daltônicos | C; B discorda de forçar det = +1 | Câmera ortográfica, todos os pontos no quadro, texto "rotated or reflected", paleta Okabe-Ito com marcadores e traços distintos | `docs/make_projection_gif.py`, `docs/update_results.py` e cores da sondagem no frontend |
| 10 | CI que nunca reprova | C, confirmado por A | `--strict`, `pipefail`, comparar sensibilidade | `experiment.yml` |
| 11 | Uma unidade na última casa decimal muda o layout do t-SNE tanto quanto uma semente | B (rodada 2), verificado | Declarar: reproduzir bit a bit não é estabilidade | Limitações |

## 3. Divergências que ficaram registradas

- **Procrustes com reflexão:** C pedia forçar rotação pura; B mostrou que
  isso piora muito o alinhamento (resíduo 0,68 contra 0,98 no Isomap do
  Qwen). Ficou a reflexão, com o texto corrigido.
- **Centralizar pela média da amostra ou do vocabulário:** B argumenta que,
  pela invariância do softmax a translações em matrizes compartilhadas, a
  média do vocabulário seria mais justificável. O artigo usa a média das
  438 palavras e declara a escolha; a média do vocabulário fica como
  extensão.
- **Subamostragem com layout fixo:** B mostrou que reprojetar dentro de
  cada subamostra aumenta a variação. O artigo declara que os intervalos
  medem a robustez à escolha das palavras com os layouts fixos.

## 4. Resultados novos que a revisão produziu

Todos vêm da execução canônica 51245184233 e são conferidos por
`docs/check_claims.py`:

1. **A técnica mais fiel depende de K.** R_NX(1) do t-SNE é 0,769 a 0,904
   contra 0,240 a 0,346 do UMAP; o UMAP é o melhor em K = 30 nos quatro
   modelos; Isomap ou PCA, em K = 100.
2. **O sinal do t-SNE com perplexidade 30 é robusto:** B_NX(10) negativo em
   todo modelo, semente e variante (−0,068 a −0,021). Com perplexidade 5
   o sinal é pequeno e cai a +0,000 no Qwen com gradiente exato.
3. **As categorias já são coerentes no espaço original:** 77% a 84% dos 10
   vizinhos compartilham a categoria; só o UMAP aumenta essa pureza em todo
   modelo.
4. **O BERT tem a geometria mais concentrada em hubs** e o menor Q_NX sob
   toda projeção (empatado com o Gemma 2 em t-SNE e UMAP); centralizado e
   reprojetado, passa a segundo no t-SNE com perplexidade 30.

## 5. Recomendações não implementadas

| Recomendação | Motivo |
|---|---|
| Robustez com 5 sementes por variante (B) | custo de CI; declarado nas Limitações |
| Reprojetar dentro de cada subamostra de palavras (B) | custo; declarado |
| Média do vocabulário para centralizar (B) | exigiria baixar a matriz inteira de cada modelo |
| Fonte externa de frequência e lematização (B) | extensão de dados |
| Tabela suplementar em 2D (A, C) | os valores 2D da Silhouette existem nos JSON; não foram tabelados |
| Bissecção da diferença do UMAP em AVX-512 (C) | aberto; o CI recusa essas máquinas |
