# Examinador 1: avaliação das respostas do candidato (segunda etapa)

Li `respostas_candidato.md` (E1-P1 a E1-P12, mais a tabela-resumo e as prioridades das l. 467 a 506). Não li os pareceres dos revisores. Conferi por amostragem as saídas do candidato em `/tmp/cand/`: `t1.out` (AUC, R_NX, pureza, sinal de B_NX), `t4.out` (referência centralizada e inicialização comum) e `t7.out` (ruído). Conferi também a docstring do `sklearn/manifold/_t_sne.py` instalado (1.6.1, l. 609 a 613 e l. 876). Os números citados pelo candidato batem com essas saídas. Nada em `/home/claude/ensy` foi alterado.

Notas de 0 a 10. "Classificação justa?" avalia o rótulo que o próprio candidato deu (defendida/parcial/concedida).

---

## Avaliação por pergunta

### E1-P1. Hubness e a ordem entre modelos
**Nota: 8,5. Classificação "Concedida": justa.**

O candidato confirmou meus números e foi além: fez a ablação com referência centralizada. O resultado é forte, porque o BERT sai do último lugar (UMAP 0,895 → 0,922; t-SNE p30 0,876 → 0,915) e a assimetria da k-ocorrência cai de 6,85 para 1,58. A reescrita proposta ("a dimensão nominal não explica; a anisotropia e a hubness são explicação candidata") é a correta.

**Réplica.** "Atenção à interpretação. As projeções foram calculadas no espaço não centralizado e avaliadas contra a referência centralizada. Isso mostra que t-SNE e UMAP reproduzem melhor as vizinhanças sem a direção média do que as vizinhanças originais. Ou seja, parte da 'infidelidade' do BERT é a impossibilidade de reproduzir hubs em 3D, e não um defeito da projeção. Diga isso com essas palavras. E note que, na sua própria `t4.out`, o B_NX da UMAP no GPT-2 muda de sinal com a referência centralizada (+0,012 → −0,003): mais um motivo para não tratar o sinal de B_NX como propriedade estável."

### E1-P2. Semente única, nenhum teste, nenhuma reamostragem
**Nota: 8,0. Classificação "Parcial": justa.**

A resposta separa bem o que resiste (o contraste p5 contra p30, cujas faixas não se tocam, e GPT-2 contra BERT em 10 subamostras) do que não resiste ("UMAP tem a maior M_T em todo modelo", o sinal de B_NX da UMAP no GPT-2 e no Gemma). A reamostragem de palavras foi feita, o que eu não esperava. A correção ainda é promessa: a matriz principal continua com uma semente.

**Réplica.** "Você propõe Wilcoxon pareado sobre sementes. Com cinco sementes, o menor p-valor bilateral possível do Wilcoxon exato é 2/32 = 0,0625, nunca abaixo de 0,05. O teste é inútil com n = 5. Ou aumente o número de sementes (o custo em N = 438 é desprezível; 20 a 30 sementes resolvem), ou fique só com intervalos e diga isso explicitamente. E a frase do resumo 'well beyond the seed-to-seed variation' só pode ficar se o contraste for o de p5 contra p30, que é o que você agora restringe; está correto."

### E1-P3. Barnes-Hut e taxa de aprendizado
**Nota: 8,5. Classificação "Parcial": justa.**

Na taxa de aprendizado, **o candidato tem razão e eu retiro a objeção.** A documentação instalada do scikit-learn diz que a taxa dele é quatro vezes a das outras implementações ("our learning_rate=200 corresponds to learning_rate=800"). Assim, 50 no scikit-learn equivale a 200 nas unidades de Kobak & Berens, exatamente o padrão que eles mantêm para conjuntos pequenos. Foi uma boa resposta, ancorada no código.

No Barnes-Hut, a minha objeção se confirmou. Com o gradiente exato, o B_NX(10) com p = 5 vai a 0,000 no Qwen e a +0,001 no BERT, e a KL final é sempre menor (Qwen p5: 0,437 contra 0,734). A GPT-2 p30 com BH parou em 799 iterações. O contraste de sinal p5/p30 sobrevive, mas a "leve intrusão em três modelos" com p = 5 não sobrevive.

**Réplica.** "Se o método exato converge melhor (KL menor) e custa nada em N = 438, por que ele não passa a ser a configuração canônica, em vez de uma tabela de robustez? Hoje o artigo relata como resultado principal a versão com o erro de otimização maior. E a frase sobre a palavra ejetada deve sair, se não for diagnosticada."

### E1-P4. H3 e a inicialização
**Nota: 8,0. Classificação "Parcial": justa.**

O controle de Kobak & Linderman foi feito (inicialização PCA e aleatória para os dois métodos). Com ele, o SNS da UMAP continua maior que o da t-SNE p30 nos quatro modelos, e o ρ_D se mantém como antes. A resposta também reconhece os dois problemas de texto: a inicialização da UMAP não declarada e o critério "nas duas perplexidades" não aplicado. A comparação com p = 5 foi feita e muda o quadro, o que é honesto.

**Réplica.** "As execuções de UMAP desta análise foram numa máquina com AVX-512, uma semente por condição. Para o texto, preciso de média e DP do SNS sobre as sementes; hoje o SNS nem está na tabela de sensibilidade. A conclusão de H3 deve dizer qual das duas perplexidades e qual medida: 'UMAP preserva melhor a ordem das grandes distâncias que a t-SNE p30 em três modelos; nenhuma vantagem em proporções'."

### E1-P5. Faixa de K, R_NX, AUC e linha de base
**Nota: 9,0. Classificação "Concedida": justa.**

Esta é a melhor resposta. O candidato calculou a linha de base (M_T ≈ 0,50; Q_NX ≈ K/(N−1)) e a curva R_NX completa, e relatou contra si mesmo que a ordem se inverte. Pela AUC em log K, a t-SNE p30 tem a maior AUC nos quatro modelos (0,448 a 0,507) e a UMAP fica abaixo das duas t-SNE (0,360 a 0,381). Ele também confirmou que o sinal de B_NX da t-SNE p30 vira positivo a partir de K ≈ 34 a 39 em três modelos.

**Réplica (curta, não por insuficiência).** "Lembre ao leitor que a AUC_lnK pondera K pequenos com peso 1/K. A UMAP perde ali por causa do `min_dist`, que desfaz a ordem dos vizinhos mais próximos, mas, por exemplo, tem R_NX(50) maior que a t-SNE p30 no GPT-2 (0,437 contra 0,418). Relate a curva, não só o escalar, e corrija o resumo, que hoje sugere a UMAP como a mais fiel."

### E1-P6. Falsificabilidade de H1 e p = 30 pós-hoc
**Nota: 7,0. Classificação "Concedida": justa.**

A concessão é honesta, e a citação do plano (p = 5 "adotada devido ao pequeno tamanho amostral") mostra que ele foi conferir. Mas a correção proposta tem um problema de método.

**Réplica.** "Você propõe reescrever H1 como uma hipótese ordinal específica, agora. Uma hipótese escrita depois de ver os resultados não é testada por esses resultados. A única saída íntegra é apresentar H1 como premissa (ou resultado descritivo) e, se quiser uma hipótese ordinal, declará-la como hipótese para trabalho futuro ou testá-la num conjunto novo de palavras. O mesmo vale para H3: a reformulação 'sob inicializações padrão' é uma qualificação legítima; uma nova hipótese não é."

### E1-P7. Silhouettes não comparáveis
**Nota: 9,0. Classificação "Concedida": justa.**

A resposta troca a Silhouette pela pureza de 10-NN, que é a medida coerente com o resto do trabalho, e o resultado muda a narrativa. As categorias já estão localmente separadas no original (pureza 0,77 a 0,84 contra 0,33 do acaso), a PCA reduz a pureza em dois modelos e a UMAP a aumenta. A Silhouette 2D omitida vai para o suplemento. É exatamente a correção certa. Sem réplica.

### E1-P8. Por que 3D
**Nota: 8,0. Classificação "Parcial": justa.**

O 3D foi assumido como escolha de instrumento não validada, e o candidato trouxe números em 2D genuíno: M_T cai em todas as 20 configurações, e o B_NX da t-SNE p30 continua negativo nos quatro modelos.

**Réplica.** "'Limite superior para o 2D' vale para a melhor projeção 2D do mesmo algoritmo, não para a imagem na tela. Diga as duas coisas separadamente, como você mesmo começou a dizer: o layout 3D é medido; a vista 2D da tela é uma segunda projeção, perspectiva, não medida."

### E1-P9. B_NX contra B_TC
**Nota: 8,5. Classificação "Parcial": justa (eu aceitaria "defendida" na parte técnica).**

**O candidato me corrige com razão em dois pontos.**
1. As contagens brutas de intrusões e extrusões duras são iguais por construção, porque cada linha tem K vizinhos nos dois espaços. Isso está no próprio artigo (l. 517 e 518), e eu não deveria ter sugerido relatá-las.
2. Com vizinhanças do mesmo tamanho K, precisão e recuperação coincidem (as duas valem Q_NX). Para separá-las é preciso usar raios diferentes ou as versões suavizadas de Venna et al.

A correção de texto ("B_NX negativo", e "intrusivo/extrusivo" só quando B_NX e B_TC concordam) é a adequada.

**Réplica (curta).** "Então o que ainda falta é a frase da l. 259 a 262. Se ela é uma intuição, e não uma identidade, ela não pode sustentar a leitura de B_NX positivo como 'intrusivo' no resumo. Use a formulação condicional que você propôs."

### E1-P10. Figuras alinhadas por Procrustes
**Nota: 7,5. Classificação "Parcial": um pouco generosa; é quase uma concessão integral.**

O candidato acertou que o alinhamento ortogonal não muda nenhuma medida e concedeu todo o resto: os eixos sem significado fora da PCA, o viés da inicialização PCA, o erro Qwen/Gemma e as legendas sem número. Não houve nenhuma defesa de conteúdo.

**Réplica.** "Se a t-SNE parte da PCA e a figura é rotacionada para a PCA, a semelhança visual entre os dois painéis é em parte construída. Qual é a alternativa? Proponho alinhar tudo a um referencial neutro (por exemplo, a projeção MDS clássica dos dados originais) ou mostrar cada painel no seu próprio sistema de eixos principais. Decida e justifique na legenda."

### E1-P11. Escalas de vizinhança e grade da UMAP
**Nota: 8,0. Classificação "Parcial": justa.**

A grade 3 × 3 foi feita e mostra duas coisas relevantes. A conclusão de H3 sobre SNS se mantém em toda a grade. Mas "UMAP tem a maior M_T" depende de n_neighbors = 15: com 5 vizinhos, a UMAP fica abaixo da t-SNE p30 nos quatro modelos. A admissão de que a justificativa de p = 5 é fraca é honesta.

**Réplica.** "Isso fecha o círculo: a sua frase da l. 882 a 885 ('a statement about a hyperparameter as much as about the algorithm') vale para todos os métodos, não só para a t-SNE. Escreva assim na Conclusão."

### E1-P12. Estabilidade das ordens
**Nota: 8,0. Classificação "Defendida": justa para M_T, incompleta para B_NX.**

O candidato testou com ruído, com float32 contra float64 e com empates, e explicou por que M_T é robusto: o erro é ponderado pela distância à fronteira K.

**Réplica.** "Exatamente por isso a medida mais frágil não é M_T, é B_NX: ele conta eventos brandos sem ponderação, e uma troca na fronteira é um evento cheio. Sua `t7.out` só relata ΔM_T. Repita com B_NX(10) e Q_NX sob o mesmo ruído. Se o B_NX da UMAP no GPT-2 mudar de sinal, como mudou com a referência centralizada, isso vai para as Limitações."

---

## Quadro-resumo

| Pergunta | Nota | Classificação do candidato | Justa? |
|---|---|---|---|
| E1-P1 | 8,5 | Concedida | Sim |
| E1-P2 | 8,0 | Parcial | Sim |
| E1-P3 | 8,5 | Parcial | Sim (retiro a objeção sobre a taxa de aprendizado) |
| E1-P4 | 8,0 | Parcial | Sim |
| E1-P5 | 9,0 | Concedida | Sim |
| E1-P6 | 7,0 | Concedida | Sim |
| E1-P7 | 9,0 | Concedida | Sim |
| E1-P8 | 8,0 | Parcial | Sim |
| E1-P9 | 8,5 | Parcial | Sim (eu aceitaria "defendida" na parte técnica) |
| E1-P10 | 7,5 | Parcial | Generosa (é quase concessão) |
| E1-P11 | 8,0 | Parcial | Sim |
| E1-P12 | 8,0 | Defendida | Sim para M_T; falta B_NX |

Média das respostas: 8,2.

Sobre a postura: o candidato não defendeu nenhuma afirmação indefensável, refez as análises em vez de argumentar, relatou resultados contra a própria tese (a AUC em log K, o método exato com p = 5) e me corrigiu com fundamento em dois pontos (unidades da taxa de aprendizado; igualdade das contagens duras e de precisão/recuperação). É o comportamento que se espera de um pesquisador.

---

## Parecer final

**Aprovado com ressalvas.**

**Nota final do trabalho: 8,0.**

**Justificativa.** A parte de engenharia científica é de nível acima do esperado para um TCC: implementação do co-ranking validada contra biblioteca independente e casos sintéticos, protocolo congelado com hash, reprodutibilidade investigada até o nível de kernels BLAS, e tudo isso foi confirmado pelas verificações refeitas na defesa (a recomputação das 20 configurações bateu até 9 casas).

O que impede nota maior é que várias conclusões do resumo e da Discussão, na versão submetida, **não resistem às análises que o próprio candidato fez na defesa**:
- a superioridade da UMAP em fidelidade é restrita a K ≈ 10, n_neighbors = 15 e uma semente; pela AUC em log K ela fica atrás das duas t-SNE;
- "BERT é o menos fiel" depende da centralização;
- a "inflação da separação" era um artefato de comparação entre Silhouettes;
- a "leve intrusão" com p = 5 está na ordem do erro do Barnes-Hut;
- H1 não é uma hipótese testável.

Nenhum desses é erro de implementação; são erros de inferência a partir de dados corretos. Por isso a nota fica em 8 e não abaixo: a correção é de texto e de análises suplementares, não de método.

**Condições obrigatórias de correção (para a versão final):**
1. **Resumo, Discussão e Conclusão reescritos** de acordo com as análises da defesa: fidelidade da UMAP restrita à vizinhança K ≈ 10 e aos parâmetros padrão; "BERT o menos fiel" e "independently of dimension" rebaixados, com a ablação de referência centralizada e a hubness relatadas (E1-P1, E1-P5, E1-P11).
2. **Curva R_NX(K) completa, de K = 1 a N−2, em eixo log, com AUC_lnK e linhas de base nulas** (M_T ≈ 0,5; Q_NX = K/(N−1)) nas tabelas (E1-P5).
3. **Variabilidade em todas as frases ordinais:** matriz principal com várias sementes (no mínimo as cinco existentes; recomendo 20 ou mais se houver intenção de teste) e média ± DP. Retirar a proposta de Wilcoxon com n = 5 (E1-P2).
4. **Substituir a comparação de Silhouettes entre espaços** pela pureza de k-NN nos dois espaços, com a mesma métrica dos dois lados. Reformular H2 em conformidade (E1-P7).
5. **t-SNE:** relatar o método exato, preferencialmente como canônico, ou ao menos em tabela de robustez com KL final e iterações. Retirar ou qualificar a "leve intrusão" com p = 5. Explicar a convenção de unidades da taxa de aprendizado. Retirar a frase da palavra ejetada se ela não for diagnosticada (E1-P3).
6. **H1 apresentada como premissa descritiva**, sem reformulação pós-hoc como hipótese testada. Separação explícita entre o que foi pré-especificado (p = 5, medidas, K = 10) e o que é exploratório (p = 30, ablações) (E1-P6).
7. **B_NX:** "positivo/negativo" no lugar de "intrusivo/extrusivo" sempre que B_TC não concordar. A frase das l. 259 a 262 em forma condicional. Estabilidade de B_NX sob ruído na referência, relatada nas Limitações (E1-P9, E1-P12).
8. **Declarar todos os padrões** (UMAP `init`; Isomap `eigen_solver` e `path_method`). Reescrever a conclusão de H3 com as duas perplexidades e a condição de inicialização comum (E1-P4).
9. **Figuras:** corrigir a referência Qwen/Gemma (l. 945 a 948). Rotular a tríade de eixos como orientação de referência. Ancorar em número cada afirmação visual das legendas. Declarar o percentil de escala (E1-P10).

**Recomendações não obrigatórias:**
- Tabela suplementar 2D (E1-P8).
- Repetir com o Qwen 2.5 base, em vez do Instruct.
- Grade da UMAP como análise de sensibilidade com sementes.
