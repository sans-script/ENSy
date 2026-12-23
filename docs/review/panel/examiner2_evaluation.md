# Examinador 2: avaliação das respostas do candidato (E2-P1 a E2-P12)

Documento avaliado: `/home/claude/review/banca/respostas_candidato.md` (seção "Examinador 2", l. 171 a 313, e tabela-resumo, l. 479 a 490). Conferi também os scripts e saídas do candidato em `/tmp/cand/` (`t1.py`, `t4.py`, `t4.out`, `t5.out`, `t6.out`).

## Verificações que rodei nesta etapa

Rodei tudo com `/home/claude/venv/bin/python -I` e scripts em `/tmp/ex2/` (`e.py`, `f.py`, `g.py`, `h.py`). Usei os embeddings de `/mnt/user-data/uploads/embeddings/*.npy` normalizados em L2 e os layouts canônicos de `layouts-f49da0f/layouts_*.npz`, que o próprio candidato mostrou baterem com `results/main_c2416895b599.json` (`t0.py`). As métricas vieram de `ensy.coranking.evaluate`. Nada em `/home/claude/ensy` foi alterado.

1. **Referência centralizada com as projeções congeladas de fato.** Subtraí a média, renormalizei e reavaliei os layouts canônicos sem reprojetar. Resultado com K = 10:

   | Modelo | t-SNE p5: M_T / B_NX | t-SNE p30: M_T / B_NX | UMAP: M_T / B_NX |
   |---|---|---|---|
   | Qwen | 0,881 / +0,012 | 0,887 / −0,035 | 0,902 / +0,030 |
   | GPT-2 | 0,907 / +0,001 | 0,925 / −0,040 | 0,934 / +0,003 |
   | Gemma 2 | 0,898 / +0,025 | 0,911 / −0,037 | 0,918 / +0,007 |
   | BERT | 0,888 / −0,012 | 0,887 / −0,050 | 0,904 / +0,004 |

   Centralizar os vetores brutos, antes da normalização, dá números iguais até ±0,004.
2. **O `t4.py` do candidato não faz o que o cabeçalho diz.** O cabeçalho anuncia "mesmas projeções congeladas", mas o código chama `P.project(Xc, a)`, isto é, **reprojeta** os dados centralizados. Daí vêm os números citados na resposta (BERT t-SNE p30 0,915, UMAP 0,922). Os dois experimentos são legítimos, mas medem coisas diferentes.
3. **Pureza com `category_share ≥ 0,9`.** O candidato usa os 380 itens como pontos avaliados e todos os 438 como vizinhos possíveis. Recalculei assim e bati com os números dele. Restringindo também os vizinhos aos 380, obtenho 0,869, 0,871, 0,854 e 0,796 (Qwen, GPT-2, Gemma 2, BERT). A conclusão não muda.
4. **Pureza sem vizinhos de mesmo prefixo.** Reproduzi exatamente: 0,829, 0,836, 0,817 e 0,762.
5. **Frequência contra categoria, tabela cruzada.** O tercil inferior de frequência tem 99 verbos, 46 palavras funcionais e **nenhum** substantivo. O tercil do meio tem 93 substantivos. O superior tem 80 funcionais e 53 substantivos. Os tercis, portanto, quase reproduzem a partição.
6. **Pureza de categoria condicionada à frequência.** Entre vizinhos do **mesmo** tercil, a pureza de categoria é 0,92 (BERT 0,88). Entre vizinhos de tercil **diferente**, é 0,73, 0,74, 0,71 e 0,64 (Qwen, GPT-2, Gemma 2, BERT), contra 0,33 do acaso. Cerca de 47% dos 10 vizinhos são de outro tercil.

Correção de mim mesmo: na arguição (P5) eu comparei a pureza por categoria (0,77 a 0,84) com a pureza por tercil (0,51 a 0,53). O item 5 mostra que essa comparação é fraca, porque as duas partições estão confundidas. O argumento correto é o do item 6. Ele favorece o candidato, mas ele não o fez.

---

## Avaliação pergunta a pergunta

### E2-P1. Inflação da separação: nota 8
**Classificação "concedida": justa.** O candidato reproduziu os números, aceitou a reformulação e estendeu a leitura a H2 com dados próprios (só a UMAP aumenta a pureza nos quatro modelos). É a resposta certa. Falta apenas fixar no texto a definição operacional da pureza (K, métrica em cada espaço, como entram os empates) e pô-la na tabela de referência do espaço original. Não é preciso réplica.

### E2-P2. "Conhecimento" no título: nota 6
**Classificação "parcial": justa, talvez generosa.** A distinção entre o título do artigo e o do TCC é correta, e a definição de "similaridade lexical distribucional estática" é a que eu esperava. O ponto fraco é deixar a decisão em aberto ("decisão do autor com o orientador").

**Réplica.** "A banca avalia o TCC, não só o artigo. Se o documento depositado se chama 'Representação Geométrica do Conhecimento', isso precisa ser resolvido antes do depósito, e não fica a critério de ninguém depois. Escolha agora: ou o título muda, ou a Introdução define conhecimento lexical distribucional e exclui por escrito o conhecimento factual e relacional. Qualquer das duas me serve; nenhuma das duas não me serve."

### E2-P3. Referência não centralizada; citação de Ethayarajh: nota 4
**Classificação "concedida": justa quanto à concessão, mas a evidência está errada.** O candidato diz ter rodado "a referência centralizada" e que o BERT "passa de último a segundo". O script, porém, reprojeta os dados centralizados (item 2 acima). Com as projeções congeladas, que é a ablação que eu pedi, os números são outros:
- **t-SNE p30:** o BERT fica empatado em último com o Qwen (0,887 e 0,887).
- **UMAP:** o BERT fica em terceiro (0,904, acima do Qwen com 0,902 e abaixo do Gemma 2 com 0,918).
- **Sinal de B_NX em p = 5:** o candidato diz que ele "se mantém nos quatro modelos", com +0,003 no BERT. Mas o valor canônico do BERT já é −0,006, e, com a referência centralizada e a projeção congelada, é −0,012. No BERT o p = 5 é neutro, com sinal instável, como o próprio artigo diz.

O padrão robusto é só o de p = 30 (negativo nos quatro modelos, nas duas versões). A parte da citação está correta: r4 e r5 tratam de representações contextuais.

**Réplica.** "O seu `t4.py` diz no cabeçalho 'mesmas projeções congeladas' e na linha seguinte chama `project(Xc, a)`. Isso é outro experimento: o pipeline inteiro sobre o espaço centralizado. Com as projeções congeladas, o BERT continua empatado em último na t-SNE p30 e sobe só para terceiro na UMAP. As duas análises interessam e devem entrar, mas cada uma com o nome certo. E, no BERT em p = 5, o sinal não 'se mantém': é ruído em torno de zero. Um número com rótulo errado numa defesa custa mais do que a ausência do número."

### E2-P4. Partição por rótulo majoritário no WSJ: nota 7
**Classificação "parcial": justa.** O candidato renomeia a partição, faz a análise de sensibilidade pedida e informa o resultado com honestidade (a pureza sobe de 0,02 a 0,03 e a ordem não muda). Isso reproduz. Há uma ressalva: "nenhuma métrica de co-ranking depende dela" é verdade, mas H2 depende dela inteiramente, e isso deveria ter sido dito. Falta também declarar a definição usada no subconjunto: só os pontos avaliados são filtrados, e os vizinhos continuam vindo dos 438. Não é preciso réplica, só a correção no texto.

### E2-P5. Frequência como confundidor: nota 5
**Classificação "parcial": justa.** A concessão está certa (falta a limitação, e a frequência do PTB é um indicador pobre). O argumento quantitativo, porém, repete a comparação fraca que eu mesmo fiz. Os tercis estão confundidos com a categoria: nenhum substantivo no tercil inferior e 99 dos 146 verbos lá. Por isso "a frequência explica menos que a categoria" não decorre de 0,52 contra 0,80.

**Réplica.** "Confira a tabela cruzada: o seu tercil inferior não tem nenhum substantivo, e dois terços dos verbos estão nele. Comparar a pureza por tercil com a pureza por categoria é comparar duas versões da mesma partição. O teste que separa os efeitos é condicional: pureza de categoria entre vizinhos de tercis **diferentes**. Eu rodei: dá 0,64 a 0,74, contra 0,33 do acaso. Esse é o número que defende o seu trabalho, e é ele que deve entrar no texto, junto com a limitação."

### E2-P6. Comparabilidade entre tokenizadores: nota 6
**Classificação "parcial": justa.** O candidato acerta em "comparável em procedimento", no rebaixamento de "independently of dimension", na coluna do vocabulário e ao admitir que não tem justificativa para o Qwen Instruct. Mas ignorou a parte da pergunta sobre o BERT: o que entra na rede é a soma do embedding do token com os de segmento e posição, seguida de normalização, e no GPT-2 soma-se a posição. Também não apresentou a contagem de rejeições por tokenizador isolado, que só promete.

**Réplica.** "O senhor não respondeu à metade da pergunta. A frase 'the lookup table applied before any contextual layer' sugere que essa matriz é o que a rede vê. No BERT não é: a rede vê a soma com posição e segmento, normalizada. Isso precisa estar na Seção 2.1, nem que seja em uma frase."

### E2-P7. Weight tying: nota 6
**Classificação "concedida": justa.** A resposta é honesta e a interpretação está certa (matriz moldada pelo objetivo de previsão, coerente com a anisotropia e a frequência). A nota não é maior porque a verificação é trivial e não foi feita. O bloqueio do proxy explica a sessão, mas não o artigo. A correção proposta (campo `tied_output` lido do `config.json` da revisão fixada) é a certa e deve ser feita, não prometida.

### E2-P8. Tamanho e representatividade da amostra: nota 7
**Classificação "parcial": justa.** A reamostragem de palavras foi feita, e o resultado para t-SNE p30 e UMAP é sólido: o GPT-2 fica acima do BERT nas 10 subamostras, com diferença mínima de 0,032 e 0,027. Há duas omissões:
- O `t5.out` do próprio candidato mostra que na PCA a diferença entre GPT-2 e BERT **não** é robusta (média 0,002, mínima −0,004), e a resposta não menciona isso.
- Dez subamostras de 80% sem reposição não são um bootstrap. Servem como verificação de estabilidade, não como intervalo de confiança.

Há ainda uma tensão a resolver no texto: a ordem GPT-2 acima de BERT resiste à troca de palavras, mas não resiste inteira à centralização da referência (E2-P3).

**Réplica curta.** "Reporte também a PCA, onde a diferença desaparece. E não chame dez subamostras de bootstrap; chame de análise de estabilidade por subamostragem."

### E2-P9. Nota sobre espaços de Hilbert: nota 8
**Classificação "concedida": justa.** O candidato reproduziu o teste de cos², aceitou que a previsão é praticamente nula nestes dados e propôs reduzir a seção e retirar "whose phases allow" até conferir a fonte. É exatamente o que se espera. Não é preciso réplica.

### E2-P10. Famílias flexionais: nota 7
**Classificação "parcial": justa.** A resposta é boa: o candidato testou a pureza sem vizinhos de mesmo prefixo (reproduzi: 0,829, 0,836, 0,817, 0,762) e mostrou que a separação de categorias não é coesão de lema. Ele também declarou com honestidade o que não testou: quanto do M_T depende desses pares. O controle com lematizador fica como recomendação, não como condição.

### E2-P11. Heterogeneidade das palavras funcionais: nota 7
**Classificação "parcial": justa.** O argumento de que a Silhouette de três classes trata a classe como convexa, e que isso reforça o uso da pureza local, é bom e coerente com E2-P1. A frase na Seção 3.3 é suficiente; a camada de cor por etiqueta PTB é desejável, não obrigatória.

### E2-P12. Critério de token único: nota 8
**Classificação "defendida": justa.** A resposta é correta e concisa, e liga o viés do token único à questão da frequência.

---

## Quadro-resumo

| Pergunta | Classificação do candidato | Justa? | Nota |
|---|---|---|---|
| E2-P1 | Concedida | Sim | 8 |
| E2-P2 | Parcial | Sim (um pouco generosa) | 6 |
| E2-P3 | Concedida | Sim na concessão; evidência rotulada de forma errada | 4 |
| E2-P4 | Parcial | Sim | 7 |
| E2-P5 | Parcial | Sim; argumento quantitativo inválido | 5 |
| E2-P6 | Parcial | Sim; metade da pergunta sem resposta | 6 |
| E2-P7 | Concedida | Sim | 6 |
| E2-P8 | Parcial | Sim; omitiu a PCA | 7 |
| E2-P9 | Concedida | Sim | 8 |
| E2-P10 | Parcial | Sim | 7 |
| E2-P11 | Parcial | Sim | 7 |
| E2-P12 | Defendida | Sim | 8 |

Média das respostas: 6,6.

Comentário geral sobre a postura: o candidato foi honesto, rodou quase todas as verificações pedidas e não tentou defender o indefensável. Isso pesa a favor. O problema mais sério desta etapa não é de conteúdo, é de rigor na própria resposta: em E2-P3 um resultado foi apresentado com o rótulo de outro experimento. Isso precisa ser corrigido antes de qualquer número novo entrar no texto.

---

## Parecer final

**Aprovado com ressalvas.**

**Nota final do trabalho: 7,5 (sete e meio).**

**Justificativa.** Do lado da redução de dimensionalidade, o trabalho tem qualidade acima da média de um TCC: co-ranking validado contra implementação independente e permutações sintéticas, protocolo congelado, análise de sensibilidade e uma discussão de reprodutibilidade entre plataformas raramente vista nesse nível. Por isso a nota não fica abaixo de 7. Ela não passa de 8 porque o enquadramento linguístico, que é o que o título do TCC promete, tem três afirmações centrais que não sobreviveram à arguição:
- "as projeções inflam a separação" é, em grande parte, artefato da Silhouette;
- "BERT é o menos fiel, independentemente da dimensão" depende da centralização da referência;
- a partição de referência está confundida com frequência e é um rótulo de domínio.

Nenhum desses pontos invalida o instrumento. Todos exigem reescrita e uma ou duas tabelas novas, e o candidato já mostrou que consegue produzi-las.

### Condições obrigatórias de correção (antes do depósito)

1. **Título e escopo.** Mudar o título do TCC ou incluir na Introdução a definição operacional de "conhecimento lexical distribucional estático", excluindo por escrito o conhecimento factual e relacional (E2-P2).
2. **Separação das categorias.** Reescrever Resumo (l. 69 e 70), Discussão (l. 891 a 897) e a leitura de H2 (l. 929 a 936) com a pureza de k-NN calculada nos dois espaços, com a definição declarada. A Silhouette entre espaços de dimensões diferentes não pode sustentar a conclusão (E2-P1, E2-P11).
3. **Ablação da referência centralizada, rotulada corretamente.** Reportar duas variantes separadas:
   - (a) projeções congeladas avaliadas contra a referência centralizada;
   - (b) pipeline inteiro sobre o espaço centralizado.

   Reescrever as frases sobre o BERT e sobre a dimensão de acordo com o que valer nas duas. Não afirmar a estabilidade do sinal de B_NX em p = 5 no BERT. Substituir ou complementar r4 e r5 por referências sobre a matriz de entrada, verificadas (E2-P3, E2-P6).
4. **Partição e frequência.**
   - Renomear a partição como classe gramatical majoritária no WSJ.
   - Incluir a análise com `category_share ≥ 0,9`.
   - Incluir a tabela cruzada tercil × categoria e a pureza de categoria entre vizinhos de tercis diferentes.
   - Acrescentar a limitação "frequência não pareada entre categorias" (E2-P4, E2-P5).
5. **Natureza da matriz.**
   - Registrar, por modelo, o weight tying verificado no `config.json` da revisão fixada.
   - Uma frase sobre a representação de entrada do BERT (soma com posição e segmento, seguida de normalização) e do GPT-2 (soma com posição).
   - Trocar "directly comparable" por uma formulação de comparabilidade de procedimento.
   - Corrigir a coluna "Vocabulary" da Tabela `tab:model-checkpoints` (E2-P6, E2-P7).
6. **Seção de Hilbert.** Reduzir a um parágrafo de trabalhos futuros, ou mover para um apêndice, com a verificação de cos². Retirar "whose phases allow" se não for confirmado no texto de Wang et al. (E2-P9).
7. **Estabilidade por subamostragem de palavras.** Reportar para todos os algoritmos, inclusive a PCA, onde a diferença entre GPT-2 e BERT não se mantém, e com o nome correto (não "bootstrap") (E2-P8).

### Recomendações (desejáveis, não condicionantes)

- Repetir com `Qwen/Qwen2.5-0.5B` base.
- Usar uma fonte externa de frequência em vez do PTB.
- Fazer o controle por lema com lematizador para pureza, M_T e Q_NX.
- Criar a camada de cor por etiqueta PTB no visualizador.
- Contar as rejeições de cada tokenizador isoladamente.
