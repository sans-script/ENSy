# Examinador 3: avaliação das respostas do candidato (E3-P1 a E3-P12)

Material: `/home/claude/review/banca/respostas_candidato.md` (seção "Examinador 3" e tabela-resumo). Repositório em `c5b40dc` (branch `dev`), dois commits depois do lido na arguição; nada foi alterado.

## Conferências que fiz antes de dar as notas

1. **Afirmação nova do candidato em E3-P3** (os layouts do workflow de figuras, gerados com o código atual e threads fixas, reproduzem as 20 configurações canônicas). Recalculei M_T(10) e B_NX(10) a partir de `layouts-f49da0f/layouts_*.npz` com `ensy.coranking.evaluate` sobre os embeddings L2-normalizados e comparei com `results/main_c2416895b599.json`: **diferença máxima 0 nas 20 configurações**. A afirmação procede. O script `t0.py` do candidato existe em `/tmp/cand/`, mas a saída `t0.out` não está lá; a conferência acima é minha.
2. **Número corrigido pelo candidato em E3-P4.** Na minha pergunta usei 0,0365, que é o máximo sobre K. O candidato usou K = 10: o UMAP do Qwen em AVX-512 dá B_NX(10) = 0,0087, fora da faixa das cinco sementes [0,0196; 0,0315]. Conferi nos dois JSON. O número dele é o mais adequado (K = 10 é o valor de referência do artigo). Em K = 5 o valor AVX-512 também fica fora da faixa (0,0005 contra [0,0123; 0,037]).
3. **Gemma 2 na workstation.** `docs/AUDIT.md` l. 214 a 219 registra agora as cinco configurações do Gemma reproduzidas (máx. 8,4·10⁻⁸) e o defeito corrigido na leitura do token. Isso fecha a lacuna "Gemma 2 was not repeated" do artigo, que o texto ainda não reflete.

## Avaliação por pergunta

Escala: 10 = resposta que eu aceitaria sem réplica; 5 = reconhece o problema, mas não traz nada além do que eu já disse; abaixo de 5 = evasiva ou incorreta.

| Pergunta | Classificação do candidato | Justa? | Nota |
|---|---|---|---|
| E3-P1 Novidade frente ao estado da arte | Concedida | Sim | 7 |
| E3-P2 Avaliação da ferramenta; 3D | Concedida | Sim | 6 |
| E3-P3 "Reproduzível" | Parcial | Sim | 8 |
| E3-P4 H1 e H2 contra a variância | Parcial | Sim | 8 |
| E3-P5 UMAP em AVX-512; threads | Concedida | Sim | 5 |
| E3-P6 Validação independente | Parcial | Sim | 8 |
| E3-P7 Testes do frontend | Concedida | Sim | 6 |
| E3-P8 "Renderização fiel"; 2D | Parcial | Sim, com ressalva | 7 |
| E3-P9 Desempenho e escala | Concedida | Sim | 5 |
| E3-P10 Gamepad | Concedida | Sim | 7 |
| E3-P11 Cores do probing | Concedida | Sim | 7 |
| E3-P12 Escopo, versão, nome | Parcial | Sim | 7 |

Média das notas: 6,75.

### E3-P1 (nota 7, concedida: justa)
Boa resposta: reconhece Martins et al. (2014) e estreita a novidade a quatro pontos concretos e verificáveis. O que falta é sustentar o primeiro deles. "A decomposição exata B_NX,i usada como camada visual" é apresentada como inédita sem nenhuma busca declarada.

**Réplica.** "O senhor diz que a decomposição por ponto do B_NX é sua contribuição. Procurou se ela já existe? Medidas de qualidade por ponto derivadas do co-ranking são uma ideia natural. Se não fez a busca, a frase correta é 'não encontramos nas fontes consultadas', com as fontes listadas, e não 'é nova'."

### E3-P2 (nota 6, concedida: justa)
A resposta é honesta e usa bem o modelo aninhado. Mas "se houver tempo, faço uma avaliação pequena" não é compromisso: a contribuição 3 e o título continuam prometendo um instrumento interativo.

**Réplica.** "Escolha agora. Ou o título e a contribuição 3 deixam de vender a interatividade como resultado, ou o estudo é feito antes do depósito. As duas coisas ao mesmo tempo, não. E o 'se houver tempo' sai da versão final."

### E3-P3 (nota 8, parcial: justa)
Esta é a melhor resposta do bloco. Traz evidência nova e correta (conferida acima: 20 de 20, diferença zero), separa o que afirma (repetibilidade e reprodutibilidade com os mesmos artefatos) do que não afirma (replicabilidade) e aceita todos os itens factuais. Não dou mais porque a evidência decisiva está num artefato de CI com retenção de 90 dias, fora do repositório.

**Réplica.** "A prova de que os números publicados são os do pipeline atual está num artefato que expira. Os JSON regerados no commit atual, com `projection_threads` e `kernel_env`, são condição, não sugestão. E o artigo ainda diz que o Gemma não foi repetido, o que o seu próprio AUDIT já desmente."

### E3-P4 (nota 8, parcial: justa)
A resposta é precisa, separa o que resiste do que não resiste e corrige um número meu com o K certo. Dois reparos. Primeiro, "no BERT, por pouco mais de um desvio" não é robustez com n = 5 sementes. Segundo, a resposta não trata o ponto de plataforma em H1: na execução SkylakeX, a ordem da correlação de densidade no Gemma se inverte e o r_dens do GPT-2 t-SNE p5 vai de 0,28 para 0,52.

**Réplica.** "Com cinco sementes, um desvio padrão não separa nada. Use a amplitude ou um intervalo, e escreva 'indeterminado' quando as faixas se sobrepõem. E diga no texto que as medidas de densidade e de DB são muito mais sensíveis à plataforma do que as de co-ranking; isso é um resultado, não um detalhe."

### E3-P5 (nota 5, concedida: justa)
A resposta repete a estratégia que eu propus, sem nenhum passo executado. O candidato tinha à mão uma máquina com AVX-512 (declara isso no cabeçalho), os layouts canônicos de UMAP e os embeddings. Comparar o grafo k-NN do PyNNDescent entre esta máquina e o layout canônico era viável na própria preparação. A parte sobre as threads está correta, mas também veio da pergunta.

**Réplica.** "O senhor tinha uma máquina com AVX-512 e os dados canônicos nesta mesma sessão. Uma hora de bissecção teria dito se o problema está no grafo ou no SGD. Por que não fez? Enquanto não fizer, a UMAP tem de ser tratada como reprodutível só em distribuição, e o valor principal é média e amplitude, não a semente 42."

### E3-P6 (nota 8, parcial: justa)
A resposta aceita a correção de redação e traz um dado novo (zero empates de distância nos 20 layouts), que encerra a parte de empates para os resultados do artigo. O que falta é o teste versionado contra código de terceiros, que não foi escrito.

**Réplica.** Nenhuma necessária. A condição é a redação, mais um teste versionado contra o pacote R `coRanking` ou contra um laço par a par independente.

### E3-P7 (nota 6, concedida: justa)
Diagnóstico completo e plano adequado, mas nada executado: nem um teste Vitest para `probeSets`, que caberia em minutos.

**Réplica.** "A lógica que decide qual palavra aparece em vermelho na sua Fig. 3 nunca foi testada. Esse é o tipo de função que se testa antes de imprimir a figura, não depois."

### E3-P8 (nota 7, parcial: justa, com ressalva)
Os números 2D (M_T cai nas 20 configurações; o sinal do B_NX da t-SNE p30 se mantém) são bom trabalho. A ressalva vem da resposta ligada (E1-P8): "a fidelidade medida em 3D é um limite superior para o 2D" generaliza uma observação em 20 casos como se fosse propriedade. Não é um teorema. Uma t-SNE 2D otimizada separadamente pode, em princípio, preservar vizinhanças melhor que uma 3D de outra execução.

**Réplica.** "Escreva 'em todas as 20 configurações medidas, a trustworthiness 2D foi menor', e não 'limite superior'."

### E3-P9 (nota 5, concedida: justa)
A concessão está correta e nada foi medido. Reconheço que a GPU não era acessível nesta sessão; mesmo assim, a saída mínima (retirar do artigo o que não está medido) poderia ter sido assumida já na resposta.

**Réplica.** "Se o FPS com GPU não for medido até a defesa, a legenda da Fig. 1 deixa de mencionar 'live profiling' como recurso, e os '0,25 s por projeção' saem ou ganham benchmark. Não se publica número de desempenho sem medição."

### E3-P10 (nota 7, concedida: justa)
Resposta correta e honesta: o gamepad é recurso de apresentação e sai do artigo, ou fica marcado como não verificado.

### E3-P11 (nota 7, concedida: justa)
A correção proposta está certa (par de Okabe e Ito mais codificação redundante). Correção barata, não bloqueante.

### E3-P12 (nota 7, parcial: justa)
Justifica cada exclusão por método e aceita mover a nota teórica e o gamepad. Coerente.

## Observação sobre as classificações

As classificações do candidato são justas nas doze perguntas: ele não inflou nenhuma para "defendida". Se houver viés, é no sentido conservador (E3-P3 e E3-P6 poderiam ser lidas como quase defendidas, dada a evidência nova). O padrão do bloco é claro: o candidato diagnostica muito bem e executa pouco. Onde havia algo verificável com os recursos da sessão (E3-P3, E3-P4, E3-P6, E3-P8), ele verificou e as notas sobem. Onde exigia construir algo (bissecção, testes de frontend, benchmark), ficou na promessa.

## Parecer final

**Aprovado com ressalvas.**

**Nota final do trabalho (perspectiva do Examinador 3): 7,5.**

**Justificativa.** O núcleo científico é sólido. O co-ranking está correto (recalculado de forma independente na arguição) e os números publicados são os que o pipeline atual produz numa CPU sem AVX-512 (conferido nesta etapa, 20 de 20). A investigação de reprodutibilidade está acima do que se espera de um TCC. A postura na defesa foi exemplar em honestidade: nenhuma concessão disfarçada e duas correções de número a favor da precisão. O que impede nota mais alta: (i) a contribuição "instrumento interativo" não tem nenhuma avaliação e não se posiciona frente ao estado da arte; (ii) o texto afirma sobre reprodutibilidade, parâmetros e validação mais do que os artefatos sustentam; (iii) partes de H1 e H2 dependem de diferenças menores que a variância medida pelo próprio autor. Os três problemas se resolvem com redação e com execuções que o pipeline já sabe fazer, por isso são ressalvas e não reprovação.

### Condições obrigatórias de correção (antes do depósito)

1. **Resultados canônicos regerados no commit atual**, num runner sem AVX-512, com `projection_threads` e `kernel_env` no `environment`, e rodapés das tabelas atualizados. Atualizar as Limitações com a reprodução do Gemma na workstation.
2. **Afirmações de reprodutibilidade consistentes com os dados.** Trocar "bit for bit" e "exactly" pela precisão real (t-SNE e UMAP idênticos sem AVX-512; Isomap a cerca de 2·10⁻⁶) e corrigir a l. 996. Escrever por extenso todos os parâmetros efetivos da UMAP e do Isomap em `PARAMS` e na Tabela III. Corrigir "comparable to the seed-to-seed spread" com os números (B_NX(10) da UMAP do Qwen em AVX-512 fora da faixa das cinco sementes).
3. **CI que reprova.** `--strict` no passo de comparação para PCA, PCA-NC e Isomap, e para t-SNE e UMAP em runner sem AVX-512; `test_quality.py`, `test_projector.py` e `test_projection_threads.py` na suíte. Sem isso, a frase "a continuous-integration run that [...] reproduces the results" não pode ficar no artigo.
4. **H1 e H2 reescritas com média e amplitude das cinco sementes**, marcando como indeterminadas as comparações cujas faixas se sobrepõem. DB, SNS e r_dens acrescentados à tabela de sensibilidade, com uma frase sobre a sensibilidade dessas medidas à plataforma.
5. **Contribuição 3 e título coerentes com a ausência de avaliação.** Subseção "Related tools" (Martins et al. 2014, ZADU, TF Projector, r3) com a novidade delimitada; "a interface não foi avaliada com usuários" nas Limitações; justificativa do 3D citando Sedlmair et al. (2013) como limitação.
6. **"Validated against an independent library" restrito a M_T e M_C** no resumo, na contribuição 1 e na Conclusão.
7. **Seção "Faithful rendering" renomeada**, dizendo que a fidelidade é do posicionamento 3D e não da imagem, mais a tabela suplementar 2D sem a expressão "limite superior".
8. **Nenhum número de desempenho sem medição.** Ou FPS com GPU (mediana e percentil 5, hardware e navegador), ou retirar "live profiling" como recurso e os "0,25 s"; declarar o limite de 3.000 pontos e o custo O(N²).
9. **Apêndice do gamepad** movido para o README ou marcado "não verificado em hardware", sem a afirmação sobre o comportamento do Chromium.

### Recomendadas (não bloqueiam a aprovação)

Bissecção da UMAP por etapas; testes Vitest para `probeSets` e `heatStep` e teste de contrato da API contra os JSON; cobertura no pytest; teste versionado do co-ranking contra pacote externo; par de cores do probing seguro para daltônicos; nota teórica de Hilbert para apêndice; versão e nome alinhados (`package.json`, testes); estudo de usabilidade pequeno (5 a 8 participantes, tarefas definidas, SUS), se o título mantiver "interactive instrument".
