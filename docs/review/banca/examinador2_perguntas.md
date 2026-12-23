# Banca simulada: Examinador 2 (PLN, linguística computacional, geometria de embeddings)

Documento avaliado: `/home/claude/ensy/docs/DOCS.tex` (versão 2.2.0), dados `data/dataset.json` (hash c2416895b599), código `ensy/dataset.py`, `ensy/models.py`, resultados `results/*.json`, figuras em `docs/figures/`.

## Parecer

O instrumento é cuidadoso do lado da redução de dimensionalidade (co-ranking validado, protocolo congelado, reprodutibilidade documentada com honestidade rara em TCC). A fragilidade está do lado linguístico, que é exatamente o que dá sentido ao título "Representação Geométrica do Conhecimento". Três pontos me preocupam: (1) a conclusão de que "as projeções inflam a separação das categorias" se apoia na comparação de Silhouettes entre 768 a 2304 dimensões e 3 dimensões, e uma medida local (pureza dos 10 vizinhos) que eu calculei mostra que as categorias já estão bem separadas localmente no espaço original; (2) a partição de referência é um rótulo de tipo por maioria no corpus WSJ, confundida com frequência e com morfologia flexional, e o espaço de referência não é centralizado, apesar da anisotropia forte de BERT e GPT-2; (3) nada do que é medido é "conhecimento": é a geometria da tabela de lookup (que, em pelo menos um dos modelos, é também a matriz de saída por weight tying). O trabalho é defensável como estudo de fidelidade de projeções; não é defensável, como está, como estudo sobre conhecimento ou sobre categorias linguísticas. Recomendo aprovação condicionada a ajustes de enquadramento e a duas ou três análises de controle baratas, descritas abaixo.

## Verificações que rodei (declaradas, conforme regras)

Todas com `/home/claude/venv/bin/python -I`, sobre `/mnt/user-data/uploads/embeddings/*.npy` (438 linhas na ordem de `data/dataset.json`), normalizadas em L2 como em `ensy/models.py` (`l2_normalise`). Scripts temporários em `/tmp/ex2/` (fora do repositório; nada em `/home/claude/ensy` foi alterado).

| Modelo | cos médio entre pares | sobreposição dos 10-NN, cru vs centralizado | pureza 10-NN no espaço original (acaso 0,333) | pureza 10-NN em 3D: PCA / t-SNE p5 / t-SNE p30 / UMAP | Silhouette original (cos) | Spearman(norma bruta, log freq.) | pureza 10-NN por tercis de frequência |
|---|---|---|---|---|---|---|---|
| Qwen 2.5 | 0,044 | 0,923 | 0,830 | 0,800 / 0,805 / 0,808 / 0,868 | 0,031 | +0,001 | 0,510 |
| Gemma 2 | 0,069 | 0,779 | 0,822 | 0,832 / 0,815 / 0,831 / 0,853 | 0,044 | +0,299 | 0,525 |
| GPT-2 | 0,263 | 0,854 | 0,836 | 0,817 / 0,841 / 0,836 / 0,861 | 0,048 | −0,370 | 0,525 |
| BERT | 0,229 | 0,711 | 0,768 | 0,810 / 0,812 / 0,783 / 0,848 | 0,025 | −0,401 | 0,529 |

Observações: as projeções foram geradas com `ensy.projection.project` (parâmetros congelados). As Silhouettes 3D de PCA e t-SNE batem com a Tabela `tab:main`; as de UMAP diferem um pouco (máquina com AVX-512, limitação já documentada), o que não altera a conclusão. Projeção aleatória gaussiana para 3D dá Silhouette média entre −0,018 e −0,011 (20 sorteios), ou seja, não é qualquer redução para 3D que "infla" a Silhouette. Ranqueando por cos² em vez de cos, os 10-NN são idênticos em BERT e GPT-2 (sobreposição 1,000), 0,995 em Qwen e 0,973 em Gemma 2 (pares com cosseno negativo: 0,1%, 0,0%, 17,7% e 14,7%).

Frequência no PTB por categoria (log da frequência, média e desvio): substantivos 3,71 (0,49), verbos 3,04 (0,55), palavras funcionais 3,83 (1,85). Das 146 palavras funcionais, 33 têm frequência abaixo de 12 (o mínimo dos verbos) e 16 abaixo de 5, incluindo 9 com frequência 1 (`aboard`, `herself`, `notwithstanding`, `till`, `versus`, `whenever`, `whereas`, `whereby`, `whichever`).

---

## Perguntas (da mais difícil para a mais fácil)

### P1. A "inflação da separação" é das projeções ou da Silhouette? (tipo a, prioridade alta)

**Pergunta como seria dita.** "O senhor afirma que no espaço original as categorias estão 'barely separated', com Silhouette de 0,025 a 0,048, e que toda projeção infla essa separação. Mas a Silhouette em 896 ou 2304 dimensões com cosseno e a Silhouette em 3 dimensões euclidianas não estão na mesma escala: em alta dimensão as distâncias se concentram e a Silhouette tende a zero mesmo com estrutura local nítida. Eu calculei a fração dos 10 vizinhos mais próximos que são da mesma categoria: no espaço original ela é de 0,77 a 0,84, contra 0,33 do acaso, e nas projeções fica entre 0,78 e 0,87. PCA até reduz essa pureza em Qwen e GPT-2. Onde está a inflação?"

**Trecho que motiva.** Seção Discussion, parágrafo "Projections inflate category separation" (DOCS.tex, linhas 891 a 897): "In the original spaces the reference categories are barely separated (Silhouette 0.025--0.048), while every projection raises the score..."; também H2 (linhas 929 a 936): "the separation H2 refers to is largely produced by the projection"; Tabela `tab:highdim`; e o Resumo, linhas 69 e 70 ("every projection inflates the separation of the linguistic categories relative to the original space").

**Boa resposta.** Reconhecer que Silhouette e DB não são comparáveis entre dimensionalidades e métricas diferentes; distinguir separação global de agrupamentos convexos (Silhouette, DB) de separação local (pureza dos k vizinhos, ou acurácia de k-NN), que é a noção coerente com o resto do trabalho, que é todo baseado em vizinhanças. Reformular: "as categorias já são localmente separadas no espaço original; as projeções transformam essa separação local em agrupamentos compactos visíveis (Silhouette alta), e UMAP aumenta ligeiramente a pureza local". Propor incluir a pureza de k-NN na Tabela `tab:highdim` e nas tabelas principais, calculada nos dois espaços com o mesmo K. O resultado inverso que encontrei (PCA reduz pureza em 2 modelos) deveria entrar.

**Fonte.** Não há referência externa necessária; a objeção é empírica e reproduzível com os embeddings do próprio trabalho (verificação acima). A referência de Silhouette já citada (Rousseeuw 1987, [r14]) define o índice sobre distâncias médias, o que torna a escala dependente da métrica; não reabri esse artigo, portanto "não verificado" quanto a qualquer afirmação textual dele.

---

### P2. Onde está o "conhecimento" na matriz de input embeddings? (tipo b, prioridade alta)

**Pergunta como seria dita.** "O TCC se chama 'Representação Geométrica do Conhecimento', mas o artigo não usa a palavra 'knowledge' uma única vez fora da bibliografia. O que é medido é a geometria de uma tabela de lookup de 438 linhas, antes de qualquer camada. A literatura que procura conhecimento em modelos de linguagem consulta o modelo inteiro, por exemplo com consultas de preenchimento (Petroni et al.), ou localiza padrões nas camadas feed-forward (Geva et al.). Em que sentido a matriz de entrada representa conhecimento, e não apenas similaridade distribucional de superfície?"

**Trecho que motiva.** Título do artigo (DOCS.tex, linhas 40 e 41: "ENSy: An Interactive Instrument for Measuring How Dimensionality Reduction Distorts the Input-Embedding Geometry...") versus a linha de pesquisa declarada no README.md, linha 6 ("Representação Geométrica do Conhecimento"); Seção 2.1, linhas 149 a 153 ("ENSy studies exclusively the static input-embedding matrix... the lookup table applied before any contextual layer"); Introdução, linhas 101 a 106 ("ENSy... is not the object of study of the thesis but the instrument that produces its evidence").

**Boa resposta.** Ser honesto: o artigo mede fidelidade de projeção, e o objeto empírico é a similaridade lexical estática. Ou o título do TCC é ajustado (por exemplo, "Geometria dos embeddings de entrada e as distorções da redução de dimensionalidade"), ou "conhecimento" precisa de definição operacional estreita (conhecimento lexical distribucional: quais palavras o modelo trata como intercambiáveis na entrada), com a ressalva explícita de que conhecimento factual e relacional não está no escopo. Citar por que se escolheu a camada de entrada (comparabilidade, ausência de escolhas de contexto e pooling) e admitir que é a camada onde menos "conhecimento" no sentido usual é esperado.

**Fontes.** Petroni et al., "Language Models as Knowledge Bases?", https://arxiv.org/abs/1909.01066 (o resumo descreve a sondagem de conhecimento relacional por consultas cloze em modelos pré-treinados). Geva et al., "Transformer Feed-Forward Layers Are Key-Value Memories", https://arxiv.org/abs/2012.14913 (o resumo diz que as camadas feed-forward funcionam como memórias chave-valor ligadas a padrões textuais do treino; não diz literalmente "conhecimento factual", então não atribuo isso a eles).

---

### P3. Anisotropia: por que o espaço de referência não é centralizado? (tipo b, prioridade alta)

**Pergunta como seria dita.** "O senhor escreve que a normalização L2 não remove a anisotropia, e cita Ethayarajh. Correto, mas então por que as vizinhanças de referência são calculadas com cosseno sobre vetores não centralizados? Em BERT o cosseno médio entre pares é 0,23 e em GPT-2 0,26. Quando eu subtraio o vetor médio antes de normalizar, 29% dos 10 vizinhos de cada palavra mudam em BERT e 22% em Gemma 2. A ablação que o senhor fez centraliza só a PCA, não o espaço de referência. O resultado 'BERT é o menos fiel' sobrevive à centralização? E Ethayarajh mede representações contextuais por camada, não a matriz de entrada: a citação sustenta o que o senhor afirma?"

**Trecho que motiva.** Seção 2.1, linhas 168 a 173 ("Normalisation does not remove the anisotropy of embedding spaces [r4], [r5]; it only makes cosine and Euclidean neighbourhoods coincide"); Tabela `tab:ablation` (só PCA vs PCA-NC); Discussão, linhas 906 a 913 ("Faithfulness differs between models, independently of dimension").

**Boa resposta.** Distinguir as duas centralizações: a da PCA (já tratada) e a do espaço original (não tratada). Justificar a escolha sem centralização como "a geometria que o modelo efetivamente usa" (o produto interno com a matriz é o que entra na rede), mas reconhecer que análises de similaridade lexical costumam remover o vetor médio e direções dominantes (Mu et al.; Timkey e van Schijndel). Propor uma segunda ablação: repetir a matriz principal com referência centralizada (ou padronizada por dimensão) e verificar se a ordenação entre modelos e o sinal de B_NX se mantêm. Corrigir a citação: Ethayarajh trata de camadas contextuais; para a matriz de entrada, citar trabalho sobre a matriz de embeddings (Gao et al. sobre degeneração com weight tying; Biś et al. sobre deriva para componentes comuns).

**Fontes.** Ethayarajh, https://arxiv.org/abs/1909.00512 (o resumo diz que "the contextualized representations of all words are not isotropic in any layer of the contextualizing model": é sobre camadas contextuais). Mu, Bhat e Viswanath, "All-but-the-Top", https://arxiv.org/abs/1702.01417 (remover o vetor médio e poucas direções dominantes melhora tarefas lexicais). Timkey e van Schijndel, "All Bark and No Bite", https://arxiv.org/abs/2109.04404 (1 a 3 "rogue dimensions" dominam cosseno e distância euclidiana; padronização corrige). Biś, Podkorytov e Liu, NAACL 2021, https://aclanthology.org/2021.naacl-main.403 (embeddings derivam e compartilham componentes comuns; isotropia recuperável por transformação simples). Gao et al., https://arxiv.org/abs/1907.12009 (degeneração em "narrow cone" com weight tying).

---

### P4. A partição de referência: rótulo de tipo por maioria num corpus financeiro (tipo b, prioridade alta)

**Pergunta como seria dita.** "Sua partição é o rótulo majoritário de cada forma no WSJ. Isso produz 'trading' como substantivo (89% das ocorrências), e os vizinhos de 'trading' nos quatro modelos são 'traded', 'trade', 'traders'. 'fall' e 'increase' são substantivos e os vizinhos são 'fell', 'rise', 'increased'. 'today' e 'yesterday' são substantivos e ficam perto de 'this', 'these', 'ago'. 'according', 'including', 'following', 'based' são verbos, mas funcionam como preposições, e os vizinhos de 'according' são 'as', 'by', 'despite'. 'vice', 'chief', 'executive' são substantivos porque vêm de 'vice president', 'chief executive officer'. E 'rose' é verbo com 100% de certeza só porque no WSJ ações sobem: o vetor estático de ' rose' também carrega a flor e a cor. Quantos dos 'erros' de separação são erros do rótulo, e não da geometria?"

**Trecho que motiva.** Seção 3.3, linhas 403 a 414 ("Tags map to a reference linguistic partition... Each form receives its majority category over all its occurrences"); `ensy/dataset.py`, função `disambiguate` (linhas 99 a 115) e o mapeamento `TAG_TO_CATEGORY` (linhas 25 a 34); `data/dataset.json`, campo `category_share` (25 itens abaixo de 0,75, por exemplo `plans` 0,53, `use` 0,54, `offering` 0,58, `ago` 0,58, `up` 0,68).

**Boa resposta.** Admitir que a partição é "classe gramatical majoritária no WSJ de 1989", não classe lexical do inglês, e chamar isso assim no texto. Mostrar que o trabalho a usa só como camada de cor e referência, não como verdade. Propor análise de sensibilidade: repetir Silhouette, DB e pureza só com itens de `category_share` ≥ 0,9 e verificar se as conclusões (H2) se mantêm; marcar no visualizador os itens ambíguos. Discutir polissemia de tipo: um vetor estático é uma superposição de sentidos (Arora et al.), então nenhuma partição de tipo é limpa para formas como 'rose', 'right', 'like'. A amostra também não contém palavras do campo semântico de "flor", então o sentido alternativo de 'rose' nem pode aparecer nas vizinhanças.

**Fontes.** Arora et al., "Linear Algebraic Structure of Word Senses", https://arxiv.org/abs/1601.03764 (sentidos "reside in linear superposition within the word embedding"). Marcus et al. 1993 ([r20]) para o conjunto de etiquetas do PTB: não reabri, "não verificado" quanto a citações textuais. Vizinhanças citadas acima: computadas por mim com os embeddings do trabalho.

---

### P5. Frequência é um confundidor da partição (tipo b, prioridade alta)

**Pergunta como seria dita.** "O balanceamento corta substantivos e verbos nos 146 mais frequentes, mas fica com todas as 146 palavras funcionais disponíveis, incluindo 'notwithstanding', 'whereby', 'whichever' com frequência 1 no PTB. Verbos têm log-frequência média 3,04, substantivos 3,71, e as funcionais têm desvio quase quatro vezes maior. Sabemos que embeddings codificam frequência (FRAGE). Nos seus dados, a norma bruta correlaciona com a log-frequência (Spearman −0,40 em BERT, −0,37 em GPT-2, +0,30 em Gemma 2) e, se eu trocar as categorias por tercis de frequência, 52% dos 10 vizinhos caem no mesmo tercil, contra 33% do acaso. Como o senhor separa 'categoria' de 'frequência'? E por que uma amostra de 100 mil tokens do WSJ é um bom indicador da frequência no pré-treino de modelos treinados em trilhões de tokens?"

**Trecho que motiva.** Seção 3.3, linhas 415 e 416 ("each category is cut to the size of the smallest one, keeping its most frequent forms"); `ensy/dataset.py`, função `balance` (linhas 136 a 149); Limitações, linhas 1032 a 1034 ("Restricting to single-token words favours frequent, short words, whose embeddings are typically better trained": a limitação é declarada, mas o confundimento entre categorias não).

**Boa resposta.** Reconhecer que o desenho não controla frequência entre categorias e que a normalização L2 descarta a norma, que é onde parte da frequência se codifica, mas não a direção (a projeção na direção média também correlaciona com frequência). Propor: (i) estimar frequência com uma fonte externa ampla, não com o PTB; (ii) parear itens por faixa de frequência entre categorias, ou reportar Silhouette e pureza dentro de faixas; (iii) reportar a pureza por tercis de frequência como linha de base para a pureza por categoria (0,77 a 0,84 vs 0,51 a 0,53 sugere que categoria explica mais que frequência, o que seria um bom argumento a favor do trabalho, se for mostrado).

**Fontes.** Gong et al., "FRAGE: Frequency-Agnostic Word Representation", https://arxiv.org/abs/1809.06858 ("the embeddings of high-frequency and low-frequency words lie in different subregions of the embedding space"). Gao et al., https://arxiv.org/abs/1907.12009 (degeneração da matriz com weight tying; o resumo não menciona frequência, então só uso para anisotropia).

---

### P6. Comparabilidade entre modelos: é "a mesma palavra" em quatro tokenizadores? (tipo b, prioridade média)

**Pergunta como seria dita.** "O senhor diz que a matriz de entrada é 'directly comparable across decoder-only and encoder-only architectures'. Mas em Qwen, GPT-2 e Gemma o item é ' word' com espaço, sensível a maiúsculas; em BERT é 'word' minúsculo e sem distinção de início de palavra. Em BERT o que a primeira camada recebe é a soma do embedding do token com o de segmento e o de posição, seguida de normalização; no GPT-2 soma-se a posição. Qwen é a versão Instruct, Gemma é base. E o filtro de token único remove 932 formas no Qwen contra 61 no GPT-2. Que propriedade da 'geometria do modelo' sobrevive a essas diferenças? E com apenas dois modelos de 768 dimensões, a frase 'independently of dimension' é uma generalização com n = 2."

**Trecho que motiva.** Seção 2.1, linhas 150 a 153; Seção 3.2, linhas 380 a 387; Tabela `tab:model-checkpoints` (Qwen com "Vocabulary 151,665", enquanto o `config.json` declara `vocab_size` 151936: a tabela deveria dizer se a coluna é o tamanho do tokenizador ou o número de linhas da matriz); Tabela `tab:dataset`, linha "Dropped as multi-token"; Discussão, linhas 906 a 913.

**Boa resposta.** Reconhecer que a comparabilidade é de procedimento (mesmo conjunto de palavras, mesma métrica baseada em postos), não de objeto. Explicar que o co-ranking é invariante a escala e a dimensão apenas no sentido de usar postos, mas que dimensão intrínseca, hubness e anisotropia diferem. Explicar que os 932 descartes atribuídos ao Qwen decorrem da ordem de atribuição (Qwen é verificado primeiro) e mostrar quantas formas cada tokenizador rejeitaria isoladamente. Trocar "independently of dimension" por "not explained by dimension alone in this sample of four models". Justificar ou trocar Qwen Instruct por base, por consistência com os demais.

**Fontes.** Devlin et al., BERT, https://aclanthology.org/N19-1423.pdf (Seção 3, "Input/Output Representations", Figura 2: a representação de entrada é a soma dos embeddings de token, segmento e posição; consultado, paráfrase). Configuração do Qwen: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json (`vocab_size` 151936, `hidden_size` 896). Configuração do GPT-2: https://huggingface.co/openai-community/gpt2/blob/main/config.json (`vocab_size` 50257, `n_embd` 768). Gemma 2: o `config.json` não pôde ser aberto (repositório restrito), "não verificado".

---

### P7. Input ou output? O efeito do weight tying (tipo b, prioridade média)

**Pergunta como seria dita.** "No Qwen 2.5 0.5B, `tie_word_embeddings` é verdadeiro: a sua 'matriz de entrada' é também a matriz que projeta o estado final sobre o vocabulário. Press e Wolf mostraram que a matriz compartilhada evolui no treino mais como a de saída do que como a de entrada. Então a geometria que o senhor mede é a de 'como a palavra entra' ou a de 'quando a palavra é prevista'? Isso muda a interpretação, por exemplo, da proximidade entre 'today' e 'this'."

**Trecho que motiva.** Seção 2.1, linhas 149 e 150 ("the lookup table applied before any contextual layer"); `ensy/models.py`, `MODELS` (linhas 37 a 55), que lê `embed_tokens.weight`, `wte.weight`, `embeddings.word_embeddings.weight` sem registrar se a matriz é compartilhada.

**Boa resposta.** Verificar e registrar, por modelo, se há weight tying (Qwen: sim, verificado no `config.json`; GPT-2, Gemma 2 e BERT: confirmar nos códigos de modelagem e citar). Discutir que, com tying, a matriz é moldada principalmente pelo objetivo de previsão, o que explica a ligação com frequência e anisotropia (Gao et al.). Isso não invalida o estudo, mas deve constar na Seção 2.1 e nas Limitações.

**Fontes.** Press e Wolf, https://arxiv.org/abs/1608.05859 (a matriz compartilhada "changes during training more like the output embedding than the input embedding of an untied model", segundo o resumo). Config do Qwen: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json (`tie_word_embeddings: true`). GPT-2: o `config.json` não traz a chave `tie_word_embeddings`; o comportamento padrão da biblioteca não foi verificado por mim.

---

### P8. Tamanho e representatividade da amostra (tipo b, prioridade média)

**Pergunta como seria dita.** "São 438 tipos de um único domínio (notícias financeiras de 1989), só inglês, e a categoria funcional praticamente esgota a classe fechada disponível. Todas as diferenças entre modelos são de uma amostra só, sem reamostragem de itens: o senhor varia sementes, mas nunca palavras. A diferença de trustworthiness entre UMAP no GPT-2 (0,917) e no BERT (0,895) é estável se eu trocar 50 palavras? E as vizinhanças de K = 10 numa amostra de 438 são vizinhanças da amostra, não do vocabulário: o vizinho de 'rose' no vocabulário completo do Qwen provavelmente não está entre os 438."

**Trecho que motiva.** Limitações, linhas 988 a 993 ("the results describe these 438 frequent English word types... no hypothesis tests are performed"); Tabela `tab:sensitivity` (varia sementes, não itens); Seção 3.6, linhas 480 a 483 (K = 10 justificado pelo analista humano de Venna e Kaski).

**Boa resposta.** Dizer que o escopo é descritivo e declarado, e propor bootstrap sobre palavras (reamostrar os 438 itens, ou subamostras balanceadas) para intervalos das diferenças entre modelos e algoritmos. Explicar explicitamente que as vizinhanças são relativas à amostra, que mudar a amostra muda o que "vizinho" significa, e que isso é uma escolha (comparabilidade) com um custo (as vizinhanças não são as do modelo). Mencionar a extensão natural com uma segunda amostra de outro domínio.

**Fontes.** Objeção metodológica sem referência externa obrigatória. Venna e Kaski 2006 ([r23]) não foi reaberto por mim: "não verificado" quanto à página citada.

---

### P9. A nota sobre espaços de Hilbert complexos: o que ela acrescenta? (tipo c e d, prioridade média)

**Pergunta como seria dita.** "A seção sobre espaços de Hilbert complexos não tem nenhuma medição e não se liga às hipóteses. A única consequência que o senhor tira para a geometria estudada é que, com fidelidade |⟨u, v⟩|² = cos²θ, um vetor e o seu oposto viram o mesmo estado e 'as vizinhanças seriam diferentes'. Isso é testável hoje, sem simulador quântico: basta ranquear por cos². Eu fiz: em BERT e GPT-2 os 10 vizinhos são idênticos, porque quase não há cossenos negativos (consequência da própria anisotropia); em Qwen 99,5% e em Gemma 97,3% coincidem. A previsão da nota é, para estes dados, praticamente nula. E o resumo de Wang et al. fala em vetores complexos e composição não linear, mas não fala em fase: de onde vem 'whose phases allow'?"

**Trecho que motiva.** Seção 5.1 (`sec:hilbert`), linhas 953 a 981, em especial 958 a 961 ("whose phases allow non-linear composition of meaning") e 975 a 981 ("Neighbourhoods built from fidelities would therefore differ...").

**Boa resposta.** Ou remover a seção (não sustenta nenhuma hipótese do trabalho), ou transformá-la num parágrafo curto de trabalhos futuros com a verificação clássica de cos² incluída, mostrando que a perda de sinal só importa quando há cossenos negativos entre vizinhos, o que depende da anisotropia do modelo. Conferir no texto completo de Wang et al. se o papel da fase está descrito antes de manter a frase.

**Fontes.** Wang et al., "Semantic Hilbert Space for Text Representation Learning", https://arxiv.org/abs/1902.09802 (o resumo menciona "a complex-valued vector word representation" e composição semântica não linear; não menciona fase; texto completo não verificado por mim). Demais referências da seção (Havlíček, McClean, Preskill, Wootters e Zurek) não reabertas: "não verificado".

---

### P10. Vizinhanças morfológicas: a categoria "verbo" é uma categoria ou uma família flexional? (tipo b, prioridade média)

**Pergunta como seria dita.** "Sua lista de verbos tem 'continue, continued, continues, continuing', 'say, said, says, saying', 'include, included, includes, including', e os substantivos têm 'analyst/analysts', 'bank/banks', 'market/markets'. Em 21% a 26% das palavras, o vizinho mais próximo começa com os mesmos quatro caracteres. Parte da coesão das categorias, e parte do que as projeções preservam no K = 10, é coesão de lema. Isso foi considerado?"

**Trecho que motiva.** `data/dataset.json`, lista de `content_verb` e `content_noun`; Seção 3.3 (não há regra de lematização nem de agrupamento por lema); Figura `fig:projections-gemma` (pares 'make' e 'made', 'say' e 'said' lado a lado).

**Boa resposta.** Reconhecer que a unidade é a forma, não o lema, por exigência do critério de token único, e que isso cria famílias de vizinhos próximos. Propor reportar a pureza e as métricas de co-ranking também numa versão com um único representante por lema, ou desconsiderando pares do mesmo lema, para medir quanto do resultado depende disso.

**Fontes.** Medida minha (prefixo de quatro caracteres como aproximação grosseira de lema; declarada como heurística).

---

### P11. A classe "palavra funcional" é homogênea? (tipo c, prioridade baixa)

**Pergunta como seria dita.** "Sob 'function_word' estão artigos, preposições, conjunções, pronomes pessoais e reflexivos, modais, auxiliares de be/have/do, pronomes interrogativos e 'half', 'plus', 'ago', 'per'. Linguisticamente, são várias classes. Faz sentido esperar que formem um aglomerado único, e medir isso com uma Silhouette de três classes?"

**Trecho que motiva.** Seção 3.3, linhas 404 a 409 (mapeamento de etiquetas) e `AUXILIARIES` em `ensy/dataset.py`, linhas 38 a 42; Figura `fig:umap-models` ("In GPT-2 the function words form a separate island").

**Boa resposta.** Justificar a divisão conteúdo vs função como a distinção mais robusta e mais estudada, e reconhecer que a classe é heterogênea; oferecer uma camada de cor opcional com a etiqueta PTB majoritária (DT, IN, PRP, MD...) no visualizador, que custa pouco e responde à objeção visualmente.

**Fontes.** Não aplicável.

---

### P12. Por que token único, e o que se perde? (tipo c, prioridade baixa)

**Pergunta como seria dita.** "Explique para a banca por que o critério de token único é necessário e qual seria a alternativa para palavras de vários tokens. Por que não usar a média das subpalavras?"

**Trecho que motiva.** Seção 3.2, linhas 384 a 387; Limitações, linhas 1032 a 1034.

**Boa resposta.** Uma linha da matriz é uma representação do modelo; a média de subpalavras é uma representação construída pelo pesquisador, que não existe no modelo, e cuja geometria mistura a do tokenizador. O custo é viés para formas curtas e frequentes, e uma amostra cuja composição é decidida pelo tokenizador mais restritivo (aqui, o efeito sobre a classe funcional é que ela limita N a 146 por categoria). A resposta deve mencionar que esse viés interage com P5 (frequência).

**Fontes.** Não aplicável.

---

## Questões de redação menores (tipo d, prioridade baixa)

1. O título do artigo, o título do TCC e a linha de pesquisa do README precisam convergir (ver P2).
2. Tabela `tab:model-checkpoints`: dizer se "Vocabulary" é o tokenizador ou as linhas da matriz (Qwen: 151,665 no texto vs `vocab_size` 151936 no config).
3. Seção 2.1: "This representation is directly comparable across... architectures" é forte demais (ver P6).
4. Citação [r4] usada para anisotropia da matriz de entrada, quando o artigo trata de camadas contextuais (ver P3).
5. Figuras: conferi `projections_gemma2_print.png` e `curves_bnx.png`; a notação matemática aparece renderizada (B_NX(K) com subscrito), sem LaTeX cru visível.

## Para a memória do usuário

Nada novo sobre o usuário a registrar; nenhum dado de memória foi usado nesta arguição.
