# Revisão por pares, Revisor B, rodada 1

Especialidade: geometria de espaços de embeddings de modelos de linguagem (anisotropia, frequência, hubness, embeddings de entrada vs. contextuais, tokenizadores), semântica distribucional e categorias gramaticais.

Material lido: `docs/DOCS.tex` inteiro (1282 linhas), `docs/figures/projections_gemma2_print.png`, `docs/figures/curves_bnx.png`, `ensy/dataset.py`, `ensy/models.py`, `ensy/projection.py` (parâmetros), `ensy/quality.py` (cabeçalho), `data/dataset.json`, `results/main_c2416895b599.json`, e as matrizes `/mnt/user-data/uploads/embeddings/*.npy`.

## 1. Resumo do trabalho

O artigo apresenta o ENSy, instrumento que projeta para 3D as linhas da matriz de *input embeddings* estáticos de quatro modelos (Qwen 2.5 0.5B, Gemma 2 2B, GPT-2, BERT base) para 438 palavras do Penn Treebank (146 substantivos, 146 verbos, 146 palavras funcionais, todas token único nos quatro tokenizadores), com PCA, t-SNE (p=5 e p=30), UMAP e Isomap, e mede a distorção pelo arcabouço de co-ranking (M_T, M_C, Q_NX, B_NX, B_NX,i) e por Silhouette, Davies-Bouldin, SNS, ρ_D e r_dens. As conclusões principais: o sinal de B_NX do t-SNE segue a perplexidade; toda projeção "infla" a separação das categorias; a fidelidade difere entre modelos independentemente da dimensão; PCA inverte a densidade local.

## 2. Pontos fortes

- Recorte correto e bem justificado do objeto: matriz de entrada estática, não estados contextuais (Seção II-A), o que torna os quatro modelos comparáveis.
- Cuidado com tokenização exemplar: forma de início de palavra com espaço para BPE e SentencePiece (`models.py`, `surface_form`), exigência de token único, não especial e que decodifica de volta para a palavra. O exemplo `run` vs. `␣run` no Qwen (Seção III-B) mostra domínio do problema.
- Extração bit a bit verificada contra `get_input_embeddings()`, revisões fixadas, hash do conjunto de dados.
- Implementação do co-ranking validada contra scikit-learn e permutações sintéticas, com discussão honesta da convenção de sinal de B_NX e da divergência entre as versões de 2008 e 2009 de Lee e Verleysen.
- Uso de SNS (Smelser et al.) em vez de stress não normalizado, e relato da análise de sensibilidade a sementes.
- Seção de limitações muito franca sobre reprodutibilidade em hardware diferente.

## 3. Problemas

### Problema 1. A conclusão "toda projeção infla a separação das categorias" é em grande parte um artefato de concentração de distâncias no espaço original

- Categoria: erro (metodológico, de interpretação)
- Prioridade: alta
- Trechos: Resumo ("Second, every projection inflates the separation of the linguistic categories relative to the original space"); Seção VI, parágrafo "Projections inflate category separation" ("In the original spaces the reference categories are barely separated (Silhouette 0.025--0.048) ... A visually clean separation ... is thus weak evidence about the embedding space itself"); Seção VI, "The hypothesis, part by part" ("every projection lowers DB far below its original-space value ... the separation H2 refers to is largely produced by the projection"); Tabela V (highdim).
- Explicação: Silhouette e Davies-Bouldin são razões entre médias de distâncias. No espaço original (vetores unitários em 768 a 2304 dimensões) as distâncias par a par estão concentradas: medi o contraste relativo (desvio padrão / média das distâncias par a par) em 0,036 (Qwen), 0,051 (GPT-2), 0,052 (Gemma 2) e 0,058 (BERT), contra 0,38 a 0,61 nas projeções 3D, ou seja, cerca de dez vezes menor. Com distâncias quase iguais entre si, a(i) e b(i) ficam quase iguais e a Silhouette é mecanicamente comprimida para perto de zero, mesmo que a estrutura de vizinhança seja nitidamente categorial. Isso é o fenômeno descrito por Beyer et al. (1999): com o aumento da dimensão, a distância ao vizinho mais próximo se aproxima da distância ao mais distante. Uma medida baseada em postos, insensível a essa compressão, conta outra história: a pureza categorial dos 10 vizinhos mais próximos (fração dos 10-NN com a mesma categoria, acaso = 0,33) já é **0,830 (Qwen), 0,836 (GPT-2), 0,822 (Gemma 2) e 0,768 (BERT) no espaço original**, e as projeções a alteram em apenas −0,030 a +0,079 (tabela na Seção 4, análise 3). PCA e t-SNE chegam a reduzir a pureza no Qwen. Portanto as categorias **não** estão "barely separated" no espaço original no sentido que importa para quem lê uma projeção (vizinhanças); o que muda é a escala global das distâncias. A afirmação de que a separação "is largely produced by the projection" não se sustenta como está, e a leitura de H2 herda o problema.
- Fontes: Beyer, Goldstein, Ramakrishnan, Shaft, "When Is 'Nearest Neighbor' Meaningful?", ICDT 1999, https://link.springer.com/chapter/10.1007/3-540-49257-7_15 (aberta; o resumo afirma que a distância ao vizinho mais próximo se aproxima da distância ao mais distante a partir de 10 a 15 dimensões). Radovanović, Nanopoulos, Ivanović, "Hubs in Space", JMLR 11, 2010, https://www.jmlr.org/papers/v11/radovanovic10a.html (aberta).
- Correção proposta: (a) Reescrever a conclusão 2 como "Silhouette e DB não são comparáveis entre o espaço original e a projeção, porque as distâncias no espaço original estão concentradas (contraste relativo 0,04 a 0,06 contra 0,4 a 0,6 em 3D)". (b) Acrescentar uma medida de separação baseada em vizinhança e comparável entre espaços: pureza categorial dos K-NN (ou acurácia de k-NN por validação cruzada) nos dois espaços, ao lado de s e DB, na Tabela IV/V. (c) Reler H2 com essa medida: UMAP aumenta a pureza em todos os modelos (+0,026 a +0,079); PCA e t-SNE ficam próximos do original. (d) Se quiser manter Silhouette como referência no espaço original, reportar também o contraste relativo para o leitor entender a compressão.

### Problema 2. Frequência (e comprimento) é um confundidor estrutural da partição e das vizinhanças, e não é discutida

- Categoria: fragilidade (alta probabilidade de ser explorada pela banca)
- Prioridade: alta
- Trechos: Seção III-C ("each category is cut to the size of the smallest one, keeping its most frequent forms"); Tabela II; Limitações, "Single-tokenisation bias" (a única menção a frequência no artigo, linhas 1032 a 1034 do .tex).
- Explicação: 
  1. **Desenho da amostra.** As 146 palavras funcionais são *todas* as funcionais disponíveis (categoria limitante), com frequência no PTB de 1 a 4759 (inclui `notwithstanding`, `whereby`, `aboard`), enquanto substantivos e verbos são os 146 mais frequentes de cada classe (substantivos 24 a 260, verbos 12 a 628). Os comprimentos médios diferem (funcionais 4,4 letras, substantivos 6,3, verbos 5,8). Os IDs de token (proxy de frequência no corpus de treino, já que vocabulários BPE e WordPiece são aproximadamente ordenados por frequência; isso é uma aproximação, não verificada aqui para cada tokenizador) têm medianas muito diferentes: no Qwen, 1360 para funcionais contra 5713 para verbos; no Gemma 2, 1431 contra 6194. Categoria, frequência e comprimento variam juntos.
  2. **O eixo principal é frequência.** A correlação de Spearman entre o 1º componente principal (dados centrados) e o ID do token é |ρ| = 0,83 (Qwen), 0,88 (GPT-2), 0,88 (Gemma 2) e 0,90 (BERT); com o comprimento, |ρ| = 0,54 a 0,62. Isso reproduz, em modelos de linguagem atuais, o achado de Mu e Viswanath (2018) de que as direções dominantes codificam frequência.
  3. **As vizinhanças estão emparelhadas por frequência, mesmo dentro de cada categoria.** O posto de frequência de uma palavra e o posto médio dos seus 10 vizinhos mais próximos da mesma categoria têm ρ = 0,75 a 0,90 em todos os modelos e categorias. Ou seja, as K-vizinhanças que o co-ranking mede são em boa parte faixas de frequência (Gong et al., 2018: palavras frequentes e raras ocupam sub-regiões diferentes).
  4. **Mas a categoria não se reduz a frequência.** Testei o confundidor no sentido contrário: categorias separadas usando só [log ID, comprimento] dão Silhouette ≈ 0 (−0,005 a +0,007), e regredir log ID e comprimento para fora dos vetores mantém a pureza dos 10-NN em 0,82 a 0,86. Isso é um resultado bom para o trabalho, mas precisa estar no artigo, porque é a primeira objeção de um revisor de semântica distribucional.
- Fontes: Mu e Viswanath, "All-but-the-Top", ICLR 2018, https://arxiv.org/pdf/1702.01417 (Seção 2.1: "these few coefficients encode the frequency of the word to a significant degree"; Fig. 2: "The top two PCA directions ... encode frequency"). Gong et al., "FRAGE: Frequency-Agnostic Word Representation", https://arxiv.org/abs/1809.06858 ("the embeddings of high-frequency and low-frequency words lie in different subregions of the embedding space"). Li et al., "On the Sentence Embeddings from Pre-trained Language Models" (EMNLP 2020), https://arxiv.org/pdf/2011.05864v1, Seção 2.2 e Tabela 1 (em BERT, "high-frequency words are all close to the origin, while low-frequency words are far away from the origin"; "low-frequency words disperse sparsely").
- Correção proposta: (a) Nova subseção curta em Resultados, "Frequency as a covariate", com: ρ(PC1, ID) por modelo; ρ(posto, posto médio dos vizinhos); Silhouette/pureza das categorias usando só frequência e comprimento; pureza após regredir frequência e comprimento (números da Seção 4 abaixo). (b) Registrar no `dataset.json` a frequência do token no corpus de treino quando disponível, ou ao menos o ID como proxy, e declarar a limitação do proxy. (c) Em Limitações, trocar "Single-tokenisation bias" por um parágrafo que diga explicitamente que categoria, frequência e comprimento covariam por construção da amostra, e que o efeito foi controlado como acima. (d) Opcional e mais forte: uma amostra secundária pareada por frequência (por exemplo, emparelhar cada funcional com um substantivo e um verbo de ID próximo) para replicar a Tabela IV.

### Problema 3. "PCA inverte a densidade local" tem um mecanismo identificável (frequência e direções dominantes) que o artigo não dá, e a explicação atual se apoia na figura errada

- Categoria: fragilidade + erro de redação
- Prioridade: média/alta
- Trecho: Seção VI, "PCA inverts local density" ("In Qwen, function words form the densest region of the original space and nouns the sparsest; the three leading components spread the function words into the long tail visible in Fig.~\ref{fig:projections-gemma}").
- Explicação: (i) O texto fala do Qwen e remete à figura do **Gemma 2** (Fig. `projections_gemma2_print.png`). (ii) O fato descrito está correto: no Qwen, o log do raio local médio R_10 é 0,324 para funcionais, 0,374 para verbos e 0,437 para substantivos. Mas o mecanismo é mensurável: a fração da variância (centrada) de cada ponto capturada pelos 3 primeiros CPs é cerca do dobro para funcionais (0,13 a 0,17) do que para substantivos e verbos (0,05 a 0,11) em todos os modelos. Os componentes principais são dominados pelas direções de palavras frequentes/funcionais (ver Problema 2), então espalham essas palavras e projetam as palavras de conteúdo, cuja variância está fora desses eixos, todas perto da origem do subespaço 3D, onde parecem densas. No espaço original, a densidade local cai com a raridade (ρ(log R_10, ID) = +0,38 no GPT-2, +0,60 no Gemma 2, +0,14 no Qwen, coerente com Li et al. 2020), e no PCA essa relação se inverte (ρ = −0,21 a −0,63). No BERT o padrão original é oposto (ρ = −0,27) e o r_dens do PCA é positivo (+0,143), o que também se explica por aí. Sem o mecanismo, o achado fica como curiosidade; com ele, vira uma conclusão geométrica sobre embeddings.
- Fontes: Mu e Viswanath 2018 (acima); Li et al. 2020, Seção 2.2, Tabela 1 (acima).
- Correção proposta: corrigir a referência à figura (ou usar a figura do Qwen, `projections_qwen_print.png`, que já existe); acrescentar uma frase com a fração da variância por categoria capturada pelos 3 CPs e com ρ(log R, ID) no original e no PCA, e citar Mu e Viswanath como explicação de por que os primeiros CPs privilegiam as palavras frequentes.

### Problema 4. A afirmação sobre anisotropia cita fontes sobre representações contextuais e não mede a anisotropia da amostra; a normalização descarta informação de frequência

- Categoria: erro (de citação) + sugestão
- Prioridade: média
- Trecho: Seção II-A, "Normalisation does not remove the anisotropy of embedding spaces \cite{r4}, \cite{r5}; it only makes cosine and Euclidean neighbourhoods coincide."
- Explicação: (i) Ethayarajh (2019) e Cai et al. (2021) estudam representações **contextuais**; o próprio resumo de Ethayarajh fala em "contextualized representations of all words are not isotropic in any layer", e usa embeddings estáticos só como ponto de comparação. Para a matriz de entrada estática, a referência primária é Gao et al. (2019, "representation degeneration": embeddings colapsam num cone estreito em modelos com pesos de entrada e saída compartilhados, e palavras raras são empurradas para direções semelhantes) e Mu e Viswanath (2018). (ii) A afirmação é trivialmente verdadeira (o cosseno é invariante à escala); o que remove a componente comum é a **centralização**, não a normalização. Medi: cosseno médio par a par na amostra (vetores L2-normalizados, sem centralizar) = 0,044 (Qwen), 0,069 (Gemma 2), 0,229 (BERT), 0,263 (GPT-2); norma do vetor médio de vetores unitários = 0,22 / 0,27 / 0,48 / 0,51; após centralizar e renormalizar, ≈ −0,002 nos quatro. Esses números não aparecem no artigo e seriam a caracterização mínima esperada de um trabalho sobre geometria de embeddings. Como ressalva, o cosseno médio é criticado como medida de isotropia (Rudman et al., 2022), então convém apresentá-lo como descritor, não como "isotropia". (iii) A normalização L2 descarta a norma, e a norma codifica frequência em dois dos modelos: ρ(norma bruta, ID) = +0,85 (GPT-2) e +0,88 (BERT), contra −0,04 (Qwen) e −0,35 (Gemma 2), o que reproduz a Observação 1 de Li et al. para BERT. Isso deve ser dito como consequência da escolha de pré-processamento. (iv) O fato de o espaço original ser anisotrópico (componente comum de norma 0,48 a 0,51 no GPT-2 e BERT) explica diretamente a ablação PCA-NC: distâncias euclidianas são invariantes a translação, então a direção média não carrega informação sobre distâncias, e o PCA não centrado gasta seu 1º componente nela. A Tabela VIII é apresentada sem essa interpretação.
- Fontes: Ethayarajh 2019, https://arxiv.org/abs/1909.00512; Gao et al., "Representation Degeneration Problem in Training Natural Language Generation Models", ICLR 2019, https://arxiv.org/abs/1907.12009 e https://arxiv.org/pdf/1907.12009 (Introdução: "the embeddings of most words in the vocabulary will be pushed towards similar directions"; Seção 4.1: "the rare words behave similarly to a non-appeared word"); Mu e Viswanath 2018, https://arxiv.org/abs/1702.01417; Rudman et al., "IsoScore", Findings of ACL 2022, https://arxiv.org/abs/2108.07344 (o cosseno médio e o partition score "are not appropriate for measuring isotropy"); Li et al. 2020, https://arxiv.org/pdf/2011.05864v1.
- Correção proposta: substituir a frase por algo como "Static input embeddings are anisotropic: they share a common direction (representation degeneration, Gao et al. 2019; Mu & Viswanath 2018). In our sample the norm of the mean unit vector is 0.22 (Qwen), 0.27 (Gemma 2), 0.48 (BERT) and 0.51 (GPT-2). L2 normalisation does not remove this component (centring does) and discards the vector norm, which in GPT-2 and BERT correlates with token frequency (ρ ≈ 0.85)." Manter r4/r5 só para a frase sobre espaços contextuais. Na ablação, acrescentar uma frase explicando o resultado pela invariância à translação.

### Problema 5. "Faithfulness differs between models, independently of dimension": falta caracterizar o espaço original (dimensão intrínseca, hubness) antes de atribuir a diferença ao "treino"

- Categoria: fragilidade
- Prioridade: média
- Trecho: Seção VI, "Faithfulness differs between models, independently of dimension ... Whatever makes an input-embedding space easier to project faithfully, it is not its dimension alone."
- Explicação: "dimension" aqui é a dimensão ambiente d. A propriedade relevante para projetar é a geometria da amostra. Medi três descritores: dimensão intrínseca TwoNN (Qwen 7,2; GPT-2 10,8; Gemma 2 8,8; BERT 10,5), razão de participação do espectro centrado (151 / 110 / 112 / 103) e assimetria da distribuição de k-ocorrência a K=10 (hubness: 1,36 / 1,58 / 5,21 / 6,85). GPT-2 e BERT têm dimensão intrínseca quase igual, o que **reforça** a frase do artigo; mas diferem fortemente em hubness: no BERT, a palavra `disclosed` aparece em 178 das 438 listas de 10-NN e `expects` em 176, ambas palavras de conteúdo relativamente raras (IDs > 20000), coerente com o colapso de palavras raras de Gao et al. Hubs não podem ser vizinhos de 40% dos pontos em 3D, o que é um candidato óbvio a explicar a menor confiabilidade do BERT (pureza original também é a mais baixa, 0,768). Ressalva honesta: com 4 modelos não há como testar a relação (Gemma 2 tem hubness alta e M_T intermediário), e eu não afirmo causalidade.
- Fontes: Radovanović et al., JMLR 2010, https://www.jmlr.org/papers/v11/radovanovic10a.html (a distribuição de k-ocorrência "becomes considerably skewed as dimensionality increases, causing the emergence of hubs"). Gao et al. 2019 (acima). TwoNN: Facco et al., Sci. Rep. 2017 (não verificado nesta revisão; só usei o estimador).
- Correção proposta: acrescentar uma tabela "Original-space descriptors" (d, dimensão intrínseca, norma do vetor médio, assimetria de k-ocorrência, maior hub) e reescrever a frase como: "the difference is not explained by ambient or intrinsic dimension (GPT-2 10.8, BERT 10.5); BERT's space has strong hubs (skewness 6.9 vs 1.6), a property known to hinder neighbourhood preservation; with four models this remains descriptive".

### Problema 6. A partição de referência tem ruído lexical que o artigo deveria reconhecer

- Categoria: fragilidade
- Prioridade: média/baixa
- Trecho: Seção III-C (regras de mapeamento); `data/dataset.json`.
- Explicação: (i) Na classe `content_verb` entram formas usadas majoritariamente como preposição ou conectivo no WSJ: `according`, `following`, `including`, `based`, `compared`; e formas muito ambíguas entre nome e verbo como `result`, `yield`, `face`, `lead`, `cut`, `set`, `put`. Entre os substantivos, `fall`, `move`, `increase`, `offer`, `return`, `trade`, `fine`, `right` são também verbos frequentes. O *input embedding* é um só por forma, então mistura todos os usos; a regra de maioria no PTB (amostra de 100 mil tokens de um só gênero) não garante a classe dominante no corpus de treino dos modelos. (ii) A classe funcional mistura subclasses muito heterogêneas (determinantes, preposições, pronomes, modais, auxiliares *be/have/do*, `half`, `plus`, `per`, `versus`), o que infla a variância interna da classe e interage com a frequência (Problema 2). (iii) Muitos pares flexionais (`bank/banks`, `buy/buying`, `say/says/said`) tornam parte das vizinhanças morfológicas; medi que só cerca de 4% dos 10-NN compartilham o prefixo de 4 letras, então o efeito é pequeno, o que vale dizer.
- Fonte: Marcus et al. 1993 (já citada) define as etiquetas; a observação é sobre os dados (sem fonte externa adicional).
- Correção proposta: reportar `category_share` mínimo por classe (o campo já existe no JSON), listar em apêndice as formas com `category_share` < 0,8, e repetir a Tabela IV/V sem elas como verificação de robustez; chamar a partição de "aproximação da classe dominante" no texto.

### Problema 7. O papel do compartilhamento de pesos de entrada e saída não é mencionado

- Categoria: sugestão
- Prioridade: baixa/média
- Trecho: Seção III-A (Tabela I) e Seção II-A.
- Explicação: A degeneração descrita por Gao et al. ocorre em modelos com *weight tying*, em que a matriz de entrada é também a matriz de saída do softmax. Verifiquei que `tie_word_embeddings` é `true` no `config.json` do Qwen2.5-0.5B-Instruct. No GPT-2 a chave não aparece no `config.json` (vale o padrão da biblioteca); Gemma 2 e BERT não verifiquei (acesso ao Hugging Face bloqueado nesta sessão). Se os quatro compartilham pesos, o "input embedding" estudado é também a camada de saída, e a geometria reflete os dois papéis. Isso deve ser checado e declarado na Tabela I, porque afeta a interpretação e é exatamente o tipo de pergunta de um revisor da área.
- Fontes: Gao et al. 2019, https://arxiv.org/pdf/1907.12009 (Introdução: a matriz "has a dual role in the model, serving as the input in the first layer and the weights in the last layer"); https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json (aberta); https://huggingface.co/openai-community/gpt2/blob/main/config.json (aberta). Gemma 2 e BERT: não verificado.
- Correção proposta: adicionar coluna "tied input/output" na Tabela I e uma frase em II-A.

### Problema 8. BERT: o "input embedding" é só a tabela de palavras

- Categoria: redação
- Prioridade: baixa
- Trecho: Seção II-A ("the lookup table applied before any contextual layer").
- Explicação: No BERT, a entrada da primeira camada é a soma de *word*, *position* e *token type embeddings* seguida de LayerNorm; o código lê só `embeddings.word_embeddings.weight` (`models.py`). Nos decodificadores, a posição é aplicada depois (aprendida no GPT-2, RoPE no Qwen e Gemma). A escolha é a correta para comparar, mas deve ser explícita para não sugerir que é a representação efetivamente vista pela 1ª camada do BERT. Também vale notar que o Gemma multiplica os embeddings por √d na entrada, irrelevante após a normalização L2.
- Fonte: Devlin et al. 2019 (já citada, r18), Seção 3, "Input/Output Representations" (não reaberta nesta revisão; não verificado o número da seção).
- Correção proposta: uma frase: "For BERT we use the word-embedding table only, before the addition of position and segment embeddings and LayerNorm."

### Problema 9. Pequenas questões de redação ligadas à minha área

- Categoria: redação; prioridade baixa.
- (a) Resumo e Conclusão: "PCA inverts the relative density of the space" é geral demais: vale em 3 dos 4 modelos (BERT r_dens = +0,143, Tabela VI). Corrigir para "in three of the four models".
- (b) Limitações, "Single-tokenisation bias ... favours frequent, short words, whose embeddings are typically better trained": a segunda parte é uma afirmação sem fonte. Sugestão: ou citar Gao et al. 2019 (palavras raras degeneram), ou remover "typically better trained".
- (c) Seção VI, "GPT-2, the oldest and smallest of the four models": em parâmetros, GPT-2 (124M) é menor que Qwen 0.5B e Gemma 2B, mas o BERT base tem cerca de 110M; "smallest" está errado se a comparação for por parâmetros. Corrigir para "the oldest decoder".

## 4. Análises executadas

Todos os scripts estão em `/home/claude/review/revisores/scriptsB/` e foram rodados com `/home/claude/venv/bin/python` sobre `/mnt/user-data/uploads/embeddings/{qwen,gpt2,gemma2,bert}_*.npy` (438 × d, ordem de `data/dataset.json`). Projeções recalculadas com `ensy.projection.project` (PCA, t-SNE e Isomap reproduzem o canônico nesta máquina; UMAP não é bit a bit idêntico por causa do AVX-512, conforme o CONTEXTO, mas os números de pureza servem como ordem de grandeza). Proxy de frequência no corpus de treino: ID do token (aproximação; vocabulários BPE e WordPiece são aproximadamente ordenados por frequência). Frequência PTB: campo `frequency` do JSON.

### Análise 1 (`anal1.py`): anisotropia, norma vs. frequência, PCs vs. frequência, centralização

| Modelo | cos médio (L2, não centrado) | ‖média‖ | cos médio após centrar | ρ(norma, ID) | ρ(PC1, ID) | ρ(PC1, compr.) | var. CP1 |
|---|---|---|---|---|---|---|---|
| Qwen | 0,044 | 0,216 | −0,002 | −0,04 | +0,83 | +0,55 | 4,5% |
| GPT-2 | 0,263 | 0,514 | −0,002 | +0,85 | −0,88 | −0,54 | 5,0% |
| Gemma 2 | 0,069 | 0,267 | −0,002 | −0,35 | −0,88 | −0,62 | 7,0% |
| BERT | 0,229 | 0,480 | −0,002 | +0,88 | −0,90 | −0,57 | 6,7% |

(sinal do CP é arbitrário). Silhouette cosseno das categorias: original 0,031 / 0,048 / 0,044 / 0,025 (bate com a Tabela V); após centrar 0,032 / 0,055 / 0,047 / 0,040; após *all-but-the-top* com D = 3, ≈ 0,000 nos quatro (a separação global das classes mora nos CPs dominantes).

### Análise 2 (`anal2.py`): vizinhança, frequência, hubness, dimensão intrínseca

| Modelo | pureza 10-NN | ρ(posto, posto médio dos vizinhos) | assimetria k-ocorrência | maior hub (k-occ) | TwoNN | PR | s só com [log ID, compr.] | pureza após regredir log ID + compr. |
|---|---|---|---|---|---|---|---|---|
| Qwen | 0,830 | +0,85 | 1,36 | `in` (39) | 7,2 | 151 | −0,003 | 0,819 |
| GPT-2 | 0,836 | +0,87 | 1,58 | `have` (47) | 10,8 | 110 | +0,003 | 0,850 |
| Gemma 2 | 0,822 | +0,90 | 5,21 | `in` (135) | 8,8 | 112 | +0,007 | 0,862 |
| BERT | 0,768 | +0,92 | 6,85 | `disclosed` (178) | 10,5 | 103 | −0,005 | 0,816 |

Densidade local original (média de log R_10 por classe, substantivo / verbo / funcional): Qwen 0,437 / 0,374 / 0,324; GPT-2 0,131 / −0,002 / −0,067; Gemma 2 0,437 / 0,353 / 0,183; BERT 0,123 / 0,065 / 0,109. ρ(log R_10, ID): +0,14 / +0,38 / +0,60 / −0,27.

### Análise 3 (`anal3.py`): pureza 10-NN e contraste relativo, original vs. projeções

Contraste relativo das distâncias (desvio/média): original 0,036 / 0,051 / 0,052 / 0,058; projeções 0,38 a 0,61.

| Modelo | original | PCA | t-SNE p5 | t-SNE p30 | UMAP | Isomap |
|---|---|---|---|---|---|---|
| Qwen | 0,830 | 0,800 | 0,805 | 0,811 | 0,863 | 0,818 |
| GPT-2 | 0,836 | 0,817 | 0,839 | 0,839 | 0,862 | 0,849 |
| Gemma 2 | 0,822 | 0,832 | 0,821 | 0,832 | 0,862 | 0,844 |
| BERT | 0,768 | 0,810 | 0,812 | 0,795 | 0,847 | 0,800 |

ρ(log R_10 na projeção PCA, ID): −0,34 / −0,29 / −0,21 / −0,63 (inversão da relação original nos três primeiros modelos). As Silhouettes 3D recalculadas batem com a Tabela IV para PCA e t-SNE (ex.: Qwen PCA +0,161).

### Análise 4 (`anal4.py`): mecanismo da inversão de densidade e hubs

Fração da variância centrada de cada ponto nos 3 CPs (substantivo / verbo / funcional): Qwen 0,051 / 0,053 / 0,131; GPT-2 0,071 / 0,105 / 0,155; Gemma 2 0,089 / 0,076 / 0,169; BERT 0,084 / 0,077 / 0,166. Emparelhamento por frequência dentro de cada classe (ρ entre o posto de uma palavra e o posto médio dos seus 10 vizinhos da mesma classe): 0,75 a 0,90 em todas as combinações. Hubs do BERT: `disclosed` 178, `expects` 176, `analysts` 99, `purchasing` 94 (todas palavras de conteúdo com ID > 13000).

Comando de reprodução: `cd /tmp && for s in anal1 anal2 anal3 anal4; do /home/claude/venv/bin/python /home/claude/review/revisores/scriptsB/$s.py; done` (anal1 precisa rodar primeiro; grava `/tmp/U_*.npy`; anal3 grava `/tmp/pca_*.npy` usado por anal4).

## 5. Recomendação

**Revisão maior (major revision).**

Justificativa: a parte de instrumentação e validação do co-ranking é sólida e acima do esperado para um TCC, e as conclusões 1 (sinal de B_NX segue a perplexidade) e de reprodutibilidade não são afetadas pelo que encontrei. Porém, duas das quatro conclusões de destaque dependem de leituras que não resistem a um revisor da área de geometria de embeddings: (i) "toda projeção infla a separação das categorias" decorre de comparar Silhouette e DB entre um espaço com distâncias concentradas e espaços 3D, e uma medida por vizinhança mostra que as categorias já são 77% a 84% puras localmente no original; (ii) o artigo não trata frequência, que é o eixo dominante (|ρ| ≈ 0,83 a 0,90 com o CP1), organiza as vizinhanças e explica a "inversão de densidade" do PCA. A boa notícia é que as correções são viáveis com os dados que já existem, e a análise de controle (pureza após regredir frequência e comprimento) **fortalece** o trabalho, porque mostra que a estrutura categorial não é só frequência. Com os Problemas 1 a 4 corrigidos e os descritores do espaço original (Problema 5) acrescentados, o artigo fica defensável.

Itens da memória do usuário usados: nenhum (a revisão se baseia apenas nos arquivos do repositório e nas fontes abertas).
