# Examinador 3: arguição preparada

Perfil: engenharia de software e computação científica (reprodutibilidade, visualização interativa WebGL/three.js, avaliação de ferramentas, IHC).
Material lido: `docs/DOCS.tex` (inteiro), `README.md`, `docs/AUDIT.md`, `docs/TEST_PLAN.md`, `.github/workflows/experiment.yml` e `figures.yml`, `app.py`, `ensy/*.py`, `src/` (App, gamepad, SpaceVisualizer, types), `tests/`, `docs/check_gamepad.py`, `docs/bench_frontend.py`, `results/*.json`.
Repositório conferido em `c9be343` (o `git status` mostra a branch `dev`, não `production` como diz o CONTEXTO; o commit é o mesmo).

## O que eu rodei (sem alterar nada no repositório)

1. `pytest -q -p no:playwright tests/test_coranking.py tests/test_quality.py tests/test_projection_threads.py tests/test_projector.py`: **51 passaram** em 2,3 s.
2. Recálculo independente (script meu, em /tmp) de M_T, Q_NX e B_NX em K = 10 para o PCA dos quatro modelos, a partir de `/mnt/user-data/uploads/embeddings/*.npy`: `sklearn.manifold.trustworthiness` para M_T, interseção de conjuntos de vizinhos para Q_NX e um laço explícito par a par para U_N e U_X. **Bate com `results/main_c2416895b599.json` em 6 casas** (ex.: Qwen M_T 0,829865, Q_NX 0,205023, B_NX −0,006849).
3. `python -m ensy.compare` entre o resultado canônico e os artefatos das execuções de CI 51204333839 (Xeon 8370C, AVX-512, já com kernels e threads fixos) e 51197014634 (EPYC 9V74, kernels SkylakeX, antes da fixação).
4. Leitura do `environment` gravado nos três JSON canônicos e dos desvios por semente das medidas do escopo em `results/sensitivity_c2416895b599.json`.
5. Verificação, no scikit-learn 1.6.1 instalado, de que `Isomap` com N = 438 e 3 componentes usa ARPACK com vetor inicial não semeado (`KernelPCA` sem `random_state`). Três execuções seguidas no Qwen deram coordenadas iguais a 4·10⁻¹⁵: o efeito prático é desprezível, mas o parâmetro não está "escrito por extenso".

## 1. Parecer (curto)

O ENSy é um trabalho de engenharia acima da média para um TCC: pipeline com hash de dataset, revisões de modelo fixadas, extração por HTTP Range testada bit a bit, `check_claims.py` que confere os números citados no texto, e uma investigação de reprodutibilidade honesta e bem documentada (AUDIT, seção 4). O co-ranking está correto: recalculei M_T, Q_NX e B_NX de forma independente e bateu. As fragilidades estão em três frentes. (i) A contribuição "instrumento interativo" (título e contribuição 3) não tem nenhuma avaliação: nem estudo com usuários, nem estudo de caso, nem desempenho reportado no artigo, e o trabalho não se posiciona frente a ferramentas anteriores que já mostram vizinhos falsos e ausentes. (ii) "Reproduzível" está usado de forma mais forte do que os dados sustentam: os números canônicos vêm de um commit anterior à fixação de threads, o arquivo não registra o que o artigo diz que registra, o CI compara mas nunca reprova, e "bit a bit" convive com diferenças de 10⁻⁶ na mesma CPU. (iii) O aparato protege a exatidão de uma semente cuja própria variância (e a variância entre plataformas que o próprio autor mediu) é da ordem das diferenças usadas em H1 e H2. Nada disso invalida o trabalho, mas a banca vai explorar cada ponto. Recomendo aprovação condicionada a ajustes de redação e escopo das afirmações.

## 2. Perguntas (da mais difícil para a mais fácil)

Legenda: (a) erro factual ou metodológico; (b) fragilidade que a banca exploraria; (c) sugestão de melhoria; (d) redação. Prioridade entre colchetes.

---

### P1. Qual é exatamente a contribuição de engenharia, e o que o ENSy faz que o estado da arte de visualização de qualidade de projeções não fazia? (b) [alta]

**Pergunta.** O artigo diz que o ENSy "não é o objeto de estudo, mas o instrumento", e ao mesmo tempo o título e a contribuição 3 o apresentam como contribuição. O probing com vizinhos verdadeiros, falsos e ausentes e a coloração por ponto de uma medida de qualidade já existem na literatura de visual analytics de projeções, por exemplo em Martins et al. (2014), que trata explicitamente de "finding false and missing neighbors" em projeções 2D e 3D e da dependência desses erros em relação ao algoritmo e aos parâmetros. Não há seção de trabalhos relacionados no artigo. O que é novo: a decomposição B_NX,i? a integração? a aplicação a input embeddings? a interoperabilidade com o TF Projector?

**Trecho que motiva.**
- `DOCS.tex` l. 40 a 41 (título: "An Interactive Instrument for Measuring...").
- l. 101 a 106: "ENSy addresses this gap. It is not the object of study of the thesis but the instrument that produces its evidence".
- l. 135 a 138: contribuição 3, "An interactive instrument: a WebGL viewer with a reference-partition colouring, a behaviour map of B_NX,i(K) and neighbourhood probing".
- Seção 2 (l. 145 a 343) é só "Background" de métodos; nenhuma ferramenta de diagnóstico de projeção é citada além do TF Embedding Projector (l. 577, 642).

**Boa resposta.** Reconhecer a linha anterior (Martins et al. 2014; Nonato e Aupetit, já citado como r3, é um survey que cobre essas técnicas de "layout enrichment") e delimitar a novidade com precisão. Por exemplo: (1) a decomposição exata B_NX,i com média igual a B_NX, testada, como camada visual, coisa que não aparece nas fontes citadas; (2) o pipeline reprodutível integrado ao visualizador (os números da tela vêm do mesmo código das tabelas); (3) ida e volta com o TF Projector medindo layouts externos; (4) a aplicação a input embeddings de quatro LMs. Ideal: acrescentar uma subseção curta "Related tools" com 3 ou 4 referências e uma tabela comparando ENSy, TF Projector, ZADU e Martins et al. por recurso (métricas por ponto, 3D, probing, reprodutibilidade, importação externa).

**Fontes (abertas).**
- Martins, Coimbra, Minghim, Telea, "Visual analysis of dimensionality reduction quality for parameterized projections", *Computers & Graphics* 41:26 a 42, 2014, doi:10.1016/j.cag.2014.01.006: https://research.ucc.ie/en/publications/visual-analysis-of-dimensionality-reduction-quality-for-parameter/
- Jeon et al., ZADU (r26), lista medidas locais, de cluster e globais implementadas: https://arxiv.org/abs/2308.00282

---

### P2. Onde está a avaliação da ferramenta interativa? E por que 3D, se a literatura empírica indica que 3D interativo raramente ajuda? (b) [alta]

**Pergunta.** Não há estudo com usuários, nem teste de usabilidade, nem estudo de caso com um analista externo, nem sequer um relato estruturado de uso. Os critérios de aceite do TEST_PLAN para a interface (UI-1 a UI-7, OBJ-1, OBJ-4) são funcionais ("carrega sem erro", "a câmera se move"), não de eficácia. Como o senhor sabe que o behaviour map e o probing ajudam alguém a não ser enganado por uma projeção, que é a motivação declarada na introdução? E qual foi a justificativa para 3D com voo 6-DOF, dado que Sedlmair, Munzner e Tory (2013) concluem que 2D costuma ser "good enough" e que 3D interativo "rarely helps but often hurts in terms of poorer class separation and usability"?

**Trecho que motiva.**
- `DOCS.tex` l. 96 a 99: "Without measuring these distortions, a reader cannot tell which visual clusters belong to the model and which were created by the projection." (motivação centrada no leitor humano).
- l. 626 a 640 (voo 6-DOF, três câmeras, minimapa, gamepad): só descrição, sem avaliação.
- `TEST_PLAN.md` l. 48 e 51 (OBJ-1 e OBJ-4, tipo MAN, critério funcional).
- Busca no `.tex` por "usab", "user stud", "participant": zero ocorrências.

**Boa resposta.** Admitir que a ferramenta não foi avaliada com usuários e escolher uma de duas saídas honestas: (1) rebaixar a contribuição 3 para "instrumento de inspeção usado pelo autor para produzir e auditar a evidência", com as métricas calculadas sem interface (o que é verdade: `ensy.experiment` não depende do frontend); ou (2) fazer, antes da versão final, uma avaliação pequena e bem desenhada, por exemplo 5 a 8 participantes com tarefas definidas ("qual destes agrupamentos é artefato da projeção?") com e sem as camadas de diagnóstico, mais o SUS ao final. Enquadrar no modelo aninhado de Munzner: o trabalho valida bem os níveis de algoritmo e de codificação (métricas testadas), mas não o nível de tarefa e domínio. Para o 3D, justificar com o fato de as métricas serem calculadas em 3D e de o artigo reportar também a projeção 2D (ver P8), ou declarar o 3D como escolha não validada.

**Fontes (abertas).**
- Sedlmair, Munzner, Tory, "Empirical Guidance on Scatterplot and Dimension Reduction Technique Choices", IEEE TVCG (InfoVis 2013): https://www.tableau.com/research/publications/empirical-guidance-scatterplot-and-dimension-reduction-technique-choices
- Munzner, "A Nested Model for Visualization Design and Validation", IEEE TVCG 15(6):921 a 928, 2009: https://www.cs.ubc.ca/labs/imager/tr/2009/NestedModel/
- Brooke, "SUS: A Retrospective" (origem do SUS; cita Tullis e Stetson 2004: resultados confiáveis com cerca de 8 a 12 usuários): https://uxpa.org/?p=3799

---

### P3. O que "reproduzível" significa neste trabalho, e as afirmações do artigo sobre o pipeline são verdadeiras para os números publicados? (a) [alta]

**Pergunta.** Pela terminologia da ACM, há repetibilidade (mesma equipe, mesmo sistema), reprodutibilidade (outra equipe, mesmos artefatos) e replicabilidade (outra equipe, outro sistema). Em qual nível o ENSy está, e com que precisão? Quatro inconsistências concretas:
1. Os números canônicos vêm do commit `62263974` ("ci: fix OpenBLAS kernel family"), **anterior** ao commit `c0df84a` ("fix: pin threads for stochastic projections"). O artigo diz "The pipeline now fixes both [...] and records them with every result", mas o `environment` dos três JSON canônicos não tem os campos `projection_threads` nem `kernel_env` (que `experiment.py` l. 82 a 83 grava hoje), e registra um pool OpenMP com `num_threads: 2` ao lado de outro com 4, além de duas cópias de OpenBLAS (0.3.27 e 0.3.28). Ou seja: os números publicados não foram produzidos pelo pipeline descrito.
2. "Bit for bit" (Apêndice A, passo 4) e "exactly" contra o próprio AUDIT: duas execuções no mesmo modelo de CPU diferem em 1,1·10⁻⁶; o i9 difere do canônico em 2,1·10⁻⁶ no Isomap, enquanto a l. 996 diz que Isomap "reproduce[s] exactly everywhere".
3. O passo de comparação do CI chama `ensy.compare` **sem `--strict`**, logo nunca falha: o workflow fica verde com UMAP diferindo em 0,07. As medidas da sensibilidade não são comparadas, e `tests/test_quality.py`, `test_projector.py` e `test_projection_threads.py` não fazem parte da "validation suite" do CI.
4. "Library defaults are written out so that results do not depend on the installed version's defaults": não vale para UMAP (`n_epochs`, `init`, `learning_rate`, `negative_sample_rate` etc. não estão em `PARAMS`) nem para Isomap (`eigen_solver='auto'` resolve para ARPACK com vetor inicial não semeado).

Além disso, as capturas de tela do artigo foram feitas em outubro num Windows, e o próprio texto admite que os valores visíveis nos painéis de t-SNE e UMAP podem não bater com as tabelas.

**Trecho que motiva.**
- `DOCS.tex` l. 130 a 134 (contribuição 2: "a continuous-integration run that rebuilds the dataset and reproduces the results"); l. 449 a 451 (defaults); l. 498 a 503 ("compares its numbers with the committed results"); l. 547 a 552 (capturas); l. 996 ("reproduce exactly everywhere"); l. 1009 a 1011 ("now fixes both [...] and records them with every result"); l. 1065 a 1067 ("match bit for bit").
- Rodapé das Tabelas IV, V e VI: "commit 62263974".
- `.github/workflows/experiment.yml` l. 69 a 70 (suíte do CI) e l. 94 a 103 (compare sem `--strict`); `ensy/compare.py` l. 72 a 73.
- `docs/AUDIT.md` l. 164 (1,1·10⁻⁶ na repetição), l. 213 (Isomap ≤ 2,1·10⁻⁶), l. 334 (capturas pendentes).
- `ensy/projection.py` l. 77 a 79 (UMAP e Isomap com poucos parâmetros explícitos).

**Boa resposta.** Definir o nível com precisão: repetibilidade bit a bit para t-SNE e UMAP só no mesmo stack de software, kernels e threads, em CPU sem AVX-512; reprodutibilidade dentro de uma tolerância declarada (por exemplo 10⁻⁵ nas métricas) para PCA e Isomap em qualquer plataforma; replicabilidade não reivindicada. Corrigir os itens: (1) reexecutar a matriz canônica no commit atual (ou mostrar que a execução 51210234106 do workflow de figuras, já com o código atual, bateu a 10⁻⁶) e regerar os JSON com `projection_threads`; (2) trocar "bit for bit" por "to 10⁻⁶"; (3) `--strict` no CI para PCA, PCA-NC e Isomap, e para t-SNE quando o runner não tiver AVX-512; incluir `test_quality.py` na suíte; (4) escrever todos os parâmetros do UMAP e o `eigen_solver` do Isomap; (5) regerar as capturas.

**Fontes (abertas).**
- ACM, "Artifact Review and Badging" (definições de repeatability, reproducibility, replicability): https://www.acm.org/publications/policies/artifact-review-and-badging-current
- Documentação do UMAP sobre reprodutibilidade (a compatibilidade com a série 0.5.x vale "provided that the platform and dependency versions are the same"; cita Numba, NumPy e seu BLAS, SciPy, scikit-learn e PyNNDescent): https://umap-learn.readthedocs.io/en/latest/reproducibility.html

---

### P4. As conclusões de H1 e H2 resistem à variação que o próprio senhor mediu (entre sementes e entre plataformas)? (a) [alta]

**Pergunta.** Todo o esforço de reprodutibilidade garante a exatidão de **uma** semente (42). Mas:
- O artigo diz que a mudança entre plataformas foi "comparable to the seed-to-seed spread". Rodei `ensy.compare` contra a execução 51204333839 (AVX-512, já com threads e kernels fixos): no UMAP do Qwen, B_NX(10) muda 0,0365, contra uma **amplitude** de 0,0119 entre as cinco sementes (desvio 0,0046). É três vezes a amplitude, não "comparável".
- Nas medidas do escopo a sensibilidade é muito maior e não aparece no artigo: o JSON de sensibilidade dá, para r_dens(10), Gemma t-SNE p30 0,468 ± 0,164 e GPT-2 t-SNE p5 0,379 ± 0,136; para DB, BERT t-SNE p30 2,302 ± 0,420 e Gemma t-SNE p30 1,456 ± 0,101.
- A H1 usa "in Gemma 2, Isomap's [density correlation] is 0.01 higher" que a do t-SNE p30, cujo desvio entre sementes é 0,164. Na execução 51197014634 (kernels SkylakeX) essa ordem se inverte (t-SNE p30 passa a ser o maior nos quatro modelos) e r_dens do GPT-2 t-SNE p5 vai de 0,28 para 0,52.
- A H2 usa "t-SNE at perplexity 30 has a higher (worse) DB than PCA in three of the four models": no Gemma, PCA 1,409 contra t-SNE p30 1,345 (semente 42), mas a média entre sementes é 1,456 ± 0,101; na execução SkylakeX o valor é 1,564, e a frase viraria "quatro de quatro".

O protocolo (l. 493 a 494) diz que H3 seria lida "against the seed-to-seed spread". Por que H1 e H2 não?

**Trecho que motiva.**
- `DOCS.tex` l. 923 a 941 (H1 a H3 por partes); l. 999 a 1001 ("changed their metrics by up to 0.05, an amount comparable to the seed-to-seed spread"); Tabela VII (l. 829 a 854), que mostra M_T, B_NX, s e ρ_D, mas omite DB, SNS e r_dens, cujos desvios estão no JSON.
- `results/sensitivity_c2416895b599.json`, campo `quality` de cada configuração.

**Boa resposta.** Reconhecer que as afirmações ordinais de H1 e H2 que dependem de diferenças menores que um desvio entre sementes não são sustentadas; reescrevê-las com médias e desvios (ou amplitudes) das cinco sementes; acrescentar DB, SNS e r_dens à Tabela VII; e corrigir a frase "comparable to the seed-to-seed spread" com os números. A conclusão qualitativa de H1 ("nenhuma técnica é a melhor em tudo") provavelmente continua de pé; a de H3 também (UMAP SNS 0,456 ± 0,013 contra t-SNE p30 0,351 ± 0,009 no GPT-2, por exemplo). O ponto de engenharia: reprodutibilidade bit a bit de uma semente não substitui a quantificação da variância, como o próprio artigo diz na l. 1031 a 1032.

**Fonte.** Não aplicável (os números são do próprio repositório; comando declarado na seção "O que eu rodei").

---

### P5. A limitação do UMAP em AVX-512: qual é a hipótese de causa, e por que fixar 4 threads para um UMAP que, com semente fixa, já otimiza o layout numa thread só? (b) [média alta]

**Pergunta.** O artigo e o AUDIT registram o que foi tentado (kernels OpenBLAS, `NUMBA_CPU_NAME`, `NPY_DISABLE_CPU_FEATURES`) e que a causa "was not isolated". A documentação do UMAP diz que, com `random_state` fixo, a otimização do layout é single threaded. Então o que exatamente o `N_THREADS = 4` controla no UMAP? E qual etapa diverge: o grafo de k vizinhos aproximado (PyNNDescent), a inicialização espectral (autovetores, com BLAS e ARPACK) ou as épocas de SGD (código Numba)? O senhor comparou os intermediários?

**Trecho que motiva.**
- `DOCS.tex` l. 1016 a 1023 ("fixing the instruction set for which Numba compiles UMAP did not remove the difference. Its remaining cause was not isolated").
- `ensy/projection.py` l. 82 a 89 (comentário justifica 4 threads com o t-SNE) e l. 142 a 150 (o mesmo limite aplicado ao UMAP).
- `docs/AUDIT.md` l. 186 a 200.

**Boa resposta.** Uma estratégia de bissecção, não mais variáveis de ambiente: rodar o UMAP por etapas nas duas CPUs e comparar (1) o grafo k-NN (índices e pesos), (2) o embedding inicial, (3) o embedding após N épocas. Se o grafo divergir, testar com vizinhos exatos pré-computados (`precomputed_knn` ou matriz de distâncias), que elimina o PyNNDescent; se divergir só no SGD, a suspeita é aritmética de ponto flutuante dependente de vetorização no código compilado. Isso é hipótese a testar, não conclusão. Sobre as threads, a resposta honesta é que no UMAP elas afetam BLAS e o PyNNDescent, não o laço de SGD, e o comentário do código deveria dizer isso. Alternativa defensável: declarar UMAP como "reprodutível em distribuição" e reportar média e desvio entre sementes como estimativa principal, ficando a semente 42 apenas como exemplo visual.

**Fonte (aberta).** https://umap-learn.readthedocs.io/en/latest/reproducibility.html (trecho: "a fixed `random_state` makes layout optimization single threaded so that its immediate updates remain reproducible"). Observação: a página aberta é a versão atual da documentação; não verifiquei se o texto é idêntico para a 0.5.7.

---

### P6. A implementação do co-ranking foi validada contra uma implementação independente em tudo, ou só em M_T e M_C? (b) [média]

**Pergunta.** O resumo e a contribuição 1 dizem "validated against an independent library". Lendo `tests/test_coranking.py`, só M_T e M_C são comparados com código de terceiros (`sklearn.manifold.trustworthiness`). Q_NX é conferido contra uma segunda definição escrita pelo próprio autor; B_NX, B_TC e B_NX,i são conferidos contra casos sintéticos construídos pelo próprio autor e contra uma âncora de sinal. Isso é verificação interna, não validação independente. Por que não comparar Q_NX e R_NX com um pacote existente, por exemplo o pacote R `coRanking`? E como fica o empate de ranks no espaço projetado (desempate por índice), que pode importar em layouts com pontos coincidentes ou importados do TF Projector?

**Trecho que motiva.**
- `DOCS.tex` l. 63 a 64 ("validated against an independent library and synthetic rank permutations"); l. 121 a 126; l. 510 a 532.
- `tests/test_coranking.py` l. 81 a 86 (único teste contra biblioteca externa) e l. 89 a 100 (Q_NX contra definição própria).

**Boa resposta.** Precisar a redação: "M_T e M_C idênticos a uma biblioteca independente; Q_NX, B_NX e B_NX,i verificados contra a definição de Lee e Verleysen por permutações sintéticas e uma âncora de sinal". Citar que eu (examinador) recalculei M_T, Q_NX e B_NX para os quatro PCA com código independente e bateu em 6 casas, o que reforça, mas não substitui, um teste versionado contra pacote externo. Para empates: medir quantos empates existem nos 20 layouts (provavelmente zero em float64) e declarar.

**Fonte (aberta).** Pacote `coRanking` (R): "An implementation of the Co-Ranking matrix and derived methods to assess the quality of dimensionality reductions": https://github.com/gdkrmr/coRanking (não verifiquei a lista de funções; a página não a mostra).

---

### P7. Qual é a natureza e a cobertura dos testes? O frontend, que tem a maior parte do código, tem algum teste? (b) [média]

**Pergunta.** O backend científico tem testes bons e rápidos. Mas:
- O frontend tem cerca de 5.300 linhas TypeScript (só `SpaceVisualizer.tsx` tem 2.878) e nenhum teste unitário; a verificação é `tsc --noEmit`. Funções que carregam semântica científica foram reimplementadas em TypeScript e não são testadas: `probeSets` (`src/types.ts` l. 128 a 139) duplica `coranking.neighbourhood_probe`; `heatStep` e `heatScale` (`SpaceVisualizer.tsx` l. 67 a 73) definem o arredondamento e o teto ±0,3 descritos no artigo.
- `tests/test_api.py` faz `pytest.skip` quando o servidor não responde (l. 37 a 38), então "passou" pode significar "não rodou"; ainda há testes herdados do template (`test_embedding_dim_is_896`, cabeçalho "SMVV").
- `docs/check_gamepad.py` tem verificações dependentes de tempo que falharam sob carga (AUDIT l. 317).
- Não há medida de cobertura em nenhuma camada.

**Trecho que motiva.** `DOCS.tex` l. 589 a 603 (regras do behaviour map e do probing, implementadas só no cliente); `docs/TEST_PLAN.md` l. 32 (AUT-7: "zero erros" de tipagem como critério); `docs/AUDIT.md` l. 317.

**Boa resposta.** Separar o que é ciência (testado, com oráculos) do que é interface (verificado manualmente). Assumir a lacuna e propor o mínimo: testes unitários com Vitest para `probeSets`, `heatStep` e a transformação de similaridade da l. 568 a 571 (oráculo: as listas e os valores do backend); um teste de contrato que confira que `/api/projection` devolve os mesmos números de `results/main_*.json` para as configurações determinísticas; `--cov` no pytest para reportar cobertura; tornar os testes que dependem do servidor explícitos (falhar, não pular, quando marcados como `api`).

**Fonte.** Não aplicável.

---

### P8. A "renderização fiel" é fiel ao quê? O que o usuário vê é uma segunda projeção, não medida. (a) [média]

**Pergunta.** A l. 568 a 571 diz que a transformação de similaridade "preserves all ratios of distances". Isso vale no espaço 3D do mundo, mas a tela é uma projeção perspectiva 3D para 2D, com névoa dependente da profundidade e rótulos colocados só onde não colidem, mais próximos primeiro. Essa segunda redução cria intrusões próprias (a l. 795 a 797 até admite: "points that look close may be apart in depth") e não é medida. Além disso, `experiment.py` calcula a Silhouette numa projeção 2D genuína ("the scope document's setting", l. 110 a 111), o JSON a contém (`silhouette_projected_2d`), o README diz que ela é reportada, mas o artigo não a reporta. Por que o 3D é o caso principal se o documento de escopo previa 2D?

**Trecho que motiva.** `DOCS.tex` l. 566 a 582 ("Faithful rendering"); l. 795 a 797; Tabela de API l. 1123 a 1124 ("a 2D value on request"); `ensy/experiment.py` l. 110 a 121; `README.md` l. 192.

**Boa resposta.** Renomear a seção para algo como "Undistorted placement" e dizer que a fidelidade é do posicionamento 3D, não da imagem; reportar a Silhouette 2D (e idealmente as métricas de co-ranking da projeção 2D) numa tabela suplementar, já que está calculada; justificar o 3D como escolha de inspeção, citando o resultado de Sedlmair et al. (P2) como limitação.

**Fonte (aberta).** Sedlmair, Munzner, Tory 2013 (link em P2).

---

### P9. Desempenho: o único FPS medido é de renderização por software. O ENSy é interativo na máquina de apresentação? E até que N ele escala? (b) [média]

**Pergunta.** O AUDIT mede 3,7 a 8,7 FPS depois das correções, com WebGL em software ("o WSL não expõe o driver D3D12 ao Mesa"), e marca "A medir: FPS na máquina de apresentação, com GPU". O artigo, que vende um visualizador interativo com voo 6-DOF e "live profiling" (legenda da Fig. 1), não reporta nenhum número de desempenho. Ainda: o servidor limita importações a 3.000 pontos (`EXT_MAX_POINTS`, porque o co-ranking é N × N), limite que não aparece no artigo; a afirmação "about 0.25 s per projection" não tem benchmark versionado; e há uma inconsistência sobre o renderizador (TEST_PLAN l. 158 fala em SwiftShader, `bench_frontend.py` l. 40 a 42 diz que cai no llvmpipe do Mesa).

**Trecho que motiva.** `DOCS.tex` l. 543 a 546 ("about 0.25 s per projection"), l. 557 a 562 (legenda da Fig. 1), l. 572 a 574 ("one draw call for the cloud regardless of N"); `docs/AUDIT.md` l. 248 a 266 e l. 332; `app.py` l. 58 e l. 369 a 371.

**Boa resposta.** Rodar `docs/bench_frontend.py` com GPU antes da defesa e reportar FPS mediano e percentil 5, com hardware e navegador, numa tabela pequena (ou num apêndice); explicar que "one draw call regardless of N" vale para os pontos, mas que o custo dos rótulos (canvas 2D por quadro, até 450 rótulos) e do co-ranking (memória O(N²): para N = 3.000, cada matriz de ranks int64 tem cerca de 72 MB) define o limite prático; declarar o limite de 3.000 no artigo; uniformizar o nome do renderizador por software.

**Fonte.** Não aplicável (números do próprio repositório).

---

### P10. Qual é o propósito científico do controle por gamepad, e por que ele está documentado no artigo se só foi testado com um controle simulado? (b) [média baixa]

**Pergunta.** O apêndice D descreve o mapeamento do DualShock 4 como funcionalidade estabelecida. O próprio README diz "Physical tests are pending". `docs/check_gamepad.py` substitui `navigator.getGamepads` por um objeto JavaScript que já declara `mapping: 'standard'`; portanto ele testa a lógica do ENSy, mas não testa a premissa central do apêndice, que é o navegador aplicar o layout padrão ao DS4 por USB e Bluetooth. A especificação W3C diz que o remapeamento é RECOMMENDED, não obrigatório. Que pergunta de pesquisa o gamepad ajuda a responder?

**Trecho que motiva.** `DOCS.tex` l. 635 a 638 e l. 1160 a 1183 ("which Chromium-based browsers apply to the Sony DualShock 4 over USB and Bluetooth"); `README.md` l. 270; `docs/check_gamepad.py` l. 8 a 11 e l. 30 a 35; `docs/AUDIT.md` l. 349 a 351 ("Não verificado com o controle físico").

**Boa resposta.** Assumir que o gamepad é um recurso de apresentação, não de pesquisa, e que por isso cabe no README e não no artigo (ou num apêndice marcado como "não verificado em hardware"). Antes da defesa, executar GP-1 a GP-11 por USB e Bluetooth no Chrome e registrar o resultado no AUDIT; se não der, retirar do apêndice a afirmação sobre o que o Chromium faz, ou citar a fonte que a sustente.

**Fonte (aberta).** W3C Gamepad, seção de mapeamento padrão ("it is RECOMMENDED that it be remapped to a canonical ordering when possible"; a API não expõe tipo de conexão): https://www.w3.org/TR/gamepad/

---

### P11. O behaviour map é "colour-blind-safe", mas o probing usa verde e vermelho. Foi verificado? (c) [baixa]

**Pergunta.** A l. 591 a 592 descreve a paleta divergente do behaviour map como segura para daltônicos (ColorBrewer RdBu, de fato adequada). O probing, porém, distingue vizinhos verdadeiros e falsos por verde `#16a34a` e vermelho `#dc2626` (`SpaceVisualizer.tsx` l. 58 a 60), justamente o par mais problemático para protanopes e deuteranopes. Foi testado com simulador de daltonismo?

**Trecho que motiva.** `DOCS.tex` l. 599 a 603 e legenda da Fig. 3 (l. 619 a 622); `src/components/SpaceVisualizer.tsx` l. 58 a 61.

**Boa resposta.** Reconhecer; trocar por um par da paleta de Okabe e Ito (por exemplo verde azulado e vermelhão) ou acrescentar uma codificação redundante (forma ou contorno) para "falso"; conferir num simulador e declarar. Não verifiquei se o contraste de luminância entre os dois tons atuais basta; essa é a pergunta.

**Fonte (aberta).** Okabe e Ito, "Color Universal Design" (vermelho e verde de brilho semelhante são difíceis para protanopes e deuteranopes; recomenda vermelhão e verde azulado): https://jfly.uni-koeln.de/color/

---

### P12. Escopo: o que ficou de fora, e o que deveria ter ficado de fora? (d) [baixa]

**Pergunta.** Em uma frase cada: por que embeddings contextuais, a projeção 2D, a avaliação com usuários e o empacotamento desktop ficaram fora; e, no sentido inverso, por que a nota teórica sobre espaços de Hilbert complexos (seção VI A, sem nada implementado ou medido) e o gamepad ficaram dentro de um artigo de 17 páginas? Pequenas inconsistências de identificação: `package.json` diz versão 1.0.0, o artigo 2.2.0; o README cita o escopo com o nome antigo "Semantic Manifold Vector Visualizer", que persiste em `tests/conftest.py` e `tests/test_api.py`.

**Trecho que motiva.** `DOCS.tex` l. 953 a 981 (nota teórica) e l. 983 a 1034 (limitações); `README.md` l. 71 a 77 (escopo); `docs/AUDIT.md` l. 52 a 55 e l. 335; `package.json` campo `version`.

**Boa resposta.** Ligar cada exclusão a uma decisão de método (contextual: exigiria escolher camada, contexto e pooling, l. 150 a 153; distribuição desktop: não objetivo do plano v2.1.2) e admitir que a nota teórica atende ao documento de escopo, não à pergunta de pesquisa, e que poderia ir para um apêndice. Alinhar a versão e o nome em todos os artefatos.

**Fonte.** Não aplicável.

---

## Resumo das prioridades

| # | Tema | Tipo | Prioridade |
|---|---|---|---|
| P1 | Novidade da contribuição de engenharia, sem trabalhos relacionados | (b) | alta |
| P2 | Nenhuma avaliação da ferramenta interativa; justificativa do 3D | (b) | alta |
| P3 | "Reproduzível": números de commit anterior à fixação de threads, campos não registrados, CI que não reprova, "bit a bit" contra 10⁻⁶, defaults não escritos | (a) | alta |
| P4 | H1 e H2 apoiadas em diferenças menores que a variância entre sementes e plataformas | (a) | alta |
| P5 | Causa do UMAP em AVX-512; papel das threads no UMAP | (b) | média alta |
| P6 | "Validado contra biblioteca independente" vale só para M_T e M_C | (b) | média |
| P7 | Frontend sem testes; testes que pulam em silêncio; sem cobertura | (b) | média |
| P8 | "Renderização fiel" e a segunda projeção 3D para 2D; Silhouette 2D calculada e não reportada | (a) | média |
| P9 | FPS só em software, ausente do artigo; limite de N não declarado | (b) | média |
| P10 | Gamepad sem teste físico e sem propósito científico declarado | (b) | média baixa |
| P11 | Probing em verde e vermelho | (c) | baixa |
| P12 | Escopo e consistência de versão e nome | (d) | baixa |
