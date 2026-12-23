# Relatório de auditoria e consolidação: ENSy v2.2.0

Auditoria técnica, científica e documental feita em 22 de dezembro de 2026, na
branch `dev`. Compara o projeto com o **documento de escopo aprovado**
("Geometric Analysis of Embedding Spaces Through Dimensionality Reduction"),
com o plano de implementação v2.1.2/v2.1.3 (`docs/notes/`) e com o próprio
código.

Convenção de estado: **OK** = implementado e verificado; **CORRIGIDO** = havia
defeito, corrigido nesta etapa; **NOVO** = faltava, implementado nesta etapa;
**PENDENTE** = depende de algo fora do nosso controle (hardware, login), com o
motivo declarado.

---

## 1. Resumo

| Área | Situação antes | O que mudou |
|---|---|---|
| Objetivos do escopo | 3 das 4 métricas do quadro de avaliação (escopo, 5.3) **não existiam**: Davies-Bouldin, densidade local, estrutura global (stress / correlação de distâncias). Sem elas, a parte H3 da hipótese não era testável | Implementadas em `ensy/quality.py`, com testes, na API, no painel, nos resultados e no artigo |
| Hipótese do escopo | Ausente do artigo | Declarada (H1–H3), com o critério de cada parte fixado no protocolo, e discutida contra os dados |
| Discussão teórica (escopo, 6.1) | Ausente do artigo | Seção teórica sobre espaços de Hilbert reais e complexos, com as 5 fontes do escopo verificadas |
| Lentidão do visualizador | O `App` re-renderizava a árvore React inteira a cada frame; rótulos redesenhados como texto a cada frame; shaders recompilados ao voar | 3 correções; ~6× mais quadros e layout 5–9× menor na mesma máquina (seção 6) |
| Gamepad (DualShock 4) | Controle parado travava o teclado; sem tratamento de mapeamento não padrão; um único controle lido sem critério | Módulo `src/gamepad.ts`; 16/16 verificações com controle simulado; testes físicos USB/BT pendentes |
| Reprodutibilidade | O CI "canônico" usava `ubuntu-latest` e dependências transitivas soltas; uma reexecução em dezembro deu t-SNE/UMAP diferentes em até 0,05 | Imagem, Python e dependências transitivas fixados; CPU e kernels BLAS registrados em cada resultado |
| README | Desatualizado (3 modelos, tabela de status dizendo "pendente" para tudo que já existia, links quebrados, `T` "planejado") | Reescrito por inteiro como documentação técnica; GIF e figuras comparativas |
| Artigo (LaTeX) | Coerente no essencial; faltavam as métricas, a hipótese, a seção teórica e o controle por gamepad; uma afirmação frágil; erro de digitação na forma " run" | Revisado (seção 5) |

---

## 2. Objetivos revisados e matriz de rastreabilidade

Objetivo geral (escopo, 1.5): analisar quantitativa e qualitativamente como as
principais técnicas de projeção influenciam a interpretação geométrica de
espaços semânticos de modelos de linguagem.

| Objetivo / requisito | Funcionalidade | Algoritmo ou procedimento | Implementação | Estado | Critério de verificação |
|---|---|---|---|---|---|
| **O1** Plataforma de visual analytics (escopo: "Semantic Manifold Vector Visualizer"; hoje ENSy) | Visualizador 3D, camadas de cor, inspetor, links profundos | WebGL, uma `BufferGeometry`, seleção por retículo | `src/App.tsx`, `src/components/SpaceVisualizer.tsx`, `SidebarLeft/Right.tsx` | OK; desempenho **CORRIGIDO** | TEST_PLAN OBJ-1, UI-1…UI-7 |
| **O2** Comparar PCA, t-SNE, UMAP, Isomap por confiança e continuidade | Curvas M_T(K), M_C(K) para K = 1…50; painel; matriz 4 × 5 | Matriz de co-ranking (Lee & Verleysen, 2009); T&C (Venna & Kaski, 2001) | `ensy/coranking.py` (`metrics_from_q`), `ensy/experiment.py` | OK | AUT-1 (igual ao `sklearn.manifold.trustworthiness` a 1e-12); OBJ-2 |
| **O3** Avaliar a preservação dos agrupamentos | Silhouette e Davies-Bouldin da partição de referência, no espaço original e em cada projeção | Rousseeuw (1987); Davies & Bouldin (1979) | `experiment.silhouette`, `quality.davies_bouldin` | Silhouette OK; DB **NOVO** | AUT-2 (`test_davies_bouldin_matches_definition`); OBJ-3 |
| **O4** Diagnosticar falsos vizinhos e vizinhos ausentes | Probing (verde/vermelho/azul); mapa de comportamento B_NX,i | Conjuntos T_K, F_K, M_K; decomposição por ponto de B_NX | `coranking.neighbourhood_probe`, `coranking.local_b_nx`, camadas em `SpaceVisualizer` | OK | AUT-1 (média de B_NX,i = B_NX a 1e-12); OBJ-4 |
| R1a Vizinhança | idem O2 | idem | idem | OK | idem |
| R1b Separação de clusters | idem O3 | idem | idem | **NOVO** (DB) | idem |
| R1c Densidade local (escopo: "Local Density Estimation", UMAP) | r_dens(K) por projeção | Raio local de Narayan, Berger & Cho (2021), pesos uniformes nos K vizinhos; correlação de Pearson dos logaritmos | `quality.local_radius`, `quality.local_density` | **NOVO** | AUT-2 (`test_density_*`) |
| R1d Estrutura global (escopo: "Stress / correlação de distâncias", Isomap, PCA) | SNS e ρ_D por projeção | Stress normalizado por escala (Smelser, Miller & Kobourov, 2024); Spearman das distâncias (ZADU) | `quality.scale_normalised_stress`, `quality.global_structure` | **NOVO** | AUT-2 (`test_optimal_alpha_*`, `test_isometry_is_perfect`) |
| R2 Isomap: filtrar componentes desconexas | Só a componente gigante é projetada; palavras removidas listadas | Tenenbaum et al. (2000), nota 19 | `projection.project` (ramo `isomap`) | OK; mensagem da interface **CORRIGIDA** (dizia que o scikit-learn "ligava" componentes) | `test_isomap_keeps_only_giant_component` |
| R3 Protocolo reprodutível | Dataset com hash, revisões fixadas, parâmetros explícitos, sementes, CI | n/a | `ensy/dataset.py`, `projection.PARAMS`, `.github/workflows/experiment.yml` | **CORRIGIDO** (fixação do runner e das dependências transitivas) | AUT-8; seção 4 |
| Hipótese H1–H3 | n/a | Critérios fixados no protocolo do artigo | `docs/DOCS.tex`, `docs/check_claims.py` | **NOVO** | `check_claims.py` |
| Controle por gamepad (requisito de interação do projeto) | Voo e modo apresentação | API Gamepad, layout padrão W3C | `src/gamepad.ts`, `SpaceVisualizer`, `PresentationRemote` | **CORRIGIDO**; físico **PENDENTE** | `docs/check_gamepad.py`; TEST_PLAN GP-1…GP-13 |

Itens do escopo explicitamente fora do experimento, e assim declarados no
artigo: embeddings contextuais; aplicações (RAG, Quantum ML) e extensões
(dinâmica temporal, alinhamento entre modelos), que o escopo coloca como
trabalhos futuros.

---

## 3. Lacunas encontradas e como foram resolvidas

### 3.1 Científicas

1. **Métricas do escopo ausentes.** O quadro 5.3 do escopo associa a cada
   conceito uma métrica; Davies-Bouldin, densidade local e estrutura global
   não existiam em código nem no artigo. Implementadas com fundamentação
   verificada nas fontes primárias (seção 7). Duas escolhas foram declaradas:
   - o stress é o **normalizado por escala** (SNS), não o de Kruskal cru,
     porque o cru muda com a escala arbitrária de t-SNE/UMAP e permite
     qualquer ordenação dos métodos (Smelser et al., 2024);
   - o raio local usa **pesos uniformes** nos K vizinhos em vez dos pesos de
     kernel do densMAP, para que o mesmo número sirva às quatro técnicas.
2. **Erro de fórmula na fonte do stress.** O preprint (arXiv:2408.07724v2,
   seção 3.2.3) imprime α* com Σ d² (alta dimensão) no denominador; a derivada
   que o próprio texto iguala a zero dá Σ δ² (projeção). O código usa a forma
   derivada e `test_optimal_alpha_minimises_normalised_stress` confirma
   numericamente que ela é o minimizador e a impressa não é.
3. **Hipótese não declarada nem testada.** Agora H1–H3 constam da introdução,
   cada uma com o critério no protocolo, e a discussão diz o que os dados
   apoiam e o que contrariam.
4. **Afirmação frágil no artigo.** "Com perplexidade 30, o sinal de B_TC
   difere entre modelos" não se manteve numa reexecução (os quatro valores
   ficam perto de zero). O texto foi reescrito para dizer o que é robusto.
5. **Seção teórica do escopo ausente** (6.1: espaços de Hilbert, barren
   plateaus, custo de medição, NISQ, não clonagem). Escrita como nota teórica,
   sem experimento, com as 5 fontes verificadas.
6. **Forma de superfície.** O artigo dizia que no Qwen "`run` e `run`" são
   linhas diferentes; a segunda é "`␣run`" (o LaTeX engolia o espaço).

### 3.2 Técnicas

7. **Re-renderização por frame (causa principal da lentidão).** O laço de
   renderização chamava `setCameraCoords` a cada frame, e o React refazia a
   árvore inteira 60 vezes por segundo. A pose agora fica num `ref`; o
   mostrador de X/Y/Z atualiza no máximo a cada 100 ms.
8. **Configurações não eram salvas durante o voo.** O intervalo de "salvar a
   cada segundo" dependia daquele estado e era recriado a cada frame, sem
   nunca disparar. Agora salva ao mudar uma configuração e quando a câmera para.
9. **MathJax varrendo o documento a cada 1,2 s**, sem necessidade (todas as
   fórmulas passam pelo componente `<Tex>`). Removido.
10. **Rótulos redesenhados por frame.** `strokeText` era a função de JavaScript
    mais cara do laço. Cada palavra agora é rasterizada uma vez e reutilizada.
11. **Recompilação de shaders.** A grade adaptativa descartava os materiais a
    cada mudança de zoom, e o three.js recompilava os programas. Materiais
    agora são compartilhados e nunca descartados.
12. **Gamepad parado travava o teclado.** O polling zerava a cada frame as
    flags que W/A/S/D ligam. Estados separados e somados.
13. **Mapeamento não padrão** (por exemplo, Firefox no Windows) era lido com
    índices errados. Agora é detectado, avisado e ignorado.
14. **Dependências de template não usadas** (`@google/genai`, `express`,
    `dotenv`, `motion` etc.). Removidas.
15. **README desatualizado e com links quebrados.** Reescrito.
16. **Mensagem do Isomap** dizia que o scikit-learn ligava componentes; o
    código remove os pontos fora da componente gigante. Corrigida e lista as
    palavras removidas.
17. **Servidor iniciava duas vezes e podia travar.** `uvicorn.run("app:app")`
    importava `app.py` uma segunda vez: o dataset era carregado duas vezes e
    duas threads de aquecimento disputavam a CPU. Agora o objeto é passado
    direto. Além disso, a thread de aquecimento começava na importação do
    módulo e importava extensões C de forma preguiçosa; uma importação dessas
    durante uma chamada ao threadpoolctl em outra thread trava o processo
    (o carregador dinâmico e o GIL esperam um pelo outro). Isso foi observado
    na workstation: a suíte de testes parou para sempre ao importar `app`.
    Agora as extensões são importadas na thread principal antes de qualquer
    outra thread, e o aquecimento só começa quando o servidor é iniciado, não
    na importação.
18. **t-SNE lento e dependente do número de threads.** Numa CPU híbrida de 32
    threads (i9-13900K, a workstation), o t-SNE do Qwen levou 2,2 s com
    `OMP_NUM_THREADS=4` e 62,5 s com 8; um t-SNE de 60 pontos levou 0,87 s e
    37,8 s. Além disso, com semente fixa, o resultado mudava com o número de
    threads (até 21,7 unidades entre 1 e 4 threads de BLAS; 0,38 entre 1 e 4
    de OpenMP). t-SNE e UMAP agora rodam com todos os pools de BLAS e OpenMP
    limitados a 4, o número de núcleos do runner que gera os resultados
    canônicos (`ensy/projection.py`, `N_THREADS`; teste
    `tests/test_projection_threads.py`).
19. **Figuras com valores que não batiam com as tabelas.** As figuras e o GIF
    tinham sido gerados na nuvem desta sessão, num processador com AVX-512; os
    painéis de UMAP (e o B_NX do card) diferiam dos números canônicos. Além
    disso, o card mostrava TeX cru (`M_T`, `B_NX`). Agora: símbolos compostos
    (itálico, subscrito real, `ρ_D`); as posições são calculadas pelo workflow
    *ENSy Figure layouts* num runner sem AVX-512 (execução 51210234106) e o
    script confere cada valor contra `results/main_*.json` (K = 10) antes de
    desenhar, falhando se diferir em mais de 10⁻⁶.

---

## 4. Reprodutibilidade: o que foi encontrado

Reexecutar o workflow canônico em dezembro, com o mesmo código e o mesmo
dataset, deu:

| Configurações | Diferença máxima para os resultados versionados (outubro) |
|---|---|
| PCA, PCA-NC, Isomap (determinísticos) | 0 (exato) |
| t-SNE e UMAP | até 0,05 em M_T, Q_NX, B_NX |

Investigação, uma variável por vez (execuções do workflow *ENSy Experiment*):

| Execução | O que mudou | Diferença para outubro | Diferença para a anterior |
|---|---|---|---|
| 51193247770 | nada (só código novo) | 0,05 | n/a |
| 51195030433 | imagem `ubuntu-24.04`, Python 3.12.14 | 0,05 | n/a |
| 51197014634 | + dependências transitivas fixadas nas versões de outubro (`pynndescent` 0.6.0, `numba` 0.68.0, `threadpoolctl` 3.7.0); registro de CPU | 0,05 | 1,3·10⁻⁶ |
| 51198503602 | + kernels OpenBLAS fixos (`OPENBLAS_CORETYPE=Haswell`) | 0,05 | n/a |
| 51200246207 | repetição da anterior | n/a | **1,1·10⁻⁶** |
| 51204333839 | + 4 threads fixas; caiu num Intel Xeon 8370C (AVX-512) | t-SNE 0; UMAP até 0,07 | n/a |
| 51207008528 | + alvo do Numba fixo (depois revertido); AMD EPYC 9V74 (AVX-512) | t-SNE 0; UMAP até 0,07 | 1,1·10⁻⁶ para a anterior |

Conclusão: as dependências não eram a causa. Duas execuções na mesma CPU
concordam a 10⁻⁶ mesmo com versões transitivas diferentes. Duas escolhas de
hardware mudam uma projeção estocástica com semente fixa:

1. **Os kernels de álgebra linear** que o OpenBLAS escolhe para o processador
   (a execução 51197014634 caiu num AMD EPYC 9V74 com AVX-512, kernels
   "SkylakeX"; as outras, em EPYC 7763, kernels "Haswell").
2. **O número de threads de BLAS e OpenMP**, que muda a ordem das somas
   paralelas. Medido na workstation, t-SNE do Qwen: 1 contra 4 threads de BLAS
   moveu pontos em até 21,7 unidades; 1 contra 4 de OpenMP, 0,38.

O resultado de outubro não registrava a CPU e não pode ser recriado. Ficaram
fixos: imagem e Python, dependências transitivas, kernels Haswell do OpenBLAS
(`ensy/__init__.py` define `OPENBLAS_CORETYPE` ao importar o pacote, em CPUs
x86-64 com AVX2; o workflow o declara também) e 4 threads para t-SNE e UMAP
(`ensy/projection.py`, `N_THREADS`, igual ao número de núcleos do runner); CPU,
kernels e threads ficam registrados em cada resultado.

**Limitação que continua aberta: UMAP em processadores com AVX-512.** As
execuções 51204333839 (Intel Xeon 8370C) e 51207008528 (AMD EPYC 9V74), já com
kernels e threads fixos, deram t-SNE idêntico ao canônico, mas UMAP diferente
em até 0,07 (B_NX do Qwen 0,037; medidas do escopo até 0,074). As duas
execuções com AVX-512 concordam entre si a 10⁻⁶, e o modelo de CPU não é o
que decide: a execução 51210234106 (figuras) caiu noutro EPYC 9V74, sem
AVX-512 exposto pela máquina virtual, e reproduziu o UMAP exatamente. O que
foi testado e não
resolveu: fixar o alvo de compilação do Numba (`NUMBA_CPU_NAME=haswell`, com
e sem `NUMBA_CPU_FEATURES` sem AVX-512) e desligar o despacho AVX-512 do NumPy
(`NPY_DISABLE_CPU_FEATURES`), testados na nuvem desta sessão (Xeon com
AVX-512). A causa restante não foi isolada; o artigo declara que a reprodução
bit a bit do UMAP está estabelecida só para processadores sem AVX-512. Como
os runners do GitHub variam de processador, o passo de comparação do CI
reporta essa diferença quando cai numa máquina com AVX-512.

Os números canônicos do artigo são os da execução 51198503602 (AMD EPYC 7763,
sem AVX-512).

**Reprodução em outro processador sem AVX-512.** Com esses ajustes, a
workstation (Intel Core i9-13900K) refez a matriz principal dos quatro modelos e comparou com a execução canônica (AMD EPYC 7763):

| Configurações | Diferença máxima |
|---|---|
| t-SNE p5, t-SNE p30, UMAP (4 modelos) | 0 (idênticos) |
| PCA | 0 (≤ 2·10⁻¹⁶ nas medidas do escopo) |
| Isomap | ≤ 2,1·10⁻⁶ |

O Gemma 2 também foi refeito depois que a workstation recebeu o token do
Hugging Face: as cinco configurações bateram (máx. 8,4·10⁻⁸, Isomap). Isso
revelou um defeito: o leitor de linhas por intervalo HTTP só lia `HF_TOKEN` do
ambiente e ignorava o token salvo por `hf auth login` (corrigido em
`ensy/models.py`).

Conclusão para o artigo: todas as afirmações quantitativas, exceto uma (item 4
da seção 3), continuaram valendo com os números de dezembro
(`docs/check_claims.py`). Isso reforça o que o artigo já dizia: para métodos
estocásticos, o relato correto é a distribuição sobre sementes, não um valor.

---

## 5. Documento acadêmico (`docs/DOCS.tex`)

Alterações:

- Versão 2.2.0, dezembro de 2026.
- Introdução: pergunta de pesquisa alinhada ao escopo ("estrutura geométrica",
  não só vizinhança), hipótese H1–H3, contribuições.
- Fundamentação: Davies-Bouldin; nova subseção "Global structure and local
  density" com SNS, α*, ρ_D, R_K e r_dens.
- Métodos: protocolo com as novas métricas e o critério de cada hipótese.
- Comparação visual: as 9 capturas em página inteira foram trocadas por 2
  figuras compostas legíveis na impressão (5 projeções do Gemma; UMAP nos 4
  modelos), com alinhamento de Procrustes declarado e sem plano decorativo.
- Resultados e discussão: tabela das métricas do escopo; discussão das
  hipóteses; densidade invertida pelo PCA; afirmação frágil reescrita.
- Nota teórica sobre espaços de Hilbert reais e complexos.
- Apêndices: API completa, tecla `P`, tabela do gamepad.
- Referências r24–r32 (todas verificadas, com DOI ou arXiv).

Compilação: 16 páginas, sem referências ou citações indefinidas (seção 8).

---

## 6. Desempenho

Medido com `docs/bench_frontend.py` na workstation do laboratório (32 núcleos,
RTX 4070 Ti), Chromium sem GPU (o WSL não expõe o driver D3D12 ao Mesa), Qwen 2.5
com UMAP, 3 execuções de 15 s com a câmera voando entre tokens:

| | Original (`production`, 59df94d) | `dev` (correções 7–11) |
|---|---|---|
| Quadros por segundo | 1,3–1,4 | 3,7–8,7 |
| Layout (ms por segundo) | 124–145 | 15–28 |
| Renderizações do `App` por segundo | ≈ 1 por quadro | ≤ 10 (limitado) |

O FPS absoluto é baixo porque o WebGL roda em software nessa máquina; numa
máquina com GPU os números serão outros. A comparação relativa (mesma máquina,
mesmo navegador) é o que importa. Depois das correções, a thread principal
passa a maior parte do tempo ociosa: o gargalo restante nessa máquina é a
rasterização em software, que não existe com GPU.

**A medir:** FPS na máquina de apresentação, com GPU, com o mesmo script.

---

## 7. Fontes bibliográficas

Fontes já usadas no projeto e conferidas contra o código (Lee & Verleysen 2009;
Venna & Kaski 2001, 2006; van der Maaten & Hinton 2008; McInnes et al. 2018;
Tenenbaum et al. 2000; Rousseeuw 1987; Pearson 1901; Hotelling 1933). A revisão
científica anterior (`docs/notes/v2.1.3_revisao_cientifica.md`) já as tinha lido
no texto integral, inclusive pelas fontes do NotebookLM.

**Novas fontes consultadas nesta etapa**, todas com URL pública verificada:

| Referência | Para quê | URL |
|---|---|---|
| Davies & Bouldin (1979), IEEE TPAMI 1(2):224–227 | definição do DB | https://doi.org/10.1109/TPAMI.1979.4766909 |
| Smelser, Miller & Kobourov (2024), BELIV | stress normalizado por escala; α* | https://arxiv.org/abs/2408.07724 |
| Jeon et al. (2023), ZADU, IEEE VIS | ρ de Spearman e SNS como medidas padrão; citado no escopo | https://arxiv.org/abs/2308.00282 |
| Narayan, Berger & Cho (2021), Nat. Biotechnol. 39:765–774 | raio local e correlação de densidade | https://doi.org/10.1038/s41587-020-00801-7 |
| Wang et al. (2019), WWW, pp. 3293–3299 | Semantic Hilbert Space | https://doi.org/10.1145/3308558.3313516 |
| Havlíček et al. (2019), Nature 567:209–212 | estimação de kernel quântico por medições | https://doi.org/10.1038/s41586-019-0980-2 |
| McClean et al. (2018), Nat. Commun. 9:4812 | barren plateaus | https://doi.org/10.1038/s41467-018-07090-4 |
| Preskill (2018), Quantum 2:79 | NISQ, ruído limita o tamanho dos circuitos | https://doi.org/10.22331/q-2018-08-06-79 |
| Wootters & Zurek (1982), Nature 299:802–803 | não clonagem | https://doi.org/10.1038/299802a0 |
| W3C Gamepad, layout padrão | índices dos botões e eixos | https://www.w3.org/TR/gamepad/#remapping |

**NotebookLM.** A conexão com o NotebookLM no notebook do Alex está
configurada, mas a sessão do Google salva pelo `nlm` foi rejeitada pelo serviço
("NotebookLM rejected the credentials extracted from the saved browser
profile"). Até rodar `nlm login --clear`, as fontes do caderno não puderam ser
reconsultadas nesta etapa; as novas afirmações foram conferidas diretamente nas
fontes primárias listadas acima.

---

## 8. Testes executados e resultados

| Teste | Tipo | Onde | Resultado |
|---|---|---|---|
| `tests/test_quality.py` (10) | AUT | nuvem | passou |
| `tests/test_coranking.py` (28) | AUT | nuvem | passou |
| `tests/test_projector.py`, `tests/test_interop_api.py` (16) | AUT | nuvem | passou |
| `npm run lint` (tsc) | AUT | nuvem | zero erros |
| `vite build` | AUT | nuvem e workstation | ok |
| Reprodução local a partir das linhas extraídas | AUT | nuvem | PCA, PCA-NC, Isomap idênticos aos versionados |
| Reprodução da matriz principal em outro processador (4 modelos; Haswell, 4 threads) | AUT | workstation (i9-13900K) | idêntica à execução canônica (máx. 2,1·10⁻⁶) |
| `tests/test_projection_threads.py` (limite externo de threads não vaza) | AUT | nuvem | passou |
| Workflow canônico (CI), 5 execuções | AUT | GitHub Actions | todas verdes (validação, hash do dataset, matriz, ablação, sensibilidade); diferenças na seção 4 |
| Suíte completa `pytest tests` (72, inclui `test_dataset` e `test_models` com Hugging Face) | AUT | workstation | 72 passaram |
| `tests/test_api.py` (servidor no ar, Qwen) | AUT | workstation | 46 passaram |
| `docs/check_gamepad.py` (DualShock 4 simulado) | AUT | workstation | 16/16 com a máquina ociosa. Com o aquecimento antigo ocupando ~25 núcleos (item 18), 4 verificações dependentes de tempo falharam; depois da correção, 16/16 |
| `docs/bench_frontend.py` | AUT | workstation | seção 6 |
| `docs/check_claims.py` (todas as afirmações numéricas do texto, inclusive H1–H3) | AUT | nuvem | 0 falhas com os números canônicos |
| Compilação do artigo (Tectonic) | AUT | workstation | 16 páginas; sem referências indefinidas nem caixas estouradas; só avisos *underfull* cosméticos |

Na nuvem, `tests/test_dataset.py` e `tests/test_models.py` não rodam (o proxy
bloqueia o Hugging Face); na workstation e no CI rodam e passam.

---

## 9. Pendências

| Pendência | Por que está pendente | Como fechar |
|---|---|---|
| Testes físicos do DualShock 4 por USB e Bluetooth (GP-1…GP-13) | precisam do controle | roteiro em `TEST_PLAN.md`, seção 6; ajustar `GAMEPAD_LOOK_SPEED` e `STICK_DEADZONE` se necessário |
| FPS numa máquina com GPU | a workstation não expõe a GPU ao navegador dentro do WSL | `python docs/bench_frontend.py` na máquina de apresentação |
| Reconsulta das fontes no NotebookLM | login do Google expirado | `nlm login --clear` e depois pedir a reconsulta |
| Capturas de tela do artigo (`docs/screenshots/`) | foram feitas em outubro; os valores visíveis nos painéis de t-SNE/UMAP podem diferir dos novos números canônicos | `python docs/capture_screenshots.py` com o servidor e o `HF_TOKEN` |
| Distribuição como aplicativo instalável | pedido novo, fora do escopo aprovado (o plano v2.1.2 listava "sem empacotamento desktop" como não-objetivo) | ver avaliação no relatório final da conversa |

---

## 10. Situação do DualShock 4

- Mapeamento: layout padrão W3C, nomes do DS4 em `src/gamepad.ts`; documentado no
  README (seção 10) e no apêndice do artigo.
- Detecção e identificação: o painel mostra "DualShock 4 (054c:05c4)" ou
  "(054c:09cc)"; sem controle, "sem controle"; mapeamento não padrão, aviso.
- Zona morta radial com reescala (0,18); gatilhos com limiar 0,1.
- Botões por borda de subida: segurar não repete; só um controle é lido.
- Desconexão para o movimento na hora; reconexão volta sem recarregar.
- Teclado e gamepad independentes.
- **Verificado com controle simulado (16/16). Não verificado com o controle
  físico.** A API não informa USB ou Bluetooth, então os dois modos só podem ser
  verificados à mão, com o roteiro do plano de testes.

---

## 10. Banca simulada e revisão por pares (23 de dezembro de 2026)

Três examinadores e três revisores especialistas, simulados por agentes
independentes, arguiram e revisaram a versão 2.2.0. Relatórios:
[`docs/review/RELATORIO_BANCA_SIMULADA.md`](review/RELATORIO_BANCA_SIMULADA.md)
(aprovado com ressalvas, nota 7,7) e
[`docs/review/RELATORIO_REVISAO_PARES.md`](review/RELATORIO_REVISAO_PARES.md)
(revisões maiores). Material bruto em `docs/review/banca/` e
`docs/review/revisores/`.

Mudanças resultantes (versão 2.3.0):

- **Código:** curvas R_NX/B_NX/Q_NX para todo K e AUC em log K
  (`ensy/coranking.py`); pureza 10-NN, separação por postos, hubness,
  correlação de Pearson das distâncias e densidade por Spearman
  (`ensy/quality.py`); descritores do espaço original, controle de
  frequência, linhas de base aleatórias, estabilidade de B_NX sob ruído,
  referência centralizada, comparação pareada entre modelos e arquivo de
  robustez (centralizado, euclidiano, t-SNE exato) (`ensy/experiment.py`);
  parâmetros de UMAP e Isomap escritos por extenso e KL final do t-SNE
  registrado (`ensy/projection.py`); fatos do `config.json` por modelo
  (`ensy/models.py`).
- **CI:** recusa runners com AVX-512, `pipefail`, `--strict --tol 1e-5`,
  compara sensibilidade e robustez, roda toda a suíte Python.
- **Resultados:** execução 51245184233 (AMD EPYC 7763), idêntica à anterior
  em todas as medidas antigas (comparação estrita passou).
- **Artigo:** Resultados e Discussão reescritos; regra de decisão;
  hipóteses H2 e H3 relidas e marcadas como exploratórias; trabalhos
  relacionados; limitações ampliadas; `docs/check_claims.py` reescrito.
- **Figuras:** câmera ortográfica com todos os pontos, Procrustes descrito
  como rotação ou reflexão, paleta Okabe-Ito com traços e marcadores
  distintos, nova figura R_NX(K) e B_NX(K) com faixas de sementes; cores da
  sondagem no frontend também Okabe-Ito.
