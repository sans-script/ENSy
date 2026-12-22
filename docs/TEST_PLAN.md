# ENSy: plano de testes e critérios de validação

Este documento define, para cada objetivo, funcionalidade, algoritmo e mecanismo
de interação, **como** verificar que funciona. Ele não registra resultados: o
que já foi executado, e com qual resultado, está no relatório de auditoria
([`AUDIT.md`](AUDIT.md), seção 7).

Cada teste tem um tipo:

| Tipo | Significado |
|---|---|
| **INS** | Inspeção de código ou de documento. Não executa nada. |
| **AUT** | Teste automatizado (Pytest ou script). Reproduzível por comando. |
| **MAN** | Teste manual na interface, com navegador. |
| **HW** | Depende de hardware físico (DualShock 4). |

Comandos assumem a raiz do repositório e o ambiente virtual em `.venv/`
(`.venv\Scripts\python` no Windows, `.venv/bin/python` no Linux).

---

## 1. Suítes automatizadas

| ID | O que | Pré-condições | Comando | Critério de aprovação |
|---|---|---|---|---|
| AUT-1 | Co-ranking: Q, M_T, M_C, Q_NX, B_NX, B_NX,i, sinal, consistência local/global | nenhuma | `pytest tests/test_coranking.py -p no:playwright` | todos passam |
| AUT-2 | Métricas do escopo: Davies-Bouldin, stress normalizado por escala, correlação de distâncias, densidade local | nenhuma | `pytest tests/test_quality.py -p no:playwright` | todos passam |
| AUT-3 | Dataset: regras do PTB, desambiguação, balanceamento, hash | `nltk` instalado; os testes `network` baixam tokenizers | `pytest tests/test_dataset.py -p no:playwright` | todos passam |
| AUT-4 | Extração: linhas via HTTP Range idênticas à matriz completa; bf16; L2; PCA; Isomap | acesso ao Hugging Face (`network`) | `pytest tests/test_models.py -p no:playwright` | todos passam |
| AUT-5 | Interoperabilidade com o TF Embedding Projector (formatos e ida e volta) | nenhuma | `pytest tests/test_projector.py tests/test_interop_api.py -p no:playwright` | todos passam; ida e volta reproduz as métricas a 1e-9 |
| AUT-6 | Contrato da API | servidor em `http://localhost:3000` | `npm run test:api` | todos passam |
| AUT-7 | Tipagem do frontend | `npm install` | `npm run lint` | zero erros |
| AUT-8 | Reprodutibilidade canônica | segredo `HF_TOKEN` no GitHub | workflow *ENSy Experiment* (Actions, `workflow_dispatch`) | hash do dataset reconstruído igual ao versionado; `ensy.compare` com diferença ≤ 1e-3 para PCA, PCA-NC e Isomap |

Falhas típicas: AUT-3/AUT-4 falham sem rede ou sem `HF_TOKEN` (Gemma é
restrito), e isso não indica erro de código. AUT-8 mostra diferenças em t-SNE e
UMAP quando comparado a uma execução em outra plataforma; ver seção 4.

---

## 2. Objetivos do TCC

Os objetivos são os do documento de escopo aprovado. O ENSy é o nome atual do
"Semantic Manifold Vector Visualizer".

| ID | Objetivo | Tipo | Procedimento | Critério de aprovação |
|---|---|---|---|---|
| OBJ-1 | Plataforma de visual analytics para inspeção e diagnóstico de embeddings | MAN | Abrir o ENSy, trocar entre os 4 modelos e as 6 projeções, ativar o mapa de comportamento e o probing | Toda combinação carrega sem erro; o painel mostra métricas; o probing pinta vizinhos verdadeiros, falsos e ausentes |
| OBJ-2 | Comparar PCA, t-SNE, UMAP e Isomap por confiança (trustworthiness) e continuidade | AUT | AUT-1 e AUT-8; `GET /api/compare` | 20 configurações (4 modelos × 5) com curvas sobre K ∈ {5, 10, 15, 20} |
| OBJ-3 | Avaliar a preservação dos agrupamentos semânticos | AUT | AUT-2; resultado `main_*.json` | Silhouette e Davies-Bouldin presentes no espaço original e em cada projeção |
| OBJ-4 | Destacar falsos vizinhos e vizinhos ausentes | MAN | Ativar *Probing*, mirar um token | Verde = N_K ∩ n_K, vermelho = n_K \ N_K, azul = N_K \ n_K; contagens iguais às listas do painel direito |
| OBJ-5 | Métricas do quadro de avaliação (escopo, 5.3) | AUT | AUT-1, AUT-2 | Cada conceito tem sua métrica calculada: vizinhança (M_T, M_C), separação (Silhouette, DB), densidade local, estrutura global (stress, correlação de distâncias) |
| OBJ-6 | Isomap com filtragem de componentes desconexas | AUT | `test_isomap_keeps_only_giant_component` | Só a componente gigante é projetada; as palavras removidas são listadas |

---

## 3. Algoritmos e transformações

| ID | Algoritmo | Tipo | Procedimento | Resultado esperado |
|---|---|---|---|---|
| ALG-1 | Normalização L2 | AUT | `test_l2_normalisation` | ‖x‖ = 1 para toda linha; linha nula gera erro |
| ALG-2 | PCA centrado | AUT | `test_pca_matches_centered_svd` | Igual à SVD de X centrado; sinal fixado pela maior carga |
| ALG-3 | PCA-NC (ablação) | INS | `ensy/projection.py`, `PARAMS["pca_nc"]` | Sem centragem; nunca entra na matriz principal |
| ALG-4 | t-SNE p = 5 e p = 30 | AUT | `test_projection_is_deterministic` | Mesma semente e mesma plataforma dão a mesma saída |
| ALG-5 | UMAP | AUT | idem | idem |
| ALG-6 | Isomap | AUT | OBJ-6 | idem |
| ALG-7 | Ranks (empates pelo índice, reflexivo = 0) | AUT | AUT-1 | Cada linha não reflexiva é uma permutação de 1..N−1 |
| ALG-8 | Stress normalizado por escala | AUT | `test_optimal_alpha_minimises_normalised_stress` | α* fechado coincide com o minimizador numérico |
| ALG-9 | Densidade local | AUT | `test_density_detects_a_crushed_cluster` | Isometria dá correlação 1; cluster inflado derruba a correlação |

---

## 4. Fluxo de processamento e integração

| ID | O que | Tipo | Procedimento | Critério |
|---|---|---|---|---|
| FLX-1 | Dataset congelado carrega e o hash confere | AUT | `GET /api/health` | `dataset_loaded: true`, `frozen: true`, `N: 438` |
| FLX-2 | Extração sem baixar o checkpoint inteiro | AUT | AUT-4 | Linhas idênticas bit a bit |
| FLX-3 | Projeção servida com todas as quantidades | AUT | AUT-6 | `meta.metrics`, `meta.metrics_all` (K = 1..50), `meta.quality`, `nodes[].b_nx_local` |
| FLX-4 | Erro honesto quando falta modelo ou dataset | AUT | `test_unknown_model_is_400`, `test_invalid_engine_returns_http_error` | HTTP 4xx/5xx com mensagem; nenhum dado de exemplo |
| FLX-5 | Reprodutibilidade entre plataformas | AUT | AUT-8 e `python -m ensy.compare` | PCA, PCA-NC e Isomap idênticos entre Windows e Linux; t-SNE e UMAP só são canônicos no CI (o artigo explica por quê) |

---

## 5. Interface e interação (mouse e teclado)

| ID | O que | Tipo | Procedimento | Resultado esperado |
|---|---|---|---|---|
| UI-1 | Voo com teclado | MAN | Clicar no viewport (pointer lock); W/A/S/D, R/F, mouse | A câmera se move e gira; Esc libera |
| UI-2 | Seleção pelo retículo | MAN | Mirar um token | Token mais próximo do centro (raio de 25 px) aparece no painel direito |
| UI-3 | Slider de K | MAN | Arrastar de 1 a 50 | Mapa, probing e painel acompanham sem esperar o servidor; encaixa em 5, 10, 15, 20 |
| UI-4 | Presets de câmera e modos | MAN | Front, Top, Side, Iso; perspectiva, paralela, dois pontos | Transição suave; a vista final corresponde ao preset |
| UI-5 | Links profundos | MAN | Abrir `?model=bert&algorithm=tsne&k=15&focus=time` | Abre nesse estado; com `camX..camRZ`, a pose é exata |
| UI-6 | Configurações persistem | MAN | Mudar camada, K e câmera; mover e parar; recarregar | Tudo restaurado, inclusive a pose depois de parar a câmera |
| UI-7 | Desempenho em voo | AUT | `python docs/bench_frontend.py` com o servidor no ar | O `App` renderiza no máximo ~15 vezes/s com a câmera em movimento; comparar `script_ms_per_s` e `layout_ms_per_s` com a medição anterior na **mesma** máquina |

---

## 6. Controle por gamepad (DualShock 4)

Dispositivo de referência: DualShock 4 (CUH-ZCT1 ou CUH-ZCT2). Navegador:
Chrome ou Edge atualizados, que aplicam o mapeamento padrão do W3C ao DS4 por
USB e por Bluetooth. A API de gamepad não informa o tipo de conexão, por isso
cada teste abaixo é executado **duas vezes**: uma por USB e outra por Bluetooth.
Registre o modo, o sistema operacional e o navegador em cada execução.

Mapeamento (código em `src/gamepad.ts`):

| Entrada (DS4) | Índice padrão | Ação |
|---|---|---|
| Analógico esquerdo | eixos 0 e 1 | mover (velocidade proporcional à inclinação) |
| Analógico direito | eixos 2 e 3 | olhar (guinada e arfagem, arfagem limitada) |
| R2 | botão 7 (analógico) | subir |
| L2 | botão 6 (analógico) | descer |
| Triângulo | botão 3 | entrar e sair do modo apresentação |
| L1 | botão 4 | vista salva anterior (modo apresentação) |
| R1 | botão 5 | próxima vista salva (modo apresentação) |

Zona morta radial de 0,18 nos dois analógicos; gatilhos abaixo de 0,1 contam
como soltos.

| ID | O que | Procedimento | Resultado esperado | Falhas possíveis |
|---|---|---|---|---|
| GP-1 | Detecção | Conectar o DS4 e apertar qualquer botão (o navegador só expõe o controle após um botão) | Painel *Modo Apresentação* mostra "controle conectado" e "DualShock 4 (054c:05c4)" ou "(054c:09cc)" | "controle sem mapeamento padrão": navegador sem suporte (ex.: Firefox no Windows); usar Chrome/Edge |
| GP-2 | Sem controle | Abrir sem controle | "sem controle"; teclado e mouse funcionam normalmente | n/a |
| GP-3 | Repouso | Soltar tudo por 10 s | A câmera fica parada (sem deriva) | Deriva: aumentar `STICK_DEADZONE` |
| GP-4 | Mover | Analógico esquerdo em 8 direções, meio curso e curso total | Move na direção esperada; meio curso ≈ metade da velocidade | Direção invertida no eixo Y |
| GP-5 | Olhar | Analógico direito | Gira; arfagem para antes da vertical | Rápido ou lento demais: ajustar `GAMEPAD_LOOK_SPEED` |
| GP-6 | Subir e descer | R2 e L2 | Sobe e desce no eixo vertical do mundo | n/a |
| GP-7 | Teclado e controle juntos | Com o DS4 conectado e parado, voar com W/A/S/D | O teclado move a câmera normalmente | Teclado travado (era o defeito corrigido nesta etapa) |
| GP-8 | Modo apresentação | Salvar 3 vistas no painel; Triângulo; R1, R1, L1; Triângulo | Entra, avança 2, volta 1, sai; no modo apresentação os analógicos não movem a câmera | Passo pulado: comando duplicado |
| GP-9 | Botão segurado | Segurar R1 por 3 s | Avança **uma** vista só | Avanço repetido |
| GP-10 | Desconexão | Durante o voo, desligar o controle (USB: puxar o cabo; BT: segurar PS por 10 s) | A câmera para; painel mostra "sem controle"; nenhum movimento preso | Movimento continua |
| GP-11 | Reconexão | Reconectar e apertar um botão | Volta a funcionar sem recarregar a página | Exige recarregar |
| GP-12 | Dois controles | Conectar o DS4 por USB e por BT, ou com DS4Windows ativo | Só um controle comanda; cada aperto conta uma vez | Ações em dobro |
| GP-13 | Aba em segundo plano | Trocar de aba com o analógico inclinado e voltar | A câmera não "pula" ao voltar | Salto grande |

Critério de aprovação do gamepad: GP-1 a GP-11 passam por USB **e** por
Bluetooth no Chrome ou no Edge. GP-12 e GP-13 são desejáveis.

---

## 7. Desempenho

A lentidão observada vinha de re-renderizações do React a cada frame (ver
`AUDIT.md`). Para medir:

```bash
npm run build
python app.py                       # http://127.0.0.1:3000
python docs/bench_frontend.py --repeat 3 --json bench.json
python docs/bench_frontend.py --repeat 1 --profile   # funções mais caras
```

O script mede FPS, tempo ocupado da thread principal (script, layout,
recálculo de estilo) e renderizações do `App` por segundo com a câmera em
movimento. Compare apenas execuções na mesma máquina e no mesmo navegador. Em
Chromium headless sem GPU (SwiftShader), o FPS absoluto não representa uma
máquina com placa de vídeo; os tempos de script e de layout continuam
comparáveis entre versões.
