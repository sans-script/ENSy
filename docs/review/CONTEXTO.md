# Contexto comum para os agentes (banca e revisores)

Trabalho: TCC de Alexandre (BICT / Engenharia da Computação, UFMA, São Luís), título
"Representação Geométrica do Conhecimento" / sistema **ENSy (Embedding Navigation System)**.
O ENSy projeta as matrizes de *input embeddings* (estáticas) de quatro modelos de linguagem
(Qwen 2.5 0.5B-Instruct, Gemma 2 2B, GPT-2, BERT base uncased) sobre um conjunto léxico de
438 palavras derivado do Penn Treebank (substantivos, verbos e palavras funcionais), com
cinco configurações de projeção para 3D (PCA, t-SNE perplexidade 5, t-SNE perplexidade 30,
UMAP, Isomap), e mede a fidelidade com o arcabouço de co-ranking (Lee & Verleysen 2009:
trustworthiness/continuity M_T e M_C, Q_NX, B_NX, B_NX por token), mais Silhouette,
Davies-Bouldin, stress normalizado por escala, correlação de Spearman das distâncias e
preservação de densidade local. Hipóteses H1 a H3 estão no artigo.

## Onde está tudo (somente leitura)

- Repositório (branch `production`, commit c9be343): `/home/claude/ensy`
- Artigo: `/home/claude/ensy/docs/DOCS.tex` (fonte) e `/home/claude/ensy/docs/DOCS.pdf` (17 páginas)
- Figuras do artigo: `/home/claude/ensy/docs/figures/` (versões `_print.png` estão no artigo)
- Resultados canônicos: `/home/claude/ensy/results/main_c2416895b599.json`,
  `ablation_...json`, `sensitivity_...json`
- Código científico: `/home/claude/ensy/ensy/` (coranking.py, quality.py, projection.py,
  experiment.py, dataset.py, models.py)
- Testes: `/home/claude/ensy/tests/`
- README: `/home/claude/ensy/README.md`
- Relatório de auditoria anterior: `/home/claude/ensy/docs/AUDIT.md`
- Plano de testes: `/home/claude/ensy/docs/TEST_PLAN.md`
- Python com as dependências: `/home/claude/venv/bin/python` (sem torch/transformers; os
  embeddings brutos estão em `/mnt/user-data/uploads/embeddings/*.npy`, 438 linhas cada, na
  ordem de `data/dataset.json`). Atenção: esta máquina tem AVX-512, então t-SNE bate com o
  canônico mas UMAP não bate bit a bit (limitação documentada).

## Regras

- **Não altere nada em `/home/claude/ensy`.** Escreva só no arquivo de saída indicado.
- Toda crítica deve apontar o trecho exato (arquivo e linha, seção do artigo, tabela ou figura).
- Toda afirmação sobre a literatura deve ter fonte pública consultável que você **abriu**
  (DOI, arXiv, página oficial), com URL. Não invente referências, números ou citações. Se não
  conseguiu verificar, diga "não verificado".
- Distinga: (a) erro factual ou metodológico, (b) fragilidade que a banca exploraria,
  (c) sugestão de melhoria, (d) questão de redação. Dê prioridade (alta/média/baixa).
- Pode rodar código para conferir números (ex.: recalcular uma métrica a partir dos
  embeddings), mas declare o que rodou.
- Escreva em português do Brasil, sem travessão (use vírgula, dois-pontos ou parênteses).
