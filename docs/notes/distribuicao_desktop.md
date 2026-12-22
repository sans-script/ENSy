# Avaliação: ENSy como software instalável

Dezembro de 2026. Pedido: além do site, ter um aplicativo instalável ou portátil,
com tela de abertura 16:9 no estilo de softwares acadêmicos (Code::Blocks), sem
disputar memória com as abas do navegador e sem criar outro repositório.

## 1. Resolve a lentidão?

**Não por si só.** A lentidão medida era um defeito do código: o React
re-renderizava a árvore inteira a cada frame, os rótulos eram redesenhados como
texto e os shaders recompilavam (`docs/AUDIT.md`, seção 6). Um aplicativo
desktop com Tauri ou Electron roda o mesmo código no mesmo motor (Chromium /
WebView2 no Windows) e teria a mesma lentidão.

O que um aplicativo dedicado dá de fato: uma janela e um processo só do ENSy,
sem extensões do navegador, com o servidor Python iniciado e encerrado junto.
O Chrome já isola cada aba num processo de renderização próprio; o que se
compartilha com as outras abas é o processo de GPU e a memória total da máquina.
O ganho é real, mas pequeno comparado às correções já feitas.

## 2. Faz sentido mesmo assim?

**Sim, como distribuição, não como otimização.** O ganho principal é que quem
for usar (banca, orientador, outros pesquisadores) não precisa instalar Python,
Node, criar ambiente virtual e rodar dois servidores. Isso é valor de produto.

Ponto de atenção: o plano v2.1.2 lista "sem empacotamento desktop" como
não-objetivo congelado. Incluir isso muda o escopo do software (não o da
pesquisa). Convém registrar a decisão com o orientador.

## 3. Como empacotar

O que o aplicativo precisa em tempo de execução: o frontend compilado (`dist/`),
o FastAPI e a pilha científica (NumPy, SciPy, scikit-learn, umap-learn com numba
e llvmlite). **PyTorch e Transformers não são necessários para usar o ENSy**:
só servem para reconstruir o dataset e registrar versões. Isso corta gigabytes.

| Opção | Como | Prós | Contras |
|---|---|---|---|
| **A. PyInstaller + pywebview** (recomendada para começar) | Um executável Python que sobe o FastAPI numa porta local e abre uma janela nativa com WebView2; tela de abertura pelo `--splash` do PyInstaller | Tudo em Python, que já é a pilha do backend; menor esforço; versão portátil num `.zip` | Tela de abertura do PyInstaller só no Windows e no Linux; instalador precisa de ferramenta à parte (Inno Setup) |
| **B. Tauri v2 + sidecar** | O backend vira um executável PyInstaller que o Tauri inicia como *sidecar*; o Tauri gera instalador `.msi` / NSIS e tem janela de splash | Instalador profissional, atualização automática, janela leve | Exige Rust no build; dois empacotamentos (PyInstaller e Tauri); problemas conhecidos de substituição do sidecar em reinstalação |
| C. Electron | Como B, com Chromium embutido | Comportamento idêntico em todo sistema | +150 MB só do Chromium; mais memória, o oposto do pedido |

Tamanho estimado do pacote sem PyTorch: algumas centenas de MB (numba e llvmlite
são as maiores partes). A medir no primeiro build.

## 4. Onde fica no repositório

- **Código de empacotamento** numa pasta `desktop/` deste repositório (spec do
  PyInstaller, tela de abertura, ícone, script de build).
- **Binários fora do Git**: o GitHub bloqueia arquivos acima de 100 MiB, e um
  executável não deve ir para o histórico. Os pacotes vão como anexos de uma
  **GitHub Release** (até 2 GiB por arquivo), gerados por um workflow do GitHub
  Actions num runner Windows a cada tag `v*`. Mesmo repositório, sem inflar o
  clone.

## 5. Dados dos modelos

O aplicativo pode embutir as 438 linhas de embedding de Qwen, GPT-2 e BERT
(alguns MB; licenças Apache-2.0 e MIT). O Gemma 2 é restrito: embutir as linhas
depende dos termos de uso do Gemma; o caminho seguro é baixá-las no primeiro uso
com o token do usuário, como hoje.

## 6. Tela de abertura

16:9 pequena, fundo branco, nome "ENSy — Embedding Navigation System", versão,
UFMA e autor, com um gráfico da própria pesquisa (por exemplo, a nuvem do UMAP
de `docs/figures/umap_models.png` em miniatura) e uma linha de progresso
("carregando embeddings…", "pronto"), fechando quando o servidor responde em
`/api/health`.

## 7. Recomendação

1. Primeiro a opção A, versão portátil (`ENSy-portable-win64.zip`) publicada
   numa Release.
2. Se o portátil funcionar bem na banca, migrar para B só se o instalador e a
   atualização automática forem necessários.
