# Relatório da defesa simulada do TCC (ENSy)

Simulação de arguição feita em 22 e 23 de dezembro de 2026 sobre o artigo
`docs/DOCS.tex` (versão 2.2.0, commit c9be343) e o repositório na mesma
revisão. Três examinadores com perfis distintos prepararam a arguição de
forma independente, um agente no papel do candidato respondeu apenas com
base no repositório (podendo rodar verificações), e cada examinador avaliou
as respostas às próprias perguntas. Todos foram obrigados a citar fontes
públicas que abriram e a não inventar resultados. O material bruto está em
[`banca/`](banca/) e o contexto comum em [`CONTEXTO.md`](CONTEXTO.md).

## 1. Composição

| Examinador | Perfil | Arquivos |
|---|---|---|
| E1 | Aprendizado de máquina; redução de dimensionalidade e avaliação de projeções | `banca/examinador1_perguntas.md`, `banca/examinador1_avaliacao.md` |
| E2 | PLN e linguística computacional; embeddings e tokenização | `banca/examinador2_perguntas.md`, `banca/examinador2_avaliacao.md` |
| E3 | Engenharia de software, computação científica, reprodutibilidade e IHC | `banca/examinador3_perguntas.md`, `banca/examinador3_avaliacao.md` |
| Candidato | Respostas a 36 perguntas | `banca/respostas_candidato.md` |

## 2. Resultado

| Examinador | Média das respostas | Nota final do trabalho | Parecer |
|---|---|---|---|
| E1 | 8,2 | 8,0 | Aprovado com ressalvas (9 condições) |
| E2 | 6,6 | 7,5 | Aprovado com ressalvas (7 condições) |
| E3 | 6,75 | 7,5 | Aprovado com ressalvas (9 condições) |
| **Banca** | | **7,7** | **Aprovado com ressalvas** |

Classificação das 36 respostas pelo próprio candidato: 2 defendidas, 19
parciais, 15 concedidas. Os três examinadores consideraram as
classificações justas (E1 achou uma delas generosa). A síntese dos
examinadores foi a mesma: implementação e reprodutibilidade acima do
esperado para um TCC; várias conclusões do Resumo e da Discussão não
resistiam às próprias análises do candidato. São erros de inferência a
partir de dados corretos, não de método.

## 3. Pontos mais fortes da arguição

1. **Hubness e anisotropia como explicação alternativa** para a diferença
   de fidelidade entre modelos (E1, E2). No BERT, uma palavra está entre os
   10 vizinhos de 178 das 438 palavras.
2. **"Toda projeção infla a separação" era um artefato da Silhouette**
   (E1, E2): a Silhouette em ℝ^d (cosseno) e em 3D (euclidiana) não são
   comparáveis; a pureza dos 10 vizinhos já era 0,77 a 0,84 no espaço
   original.
3. **Uma semente e nenhuma reamostragem das palavras** (E1, E3): várias
   ordenações estavam dentro da variação entre sementes.
4. **Barnes-Hut contra valores pequenos de B_NX** (E1) e a inicialização
   como confundidor de H3 (E1, citando Kobak e Linderman).
5. **CI que nunca reprovava** e afirmações de reprodutibilidade fortes
   demais (E3).
6. **Ferramenta sem avaliação com usuários, sem trabalhos relacionados e
   com desempenho medido só em renderização por software** (E3).
7. **Partição por classe majoritária no WSJ, frequência não pareada entre
   categorias e embeddings compartilhados com a saída** (E2).

Durante a arguição, o candidato corrigiu dois examinadores com razão: a
taxa de aprendizado "auto" do scikit-learn já equivale à de Kobak e Berens
(E1-P3), e precisão e recuperação coincidem com Q_NX para vizinhanças do
mesmo tamanho (E1-P9). E2 detectou que um script do candidato tinha rótulo
errado ("projeções congeladas", mas reprojetava), o que invalidou uma
resposta.

## 4. Condições obrigatórias e o que foi feito

As condições das três avaliações foram agrupadas. Estado na versão 2.3.0
do artigo (branch `dev`, depois `production`).

| # | Condição (examinadores) | Estado | Onde |
|---|---|---|---|
| 1 | Reescrever Resumo, Discussão e Conclusão segundo as análises (E1, E2) | Feito | DOCS.tex, Resumo, Seções V a VII; `docs/check_claims.py` confere cada número |
| 2 | Curva R_NX(K) completa, AUC em log K e linhas de base nulas (E1) | Feito | Fig. de R_NX e B_NX; Tabelas de baselines e principal |
| 3 | Média e dispersão sobre sementes em toda afirmação ordinal (E1, E3) | Feito | regra de decisão (Seção III-E); tabela de sensibilidade ampliada (Q_NX, AUC, h_10, DB, SNS, r_D, ρ_dens) |
| 4 | Trocar a comparação de Silhouettes pela pureza de k-NN; reformular H2 (E1, E2) | Feito | h_10 e A_sep nos dois espaços; H2 relida e marcada como exploratória |
| 5 | t-SNE com método exato e KL final; retirar a "leve intrusão" com p=5 (E1) | Feito | variante "exact" na tabela de robustez; o sinal com p=5 é declarado não robusto |
| 6 | H1 como premissa; separar o pré-especificado do exploratório (E1) | Feito | Introdução e Seção III-E |
| 7 | Estabilidade do B_NX sob ruído; B_NX vs B_TC (E1) | Feito | coluna σ_ε na tabela principal (máx. 0,0013) |
| 8 | Declarar todos os parâmetros padrão e reescrever H3 com as duas perplexidades (E1, E3) | Feito | `ensy/projection.py` e Tabela de parâmetros; H3 por r_D, ρ_D e R_NX |
| 9 | Corrigir figuras: referência Qwen/Gemma, legendas ancoradas em números (E1, E3) | Feito | figuras ortográficas com todos os pontos; legenda da Fig. 1; referência removida |
| 10 | Definição operacional de "conhecimento" ou mudança de título (E2) | Feito (definição) | Introdução: conhecimento lexical distribucional |
| 11 | Ablação da referência centralizada em duas variantes rotuladas (E2) | Feito | tabela de robustez: "referência centralizada, mesmo layout" e "centralizado, reprojetado" |
| 12 | Partição renomeada, controle de frequência, limitação de frequência (E2) | Feito (parcial) | Seção III-C e V-B: pureza entre tercis de frequência 0,64 a 0,74; a análise com `category_share ≥ 0,9` não foi incluída |
| 13 | Weight tying verificado por modelo; entrada do BERT; coluna de vocabulário (E2) | Feito | Tabela de modelos ("Matrix rows", "Tied" a partir de cada `config.json`) |
| 14 | Seção de Hilbert sem afirmação não verificada (E2) | Feito | frase sobre fases removida; efeito de cos² medido (≥ 97% dos vizinhos iguais) |
| 15 | Subamostragem de palavras para todos os algoritmos, com o nome correto (E2) | Feito | tabela de comparação entre modelos (200 subamostras pareadas de 80%) |
| 16 | Regerar os JSON no commit atual, em runner sem AVX-512, registrando threads e kernels (E3) | Feito | execução de CI 51245184233 (AMD EPYC 7763), idêntica aos números anteriores em todas as medidas antigas |
| 17 | Afirmações de reprodutibilidade fiéis aos dados (E3) | Feito | Limitações reescritas; "bit a bit" restrito a processadores sem AVX-512 |
| 18 | CI que reprova (`--strict`, testes faltantes) (E3) | Feito | `experiment.yml`: recusa AVX-512, `pipefail`, `--strict --tol 1e-5`, compara sensibilidade e robustez, roda a suíte inteira |
| 19 | Trabalhos relacionados; delimitar a contribuição 3; declarar ausência de avaliação com usuários (E3) | Feito | nova subseção "Related tools"; Limitações |
| 20 | "Validado contra biblioteca independente" restrito a M_T e M_C (E3) | Feito | Contribuições e Seção III-F |
| 21 | Renomear "Faithful rendering"; tabela 2D suplementar (E3) | Feito (parcial) | seção renomeada e a perspectiva explicada; a tabela 2D não foi incluída |
| 22 | Medir FPS com GPU ou retirar afirmações de desempenho; declarar limite de 3.000 pontos (E3) | Feito (retirada) | Seção IV-D e Limitações; sem medição com GPU |
| 23 | Apêndice do gamepad marcado como não verificado em hardware (E3) | Feito | Apêndice C |

## 5. O que continua pendente

| Item | Por quê | Quem |
|---|---|---|
| Avaliação com usuários da ferramenta | fora do alcance desta etapa; declarado como limitação e como trabalho futuro | autor |
| FPS com GPU | a workstation não tem GPU utilizável; nenhuma afirmação de desempenho com GPU é feita | autor |
| DualShock 4 físico por USB e Bluetooth | exige o controle; roteiro em `docs/TEST_PLAN.md` (GP-1 a GP-13) | autor |
| Causa da diferença do UMAP em AVX-512 | bissecção não concluída; o CI recusa essas máquinas | aberto |
| Robustez com 5 sementes por variante | custo de CI; declarado | aberto |
| Repetir com o Qwen base, frequência de corpus externo, lematização | recomendações não condicionantes | futuro |

## 6. Leitura do resultado

A banca aprovaria com ressalvas. O que sustenta a aprovação é a
implementação validada, o protocolo congelado e a reprodutibilidade
investigada até a causa. O que exigia correção era a leitura dos
resultados, e essa leitura mudou: o artigo agora afirma só o que passa na
regra de decisão e sobrevive às variantes de robustez. Os quatro achados
que restaram (a qualidade depende da escala K; o sinal do t-SNE com
perplexidade 30; a coerência local das categorias já presente no espaço
original; a relação entre hubs e fidelidade) foram conferidos por
`docs/check_claims.py` contra os resultados canônicos.
