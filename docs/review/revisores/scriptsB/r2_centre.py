"""Rodada 2, Revisor B: a proposta de centralizar a referencia (Revisor A).
Quanto o resultado depende de QUAL media se subtrai (a media da amostra de 438 palavras
depende da composicao da amostra)? Compara: sem centrar; media da amostra; media so das
palavras de conteudo; all-but-the-top D=1 e D=3 (Mu e Viswanath). Para cada variante:
sobreposicao dos 10-NN com a referencia nao centrada, assimetria da k-ocorrencia, maior hub.
Depois t-SNE p=5 e p=30 (semente 42) para BERT e Qwen nas variantes 'amostra' e 'conteudo',
avaliados contra a referencia da propria variante, e raio maximo / p90 no t-SNE p=5."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/ensy')
from ensy.projection import project
from ensy import coranking
from scipy.stats import skew

it = json.load(open('/home/claude/ensy/data/dataset.json'))['items']
cat = np.array([x['category'] for x in it]); words = np.array([x['word'] for x in it])
F = {'qwen': 'qwen_684cd376117e21ab', 'gpt2': 'gpt2_49d0783fcf19dea3',
     'gemma2': 'gemma2_15529c674da0c0b6', 'bert': 'bert_501edd1251f903af'}
nrm = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)

def knn(U, K=10):
    D = 1 - U @ U.T; np.fill_diagonal(D, np.inf)
    return np.argsort(D, 1, kind='stable')[:, :K]

def variants(U):
    content = cat != 'function_word'
    out = {'nao centrado': U,
           'media da amostra': nrm(U - U.mean(0)),
           'media so conteudo': nrm(U - U[content].mean(0))}
    Xc = U - U.mean(0)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    for D in (1, 3):
        P = Vt[:D]
        out[f'all-but-the-top D={D}'] = nrm(Xc - Xc @ P.T @ P)
    return out

do_proj = len(sys.argv) > 1 and sys.argv[1] == 'proj'
for k, f in F.items():
    X = np.load(f'/mnt/user-data/uploads/embeddings/{f}.npy').astype(np.float64)
    U = nrm(X); V = variants(U); nb0 = knn(U)
    m_s = U.mean(0); m_c = U[cat != 'function_word'].mean(0)
    print(f'== {k}: ||media amostra||={np.linalg.norm(m_s):.3f} ||media conteudo||={np.linalg.norm(m_c):.3f} cos(medias)={m_s@m_c/np.linalg.norm(m_s)/np.linalg.norm(m_c):.3f}')
    for name, W in V.items():
        nb = knn(W); occ = np.bincount(nb.ravel(), minlength=len(W))
        ov = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(nb, nb0)])
        pur = np.mean(cat[nb] == cat[:, None])
        print(f'   {name:22s} sobreposicao 10-NN={ov:.3f} pureza={pur:.3f} assimetria k-occ={skew(occ):.2f} maior hub={words[occ.argmax()]}({occ.max()})')
    if do_proj and k in ('bert', 'qwen', 'gpt2'):
        for name in ('nao centrado', 'media da amostra', 'media so conteudo'):
            W = V[name].astype(np.float32)
            s = f'   proj {name:18s}'
            for alg in ('tsne', 'tsne_p30'):
                Y, _ = project(W, alg)
                c = coranking.evaluate(W, Y, [10])['curves'][0]
                r = np.linalg.norm(Y - np.median(Y, 0), axis=1)
                s += f' | {alg}: M_T {c["trustworthiness"]:.3f} Q {c["Q_NX"]:.3f} B_NX {c["B_NX"]:+.4f} max r/p90 {r.max()/np.percentile(r,90):.1f} ({words[r.argmax()]})'
            print(s, flush=True)
