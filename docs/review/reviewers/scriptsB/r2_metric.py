"""Rodada 2, Revisor B: robustez a metric='cosine' vs 'euclidean' dentro de t-SNE,
Isomap e UMAP (sobre vetores L2-normalizados), e linha de base aleatoria para pureza."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/ensy')
from ensy.projection import project
from ensy import coranking
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr

d = json.load(open('/home/claude/ensy/data/dataset.json')); it = d['items']
cat = np.array([x['category'] for x in it])
F = {'qwen': 'qwen_684cd376117e21ab', 'gpt2': 'gpt2_49d0783fcf19dea3',
     'gemma2': 'gemma2_15529c674da0c0b6', 'bert': 'bert_501edd1251f903af'}

def purity(Y, K=10, cos=False):
    if cos:
        D = 1 - Y @ Y.T
    else:
        D = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, 1, kind='stable')[:, :K]
    return np.mean(cat[nb] == cat[:, None])

for k, f in F.items():
    X = np.load(f'/mnt/user-data/uploads/embeddings/{f}.npy').astype(np.float64)
    U = X / np.linalg.norm(X, axis=1, keepdims=True)
    U32 = U.astype(np.float32)
    # 1 - cos na amostra: faixa e contraste
    dc = pdist(U, 'cosine'); ch = pdist(U)
    print(f'== {k}: 1-cos min/med/max {dc.min():.3f}/{np.median(dc):.3f}/{dc.max():.3f}; CV(1-cos)={dc.std()/dc.mean():.3f}; CV((1-cos)^2)={(dc**2).std()/(dc**2).mean():.3f}; CV(chord)={ch.std()/ch.mean():.3f}')
    # linha de base aleatoria de pureza
    rng = np.random.default_rng(0); pr = []
    for _ in range(20):
        R, _ = np.linalg.qr(rng.normal(size=(U.shape[1], 3)))
        pr.append(purity(U @ R))
    print(f'   pureza@10 original {purity(U, cos=True):.3f}; projecao ortogonal aleatoria {np.mean(pr):.3f} +- {np.std(pr):.3f}')
    for alg in ['tsne', 'tsne_p30', 'isomap', 'umap']:
        row = []
        for m in ['cosine', 'euclidean']:
            Y, diag = project(U32, alg, overrides={'metric': m})
            kept = np.asarray(diag.get('kept', np.arange(len(U32))))
            ev = coranking.evaluate(U32[kept], Y, [10])
            e = ev['curves'][0]
            row.append((m, e, purity(Y)))
        def g(e, key):
            if isinstance(e, dict) and key in e: return e[key]
            return float('nan')
        s = '   %-9s' % alg
        for m, e, p in row:
            s += f' | {m[:3]}: M_T {g(e,"trustworthiness"):.3f} M_C {g(e,"continuity"):.3f} Q {g(e,"Q_NX"):.3f} B_NX {g(e,"B_NX"):+.4f} B_TC {g(e,"B_TC"):+.4f} pur {p:.3f}'
        print(s, flush=True)
