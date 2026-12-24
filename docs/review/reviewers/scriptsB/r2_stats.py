"""Round 2, Reviewer B: (1) subsampling stratified by category, evaluation only
(fixed canonical layout) vs with reprojection (t-SNE p=5 and p=30), M_T(10) and Q_NX(10),
paired differences between models; (2) Procrustes with and without reflection;
(3) points ejected by t-SNE p=5 vs hubness."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/ensy')
from ensy.projection import project
from ensy import coranking

it = json.load(open('/home/claude/ensy/data/dataset.json'))['items']
cat = np.array([x['category'] for x in it]); words = np.array([x['word'] for x in it])
F = {'qwen': 'qwen_684cd376117e21ab', 'gpt2': 'gpt2_49d0783fcf19dea3',
     'gemma2': 'gemma2_15529c674da0c0b6', 'bert': 'bert_501edd1251f903af'}
U = {}
L = {}
for k, f in F.items():
    X = np.load(f'/mnt/user-data/uploads/embeddings/{f}.npy').astype(np.float64)
    U[k] = (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)
    L[k] = np.load(f'/mnt/user-data/uploads/embeddings/layouts-f49da0f/layouts_{k}.npz')

def mt(Xh, Y):
    c = coranking.evaluate(Xh, Y, [10])['curves'][0]
    return c['trustworthiness'], c['Q_NX']

mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
rng = np.random.default_rng(0)
cats = np.unique(cat)
def strat_sample(frac=0.8):
    idx = []
    for c in cats:
        ii = np.where(cat == c)[0]
        idx.append(rng.choice(ii, int(round(frac * len(ii))), replace=False))
    return np.sort(np.concatenate(idx))

pairs = [('gpt2', 'gemma2'), ('bert', 'qwen'), ('gpt2', 'qwen')]
def summ(name, D):
    for a, b in pairs:
        for j, lab in enumerate(['M_T', 'Q_NX']):
            dd = np.array(D[a])[:, j] - np.array(D[b])[:, j]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            print(f'  {name} {a}-{b} {lab}: {dd.mean():+.4f} [{lo:+.4f}; {hi:+.4f}]  frac>0 {np.mean(dd>0):.2f}')

if mode in ('all', 'eval'):
    for alg in ['tsne', 'tsne_p30', 'umap']:
        D = {k: [] for k in F}
        for r in range(100):
            s = strat_sample()
            for k in F:
                D[k].append(mt(U[k][s], L[k][f'{alg}_Y'][s]))
        print(f'== evaluation only, stratified, {alg} (100 reps, 80%)')
        summ(alg, D)

if mode in ('all', 'reproj'):
    for alg in ['tsne', 'tsne_p30']:
        D = {k: [] for k in F}
        for r in range(12):
            s = strat_sample()
            for k in F:
                Y, _ = project(U[k][s], alg)
                D[k].append(mt(U[k][s], Y))
        print(f'== with reprojection, stratified, {alg} (12 reps, 80%, seed 42)', flush=True)
        summ(alg, D)

if mode in ('all', 'misc'):
    # Procrustes: residual with O(3) (reflection allowed) vs SO(3)
    print('== Procrustes (alignment to the PCA of the model), relative residual ||AR-B||/||B||')
    for k in F:
        B = L[k]['pca_Y'] - np.median(L[k]['pca_Y'], 0); B /= np.percentile(np.linalg.norm(B, axis=1), 90)
        for alg in ['tsne', 'tsne_p30', 'umap', 'isomap']:
            A = L[k][f'{alg}_Y'] - np.median(L[k][f'{alg}_Y'], 0); A /= np.percentile(np.linalg.norm(A, axis=1), 90)
            Uu, S, Vt = np.linalg.svd(A.T @ B)
            R = Uu @ Vt; det = np.linalg.det(R)
            Dg = np.diag([1, 1, np.sign(det)]); Rs = Uu @ Dg @ Vt
            e1 = np.linalg.norm(A @ R - B) / np.linalg.norm(B); e2 = np.linalg.norm(A @ Rs - B) / np.linalg.norm(B)
            print(f'  {k:7s} {alg:9s} det={det:+.0f} res O(3)={e1:.3f} res SO(3)={e2:.3f}')
    # ejected points and hubness
    print('== farthest point of t-SNE p=5 and its k-occurrence (K=10) in the original space')
    for k in F:
        Uk = U[k].astype(np.float64); Dc = 1 - Uk @ Uk.T; np.fill_diagonal(Dc, np.inf)
        nb = np.argsort(Dc, 1, kind='stable')[:, :10]
        occ = np.bincount(nb.ravel(), minlength=len(Uk))
        Y = L[k]['tsne_Y']; c = np.median(Y, 0); r = np.linalg.norm(Y - c, axis=1); p90 = np.percentile(r, 90)
        o = np.argsort(-r)[:3]
        rank_occ = (np.argsort(np.argsort(-occ)))
        print(f'  {k:7s} ' + '; '.join(f'{words[i]} r/p90={r[i]/p90:.1f} k-occ={occ[i]} (rank {rank_occ[i]+1}/438)' for i in o))
