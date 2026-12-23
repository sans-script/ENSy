"""Rodada 2, Revisor B: sensibilidade do t-SNE p=5 a perturbacao de ultimo bit da entrada.
Normalizacao do ENSy (models.l2_normalise sobre float32) vs normalizacao em float64 e
conversao para float32 (diferenca <= 1 ulp)."""
import sys, json, numpy as np
sys.path.insert(0, '/home/claude/ensy')
from ensy.projection import project
from ensy import coranking, models as M
it = json.load(open('/home/claude/ensy/data/dataset.json'))['items']; words = np.array([x['word'] for x in it])
F = {'gpt2': 'gpt2_49d0783fcf19dea3', 'bert': 'bert_501edd1251f903af'}
for k, f in F.items():
    X = np.load(f'/mnt/user-data/uploads/embeddings/{f}.npy')
    A = M.l2_normalise(X)
    B = (X.astype(np.float64) / np.linalg.norm(X.astype(np.float64), axis=1, keepdims=True)).astype(np.float32)
    L = np.load(f'/mnt/user-data/uploads/embeddings/layouts-f49da0f/layouts_{k}.npz')
    print(f'== {k} dtype {X.dtype}; max |A-B| = {np.abs(A-B).max():.2e}; linhas diferentes: {(A!=B).any(1).sum()}')
    for name, W in (('ENSy l2_normalise', A), ('float64->float32', B)):
        Y, _ = project(W, 'tsne')
        c = coranking.evaluate(W, Y, [10])['curves'][0]
        r = np.linalg.norm(Y - np.median(Y, 0), axis=1)
        same = np.abs(Y - L['tsne_Y']).max()
        print(f'   {name:18s} M_T {c["trustworthiness"]:.3f} Q {c["Q_NX"]:.3f} B_NX {c["B_NX"]:+.4f}  max r/p90 {r.max()/np.percentile(r,90):.1f} ({words[r.argmax()]})  max|Y-canonico|={same:.2e}')
