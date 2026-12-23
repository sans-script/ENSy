"""Round 2, Reviewer B: the proposal to centre the reference (Reviewer A).
How much does the result depend on WHICH mean is subtracted (the mean of the sample of 438 words
depends on the composition of the sample)? Compares: uncentred; sample mean; mean of the
content words only; all-but-the-top D=1 and D=3 (Mu and Viswanath). For each variant:
overlap of the 10-NN with the uncentred reference, skewness of the k-occurrence, largest hub.
Then t-SNE p=5 and p=30 (seed 42) for BERT and Qwen in the 'sample' and 'content' variants,
evaluated against the reference of the variant itself, and maximum radius / p90 in t-SNE p=5."""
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
    out = {'uncentred': U,
           'sample mean': nrm(U - U.mean(0)),
           'content mean only': nrm(U - U[content].mean(0))}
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
    print(f'== {k}: ||sample mean||={np.linalg.norm(m_s):.3f} ||content mean||={np.linalg.norm(m_c):.3f} cos(means)={m_s@m_c/np.linalg.norm(m_s)/np.linalg.norm(m_c):.3f}')
    for name, W in V.items():
        nb = knn(W); occ = np.bincount(nb.ravel(), minlength=len(W))
        ov = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(nb, nb0)])
        pur = np.mean(cat[nb] == cat[:, None])
        print(f'   {name:22s} 10-NN overlap={ov:.3f} purity={pur:.3f} k-occ skewness={skew(occ):.2f} largest hub={words[occ.argmax()]}({occ.max()})')
    if do_proj and k in ('bert', 'qwen', 'gpt2'):
        for name in ('uncentred', 'sample mean', 'content mean only'):
            W = V[name].astype(np.float32)
            s = f'   proj {name:18s}'
            for alg in ('tsne', 'tsne_p30'):
                Y, _ = project(W, alg)
                c = coranking.evaluate(W, Y, [10])['curves'][0]
                r = np.linalg.norm(Y - np.median(Y, 0), axis=1)
                s += f' | {alg}: M_T {c["trustworthiness"]:.3f} Q {c["Q_NX"]:.3f} B_NX {c["B_NX"]:+.4f} max r/p90 {r.max()/np.percentile(r,90):.1f} ({words[r.argmax()]})'
            print(s, flush=True)
