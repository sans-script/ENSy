import json, numpy as np
from scipy.stats import spearmanr, skew
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
d=json.load(open('/home/claude/ensy/data/dataset.json')); it=d['items']
cat=np.array([x['category'] for x in it]); freq=np.array([x['frequency'] for x in it],float)
words=[x['word'] for x in it]; wlen=np.array([len(w) for w in words],float)
M=json.load(open('/home/claude/ensy/results/main_c2416895b599.json'))
def knn(U,K):
    D=1-U@U.T; np.fill_diagonal(D,np.inf); return np.argsort(D,axis=1,kind='stable')[:,:K]
def twonn(U):
    D=np.sqrt(np.maximum(2-2*U@U.T,0)); np.fill_diagonal(D,np.inf); s=np.sort(D,1); mu=s[:,1]/s[:,0]
    return len(mu)/np.sum(np.log(mu))
for k in ['qwen','gpt2','gemma2','bert']:
    U=np.load(f'/tmp/U_{k}.npy'); ids=np.array([x['token_ids'][k] for x in it],float); r=spearmanr(ids,ids)  # noqa
    lr=np.log(np.argsort(np.argsort(ids))+1)
    K=10; nb=knn(U,K)
    pur=np.mean(cat[nb]==cat[:,None])
    # frequency-matching of neighbours: corr of token-id rank of point and mean rank of its neighbours
    rk=np.argsort(np.argsort(ids)).astype(float)
    fm=spearmanr(rk,rk[nb].mean(1))[0]
    # morphological neighbours: share 4-char prefix
    morph=np.mean([[words[j][:4]==words[i][:4] for j in nb[i]] for i in range(len(U))])
    # hubness: k-occurrence skewness
    occ=np.bincount(nb.ravel(),minlength=len(U)); hub=skew(occ)
    # participation ratio of centred spectrum
    ev=PCA().fit(U).explained_variance_; pr=ev.sum()**2/(ev**2).sum()
    # local density R_K vs frequency
    D2=2-2*U@U.T; R=np.array([D2[i,nb[i]].mean() for i in range(len(U))])
    print(f'== {k}: purity@10={pur:.3f} (chance~0.33)  rho(rank, mean nb rank)={fm:+.3f}  morph-prefix nb share={morph:.3f}')
    print(f'   hubness skew S_k10={hub:.2f}  max k-occ={occ.max()} ({words[occ.argmax()]})  TwoNN ID={twonn(U):.1f}  PR={pr:.1f}')
    print(f'   log R_10 by cat', {c:round(float(np.log(R[cat==c]).mean()),3) for c in np.unique(cat)}, f' rho(logR, tokenid)={spearmanr(np.log(R),ids)[0]:+.3f} rho(logR,len)={spearmanr(np.log(R),wlen)[0]:+.3f}')
    # partial out frequency: regress U on [1, log rank, len] and remove; silhouette
    Z=np.column_stack([np.ones(len(U)),np.log(ids),wlen]); B=np.linalg.lstsq(Z,U,rcond=None)[0]; Ur=U-Z@B; Ur/=np.linalg.norm(Ur,axis=1,keepdims=True)
    print(f'   silhouette orig {silhouette_score(U,cat,metric="cosine"):+.4f}; after regressing out log(id)+len {silhouette_score(Ur,cat,metric="cosine"):+.4f}; purity after {np.mean(cat[knn(Ur,10)]==cat[:,None]):.3f}')
    # silhouette in (log id, len) 2D space alone
    F=np.column_stack([(np.log(ids)-np.log(ids).mean())/np.log(ids).std(),(wlen-wlen.mean())/wlen.std()])
    print(f'   silhouette of categories using ONLY [log id, len] (euclid): {silhouette_score(F,cat):+.4f}')
