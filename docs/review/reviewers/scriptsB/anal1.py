import json, numpy as np, glob
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import silhouette_score
d=json.load(open('/home/claude/ensy/data/dataset.json')); it=d['items']
cat=np.array([x['category'] for x in it]); freq=np.array([x['frequency'] for x in it],float)
wlen=np.array([len(x['word']) for x in it],float)
files={k:glob.glob(f'/mnt/user-data/uploads/embeddings/{k}_*.npy')[0] for k in ['qwen','gpt2','gemma2','bert']}
def nrm(X): return X/np.linalg.norm(X,axis=1,keepdims=True)
for k,f in files.items():
    X=np.load(f).astype(np.float64); ids=np.array([x['token_ids'][k] for x in it],float)
    n=np.linalg.norm(X,axis=1); U=nrm(X)
    C=U@U.T; iu=np.triu_indices(len(U),1); mc=C[iu].mean()
    mu=U.mean(0); 
    # share of variance on first PC of uncentered (mean direction)
    Uc=U-mu; s=np.linalg.svd(Uc,compute_uv=False); ev=s**2/np.sum(s**2)
    Ucn=nrm(Uc); Cc=Ucn@Ucn.T
    # all-but-the-top (Mu & Viswanath): remove mean and top D=3 PCs
    _,_,Vt=np.linalg.svd(Uc,full_matrices=False); D=3
    Ua=Uc-(Uc@Vt[:D].T)@Vt[:D]; Uan=nrm(Ua)
    print(f'== {k} shape {X.shape}')
    print(f' raw norm mean {n.mean():.3f} sd {n.std():.3f}; by cat',{c:round(n[cat==c].mean(),3) for c in np.unique(cat)})
    print(f' mean pairwise cos (L2-norm, uncentred) {mc:.4f}; ||mean||={np.linalg.norm(mu):.3f}; after centring+renorm {Cc[iu].mean():.4f}')
    print(f' centred PCA var top1..5', np.round(ev[:5],3))
    print(f' spearman(norm, logPTBfreq)={spearmanr(n,np.log(freq))[0]:+.3f}  spearman(norm, tokenid)={spearmanr(n,ids)[0]:+.3f} spearman(norm,len)={spearmanr(n,wlen)[0]:+.3f}')
    for c in np.unique(cat):
        m=cat==c; print(f'   {c}: spearman(norm,tokenid)={spearmanr(n[m],ids[m])[0]:+.3f} spearman(norm,logfreq)={spearmanr(n[m],np.log(freq[m]))[0]:+.3f}')
    # cos to mean direction vs freq
    proj=U@(mu/np.linalg.norm(mu))
    print(f' spearman(cos to mean dir, tokenid)={spearmanr(proj,ids)[0]:+.3f}; by cat mean', {c:round(proj[cat==c].mean(),3) for c in np.unique(cat)})
    # PC1..3 of centred vs frequency/length
    Z=Uc@Vt[:3].T
    for j in range(3):
        print(f'  PC{j+1}: rho(tokenid)={spearmanr(Z[:,j],ids)[0]:+.3f} rho(logfreq)={spearmanr(Z[:,j],np.log(freq))[0]:+.3f} rho(len)={spearmanr(Z[:,j],wlen)[0]:+.3f}')
    for name,V in [('uncentred',U),('centred',Ucn),('ABTT D=3',Uan)]:
        print(f'  silhouette cosine {name}: {silhouette_score(V,cat,metric="cosine"):+.4f}')
    np.save(f'/tmp/U_{k}.npy',U)
