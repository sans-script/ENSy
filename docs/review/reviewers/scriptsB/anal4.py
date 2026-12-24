import json, numpy as np
from scipy.stats import spearmanr
d=json.load(open('/home/claude/ensy/data/dataset.json')); it=d['items']
cat=np.array([x['category'] for x in it]); words=np.array([x['word'] for x in it])
for k in ['qwen','gpt2','gemma2','bert']:
    U=np.load(f'/tmp/U_{k}.npy'); ids=np.array([x['token_ids'][k] for x in it],float)
    Uc=U-U.mean(0); Y=np.load(f'/tmp/pca_{k}.npy')
    frac=(Y**2).sum(1)/(Uc**2).sum(1)
    print(f'== {k}: rho(frac var of point in top-3 PCs, tokenid)={spearmanr(frac,ids)[0]:+.3f}; mean frac by cat',{c:round(float(frac[cat==c].mean()),3) for c in np.unique(cat)})
    D=1-U@U.T; np.fill_diagonal(D,np.inf); nb=np.argsort(D,1,kind='stable')[:,:10]
    occ=np.bincount(nb.ravel(),minlength=len(U)); top=np.argsort(-occ)[:6]
    print('   hubs:',[(words[i],int(occ[i]),cat[i][:4],int(ids[i])) for i in top], ' anti-hubs(occ=0):',int((occ==0).sum()))
    print('   rho(k-occurrence, tokenid)=%+.3f  rho(k-occ, cos to centroid)=%+.3f'%(spearmanr(occ,ids)[0], spearmanr(occ,U@(U.mean(0)/np.linalg.norm(U.mean(0))))[0]))
    rk=np.argsort(np.argsort(ids)).astype(float)
    for c in np.unique(cat):
        m=np.where(cat==c)[0]; Dm=D[np.ix_(m,m)]; nbm=np.argsort(Dm,1)[:,:10]
        print(f'   within {c[:8]}: rho(rank, mean rank of 10 same-cat nbrs)={spearmanr(rk[m],rk[m][nbm].mean(1))[0]:+.3f}')
