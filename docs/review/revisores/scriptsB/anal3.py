import sys, json, numpy as np
sys.path.insert(0,'/home/claude/ensy')
from ensy.projection import project
from scipy.stats import spearmanr
from sklearn.metrics import silhouette_score
d=json.load(open('/home/claude/ensy/data/dataset.json')); it=d['items']
cat=np.array([x['category'] for x in it]); words=[x['word'] for x in it]
M=json.load(open('/home/claude/ensy/results/main_c2416895b599.json'))
def knnE(Y,K):
    D=((Y[:,None]-Y[None])**2).sum(-1); np.fill_diagonal(D,np.inf); return np.argsort(D,1,kind='stable')[:,:K]
def knnC(U,K):
    D=1-U@U.T; np.fill_diagonal(D,np.inf); return np.argsort(D,1,kind='stable')[:,:K]
def rc(Dv): return Dv.std()/Dv.mean()
from scipy.spatial.distance import pdist
out={}
for k in ['qwen','gpt2','gemma2','bert']:
    U=np.load(f'/tmp/U_{k}.npy').astype(np.float32); ids=np.array([x['token_ids'][k] for x in it],float)
    nb=knnC(U,10); p0=np.mean(cat[nb]==cat[:,None])
    print(f'== {k}: original purity@10={p0:.3f}  rel.contrast pdist(std/mean)={rc(pdist(U)):.3f}')
    for alg in ['pca','tsne','tsne_p30','umap','isomap']:
        Y,diag=project(U,alg); kept=np.array(diag.get('kept',np.arange(len(U))))
        c=cat[kept]; nbY=knnE(Y,10); pY=np.mean(c[nbY]==c[:,None])
        # Silhouette check vs table
        s=silhouette_score(Y,c)
        # PC/density vs frequency proxy
        D2=((Y[:,None]-Y[None])**2).sum(-1); R=np.array([D2[i,nbY[i]].mean() for i in range(len(Y))])
        print(f'  {alg:9s} purity@10={pY:.3f} (delta {pY-p0:+.3f})  s={s:+.3f}  rel.contrast={rc(pdist(Y)):.3f}  rho(logR_proj, tokenid)={spearmanr(np.log(R),ids[kept])[0]:+.3f}')
        if alg=='pca':
            np.save(f'/tmp/pca_{k}.npy',Y)
            print('     PCA axis1 rho(tokenid)=%+.3f; function-word spread along ax1 sd=%.3f vs noun sd=%.3f'%(spearmanr(Y[:,0],ids)[0],Y[cat=='function_word',0].std(),Y[cat=='content_noun',0].std()))
