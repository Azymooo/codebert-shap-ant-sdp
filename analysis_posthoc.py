import pandas as pd, numpy as np, json, warnings
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from scipy import stats
warnings.filterwarnings('ignore')
F='full/'
tc=pd.read_csv(F+'token_counts.csv'); tc=tc[tc.version.astype(str)=='1.7'][['name','n_tokens']]
P=[pd.read_csv(F+f'stage2_seed{i}_test_predictions.csv').merge(tc,on='name') for i in range(5)]
out={}
def lg(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
# ---- A. logistic regression with and without the model probability
rows=[]
for s,d in enumerate(P):
    y=d.label.values; x0=np.log(d.n_tokens.values); z=lg(d.prob.values)
    X0=sm.add_constant(x0); X1=sm.add_constant(np.column_stack([x0,z]))
    m0=sm.Logit(y,X0).fit(disp=0); m1=sm.Logit(y,X1).fit(disp=0)
    lr=2*(m1.llf-m0.llf); p=stats.chi2.sf(lr,1)
    a0=roc_auc_score(y,m0.predict(X0)); a1=roc_auc_score(y,m1.predict(X1))
    # model alone
    mz=sm.Logit(y,sm.add_constant(z)).fit(disp=0); lr_len=2*(m1.llf-mz.llf)
    # repeated CV out-of-sample AUC
    rskf=RepeatedStratifiedKFold(n_splits=5,n_repeats=20,random_state=1)
    c0=[];c1=[];cz=[]
    A0=x0[:,None]; A1=np.column_stack([x0,z]); Az=z[:,None]
    for tr,te in rskf.split(A0,y):
        for A,L in ((A0,c0),(A1,c1),(Az,cz)):
            clf=LogisticRegression(penalty=None,max_iter=1000).fit(A[tr],y[tr]); L.append(roc_auc_score(y[te],clf.predict_proba(A[te])[:,1]))
    rows.append(dict(seed=s,n=len(y),coef_logn=m1.params[1],coef_z=m1.params[2],or_z=np.exp(m1.params[2]),p_z_wald=m1.pvalues[2],lrt_chi2=lr,lrt_p=p,
        lrt_len_added_to_model_chi2=lr_len, lrt_len_p=stats.chi2.sf(lr_len,1),
        auc_len_in=a0,auc_len_model_in=a1,cv_auc_len=np.mean(c0),cv_auc_len_model=np.mean(c1),cv_auc_model=np.mean(cz),
        mcfadden_len=1-m0.llf/m0.llnull, mcfadden_both=1-m1.llf/m1.llnull))
A=pd.DataFrame(rows); A.to_csv('posthoc_logistic.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(A.round(4).T)
print(A.drop(columns='seed').agg(['mean','std']).round(4).T)
# ---- B. ROC-AUC within length bands
edges=[0,150,300,510,1000,2000,10**6]; labs=['1-150','151-300','301-510','511-1000','1001-2000','>2000']
rows=[]
rng=np.random.default_rng(0)
for b,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
    aucs=[];tok=[]
    for d in P:
        m=d[(d.n_tokens>lo)&(d.n_tokens<=hi)]
        aucs.append(roc_auc_score(m.label,m.prob) if 0<m.label.sum()<len(m) else np.nan)
    m=P[2][(P[2].n_tokens>lo)&(P[2].n_tokens<=hi)]
    tokauc=roc_auc_score(m.label,m.n_tokens) if 0<m.label.sum()<len(m) else np.nan
    # bootstrap CI reference model
    bs=[]
    if 0<m.label.sum()<len(m):
        for _ in range(2000):
            r=m.sample(len(m),replace=True,random_state=int(rng.integers(1e9)))
            if 0<r.label.sum()<len(r): bs.append(roc_auc_score(r.label,r.prob))
    rows.append(dict(band=labs[b],files=len(m),defective=int(m.label.sum()),rate=m.label.mean(),auc_mean=np.nanmean(aucs),auc_sd=np.nanstd(aucs,ddof=1),auc_min=np.nanmin(aucs),auc_max=np.nanmax(aucs),
        auc_ref=aucs[2],ci_lo=np.percentile(bs,2.5) if bs else np.nan,ci_hi=np.percentile(bs,97.5) if bs else np.nan,tok_auc_ref=tokauc))
B=pd.DataFrame(rows); B.to_csv('posthoc_bands.csv',index=False); print(B.round(3))
# pooled within-band (stratified) estimate: mean AUC weighted by pairs? report Mantel-Haenszel-like: average of band AUCs weighted by pos*neg
w=[];a=[]
for d in P:
    ws=0;s=0
    for lo,hi in zip(edges[:-1],edges[1:]):
        m=d[(d.n_tokens>lo)&(d.n_tokens<=hi)]
        if 0<m.label.sum()<len(m):
            wt=m.label.sum()*(len(m)-m.label.sum()); ws+=wt; s+=wt*roc_auc_score(m.label,m.prob)
    a.append(s/ws)
print('pairs-weighted within-band AUC per seed',np.round(a,3),'mean',np.mean(a).round(3),'sd',np.std(a,ddof=1).round(3))
# same for token count within bands
ws=0;s=0
for lo,hi in zip(edges[:-1],edges[1:]):
    m=P[2][(P[2].n_tokens>lo)&(P[2].n_tokens<=hi)]
    if 0<m.label.sum()<len(m):
        wt=m.label.sum()*(len(m)-m.label.sum()); ws+=wt; s+=wt*roc_auc_score(m.label,m.n_tokens)
print('token-count within-band pooled AUC',round(s/ws,3))
json.dump(dict(pooled_within_band_auc_by_seed=a),open('posthoc_pooled.json','w'))
# ---- C. Wilcoxon on the deletion test
d=pd.read_csv(F+'deletion_test_by_file.csv'); d=d[d.status=='ok']
rows=[]
for k,g in d.groupby('k'):
    diff=(g.drop_top-g.drop_random).values; n=len(diff)
    res=stats.wilcoxon(diff,alternative='greater',method='auto')
    # rank-biserial = (W+ - W-)/(n(n+1)/2); W+ is statistic for 'greater'
    wplus=res.statistic; tot=n*(n+1)/2; rb=(wplus-(tot-wplus))/tot
    z=stats.norm.isf(res.pvalue) if res.pvalue>0 else np.nan
    rows.append(dict(k=k,n=n,W=wplus,p=res.pvalue,rank_biserial=rb,n_top_gt_random=int((diff>0).sum()),median_diff=np.median(diff),mean_diff=diff.mean()))
C=pd.DataFrame(rows); print(C); C.to_csv('posthoc_wilcoxon.csv',index=False)
# ---- D. Spearman correlations with n
m=P[2]
print('spearman prob~tokens all',stats.spearmanr(m.prob,m.n_tokens),len(m))
t=m[m.n_tokens>510]; print('truncated',stats.spearmanr(t.prob,t.n_tokens),len(t))
c=pd.read_csv(F+'concentration_by_file.csv'); print('base~tokens n',len(c),stats.spearmanr(c.base,c.n_tokens))
print('spearman prob~tokens per seed',[round(stats.spearmanr(d_.prob,d_.n_tokens)[0],3) for d_ in P])
