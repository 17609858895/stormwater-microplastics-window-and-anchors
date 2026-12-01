"""Matched zero-versus-two local anchors, excluding repeated copies of a published study mean."""
from pathlib import Path
import json,sys,itertools
import numpy as np
import pandas as pd
scripts=Path(__file__).resolve().parent;project=scripts.parent;here=project/'results'/'paired_anchors';here.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(scripts))
from common import load,log10_window
from scipy.optimize import minimize_scalar
def fit(y, intercept, studies):
    """Profile the Gaussian random-intercept likelihood with an intercept as sole fixed effect."""
    groups=pd.factorize(studies)[0];n=np.bincount(groups)
    means=np.bincount(groups,y)/n
    within=np.sum((y-means[groups])**2)
    def profile(logratio, return_parameters=False):
        ratio=np.exp(logratio);weights=n/(1+n*ratio)
        mu=np.average(means,weights=weights)
        rss=within+np.sum(weights*(means-mu)**2);s2=rss/len(y)
        ll=-0.5*(len(y)*(1+np.log(2*np.pi*s2))+np.sum(np.log1p(n*ratio)))
        return (pd.Series([mu]),ratio*s2,s2,ll) if return_parameters else -ll
    best=minimize_scalar(profile,bounds=(-8,6),method="bounded")
    return profile(best.x,True)
d=load();d['label_id']='row-'+d['ID'].astype(str)
flags=d['audit_flag'].fillna('').str.contains('copied');assert flags.sum()==11
for study,g in d.loc[flags].groupby('study'):
 assert g['y_lo'].nunique()==g['y_hi'].nunique()==g['x1_um'].nunique()==g['x2_um'].nunique()==1,(study,g)
 d.loc[g.index,'label_id']='published-mean-'+study
copies=d.loc[flags,['study','label_id','ID','site','y_lo','y_hi']];copies.to_csv(here/'repeated_mean_groups.csv',index=False,encoding='utf-8-sig')
unique=d.drop_duplicates('label_id').reset_index(drop=True);assert len(d)==167 and len(unique)==158 and unique.study.nunique()==26 and len(set(copies.label_id))==2
def fold(train,test,alpha):
 off=lambda v:0. if alpha is None else log10_window(alpha,v.x1_um.to_numpy(),v.x2_um.to_numpy())
 y=train.log10_y.to_numpy()-off(train);beta,tau,sig,_=fit(y,pd.DataFrame({'const':np.ones(len(y))}),train.study.to_numpy())
 return np.broadcast_to(float(beta.iloc[0])+off(test),(len(test),)).copy(),tau,sig
models={'M0':None,'M1':1.6};original=pd.read_csv(project/'results/03_level_models_loso_predictions.csv')
for name,alpha in models.items():
 col=next(c for c in original if c.startswith(name+' '))
 for study,g in d.groupby('study',sort=False):
  pred,t,s=fold(d[d.study!=study],g,alpha);np.testing.assert_allclose(pred,original.loc[g.index,col],atol=1e-6)
rng=np.random.default_rng(42);rows=[];studies=[];draws=[]; summary={}
eligible=[s for s,g in unique.groupby('study',sort=True) if len(g)>=4]
paired_count=sum(sum(unique.study==s)-2 for s in eligible);assert len(eligible)>0
for name,alpha in models.items():
 all_study={}
 for s in eligible:
  g=unique[unique.study==s].reset_index(drop=True);y=g.log10_y.to_numpy();prior,tau,sig=fold(unique[unique.study!=s],g,alpha);w=tau/(tau+sig/2)
  pairs=[]
  for (i,j) in itertools.combinations(range(len(g)),2):
   ix=np.array([i,j]);rest=np.setdiff1d(np.arange(len(g)),ix);assert set(g.loc[ix,'label_id']).isdisjoint(set(g.loc[rest,'label_id']))
   y0=prior[rest];z=float(w*np.mean(y[ix]-prior[ix]));err0=float(np.sum((y[rest]-y0)**2));err2=float(np.sum((y[rest]-(y0+z))**2))
   pairs.append((err0,err2))
   rows.append([name,s,str(g.loc[i,'label_id']),str(g.loc[j,'label_id']),len(rest),err0,err2])
  a=np.asarray(pairs);all_study[s]=a;ea=a.mean(0);n=len(g)-2
  studies.append([name,s,len(g),n,len(a),*ea,float(np.sqrt(ea[0]/n)),float(np.sqrt(ea[1]/n))])
 # For finite anchor choices, equal probability across pairs within study; each test record contributes once in a draw.
 agg=pd.DataFrame([x for x in studies if x[0]==name],columns=['model','study','unique_units','n','pairs','sse0','sse2','rmse0','rmse2'])
 rm0,rm2=np.sqrt(agg[['sse0','sse2']].sum().values/agg.n.sum())
 gen=np.random.default_rng(42)
 for nrep in range(100):
  tot=np.sum([a[gen.integers(len(a))] for a in all_study.values()],axis=0);rr=np.sqrt(tot/paired_count);draws.append([name,nrep,*rr,rr[0]-rr[1]])
 boot=np.random.default_rng(4202);k=len(agg);ids=boot.integers(0,k,(10000,k))
 se=agg[['sse0','sse2']].values;wt=agg.n.to_numpy();rb=np.sqrt(se[ids].sum(1)/wt[ids].sum(1)[:,None]);interval=np.quantile(rb[:,0]-rb[:,1],[.025,.975]);samp=np.array([x[2:4] for x in draws if x[0]==name])
 summary[name]={'eligible_studies':k,'eligible_unique_observations':int(agg.unique_units.sum()),'test_units_per_draw':int(agg.n.sum()),'within_study_anchor_pairs':int(agg.pairs.sum()),'exact_zero_rmse':rm0,'exact_two_rmse':rm2,'absolute_improvement':rm0-rm2,'relative_reduction':1-rm2/rm0,'study_cluster_interval_improvement':interval.tolist(),'studies_with_lower_rmse':int((agg.rmse2<agg.rmse0).sum()),'mean_rmse_over_100_paired_draws':samp.mean(0).tolist(),'macro_mean_study_rmse':[agg.rmse0.mean(),agg.rmse2.mean()]}
pd.DataFrame(rows,columns=['model','study','anchor_1','anchor_2','identical_test_units','SSE_zero','SSE_two']).to_csv(here/'paired_anchor_choices.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(studies,columns=['model','study','unique_units','test_units_per_draw','anchor_choices','expected_SSE_zero','expected_SSE_two','RMSE_zero','RMSE_two']).to_csv(here/'by_study.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(draws,columns=['model','draw','rmse_zero','rmse_two','improvement']).to_csv(here/'paired_draws.csv',index=False)
old=pd.read_csv(project/'results/03_fewshot_summary.csv');initial={}
for k in models:
 name=next(s for s in old.prior.unique() if s.startswith(k+' '));initial[k]=old[old.prior.eq(name)&old.k.isin([0,2])][['k','n_scored','RMSE']].to_dict('records')
out={'unit':'log10 particles per litre','input_rows':len(d),'unique_labels':len(unique),'repeated_rows':int(flags.sum()),'original_unpaired':initial,'matched':summary,'seed':42,'bootstrap_seed':4202,'bootstrap_study_draws':10000}
(here/'results.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),'utf8');print(json.dumps(out,ensure_ascii=False),flush=True)
