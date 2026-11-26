from pathlib import Path
import argparse, csv, json, re
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.api as sm
import matplotlib.pyplot as plt

P=argparse.ArgumentParser(); P.add_argument('--input',default='data'); P.add_argument('--output',default='results'); args=P.parse_args(); D=Path(args.input); O=Path(args.output); O.mkdir(parents=True,exist_ok=True)
GENES='LEP LEPR ADIPOQ ADIPOR1 ADIPOR2 CD8A CD8B GZMA GZMB PRF1 PDCD1 LAG3 HAVCR2 TIGIT MKI67 PCNA IL6 TNF IFNG TGFB1'.split()
EXPOSURES=GENES[:5]; SCORES={'Proliferation':['MKI67','PCNA'],'CD8':['CD8A','CD8B'],'Cytolytic':['GZMA','PRF1'],'Checkpoint':['PDCD1','LAG3','HAVCR2','TIGIT']}; OUTCOMES=list(SCORES)
COMMON=['LumA','LumB','Her2','Basal']
qc=[]; results=[]; samples={}; descript=[]; scorecorr=[]

def read_expr(path):
    rows=[]; names=[]
    with path.open(encoding='utf-8-sig') as f:
        header=f.readline().rstrip('\r\n').split('\t'); assert header[:2]==['Hugo_Symbol','Entrez_Gene_Id']; ids=header[2:]; assert len(set(ids))==len(ids)
        for line in f:
            fields=line.rstrip('\r\n').split('\t')
            if fields[0] in GENES:
                assert len(fields)==len(header), (fields[0],len(fields)); names.append(fields[0]); rows.append(fields[2:])
    assert len(names)==len(set(names))==len(GENES),names
    return pd.DataFrame(rows,index=names,columns=ids).T.apply(pd.to_numeric,errors='coerce')

def load(name,ex,pa,sa):
    e=read_expr(D/ex); p=pd.read_csv(D/pa,sep='\t',comment='#'); s=pd.read_csv(D/sa,sep='\t',comment='#'); assert p.PATIENT_ID.is_unique and s.SAMPLE_ID.is_unique
    cl=s.merge(p,on='PATIENT_ID',validate='many_to_one',suffixes=('','_patient')).set_index('SAMPLE_ID'); j=e.join(cl,how='inner',validate='one_to_one'); eligible=j.loc[(j.SEX=='Female')&(j.SAMPLE_TYPE=='Primary')].copy(); assert eligible.PATIENT_ID.is_unique
    if name=='METABRIC':
        eligible['age']=pd.to_numeric(eligible.AGE_AT_DIAGNOSIS,errors='coerce'); eligible['stage']=pd.to_numeric(eligible.TUMOR_STAGE,errors='coerce').where(lambda x:x.isin([1,2,3,4])); eligible['subtype']=eligible.CLAUDIN_SUBTYPE.where(lambda x:x.isin(COMMON+['Normal','claudin-low'])); eligible['cellularity']=eligible.CELLULARITY.where(lambda x:x.isin(['Low','Moderate','High'])); raw=eligible[GENES].copy()
    else:
        eligible['age']=pd.to_numeric(eligible.AGE,errors='coerce'); st=eligible.AJCC_PATHOLOGIC_TUMOR_STAGE.str.extract(r'^STAGE (IV|III|II|I)(?:[ABC])?$')[0]; eligible['stage']=st.map({'I':1,'II':2,'III':3,'IV':4}); eligible['subtype']=eligible.SUBTYPE.str.replace('BRCA_','',regex=False).where(lambda x:x.isin(COMMON+['Normal'])); assert (eligible[GENES]>=0).all().all(); raw=np.log2(eligible[GENES]+1)
    z=(raw-raw.mean())/raw.std(ddof=1)
    for c in GENES: eligible['z_'+c]=z[c]
    for c,genes in SCORES.items(): eligible[c]=z[genes].mean(axis=1,skipna=False)
    for g in GENES: descript.append(dict(cohort=name,gene=g,n=eligible[g].count(),min=eligible[g].min(),median=eligible[g].median(),max=eligible[g].max(),zeros=int((eligible[g]==0).sum()),missing=int(eligible[g].isna().sum())))
    qc.append(dict(cohort=name,expression_samples=len(e),clinical_patients=len(p),clinical_samples=len(s),matched_samples=len(j),female_primary=len(eligible),unmatched_expression=len(e)-len(j),missing_gene_values=int(eligible[GENES].isna().sum().sum()),age_available=int(eligible.age.notna().sum()),stage_I_IV_available=int(eligible.stage.notna().sum()),subtype_available=int(eligible.subtype.notna().sum()),complete_age_stage_subtype=int(eligible[['age','stage','subtype']].notna().all(axis=1).sum()),BMI_column_present=False,weight_nonmissing=int(eligible.WEIGHT.notna().sum()) if 'WEIGHT' in eligible else None,cellularity_available=int(eligible.cellularity.notna().sum()) if 'cellularity' in eligible else None))
    for a in OUTCOMES:
        for b in OUTCOMES:
            if OUTCOMES.index(a)<OUTCOMES.index(b):
                rr=stats.spearmanr(eligible[a],eligible[b]); scorecorr.append(dict(cohort=name,score1=a,score2=b,rho=rr.statistic,p=rr.pvalue))
    return eligible

def rankz(x):
    r=stats.rankdata(x); return (r-r.mean())/r.std(ddof=1)

def association(df,g,y,covariates):
    x='z_'+g; ds=df[[x,y]+covariates].dropna(); n=len(ds)
    if n<25:return None
    X=rankz(ds[x]); Y=rankz(ds[y]); blocks=[np.ones((n,1))]
    for c in covariates:
        if c in ['stage','subtype','cellularity']:
            blocks.append(pd.get_dummies(ds[c],drop_first=True,dtype=float).to_numpy())
        else: blocks.append(rankz(ds[c]).reshape(-1,1))
    C=np.column_stack(blocks); k=np.linalg.matrix_rank(C); Xr=X-C@np.linalg.lstsq(C,X,rcond=None)[0]; Yr=Y-C@np.linalg.lstsq(C,Y,rcond=None)[0]; r=np.corrcoef(Xr,Yr)[0,1]; dfree=n-k-1
    p=2*stats.t.sf(abs(r)*np.sqrt(dfree/(1-r*r)),dfree)
    se=1/np.sqrt(n-k-2); ci=np.tanh(np.arctanh(r)+np.array([-1,1])*1.95996398454*se)
    # Separate rank-based multivariable regression with heteroscedasticity-robust SE
    fit=sm.OLS(Y,np.column_stack([C,X])).fit(cov_type='HC3'); rci=fit.conf_int()[-1]
    return dict(n=n,rho=r,p=p,ci_low=ci[0],ci_high=ci[1],rank_beta=fit.params[-1],hc3_p=fit.pvalues[-1],hc3_ci_low=rci[0],hc3_ci_high=rci[1],covariates=';'.join(covariates))

for name, ex, pa, sa in [('METABRIC','METABRIC_selected_genes.txt','data_clinical_patient (1).txt','data_clinical_sample (2).txt'),('TCGA','data_mrna_seq_v2_rsem(1).txt','data_clinical_patient (2).txt','data_clinical_sample (1).txt')]:
    d=load(name,ex,pa,sa); samples[name]=d
    def run(family,df,outs,cov,stratum='all'):
        for g in EXPOSURES:
            for y in outs:
                a=association(df,g,y,cov)
                if a is not None: results.append(dict(cohort=name,family=family,stratum=stratum,gene=g,outcome=y,**a))
    run('unadjusted',d,OUTCOMES,[])
    run('age_subtype',d,OUTCOMES,['age','subtype'])
    run('primary_adjusted',d,OUTCOMES,['age','stage','subtype'])
    run('complete_case_unadjusted',d.dropna(subset=['age','stage','subtype']),OUTCOMES,[])
    run('CD8_adjusted',d,['Cytolytic','Checkpoint'],['age','stage','subtype','CD8'])
    run('common_subtypes',d[d.subtype.isin(COMMON)],OUTCOMES,['age','stage','subtype'])
    if name=='METABRIC':
        run('cellularity_adjusted',d,OUTCOMES,['age','stage','subtype','cellularity']); run('cellularity_CD8_adjusted',d,['Cytolytic','Checkpoint'],['age','stage','subtype','cellularity','CD8'])
    for sub in COMMON:
        run('subtype_stratified',d[d.subtype==sub],OUTCOMES,['age','stage'],sub)
    cols=['PATIENT_ID','age','stage','subtype']+(['cellularity'] if name=='METABRIC' else [])+GENES+['z_'+g for g in GENES]+OUTCOMES
    d[cols].to_csv(O/f'{name}_matched_expression_scores.csv',index_label='SAMPLE_ID')
    d.groupby('subtype',dropna=False).agg(eligible=('PATIENT_ID','size'),stage_available=('stage','count')).to_csv(O/f'{name}_subtype_counts.csv')
R=pd.DataFrame(results); R['q']=R.groupby(['cohort','family'])['p'].transform(lambda x:multipletests(x,method='fdr_bh')[1]); R['hc3_q']=R.groupby(['cohort','family'])['hc3_p'].transform(lambda x:multipletests(x,method='fdr_bh')[1]); R.to_csv(O/'all_associations.csv',index=False)
for f in ['unadjusted','primary_adjusted','CD8_adjusted','subtype_stratified','age_subtype','cellularity_adjusted','cellularity_CD8_adjusted','common_subtypes','complete_case_unadjusted']:
    R[R.family==f].to_csv(O/f'{f}.csv',index=False)
A=R[R.cohort=='METABRIC']; B=R[R.cohort=='TCGA']; rep=A.merge(B,on=['family','stratum','gene','outcome'],suffixes=('_METABRIC','_TCGA')); rep['same_direction']=np.sign(rep.rho_METABRIC)==np.sign(rep.rho_TCGA); rep['replicated_FDR']=rep.same_direction&(rep.q_METABRIC<.05)&(rep.q_TCGA<.05); rep['replicated_HC3_FDR']=rep.same_direction&(rep.hc3_q_METABRIC<.05)&(rep.hc3_q_TCGA<.05); rep.to_csv(O/'cross_cohort_replication.csv',index=False)
pd.DataFrame(qc).to_csv(O/'cohort_QC.csv',index=False); pd.DataFrame(descript).to_csv(O/'gene_QC.csv',index=False); pd.DataFrame(scorecorr).to_csv(O/'score_intercorrelations.csv',index=False)
# Forest plots (approximate Fisher intervals, no pooling across platforms)
for family,outs,stem in [('primary_adjusted',OUTCOMES,'Figure_molecular_associations'),('CD8_adjusted',['Cytolytic','Checkpoint'],'Figure_CD8_adjusted')]:
    fig, axes=plt.subplots(2 if len(outs)==4 else 1,2,figsize=(7.8,6.5 if len(outs)==4 else 3.6),sharey=True); axes=np.asarray(axes).ravel()
    for i,(ax,outcome) in enumerate(zip(axes,outs)):
        ax.axvline(0,color='0.55',lw=.8); ax.grid(axis='x',color='0.9',lw=.6); ax.set_title(f'({chr(97+i)}) {outcome}',fontsize=11)
        for n,(cohort,marker,offset) in enumerate([('METABRIC','o',-.13),('TCGA','s',.13)]):
            sub=R[(R.family==family)&(R.outcome==outcome)&(R.cohort==cohort)].set_index('gene').loc[EXPOSURES]; y=np.arange(5)+offset
            ax.errorbar(sub.rho,y,xerr=np.vstack([sub.rho-sub.ci_low,sub.ci_high-sub.rho]),fmt=marker,ms=4,capsize=2,label=cohort if i==0 else None)
        ax.set_yticks(range(5),EXPOSURES); ax.set_xlabel('Partial rank correlation'); ax.set_xlim(-.35,.35)
    axes[0].invert_yaxis(); fig.legend(loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,.99)); fig.tight_layout(rect=(0,0,1,.88)); fig.savefig(O/(stem+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(O/(stem+'.eps'),bbox_inches='tight'); plt.close(fig)
print(pd.DataFrame(qc).to_string(index=False)); print('\nPRIMARY AND CD8 ADJUSTED:'); print(rep[rep.family.isin(['primary_adjusted','CD8_adjusted'])][['family','gene','outcome','n_METABRIC','n_TCGA','rho_METABRIC','q_METABRIC','rho_TCGA','q_TCGA','replicated_FDR','replicated_HC3_FDR']].to_string(index=False)); print('\nSCORES:',pd.DataFrame(scorecorr).to_string(index=False)); print('\nReplication totals:',rep.groupby('family').replicated_FDR.agg(['sum','count']))
