"""Reproduce the Coimbra index and the two external aggregate-profile comparisons.
Coimbra subset transcribed in source order from https://archive.ics.uci.edu/static/public/451/data.csv.
External summaries: Mantzoros et al. (2004), Table 2; Ollberding et al. (2013), Table 1.
No individual records are reconstructed from aggregate summaries.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, fisher_exact
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent.parent
F=P/'figures'; F.mkdir(exist_ok=True)
d=pd.read_csv(P/'data'/'coimbra_subset.csv')
assert len(d)==116 and list(d.Classification.value_counts().sort_index())==[52,64]
kL=d.Leptin.median(); kA=d.Adiponectin.median()
def model(L,A):
    l=np.asarray(L)/kL; a=np.asarray(A)/kA
    y=.01/(.1+.2*l/(.5+l))
    D=3.7*a/(1+a)+1.5*(1+a/(.5+a))*y/(1+y)
    h=l/(1+l)
    return l,a,D,h,(D-1)/h
l,a,D,h,bcrit=model(d.Leptin,d.Adiponectin)
b=float(np.median(bcrit)); d['beta_critical']=bcrit
for name,beta in [('reference',b),('five',5.)]:
    I=(1+beta*h)/D; d['index_'+name]=I
    for group,m in [('All',np.ones(len(d),bool)),('Controls',d.Classification==1),('Cancer',d.Classification==2)]:
        print(name,group,int((I[m]<1).sum()),int((I[m]>1).sum()),len(I[m]))
    print('Spearman BMI',spearmanr(I,d.BMI),'log ratio',spearmanr(I,np.log(d.Leptin/d.Adiponectin)))
    table=[[int(((I<1)&(d.Classification==j)).sum()),int(((I>1)&(d.Classification==j)).sum())] for j in [1,2]]
    print('Fisher exact',fisher_exact(table))
    fig,ax=plt.subplots(figsize=(5,3.5)); bins=np.linspace(min(I),max(I),16)
    for j,label,c in [(1,'Controls','#1768a0'),(2,'Cancer','#d65332')]:
        ax.hist(I[d.Classification==j],bins=bins,histtype='step',linewidth=1.6,label=label,color=c)
    ax.axvline(1,color='black',ls='--',lw=1); ax.set(xlabel=r'$\mathcal{I}_i$',ylabel='Frequency'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(F/('beta_reference_histo.eps' if name=='reference' else 'beta_5_0_histo.eps')); plt.close(fig)
for name,xx,yy,xlab,ylab in [('I_vs_BMI',d.BMI,d.index_reference,r'BMI (kg m$^{-2}$)',r'$\mathcal{I}_i$'),('coimbra_acTTER',a,l,r'$a_i$',r'$\ell_i$')]:
    fig,ax=plt.subplots(figsize=(5,3.5));
    for j,label,c in [(1,'Controls','#1768a0'),(2,'Cancer','#d65332')]:
        m=d.Classification==j; ax.scatter(np.asarray(xx)[m],np.asarray(yy)[m],s=18,color=c,label=label)
    if name=='I_vs_BMI': ax.axhline(1,color='black',ls='--',lw=1)
    else: ax.axhline(1,color='black',ls='--',lw=1); ax.axvline(1,color='black',ls='--',lw=1)
    ax.set(xlabel=xlab,ylabel=ylab); ax.legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(F/(name+'.eps')); plt.close(fig)
d.to_csv(P/'results'/'coimbra_index_results.csv',index=False)
e=pd.read_csv(P/'data'/'external_profiles.csv'); _,_,De,he,be=model(e.Leptin_ng_mL,e.Adiponectin_ug_mL); e['beta_critical']=be; e['index_at_coimbra_reference']=(1+b*he)/De; e.to_csv(P/'results'/'external_profile_results.csv',index=False)
print('scales',kL,kA,'reference beta',b); print(e.to_string(index=False))
