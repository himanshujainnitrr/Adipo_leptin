from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=argparse.ArgumentParser(); P.add_argument('--results',default='results'); P.add_argument('--output',default='figures'); a=P.parse_args()
O=Path(a.output); O.mkdir(parents=True,exist_ok=True)
R=pd.read_csv(Path(a.results)/'primary_adjusted.csv')
plt.rcParams.update({'font.family':'serif','font.serif':['Liberation Serif','DejaVu Serif'],'font.size':11,'axes.linewidth':0.85,'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,'ps.fonttype':42,'pdf.fonttype':42})
genes=['LEP','LEPR','ADIPOQ','ADIPOR1','ADIPOR2']
for outcome in ['Proliferation','CD8','Cytolytic','Checkpoint']:
    fig,ax=plt.subplots(figsize=(4.5,3.4)); fig.subplots_adjust(left=.20,right=.96,bottom=.17,top=.94)
    ax.axvline(0,color='black',lw=.8,ls=':'); ax.set_xlim(-.4,.4); ax.set_xticks(np.arange(-.4,.41,.2)); ax.set_ylim(4.7,-.7)
    for cohort,marker,offset,color in [('METABRIC','o',-.13,'#0072BD'),('TCGA','s',.13,'#D95319')]:
        s=R[(R.cohort==cohort)&(R.outcome==outcome)].set_index('gene').loc[genes]
        ax.errorbar(s.rho,np.arange(5)+offset,xerr=np.vstack([s.rho-s.ci_low,s.ci_high-s.rho]),fmt=marker,color=color,markersize=4.5,elinewidth=1.1,capsize=2.5,label='TCGA-BRCA' if cohort=='TCGA' else cohort)
    ax.set_yticks(np.arange(5),genes); ax.set_xlabel('Partial rank correlation'); ax.legend(loc='lower left' if outcome=='Proliferation' else 'lower right',fontsize=8,frameon=True,edgecolor='black',framealpha=1,fancybox=False)
    fig.savefig(O/f'Molecular_{outcome}.eps'); fig.savefig(O/f'Molecular_{outcome}.png',dpi=300); plt.close(fig)
