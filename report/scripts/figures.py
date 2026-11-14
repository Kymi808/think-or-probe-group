"""Rebuild vector figures from the aggregate evidence supplied with the report."""
import gzip
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/think-or-probe-report-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
from export_evidence import HERE, SYSTEMS, LABELS, ARMS

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                     'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
D=json.loads(gzip.decompress((HERE/'evidence/summary.json.gz').read_bytes()))
OUT=HERE/'figures';OUT.mkdir(exist_ok=True)
COLORS=['#45556b','#28699c','#d28621','#1e846e']


def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),metadata={'Creator':'Think-or-Probe report','CreationDate':None})
    plt.close(fig)


fig,ax=plt.subplots(figsize=(9.8,5.2));ax.set_xlim(0,10.8);ax.set_ylim(0,6);ax.axis('off')
def box(x,y,w,h,text,color='#eef2f6'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.06',facecolor=color,edgecolor='#6a7889',linewidth=.9))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=9)
def arrow(a,b):ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#45556b','lw':1.2})
box(.2,4.9,9.6,.8,'Permitted state: auxiliary history + revealed feedback + unserved-item availability')
box(.4,3.6,4,.8,'Frozen response-aware encoder\nCandidate union + Fast scores')
box(5.0,3.6,4.8,.8,'Router: eight cheap summaries + fitted costs\nPicks the resource with highest predicted net value')
arrow((5,4.9),(2.4,4.4));arrow((4.46,4),(5.0,4))
for x,title in zip((.2,2.7,5.2,7.7),('F: Fast\nCheap ranking','S: Slow\nHistory attention','M: Memory\nCollaborative lookup','E: Explore\nHypothetical feedback')):
    box(x,1.9,2.1,.9,title,'#eaf3ef');arrow((7.3,3.6),(x+1.05,2.8))
box(1.4,.3,7.2,.8,'Serve one item → reveal its real recorded response → update state\nRepeated evaluation chooses a resource again at every step')
for x in (1.25,3.75,6.25,8.75):arrow((x,1.9),(5,1.1))
ax.annotate('',xy=(9.9,5.3),xytext=(8.66,.7),arrowprops={'arrowstyle':'->','color':'#45556b','lw':1.2,'connectionstyle':'arc3,rad=0.45'})
ax.text(10.35,3.0,'next\nstep',ha='center',va='center',fontsize=8,color='#45556b')
save(fig,'architecture')

# Full matrix; no favorable exposure or price is omitted.
fig,ax=plt.subplots(figsize=(10,6.0))
matrix=[];labels=[];supported=[]
for system,title in zip(SYSTEMS,LABELS):
    for arm,al in zip(ARMS,('Fast states','Mixture states','Aggregated states')):
        row=[];sup=[]
        for h in (2,5,10):
            for lc in (0.,.001,.01):
                for li in (0.,.01):
                    c=D['routers']['repeated/'+system]['cells'][f'{arm}/h{h}/lc{lc}/li{li}']['comparisons']['first_F_then_F']['reward']
                    row.append(c['mean']/h);sup.append(c['supports_development_contrast'])
        matrix.append(row);supported.append(sup);labels.append(title+' / '+al)
lim=max(abs(np.asarray(matrix)).max(),.001)
im=ax.imshow(matrix,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
for i,row in enumerate(supported):
    for j,yes in enumerate(row):
        if yes:ax.plot(j,i,'o',ms=3.5,color='black')
ax.set_yticks(range(12),labels);ax.set_xticks(range(18),['0/0','0/.01','.001/0','.001/.01','.01/0','.01/.01']*3,rotation=65,ha='right',fontsize=8)
for x in (5.5,11.5):ax.axvline(x,color='white',lw=2)
for y in (2.5,5.5,8.5):ax.axhline(y,color='white',lw=2)
for x,h in ((2.5,2),(8.5,5),(14.5,10)):ax.text(x,-1.1,f'H = {h}',ha='center',fontweight='bold')
ax.set_xlabel('Compute price / deliberate-probe price');fig.colorbar(im,ax=ax,label='Full router − Fast: reward per recommendation',shrink=.75)
save(fig,'repeated-grid')

fig,axes=plt.subplots(1,3,figsize=(10,3.2),sharey=True)
for ax,p,title in zip(axes,('first_F_then_F','router_FS','router_FE'),('Versus Fast','Versus FS','Versus FE')):
    for i,(system,color) in enumerate(zip(SYSTEMS,('#8a8a8a','#28699c','#d28621','#1e846e'))):
        c=D['routers']['repeated/'+system]['cells']['resource_mixture/h5/lc0.0/li0.0']['comparisons'][p]['reward']
        lo,hi=c['ci_adjusted'];ax.plot([lo,hi],[i,i],color=color,lw=2);ax.scatter([c['mean']],[i],color=color,s=35,zorder=3)
    ax.axvline(0,color='gray',lw=.8,ls='--');ax.set_title(title);ax.set_xlabel('Paired five-step reward difference');ax.grid(axis='x',alpha=.2)
    ax.set_xlim(-.04,.16);ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
axes[0].set_yticks(range(4),LABELS);axes[0].invert_yaxis();fig.tight_layout();save(fig,'paired-effects')

fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
action_colors=['#8495aa','#28699c','#956ab2','#d28621']
for ax,lc in zip(axes,(0.,.001,.01)):
    bottom=np.zeros(4)
    for a,color in zip('FSME',action_colors):
        values=np.array([D['routers']['repeated/'+s]['cells'][f'resource_mixture/h5/lc{lc}/li0.0']['metrics']['router_FSME']['all_step_resource_rates'][a] for s in SYSTEMS])*100
        ax.barh(range(4),values,left=bottom,color=color,label=a);bottom+=values
    ax.set_title('Compute price = '+str(lc));ax.set_xlim(0,100);ax.set_xlabel('All served actions (%)');ax.set_yticks(range(4),LABELS)
axes[0].invert_yaxis();fig.tight_layout();h,l=axes[0].get_legend_handles_labels()
fig.legend(h,l,ncol=4,loc='upper center',bbox_to_anchor=(.5,0),frameon=False);save(fig,'action-rates')

fig,axes=plt.subplots(2,2,figsize=(9.2,6.2),sharex=True,sharey=True)
for ax,system,title in zip(axes.flat,SYSTEMS,LABELS):
    for arm,name,color in zip(ARMS,('Fast occupancy','Resource mixture','Router aggregation'),COLORS[1:]):
        values=[D['routers']['repeated/'+system]['cells'][f'{arm}/h{h}/lc0.0/li0.0']['comparisons']['first_F_then_F']['reward']['mean']/h for h in (2,5,10)]
        ax.plot([2,5,10],values,'o--',lw=.8,ms=6,label=name,color=color)
    ax.axhline(0,color='gray',lw=.7);ax.set_title(title);ax.set_xticks([2,5,10]);ax.grid(alpha=.2)
for ax in axes[-1]:ax.set_xlabel('Scored horizon')
for ax in axes[:,0]:ax.set_ylabel('Reward gain per recommendation')
axes[0,0].legend(fontsize=8);fig.tight_layout();save(fig,'exposure-horizon')

names=['S_full__minus__S_null','M_full__minus__M_global','M_full__minus__M_none','E_combined_evoi__minus__E_combined_greedy','E_combined_evoi__minus__E_combined_withheld']
cells=sorted(D['attribution']['cells'],key=lambda c:(ARMS.index(c['arm']),c['prefix'],c['horizon']))
matrix=np.array([[c['contrasts'][n]['mean']/c['horizon'] for c in cells] for n in names]);lim=np.abs(matrix).max()
fig,ax=plt.subplots(figsize=(10,3.3));im=ax.imshow(matrix,cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
ax.set_yticks(range(5),['S: full − null','M: full − global','M: full − none','E: planning − greedy','E: observed − withheld'])
ax.set_xticks(range(27),['p'+str(c['prefix'])+' H'+str(c['horizon']) for c in cells],rotation=90,fontsize=8)
for x in (8.5,17.5):ax.axvline(x,color='white',lw=2)
for x,name in ((4,'Fast occupancy'),(13,'Resource mixture'),(22,'Router aggregation')):ax.text(x,-.9,name,ha='center')
ax.set_xlabel('Starting prefix (p) and scored horizon (H)');fig.colorbar(im,ax=ax,label='Paired reward difference per recommendation',shrink=.85)
save(fig,'attribution-grid')

# Recorded cost-quality operating points; no interpolation is a fitted policy.
fig,ax=plt.subplots(figsize=(8.3,4.4))
cells=D['routers']['repeated/adapt_S_and_E']['cells']
for p,name,color,marker in zip(('router_FSME','router_FS','router_FE','router_FSE'),
                              ('FSME','FS','FE','FSE'),COLORS,('o','s','^','D')):
    mm=[cells[f'resource_mixture/h5/lc{lc}/li{li}']['metrics'][p]
        for lc in (0.,.001,.01) for li in (0.,.01)]
    ax.scatter([m['compute_ms']['mean'] for m in mm],[m['reward']['mean'] for m in mm],
               c=color,marker=marker,s=45,label=name,alpha=.8,edgecolors='white',linewidths=.4)
zero=cells['resource_mixture/h5/lc0.0/li0.0']['metrics']
for a,offset in zip('FSME',((-62,6),(-5,13),(8,-16),(-65,10))):
    m=zero['first_'+a+'_then_F'];x=m['compute_ms']['mean'];y=m['reward']['mean']
    ax.scatter([x],[y],c='black',marker='x',s=40)
    ax.annotate('Always '+a,(x,y),xytext=offset,textcoords='offset points',fontsize=9)
ax.set_xscale('log');ax.set_xlabel('Accounted compute per five-step episode (ms, logarithmic scale)')
ax.set_ylabel('Total recorded reward');ax.grid(alpha=.2);ax.legend(title='Fitted policy; all six price pairs',ncol=4,loc='lower right')
ax.margins(x=.15,y=.2);fig.tight_layout();save(fig,'recorded-cost-quality')

print('Generated seven vector PDF figures from the packaged aggregate evidence.')
