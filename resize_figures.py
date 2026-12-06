# Regenerate compact IEEE-column figures from recorded seed metrics.
import json,numpy as np,matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path
methods=['dqn','her','rnd']; labels=['DQN','HER (k=4)','RND (scale=0.1)']; vals=[]
for m in methods:
 ss=[]
 for seed in range(3):
  row=json.loads((Path('final_results')/m/f'seed_{seed}'/'metrics.jsonl').read_text().splitlines()[-1]);ss.append(row['eval_success_rate'])
 vals.append(ss)
fig,ax=plt.subplots(figsize=(5.1,2.35))
for i,v in enumerate(vals):
 ax.scatter(np.full(3,i)+np.linspace(-.06,.06,3),v,s=24,color='#376996',zorder=3)
 ax.errorbar(i,np.mean(v),yerr=np.std(v,ddof=1),fmt='D',markersize=5,color='#d1495b',capsize=3,zorder=4)
ax.set_xticks(range(3),labels,fontsize=8);ax.set_ylim(0,1.02);ax.set_ylabel('Success rate',fontsize=8);ax.tick_params(axis='y',labelsize=8);ax.grid(axis='y',alpha=.25);fig.tight_layout();fig.savefig('docs/fig_fixed_maze_results.png',dpi=240);plt.close(fig)
walls={(1,2),(2,2),(3,2),(5,2),(6,2),(2,4),(3,4),(4,4),(5,4),(6,4),(1,6),(2,6),(4,6),(5,6),(6,6)}
a=np.zeros((9,9))
for r,c in walls:a[r,c]=1
fig,ax=plt.subplots(figsize=(2.6,2.6));ax.imshow(a,cmap=ListedColormap(['white','#333333']),vmin=0,vmax=1)
ax.set_xticks(np.arange(-.5,9,1),minor=True);ax.set_yticks(np.arange(-.5,9,1),minor=True);ax.grid(which='minor',color='#999',linewidth=.5);ax.tick_params(which='both',bottom=False,left=False,labelsize=7);ax.set_xticks(range(9));ax.set_yticks(range(9));ax.set_xlabel('Column',fontsize=8);ax.set_ylabel('Row',fontsize=8);fig.tight_layout();fig.savefig('docs/fig_fixed_maze.png',dpi=240);plt.close(fig)
