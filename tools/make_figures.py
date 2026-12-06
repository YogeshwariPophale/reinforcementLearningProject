import json, numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
root=Path('final_results'); methods=['dqn','her','rnd']; labels=['DQN','DQN + HER (k=4)','DQN + RND (scale=0.1)']; rates=[]; inter=[]
for m in methods:
 a=[];b=[]
 for seed in range(3):
  rows=[json.loads(x) for x in (root/m/f'seed_{seed}'/'metrics.jsonl').read_text().splitlines()]
  last=rows[-1]; a.append(last['eval_success_rate']); b.append(last['interactions_to_threshold'])
 rates.append(a);inter.append(b)
fig,ax=plt.subplots(figsize=(7.2,3.1))
x=np.arange(3)
for i,(lab,vals) in enumerate(zip(labels,rates)):
 jitter=np.linspace(-.09,.09,3)
 ax.scatter(np.full(3,i)+jitter,vals,s=34,zorder=3,label='Seed result' if i==0 else None,color='#376996')
 ax.errorbar(i,np.mean(vals),yerr=np.std(vals,ddof=1),fmt='D',color='#d1495b',capsize=4,zorder=4,label='Mean ± sample SD' if i==0 else None)
ax.set_xticks(x,labels);ax.set_ylim(0,1.03);ax.set_ylabel('Held-out start/goal success rate');ax.grid(axis='y',alpha=.25);ax.legend(frameon=False,ncol=2,loc='lower left');fig.tight_layout();fig.savefig('docs/fig_fixed_maze_results.png',dpi=240);plt.close(fig)
# Maze map visual; cell grid matches implementation.
walls={(1,2),(2,2),(3,2),(5,2),(6,2),(2,4),(3,4),(4,4),(5,4),(6,4),(1,6),(2,6),(4,6),(5,6),(6,6)}
arr=np.zeros((9,9));
for r,c in walls:arr[r,c]=1
fig,ax=plt.subplots(figsize=(3.4,3.4));ax.imshow(arr,cmap=ListedColormap(['white','#333333']),vmin=0,vmax=1)
ax.set_xticks(np.arange(-.5,9,1),minor=True);ax.set_yticks(np.arange(-.5,9,1),minor=True);ax.grid(which='minor',color='#999',linewidth=.6);ax.tick_params(which='both',bottom=False,left=False,labelbottom=True,labelleft=True);ax.set_xticks(range(9));ax.set_yticks(range(9));ax.set_xlabel('Column');ax.set_ylabel('Row');ax.set_title('Fixed 9 × 9 training and evaluation maze');fig.tight_layout();fig.savefig('docs/fig_fixed_maze.png',dpi=240);plt.close(fig)
print('saved figures; rates',rates,'threshold',inter)
