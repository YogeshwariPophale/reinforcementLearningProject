"""Run BFS reference on five connected held-out layouts."""
from collections import deque
import json
import numpy as np
SIZE=9
BASE={(1,2),(2,2),(3,2),(5,2),(6,2),(2,4),(3,4),(4,4),(5,4),(6,4),(1,6),(2,6),(4,6),(5,6),(6,6)}
ACTIONS=((-1,0),(0,1),(1,0),(0,-1))
def path(start,goal,walls):
 q=deque([start]); prev={start:None}; via={}
 while q:
  p=q.popleft()
  if p==goal: break
  for a,(dr,dc) in enumerate(ACTIONS):
   n=(p[0]+dr,p[1]+dc)
   if 0<=n[0]<SIZE and 0<=n[1]<SIZE and n not in walls and n not in prev: prev[n]=p;via[n]=a;q.append(n)
 if goal not in prev:return None
 n=goal
 while prev[n]!=start:n=prev[n]
 return via[n]
def connected(walls):
 free={(r,c) for r in range(SIZE) for c in range(SIZE)}-walls; seen={next(iter(free))};q=list(seen)
 while q:
  r,c=q.pop()
  for dr,dc in ACTIONS:
   n=(r+dr,c+dc)
   if n in free and n not in seen:seen.add(n);q.append(n)
 return seen==free
def main():
 rng=np.random.default_rng(91000); candidates=[(r,c) for r in range(1,SIZE-1) for c in range(1,SIZE-1) if (r,c) not in BASE]; reports=[]
 for layout in range(5):
  while True:
   walls=BASE|{candidates[int(i)] for i in rng.choice(len(candidates),4,replace=False)}
   if connected(walls):break
  free=sorted({(r,c) for r in range(SIZE) for c in range(SIZE)}-walls); lengths=[]
  for ep in range(20):
   pair=np.random.default_rng(91000+layout*10000+ep).choice(len(free),2,replace=False); start,goal=free[int(pair[0])],free[int(pair[1])]; n=0;pos=start
   while pos!=goal and n<100:
    a=path(pos,goal,walls);dr,dc=ACTIONS[a];pos=(pos[0]+dr,pos[1]+dc);n+=1
   if pos==goal:lengths.append(n)
  reports.append({"layout":layout,"success_rate":len(lengths)/20,"mean_success_steps":float(np.mean(lengths))})
 print(json.dumps({"success_rate":float(np.mean([x["success_rate"] for x in reports])),"per_layout":reports},indent=2))
if __name__=="__main__":main()
