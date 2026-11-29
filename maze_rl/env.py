"""Sparse-reward goal-conditioned grid maze."""
from __future__ import annotations
import numpy as np

class MazeEnv:
    ACTIONS = ((-1,0),(0,1),(1,0),(0,-1))
    def __init__(self,size=9,max_steps=100,*,goal_reward=10.0,step_penalty=-1.0):
        if size < 5: raise ValueError("size must be at least 5")
        self.size,self.max_steps=size,max_steps
        self.goal_reward,self.step_penalty=float(goal_reward),float(step_penalty)
        self.walls={(1,2),(2,2),(3,2),(5,2),(6,2),(2,4),(3,4),(4,4),(5,4),(6,4),(1,6),(2,6),(4,6),(5,6),(6,6)}
        self._rng=np.random.default_rng()
    def _valid_cells(self):
        return [(r,c) for r in range(self.size) for c in range(self.size) if (r,c) not in self.walls]
    def reset(self,seed=None,*,start=None,goal=None):
        if seed is not None: self._rng=np.random.default_rng(seed)
        cells=self._valid_cells(); pair=self._rng.choice(len(cells),2,replace=False)
        start=cells[int(pair[0])] if start is None else tuple(start)
        goal=cells[int(pair[1])] if goal is None else tuple(goal)
        if start not in cells or goal not in cells or start==goal: raise ValueError("start and goal must be distinct free cells")
        self.position,self.goal=np.array(start),np.array(goal); self.steps=0
        return self._observation(),{"achieved_goal":self.position.copy(),"desired_goal":self.goal.copy()}
    def _normalize(self,pos): return np.asarray(pos,dtype=np.float32)/(self.size-1)
    def _observation(self): return np.concatenate((self._normalize(self.position),self._normalize(self.goal)))
    def goal_observation(self,achieved_goal,desired_goal):
        return np.concatenate((self._normalize(achieved_goal),self._normalize(desired_goal))).astype(np.float32)
    def step(self,action):
        if not 0<=int(action)<4: raise ValueError("action must be 0, 1, 2, or 3")
        candidate=self.position+np.asarray(self.ACTIONS[int(action)])
        if 0<=candidate[0]<self.size and 0<=candidate[1]<self.size and tuple(candidate) not in self.walls: self.position=candidate
        self.steps+=1; success=bool(np.array_equal(self.position,self.goal)); truncated=self.steps>=self.max_steps and not success
        reward=self.goal_reward if success else self.step_penalty
        return self._observation(),reward,success,truncated,{"success":success,"achieved_goal":self.position.copy(),"desired_goal":self.goal.copy(),"distance":int(np.abs(self.position-self.goal).sum())}
    def compute_reward(self,achieved_goal,desired_goal):
        return self.goal_reward if np.array_equal(achieved_goal,desired_goal) else self.step_penalty
