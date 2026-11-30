"""Shortest-path reference policy for fully observed maze layouts."""

from collections import deque


class ShortestPathPlanner:
    """Replan with BFS after every step; optimal for this unit-cost grid."""

    def act(self, env):
        start=tuple(int(x) for x in env.position)
        goal=tuple(int(x) for x in env.goal)
        queue=deque([start]); parent={start:None}; action_from={}
        while queue:
            pos=queue.popleft()
            if pos==goal: break
            for action,(dr,dc) in enumerate(env.ACTIONS):
                nxt=(pos[0]+dr,pos[1]+dc)
                if (0<=nxt[0]<env.size and 0<=nxt[1]<env.size
                    and nxt not in env.walls and nxt not in parent):
                    parent[nxt]=pos; action_from[nxt]=action; queue.append(nxt)
        if goal not in parent:
            # Signal a deterministic failure when the goal is unreachable.
            return None
        node=goal
        while parent[node]!=start:
            node=parent[node]
        return action_from[node]
