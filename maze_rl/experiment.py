"""Training and evaluation loops for reproducible runs."""
from __future__ import annotations
import json,random
from pathlib import Path
import numpy as np
import torch
from .agents import DQNAgent
from .env import MazeEnv
from .replay import EpisodeTransition,ReplayBuffer

def load_config(path): return json.loads(Path(path).read_text(encoding="utf-8"))
def evaluate(agent,env,episodes,seed):
    pairs=[]
    for ep in range(episodes):
        env.reset(seed=seed+ep); pairs.append((tuple(env.position.tolist()),tuple(env.goal.tolist())))
    successes=[]; lengths=[]
    for start,goal in pairs:
        obs,_=env.reset(start=start,goal=goal); done=False; n=0; success=False
        while not done:
            action=agent.act(obs,explore=False); obs,_,term,trunc,_=env.step(action); n+=1; success=term; done=term or trunc
        successes.append(float(success))
        if success: lengths.append(n)
    return {"success_rate":float(np.mean(successes)),"mean_success_steps":float(np.mean(lengths)) if lengths else None}
def threshold_interactions(agent,env,episodes,seed,threshold):
    count=steps=0
    for ep in range(episodes):
        env.reset(seed=seed+ep); start,goal=tuple(env.position.tolist()),tuple(env.goal.tolist())
        obs,_=env.reset(start=start,goal=goal); done=False; success=False
        while not done:
            action=agent.act(obs,explore=False); obs,_,term,trunc,_=env.step(action); steps+=1; success=term; done=term or trunc
        count+=int(success)
        if ep+1>=int(np.ceil(episodes*threshold)) and count/(ep+1)>=threshold: return steps
    return None
def train(agent_name,seed,config,output_root):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg=dict(config,agent=agent_name)
    env=MazeEnv(cfg["maze_size"],cfg["max_episode_steps"],goal_reward=cfg["goal_reward"],step_penalty=cfg["step_penalty"])
    agent=DQNAgent(cfg,seed); replay=ReplayBuffer(cfg["replay_capacity"])
    run=Path(output_root)/agent_name/f"seed_{seed}"; run.mkdir(parents=True,exist_ok=True)
    (run/"config.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    eval_env=MazeEnv(cfg["maze_size"],cfg["max_episode_steps"],goal_reward=cfg["goal_reward"],step_penalty=cfg["step_penalty"])
    env_steps=0
    with (run/"metrics.jsonl").open("w",encoding="utf-8") as out:
        for ep in range(cfg["train_episodes"]):
            obs,info=env.reset(seed=seed*100000+ep); episode=[]; done=False; losses=[]; total=0.
            while not done:
                action=agent.act(obs); nxt,reward,term,trunc,next_info=env.step(action)
                intrinsic=agent.intrinsic_reward(next_info["achieved_goal"])
                shaped=reward+(cfg["rnd_bonus_scale"]*intrinsic if agent_name=="rnd" else 0.)
                episode.append(EpisodeTransition(obs.copy(),action,shaped,nxt.copy(),term,info["achieved_goal"].copy(),next_info["achieved_goal"].copy(),info["desired_goal"].copy()))
                obs,info=nxt,next_info; total+=reward; env_steps+=1; done=term or trunc
                if env_steps>=cfg["warmup_steps"] and env_steps%cfg["train_frequency"]==0:
                    loss=agent.update(replay.sample(cfg["batch_size"],agent.rng))
                    if loss is not None: losses.append(loss)
            replay.extend_episode(episode,future_k=cfg["her_future_k"] if agent_name=="her" else 0,env=env,rng=agent.rng)
            row={"episode":ep+1,"env_steps":env_steps,"success":bool(episode[-1].terminated),"episode_steps":len(episode),"extrinsic_return":total,"loss":float(np.mean(losses)) if losses else None}
            if (ep+1)%cfg["eval_interval"]==0 or ep==0:
                row.update({f"eval_{k}":v for k,v in evaluate(agent,eval_env,cfg["eval_episodes"],70000).items()})
                row["interactions_to_threshold"]=threshold_interactions(agent,eval_env,cfg["eval_episodes"],70000,cfg["success_threshold"])
            out.write(json.dumps(row)+"\n"); out.flush()
    torch.save(agent.online.state_dict(),run/"q_network.pt")
    return run
