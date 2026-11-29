"""CLI for training and analysis."""
import argparse,json
from pathlib import Path

def analyze(results_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    root=Path(results_dir); summary={}
    for method in sorted(p for p in root.iterdir() if p.is_dir()):
        curves=[]
        for f in method.glob("seed_*/metrics.jsonl"): curves.append([json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()])
        if not curves: continue
        final=[next((r.get("eval_success_rate") for r in reversed(c) if "eval_success_rate" in r),None) for c in curves]
        thresholds=[next((r.get("interactions_to_threshold") for r in reversed(c) if "interactions_to_threshold" in r),None) for c in curves]
        summary[method.name]={"seed_count":len(curves),"final_success_rates":final,"interactions_to_threshold":thresholds,"mean_final_success_rate":float(np.mean([x for x in final if x is not None])) if any(x is not None for x in final) else None}
        plt.figure(figsize=(8,5))
        for rows in curves:
            pts=[r for r in rows if "eval_success_rate" in r]; plt.plot([r["env_steps"] for r in pts],[r["eval_success_rate"] for r in pts],alpha=.45)
        plt.title(f"Evaluation success rate: {method.name}"); plt.xlabel("Environment steps"); plt.ylabel("Success rate"); plt.ylim(0,1); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(root/f"{method.name}_learning_curve.png",dpi=160); plt.close()
    (root/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8"); print(json.dumps(summary,indent=2))
def main():
    p=argparse.ArgumentParser(prog="maze_rl"); sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train"); t.add_argument("--agent",choices=("dqn","her","rnd"),required=True); t.add_argument("--seeds",type=int,nargs="+",default=[0]); t.add_argument("--config",default="configs/default.json"); t.add_argument("--results-dir",default="results")
    t.add_argument("--success-threshold",type=float,help="0-1, default 0.8"); t.add_argument("--her-k",type=int,help="0-16, default 4"); t.add_argument("--rnd-scale",type=float,help="0-2, default 0.1"); t.add_argument("--goal-reward",type=float,help="1-20, default 10"); t.add_argument("--step-penalty",type=float,help="-10-0, default -1")
    a=sub.add_parser("analyze"); a.add_argument("--results-dir",default="results"); args=p.parse_args()
    if args.command=="train":
        from .experiment import load_config,train
        cfg=load_config(args.config)
        for key,val,lo,hi in (("success_threshold",args.success_threshold,0.,1.),("her_future_k",args.her_k,0,16),("rnd_bonus_scale",args.rnd_scale,0.,2.),("goal_reward",args.goal_reward,1.,20.),("step_penalty",args.step_penalty,-10.,0.)):
            if val is not None:
                if not lo<=val<=hi: p.error(f"{key} must be in [{lo}, {hi}]")
                cfg[key]=val
        for seed in args.seeds: print(train(args.agent,seed,cfg,args.results_dir))
    else: analyze(args.results_dir)
if __name__=="__main__": main()
