"""Command-line interface for training and analyzing the comparison."""

import argparse
import json
from pathlib import Path

def analyze(results_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    root = Path(results_dir)
    summary = {}
    for method_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        curves = []
        for metrics_file in method_dir.glob("seed_*/metrics.jsonl"):
            rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
            curves.append(rows)
        if not curves:
            continue
        final = [next((r.get("eval_success_rate") for r in reversed(c)
                       if "eval_success_rate" in r), None) for c in curves]
        threshold_steps = [next((r.get("interactions_to_threshold") for r in reversed(c)
                                 if "interactions_to_threshold" in r), None) for c in curves]
        summary[method_dir.name] = {"seed_count": len(curves), "final_success_rates": final,
                                    "interactions_to_threshold": threshold_steps,
                                    "mean_final_success_rate": float(np.nanmean(
                                        [x for x in final if x is not None])) if any(x is not None for x in final) else None}
        plt.figure(figsize=(8, 5))
        for rows in curves:
            xs = [r["env_steps"] for r in rows if "eval_success_rate" in r]
            ys = [r["eval_success_rate"] for r in rows if "eval_success_rate" in r]
            plt.plot(xs, ys, alpha=0.45)
        plt.title(f"Evaluation success rate: {method_dir.name}")
        plt.xlabel("Environment steps")
        plt.ylabel("Success rate")
        plt.ylim(0, 1)
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(root / f"{method_dir.name}_learning_curve.png", dpi=160)
        plt.close()
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(prog="maze_rl")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train one method across one or more seeds")
    train_parser.add_argument("--agent", choices=("dqn", "her", "rnd"), required=True)
    train_parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    train_parser.add_argument("--config", default="configs/default.json")
    train_parser.add_argument("--results-dir", default="results")
    train_parser.add_argument("--success-threshold", type=float,
                              help="Interaction metric threshold, 0.0-1.0 (default from config: 0.80)")
    train_parser.add_argument("--her-k", type=int,
                              help="HER future goals per transition, 0-16 (default from config: 4)")
    train_parser.add_argument("--rnd-scale", type=float,
                              help="RND novelty bonus multiplier, 0.0-2.0 (default from config: 0.10)")
    train_parser.add_argument("--goal-reward", type=float,
                              help="Reward on reaching goal, 1.0-20.0 (default: 10)")
    train_parser.add_argument("--step-penalty", type=float,
                              help="Reward per non-goal step, -10.0 to 0.0 (default: -1)")
    analysis_parser = commands.add_parser("analyze", help="aggregate runs and save learning curves")
    analysis_parser.add_argument("--results-dir", default="results")
    planner_parser = commands.add_parser("planner", help="benchmark shortest-path reference on held-out layouts")
    planner_parser.add_argument("--config",default="configs/default.json")
    planner_parser.add_argument("--layouts",type=int,default=5)
    planner_parser.add_argument("--episodes-per-layout",type=int,default=20)
    args = parser.parse_args()
    if args.command == "train":
        from .experiment import load_config, train

        config = load_config(args.config)
        overrides = (("success_threshold", args.success_threshold, 0.0, 1.0),
                     ("her_future_k", args.her_k, 0, 16),
                     ("rnd_bonus_scale", args.rnd_scale, 0.0, 2.0),
                     ("goal_reward", args.goal_reward, 1.0, 20.0),
                     ("step_penalty", args.step_penalty, -10.0, 0.0))
        for key, value, low, high in overrides:
            if value is not None:
                if not low <= value <= high:
                    parser.error(f"--{key.replace('_', '-')} must be in [{low}, {high}]")
                config[key] = value
        for seed in args.seeds:
            print(train(args.agent, seed, config, args.results_dir))
    elif args.command == "analyze":
        analyze(args.results_dir)
    else:
        from .experiment import load_config,benchmark_planner
        result=benchmark_planner(load_config(args.config),args.layouts,args.episodes_per_layout)
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
