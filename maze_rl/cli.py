"""Command-line interface for training and analyzing the comparison."""

import argparse
import json
from pathlib import Path

def first_threshold_crossing(rows, threshold):
    """Training env steps at the first evaluation at or above the threshold."""
    for row in rows:
        if row.get("eval_success_rate") is not None and row["eval_success_rate"] >= threshold:
            return row["env_steps"]
    return None


def analyze(results_dir, threshold=0.8):
    import matplotlib.pyplot as plt
    import numpy as np
    root = Path(results_dir)
    summary = {}
    for method_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        curves = []
        for metrics_file in sorted(method_dir.glob("seed_*/metrics.jsonl")):
            rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
            curves.append(rows)
        if not curves:
            continue
        final = [next((r["eval_success_rate"] for r in reversed(c)
                       if "eval_success_rate" in r), None) for c in curves]
        crossing = [first_threshold_crossing(c, threshold) for c in curves]
        reached = [x for x in crossing if x is not None]
        valid = [x for x in final if x is not None]
        summary[method_dir.name] = {
            "seed_count": len(curves),
            "final_success_rates": final,
            "mean_final_success_rate": float(np.mean(valid)) if valid else None,
            "sample_sd_final_success_rate": float(np.std(valid, ddof=1)) if len(valid) > 1 else None,
            # Training environment steps at the first evaluation (every
            # eval_interval episodes) whose success rate met the threshold.
            "env_steps_to_threshold": crossing,
            "seeds_reaching_threshold": len(reached),
            "mean_env_steps_to_threshold_reaching_seeds": float(np.mean(reached)) if reached else None,
        }
        plt.figure(figsize=(8, 5))
        for rows in curves:
            xs = [r["env_steps"] for r in rows if "eval_success_rate" in r]
            ys = [r["eval_success_rate"] for r in rows if "eval_success_rate" in r]
            plt.plot(xs, ys, alpha=0.45)
        plt.axhline(threshold, color="gray", linestyle="--", linewidth=0.8)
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
    train_parser.add_argument("--exclude-eval-pairs", action="store_true",
                              help="keep the evaluation start/goal pairs out of training")
    train_parser.add_argument("--goal-reward", type=float,
                              help="Reward on reaching goal, 1.0-20.0 (default: 10)")
    train_parser.add_argument("--step-penalty", type=float,
                              help="Reward per non-goal step, -10.0 to 0.0 (default: -1)")
    analysis_parser = commands.add_parser("analyze", help="aggregate runs and save learning curves")
    analysis_parser.add_argument("--results-dir", default="results")
    analysis_parser.add_argument("--threshold", type=float, default=0.8)
    heldout_parser = commands.add_parser(
        "heldout", help="evaluate saved checkpoints on start/goal pairs never seen in training")
    heldout_parser.add_argument("--results-dir", default="results")
    heldout_parser.add_argument("--config", default="configs/default.json")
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
        if args.exclude_eval_pairs:
            config["exclude_eval_pairs_from_training"] = True
        for seed in args.seeds:
            print(train(args.agent, seed, config, args.results_dir))
    elif args.command == "analyze":
        analyze(args.results_dir, args.threshold)
    elif args.command == "heldout":
        from .heldout import run
        print(json.dumps(run(args.results_dir, args.config), indent=2))
    else:
        from .experiment import load_config,benchmark_planner
        result=benchmark_planner(load_config(args.config),args.layouts,args.episodes_per_layout)
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
