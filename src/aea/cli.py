"""Command line for data checks, runs, evaluation sweeps and DQN training."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import logging
import os
from pathlib import Path

import numpy as np

from aea.config import load_config
from aea.data.dataset import load_dataset
from aea.eval.evaluate import METHODS, execute_run, prepare, write_table
from aea.eval.leakage_check import verify_split
from aea.lmm.client import QwenVLClient
from aea.utils.io import json_text, write_json
from aea.utils.logging import configure
from aea.utils.viz import budget_plot

LOGGER = logging.getLogger(__name__)


def parser():
    root = argparse.ArgumentParser(prog="aea")
    sub = root.add_subparsers(dest="command",required=True)
    for name in ("prepare","run","smoke","evaluate","train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config",default="configs/smoke.yaml")
        cmd.add_argument("--override")
        cmd.add_argument("--seed",type=int)
        cmd.add_argument("--split-seed",type=int)
        cmd.add_argument("--out")
        cmd.add_argument("--device")
        cmd.add_argument("--gpu")
        cmd.add_argument("--encoder",choices=("pca","spectral_cnn"))
        cmd.add_argument("--max-pool",type=int)
        cmd.add_argument("--max-steps",type=int)
        cmd.add_argument("--lmm-backend","--lmm_backend",choices=("mock","qwen2-vl-7b","qwen2-vl-2b"))
        cmd.add_argument("--strict-lmm",action="store_true")
        cmd.add_argument("--lmm-log","--lmm_log",action="store_true")
        cmd.add_argument("--policy",choices=("heuristic","random","lmm","rl"))
        cmd.add_argument("--budget",type=float)
        cmd.add_argument("--method",choices=METHODS,default="aea")
        cmd.add_argument("--checkpoint")
    sub.choices["evaluate"].add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    sub.choices["evaluate"].add_argument("--budgets",nargs="+",type=float)
    sub.choices["evaluate"].add_argument("--seeds",nargs="+",type=int)
    sub.choices["evaluate"].add_argument("--stitched-checkpoint")
    sub.choices["train"].add_argument("--train-config")
    sub.choices["train"].add_argument("--episodes",type=int)
    return root


def _apply(config,args):
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
    if args.seed is not None:
        config.seed = args.seed
    data = {"seed":args.split_seed,"max_pool":args.max_pool}
    model = {"device":args.device,"encoder":args.encoder}
    agent = {"policy":args.policy,"budget":args.budget,"max_steps":args.max_steps}
    lmm = {"backend":args.lmm_backend,"fallback":False if args.strict_lmm else None,
           "log":True if args.lmm_log else None}
    for key,values in (("data",data),("model",model),("agent",agent),("lmm",lmm)):
        setattr(config,key,replace(getattr(config,key),**{k:v for k,v in values.items() if v is not None}))
    return config


def _aggregate(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["method"],row["budget"]),[]).append(row)
    result = []
    for (method,budget),sub in groups.items():
        values = {"method":method,"budget":budget,"n":len(sub)}
        for key in sub[0]:
            if key in {"method","seed","budget","k_true"}:
                continue
            data = [r.get(key) for r in sub if isinstance(r.get(key),(int,float))]
            if data:
                values[key+"_mean"],values[key+"_std"] = float(np.mean(data)),float(np.std(data))
        result.append(values)
    return result


def main(argv=None):
    configure()
    args=parser().parse_args(argv)
    cfg=_apply(load_config(args.config,args.override),args)
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(args.out or Path(cfg.eval.output_dir)/suffix)
    if args.command == "prepare":
        data = load_dataset(cfg.data,cfg.seed)
        verify_split(data)
        result = {"dataset":cfg.data.name,"shape":data.scene.cube.shape,
                  "wavelength_nm":data.scene.wavelengths,"known_labeled":len(data.known_labeled),
                  "unlabeled_pool":len(data.unlabeled_pool),"test_regions":len(data.test),
                  "given_known_classes":sorted(data.known_classes)}
        if args.out:
            output.mkdir(parents=True,exist_ok=True)
            write_json(output/"data_check.json",result)
        print(json_text(result,indent=2))
    elif args.command == "train":
        from aea.rl.train import train
        train_path = args.train_config or cfg.rl.train_config
        development = load_config(train_path) if train_path else cfg
        if args.device or args.gpu:
            development.model.device = cfg.model.device
        if args.encoder:
            development.model.encoder = cfg.model.encoder
        if args.lmm_backend:
            development.lmm.backend = cfg.lmm.backend
        development.lmm.fallback = cfg.lmm.fallback
        checkpoint = args.checkpoint or args.out or cfg.rl.checkpoint or str(output/"q_network.npz")
        train(development,cfg,checkpoint,args.method,args.episodes,args.seed)
        print(f"Saved {checkpoint}")
    elif args.command == "evaluate":
        output.mkdir(parents=True,exist_ok=True)
        rows = []
        client = QwenVLClient(cfg.lmm,cfg.model.device)
        for seed in args.seeds or cfg.eval.seeds:
            base = replace(cfg,seed=seed)
            prepared = prepare(base)
            for method in args.methods:
                for budget in args.budgets if args.budgets is not None else cfg.eval.budget_levels:
                    policy = cfg.agent.policy
                    checkpoint = args.checkpoint
                    if method == "stitched":
                        checkpoint = args.stitched_checkpoint
                        policy = "rl" if checkpoint else "heuristic"
                    elif method != "aea":
                        policy = "heuristic"
                    elif checkpoint:
                        policy = "rl"
                    this = replace(base,agent=replace(cfg.agent,budget=budget,policy=policy))
                    run = output/f"{method}_s{seed}_b{budget:g}"
                    metrics,summary = execute_run(this,run,method,prepared,checkpoint,client)
                    rows.append({"method":method,"seed":seed,"budget":budget,
                                 **{k:v for k,v in metrics.items() if not isinstance(v,dict)},
                                 **{k:summary[k] for k in ("expert_cost","expert_queries","tool_cost","tool_calls",
                                                           "runtime","effective_backend")}})
                    write_table(output/"runs.csv",rows)
        write_table(output/"aggregate.csv",_aggregate(rows))
        write_json(output/"runs.json",rows)
        budget_plot(rows,output/"budget_curve.png")
        print(f"Evaluation saved to {output}")
    else:
        if args.command == "smoke" and args.lmm_backend is None:
            cfg.lmm.backend = "mock"
        if args.command == "smoke" and cfg.data.name != "synthetic" and args.max_pool is None:
            cfg.data.max_pool = 60
        if args.command == "smoke" and args.max_steps is None:
            cfg.agent.max_steps = min(18,cfg.agent.max_steps)
        execute_run(cfg,output,args.method,checkpoint=args.checkpoint)
        print(f"Run saved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
