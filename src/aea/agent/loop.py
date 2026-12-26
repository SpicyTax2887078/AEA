"""Execute an episode and preserve each action and evidence response."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from aea.utils.io import json_text, write_json


def run_episode(env, policy, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with (directory/"trajectory.jsonl").open("w",encoding="utf-8") as stream:
        for _ in range(max(1,env.config.agent.max_steps)):
            actions = env.get_candidate_actions()
            action = policy.select(env,actions)
            if action not in actions:
                raise ValueError("Policy selected an action outside the candidate mask")
            region = action.region
            hypotheses = env.planned.get(region)
            package = env.evidence.get(region)
            before = env.observe()
            conflict = env.belief.get_conflict(region) if region is not None else None
            after, reward, finished, info = env.step(action)
            record = {"before":before,"action":asdict(action),"after":after,"reward":reward,
                      "hypotheses":hypotheses,"evidence_package":package,"conflict":conflict,"candidate_actions":[asdict(a) for a in actions],
                      "region_scores":env.scores(region) if region is not None else None, **info}
            stream.write(json_text(record)+"\n")
            stream.flush()
            if finished:
                break
    summary = {**env.observe(),"requested_backend":env.config.lmm.backend,"effective_backend":env.client.backend,
               "backend_failures":env.client.failures,"tool_cost":env.tool_spend,
               "expert_cost":env.expert.initial_budget-env.expert.remaining,"expert_queries":len(env.expert.history),
               "runtime":perf_counter()-start,"method":env.method}
    write_json(directory/"summary.json",summary)
    write_json(directory/"category_memory.json",env.memory.entries)
    return summary
