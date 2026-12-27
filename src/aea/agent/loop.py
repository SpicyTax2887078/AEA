"""Execute an episode and preserve each action and evidence response."""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from aea.utils.io import json_text, write_json


def run_episode(env, policy, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    stop_reason = "max_steps"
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
            if action.type == "stop":
                stop_reason = "no_eligible_actions" if len(actions) == 1 else getattr(
                    policy, "selection_reason", "policy_selected_stop",
                )
            record = {"before":before,"action":asdict(action),"after":after,"reward":reward,
                      "hypotheses":hypotheses,"evidence_package":package,"conflict":conflict,
                      "candidate_actions":[asdict(a) for a in actions],
                      "action_score_breakdown": getattr(policy, "action_scores", []),
                      "rejected_actions": env.rejected_actions,
                      "selection_reason": stop_reason if action.type == "stop" else getattr(policy, "selection_reason", None),
                      "region_scores":env.scores(region) if region is not None else None, **info}
            stream.write(json_text(record)+"\n")
            stream.flush()
            if finished:
                break
    summary = {**env.observe(),"requested_backend":env.config.lmm.backend,"effective_backend":env.client.backend,
               "backend_failures":env.client.failures,"tool_cost":env.tool_spend,
               "expert_cost":env.expert.initial_budget-env.expert.remaining,"expert_queries":len(env.expert.history),
               "expert_attempts":getattr(env.expert,"attempts",len(env.expert.history)),
               "expert_empty_queries":getattr(env.expert,"empty_answers",0),
               "expert_valid_queries":getattr(env.expert,"valid_answers",0),
               "expert_charged_cost":getattr(env.expert,"charged_cost",env.expert.initial_budget-env.expert.remaining),
               "expert_empty_cost_saved":getattr(env.expert,"empty_cost_saved",0.0),
               "runtime":perf_counter()-start,"method":env.method}
    tool_count = sum(stats["calls"] for stats in env.tool_stats.values())
    expert_count = sum(stats["attempts"] for stats in env.expert_stats.values())
    expert_valid = sum(stats["available"] for stats in env.expert_stats.values())
    initial_budget = env.expert.initial_budget
    summary.update(
        stop_reason=stop_reason, expert_budget=initial_budget, tool_budget=env.config.agent.tool_budget,
        expert_budget_utilization=summary["expert_cost"] / initial_budget if initial_budget else None,
        expert_attempted_actions=expert_count,
        expert_unavailable_actions=expert_count - expert_valid,
        expert_answer_rate=expert_valid / expert_count if expert_count else None,
        expert_cost_per_valid_answer=summary["expert_cost"] / expert_valid if expert_valid else None,
        expert_by_type=env.expert_stats,
        expert_unavailable_reasons=env.expert_unavailable_reasons,
        tool_by_type=env.tool_stats,
        tool_available_rate=(sum(stats["available"] for stats in env.tool_stats.values()) / tool_count
                             if tool_count else None),
        tool_assignment_change_rate=(sum(stats["changed_assignment"] for stats in env.tool_stats.values()) / tool_count
                                     if tool_count else None),
        tool_top_share=max((stats["calls"] for stats in env.tool_stats.values()), default=0) / tool_count
                       if tool_count else None,
        initial_clustering=env.cluster_stats,
    )
    write_json(directory/"summary.json",summary)
    write_json(directory/"category_memory.json",env.memory.entries)
    return summary
