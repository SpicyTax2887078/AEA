"""Masked DQN training on a development scene disjoint from the evaluation target."""

from dataclasses import asdict, replace
import logging
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from aea.agent.hypotheses import Action
from aea.agent.policies import RLPolicy
from aea.eval.evaluate import make_env, prepare, scene_identity
from aea.lmm.client import QwenVLClient
from aea.utils.io import json_text, write_json
from aea.utils.logging import provenance
from .q_network import QNetwork
from .replay import Replay, Transition
from .rewards import make_reward

LOGGER = logging.getLogger(__name__)


def train(development, target, checkpoint, method="aea", episodes=None, seed=None):
    if method not in ("aea","stitched"):
        raise ValueError("Train AEA or stitched sample selection independently")
    seed = development.seed if seed is None else seed
    target_source = scene_identity(target)
    if development.data.name == target.data.name == "synthetic" and development.seed == target.seed:
        development = replace(development,seed=target.seed+101)
    development = replace(development,seed=seed if development.data.name!="synthetic" else development.seed)
    source = scene_identity(development)
    if source == target_source:
        raise ValueError("RL development and target scenes must be disjoint")
    cfg = target.rl
    episodes = cfg.episodes if episodes is None else episodes
    if episodes < 1:
        raise ValueError("Episode count must be positive")
    prepared = prepare(development)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True,exist_ok=True)
    client = QwenVLClient(development.lmm,development.model.device)
    observer = make_reward(prepared.dataset.oracle_truth,prepared.dataset.known_classes,cfg.reward_weights)
    env = make_env(development,prepared,client,method,reward=observer)
    online = QNetwork(len(env.action_vector(Action("stop"))),seed=seed,method=method)
    online.training_sources = [source]
    frozen = QNetwork(len(env.action_vector(Action("stop"))),seed=seed,method=method)
    frozen.copy_from(online)
    replay = Replay(seed)
    write_json(checkpoint.with_suffix(".training_config.json"),{"training":asdict(development),
               "target_identity":target_source,"train_identity":source,"method":method,"episodes":episodes,
               "seed":seed,"provenance":provenance()})
    with checkpoint.with_suffix(".training.jsonl").open("w",encoding="utf-8") as stream, threadpool_limits(limits=1):
        for episode in range(episodes):
            env = make_env(development,prepared,client,method,reward=observer)
            policy = RLPolicy(online,max(.05,cfg.epsilon*(1-episode/max(1,episodes))),seed+episode)
            total, losses = 0., []
            actions = env.get_candidate_actions()
            for _ in range(max(1,development.agent.max_steps)):
                action = policy.select(env,actions)
                vector = env.action_vector(action)
                _,reward,done,info = env.step(action)
                total += reward
                actions = env.get_candidate_actions() if not done else []
                next_values = np.stack([env.action_vector(a) for a in actions]) if actions else None
                replay.append(Transition(vector,reward,next_values))
                if len(replay) >= 8:
                    batch = replay.sample(min(32,len(replay)))
                    values = []
                    for row in batch:
                        next_q = 0. if row.next_actions is None else float(frozen.predict(
                            row.next_actions[int(online.predict(row.next_actions).argmax())][None])[0])
                        values.append(row.reward+cfg.gamma*next_q)
                    losses.append(online.update(np.stack([row.action for row in batch]),np.array(values,dtype=np.float32),cfg.lr))
                    if online.updates % 20 == 0:
                        frozen.copy_from(online)
                stream.write(json_text({"episode":episode,"step":env.t,"action":action,"reward":reward,
                                        "terminal":done,"outcome":info,"remaining":env.expert.remaining})+"\n")
                if done:
                    break
            stream.write(json_text({"episode":episode,"return":total,"mean_loss":float(np.mean(losses)) if losses else None,
                                    "updates":online.updates,"episode_summary":env.observe(),"backend":client.backend})+"\n")
            stream.flush()
            LOGGER.info("train %s episode=%d return=%.4f steps=%d updates=%d",method,episode,total,env.t,online.updates)
    online.save(checkpoint)
    return online
