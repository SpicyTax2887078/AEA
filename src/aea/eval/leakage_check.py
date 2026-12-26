"""Regression checks for experiment boundaries."""

import re

FORBIDDEN = {"gt","ground_truth","test_truth","oracle_truth","unknown_classes","hidden_names","true_label"}


def check_observation(value):
    if isinstance(value,dict):
        for key,item in value.items():
            if key.casefold() in FORBIDDEN:
                raise ValueError(f"Hidden field in model-visible payload: {key}")
            check_observation(item)
    elif isinstance(value,(list,tuple)):
        for item in value:
            check_observation(item)


def check_prompt(messages, hidden_names, allow=()):
    forbidden = set(hidden_names)-set(allow)
    content = " ".join(item["text"] for message in messages for item in message["content"] if item["type"]=="text")
    return [name for name in forbidden if re.search(r"(?<!\w)"+re.escape(name)+r"(?!\w)",content,re.IGNORECASE)]


def verify_split(dataset):
    train = set(dataset.training_ids)
    test = set(dataset.test)
    if train & test or set(dataset.known_labeled) & set(dataset.unlabeled_pool):
        raise ValueError("Region split overlaps")
    blocks = {dataset.scene.regions[i].block for i in train}
    if blocks & {dataset.scene.regions[i].block for i in test}:
        raise ValueError("Spatial block leaked across the split")
    if not set(dataset.known_labeled.values()) <= dataset.known_classes:
        raise ValueError("Non-known label leaked into initial training")
    if not set(dataset.oracle_truth) <= set(dataset.unlabeled_pool):
        raise ValueError("Oracle exposes a non-pool record")
