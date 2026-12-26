"""Known, open-set, discovery, naming and diagnostic metrics."""

import re

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from aea.perception.clustering import hungarian


def evaluate_predictions(truth, preds, known_classes, *, predicted_k=None, names=None,
                         suggestions=None, diagnostic_tags=None, provenance=None):
    ids = sorted(truth)
    y = np.array([truth[i] for i in ids],dtype=int)
    pred = np.array([preds[i] for i in ids],dtype=str)
    known = np.isin(y,list(known_classes))
    unknown_y = sorted(set(y[~known]))
    novel_mask = np.array([token.startswith(("u:","e:")) for token in pred])
    clusters = sorted(set(pred[novel_mask]))
    overlap = np.array([[np.count_nonzero((y == label)&(pred == group)) for label in unknown_y]
                        for group in clusters],dtype=int).reshape(len(clusters),len(unknown_y))
    assignments = {str(clusters[row]):int(unknown_y[col]) for row,col in hungarian(overlap)}
    mapped = np.array([int(token[2:]) if token.startswith("k:") else assignments.get(token,0) for token in pred])
    good = y==mapped
    discovered = [label for label in unknown_y if np.count_nonzero(good&(y==label))/np.count_nonzero(y==label) >= .5]
    novelty_tp = int(np.count_nonzero(novel_mask&(~known)))
    novelty_fp = int(np.count_nonzero(novel_mask&known))
    novelty_fn = int(np.count_nonzero(~novel_mask&(~known)))
    rank = {}
    if names and suggestions:
        for token,label in assignments.items():
            name = names.get(label)
            if name and not re.fullmatch(r"class_\d+",name):
                guesses = [item.casefold().strip() for item in suggestions.get(token,[])]
                if name.casefold().strip() in guesses:
                    rank[label] = guesses.index(name.casefold().strip())+1
                else:
                    rank[label] = float("inf")
    tags = np.array([(diagnostic_tags or {}).get(i,"natural") for i in ids])
    nuisance = np.isin(tags,["shift","mixture"])
    if predicted_k is None:
        predicted_k = len(clusters)

    def mean(values):
        return float(values.mean()) if len(values) else None

    # Distinguish unresolved holdout regions rather than lumping them into a spurious discovered class.
    partition = [f"unresolved:{i}" if token=="?" else token for i,token in zip(ids,pred)]
    unresolved = pred=="?"
    return {"known_acc":mean(good[known]),"unknown_acc":mean(good[~known]),"all_acc":mean(good),
            "nmi":float(normalized_mutual_info_score(y[~known],np.asarray(partition)[~known])) if unknown_y else None,
            "ari":float(adjusted_rand_score(y[~known],np.asarray(partition)[~known])) if unknown_y else None,
            "novelty_f1":2*novelty_tp/max(1,2*novelty_tp+novelty_fp+novelty_fn),
            "k_hat":int(predicted_k),"k_true":len(unknown_y),"k_error":int(abs(predicted_k-len(unknown_y))),
            "discovery_count":len(discovered),
            "discovery_rate":len(discovered)/len(unknown_y) if unknown_y else None,
            "naming_top1":float(np.mean([value<=1 for value in rank.values()])) if rank else None,
            "naming_top3":float(np.mean([value<=3 for value in rank.values()])) if rank else None,
            "naming_evaluated_classes":len(rank),
            "false_new_class_rate":mean(novel_mask[nuisance]),
            "false_new_shift":mean(novel_mask[tags=="shift"]),
            "false_new_mixture":mean(novel_mask[tags=="mixture"]),
            "coverage":mean(~unresolved),
            "nuisance_coverage":mean((~unresolved)[nuisance]),
            "evidence_traceability":mean(np.array([bool((provenance or {}).get(i)) for i in ids])),
            "support":{"known":int(known.sum()),"unknown":int((~known).sum()),"nuisance":int(nuisance.sum()),
                       "holdout_regions":len(ids)},
            "matching_for_evaluation_only":assignments}
