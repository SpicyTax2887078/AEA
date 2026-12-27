"""Known, open-set, discovery, naming and diagnostic metrics."""

import re

import numpy as np
from sklearn.metrics import adjusted_rand_score, average_precision_score, normalized_mutual_info_score, roc_auc_score, roc_curve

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
            "false_new_known":mean(novel_mask[known]),
            "false_discovery_region_rate":mean(known[novel_mask]),
            "unknown_recall_by_class":{
                int(label):mean(good[y == label]) for label in unknown_y
            },
            "novel_clusters_per_unknown_class":{
                int(label):int(np.unique(pred[(y == label) & novel_mask]).size) for label in unknown_y
            },
            "false_new_shift":mean(novel_mask[tags=="shift"]),
            "false_new_mixture":mean(novel_mask[tags=="mixture"]),
            "coverage":mean(~unresolved),
            "nuisance_coverage":mean((~unresolved)[nuisance]),
            "shift_coverage":mean((~unresolved)[tags == "shift"]),
            "mixture_coverage":mean((~unresolved)[tags == "mixture"]),
            "evidence_traceability":mean(np.array([bool((provenance or {}).get(i)) for i in ids])),
            "support":{"known":int(known.sum()),"unknown":int((~known).sum()),"nuisance":int(nuisance.sum()),
                       "holdout_regions":len(ids), "shift":int((tags == "shift").sum()),
                       "mixture":int((tags == "mixture").sum())},
            "matching_for_evaluation_only":assignments}


def detection_metrics(truth, scores, known_classes):
    """Threshold-free known/unknown detection metrics using test-time novelty scores.

    ``scores`` maps region id -> novelty score (higher = more unknown-like).
    The test truth is used only here, after the episode has finished.
    """
    ids = [i for i in sorted(truth) if i in scores]
    if not ids:
        return {"detection_auroc": None, "detection_auprc": None, "fpr95": None,
                "unknown_recall_at_known_fpr_5": None}
    y = np.array([1 if truth[i] not in known_classes else 0 for i in ids], dtype=int)
    score = np.array([float(scores[i]) for i in ids], dtype=float)
    if len(set(y.tolist())) < 2:
        return {"detection_auroc": None, "detection_auprc": None, "fpr95": None,
                "unknown_recall_at_known_fpr_5": None}
    fpr, tpr, _ = roc_curve(y, score)
    # FPR at 95% TPR (lower is better); use the first crossing point.
    idx = np.flatnonzero(tpr >= 0.95)
    fpr95 = float(fpr[idx[0]]) if len(idx) else None
    idx5 = np.flatnonzero(fpr <= 0.05)
    recall_at_fpr5 = float(tpr[idx5[-1]]) if len(idx5) else None
    return {
        "detection_auroc": float(roc_auc_score(y, score)),
        "detection_auprc": float(average_precision_score(y, score)),
        "fpr95": fpr95,
        "unknown_recall_at_known_fpr_5": recall_at_fpr5,
    }



def threshold_metrics(truth, scores, known_classes, threshold):
    """Report detector operating-point errors before any cluster assignment."""
    known, unknown = [], []
    for region, label in truth.items():
        if region in scores:
            target = known if label in known_classes else unknown
            target.append(scores[region] >= threshold)
    return {
        "detector_known_fpr": float(np.mean(known)) if known else None,
        "detector_unknown_recall": float(np.mean(unknown)) if unknown else None,
        "detector_rejected_regions": int(sum(known) + sum(unknown)),
    }
