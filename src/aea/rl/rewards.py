"""Training-only reward observer; target labels never enter this observer."""

from aea.eval.metrics import evaluate_predictions


def make_reward(train_truth, known, weights):
    # Score only the training scene's query pool, including regions still unqueried.
    truth = dict(train_truth)

    def quality(env):
        pred = {i:env.memory.assignments[i] for i in truth}
        metrics = evaluate_predictions(truth,pred,known)
        confirmed = {label for i,label in env.memory.anchors.items() if i in truth and label not in known}
        denominator = len(set(truth.values())-set(known))
        semantic = len(confirmed)/max(1,denominator)
        return (weights["discovery"]*(metrics["discovery_rate"] or 0.)+
                weights["cluster"]*(metrics["ari"] or 0.)+
                weights["semantic"]*semantic+weights["known"]*(metrics["known_acc"] or 0.))
    return quality
