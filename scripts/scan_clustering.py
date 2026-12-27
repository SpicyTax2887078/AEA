"""Run a frozen-perception threshold/radius sweep with zero acquisition actions."""

from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from aea.config import load_config
from aea.eval.evaluate import _encode_holdout, _infer, make_env, prepare, write_table
from aea.eval.metrics import evaluate_predictions, threshold_metrics


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--override")
    parser.add_argument("--thresholds", nargs="+", type=float)
    parser.add_argument("--radii", nargs="+", type=float)
    parser.add_argument("--compare-legacy", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.thresholds and any(not 0 <= value <= 1 for value in args.thresholds):
        parser.error("Thresholds must be in [0, 1]")
    if args.radii and any(not 0 < value < float("inf") for value in args.radii):
        parser.error("Radii must be finite and positive")

    config = load_config(args.config, args.override)
    prepared = prepare(config)
    thresholds = args.thresholds or list(dict.fromkeys(
        [prepared.unknown_threshold, config.model.unknown_threshold],
    ))
    radii = args.radii or [config.model.cluster_radius * scale for scale in (.85, 1., 1.15)]
    # Hold test-time assignment radius constant while varying candidate-generation radius.
    assignment_radius = config.model.cluster_assignment_radius or config.model.cluster_radius * 1.7
    rows = []
    with threadpool_limits(limits=1):
        holdout = _encode_holdout(prepared)
        for variant, threshold in product(("configured", "legacy") if args.compare_legacy else ("configured",),
                                          thresholds):
            model = replace(config.model, cluster_assignment_radius=assignment_radius)
            if variant == "legacy":
                model = replace(model, cluster_merge_factor=0., cluster_min_support=1)
            inherited = replace(prepared, unknown_threshold=threshold)
            reference = make_env(replace(config, model=model), inherited, None, method="gcd")
            pool = prepared.dataset.unlabeled_pool
            reference_keys = np.asarray([reference.memory.assignments[i] for i in pool])
            for radius in radii:
                cfg = replace(config, model=replace(model, cluster_radius=radius))
                env = make_env(cfg, inherited, None, method="gcd")
                keys = np.asarray([env.memory.assignments[i] for i in pool])
                shared = np.char.startswith(reference_keys, "u:") & np.char.startswith(keys, "u:")
                pred, _, scores = _infer(env, prepared, holdout)
                truth, known = prepared.dataset.test_truth, prepared.dataset.known_classes
                k = sum(key.startswith("u:") for key in env.prototypes)
                metrics = evaluate_predictions(truth, pred, known, predicted_k=k,
                                               diagnostic_tags=prepared.dataset.diagnostic_tags)
                stats = {key: value for key, value in env.cluster_stats.items() if key != "candidate_sizes"}
                rows.append({
                    "variant": variant, "threshold": threshold, "radius": radius,
                    "assignment_radius": assignment_radius, "reference_radius": config.model.cluster_radius,
                    "jointly_assigned_candidate_regions": int(shared.sum()),
                    "radius_stability_ari": (float(adjusted_rand_score(reference_keys[shared], keys[shared]))
                                             if int(shared.sum()) >= 2 else None),
                    **stats, **threshold_metrics(truth, scores, known, threshold),
                    **{key: value for key, value in metrics.items() if not isinstance(value, dict)},
                })
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_table(output, rows)
    print(f"Wrote {len(rows)} zero-acquisition comparisons to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
