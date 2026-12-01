"""Evaluate Go sequence checkpoints against O1 on paired, candidate-only mock questions."""

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

from run_competition_trial import (
    ALPHA, BASE_TEMPERATURES, PROJECT, RERANK_TEMPERATURES, fusion, joint,
    log_softmax, np, official_matrices, post_bp,
)

sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "experiments")]
import pandas as pd

import plda
from selftest_v6add import splits


SCORE_WEIGHTS = (0.15, 0.35, 0.70)


def predictive_scores(embeddings, enroll, query, between_variance):
    candidate_means = embeddings[np.asarray(enroll)].mean(axis=1)
    query_means = embeddings[np.asarray(query)].mean(axis=1)
    enrolled_count, query_count = len(enroll[0]), len(query[0])
    shrinkage = between_variance / (between_variance + 1 / enrolled_count)
    variance = 1 / query_count + between_variance * (1 - shrinkage)
    candidate_scaled = candidate_means * shrinkage / np.sqrt(variance)
    query_scaled = query_means / np.sqrt(variance)
    # Query-only terms cancel when ranking candidates within the same question.
    return query_scaled @ candidate_scaled.T - (candidate_scaled ** 2).sum(axis=1) / 2


def score_games(path, index, mock_splits):
    with np.load(path) as archive:
        features = np.zeros((len(index), archive["F"].shape[1]), dtype=np.float64)
        rows = archive["rows"]
        assert np.array_equal(rows, np.flatnonzero(index.kind.eq("cand")))
        features[rows] = archive["F"]
    colors, players = index.color.to_numpy(), index.key.to_numpy()
    scores, standalone = {}, {}
    for key, (enroll, query) in mock_splits.items():
        registration = np.concatenate(enroll)
        questions = np.concatenate(query)
        assert np.intersect1d(registration, questions).size == 0
        fit = plda.fit(features[registration], players[registration], colors[registration], alpha=0.15)
        pool_rows = np.concatenate((registration, questions))
        transformed = np.zeros_like(features)
        transformed[pool_rows] = plda.transform(features[pool_rows], colors[pool_rows], fit)
        matrix = predictive_scores(transformed, enroll, query, fit["lam"])
        scores[key] = fusion.rz(matrix)
        standalone[key] = joint.qsc(matrix, np.arange(len(query)))
    metrics = {pool: {k: float(np.concatenate([standalone[pool, draw, k] for draw in joint.DRAWS]).mean())
                      for k in joint.KS} for pool in joint.POOLS}
    return scores, metrics


def store_deltas(results, method, predicted, baseline, seed, pool, counts, truth):
    delta = joint.qsc(predicted, truth) - baseline
    results[method].append((seed, pool, counts.copy(), truth.copy(), delta))


def evaluate(baseline, rerank, scores, seeds, groups, weights, apply_counts, *, baseline_member=None):
    results = {f"{name}_{weight:g}": [] for name in scores for weight in weights}
    baseline_scores = []
    for seed in seeds:
        questions = joint.qsets(seed, groups, "D'")
        base_sets = joint.build_sets(baseline, questions)
        rerank_sets = joint.build_sets(rerank, questions)
        member_sets = {name: joint.build_sets(matrix, questions) for name, matrix in scores.items()}
        if baseline_member is not None:
            baseline_member_sets = joint.build_sets(baseline_member, questions)
        for i, (left, right) in enumerate(zip(base_sets, rerank_sets, strict=True)):
            unit, base_scores, counts, truth = left
            assert right[0] == unit and np.array_equal(right[2], counts) and np.array_equal(right[3], truth)
            base_logp = log_softmax(ALPHA * post_bp(base_scores, counts, BASE_TEMPERATURES))
            rank_logp = log_softmax(ALPHA * post_bp(right[1], counts, RERANK_TEMPERATURES))
            offset = np.logaddexp(base_logp, rank_logp) - np.log(2.0)
            if baseline_member is not None:
                post_unit, evidence, post_counts, post_truth = baseline_member_sets[i]
                assert post_unit == unit and np.array_equal(post_counts, counts) and np.array_equal(post_truth, truth)
                offset += evidence
            grades = joint.qsc(offset, truth)
            baseline_scores.append(grades)
            applies = np.isin(counts, apply_counts)[:, None]
            for name, splits_by_unit in member_sets.items():
                member_unit, evidence, member_counts, member_truth = splits_by_unit[i]
                assert member_unit == unit and np.array_equal(member_counts, counts) and np.array_equal(member_truth, truth)
                evidence = np.where(applies, evidence, 0.0)
                for weight in weights:
                    method = f"{name}_{weight:g}"
                    store_deltas(results, method, offset + weight * evidence, grades, seed,
                                 joint.POOLS.index(unit[0]), counts, truth)
        print(f"Completed paired simulation seed {seed}", flush=True)
    return float(np.concatenate(baseline_scores).mean()), summarize_deltas(results, seeds)


def summarize_deltas(results, seeds):
    summary = {}
    for name, records in results.items():
        seed = np.repeat([row[0] for row in records], [len(row[4]) for row in records])
        pool = np.repeat([row[1] for row in records], [len(row[4]) for row in records])
        count, player, delta = (np.concatenate(values) for values in zip(*(row[2:] for row in records)))
        key = pool * 600 + player
        sums, sizes = np.bincount(key, weights=delta), np.bincount(key)
        cluster_count = (sizes > 0).sum()
        se = np.sqrt(cluster_count / (cluster_count - 1) * ((sums - sizes * delta.mean()) ** 2).sum()) / len(delta)
        summary[name] = dict(delta=float(delta.mean()), cluster_se=float(se),
                             by_pool={label: float(delta[pool == i].mean()) for i, label in enumerate(joint.POOLS)},
                             by_count={k: float(delta[count == k].mean()) for k in joint.KS},
                             by_pool_and_count={label: {k: float(delta[(pool == i) & (count == k)].mean())
                                                        for k in joint.KS} for i, label in enumerate(joint.POOLS)},
                             by_pool_and_seed={label: {s: float(delta[(pool == i) & (seed == s)].mean())
                                                       for s in seeds} for i, label in enumerate(joint.POOLS)},
                             by_seed={s: float(delta[seed == s].mean()) for s in seeds}, questions=len(delta))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, nargs="+")
    parser.add_argument("--embedding", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[23417, 23429, 23441])
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--weights", type=float, nargs="+", default=SCORE_WEIGHTS)
    parser.add_argument("--counts", type=int, nargs="+", choices=joint.KS, default=joint.KS)
    args = parser.parse_args()
    start = monotonic()
    index = pd.read_csv(PROJECT / "data/cache/tests_1111/index.csv")
    mock_splits = splits(index, len(joint.DRAWS))
    paths = list(args.embedding or [])
    for directory in args.train_dir or []:
        paths.extend(sorted(directory.glob("*_candidate_embeddings.npz")))
    if not paths:
        parser.error("No candidate embeddings found")
    matrices, standalone = {}, {}
    for path in paths:
        label = path.name.removesuffix("_candidate_embeddings.npz")
        matrices[label], standalone[label] = score_games(path, index, mock_splits)
        print(f"{label} standalone: {json.dumps(standalone[label])}", flush=True)
    baseline, rerank, _ = official_matrices()
    score, comparisons = evaluate(baseline, rerank, matrices, args.seeds, args.groups, args.weights, args.counts)
    report = dict(standalone=standalone, o1_score=score, comparisons=comparisons,
                  seeds=args.seeds, groups=args.groups, weights=args.weights, counts=args.counts,
                  elapsed_seconds=monotonic()-start)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, value in comparisons.items():
        pools = value["by_pool"]
        print(f"{name}: delta={value['delta']:+.6f}, SE={value['cluster_se']:.6f}, "
              f"simulated public={pools['public']:+.6f}, private={pools['private']:+.6f}", flush=True)


if __name__ == "__main__":
    main()
