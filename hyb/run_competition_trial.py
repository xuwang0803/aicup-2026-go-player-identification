"""Read-only O1 replay and out-of-fold contextual single-game reranking trial."""

import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


PROJECT = Path(".")
RUNS = PROJECT / "runs"
FEATURES = RUNS / "round6_1121/cline28/N24"
FINGERPRINT = RUNS / "round9_1122/meta_fp/mfpO1.npz"
LIBS = RUNS / "levers_night_1117"
sys.path[:0] = [str(LIBS / "local"), str(LIBS / "joint")]
import jlib as joint
import vlib as fusion


BASE_TEMPERATURES = dict(zip(joint.KS, (0.198, 0.140, 0.123, 0.127)))
RERANK_TEMPERATURES = dict(zip(joint.KS, (0.196, 0.140, 0.123, 0.127)))
ALPHA = 0.73
TOP = 20
FOLDS = 5
FEATURE_NAMES = (
    "base-versus-rerank", "global-sharpness", "BP-influence", "fingerprint",
    "route-by-agreement", "route-by-confidence", "BP-by-confidence",
    "fingerprint-by-confidence", "fingerprint-by-BP-movement",
)


def member_mean(specs, keys):
    sums = {key: np.zeros((600, 600)) for key in keys}
    for path, name in specs:
        with np.load(path) as archive:
            for key in keys:
                sums[key] += fusion.rz(archive[f"{name}|1500|{fusion.ks(key)}"])
    return {key: value / len(specs) for key, value in sums.items()}


def standardized_members(specs, keys):
    return {key: fusion.rz(value) for key, value in member_mean(specs, keys).items()}


def ensemble_specs():
    pb_layers = [("F", "trunkfinal"), ("5", "b5"), ("11", "b11"), ("8", "b8"), ("14", "b14")]
    pb_members = [
        (RUNS / f"tta_full/kgx_B_pldatr_T8_{layer}_w{weight}.npz", f"kgTST8{label}w{weight}")
        for weight in (3, 10) for label, layer in pb_layers
    ] + [
        (RUNS / f"kgx_B_pldatr_s1_r5k_{layer}_w{weight}.npz", f"kgTSK{label}w{weight}")
        for weight in (3, 10) for label, layer in pb_layers[:3]
    ]
    lm_members = []
    for spec in (FEATURES / "lmset_N24.txt").read_text(encoding="utf-8").split():
        path, name = spec.rsplit(":", 1)
        lm_members.append(((PROJECT / path) if path.startswith("runs/") else (RUNS / path), name))
    return pb_members, lm_members


def official_matrices():
    keys = [key for key in fusion.KEYS if key[2] == 1]
    pb_members, lm_members = ensemble_specs()
    pb = standardized_members(pb_members, keys)
    lm = standardized_members(lm_members, keys)
    o1 = standardized_members([(FINGERPRINT, "mfpO1")], keys)
    base, rerank, delta = {}, {}, {}
    with np.load(FEATURES / "feat_N24.npz") as features, np.load(FEATURES / "SSn_N24.npz") as refined, \
            np.load(Path(fusion.CD) / "pre_fix.npz") as pre, np.load(Path(fusion.CD) / "Z.npz") as meta:
        for key in fusion.KEYS:
            packed = fusion.ks(key)
            base[key] = features[f"{packed}|SS"].astype(float)
            rerank[key] = refined[packed].astype(float)
            if key[2] != 1:
                continue
            with np.load(LIBS / "local/nb" / f"NT8_{key[0]}.npz") as neighbors:
                local = fusion.rz((fusion.rz(neighbors[f"NT8LN5|1500|{packed}"])
                                   + fusion.rz(neighbors[f"NT8LN20|1500|{packed}"])) / 2)
            inner = (pre[packed].astype(float) + fusion.W_PB * pb[key]
                     + fusion.W_LM * lm[key].astype(np.float32).astype(float) + 2 * local)
            metadata = fusion.Z_W * meta[packed].astype(float)
            original = fusion.rz(inner) + metadata
            np.testing.assert_allclose(original, base[key], rtol=0, atol=1e-5)
            delta[key] = fusion.rz(inner + 12 * o1[key]) + metadata - original
            base[key] += delta[key]
            rerank[key] += delta[key]
    return base, rerank, delta


def post_bp(matrix, counts, temperatures):
    temp = np.array([temperatures[k] for k in counts])
    logits = matrix / (0.7 * temp[:, None])
    membership = np.array([np.isin(counts, group) for group in joint.GROUPS])
    corrections, _, _ = joint.bp_groups(logits, membership, 60, 0.5, 1e-3)
    return logits + 0.5 * corrections.sum(axis=0)


def log_softmax(logits):
    return logits - logsumexp(logits, axis=1, keepdims=True)


def features_for_top(base, rerank, uncorrected, fingerprint, top):
    def centered(values):
        local = np.take_along_axis(values, top, axis=1)
        return local - local.mean(axis=1, keepdims=True)

    mass = np.logaddexp(base, rerank) - np.log(2)
    original = centered(mass)
    routes = centered(rerank - base)
    correction = centered(mass - uncorrected)
    context = centered(fingerprint)
    peak = np.exp(mass.max(axis=1))[:, None]
    agreement = (base.argmax(axis=1) == rerank.argmax(axis=1))[:, None]
    moved = (mass.argmax(axis=1) != uncorrected.argmax(axis=1))[:, None]
    return np.stack([routes, original, correction, context, routes * agreement,
                     routes * peak, correction * peak, context * peak, context * moved], axis=-1)


def collect(seeds, groups, matrices):
    base, rerank, delta = matrices
    single_rows, overall = [], []
    for seed in seeds:
        questions = joint.qsets(seed, groups, "D'")
        before = joint.build_sets(base, questions)
        after = joint.build_sets(rerank, questions)
        scores = []
        for (unit, left, counts, truth), (other, right, counts2, truth2) in zip(before, after, strict=True):
            assert unit == other and np.array_equal(counts, counts2) and np.array_equal(truth, truth2)
            p_left = log_softmax(ALPHA * post_bp(left, counts, BASE_TEMPERATURES))
            p_right = log_softmax(ALPHA * post_bp(right, counts, RERANK_TEMPERATURES))
            mixture = np.logaddexp(p_left, p_right) - np.log(2)
            grades = joint.qsc(mixture, truth)
            pool = joint.POOLS.index(unit[0])
            scores.extend(grades)
            overall.append((seed, pool, grades.sum(), len(grades)))
            mask = counts == 1
            player = truth[mask]
            p1, p2, pm = p_left[mask], p_right[mask], mixture[mask]
            top = np.argsort(-pm, axis=1, kind="stable")[:, :TOP]
            offset = np.take_along_axis(pm, top, axis=1)
            old1 = log_softmax(ALPHA * left[mask] / (0.7 * BASE_TEMPERATURES[1]))
            old2 = log_softmax(ALPHA * right[mask] / (0.7 * RERANK_TEMPERATURES[1]))
            raw = np.logaddexp(old1, old2) - np.log(2)
            evidence = ALPHA * delta[unit + (1,)][player] / (0.7 * BASE_TEMPERATURES[1])
            x = features_for_top(p1, p2, raw, evidence, top)
            ranks = 1 + (pm > pm[np.arange(len(player)), player, None]).sum(axis=1)
            single_rows.append((np.full(len(player), seed), np.full(len(player), pool),
                                np.full(len(player), unit[1]), player, top, offset, x, ranks))
        print(f"O1 replay seed {seed}: {np.mean(scores):.7f}", flush=True)
    return tuple(np.concatenate(col) for col in zip(*single_rows)), np.array(overall)


def fit(x, offset, valid, target):
    x = np.where(valid[:, :, None], x, 0.0)
    offset = np.where(valid, offset, -np.inf)
    scale = np.sqrt((x * x).sum(axis=(0, 1)) / valid.sum()).clip(min=0.05)
    x = x / scale
    penalty = 0.08
    row = np.arange(len(offset))

    def objective(weights):
        logits = offset + np.einsum("ijk,k->ij", x, weights)
        logp = log_softmax(logits)
        prob = np.exp(logp)
        loss = -logp[row, target].mean() + 0.5 * penalty * (weights @ weights)
        prob[row, target] -= 1.0
        gradient = np.einsum("ij,ijk->k", prob, x) / len(row) + penalty * weights
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    return result.x / scale


def crossfit(data):
    _, pool, draw, answer, top, offset, x, ranks = data
    prediction = offset.copy()
    for pool_index in range(2):
        player_folds = np.empty(600, dtype=int)
        player_folds[np.random.default_rng(23011 + pool_index).permutation(600)] = np.arange(600) % FOLDS
        fold = player_folds[answer]
        for holdout_draw in range(3):
            for holdout_fold in range(FOLDS):
                train = ((pool == pool_index) & (draw != holdout_draw) & (fold != holdout_fold)
                         & (ranks <= TOP))
                test = (pool == pool_index) & (draw == holdout_draw) & (fold == holdout_fold)
                candidates = top[train]
                eligible = player_folds[candidates] != holdout_fold
                target = (candidates == answer[train, None]).argmax(axis=1)
                assert np.all(eligible[np.arange(len(target)), target])
                weights = fit(x[train], offset[train], eligible, target)
                prediction[test] += np.clip(np.einsum("ijk,k->ij", x[test], weights), -0.75, 0.75)
    reranked = ranks.copy()
    contained = ranks <= TOP
    idx = np.flatnonzero(contained)
    target = (top[idx] == answer[idx, None]).argmax(axis=1)
    reranked[idx] = 1 + (prediction[idx] > prediction[idx, target, None]).sum(axis=1)
    return reranked


def official_scores(ranks):
    return np.where(ranks <= 5, np.exp(1.0 - ranks), 0.0)


def summarize(data, overall, reranked):
    seed, pool, _, answer, _, _, _, ranks = data
    delta = official_scores(reranked) - official_scores(ranks)
    cluster = pool * 600 + answer
    counts = np.bincount(cluster, minlength=1200)
    sums = np.bincount(cluster, weights=delta, minlength=1200)
    cluster_count = (counts > 0).sum()
    standard_error = np.sqrt(cluster_count / (cluster_count - 1) * np.sum((sums - counts * delta.mean()) ** 2)) / len(delta)
    lines = {}
    for label, mask in (("all", np.ones(len(ranks), dtype=bool)), ("mock_public", pool == 0), ("mock_private", pool == 1)):
        base_rows = overall if label == "all" else overall[overall[:, 1] == (0 if label == "mock_public" else 1)]
        base = base_rows[:, 2].sum() / base_rows[:, 3].sum()
        new_score = base + delta[mask].sum() / base_rows[:, 3].sum()
        lines[label] = dict(baseline=base, trial=new_score, delta=new_score - base,
                            single_baseline=official_scores(ranks[mask]).mean(),
                            single_trial=official_scores(reranked[mask]).mean(),
                            single_questions=int(mask.sum()), questions=int(base_rows[:, 3].sum()),
                            rescued_top1=int(((ranks > 1) & (reranked == 1) & mask).sum()),
                            lost_top1=int(((ranks == 1) & (reranked > 1) & mask).sum()),
                            promoted_6_to_20_into_top5=int(((ranks >= 6) & (ranks <= 20) & (reranked <= 5) & mask).sum()))
    independent_per_seed = {int(s): float(delta[seed == s].mean() / 4) for s in np.unique(seed)}
    return dict(results=lines, new_question_delta_cluster_se=float(standard_error / 4),
                paired_deltas_by_seed=independent_per_seed,
                feature_names=FEATURE_NAMES)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[23017, 23029, 23041])
    args = parser.parse_args()
    start = monotonic()
    matrices = official_matrices()
    print(f"Rebuilt O1 matrices ({monotonic() - start:.1f}s)", flush=True)
    data, overall = collect(args.seeds, args.groups, matrices)
    report = summarize(data, overall, crossfit(data))
    report.update(seeds=args.seeds, question_groups_per_split=args.groups, elapsed_seconds=monotonic() - start)
    content = json.dumps(report, indent=2, ensure_ascii=False)
    args.out.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
