"""Fit the competition PLDA backend for a hybrid encoder and compare it to O1."""

import argparse
import json
from pathlib import Path
from time import monotonic

from evaluate_move_style import (
    BASE_TEMPERATURES, PROJECT, RERANK_TEMPERATURES, evaluate, fusion, joint, np, official_matrices, pd, plda,
    predictive_scores, splits,
)
from kgx_B_plda_tr import fit_mix
from meta import hd_loglik, hd_prior
from run_competition_trial import FEATURES


REGULARIZATION = 0.3
TRAIN_WEIGHTS = (3.0, 10.0)


def component(features, keys, colors, registration, questions, reference, ref_player, ref_color):
    enroll = np.concatenate(registration)
    query = np.concatenate(questions)
    union = np.concatenate((enroll, query))
    assert np.unique(union).size == len(union)
    center = features[enroll].mean(0)
    scale = features[enroll].std(0) + 1e-9
    x, xt = (features[union] - center) / scale, (reference - center) / scale
    lookup = np.full(len(features), -1)
    lookup[union] = np.arange(len(union))
    cg, qg = [lookup[rows] for rows in registration], [lookup[rows] for rows in questions]
    estimates = []
    for weight in TRAIN_WEIGHTS:
        fit = fit_mix(x[:len(enroll)], keys[enroll], colors[enroll], xt, ref_player,
                      ref_color, REGULARIZATION, weight)
        transformed = plda.transform(x, colors[union], fit)
        estimates.append(fusion.rz(predictive_scores(transformed, cg, qg, fit["lam"])))
    return fusion.rz(np.mean(estimates, axis=0))


def prepare_matrices(run_dir, index):
    matrices = {}
    reference_path = run_dir / "hybrid_heldout.npz"
    game_path = run_dir / "hybrid_candidate_embeddings.npz"
    with np.load(reference_path) as ref, np.load(game_path) as cand:
        features = np.zeros((len(index), int(cand["F"].shape[1])), dtype=np.float64)
        assert np.array_equal(cand["rows"], np.flatnonzero(index.kind.eq("cand")))
        features[cand["rows"]] = cand["F"]
        ref_ft, ref_player, ref_color = ref["F"].astype(np.float64), ref["player"], ref["color"]
    keys, colors = index.key.to_numpy(dtype=str), index.color.to_numpy(dtype=str)
    for key, (registration, questions) in splits(index, len(joint.DRAWS)).items():
        matrices[key] = component(features, keys, colors, registration, questions, ref_ft, ref_player, ref_color)
    destination = run_dir / "hybrid_simulation_matrices.npz"
    partial = destination.with_suffix(".part")
    with partial.open("wb") as target:
        np.savez(target, **{fusion.ks(key): matrix for key, matrix in matrices.items()})
    partial.replace(destination)
    return matrices


def solo(matrices):
    return {p: {k: float(np.mean([joint.qsc(matrices[p, draw, k], np.arange(600)).mean()
                                  for draw in joint.DRAWS])) for k in joint.KS} for p in joint.POOLS}


def choose_rank_subset(matrices, minimum_dan):
    cutoff = minimum_dan + 3  # Same ordering as the level model: D, C, B, A, 1D, ..., 6D.
    subset = {}
    with np.load(FEATURES / "feat_N24.npz") as archive:
        column = archive["names"].tolist().index("題等級")
        for key, scores in matrices.items():
            selected = archive[f"{fusion.ks(key)}|X"][:, 0, column] >= cutoff
            subset[key] = np.where(selected[:, None], scores, 0.0)
    return subset


def even_game_color_correction(index):
    corrections = {}
    black = index.color.eq("B").to_numpy()
    even = index.hd.eq(0).to_numpy()
    for key, (registration, questions) in splits(index, len(joint.DRAWS)).items():
        enrollment, inquiry = np.asarray(registration), np.asarray(questions)
        count = enrollment.shape[1]
        black_counts = black[enrollment].sum(1)
        prior = black_counts.mean() / count
        assert 0 < prior < 1
        spread = max(np.var(black_counts / count) - prior * (1 - prior) / count, 1e-4)
        strength = prior * (1 - prior) / spread - 1
        chance = (black_counts + strength * prior) / (count + strength)
        black_inquiry = (even[inquiry] & black[inquiry]).sum(1)
        white_inquiry = (even[inquiry] & ~black[inquiry]).sum(1)
        corrections[key] = (black_inquiry[:, None] * np.log(chance / prior)
                            + white_inquiry[:, None] * np.log((1 - chance) / (1 - prior)))
    return corrections


def adjust_pre_bp(baseline, rerank, correction, beta):
    return tuple({key: values[key] - beta * 0.7 * temperatures[key[2]] * correction[key] for key in values}
                 for values, temperatures in ((baseline, BASE_TEMPERATURES), (rerank, RERANK_TEMPERATURES)))


def e0_baseline(baseline, rerank, index, beta):
    return adjust_pre_bp(baseline, rerank, even_game_color_correction(index), beta)


def handicap_correction(index):
    handicap = index.hd.gt(0).to_numpy(dtype=int)
    result = {}
    for key, (registration, questions) in splits(index, len(joint.DRAWS)).items():
        prior, concentration = hd_prior(registration, handicap)
        result[key] = hd_loglik(registration, questions, handicap, prior, concentration)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[24217, 24229, 24241])
    parser.add_argument("--groups", type=int, default=4)
    parser.add_argument("--weights", type=float, nargs="+", default=[0.12, 0.28, 0.55, 1.0])
    parser.add_argument("--counts", type=int, nargs="+", choices=joint.KS, default=joint.KS)
    parser.add_argument("--min-estimated-dan", type=int, choices=range(1, 7))
    parser.add_argument("--e0-beta", type=float, default=0.0)
    parser.add_argument("--handicap-beta", type=float, default=0.0)
    parser.add_argument("--baseline-member", type=Path, help="Archived post-BP simulation matrices")
    parser.add_argument("--baseline-member-weight", type=float, default=0.12)
    parser.add_argument("--replace-member", type=Path, help="Existing component to replace at the same single weight")
    args = parser.parse_args()
    if args.replace_member and len(args.weights) != 1:
        parser.error("Exactly one weight is required for a matched replacement")
    start = monotonic()
    index = pd.read_csv(PROJECT / "data/cache/tests_1111/index.csv")
    matrix_path = args.run_dir / "hybrid_simulation_matrices.npz"
    if matrix_path.exists():
        with np.load(matrix_path) as archive:
            hybrid = {key: archive[fusion.ks(key)] for key in fusion.KEYS}
    else:
        hybrid = prepare_matrices(args.run_dir, index)
    solo_scores = solo(hybrid)
    teacher = PROJECT / "runs/tta_full/kgx_B_pldatr_lm41T8_w10.npz"
    with np.load(teacher) as archive:
        teacher_solo = solo({key: archive[f"kgLMT8lm41w10|1500|{fusion.ks(key)}"] for key in fusion.KEYS})
    print(f"Single-model validation: hybrid={json.dumps(solo_scores)}", flush=True)
    print(f"Single-model validation: lm41={json.dumps(teacher_solo)}", flush=True)
    baseline, rerank, _ = official_matrices()
    if args.e0_beta:
        baseline, rerank = e0_baseline(baseline, rerank, index, args.e0_beta)
    if args.handicap_beta:
        baseline, rerank = adjust_pre_bp(baseline, rerank, handicap_correction(index), args.handicap_beta)
    baseline_member = None
    if args.baseline_member:
        with np.load(args.baseline_member) as archive:
            baseline_member = {key: args.baseline_member_weight * archive[fusion.ks(key)] for key in fusion.KEYS}
    methods = {"hybrid": hybrid}
    if args.min_estimated_dan is not None:
        methods[f"estimated_{args.min_estimated_dan}D_up"] = choose_rank_subset(hybrid, args.min_estimated_dan)
    if args.replace_member:
        if args.min_estimated_dan is not None or tuple(args.counts) != tuple(joint.KS):
            parser.error("Replacement uses a fixed component over all supported query counts")
        with np.load(args.replace_member) as archive:
            existing = {key: archive[fusion.ks(key)] for key in fusion.KEYS}
        strength = args.weights[0]
        shared = baseline_member or {key: 0.0 for key in fusion.KEYS}
        baseline_member = {key: shared[key] + strength * existing[key] for key in fusion.KEYS}
        methods = {"replace": {key: hybrid[key] - existing[key] for key in fusion.KEYS},
                   "remove_old": {key: -existing[key] for key in fusion.KEYS}}
    base_score, results = evaluate(baseline, rerank, methods, args.seeds, args.groups,
                                   args.weights, args.counts, baseline_member=baseline_member)
    report = dict(baseline=base_score, comparisons=results, solo=solo_scores, lm41_solo=teacher_solo,
                  seeds=args.seeds, question_groups=args.groups, weights=args.weights, counts=args.counts,
                  minimum_estimated_dan=args.min_estimated_dan, e0_beta=args.e0_beta, handicap_beta=args.handicap_beta,
                  baseline_member=str(args.baseline_member) if args.baseline_member else None,
                  baseline_member_weight=args.baseline_member_weight if args.baseline_member else None,
                  replaced_member=str(args.replace_member) if args.replace_member else None,
                  elapsed_seconds=monotonic() - start)
    partial = args.out.with_suffix(".part")
    partial.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    partial.replace(args.out)
    for method, metrics in results.items():
        print(f"{method}: delta={metrics['delta']:+.6f} SE={metrics['cluster_se']:.6f} "
              f"by pool {metrics['by_pool']}", flush=True)


if __name__ == "__main__":
    main()
