"""Average a hybrid model's game embeddings across all eight board directions."""

import argparse
from pathlib import Path
from shutil import copyfile
from time import monotonic

import numpy as np
import torch

from train_hybrid_style import Moves, PROJECT, RUNS, TacticalEncoder, save_archive, target_embeddings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--episode-anchor", type=Path, help="Frozen checkpoint for an episodic attention run")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    if args.episode_anchor:
        from train_episode_style import EpisodicEncoder

        source = torch.load(args.episode_anchor, weights_only=True, map_location="cpu")
        state = torch.load(args.run_dir / f"episode_{args.steps:06d}.pt", weights_only=True, map_location="cpu")
        model = EpisodicEncoder(source).to(device)
        model.load_state_dict(state["encoder"])
        mean, deviation = (source[name].to(device) for name in ("mean", "deviation"))
    else:
        state = torch.load(args.run_dir / f"hybrid_{args.steps}.pt", weights_only=True, map_location=device)
        model = TacticalEncoder(hidden=state.get("hidden", 384)).to(device)
        model.load_state_dict(state["model"])
        mean, deviation = state["mean"], state["deviation"]
    model.eval()
    target = Moves(PROJECT / "data/cache/tests_1111")
    with np.load(args.run_dir / "hybrid_all_embeddings.npz") as original:
        total = original["F"].astype(np.float64)
    for direction in range(1, 8):
        begin = monotonic()
        direction_path = args.out / f"direction_{direction}.npz"
        if direction_path.exists():
            with np.load(direction_path) as saved:
                values = saved["F"]
        else:
            paths = [RUNS / "tta_full" / f"kg_r1d_res_s{direction}_{layer}.npz"
                     for layer in ("b5", "b11", "trunkfinal")]
            values = target_embeddings(model, target, paths, mean, deviation, device)
            save_archive(direction_path, F=values)
        assert values.shape == total.shape and np.isfinite(values).all()
        total += values
        print(f"Direction {direction + 1}/8, {monotonic() - begin:.1f}s", flush=True)
    average = (total / 8).astype(np.float32)
    rows = np.flatnonzero(target.index.kind.eq("cand"))
    save_archive(args.out / "hybrid_candidate_embeddings.npz", F=average[rows], rows=rows)
    save_archive(args.out / "hybrid_all_embeddings.npz", F=average, rows=np.arange(len(average)))
    copyfile(args.run_dir / "hybrid_heldout.npz", args.out / "hybrid_heldout.npz")
    print(f"Saved eight-direction embedding average for {len(average)} games", flush=True)


if __name__ == "__main__":
    main()
