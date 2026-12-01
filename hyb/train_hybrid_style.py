"""Train a player encoder on cached KataGo features and local move geometry."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


PROJECT = Path(".")
RUNS = PROJECT / "runs"
sys.path[:0] = [str(PROJECT / "experiments"), str(PROJECT / "src")]
from kg_lm3_train import DIRS, TEST, games_of, kbucket, load_emb
from model_v2 import AAMSoftmax


ARCHIVES = [*DIRS, str(RUNS / "kgtrain_new48s1_res"), str(RUNS / "kgtrain_more72r_res")]
EXPANDED_ARCHIVES = [*ARCHIVES, *(str(RUNS / f"kgtrain_{part}_res") for part in (
    "more16s1", "more40s1", "more72s1", "more120c0", "more120c1", "more120c2", "more120c3",
))]
LAGS = np.array([1, 2, 3, 4, 6, 10, 16, 24])
DIRECTION_INVARIANT_FEATURES = 26


class Moves:
    def __init__(self, cache):
        self.index = pd.read_csv(cache / "index.csv", keep_default_na=False)
        self.offsets = self.index.offset.to_numpy()
        self.lengths = self.index.n_moves.to_numpy()
        self.moves = np.memmap(cache / "moves.i16", mode="r", dtype=np.int16)

    def geometry(self, rows, plies):
        assert rows.shape == plies.shape
        offsets = self.offsets[rows]
        current = self.moves[offsets + plies]
        previous_plies = plies[..., None] - LAGS
        previous = self.moves[offsets[..., None] + previous_plies.clip(min=0)]
        point, past_point = current % 361, previous % 361
        y, x = point // 19, point % 19
        dy = np.abs(y[..., None] - past_point // 19)
        dx = np.abs(x[..., None] - past_point % 19)
        major, minor = np.maximum(dy, dx), np.minimum(dy, dx)
        major = np.where(previous_plies >= 0, major / 18.0, -1)
        minor = np.where(previous_plies >= 0, minor / 18.0, -1)
        edge_y, edge_x = np.minimum(y, 18 - y), np.minimum(x, 18 - x)
        edges = np.stack((np.minimum(edge_y, edge_x), np.maximum(edge_y, edge_x)), axis=-1) / 9.0
        nearby = (major[..., None] <= (np.array([2, 4, 7, 10]) / 18.0)) & (previous_plies[..., None] >= 0)
        same_color = ((current[..., None] >= 361) == (previous >= 361))[..., None]
        counts = np.concatenate(((nearby & same_color).mean(-2), (nearby & ~same_color).mean(-2)), axis=-1)
        return np.concatenate((major, minor, edges, counts), axis=-1).astype(np.float32)


class TacticalEncoder(nn.Module):
    def __init__(self, hidden=384, dimension=256):
        super().__init__()
        self.katago = nn.Linear(1152, hidden)
        self.geometry = nn.Sequential(nn.Linear(DIRECTION_INVARIANT_FEATURES, 96), nn.GELU(), nn.Linear(96, hidden))
        self.phase = nn.Embedding(40, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.local = nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden)
        self.mix = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.1))
        self.attention = nn.Linear(hidden, 4)
        self.project = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, dimension))

    def position_encoding(self, x, geometries, bucket):
        return self.katago(x) + self.geometry(geometries) + self.phase(bucket)

    def move_encoding(self, x, geometries, bucket, valid):
        h = self.position_encoding(x, geometries, bucket)
        h = F.gelu(self.norm(h))
        sequence = (h * valid[:, :, None]).transpose(1, 2)
        return h + self.mix(self.local(sequence).transpose(1, 2).contiguous())

    def pool_moves(self, h, valid):
        weights = self.attention(h).masked_fill(~valid[:, :, None], -1e4).float().softmax(1)
        parts = h.float().reshape(*h.shape[:2], 4, -1)
        mean = (weights[..., None] * parts).sum(1)
        variance = (weights[..., None] * (parts - mean[:, None]).square()).sum(1)
        return self.project(torch.cat((mean.flatten(1), variance.clamp_min(1e-6).sqrt().flatten(1)), dim=1))

    def forward(self, x, geometries, bucket, valid):
        return self.pool_moves(self.move_encoding(x, geometries, bucket, valid), valid)


class TrainingFeatures:
    def __init__(self, moves, paths, seed, archive_reader=games_of, min_dan=None, *,
                 feature_width=1152, heldout_players=None):
        self.moves = moves
        self.archives, self.plies, games = [], [], []
        for number, path in enumerate(paths):
            vectors, rows, plies = archive_reader(path)
            assert vectors.shape[1] == feature_width and len(plies) == len(rows) <= len(vectors)
            start = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
            end = np.r_[start[1:], len(rows)]
            games.extend(zip(np.full(len(start), number), start, end, rows[start], strict=True))
            self.archives.append(vectors if len(vectors) == len(rows) else vectors[:len(rows)])
            self.plies.append(plies)
        self.games = np.asarray(games)
        if min_dan is not None:
            ranks = {f"{rank}D" for rank in range(min_dan, 7)}
            allowed = moves.index["rank"].isin(ranks).to_numpy()
            self.games = self.games[allowed[self.games[:, 3]]]
        rows = self.games[:, 3]
        assert np.unique(rows).size == len(rows)
        self.players = moves.index.player_id.to_numpy()[rows]
        identities, inverse, counts = np.unique(self.players, return_inverse=True, return_counts=True)
        if heldout_players is None:
            heldout_count = min(1000, len(identities) // 3)
            heldout = np.random.default_rng(seed).choice(len(identities), heldout_count, replace=False)
        else:
            heldout = np.flatnonzero(np.isin(identities, heldout_players))
        eligible = (counts >= 2) & ~np.isin(np.arange(len(identities)), heldout)
        self.heldout = np.flatnonzero(np.isin(inverse, heldout))
        self.order = np.argsort(inverse, kind="stable")
        self.offsets = np.r_[0, np.cumsum(counts)[:-1]][eligible]
        self.counts = counts[eligible]

    def sample(self, rng, players, windows):
        label = rng.choice(len(self.offsets), players, replace=False)
        counts = self.counts[label]
        first = rng.integers(counts)
        second = rng.integers(counts - 1)
        second += second >= first
        gs = self.order[(np.column_stack((first, second)) + self.offsets[label, None]).ravel()]
        choices = []
        for game in gs:
            _, start, end, _ = self.games[game]
            length = end - start
            if length <= windows:
                choices.append(slice(start, end))
                continue
            if rng.integers(2):
                first = rng.integers(start, end - windows + 1)
                choices.append(slice(first, first + windows))
            else:
                choices.append(np.sort(rng.choice(length, windows, replace=False)) + start)
        return label.repeat(2), gs, choices

    def batch(self, gs, choices=None):
        if choices is None:
            choices = [slice(start, end) for _, start, end, _ in self.games[gs]]
        windows = [(self.archives[number][choice], self.plies[number][choice])
                   for (number, _, _, _), choice in zip(self.games[gs], choices, strict=True)]
        return pack(windows, self.games[gs, 3], self.moves)


def pack(windows, rows, moves):
    length = max(len(x) for x, _ in windows)
    x = np.zeros((len(rows), length, windows[0][0].shape[1]), dtype=np.float16)
    valid = np.zeros((len(rows), length), dtype=bool)
    plies = np.zeros((len(rows), length), dtype=np.int64)
    for i, (features, turns) in enumerate(windows):
        size = len(turns)
        x[i, :size] = features
        valid[i, :size] = True
        plies[i, :size] = turns
    assert (plies < moves.lengths[rows, None]).all()
    geom = moves.geometry(np.broadcast_to(rows[:, None], plies.shape), plies)
    return x, geom, kbucket(plies), valid


def encode(model, batch, mean, deviation, device):
    x, geometry, ply, valid = (torch.from_numpy(arr).to(device) for arr in batch)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model((x.float() - mean) / deviation, geometry, ply, valid).float()


def standardization(data, rng, device):
    _, gs, windows = data.sample(rng, min(512, len(data.counts)), 32)
    features, _, _, valid = data.batch(gs, windows)
    used = features[valid].astype(np.float32)
    return tuple(torch.from_numpy(array).to(device) for array in (used.mean(0), used.std(0) + 1e-4))


def train(args, data, device, *, model_factory=TacticalEncoder, standardize=standardization):
    start = monotonic()
    state = None
    if args.resume:
        checkpoints = list(args.out.glob("hybrid_*.pt"))
        if not checkpoints:
            raise ValueError("The run has no training checkpoint")
        path = max(checkpoints, key=lambda file: int(file.stem.rsplit("_", 1)[1]))
        state = torch.load(path, map_location="cpu", weights_only=True)
        if "optimizer" not in state:
            raise ValueError(f"{path} contains inference weights only")
        mean, deviation = state["mean"].to(device), state["deviation"].to(device)
    else:
        mean, deviation = standardize(data, np.random.default_rng(args.seed + 1), device)
    model = model_factory(hidden=args.hidden).to(device)
    head = AAMSoftmax(256, len(data.offsets)).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(parameters, lr=8e-4, weight_decay=1e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min((step + 1) / 250, 1.0)
                                                  * (0.08 + 0.92 * (1 + math.cos(math.pi * step / args.steps)) / 2))
    match = torch.arange(2 * args.players, device=device) ^ 1
    diagonal = torch.eye(2 * args.players, dtype=torch.bool, device=device)
    history = []
    first_step = 1
    previous_seconds = 0.0
    running = torch.zeros(3, device=device)
    if state is not None:
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        history = state["history"]
        previous_seconds = history[-1]["seconds"] if history else 0.0
        first_step = state["step"] + 1
        print(f"Resuming training at step {first_step}/{args.steps}", flush=True)

    def enqueue(pool, step):
        step_rng = np.random.default_rng([args.seed + 1, step])
        labels, games, windows = data.sample(step_rng, args.players, args.windows)
        return labels, pool.submit(data.batch, games, windows)

    def checkpoint(step):
        payload = dict(step=step, model=model.state_dict(), mean=mean.cpu(), deviation=deviation.cpu(),
                       hidden=args.hidden, seed=args.seed, head=head.state_dict(), optimizer=opt.state_dict(),
                       scheduler=scheduler.state_dict(), cpu_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state(device), history=history)
        temp = args.out / "hybrid_pending.pt"
        torch.save(payload, temp)
        temp.replace(args.out / f"hybrid_{step}.pt")
        (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        queue = deque(enqueue(pool, step) for step in range(first_step, min(args.steps + 1, first_step + args.workers + 1)))
        for step in range(first_step, args.steps + 1):
            labels, future = queue.popleft()
            if step + len(queue) < args.steps:
                queue.append(enqueue(pool, step + len(queue) + 1))
            embedding = encode(model, future.result(), mean, deviation, device)
            target = torch.from_numpy(labels).to(device)
            identify, accuracy = head(embedding, target)
            unit = F.normalize(embedding)
            logits = (18 * unit @ unit.T).masked_fill(diagonal, -torch.inf)
            loss = identify + 0.12 * F.cross_entropy(logits, match)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            opt.step()
            scheduler.step()
            running += torch.stack((loss.detach(), accuracy, (logits.detach().argmax(1) == match).float().mean()))
            if step % 250 == 0 or step == args.steps:
                values = (running / ((step - 1) % 250 + 1)).tolist()
                elapsed = previous_seconds + monotonic() - start
                history.append(dict(step=step, loss=values[0], accuracy=values[1], pair_accuracy=values[2], seconds=elapsed))
                print(f"step {step}/{args.steps}: loss={values[0]:.3f}, ID={values[1]:.3f}, "
                      f"pair={values[2]:.3f}, elapsed={elapsed/60:.1f}m", flush=True)
                running.zero_()
            if step % 4000 == 0 or step == args.steps:
                checkpoint(step)
    return model, mean, deviation


def save_settings(args, settings):
    path = args.out / "settings.json"
    settings.pop("resume", None)
    if args.resume:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != settings:
            raise ValueError("Resume requires the original training configuration")
    else:
        path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")


def save_archive(path, **arrays):
    temp = path.with_suffix(".part")
    with temp.open("wb") as target:
        np.savez(target, **arrays)
    temp.replace(path)


@torch.no_grad()
def target_embeddings(model, target, sources, mean, deviation, device):
    with np.load(sources[0]) as meta:
        rows, plies, keys = (meta[name] for name in ("row", "k", "key"))
    assert np.array_equal(keys, target.index.key.to_numpy())
    matrices = []
    for source in sources:
        with np.load(source) as meta:
            assert np.array_equal(rows, meta["row"]) and np.array_equal(plies, meta["k"])
        matrices.append(load_emb(source))
    return encode_target_windows(model, target, matrices, rows, plies, mean, deviation, device)


@torch.no_grad()
def encode_target_windows(model, target, matrices, rows, plies, mean, deviation, device):
    count = len(target.index)
    before = np.searchsorted(rows, np.arange(count))
    after = np.r_[before[1:], len(rows)]
    batches = []
    for group in np.array_split(np.arange(count), math.ceil(count / 64)):
        windows = []
        for game in group:
            a, b = before[game], after[game]
            use = plies[a:b] >= 7
            windows.append((np.concatenate([matrix[a:b][use] for matrix in matrices], axis=1), plies[a:b][use]))
        batches.append(encode(model, pack(windows, group, target), mean, deviation, device).cpu().numpy())
    return np.concatenate(batches)


@torch.no_grad()
def export(args, model, mean, deviation, data, device, target_loader=target_embeddings):
    model.eval()
    train_vectors = []
    for group in np.array_split(data.heldout, math.ceil(len(data.heldout) / 64)):
        train_vectors.append(encode(model, data.batch(group), mean, deviation, device).cpu().numpy())
    vectors = np.concatenate(train_vectors)
    heldout_rows = data.games[data.heldout, 3]
    assert np.isfinite(vectors).all()
    save_archive(args.out / "hybrid_heldout.npz", F=vectors, rows=heldout_rows,
                 player=data.players[data.heldout].astype(str), color=data.moves.index.color.to_numpy(dtype=str)[heldout_rows])
    print(f"Encoded {len(vectors)} games from held-out training players", flush=True)
    target = Moves(PROJECT / "data/cache/tests_1111")
    features = target_loader(model, target, TEST, mean, deviation, device)
    cand_rows = np.flatnonzero(target.index.kind.eq("cand"))
    assert len(cand_rows) == 12000 and np.isfinite(features).all()
    save_archive(args.out / "hybrid_candidate_embeddings.npz", F=features[cand_rows], rows=cand_rows)
    save_archive(args.out / "hybrid_all_embeddings.npz", F=features, rows=np.arange(len(features)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=24101)
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--players", type=int, default=96)
    parser.add_argument("--windows", type=int, default=48)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--corpus", choices=("compact", "expanded"), default="compact")
    parser.add_argument("--min-dan", type=int, choices=range(1, 7))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.hidden < 4 or args.hidden % 4 or min(args.steps, args.players, args.windows, args.workers) < 1:
        parser.error("Hidden width must be a positive multiple of four and training limits must be positive")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    moves = Moves(PROJECT / "data/cache/train")
    paths = EXPANDED_ARCHIVES if args.corpus == "expanded" else ARCHIVES
    data = TrainingFeatures(moves, paths, args.seed, min_dan=args.min_dan)
    counts = dict(vars(args), out=str(args.out), archives=paths, games=len(data.games),
                  train_players=len(data.counts), train_games=int(data.counts.sum()), heldout_games=len(data.heldout))
    save_settings(args, counts)
    print(f"Training {len(data.counts)} players on {data.counts.sum()} games; {len(data.heldout)} held-out games", flush=True)
    model, mean, deviation = train(args, data, device)
    export(args, model, mean, deviation, data, device)
    print(f"Training and embedding complete. Results in {args.out}", flush=True)


if __name__ == "__main__":
    main()
