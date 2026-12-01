"""軌道 A：改良 KataGo 主幹特徵（runs/win/kg_r1d_z.npz，第 7 手以後）的候選分類頭，自我測驗版。
以 experiments/selftest_head.py 的 train_head 為範本（原檔不動），多了三個可調的地方：
  hid：分類頭前面加一層 f(x)=GELU(W1·x+b1)（384→hid）；訓練段、題目、候選平均都「先轉換再平均」。hid=0 就是原本的線性版。
  M：每段幾個窗口；m：AAM 邊界。
變體：kgA_base（和現行 kgZL 相同：線性、M=16、m=0.2、3000 步）、kgA_mlp（hid=512）、kgA_m32（M=32）、kgA_m03（m=0.3）。
規格外延伸：kgA_mlpc（kgA_mlp 再扣掉共同成分）、kgA_m64／m128／m256（更長的段）、kgA_mlpc64／mlpc256（扣共同成分的 MLP＋M=64／256）。
--seed 不是 0 時，名稱加上 _s<種子>（例如 kgA_mlpc256_s1）。線性變體在 CPU 一顆約 5～17 秒；MLP 的 M≥64 用顯示卡（記憶體上限 0.12）。
抽樣用 selftest_v6add.splits(idx, 3)（2 池 × 3 次抽樣 × k∈{1,2,3,5}）；每池只用自己的候選資料盤訓練，題目盤不參與擬合。
記憶體：emb.npy 在 npz 裡沒壓縮，直接 memmap；一次只把一池候選盤的窗口放上裝置。
輸出：runs/kgx_A_heads_<變體>.npz，鍵「變體|1500|池|抽樣|k」（實際 3000 步，標 1500 是因為 selftest_v9add.py 固定讀 |1500|），值 600×600 float16。
用法: python -I -X utf8 experiments/kgx_A_heads.py --variants kgA_base,kgA_mlp [--device cuda|cpu] [--only public|0|1]
"""
import argparse
import math
import struct
import sys
import time
import zipfile

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cache import load_cache
from model_v2 import AAMSoftmax
from selftest_open import KS, qscore
from selftest_v6add import splits

KG = 'runs/win/kg_r1d_z.npz'
R = 'runs/'
POOLS = ['public', 'private']
VARIANTS = {
    'kgA_base': dict(hid=0, M=16, m=0.2),
    'kgA_mlp': dict(hid=512, M=16, m=0.2),
    'kgA_m32': dict(hid=0, M=32, m=0.2),
    'kgA_m03': dict(hid=0, M=16, m=0.3),
    # 以下是規格外的延伸：kgA_mlp 扣掉共同成分的版本、更長的段
    'kgA_mlpc': dict(hid=512, M=16, m=0.2, center=True),
    'kgA_m64': dict(hid=0, M=64, m=0.2),
    'kgA_m128': dict(hid=0, M=128, m=0.2),
    'kgA_m256': dict(hid=0, M=256, m=0.2),
    'kgA_mlpc64': dict(hid=512, M=64, m=0.2, center=True),
    'kgA_mlpc256': dict(hid=512, M=256, m=0.2, center=True),
}


def read_header(f):
    ver = np.lib.format.read_magic(f)
    return (np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0)(f)


def load_emb(path):
    """把 npz 裡沒壓縮的 emb.npy 直接 memmap，並和 zip 串流讀出的前 4096 列逐位元比對。"""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo('emb.npy')
        assert info.compress_type == zipfile.ZIP_STORED
        with zf.open('emb.npy') as f:
            shape, fortran, dt = read_header(f)
            ref = np.frombuffer(f.read(4096 * shape[1] * dt.itemsize), dt).reshape(4096, shape[1])
    with open(path, 'rb') as fh:
        fh.seek(info.header_offset)
        loc = fh.read(30)
        assert loc[:4] == b'PK\x03\x04'
        n_name, n_extra = struct.unpack('<HH', loc[26:30])
        fh.seek(info.header_offset + 30 + n_name + n_extra)
        assert read_header(fh) == (shape, fortran, dt)
        off = fh.tell()
    assert not fortran
    mm = np.memmap(path, dtype=dt, mode='r', offset=off, shape=shape)
    assert np.array_equal(np.asarray(mm[:4096]).view(np.uint16), ref.view(np.uint16))
    return mm


def group_index(groups, start, end):
    ids = [np.concatenate([np.arange(start[r], end[r]) for r in g]) for g in groups]
    own = np.concatenate([np.full(len(x), i) for i, x in enumerate(ids)])
    return np.concatenate(ids), own


def train_head(emb, start, end, cg, qg, steps=3000, lr=3e-3, P=64, M=16, s=30.0, m=0.2, seed=0, hid=0, center=False):
    """和 selftest_head.train_head 相同（hid=0 時逐步一樣），回傳最後一步的 (題數, 候選數) cos。
    center（只在 hid>0 有意義）：GELU 輸出全為正、有很大的共同成分，cos 會被它蓋過；訓練時每步扣掉該步 1024 個窗口的平均，
    初始化與算題目分數時扣掉全部資料盤窗口的平均（只用資料盤）。"""
    dev = emb.device
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    nC, D = len(cg), emb.shape[1]
    dim = hid or D
    head = AAMSoftmax(dim, nC, s=s, m=m).to(dev)
    f = (nn.Sequential(nn.Linear(D, hid), nn.GELU()) if hid else nn.Identity()).to(dev)

    @torch.no_grad()
    def means(groups):  # 每組全部窗口先轉換再平均；每 100 組一塊，省記憶體。另回傳全部窗口的平均
        parts, tot, n = [], 0, 0
        for a in range(0, len(groups), 100):
            ids, own = group_index(groups[a:a + 100], start, end)
            own_t = torch.from_numpy(own).to(dev)
            acc = torch.zeros(len(groups[a:a + 100]), dim, device=dev)
            acc.index_add_(0, own_t, f(emb[torch.from_numpy(ids).to(dev)].float()))
            tot, n = tot + acc.sum(0), n + len(ids)
            parts.append(acc / torch.bincount(own_t, minlength=len(acc)).clamp_min(1)[:, None])
        return torch.cat(parts), tot / n

    with torch.no_grad():
        Mc, mu = means(cg)
        head.W.copy_(F.normalize(Mc - mu if center else Mc))
    opt = torch.optim.AdamW(list(head.parameters()) + list(f.parameters()), lr=lr, weight_decay=1e-4)
    warm = min(100, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, steps) / steps)))
    lens = end - start
    games = [[r for r in g if lens[r] > 0] for g in cg]  # 這個手數範圍內沒有窗口的盤（太短）不拿來取樣
    valid = np.array([i for i, g in enumerate(games) if g])
    ng = np.array([max(len(g), 1) for g in games])
    G = np.zeros((nC, ng.max()), np.int64)
    for i, g in enumerate(games):
        G[i, :len(g)] = g
    for _ in range(steps):
        y = rng.choice(valid, P, replace=False)
        gsel = G[y, (rng.random(P) * ng[y]).astype(np.int64)]
        st, ln = start[gsel], end[gsel] - start[gsel]
        widx = st[:, None] + (rng.random((P, M)) * ln[:, None]).astype(np.int64)
        g = f(emb[torch.from_numpy(widx.ravel()).to(dev)].float())
        if center:
            g = g - g.mean(0, keepdim=True)
        seg = g.view(P, M, -1).mean(1)
        loss, _ = head(seg, torch.from_numpy(y).to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        Q = means(qg)[0]
        if center:
            Q = Q - means(cg)[1]
        return (F.normalize(Q) @ F.normalize(head.W).T).cpu().numpy()


def summary(label, S):
    """S：{(池, 抽樣, k): 分數矩陣}；印分類頭單獨分數（qscore 平均）與分池、分盤數。"""
    q = {key: qscore(v.astype(np.float64)).mean() for key, v in S.items()}
    keys = list(q)
    pick = lambda c: np.mean([q[x] for x in keys if c(x)])
    print(f'{label} 單獨：分數 {np.mean(list(q.values())):.4f}（{len(keys)} 組）；public {pick(lambda x: x[0] == "public"):.4f}、'
          f'private {pick(lambda x: x[0] == "private"):.4f}；每題 1／2／3／5 盤 '
          + '／'.join(f'{pick(lambda x, k=k: x[2] == k):.4f}' for k in KS)
          + '；6 個單位 ' + '／'.join(f'{pick(lambda x, p=p, d=d: x[:2] == (p, d)):.4f}' for p in POOLS for d in range(3)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default=','.join(VARIANTS))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--only', default='')  # 只跑某些（池|抽樣|k），量時間用；這時不存檔
    args = ap.parse_args()
    names = args.variants.split(',')
    dev = torch.device(args.device)
    if dev.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.12)
    idx = load_cache('data/cache/tests_1111')[0]
    with np.load(KG, allow_pickle=True) as w:
        assert (w['key'].astype(str) == idx.key.to_numpy(dtype=str)).all()
        row, kk = w['row'], w['k'].astype(np.int64)
    assert (np.diff(row) >= 0).all()
    mm = load_emb(KG)
    sp = splits(idx, 3)
    only = set(args.only.split(',')) if args.only else None
    r_all = np.arange(len(idx))
    out = {n: {} for n in names}
    for p in POOLS:
        crow = idx.index[(idx.pool == p) & (idx.kind == 'cand')].to_numpy()
        assert (np.diff(crow) == 1).all()
        a, b = np.searchsorted(row, crow[0]), np.searchsorted(row, crow[-1], side='right')
        keep = a + np.flatnonzero(kk[a:b] >= 7)
        emb = torch.from_numpy(np.asarray(mm[keep])).to(dev)
        rowp = row[keep]
        start, end = np.searchsorted(rowp, r_all), np.searchsorted(rowp, r_all, side='right')
        print(f'{p}：候選窗口（第 7 手以後）{len(keep):,} 個上 {dev}', flush=True)
        for (pp, d, k), (cg, qg) in sp.items():
            if pp != p or (only and f'{p}|{d}|{k}' not in only):
                continue
            assert all(len(g) == 10 - k for g in cg) and all(len(g) == k for g in qg)
            for n in names:
                t0 = time.time()
                S = train_head(emb, start, end, cg, qg, steps=args.steps, seed=args.seed, **VARIANTS[n])
                out[n][p, d, k] = S
                print(f'  {n} {p}|{d}|{k}：單獨 {qscore(S.astype(np.float64)).mean():.4f}，{time.time() - t0:.1f} 秒', flush=True)
        del emb
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    for n in names:
        lab = n if args.seed == 0 else f'{n}_s{args.seed}'  # 種子不是 0 的另取名字
        summary(lab, out[n])
        if not only:
            np.savez(f'{R}kgx_A_heads_{lab}.npz', **{f'{lab}|1500|{p}|{d}|{k}': S.astype(np.float16) for (p, d, k), S in out[n].items()})
            print(f'已存 {R}kgx_A_heads_{lab}.npz', flush=True)
    if 'kgA_base' in names and args.seed == 0:  # 和現行 kgZL（runs/heads_kgZL.npz）逐矩陣比對
        with np.load(R + 'heads_kgZL.npz') as h:
            Z = {key: h[f'kgZL|1500|{key[0]}|{key[1]}|{key[2]}'] for key in out['kgA_base']}
        summary('kgZL（現存檔，同一個計分程式）', Z)
        mine = {key: S.astype(np.float16) for key, S in out['kgA_base'].items()}
        summary('kgA_base 存成 float16 後', mine)
        diff = max(np.abs(mine[key].astype(np.float32) - Z[key].astype(np.float32)).max() for key in Z)
        cor = np.mean([np.corrcoef(mine[key].astype(np.float64).ravel(), Z[key].astype(np.float64).ravel())[0, 1] for key in Z])
        same = np.mean([(np.argsort(-mine[key].astype(np.float64), 1)[:, :5] == np.argsort(-Z[key].astype(np.float64), 1)[:, :5]).all(1).mean() for key in Z])
        print(f'kgA_base 對 kgZL：最大絕對差 {diff:.5f}、相關 {cor:.6f}、每題前五名完全相同的比例 {same:.4f}', flush=True)


if __name__ == '__main__':
    main()
