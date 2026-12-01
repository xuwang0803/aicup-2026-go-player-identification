"""hardneg（第五輪）：注意力池化認人模型加「同棋力困難負例」的兩個選項。複製自 experiments/kg_lm3_train.py（原檔不動）。
兩個選項都關掉（預設）時，網路、亂數順序、訓練與輸出都和 kg_lm3_train.py 相同（同一組參數、同一個種子，結果應逐位元相同或只差顯示卡的非決定性）。

--lvm d0,d1：同級加距 AAM。AAM 的冒名者 logit 改成 s·(cos θ_j + d0·[等級差 0] + d1·[等級差 1])，正解仍是 s·cos(θ_y + m)。
   等於要求正解要贏過同等級冒名者 d0、相鄰等級冒名者 d1 的額外餘弦。s=30 時 d0=0.05 讓同等級冒名者的梯度權重放大 e^1.5≈4.5 倍。
   等級取自訓練快取的 rank 欄（D、C、B、A、1D～6D 依序 0～9，每位玩家一個等級）。只改訓練損失；訓練準確率仍用未加距的餘弦算。
--strata 1：每批的 P 位玩家取「依等級排序後環狀連續的 P 位」，同級內的順序每一步用另一個亂數重抽（同 experiments/comp/kg_lm4c_train.py）。
   只有搭配 --sbc 才有作用（AAM 本來就對全部玩家算，批的組成不影響它）。
--sbc λ：批內冒名者對比。每盤的正例是同一位玩家的另一盤（G=2），負例是批內其他玩家的全部盤（--strata 1 時都是同級或相鄰等級），
   損失 λ·mean_i −log( e^{s(S_ip−0.2)} / (e^{s(S_ip−0.2)} + Σ_j e^{s S_ij}) )，S＝單位化盤向量的餘弦，s=30（同 kg_lm4c_train.py 的困難負例項，但不需要參考模型、負例取全部冒名者）。
每 500 步多印（任一選項打開時）：AAM 冒名者機率質量落在同等級的比例（不加距的 softmax，s=30）、批內對比項。

輸出和 kg_lm3_train.py 相同：<out_prefix>_model.pt（net、mu、sd、args、hold）、_train.npz（保留玩家盤向量）、_test.npz（新題盤向量），
所以 experiments/lm_apply.py（八方向）、kgx_B_plda_tr.py、kgx_B_prod_tr.py 都可以直接用。
用法: python -I -X utf8 experiments/round5/hardneg_lm5_train.py --out_prefix runs/round5_1121/hardneg/lmH1 --more <同 stage_more10.sh> --drop 0.1 --seed 0 --steps 18000 --hid 768 --lvm 0.05,0.025
"""
import argparse
import math
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cache import load_cache
from kgx_A_heads import load_emb
from model_v2 import AAMSoftmax

R = 'runs/'
DIRS = [R + 'kgtrain_p3000g8s1_res', R + 'kgtrain_p4000g8s1_res']
LAYERS = ['trunk_after_block5', 'trunk_after_block11', 'trunkfinal']
TEST = [R + f'win/kg_r1d_res_{L}.npz' for L in ['b5', 'b11', 'trunkfinal']]
NB = 40  # 手數分格數（每 8 手一格，第 312 手以後同一格）
LV = {'D': 0, 'C': 1, 'B': 2, 'A': 3, '1D': 4, '2D': 5, '3D': 6, '4D': 7, '5D': 8, '6D': 9}


def kbucket(k):
    return np.minimum(np.asarray(k) // 8, NB - 1)


class Net(nn.Module):
    def __init__(self, din, hid, dim, drop=0.0, pos=0, tf=0):
        super().__init__()
        if drop > 0:
            self.f = nn.Sequential(nn.Linear(din, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, hid), nn.GELU(), nn.Dropout(drop))
        else:
            self.f = nn.Sequential(nn.Linear(din, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
        self.pos = nn.Embedding(NB, hid) if pos else None
        if self.pos is not None:
            nn.init.zeros_(self.pos.weight)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(hid, 8, 2 * hid, 0.1, activation='gelu', batch_first=True, norm_first=True),
                                        tf, enable_nested_tensor=False) if tf else None
        self.att = nn.Linear(hid, 1)
        self.out = nn.Linear(2 * hid, dim)

    def forward(self, x, mask, kb):
        """x：(批, 手數, din)；mask：(批, 手數) True＝有效；kb：(批, 手數) 手數分格。"""
        h = self.f(x)
        if self.pos is not None:
            h = h + self.pos(kb)
        if self.tf is not None:
            h = self.tf(h, src_key_padding_mask=~mask)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, 1).unsqueeze(-1)
        mu = (w * h).sum(1)
        sd = torch.sqrt(((w * (h - mu.unsqueeze(1)) ** 2).sum(1)).clamp_min(1e-6))
        return self.out(torch.cat([mu, sd], 1))


class LvAAM(nn.Module):
    """AAMSoftmax（src/model_v2.py）加同級加距；初始化和 AAMSoftmax 一樣（同一次 torch.randn 呼叫），d0＝d1＝0 時損失相同。"""

    def __init__(self, embed_dim, n_classes, lvl, d0, d1, s=30.0, m=0.2):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_classes, embed_dim) * 0.01)
        self.s, self.m, self.d0, self.d1 = s, m, d0, d1
        self.register_buffer('lvl', lvl)

    def forward(self, emb, y):
        cos = F.linear(F.normalize(emb), F.normalize(self.W)).clamp(-1 + 1e-7, 1 - 1e-7)
        c = cos.gather(1, y[:, None])
        sin = torch.sqrt((1 - c * c).clamp_min(1e-7))
        phi = c * math.cos(self.m) - sin * math.sin(self.m)
        phi = torch.where(c > math.cos(math.pi - self.m), phi, c - math.sin(math.pi - self.m) * self.m)
        dl = (self.lvl[None, :] - self.lvl[y][:, None]).abs()
        bump = self.d0 * (dl == 0).float() + self.d1 * (dl == 1).float()
        logits = (cos + bump).scatter(1, y[:, None], phi) * self.s
        return F.cross_entropy(logits, y), (cos.argmax(1) == y).float().mean(), cos.detach()


def games_of(d):
    with np.load(os.path.join(d, 'meta.npz'), allow_pickle=False) as m:
        row, k, layers = m['row'], m['k'], list(m['layers'].astype(str))
        assert bool(m['resid']) and k.min() >= 7
    assert layers == LAYERS, f'{d} 的層是 {layers}'
    return np.load(os.path.join(d, 'emb.npy'), mmap_mode='r'), row, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_prefix', required=True)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--hold', type=int, default=1000)
    ap.add_argument('--P', type=int, default=128)
    ap.add_argument('--G', type=int, default=2)
    ap.add_argument('--L', type=int, default=96)  # 訓練時每盤取幾手（--crop 0：隨機不放回、照原順序；--crop 1：連續一段）
    ap.add_argument('--hid', type=int, default=512)
    ap.add_argument('--dim', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--mem', type=float, default=0.3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--drop', type=float, default=0.0)
    ap.add_argument('--pos', type=int, default=0)
    ap.add_argument('--tf', type=int, default=0)
    ap.add_argument('--crop', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)  # 讀資料的背景執行緒數
    ap.add_argument('--prefetch', type=int, default=8)  # 預先準備幾批
    ap.add_argument('--more', default='')  # 逗號分隔的額外訓練資料夾（同一批玩家多抽的盤）
    ap.add_argument('--lvm', default='')  # "d0,d1"：同級加距（空字串＝關）
    ap.add_argument('--strata', type=int, default=0)  # 1＝批內玩家取依等級排序的環狀連續一段（同級內每步重抽）
    ap.add_argument('--sbc', type=float, default=0.0)  # 批內冒名者對比的權重
    ap.add_argument('--log_every', type=int, default=500)
    ap.add_argument('--gate', default='')  # "步數:準確率下限"：該步紀錄區間的平均訓練準確率（選項全關時用該步印出的準確率）低於下限就停損，不存檔、結束碼 3
    args = ap.parse_args()
    gate = [float(v) for v in args.gate.split(':')] if args.gate else None
    assert gate is None or len(gate) == 2, '--gate 要寫成 步數:準確率下限'
    lvm = [float(v) for v in args.lvm.split(',')] if args.lvm else None
    assert lvm is None or len(lvm) == 2, '--lvm 要寫成 d0,d1'
    extra_on = lvm is not None or args.strata or args.sbc > 0
    assert args.sbc == 0 or args.G == 2, '--sbc 假設每位玩家每批 2 盤'
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    tidx = load_cache('data/cache/train')[0]
    pid_all, col_all = tidx.player_id.to_numpy(dtype=str), tidx.color.to_numpy(dtype=str)
    G, embs, kbs = [], [], []  # G：(資料夾編號, 起, 迄, row)
    for di, d in enumerate(DIRS + list(filter(None, args.more.split(',')))):
        e, row, k = games_of(d)
        st = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        en = np.append(st[1:], len(row))
        embs.append(e)
        kbs.append(kbucket(k))
        G += [(di, int(a), int(b), int(r)) for a, b, r in zip(st, en, row[st])]
    grow = np.array([g[3] for g in G])
    gpl = pid_all[grow]
    players = np.unique(gpl)
    hold = set(rng.choice(players, args.hold, replace=False))
    tr_players = np.array([p for p in players if p not in hold])
    cls = {p: i for i, p in enumerate(tr_players)}
    pg = [[] for _ in tr_players]
    for gi, p in enumerate(gpl):
        if p in cls:
            pg[cls[p]].append(gi)
    hold_games = [gi for gi, p in enumerate(gpl) if p in hold]
    print(f'訓練玩家 {len(tr_players):,} 位（{sum(map(len, pg)):,} 盤）、保留 {len(hold):,} 位（{len(hold_games):,} 盤）；'
          f'pos {args.pos}、tf {args.tf}、crop {args.crop}、hid {args.hid}、步數 {args.steps:,}', flush=True)
    if extra_on:
        rk = dict(zip(pid_all, tidx['rank'].to_numpy(dtype=str)))
        lv_np = np.array([LV[rk[p]] for p in tr_players])
        print(f'hardneg 選項：lvm {lvm}、strata {args.strata}、sbc {args.sbc:g}；訓練玩家等級人數 '
              + '、'.join(f'{k} {int((lv_np == v).sum())}' for k, v in LV.items()), flush=True)
    if args.strata:
        srng = np.random.default_rng(args.seed + 1000)
    samp = np.concatenate([np.asarray(embs[G[gi][0]][G[gi][1]:G[gi][2]], dtype=np.float32) for gi in rng.choice(np.concatenate(pg), 600, replace=False)])
    mu = torch.from_numpy(samp.mean(0)).to(dev)
    sd = torch.from_numpy(samp.std(0) + 1e-4).to(dev)
    net = Net(samp.shape[1], args.hid, args.dim, args.drop, args.pos, args.tf).to(dev)
    if lvm is None:
        head = AAMSoftmax(args.dim, len(tr_players), s=30.0, m=0.2).to(dev)
    else:
        head = LvAAM(args.dim, len(tr_players), torch.from_numpy(lv_np).long(), lvm[0], lvm[1], s=30.0, m=0.2).to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=args.lr, weight_decay=1e-4)
    warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(t, args.steps) / args.steps)))
    lv_t = torch.from_numpy(lv_np).long().to(dev) if extra_on else None

    def pack(xs, bs):
        T = max(len(x) for x in xs)
        X = np.zeros((len(xs), T, xs[0].shape[1]), np.float32)
        M = np.zeros((len(xs), T), bool)
        B = np.zeros((len(xs), T), np.int64)
        for i, (x, b) in enumerate(zip(xs, bs)):
            X[i, :len(x)] = x
            M[i, :len(x)] = True
            B[i, :len(x)] = b
        Mt = torch.from_numpy(M).to(dev)
        Xt = (torch.from_numpy(X).to(dev) - mu) / sd
        return Xt * Mt.unsqueeze(-1), Mt, torch.from_numpy(B).to(dev)

    def plan():
        """主執行緒依序抽亂數（玩家、盤、每盤取哪幾手）；--strata 0 時順序和 kg_lm3_train.py 完全相同。"""
        if args.strata:
            order = np.lexsort((srng.random(len(tr_players)), lv_np))
            s0_ = int(rng.integers(0, len(tr_players)))
            y = order[(s0_ + np.arange(args.P)) % len(tr_players)]
        else:
            y = rng.choice(len(tr_players), args.P, replace=False)
        gids = [pg[c][j] for c in y for j in rng.choice(len(pg[c]), args.G, replace=False)]
        sels = []
        for gi in gids:
            di, a, b, _ = G[gi]
            n = b - a
            if args.L and n > args.L:
                if args.crop:
                    s = int(rng.integers(0, n - args.L + 1))
                    sels.append(np.arange(s, s + args.L))
                else:
                    sels.append(np.sort(rng.choice(n, args.L, replace=False)))
            else:
                sels.append(None)
        return y, gids, sels

    def load(gids, sels):
        """背景執行緒讀 memmap，保持 float16（到顯示卡上才轉 float32，數值和先轉相同）。"""
        xs, bs = [], []
        for gi, sel in zip(gids, sels):
            di, a, b, _ = G[gi]
            x, kb = np.asarray(embs[di][a:b]), kbs[di][a:b]
            if sel is not None:
                x, kb = x[sel], kb[sel]
            xs.append(x)
            bs.append(kb)
        T = max(len(x) for x in xs)
        X = np.zeros((len(xs), T, xs[0].shape[1]), np.float16)
        M = np.zeros((len(xs), T), bool)
        B = np.zeros((len(xs), T), np.int64)
        for i, (x, kb) in enumerate(zip(xs, bs)):
            X[i, :len(x)] = x
            M[i, :len(x)] = True
            B[i, :len(x)] = kb
        return X, M, B

    def sbc_loss(emb, yb):
        en = F.normalize(emb, dim=1)
        S = en @ en.T
        same = yb[:, None] == yb[None, :]
        pos = same & ~torch.eye(len(yb), dtype=torch.bool, device=dev)
        sp = 30.0 * ((S * pos).sum(1) / pos.sum(1).clamp_min(1) - 0.2)
        neg = (30.0 * S).masked_fill(same, -1e4)
        return (torch.logsumexp(torch.cat([sp[:, None], neg], 1), 1) - sp).mean()

    pool = ThreadPoolExecutor(args.workers)
    queue = deque()
    for _ in range(min(args.prefetch, args.steps)):
        y_, g_, s_ = plan()
        queue.append((y_, pool.submit(load, g_, s_)))
    run = torch.zeros(3, device=dev)  # 區間累加：同等級冒名者質量、批內對比項、訓練準確率
    net.train()
    for step in range(1, args.steps + 1):
        y, fut = queue.popleft()
        if step + len(queue) < args.steps:
            y_, g_, s_ = plan()
            queue.append((y_, pool.submit(load, g_, s_)))
        Xn, Mn, Bn = fut.result()
        M = torch.from_numpy(Mn).to(dev)
        X = ((torch.from_numpy(Xn).to(dev).float() - mu) / sd) * M.unsqueeze(-1)
        B = torch.from_numpy(Bn).to(dev)
        emb = net(X, M, B)
        yb = torch.from_numpy(np.repeat(y, args.G)).to(dev)
        if lvm is None:
            loss, acc = head(emb, yb)
            cos = None
        else:
            loss, acc, cos = head(emb, yb)
        tot = loss
        if args.sbc > 0:
            sl = sbc_loss(emb, yb)
            tot = loss + args.sbc * sl
        if extra_on:
            with torch.no_grad():
                if cos is None:
                    cos = F.linear(F.normalize(emb), F.normalize(head.W)).clamp(-1 + 1e-7, 1 - 1e-7)
                p = torch.softmax(30.0 * cos.scatter(1, yb[:, None], -1e4), 1)
                samelv = (lv_t[None, :] == lv_t[yb][:, None]).float()
                run += torch.stack([(p * samelv).sum(1).mean(), sl.detach() if args.sbc > 0 else torch.zeros((), device=dev), acc.detach()])
        opt.zero_grad(set_to_none=True)
        tot.backward()
        opt.step()
        sched.step()
        if step % args.log_every == 0:
            extra = ''
            if extra_on:
                r_ = (run / args.log_every).tolist()
                run.zero_()
                extra = f'；冒名者質量在同等級 {r_[0]:.3f}、批內對比項 {r_[1]:.3f}、區間平均準確率 {r_[2]:.3f}'
            print(f'  step {step:,} loss {loss.item():.3f} 訓練準確率 {acc.item():.3f}{extra}（{(time.time() - t0) / 60:.1f} 分）', flush=True)
            if gate and step == int(gate[0]):
                a_ = r_[2] if extra_on else acc.item()
                if a_ < gate[1]:
                    print(f'停損：第 {step:,} 步訓練準確率 {a_:.3f}（下限 {gate[1]}），不存檔結束', flush=True)
                    pool.shutdown(cancel_futures=True)
                    sys.exit(3)
    pool.shutdown()
    net.eval()
    torch.save({'net': net.state_dict(), 'mu': mu.cpu().numpy(), 'sd': sd.cpu().numpy(), 'args': vars(args), 'hold': sorted(hold)}, args.out_prefix + '_model.pt')

    def embed_groups(get, n_groups, bs=64):
        out = np.zeros((n_groups, args.dim), np.float32)
        with torch.no_grad():
            for s in range(0, n_groups, bs):
                xb = [get(i) for i in range(s, min(s + bs, n_groups))]
                X, M, B = pack([x for x, _ in xb], [b for _, b in xb])
                out[s:s + len(xb)] = net(X, M, B).cpu().numpy()
        return out

    hg = np.array(hold_games)
    Eh = embed_groups(lambda i: (np.asarray(embs[G[hg[i]][0]][G[hg[i]][1]:G[hg[i]][2]], dtype=np.float32), kbs[G[hg[i]][0]][G[hg[i]][1]:G[hg[i]][2]]), len(hg))
    hrow = grow[hg]
    o = np.argsort(hrow)
    np.savez(args.out_prefix + '_train.npz', mean=Eh[o][:, None, :], cnt=np.array([G[g][2] - G[g][1] for g in hg])[o], row=hrow[o],
             player=pid_all[hrow[o]], color=col_all[hrow[o]], src=np.array([G[g][0] for g in hg])[o], layers=np.array(['lm']))
    print(f'保留玩家 {len(hg):,} 盤的盤向量已存（{(time.time() - t0) / 60:.1f} 分）', flush=True)
    metas = []
    for p in TEST:
        with np.load(p, allow_pickle=False) as d:
            metas.append({k: d[k] for k in ['row', 'k', 'key']})
    for m in metas[1:]:
        assert all(np.array_equal(metas[0][k], m[k]) for k in ['row', 'k', 'key'])
    te = [load_emb(p) for p in TEST]
    row, k, key = metas[0]['row'].astype(np.int64), metas[0]['k'].astype(np.int64), metas[0]['key']
    use = np.flatnonzero(k >= 7)
    gs = np.flatnonzero(np.r_[True, row[use][1:] != row[use][:-1]])
    ge = np.append(gs[1:], len(use))
    assert np.array_equal(row[use][gs], np.arange(len(key))), '新題每盤都要有第 7 手以後的窗口'
    kb_t = kbucket(k)

    def get_test(i):
        ii = use[gs[i]:ge[i]]
        x = np.concatenate([np.asarray(e[ii[0]:ii[-1] + 1], dtype=np.float32)[ii - ii[0]] for e in te], 1)
        return x, kb_t[ii]
    Et = embed_groups(get_test, len(key))
    sums = np.zeros((len(key), 3, args.dim))
    sums[:, 0] = Et
    cnt = np.zeros((len(key), 3), np.int64)
    cnt[:, 0] = 1
    np.savez(args.out_prefix + '_test.npz', sums=sums, cnt=cnt, key=key, src=np.array(','.join(TEST)))
    print(f'新題 {len(key):,} 盤的盤向量已存；全部耗時 {(time.time() - t0) / 60:.1f} 分', flush=True)


if __name__ == '__main__':
    main()
