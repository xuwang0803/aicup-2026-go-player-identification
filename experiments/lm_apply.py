"""把注意力池化認人模型（experiments/kg_lm3_train.py 存的 <模型>_model.pt）套到三層選擇殘差檔，算新題的盤向量（TTA 用）。
算法照抄 kg_lm3_train.py 末段對測試集的做法：同一個 Net（從 kg_lm3_train.py 匯入）、eval 模式、只用第 7 手以後（k≥7）、
模型檔存的 mu／sd 標準化、手數分格 kbucket、pack 與 embed_groups（每批 64 盤，補零到該批最長再乘遮罩）。只算 --rows 的盤（依列號由小到大）。
三層依序是 b5、b11、trunkfinal，檔名＝--feat_prefix 加 _b5.npz、_b11.npz、_trunkfinal.npz：可以是 runs/win 的原始方向檔（預設，
即 kg_lm3_train.TEST），或 runs/tta 的轉向檔（例如 runs/tta/kg_r1d_res_s3，kg_trunk_resid_sym.py 的輸出）；三個檔的 row、k、key 要相同。
輸出 npz 的格式同 <模型>_test.npz（sums（盤數, 3, 維度）第 0 段放盤向量、cnt、key、src），差別是只有 --rows 的盤（key 也只有這些盤），
另加 rows＝這些盤的快取列號。省略 --rows 時就是全部 14,200 盤，和 <模型>_test.npz 同形狀。
--check：改用原始方向檔重算這些盤，和 <模型>_test.npz 的對應列比較，印出最大相對差（每盤 max|差| ÷ max|存檔|，取最大，
  同 experiments/excl/lm_recheck.py；目標 ≤1e-5），並存進輸出檔的 check_maxrel。帶 --rows 時核對的是和轉向檔相同的批次組成；
  不帶 --rows 就是審查要求的全部 14,200 盤重算（批次組成和 kg_lm3_train.py 相同）。stage_tta0.sh 兩種都跑。
輸出先寫 <out>.part 再改名，中斷時不會留下看起來完整的檔。
用法: python -I -X utf8 experiments/lm_apply.py --model runs/lm/lm41 --feat_prefix runs/tta/kg_r1d_res_s3 --rows runs/tta/stage0_rows.npy --out runs/tta/lm41s3_test.npz
      python -I -X utf8 experiments/lm_apply.py --model runs/lm/lm41 --rows runs/tta/stage0_rows.npy --check --out runs/tta/lm41orig_test.npz
      python -I -X utf8 experiments/lm_apply.py --model runs/lm/lm41 --check --out runs/tta/lm41origfull_test.npz
"""
import argparse
import os
import sys
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'experiments')
import numpy as np
import torch

from kg_lm3_train import TEST, Net, kbucket  # noqa: E402
from kgx_A_heads import load_emb  # noqa: E402

ORIG = 'runs/win/kg_r1d_res'
TOL = 1e-5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)  # 模型前綴，例如 runs/lm/lm41
    ap.add_argument('--feat_prefix', default=ORIG)
    ap.add_argument('--rows', default='')  # 快取列號的 .npy；省略＝全部
    ap.add_argument('--out', required=True)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--mem', type=float, default=0.3)
    args = ap.parse_args()
    t0 = time.time()
    feats = [f'{args.feat_prefix}_{L}.npz' for L in ['b5', 'b11', 'trunkfinal']]
    assert not args.check or feats == TEST, '--check 要用原始方向檔（不要給 --feat_prefix）'
    dev = torch.device(args.device)
    if dev.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.mem)
    ck = torch.load(args.model + '_model.pt', map_location='cpu', weights_only=False)
    a = ck['args']
    net = Net(1152, a['hid'], a['dim'], a.get('drop', 0.0), a.get('pos', 0), a.get('tf', 0)).to(dev)
    net.load_state_dict(ck['net'])
    net.eval()
    mu, sd = torch.from_numpy(ck['mu']).to(dev), torch.from_numpy(ck['sd']).to(dev)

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

    def embed_groups(get, n_groups, bs=64):
        out = np.zeros((n_groups, a['dim']), np.float32)
        with torch.no_grad():
            for s in range(0, n_groups, bs):
                xb = [get(i) for i in range(s, min(s + bs, n_groups))]
                X, M, B = pack([x for x, _ in xb], [b for _, b in xb])
                out[s:s + len(xb)] = net(X, M, B).cpu().numpy()
        return out

    metas = []
    for p in feats:
        with np.load(p, allow_pickle=False) as d:
            metas.append({k: d[k] for k in ['row', 'k', 'key']})
    for m in metas[1:]:
        assert all(np.array_equal(metas[0][k], m[k]) for k in ['row', 'k', 'key']), '三層檔的 row／k／key 不同'
    te = [load_emb(p) for p in feats]
    row, k, key = metas[0]['row'].astype(np.int64), metas[0]['k'].astype(np.int64), metas[0]['key']
    use = np.flatnonzero(k >= 7)
    gs = np.flatnonzero(np.r_[True, row[use][1:] != row[use][:-1]])
    ge = np.append(gs[1:], len(use))
    grow = row[use][gs]  # 檔裡有第 7 手以後窗口的盤（由小到大）
    rows = np.load(args.rows).astype(np.int64) if args.rows else np.arange(len(key))
    assert (np.diff(rows) > 0).all(), '--rows 要由小到大、不重複'
    gi = np.minimum(np.searchsorted(grow, rows), len(grow) - 1)
    assert np.array_equal(grow[gi], rows), '有盤在特徵檔裡沒有第 7 手以後的窗口'
    kb_t = kbucket(k)

    def get_test(i):
        ii = use[gs[gi[i]]:ge[gi[i]]]
        x = np.concatenate([np.asarray(e[ii[0]:ii[-1] + 1], dtype=np.float32)[ii - ii[0]] for e in te], 1)
        return x, kb_t[ii]
    E = embed_groups(get_test, len(rows))
    sums = np.zeros((len(rows), 3, a['dim']))
    sums[:, 0] = E
    cnt = np.zeros((len(rows), 3), np.int64)
    cnt[:, 0] = 1
    extra = {}
    if args.check:
        with np.load(args.model + '_test.npz') as f:
            assert np.array_equal(f['key'], key), f'{args.model}_test.npz 的 key 和特徵檔不同'
            saved = f['sums'][rows, 0]
        rel = np.abs(E - saved).max(1) / (np.abs(saved).max(1) + 1e-9)
        extra = dict(check_maxrel=float(rel.max()), check_tol=TOL)
        print(f'{args.model} 核對：{len(rows):,} 盤用原始方向檔重算，對 {args.model}_test.npz 最大相對差 {rel.max():.1e}（中位 {np.median(rel):.1e}；'
              f'目標 ≤{TOL:g}）{"，通過" if rel.max() <= TOL else "，沒過"}', flush=True)
    with open(args.out + '.part', 'wb') as f:  # 傳檔案物件，numpy 不會在檔名後面再補 .npz
        np.savez(f, sums=sums, cnt=cnt, key=key[rows], src=np.array(','.join(feats)), rows=rows, **extra)
    os.replace(args.out + '.part', args.out)
    print(f'{args.model}：{len(rows):,} 盤的盤向量（{args.feat_prefix}），{time.time() - t0:.0f} 秒；已存到 {args.out}', flush=True)


if __name__ == '__main__':
    main()
