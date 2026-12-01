"""測試集 8 方向推論平均（TTA）用的選擇殘差（研究結論_1116.md 2.1 第 3 項；runs/plan_1116_wf.json「KataGo特徵」第一個提案與審查）。
流程照 experiments/kg_trunk_resid.py：重播與輸入用 kg_trunk.py 的 _init／_work（虛手、無法重播的盤照原程式處理），段位設定 rank_1d、
模型、規則與貼目、合法點遮罩、殘差 x_a − Σ_p π(p)·x_p 都相同。差別只在每批輸入送上顯示卡後，對每個方向 g 先用 KataGo 的
apply_symmetry（external/katago_src_v1.18.1/KataGo-1.18.1/python/katago/train/data_processing_pytorch.py）轉換空間輸入平面
（全域輸入與段位設定不動），之後全部在轉換後的座標系裡算：合法點遮罩取轉換後輸入的第 1、2、6 平面；實際落點畫成 one-hot 平面、
用同一個函式轉換後取 argmax；殘差直接用轉換後座標系的主幹特徵，不轉回。g＝0 是恆等，計算和原程式相同。
CPU 每批輸入只建一次，所有方向共用；每 --chunk 盤送進程序池一次，限制排隊中的輸入量。
用法: python -I -X utf8 experiments/kg_trunk_resid_sym.py --syms 0,1,2,3,4,5,6,7 --rows runs/tta/stage0_rows.npy [--out runs/tta]
      [--workers 4] [--layers b5,b8,b11,b14,trunkfinal]（--rows：data/cache/tests_1111 快取列號的 .npy，由小到大；省略＝全部 14,200 盤）
輸出（--out 資料夾）：
  kg_r1d_res_s{g}_{層}.npz：格式同 runs/win/kg_r1d_res_{層}.npz（emb＝殘差 384 維 float16、row、k、key、ckpt、profile、layer、bad_rows，另加 sym），
    只含 --rows 的盤；row、k、key 和原始檔裡這些盤的列逐位元相同（assert 檢查）。每個 (g, 層) 先寫進同資料夾的暫存 .npy（memmap），
    抽完再串流寫成 npz、刪掉暫存檔，不把結果留在記憶體。
  sym_stats.json：每個 g 的實際落點 log π（π 和殘差用的相同：排除有子點與劫點、在 361 個棋盤點之間正規化）全部手合併的平均與每池平均、
    每盤平均、每盤三段（第 0～39、40～99、100 手以後）的加總與手數，以及轉換後落點不是空點、落在不合法點的次數（都應為 0）；
    game_sum_clip 是同樣三段、但每手先截斷在 log(1e-6) 的加總，口徑同 experiments/kg_torch.py --check（實驗紀錄 1513 行每段差絕對值平均
    0.0278 的那個基準；那次是 362 類含虛手、5 個段位設定，這裡是 rank_1d、361 點；虛手機率除了終局前幾手都極小，對方向之間的差影響可忽略）。
    g＝0 另記和 runs/win 原始檔的每手相對 L2 差（每池的中位、99%、最大；實驗紀錄 1718 行的獨立重算是中位約 5e-4）。
重跑：某個 g 的各層檔都在、sym_stats.json 也有它就跳過，其餘的 g 一起抽。sym_stats.json 綁定一組列號，換列號要換 --out。
  只看檔案在不在、不看程式版本：這支程式的算法修正後，要先刪 <out>/kg_r1d_res_s*.npz 與 sym_stats.json 再重跑。
  所有方向同一趟抽、最後才寫正式檔，中途中斷要從頭抽（第 0 段約 13 分可接受）；第 2 段（約 2.9 小時、夜間）之前要先補 chunk 層級的檢查點。
--profile rank_5k：改用 5 級的段位設定（PB 組 5 級成員用），原始方向檔改成 runs/win/kg_r5k_res_{層}.npz、輸出檔名 kg_r5k_res_s{g}_{層}.npz；
  其他都不變。段位設定只進 input_meta（主程序），建輸入的程序不受影響。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, 'experiments')
import numpy as np
import torch

from kg_trunk import CKPT, _init, _work, load_cache, load_model, profile_meta  # noqa: E402
from kgx_A_heads import load_emb  # noqa: E402
from katago.train.data_processing_pytorch import apply_symmetry  # noqa: E402
from katago.train.model_pytorch import ExtraOutputs  # noqa: E402

CACHE = 'data/cache/tests_1111'
ORIG = 'runs/win/kg_r1d_res_{}.npz'
PROFILE = 'rank_1d'
POOLS = ['public', 'private']
EDGES = [40, 100]  # 手數段的分界，同 experiments/kg_torch.py --check
LOG_CLIP = float(np.log(1e-6))  # 每手 log π 的截斷，同 experiments/kg_torch.py --check（game_sum_clip 用）


def full(name):
    """層的短名 → ExtraOutputs 的名稱（b5 → trunk_after_block5；trunkfinal 不變），是 kg_trunk_layers.short 的反函數。"""
    return f'trunk_after_block{name[1:]}' if name[:1] == 'b' and name[1:].isdigit() else name


@torch.no_grad()
def run_batch_sym(model, meta, bins, globs, acts, dev, layers, syms):
    """kg_trunk_resid.run_batch 的逐方向版：輸入只上傳一次，每個方向轉換空間平面後重跑模型，全部在轉換後的座標系裡算。
    回傳 {g: (各層殘差 [n, 384] float16 的 list, 實際落點 log π, 落點有子, 落點不合法)}。"""
    n = len(bins)
    b0 = torch.from_numpy(bins).to(dev).float()
    gl = torch.from_numpy(globs).to(dev)  # 全域輸入不動
    mt = torch.from_numpy(np.repeat(meta[None], n, 0)).to(dev)
    a0 = torch.from_numpy(acts.astype(np.int64)).to(dev)
    onehot = torch.nn.functional.one_hot(a0, 361).float().view(n, 1, 19, 19)  # 實際落點（張量位置 y*19+x）
    ar = torch.arange(n, device=dev)
    res = {}
    for s in syms:
        b = apply_symmetry(b0, s).contiguous()
        a = apply_symmetry(onehot, s).reshape(n, 361).argmax(1)
        eo = ExtraOutputs(layers)
        o = model(b, gl, input_meta=mt, extra_outputs=eo)
        logits = model.postprocess_output(o)[0][0][:, 0, :361].float()  # 只取棋盤點
        illegal = (b[:, 1] + b[:, 2] + b[:, 6]).reshape(n, 361) > 0
        logits[illegal] = -1e9
        pi = torch.softmax(logits, -1)  # 棋盤點之間正規化
        lp = torch.log_softmax(logits, -1)[ar, a]
        occ = (b[:, 1] + b[:, 2]).reshape(n, 361)[ar, a] > 0
        out = []
        for L in layers:
            t = eo.returned[L].float()
            assert t.dim() == 4 and t.shape[2:] == (19, 19), f'{L} 不是 NCHW：{tuple(t.shape)}'
            t = t.flatten(2)  # [n, C, 361]
            chosen = t[ar, :, a]
            expect = torch.bmm(t, pi.unsqueeze(2)).squeeze(2)  # Σ_p π(p)·trunk[:, :, p]
            out.append((chosen - expect).half().cpu().numpy())
        res[s] = (out, lp.double().cpu().numpy(), occ.cpu().numpy(), illegal[ar, a].cpu().numpy())
    return res


def main():
    global ORIG, PROFILE
    ap = argparse.ArgumentParser()
    ap.add_argument('--syms', default='0,1,2,3,4,5,6,7')
    ap.add_argument('--rows', default='')
    ap.add_argument('--out', default='runs/tta')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--layers', default='b5,b8,b11,b14,trunkfinal')
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--mem', type=float, default=0.3)
    ap.add_argument('--chunk', type=int, default=200)
    ap.add_argument('--profile', default=PROFILE)  # rank_1d 或 rank_5k
    args = ap.parse_args()
    tag = {'rank_1d': 'r1d', 'rank_5k': 'r5k'}[args.profile]
    PROFILE, ORIG = args.profile, f'runs/win/kg_{tag}_res_{{}}.npz'
    syms = [int(v) for v in args.syms.split(',')]
    assert len(set(syms)) == len(syms) and all(0 <= v < 8 for v in syms), '--syms 要是 0～7、不重複'
    names = args.layers.split(',')
    layers = [full(v) for v in names]
    os.makedirs(args.out, exist_ok=True)
    idx = load_cache(CACHE)[0]
    rows = np.load(args.rows).astype(np.int64) if args.rows else np.arange(len(idx))
    assert rows.ndim == 1 and len(rows) and (np.diff(rows) > 0).all() and rows[0] >= 0 and rows[-1] < len(idx), '--rows 要由小到大、不重複、在快取範圍內'
    sha = hashlib.sha1(rows.tobytes()).hexdigest()
    spath = os.path.join(args.out, 'sym_stats.json')
    if os.path.exists(spath):
        with open(spath, encoding='utf-8') as f:
            stats = json.load(f)
        assert stats['rows_sha1'] == sha, f'{spath} 是另一組列號抽的，請換 --out'
    else:
        stats = dict(rows_sha1=sha, rows=rows.tolist(), edges=EDGES, profile=PROFILE, ckpt=CKPT, syms={})
    path = lambda s, v: os.path.join(args.out, f'kg_{tag}_res_s{s}_{v}.npz')
    tmp = lambda s, v: os.path.join(args.out, f'_tmp_s{s}_{v}.npy')
    todo = [s for s in syms if not (str(s) in stats['syms'] and all(os.path.exists(path(s, v)) for v in names))]
    if len(todo) < len(syms):
        print(f'已完成、跳過的方向：{[s for s in syms if s not in todo]}', flush=True)
    if not todo:
        return

    # 原始方向檔裡這些盤的列（row、k、key 逐位元相同的依據）
    ref = None
    for v in names:
        assert os.path.exists(ORIG.format(v)), f'沒有原始方向檔 {ORIG.format(v)}，無法核對 row／k／key'
        with np.load(ORIG.format(v), allow_pickle=False) as d:
            cur = (d['row'], d['k'], d['key'])
        if ref is None:
            ref = cur
        assert all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(cur, ref)), f'{ORIG.format(v)} 的 row／k／key 和其他層不同'
    row0, k0, key0 = ref
    assert np.array_equal(key0, idx.key.to_numpy(dtype=str)), '原始檔的 key 和快取順序不同'
    lo, hi = np.searchsorted(row0, rows), np.searchsorted(row0, rows, side='right')
    sel = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi)])
    exp_row, exp_k = row0[sel], k0[sel]
    N = len(sel)
    del ref, cur, row0, k0
    gpool = idx.pool.to_numpy(dtype=str)[rows]
    print(f'{len(rows):,} 盤（原始檔 {N:,} 手），方向 {todo}，層 {names}（選擇殘差，段位設定 {PROFILE}），{args.workers} 個程序建輸入', flush=True)

    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(args.mem)
    torch.set_num_threads(2)
    model, cfg, _ = load_model(dev, swa=False)
    meta = profile_meta(PROFILE)
    mm = {(s, v): np.lib.format.open_memmap(tmp(s, v), mode='w+', dtype=np.float16, shape=(N, 384)) for s in todo for v in names}
    G = len(rows)
    acc = {s: dict(sum=np.zeros((G, 3)), clip=np.zeros((G, 3)), cnt=np.zeros((G, 3), np.int64), occ=np.zeros(G, np.int64), ill=np.zeros(G, np.int64))
           for s in todo}
    out_row, out_k = [], []
    buf = {k: [] for k in ['bins', 'globs', 'acts', 'row', 'k']}
    nbuf, pos, bad, t0, done = 0, 0, [], time.time(), 0

    def flush():
        nonlocal nbuf, pos
        if not nbuf:
            return
        cat = {k: np.concatenate(v) for k, v in buf.items()}
        for s0 in range(0, len(cat['acts']), args.bs):
            sl = slice(s0, s0 + args.bs)
            n = len(cat['acts'][sl])
            gi = np.searchsorted(rows, cat['row'][sl])
            seg = np.searchsorted(EDGES, cat['k'][sl], side='right')
            for s, (embs, lp, occ, ill) in run_batch_sym(model, meta, cat['bins'][sl], cat['globs'][sl], cat['acts'][sl], dev, layers, todo).items():
                for v, e in zip(names, embs):
                    mm[s, v][pos:pos + n] = e
                a = acc[s]
                np.add.at(a['sum'], (gi, seg), lp)
                np.add.at(a['clip'], (gi, seg), np.maximum(lp, LOG_CLIP))
                np.add.at(a['cnt'], (gi, seg), 1)
                np.add.at(a['occ'], gi, occ)
                np.add.at(a['ill'], gi, ill)
            pos += n
        out_row.append(cat['row'])
        out_k.append(cat['k'])
        for v in buf.values():
            v.clear()
        nbuf = 0

    with Pool(args.workers, initializer=_init, initargs=(cfg, 'self')) as pool:
        for c0 in range(0, len(rows), args.chunk):
            for r, bins, globs, acts, turns in pool.imap(_work, rows[c0:c0 + args.chunk], chunksize=4):
                done += 1
                if bins is None:
                    bad.append(int(r))
                    continue
                for k, v in zip(['bins', 'globs', 'acts', 'k'], [bins, globs, acts, turns]):
                    buf[k].append(v)
                buf['row'].append(np.full(len(acts), r, np.int32))
                nbuf += len(acts)
                if nbuf >= 8 * args.bs:
                    flush()
                if done % 200 == 0:
                    el = time.time() - t0
                    print(f'  {done:,}/{len(rows):,} 盤，{el / 60:.1f} 分，預估剩 {el / done * (len(rows) - done) / 60:.1f} 分', flush=True)
        flush()
    row = np.concatenate(out_row)
    kk = np.concatenate(out_k)
    assert pos == N and row.dtype == exp_row.dtype and kk.dtype == exp_k.dtype, f'抽出 {pos:,} 手，原始檔是 {N:,} 手'
    assert np.array_equal(row, exp_row) and np.array_equal(kk, exp_k), 'row／k 和原始檔對應的列不同'

    rep = {}
    if 0 in todo:  # g＝0 重現原始檔的程度：每手相對 L2 差，算法同 runs/verify_1114/feature/recompute_b11.py
        ppos = idx.pool.to_numpy(dtype=str)[exp_row]
        for v in names:
            orig = load_emb(ORIG.format(v))
            rel = np.empty(N, np.float32)
            for s0 in range(0, N, 16384):
                x = np.asarray(mm[0, v][s0:s0 + 16384], dtype=np.float32)
                y = np.asarray(orig[sel[s0:s0 + 16384]], dtype=np.float32)
                rel[s0:s0 + len(x)] = np.linalg.norm(x - y, axis=1) / np.maximum(np.linalg.norm(y, axis=1), 1e-6)
            del orig
            rep[v] = {p: dict(median=float(np.median(rel[ppos == p])), p99=float(np.quantile(rel[ppos == p], 0.99)), max=float(rel[ppos == p].max()),
                              n=int((ppos == p).sum())) for p in POOLS if (ppos == p).any()}
            print(f'g=0 對原始檔 {v}：每手相對 L2 差 ' + '；'.join(f'{p} 中位 {e["median"]:.1e}、99% {e["p99"]:.1e}、最大 {e["max"]:.1e}' for p, e in rep[v].items()), flush=True)

    for s in todo:
        for v, L in zip(names, layers):
            m = mm.pop((s, v))
            m.flush()
            part = path(s, v) + '.part'
            with open(part, 'wb') as f:
                np.savez(f, emb=m, row=exp_row, k=exp_k, key=key0, ckpt=CKPT, profile=PROFILE, layer=L, bad_rows=np.array(bad, np.int64), sym=s)
            del m
            os.replace(part, path(s, v))
            try:
                os.remove(tmp(s, v))
            except OSError as e:
                print(f'暫存檔 {tmp(s, v)} 刪不掉（{e}），可以手動刪除', flush=True)
        a = acc[s]
        tot, cnt = a['sum'].sum(1), a['cnt'].sum(1)
        stats['syms'][str(s)] = dict(
            n_pos=int(cnt.sum()), mean_logp=float(tot.sum() / cnt.sum()),
            pool_mean_logp={p: float(tot[gpool == p].sum() / cnt[gpool == p].sum()) for p in POOLS if (gpool == p).any()},
            n_nonempty=int(a['occ'].sum()), n_illegal=int(a['ill'].sum()),
            game_mean=(tot / np.maximum(cnt, 1)).tolist(), game_sum=a['sum'].tolist(), game_sum_clip=a['clip'].tolist(), game_cnt=a['cnt'].tolist(),
            game_nonempty=a['occ'].tolist(), game_illegal=a['ill'].tolist(), layers=names, time=time.strftime('%Y-%m-%d %H:%M:%S'))
        if s == 0:
            stats['syms']['0']['repro'] = rep
    stats['bad_rows'] = bad
    with open(spath + '.part', 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False)
    os.replace(spath + '.part', spath)
    ref0 = stats['syms'].get('0', {}).get('pool_mean_logp', {})
    for s in todo:
        e = stats['syms'][str(s)]
        print(f'方向 {s}：實際落點平均 log π ' + '；'.join(f'{p} {v:.4f}' + (f'（和 g=0 差 {v - ref0[p]:+.4f}）' if p in ref0 else '')
                                                    for p, v in e['pool_mean_logp'].items())
              + f'；落點有子 {e["n_nonempty"]} 手、落在不合法點 {e["n_illegal"]} 手', flush=True)
    print(f'完成：{len(todo)} 個方向 × {len(names)} 層、{N:,} 手、{len(rows) - len(bad):,} 盤（無法重播 {len(bad)} 盤），'
          f'耗時 {(time.time() - t0) / 60:.1f} 分；已存 {spath}', flush=True)


if __name__ == '__main__':
    main()
