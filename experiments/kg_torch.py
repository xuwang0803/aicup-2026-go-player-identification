"""KataGo 人類模型 b18c384nbt-humanv0 的 PyTorch 版：在本機重播新題棋局，取目標玩家每一手的段位落子機率（之後也取主幹特徵）。
權重與原始碼來自 KataGo 官方（11/13 使用者同意下載），放在 external/；權重用白名單解封（只准張量與基本容器），不執行檔案裡的程式。
段位設定照 KataGo v1.18.1 cpp/neuralnet/sgfmetadata.cpp 的 makeBasicRankProfile；規則、貼目、手數段照 experiments/katago_feats.py。
引擎回報的 policy 只在合法點之間正規化，這裡也把有子的點與劫點排除後再算機率。

第 1 關（--check N）：public 候選前 N 盤，算 5 個段位設定、3 個手數段的平均 log 機率與命中率，和封存的引擎特徵
runs/kg/archive_v8/feats_pub_cand.npz 比（引擎每次隨機旋轉棋盤，兩次引擎之間每段平均 log 機率差約 0.027、最大 0.078）。
用法: python -I -X utf8 experiments/kg_torch.py --check 20 [--device cuda] [--swa both|yes|no]
"""
import argparse
import bisect
import datetime
import pickle
import sys
import time
import types

import numpy as np
import torch

KG_PY = 'external/katago_src_v1.18.1/KataGo-1.18.1/python'
CKPT = 'external/katago_humanv0_ckpt/b18c384nbt-humanv0.ckpt'
sys.path.insert(0, 'src')
sys.path.insert(0, KG_PY)
from cache import load_cache  # noqa: E402
from katago.game.board import Board  # noqa: E402
from katago.game.features import Features  # noqa: E402
from katago.game.gamestate import GameState  # noqa: E402
from katago.game.sgfmetadata import SGFMetadata  # noqa: E402
from katago.train.model_pytorch import ExtraOutputs, Model  # noqa: E402

INV_RANK = {f'{d}d': 10 - d for d in range(1, 10)} | {f'{k}k': 9 + k for k in range(1, 21)}  # 9d→1、1d→9、1k→10、20k→29


def profile_meta(name):
    """humanSLProfile「rank_X」：KGS、2020-03-01、讀秒 1200＋30 秒×5、雙方都是人、對局是否計分未知。
    「fox22_X」：其他相同，來源改野狐、日期 2022-06-01（11/15 experiments/kg_profile_probe.py：比賽資料在這個設定下 log 機率最高）。"""
    kind, rank = name.split('_', 1)
    r = INV_RANK[rank]
    source, date = {'rank': (SGFMetadata.SOURCE_KGS, datetime.date(2020, 3, 1)), 'fox22': (SGFMetadata.SOURCE_FOX, datetime.date(2022, 6, 1))}[kind]
    m = SGFMetadata(inverseBRank=r, inverseWRank=r, bIsHuman=True, wIsHuman=True, gameRatednessIsUnknown=True,
                    tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200.0, periodTimeSeconds=30.0, byoYomiPeriods=5,
                    gameDate=date, source=source)
    return m.get_metadata_row(nextPlayer=Board.BLACK, boardArea=361)  # 兩邊段位相同，執黑執白的列一樣


class _AllowListUnpickler(pickle.Unpickler):
    """權重檔裡的 defaultdict 讓 weights_only=True 載不了；改用白名單：只准 11/13 用 pickletools 列出的 7 種（不執行就列得出），其他一律拒絕。"""
    OK = {('builtins', 'float'), ('builtins', 'set'), ('collections', 'OrderedDict'), ('collections', 'defaultdict'),
          ('torch._utils', '_rebuild_tensor_v2'), ('torch', 'FloatStorage'), ('torch', 'LongStorage')}

    def find_class(self, module, name):
        if ('builtins' if module == '__builtin__' else module, name) not in self.OK:
            raise pickle.UnpicklingError(f'權重檔要求不在白名單的物件：{module}.{name}')
        return super().find_class(module, name)


def load_model(device, swa):
    sd = torch.load(CKPT, map_location='cpu', weights_only=False,
                    pickle_module=types.SimpleNamespace(Unpickler=_AllowListUnpickler, load=pickle.load, __name__='allowlist_pickle'))
    key = 'swa_model' if swa else 'model'
    model = Model(sd['config'], 19)
    model.initialize()
    st = {}
    for k, v in sd[key].items():
        k2 = k
        while k2.startswith('module.') or k2.startswith('_orig_mod.'):
            k2 = k2.split('.', 1)[1]
        if 'score_belief_offset' in k2 or 'score_belief_parity' in k2 or k2 == 'n_averaged':
            continue
        st[k2] = v
    model.load_state_dict(st)
    return model.to(device).eval(), sd['config'], ('swa_model' in sd)


def replay(m, target_w, komi, features):
    """重播一盤（快取格式：row*19+col，第 0 列在最下面；白棋 +361）。回傳目標玩家每一手落子前的輸入、實際落點、手數。"""
    rules = dict(GameState.RULES_JAPANESE, whiteKomi=komi)
    gs = GameState(19, rules)
    bins, globs, acts, turns = [], [], [], []
    for t, v in enumerate(m):
        isw = v >= 361
        pt = int(v) % 361
        row, col = pt // 19, pt % 19
        pla = Board.WHITE if isw else Board.BLACK
        assert gs.board.pla == pla, '棋局不是黑白交替'
        if isw == target_w:
            b, g = gs.get_input_features(features)
            bins.append(b[0])
            globs.append(g[0])
            acts.append((18 - row) * 19 + col)
            turns.append(t)
        gs.play(pla, gs.board.loc(col, 18 - row))
    return np.stack(bins), np.stack(globs), np.array(acts), np.array(turns)


@torch.no_grad()
def policy_logp(model, bins, globs, metas, device, bs=64, want_trunk=False):
    """每個局面 × 每個段位設定：合法點之間正規化的落子 log 機率（回傳 [位置, 設定, 362]）。"""
    P = len(metas)
    occ = (bins[:, 1] + bins[:, 2] + bins[:, 6]).reshape(len(bins), 361) > 0  # 有子的點與劫點不合法
    illegal = np.concatenate([occ, np.zeros((len(bins), 1), bool)], 1)
    out = np.zeros((len(bins), P, 362), np.float32)
    trunk = []
    for s in range(0, len(bins), bs):
        b = torch.from_numpy(bins[s:s + bs]).to(device)
        g = torch.from_numpy(globs[s:s + bs]).to(device)
        n = len(b)
        for pi, meta in enumerate(metas):
            mt = torch.from_numpy(np.repeat(meta[None], n, 0)).to(device)
            eo = ExtraOutputs(['trunkfinal']) if want_trunk else None
            o = model(b, g, input_meta=mt, extra_outputs=eo)
            logits = model.postprocess_output(o)[0][0][:, 0, :].float()
            logits[torch.from_numpy(illegal[s:s + bs]).to(device)] = -1e9
            out[s:s + n, pi] = torch.log_softmax(logits, -1).cpu().numpy()
            if want_trunk:
                trunk.append(eo.returned['trunkfinal'].float().cpu().numpy())
    return out, trunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', type=int, default=20)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--swa', default='both', choices=['both', 'yes', 'no'])
    args = ap.parse_args()
    dev = torch.device(args.device)
    if dev.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(0.15)  # 顯示卡同時在訓練：這支最多用 15%，超過就讓自己失敗、不影響訓練
    torch.set_num_threads(8)
    arc = np.load('runs/kg/archive_v8/feats_pub_cand.npz', allow_pickle=True)
    profs = [str(p) for p in arc['profiles']]
    edges = [40, 100]
    metas = [profile_meta(p) for p in profs]
    idx, _, moves = load_cache('data/cache/tests_1111')
    rows = arc['rows'][:args.check]
    variants = {'both': [False, True], 'yes': [True], 'no': [False]}[args.swa]
    models = {}
    for swa in variants:
        model, cfg, has_swa = load_model(dev, swa)
        if swa and not has_swa:
            print('權重檔沒有 swa_model，跳過')
            continue
        models[swa] = model
    print(f'模型：version {cfg.get("version")}，{cfg.get("trunk_num_channels")} 通道，metadata_encoder {"有" if cfg.get("metadata_encoder") else "無"}；'
          f'比較 {len(rows)} 盤 × {len(profs)} 個設定（{", ".join(profs)}），裝置 {dev}', flush=True)
    features = Features(models[variants[0]].config, 19)
    acc = {swa: (np.zeros((len(rows), len(profs), 3)), np.zeros((len(rows), len(profs), 3)), np.zeros((len(rows), len(profs), 3))) for swa in models}
    t_feat = t_nn = 0.0
    npos = 0
    for gi, r in enumerate(rows):
        off, nm = int(idx.offset.values[r]), int(idx.n_moves.values[r])
        m = moves[off:off + nm].astype(np.int64)
        komi = 0.5 if int(idx.hd.values[r]) == 1 else 6.5
        t0 = time.time()
        bins, globs, acts, turns = replay(m, idx.color.values[r] == 'W', komi, features)
        t_feat += time.time() - t0
        npos += len(acts)
        ph = np.array([bisect.bisect_right(edges, t) for t in turns])
        for swa, model in models.items():
            t0 = time.time()
            lp, _ = policy_logp(model, bins, globs, metas, dev)
            t_nn += time.time() - t0
            la = lp[np.arange(len(acts)), :, acts]  # [位置, 設定]
            hit = (lp.argmax(-1) == acts[:, None])
            s, c, h = acc[swa]
            for k in range(3):
                sel = ph == k
                s[gi, :, k] = np.maximum(la[sel], np.log(1e-6)).sum(0)
                c[gi, :, k] = sel.sum()
                h[gi, :, k] = hit[sel].sum(0)
    print(f'局面 {npos:,} 個；特徵每局面 {t_feat / npos * 1000:.1f} 毫秒，模型每局面×設定 {t_nn / npos / len(profs) / len(models) * 1000:.2f} 毫秒', flush=True)
    ref_s, ref_c, ref_h = arc['logp'][:len(rows)], arc['cnt'][:len(rows)], arc['top1'][:len(rows)]
    for swa, (s, c, h) in acc.items():
        assert (c == ref_c).all(), f'每段手數和引擎不同：{np.abs(c - ref_c).sum()}'
        ok = c > 0
        d = (s / np.maximum(c, 1) - ref_s / np.maximum(ref_c, 1))[ok]
        dh = (h / np.maximum(c, 1) - ref_h / np.maximum(ref_c, 1))[ok]
        print(f'== {"SWA 權重" if swa else "一般權重"}：每段平均 log 機率差 平均 {d.mean():+.4f}、絕對值平均 {np.abs(d).mean():.4f}、最大 {np.abs(d).max():.4f}；'
              f'命中率差 平均 {dh.mean():+.4f}、絕對值平均 {np.abs(dh).mean():.4f}')
        for pi, p in enumerate(profs):
            dp = (s[:, pi] / np.maximum(c[:, pi], 1) - ref_s[:, pi] / np.maximum(ref_c[:, pi], 1))[ok[:, pi]]
            print(f'   {p}：平均 {dp.mean():+.4f}、絕對值平均 {np.abs(dp).mean():.4f}、最大 {np.abs(dp).max():.4f}')


if __name__ == '__main__':
    main()
