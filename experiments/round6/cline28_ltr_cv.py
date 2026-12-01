"""【cline28（第六輪，11/21）複製版：複製自 experiments/round4/ltr_review_cv.py（原檔不動），學法逐行照抄，只改三處：
  1. --feat 可以給絕對路徑（第六輪的新基準特徵檔在 runs/round6_1121/cline28/<名稱>/）；相對名稱時照原檔讀 runs/round4_1120/C/。
     TAG 改用檔名（feat_<名稱>.npz → <名稱>_），runs/round4_1120/C/feat_v26h.npz 時 TAG 是空的（同原檔）。
  2. --cachedir：P1 基準快取的資料夾（預設同原檔 runs/round4_1120/C/）；新基準又要擬真時一定要給，不寫進 round4。
  3. 種子：11211～11216 是 N12 的驗收種子，一律不准；其他只准開發種子 777／99／4242／2024／31337／8888，或登記給第二十八版 b 的 11221～11226。
  第二十八版 b 的流程（experiments/round6/cline28_pipeline.sh）只用 --sim 0 --saveown --save（擬真另由 cline28_eval.py 做）。
  用 groups_v26h 的特徵檔、LTR_THREADS=1 時，存的成員要和 runs/round4_1120/驗收/ltr_own10_final.npz 逐位元相同（SHA-256 14f2dd2c…2202）。】
──以下是原檔說明──
【C_review 11/21 複製版：複製自 experiments/round4/ltr_train.py，只加 --cv 1（池內三折交叉，依候選分折），原檔不動；不存正式版。
  用法：python -I -X utf8 experiments/round4/ltr_review_cv.py <選定設定> --cv 1 --sim 0 --save 路徑.npz，再用 ltr_review_eval.py --variants std 評。
  另加 --folds K（折數，預設 3）、--saveown 路徑.npz（存每池只用本池學的全部折 × 成員，給 ltr_real_own.py 套到本池真正新題）。】
第四輪 C（11/20）學出來的重排，第二步：在第二十六版 h 總分上學殘差重排，兩池交叉，P1 擬真。
模型：每題前 N 名（依總分）的新分數 SS' = SS + T_k·g(φ)，g 是特徵 φ 的函數（lin＝線性、link＝每種盤數一組線性、mlp＝兩層小網路），
  前 N 名以外的候選不動。特徵由 experiments/round4/ltr_data.py 產生（只用該題自己的列與候選自己的登錄盤）。
損失：整列 600 位候選的 softmax 交叉熵（底＝SS/T_k，T_k 用第二十六版 h 的 0.198／0.140／0.123／0.125），正解在前 N 名外時 g 只進分母。
兩池交叉：在一池（三個抽樣 × 四種盤數）學、套用到另一池；兩個方向合起來得到 24 格的 SS'，
  再照 experiments/round3_1120/v26h_add.py 重擬 T_k、D' 出題、P1 重排，和第二十六版 h＋P1 成對比較。
輪數：先在學習池內用 400 位候選的題（三個抽樣）學、另 200 位候選的題驗（--select q＝不重排 qscore，nll＝NLL）選輪數，
  再用全部的題以該輪數重學；另一池不參與任何選擇（它的數字只印出來看）。
對照：--ctrl perm＝每題前 N 名的特徵在題內隨機打亂（學與套用都打亂，模型拿不到「哪位候選」的資訊）；
     --ctrl label＝學習池每格的正解位置換成同格另一題的正解位置（保留名次分布、打斷特徵和正解的關係）。
只讀 runs/round4_1120/C/feat_v26h.npz 與第二十六版 h 的 P1 基準快取，只印統計量。
用法：python -I -X utf8 experiments/round4/ltr_train.py --model mlp --N 20 --feats base,grp,fine,dis,ctx --seeds 777,99 [--ctrl perm|label] [--sim 1]
11/21 加：--stdpool 1＝特徵標準化每池分開（各池用自己的自我測驗特徵）；--final 路徑.npz＝正式版（兩池自我測驗一起學，存權重，
  給 experiments/round4/ltr_real.py 套到真正新題）；環境變數 LTR_THREADS＝執行緒數（預設 2）。
  --finalx 路徑.npz＝存兩池交叉的成員（交叉套用版：每池真正新題用另一池學的成員，和驗收的模型逐位元相同）；--fixep 27,32,...＝固定每個成員的輪數。
  --feat feat_<名稱>.npz＝換過 LM 成員的新基準（ltr_data.py --swap --tag 名稱 產生）。"""
import ctypes

_K32 = ctypes.windll.kernel32  # 指定型別：64 位元下不指定時 GetCurrentProcess 的 -1 會被截成 32 位元，SetPriorityClass 失敗（錯誤 6）
_K32.GetCurrentProcess.restype = ctypes.c_void_p
_K32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
assert _K32.SetPriorityClass(_K32.GetCurrentProcess(), 0x4000), '無法降低優先順序'
import os

NT = os.environ.get('LTR_THREADS', '2')  # 11/21 加：執行緒數可由環境變數改（兩支並行時各用 1）
for v in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[v] = NT
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import sys
import time

R3 = 'runs/levers_night_1117/'
sys.path.insert(0, R3 + 'local')
sys.path.insert(0, R3 + 'joint')
import numpy as np
import torch

torch.set_num_threads(int(NT))
import jlib as J
import vlib as C

OUT = 'runs/round4_1120/C/'
TK_V26H = {1: 0.198, 2: 0.140, 3: 0.123, 5: 0.125}
MAIN = ['pre', 'PB', 'LM', 'NG', 'Z']
FINE = ['B16', 'O', 'E17', 'sg', '短段', 'KG', 'AD', 'JS']
TRI = ['值', '差頂', 'log名次']
FS = {'base': ['總分/T', '總分差頂/T', 'log題內位置', '題熵', '題第一第二差', 'k1', 'k2', 'k3', 'k5'],
      'grp': [f'{g}:{t}' for g in MAIN for t in TRI],
      'fine': [f'{g}:{t}' for g in FINE for t in TRI],
      'dis': ['三組值標準差', '五組第一名數', '五組最小log名次', '三組log名次全距'],
      'lvl': ['題等級', '候選等級', '等級差', '等級差絕對值', '等級分布重疊'],
      'col': ['題執黑比例', '候選執黑比例', '執黑比例差', '題讓子比例', '候選讓子比例', '題log手數', '候選log手數', 'log手數差']}
FS['ctx'] = FS['lvl'] + FS['col']

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='mlp')
ap.add_argument('--N', type=int, default=20)
ap.add_argument('--feats', default='base,grp,fine,dis,ctx')
ap.add_argument('--hidden', type=int, default=64)
ap.add_argument('--drop', type=float, default=0.1)
ap.add_argument('--wd', type=float, default=1e-3)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--ctrl', default='none')
ap.add_argument('--mode', default='full')
ap.add_argument('--select', default='q')
ap.add_argument('--ktrain', default='1,2,3,5')
ap.add_argument('--kapply', default='1,2,3,5')
ap.add_argument('--seeds', default='')
ap.add_argument('--sim', type=int, default=1)
ap.add_argument('--save', default='')
ap.add_argument('--tseed', type=int, default=0)
ap.add_argument('--ens', type=int, default=1)
ap.add_argument('--struct', default="D'")
ap.add_argument('--showw', type=int, default=0)
ap.add_argument('--stdpool', type=int, default=0)  # 11/21 加：1＝特徵標準化每池分開（各池用自己自我測驗、學習 k 那幾格的平均與標準差）
ap.add_argument('--final', default='')  # 11/21 加：正式版，兩池自我測驗一起學，存權重與每池標準化到這個 npz（不做兩池交叉與擬真）
ap.add_argument('--finalx', default='')  # 11/21 加：把兩池交叉的成員（public 學 5 個、private 學 5 個）存起來，正式版「交叉套用」用（每池用另一池學的成員）
ap.add_argument('--fixep', default='')  # 11/21 加：兩池交叉時不用池內驗選輪數，成員 m 固定學第 FIX[m] 輪（用來驗正式版權重那種較長的學法）
ap.add_argument('--feat', default='feat_v26h.npz')  # 11/21 加：特徵檔（B 線換 LM 成員後用 ltr_data.py --swap --tag 重做的 feat_<名稱>.npz）
ap.add_argument('--cv', type=int, default=0)  # C_review 加：1＝池內交叉（不跨池）
ap.add_argument('--folds', type=int, default=3)  # C_review 加：池內交叉的折數
ap.add_argument('--saveown', default='')  # C_review 加：把每池全部折的成員（只用本池學的）存起來，給 ltr_real_own.py 套到本池真正新題
ap.add_argument('--cachedir', default='')  # cline28 加：P1 基準快取的資料夾（預設同原檔 OUT）
a = ap.parse_args()
assert not a.final and not a.finalx, 'C_review 的複製版不存正式版'
T0 = time.time()
for sd in [int(x) for x in a.seeds.split(',') if x]:
    assert not 11201 <= sd <= 11206 or a.ctrl == 'none', '驗收種子只跑正式設定'
    assert not 11211 <= sd <= 11216, 'cline28：11211～11216 是 N12 的驗收種子，不准用'  # cline28 加
    assert sd in (777, 99, 4242, 2024, 31337, 8888) or 11221 <= sd <= 11226, f'cline28：種子 {sd} 不是開發種子，也不是登記給第二十八版 b 的 11221～11226'  # cline28 加

FEATP = a.feat if (os.path.isabs(a.feat) or os.path.exists(a.feat)) else OUT + a.feat  # cline28 改：特徵檔可給絕對路徑
Z_ = np.load(FEATP)
TAG = '' if FEATP == OUT + 'feat_v26h.npz' else os.path.basename(FEATP)[5:-4] + '_'  # 換過 LM 成員的新基準：P1 基準快取另外存（cline28 改：用檔名）
CACHE = (a.cachedir.replace('\\', '/').rstrip('/') + '/') if a.cachedir else OUT  # cline28 加
assert not (TAG and a.sim and a.seeds and CACHE == OUT and os.path.isabs(a.feat)), 'cline28：新基準要擬真時給 --cachedir，不寫進 runs/round4_1120/C/'
NAMES = [str(x) for x in Z_['names']]
TK = dict(zip(J.KS, [float(x) for x in Z_['tk']]))
CH = [n for f in a.feats.split(',') for n in FS[f]]
SEL = [NAMES.index(n) for n in CH]
F = len(SEL)
rows = np.arange(600)[:, None]
rng_c = np.random.default_rng(20261120)
D = {}
for key in C.KEYS:
    p, d, k = key
    X = Z_[f'{C.ks(key)}|X'][:, :a.N][:, :, SEL].astype(np.float32)
    top = Z_[f'{C.ks(key)}|top'][:, :a.N].astype(np.int64)
    S = Z_[f'{C.ks(key)}|SS'].astype(np.float64)
    L = S / TK[k]
    b = L[rows, top]
    Lm = L.copy()
    Lm[rows, top] = -np.inf
    m = Lm.max(1, keepdims=True)
    R = m[:, 0] + np.log(np.exp(Lm - m).sum(1))
    hit = top == np.arange(600)[:, None]
    pos = np.where(hit.any(1), hit.argmax(1), -1)
    if a.ctrl == 'perm':
        X = X[rows, np.argsort(rng_c.random((600, a.N)), 1)]
    D[key] = dict(X=X, top=top, S=S, b=b, R=R, pos=pos, bans=np.diag(L).copy(), kidx=np.full(600, J.KS.index(k)))
PST = {}
if a.stdpool:  # 每池只用自己的自我測驗特徵（學習 k 那幾格、三個抽樣、全部列）算平均與標準差，不跨池
    ktr_ = [int(x) for x in a.ktrain.split(',')]
    for p_ in J.POOLS:
        Xa = np.concatenate([D[key]['X'].reshape(-1, F) for key in C.KEYS if key[0] == p_ and key[2] in ktr_])
        PST[p_] = (Xa.mean(0), Xa.std(0) + 1e-6)
        for key in C.KEYS:
            if key[0] == p_:
                D[key]['X'] = ((D[key]['X'] - PST[p_][0]) / PST[p_][1]).astype(np.float32)
SSb = {key: D[key]['S'] for key in C.KEYS}
tkb = J.fit_tk(SSb)
assert all(abs(tkb[k] - (TK_V26H[k] if not TAG else TK[k])) < 0.002 for k in J.KS), tkb
print(f'特徵 {F} 維（{a.feats}）；模型 {a.model}（隱藏 {a.hidden}、dropout {a.drop}、wd {a.wd:g}、lr {a.lr:g}、批 {a.bs}）；前 N={a.N}；損失 {a.mode}；學 k={a.ktrain}、套用 k={a.kapply}；對照 {a.ctrl}；'
      f'基準 T_k ' + '／'.join(f'{tkb[k]:.3f}' for k in J.KS) + f'［{time.time() - T0:.0f} 秒］', flush=True)


class G(torch.nn.Module):
    def __init__(self):
        super().__init__()
        if a.model == 'lin':
            self.f = torch.nn.Linear(F, 1)
        elif a.model == 'link':
            self.f = torch.nn.Linear(F, 4)
        else:
            H = a.hidden
            self.f = torch.nn.Sequential(torch.nn.Linear(F, H), torch.nn.GELU(), torch.nn.Dropout(a.drop),
                                         torch.nn.Linear(H, H), torch.nn.GELU(), torch.nn.Dropout(a.drop), torch.nn.Linear(H, 1))
        last = self.f if a.model in ('lin', 'link') else self.f[-1]
        torch.nn.init.zeros_(last.weight)
        torch.nn.init.zeros_(last.bias)

    def forward(self, x, kidx):
        o = self.f(x)
        if a.model == 'link':
            return o.gather(2, kidx[:, None, None].expand(-1, o.shape[1], 1))[:, :, 0]
        return o[:, :, 0]


ALL = np.ones(600, bool)
VROW = np.zeros(600, bool)
VROW[np.random.default_rng(11).permutation(600)[:200]] = True


def cat(keys, sel=ALL, fake=False):
    out = {n: np.concatenate([D[key][n][sel] for key in keys]) for n in ['X', 'b', 'R', 'pos', 'bans', 'kidx']}
    if fake:
        rl = np.random.default_rng(7)
        out['pos'] = np.concatenate([D[key]['pos'][sel][rl.permutation(int(sel.sum()))] for key in keys])
    return out


def tens(dd, mu, sd):
    return (torch.from_numpy((dd['X'] - mu) / sd), torch.from_numpy(dd['b']), torch.from_numpy(dd['R']),
            torch.from_numpy(dd['pos']), torch.from_numpy(dd['bans']), torch.from_numpy(dd['kidx']))


def nll(g, b, R, pos, bans):
    z = b + g
    lz = torch.logaddexp(torch.logsumexp(z, 1), R)
    tgt = torch.where(pos >= 0, z.gather(1, pos.clamp(min=0)[:, None])[:, 0], bans)
    return lz - tgt


def adj(g, b):
    """--mode cond：前 N 名的總機率質量不變（只在前 N 名內重排；整列 NLL 對前 N 名外的正解沒有梯度，等於條件 softmax）。"""
    if a.mode == 'cond':
        return g - (torch.logsumexp(b + g, 1, keepdim=True) - torch.logsumexp(b, 1, keepdim=True))
    return g


def predict(model, T):
    model.eval()
    with torch.no_grad():
        return model(T[0].float(), T[5]).double()


def run(train, epochs, evals, seed):
    """在 train＝(keys, 列遮罩) 上學 epochs 輪；evals：{名稱: (keys, 列遮罩)}，每輪記 ΔNLL 與 Δq。"""
    torch.manual_seed(seed)
    tr = cat(*train, fake=a.ctrl == 'label')
    if a.stdpool:  # 已在載入時每池分開標準化
        mu, sd = np.zeros(F, np.float32), np.ones(F, np.float32)
    else:
        mu = tr['X'].reshape(-1, F).mean(0)
        sd = tr['X'].reshape(-1, F).std(0) + 1e-6
    Ttr = tens(tr, mu, sd)
    Tev = {nm: tens(cat(*ev), mu, sd) for nm, ev in evals.items()}
    base = {nm: nll(torch.zeros_like(T[1]), *T[1:5]).mean().item() for nm, T in Tev.items()}
    qb = {nm: qmean(None, mu, sd, *ev) for nm, ev in evals.items()}
    model = G()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    n = len(Ttr[1])
    gen = torch.Generator().manual_seed(seed)
    hist = {nm: [] for nm in evals}
    hq = {nm: [] for nm in evals}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, a.bs):
            j = perm[i:i + a.bs]
            g = adj(model(Ttr[0][j].float(), Ttr[5][j]).double(), Ttr[1][j])
            loss = nll(g, Ttr[1][j], Ttr[2][j], Ttr[3][j], Ttr[4][j]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        for nm, T in Tev.items():
            hist[nm].append(nll(adj(predict(model, T), T[1]), *T[1:5]).mean().item() - base[nm])
            hq[nm].append(qmean(model, mu, sd, *evals[nm]) - qb[nm])
    return model, mu, sd, hist, hq


def apply(model, mu, sd, keys):
    out = {}
    for key in keys:
        S = D[key]['S'].copy()
        if model is not None:
            T = tens(cat([key]), mu, sd)
            g = adj(predict(model, T), T[1]).numpy()
            S[rows, D[key]['top']] += TK[key[2]] * g
        out[key] = S
    return out


def gpred(model, mu, sd, keys):
    out = {}
    for key in keys:
        T = tens(cat([key]), mu, sd)
        out[key] = adj(predict(model, T), T[1]).numpy()
    return out


def qmean(model, mu, sd, keys, sel=ALL):
    """不重排自我測驗（每題正解在整列的名次 → qscore），只平均 sel 的列。"""
    return float(np.mean([C.qsc(C.rank_of(S, np.arange(600)))[sel].mean() for S in apply(model, mu, sd, keys).values()]))


KTR = [int(x) for x in a.ktrain.split(',')]
KAP = [int(x) for x in a.kapply.split(',')]
if a.final:  # 正式版：兩池自我測驗一起學（每池各自標準化後合併），輪數照樣用池內驗（兩池各 200 位候選的題）選
    assert a.stdpool and a.model in ('lin', 'link') and a.ctrl == 'none', '正式版要 --stdpool 1、線性模型、不加對照'
    trk = [key for key in C.KEYS if key[2] in KTR]
    Ws, Bs, EP = [], [], []
    for m in range(a.ens):
        sm = a.tseed + m
        _, _, _, h, hq = run((trk, ~VROW), a.epochs, {'池內驗': (trk, VROW)}, sm)
        iv, iq = np.array(h['池內驗']), np.array(hq['池內驗'])
        best = int(iv.argmin() if a.select == 'nll' else iq.argmax()) + 1
        model = run((trk, ALL), best, {}, sm)[0]
        Ws.append(model.f.weight.detach().numpy().astype(np.float64))
        Bs.append(model.f.bias.detach().numpy().astype(np.float64))
        EP.append(best)
        print(f'正式版成員 {m}（種子 {sm}）：兩池學，依池內 {a.select} 選第 {best} 輪（池內 ΔNLL {iv[best - 1]:+.4f}、Δq {iq[best - 1]:+.4f}）［{time.time() - T0:.0f} 秒］', flush=True)
    np.savez(a.final, W=np.array(Ws), b=np.array(Bs), epochs=np.array(EP), names=np.array(CH), N=np.array(a.N),
             ktrain=np.array(KTR), kapply=np.array(KAP), model=np.array(a.model), mode=np.array(a.mode), tk=np.array([TK[k] for k in J.KS]),
             **{f'{n}_{p_}': PST[p_][i].astype(np.float64) for p_ in J.POOLS for i, n in enumerate(['mu', 'sd'])})
    w = np.mean([x[J.KS.index(KAP[0]) if a.model == 'link' else 0] for x in Ws], 0)
    print(f'存到 {a.final}；k={KAP[0]} 線性權重前 10：' + '、'.join(f'{CH[i]} {w[i]:+.3f}' for i in np.argsort(-np.abs(w))[:10]) + f'［{time.time() - T0:.0f} 秒］')
    sys.exit(0)
SSn = {key: SSb[key] for key in C.KEYS}
FX = {p_: [] for p_ in J.POOLS}  # 學習池 → [(權重, 偏差)]
if a.cv:  # C_review 加：池內三折交叉（依候選分折），學習與套用都在同一池，輪數照 C 的做法在學習折內再切 1/3 驗
    FOLD = np.random.default_rng(31).permutation(600) % a.folds
    for p_ in J.POOLS:
        kp = [key for key in C.KEYS if key[0] == p_ and key[2] in KTR]
        tsk = [key for key in C.KEYS if key[0] == p_ and key[2] in KAP]
        gacc = {key: np.zeros((600, a.N)) for key in tsk}
        for f in range(a.folds):
            trm, tem = FOLD != f, FOLD == f
            ivm = trm & (np.random.default_rng(11 + f).random(600) < 1 / 3)
            itm = trm & ~ivm
            eps = []
            for m in range(a.ens):
                sm = a.tseed + m
                _, _, _, h, hq = run((kp, itm), a.epochs, {'池內驗': (kp, ivm)}, sm)
                iv, iq = np.array(h['池內驗']), np.array(hq['池內驗'])
                best = int(iv.argmin() if a.select == 'nll' else iq.argmax()) + 1
                eps.append(best)
                model, mu, sd, _, _ = run((kp, trm), best, {}, sm)
                FX[p_].append((model.f.weight.detach().numpy().astype(np.float64), model.f.bias.detach().numpy().astype(np.float64)))
                for key, g in gpred(model, mu, sd, tsk).items():
                    gacc[key][tem] += g[tem] / a.ens
            print(f'  {p_} 第 {f} 折（學 {int(trm.sum())} 位、套用 {int(tem.sum())} 位）：選到的輪數 {eps}［{time.time() - T0:.0f} 秒］', flush=True)
        for key in tsk:
            S = D[key]['S'].copy()
            S[rows, D[key]['top']] += TK[key[2]] * gacc[key]
            SSn[key] = S
for trp, tsp in ([] if a.cv else [('public', 'private'), ('private', 'public')]):
    trk = [key for key in C.KEYS if key[0] == trp and key[2] in KTR]
    tsk = [key for key in C.KEYS if key[0] == tsp and key[2] in KAP]
    gacc = {key: 0.0 for key in tsk}
    WS = []
    for m in range(a.ens):
        sm = a.tseed + m
        if a.fixep:
            FIX = [int(x) for x in a.fixep.split(',')]
            best = FIX[m % len(FIX)]
            model, mu, sd, h2, hq2 = run((trk, ALL), best, {f'{tsp}': (tsk, ALL)}, sm)
            print(f'  {trp} 學、成員 {m}（種子 {sm}）：固定第 {best} 輪；三個抽樣學 → {tsp}：ΔNLL {h2[tsp][-1]:+.4f}、Δq {hq2[tsp][-1]:+.4f}［{time.time() - T0:.0f} 秒］', flush=True)
            for key, g in gpred(model, mu, sd, tsk).items():
                gacc[key] = gacc[key] + g / a.ens
            if a.model == 'link':
                WS.append(model.f.weight.detach().numpy()[J.KS.index(KAP[0])].copy())
            if a.model in ('lin', 'link'):
                FX[trp].append((model.f.weight.detach().numpy().astype(np.float64), model.f.bias.detach().numpy().astype(np.float64)))
            continue
        _, _, _, h, hq = run((trk, ~VROW), a.epochs, {'池內驗': (trk, VROW), '另一池': (tsk, ALL)}, sm)
        iv, iq = np.array(h['池內驗']), np.array(hq['池內驗'])
        best = int(iv.argmin() if a.select == 'nll' else iq.argmax()) + 1
        if m == 0:
            print(f'{trp} 學（三個抽樣、400 位候選的題）每 5 輪：池內驗（另 200 位候選的題）ΔNLL ' + ' '.join(f'{x:+.4f}' for x in iv[4::5])
                  + '｜Δq ' + ' '.join(f'{x:+.4f}' for x in iq[4::5]) + '｜另一池（只看不選）Δq ' + ' '.join(f'{x:+.4f}' for x in np.array(hq['另一池'])[4::5]), flush=True)
        model, mu, sd, h2, hq2 = run((trk, ALL), best, {f'{tsp}': (tsk, ALL)}, sm)
        print(f'  {trp} 學、成員 {m}（種子 {sm}）：依池內 {a.select} 選第 {best} 輪（池內 ΔNLL {iv[best - 1]:+.4f}、Δq {iq[best - 1]:+.4f}）；'
              f'三個抽樣重學 → {tsp}：ΔNLL {h2[tsp][-1]:+.4f}、Δq {hq2[tsp][-1]:+.4f}［{time.time() - T0:.0f} 秒］', flush=True)
        for key, g in gpred(model, mu, sd, tsk).items():
            gacc[key] = gacc[key] + g / a.ens
        if a.model == 'link':
            WS.append(model.f.weight.detach().numpy()[J.KS.index(KAP[0])].copy())
        if a.model in ('lin', 'link'):
            FX[trp].append((model.f.weight.detach().numpy().astype(np.float64), model.f.bias.detach().numpy().astype(np.float64)))
    if a.showw and WS:
        w = np.mean(WS, 0)
        o = np.argsort(-np.abs(w))[:20]
        print(f'{trp} 學、k={KAP[0]} 的線性權重（標準化特徵單位，{len(WS)} 個成員平均；正＝加分）前 20：' + '、'.join(f'{CH[i]} {w[i]:+.3f}' for i in o), flush=True)
    for key in tsk:
        S = D[key]['S'].copy()
        S[rows, D[key]['top']] += TK[key[2]] * gacc[key]
        SSn[key] = S

if a.finalx:
    assert a.stdpool and a.model in ('lin', 'link') and a.ctrl == 'none', '交叉套用版要 --stdpool 1、線性模型、不加對照'
    np.savez(a.finalx, names=np.array(CH), N=np.array(a.N), ktrain=np.array(KTR), kapply=np.array(KAP), model=np.array(a.model), mode=np.array(a.mode),
             tk=np.array([TK[k] for k in J.KS]), fixep=np.array(a.fixep),
             **{f'{n}_{p_}': np.array([x[i] for x in FX[p_]]) for p_ in J.POOLS for i, n in enumerate(['W', 'b'])},
             **{f'{n}_{p_}': PST[p_][i].astype(np.float64) for p_ in J.POOLS for i, n in enumerate(['mu', 'sd'])})
    print(f'交叉套用版成員存到 {a.finalx}（W_public＝public 學的 {len(FX["public"])} 個成員，套到 private；W_private 反之）', flush=True)
if a.saveown:  # 每池只用本池學的成員（全部折 × 成員），標準化也是本池自己的
    assert a.cv and a.stdpool and a.model in ('lin', 'link') and a.ctrl == 'none', '每池自學版要 --cv 1、--stdpool 1、線性模型、不加對照'
    np.savez(a.saveown, names=np.array(CH), N=np.array(a.N), ktrain=np.array(KTR), kapply=np.array(KAP), model=np.array(a.model), mode=np.array(a.mode),
             tk=np.array([TK[k] for k in J.KS]), folds=np.array(a.folds),
             **{f'{n}_own_{p_}': np.array([x[i] for x in FX[p_]]) for p_ in J.POOLS for i, n in enumerate(['W', 'b'])},
             **{f'{n}_{p_}': PST[p_][i].astype(np.float64) for p_ in J.POOLS for i, n in enumerate(['mu', 'sd'])})
    print(f'每池自學版成員存到 {a.saveown}（W_own_public＝public 自己學的 {len(FX["public"])} 個、W_own_private＝private 自己學的 {len(FX["private"])} 個）', flush=True)
Pb, Pn = C.plain(SSb), C.plain(SSn)
for pp in J.POOLS:
    db = [Pn[key].mean() - Pb[key].mean() for key in C.KEYS if key[0] == pp]
    print(f'{pp}（{"池內交叉" if a.cv else "另一池學"}）不重排自我測驗差 {np.mean(db):+.4f}；k=1／2／3／5 ' + '／'.join(
        f'{np.mean([Pn[key].mean() - Pb[key].mean() for key in C.KEYS if key[0] == pp and key[2] == k]):+.4f}' for k in J.KS)
          + '；第 1 名比例差 ' + f'{np.mean([(Pn[key] == 1).mean() - (Pb[key] == 1).mean() for key in C.KEYS if key[0] == pp]):+.4f}', flush=True)
tkn = J.fit_tk(SSn)
print('新版 T_k ' + '／'.join(f'{tkn[k]:.3f}' for k in J.KS) + f'；SS\' 核對和 {sum(float(SSn[key].sum()) for key in C.KEYS):.6f}', flush=True)
if a.save:
    np.savez(a.save, **{C.ks(key): SSn[key] for key in C.KEYS})


def p1(M, kk, tk):
    Tb = np.array([tk[int(x)] for x in kk], dtype=np.float64)
    member = np.array([np.isin(kk, g) for g in J.GROUPS])
    Lm = M / (Tb * 0.7)[:, None]
    lbm, _, _ = J.bp_groups(Lm, member, 60, 0.5, 1e-3)
    return Lm + 0.5 * lbm[0] + 0.5 * lbm[1]


def base_res(sd, QS):
    f = CACHE + (f'base_p1_{TAG}{sd}.npz' if a.struct == "D'" else f'base_p1_{TAG}{a.struct}_{sd}.npz')  # cline28 改：OUT → CACHE
    if os.path.exists(f):
        with np.load(f) as z:
            return {u: float(z['pu'][i]) for i, u in enumerate(J.UNITS)}, z['q'], z['kk'], z['uu']
    rb = J.evaluate(J.build_sets(SSb, QS), lambda M, kk: p1(M, kk, tkb))
    np.savez(f, pu=np.array([rb[0][u] for u in J.UNITS]), q=rb[1], kk=rb[2], uu=rb[3])
    return rb


if a.sim and a.seeds:
    rows_, XS, CL = [], [], []
    for sd in [int(x) for x in a.seeds.split(',')]:
        QS = J.qsets(sd, 8, a.struct)
        rb = base_res(sd, QS)
        rn = J.evaluate(J.build_sets(SSn, QS), lambda M, kk: p1(M, kk, tkn))
        line, du, t = J.compare(f'重排（種子 {sd}、結構 {a.struct}；' + (f'每池池內 {a.folds} 折交叉）' if a.cv else 'public 格＝private 學、private 格＝public 學）'), rn, rb)
        okA = du.mean() >= 0.001 and (du > 0).sum() >= 5 and t > 2
        print(f'  基準擬真 {rb[1].mean():.4f}｜{line}｜原門檻 {"過" if okA else "未過"}［{time.time() - T0:.0f} 秒］', flush=True)
        rows_.append((du, t, okA, np.array([(rn[1][rn[2] == k] - rb[1][rb[2] == k]).mean() for k in J.KS])))
        XS.append(rn[1] - rb[1])  # 11/21 加：候選叢集標準誤用（叢集＝(池, 正解候選)，跨種子、跨抽樣算同一叢集）
        CL.append(np.concatenate([[J.POOLS.index(u[0]) * 600 + c for c, _ in q] for u, sets in QS.items() for q in sets]))
    du = np.stack([r[0] for r in rows_])
    pk = np.stack([r[3] for r in rows_]).mean(0)
    print(f'合計 {len(rows_)} 個種子：平均 {du.mean():+.5f}（public {du[:, :3].mean():+.5f}、private {du[:, 3:].mean():+.5f}）；'
          f'最低種子 {du.mean(1).min():+.4f}；k=1／2／3／5 平均 ' + '／'.join(f'{x:+.4f}' for x in pk)
          + f'；進步單位 {int((du > 0).sum())}／{du.size}；t ' + '／'.join(f'{r[1]:.2f}' for r in rows_)
          + f'；原門檻過 {sum(r[2] for r in rows_)}／{len(rows_)} 個種子')
    x_, cl_ = np.concatenate(XS), np.concatenate(CL)
    s_, n_ = np.bincount(cl_, weights=x_, minlength=1200), np.bincount(cl_, minlength=1200)
    G_ = int((n_ > 0).sum())
    se_ = np.sqrt(G_ / (G_ - 1) * ((s_ - n_ * x_.mean()) ** 2).sum()) / len(x_)
    print(f'  候選叢集標準誤 {se_:.5f}（{G_} 個叢集＝(池, 正解候選)；逐題平均 {x_.mean():+.5f}，平均／標準誤 {x_.mean() / se_:.2f}）')
    if len(rows_) == 6 and a.struct == "D'":
        okB = du.mean() >= 0.001 and (du.mean(1) > 0).all() and (du > 0).sum() >= 27 and pk[-1] >= -0.001
        print(f'  判法 A（原門檻，六個種子全過）：{"過" if all(r[2] for r in rows_) else "未過"}；判法 B（合計）：{"過" if okB else "未過"}')
print(f'完成［{time.time() - T0:.0f} 秒］')
