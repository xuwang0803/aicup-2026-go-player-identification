"""比對兩個 .npz 的內容是否逐位元相同（鍵、型別、形狀、每個元素）。
np.savez 會把寫檔時間存進壓縮檔，所以同樣的內容重存一次，檔案雜湊也會不同；要比內容才準。
用法：python -I -X utf8 repro/compare_npz.py <甲.npz> <乙.npz>"""
import sys

import numpy as np

a, b = np.load(sys.argv[1], allow_pickle=False), np.load(sys.argv[2], allow_pickle=False)
ka, kb = sorted(a.files), sorted(b.files)
if ka != kb:
    print('鍵不同：只在甲', sorted(set(ka) - set(kb))[:10], '只在乙', sorted(set(kb) - set(ka))[:10])
    sys.exit(1)
bad = []
for k in ka:
    x, y = a[k], b[k]
    if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
        d = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if x.shape == y.shape and x.dtype.kind in 'fiu' else float('nan')
        bad.append((k, str(x.dtype), str(y.dtype), x.shape, y.shape, d))
print(f'{len(ka)} 個鍵，內容逐位元相同的 {len(ka) - len(bad)} 個、不同的 {len(bad)} 個')
for r in bad[:20]:
    print('  不同：', r)
sys.exit(1 if bad else 0)
