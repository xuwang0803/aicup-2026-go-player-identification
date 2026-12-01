# AI CUP 2026 秋季賽 圍棋棋力與風格預測競賽—競賽一：從圍棋棋譜集辨識玩家

隊伍 TEAM_11713 的程式碼。Private Leaderboard 0.9190719（第 5 名，共 136 隊），Public Leaderboard 0.9050496（第 6 名）。

這份程式碼對應 2026-11-24 20:29 的最後一次上傳。上傳檔 `submission_player.csv` 是 116,843 位元組，SHA-256 為

```
fc90313346b67ba223f2316807a7e575a41f38e909446d67846dcda8b681a528
```

照第四節「層級一」的步驟執行，會做出逐位元相同的檔案。

## 一、內容

| 路徑 | 內容 |
|---|---|
| `src/` | 核心程式：棋譜快取、v2 棋盤模型的訓練與向量抽取、PLDA、候選分類頭、舊題與新題的計分 |
| `experiments/` | 各成分的特徵抽取、訓練、計分，以及挑選參數與驗收用的自我測驗程式。最終合成在 `round6/`、`round9/`、`round10_dir/`、`round11/` |
| `runs/` | 幾支放在輸出資料夾、但位在計算路徑上的程式：NG 組的比對程式、自我測驗的細成分組裝與共用函式、第二十一版的建版腳本 |
| `tools/` | KataGo 分析設定檔、建版腳本、顯示卡排程腳本 |
| `hyb/` | HYB 成分的編碼器訓練與計分程式 |
| `repro/` | 重現腳本與雜湊清單 |
| `docs/` | 各階段的指令表、當時的顯示卡排程紀錄、交件版與原始程式的對照表 |
| `requirements.txt` | 套件版本 |

程式碼包不含棋譜、官方測試資料與第三方軟體。模型權重與成員分數檔整理成兩個資料包（第六節），沒有放在公開連結；主辦單位需要驗證時，我們會提供。

本文件與程式裡常見的名詞：

| 名詞 | 意思 |
|---|---|
| 新題、舊題 | 官方的第二份測試包（檔名含 v2）是新題，每池 600 位候選、400 題；第一份測試包是舊題。上傳檔 1,600 列，兩者各 800 列 |
| 登錄盤、題目盤 | 候選名下已知是誰下的棋是登錄盤，每位候選 10 盤；題目裡要辨識的棋是題目盤，每題 1、2、3 或 5 盤 |
| 成員、成員分數檔 | 一個成員是一種打分方法，對每題的 600 位候選各給一個分數，存成 `runs/head/` 底下的一個檔。最終版有 89 個成員 |
| 九組 | 成員依來源分成 E17、sg、短段、KG、PB、AD、JS、LM、NG 九組，各有一個組權重，名單在 `runs/groups_v28_N24.txt`。N24 指 LM 組用 24 個模型的這一版 |
| v2 | 本隊自行訓練的棋盤卷積模型，把每一手轉成 256 維向量。E17、sg、短段三組用它 |
| 選擇殘差 | KataGo 人類落子模型中間層的特徵，取實際落點的值減去依落子機率加權的期望值。KG、PB、LM、NG 各組的輸入 |
| PLDA | 機率式線性鑑別分析，用來比對題目與候選的向量 |
| B、O、Z | 三個基礎成分：B 由開局習慣、v2 向量的 PLDA 分數、讓先與對手資訊組成，O 是開局落點習慣，Z 是 KataGo 引擎算出的段位特徵 |
| T<sub>k</sub> | 把總分換成機率時用的溫度，依題目盤數 k 各有一個 |
| P1 | 跨題互斥：同一池的題目一起推論，限制同一位候選在指定的題組內至多對應一題 |
| 重排模型 | 只處理 1 盤題：在總分前 20 名之內重新分配機率的線性模型 |
| O1、E0、HD | 進 P1 之前加上的三項修正：O1 是情境指紋，E0 校正執黑執白的偏差，HD 加重讓先資訊 |
| HYB | 另一個編碼器加 PLDA 的分數，最後以 0.12 的權重加入 |
| 自我測驗、擬真 | 新題沒有答案。把每位候選自己的 10 盤拆成假題目與假登錄盤，照推得的出題結構抽成模擬考，用來挑選參數與驗收 |

## 二、環境

| 項目 | 內容 |
|---|---|
| 作業系統 | Windows 11 家用版（10.0.26200） |
| 處理器、記憶體 | AMD Ryzen 7 9800X3D（8 核心）、32 GB |
| 顯示卡 | NVIDIA GeForce RTX 5070 Ti 16 GB，驅動程式 616.92 |
| Python | 3.12.10，虛擬環境 |
| PyTorch | 2.11.0＋cu128（CUDA 12.8） |
| 其他套件 | numpy 2.5.4、pandas 3.1.1、scipy 1.18.1、sgfmill 1.1.1 |
| 命令列 | Git for Windows 2.55.0 附的 Git Bash（GNU bash 5.3.15） |
| KataGo | v1.18.1 OpenCL 版引擎，以及人類落子模型 b18c384nbt-humanv0（層級二以上才需要） |

安裝：

```
python -m venv .venv
source .venv/Scripts/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

上面是 Git Bash 的寫法。在 PowerShell 或 cmd 裡，第二行改成 `.venv\Scripts\activate`。

執行慣例：所有指令都在專案根目錄執行，Python 一律用 `python -I -X utf8`。程式裡的路徑都相對於專案根目錄。

## 三、重現的三個層級

| 層級 | 起點 | 需要的東西 | 時間 | 結果 |
|---|---|---|---|---|
| 一 | 存好的成員分數檔 | 只用 CPU；層級一資料包（456 MB）、官方新題測試包 | 約 2 分半 | 上傳檔逐位元相同，已在另一個空資料夾驗證 |
| 二 | 存好的模型權重 | 顯示卡；模型權重包（2.8 GB）、官方資料、KataGo | 顯示卡約 23 小時 | 要重訓的部分有小幅數值差異；抽查的推論步驟逐位元相同 |
| 三 | 官方訓練集，從頭訓練 | 顯示卡；官方資料、KataGo | 顯示卡約 96 小時 | 不會逐位元相同 |

層級二、三的每一步指令、輸入、輸出與亂數種子列在 `docs/流程與指令.md`。兩個層級的時間只計當時留有時間紀錄的步驟，明細在該文件第五節。

顯示卡上的訓練不是決定性的運算，KataGo 引擎也會隨機旋轉棋盤，所以層級三做不出逐位元相同的分數檔。層級二裡要重訓的部分（v2 模型與 KG 組的候選分類頭、AD 組的轉換層）同樣只會數值接近。層級一把這些步驟的輸出當成已存好的檔案，其後的每一步都是決定性的。

## 四、層級一：從成員分數檔重做最終上傳檔

### 準備

1. 在 Windows 的 Git Bash 裡，建好第二節的 Python 環境，讓 `python` 指向它。層級一用到的程式開頭會呼叫 Windows 的系統函式調低優先順序，所以要在 Windows 執行（第七節第 4 點）。
2. 把層級一資料包解到專案根目錄（取得方式見第六節）。解開後會多出 `runs/`、`submissions/` 底下的 116 個檔。
3. 把官方新題測試包 `aicup2026_player_identification_v2_tests_20261108_fix_readme.zip`（SHA-256 `11054312b9f24a175dbe2e6eebc86b56ba1442299e74bec38a3c14c15e593a58`）解到 `data/tests_1111/`。壓縮檔最上層就是 `tests/` 資料夾，解開後 `data/tests_1111/tests/` 底下是 10 個檔。

### 執行

```
bash repro/level1.sh
```

| 步驟 | 程式 | 做什麼 | 主要輸出 |
|---|---|---|---|
| 0 | `sha256sum` | 核對資料包的 116 個檔 | |
| 1 | `src/predict2.py` | 把新題的 14,200 盤棋轉成快取 | `data/cache/tests_1111/` |
| 2 | `experiments/variant_real.py` | 九組成員加權成總分，做跨題互斥 P1 | `submissions/sub_1121_v28N24.csv` |
| 3 | `experiments/round6/cline28_ltr_cv.py` | 重學重排模型，並和資料包裡的權重逐鍵比對 | `repro_out/ltr_own10_N24.npz` |
| 4 | `experiments/round11/hd_real.sh` | 基準路與重排路各自加 O1、扣 E0、加 HD、做 P1，再各半混合 | `runs/round11_1124/hd/real/b05/sub_b05_mix.csv` |
| 5 | `experiments/round11/hyb_real.py` | 加上 HYB 成分，每題取前五名 | `runs/round11_1124/hyb/real/sub_hyb012.csv` |

第 3 步約占 2 分鐘。只想重做上傳檔時可以跳過：`RELEARN=0 bash repro/level1.sh`。第 4 步用的是資料包裡存好的重排模型權重，跳不跳過第 3 步，上傳檔都一樣。

### 怎麼確認成功

腳本最後會核對三份輸出的 SHA-256，三行都是 OK 就是成功：

```
submissions/sub_1121_v28N24.csv: OK
runs/round11_1124/hd/real/b05/sub_b05_mix.csv: OK
runs/round11_1124/hyb/real/sub_hyb012.csv: OK
```

第三個檔就是最終上傳檔。第 3 步另外會印出「16 個鍵，內容逐位元相同的 16 個、不同的 0 個」，表示重學出來的重排模型和當時的相同。第 5 步印的「和參考檔逐位元相同：False」是正常的，它比的是前一版上傳檔，最終檔本來就和前一版不同。

我們在 2026-11-29 把程式碼包、資料包與官方測試包放進一個空資料夾，從頭執行。兩次實測是 2 分 24 秒與 2 分 33 秒，三份輸出全部相符。

### 舊題的 800 列

最終檔的前 800 列是舊題，來自資料包的 `runs/reg_final5.csv`。它的計分程式是 `src/predict.py`，輸入是五個 v2 模型對舊題的向量檔，屬於層級二。我們在 2026-11-29 用存好的向量檔重跑一次，輸出和 `runs/reg_final5.csv` 逐位元相同。

## 五、層級二與層級三

每一步的指令、輸入、輸出、亂數種子與當時的執行時間列在 `docs/流程與指令.md`。整條流程分十段：資料前處理（4.1）、v2 棋盤模型訓練（4.2）、向量抽取與候選分類頭（4.3）、KataGo 段位特徵與第二十一版成分檔（4.4）、KataGo 線的 KG、PB、AD 與 JS 組（4.5）、LM、NG 與 O1（4.6）、HYB（4.7）、舊題（4.8）、自我測驗支線與重排模型的特徵檔（4.9）、最終合成（4.10）。最終合成就是層級一的五步。

層級三從官方訓練集開始，依序做 4.1 到 4.10。有時間紀錄的顯示卡時間合計約 95.7 小時，其中 v2 模型訓練約 46 小時、KataGo 特徵與訓練集特徵抽取約 36 小時、LM 與 HYB 訓練約 9 小時、v2 向量與其他步驟約 5 小時。顯示卡訓練與 KataGo 引擎都不是決定性的運算，做出來的成員分數只會數值接近。

層級二從模型權重包開始。先做 4.1 的資料前處理，再依 `docs/流程與指令.md` 第 1.3 節的對照表，從每個權重對應的下一步往下做：16 個 v2 模型從 4.3 的向量抽取與分類頭做起；KataGo 引擎的段位特徵（4.4）用權重包裡存好的六個檔，不重跑；KataGo 中間層的特徵抽取照 4.5、4.6 重跑；LM 組先從權重算新題的盤向量，再做 8 方向平均與 PLDA；HYB 從 8 方向平均做起；NG 組用權重包裡的統計量；舊題用權重包裡的白化矩陣，從 4.8 的向量抽取做起。AD 組的轉換層沒有單獨套用的程式，要照 4.5 重訓，顯示卡約 1 小時。

2026-11-29 用交件版在空資料夾重跑過的範圍有三塊。第一塊是層級一全程。第二塊是 4.9、4.10 節只用 CPU 的整條鏈：從自我測驗檔做重排模型的特徵檔、重學重排模型、重做三個歷史版本與 HYB 成分，一路做到最終檔，每個輸出都和當時的檔逐位元相同。第三塊是層級二的抽查：LM 組取一個模型、NG 組取全部兩個成員，沿用當時抽好的 KataGo 殘差特徵，從權重包的檔算到正式分數檔，數值都和當時逐位元相同。其餘顯示卡步驟的指令取自當時的腳本與排程紀錄，沒有逐一重跑。

自我測驗支線（4.9）只用來做重排模型的特徵檔，其中有三個自我測驗分類頭檔沒有留下完整指令。層級二、三建議直接用層級一資料包裡的 `feat_N24.npz`，從重學重排模型（FIN-06）接下去。

KataGo 引擎每次分析都會隨機旋轉棋盤，段位特徵重算後每池約有 30 到 45 題的第一名會改變，所以 B、O、Z 三個基礎成分請用層級一資料包裡的 `runs/comp_real_v21.npz`。`docs/流程與指令.md` 裡標「還原」的指令，是原始命令列沒有留在任何腳本、由輸出檔內存的參數或 log 推回的，該文件的第六節列出每一項的依據與是否已重算核對。

## 六、資料包

層級一資料包共 116 個檔、456,364,951 位元組，內容是分數檔、權重與設定，沒有棋譜。每個檔的 SHA-256 列在 `repro/level1_data.sha256`。

| 路徑 | 檔數 | 大小 | 內容 |
|---|---|---|---|
| `runs/head/` | 105 | 211.6 MB | 成員分數檔。最終版用 89 個；另外 16 個是第二十一版的成員，第 2 步重現第二十一版時會讀 |
| `runs/comp_real_v21.npz` | 1 | 53.9 MB | 基礎成分 B、O、Z |
| `runs/groups_v28_N24.txt` | 1 | 1 KB | 九組的成員名單與權重 |
| `runs/reg_final5.csv` | 1 | 56 KB | 舊題 800 題的答案列 |
| `runs/level/v2_lv_s33.npz` | 1 | 2.0 MB | 等級模型對每盤棋的輸出，重排模型的特徵之一 |
| `runs/round6_1121/cline28/N24/feat_N24.npz` | 1 | 182.3 MB | 重排模型的訓練特徵，由候選池的自我測驗產生 |
| `runs/round6_1121/cline28/N24/ltr_own10_N24.npz` | 1 | 0.2 MB | 重排模型的權重 |
| `runs/round9_1122/meta_fp/formal_mfpO1.npz` | 1 | 2.0 MB | O1 情境指紋的分數 |
| `runs/round11_1124/K/real/C_HYB.npz` | 1 | 3.9 MB | HYB 成分的分數 |
| `runs/round10_1123/dir/M/real/b2/sub_b2_mix.csv` | 1 | 117 KB | 前一版上傳檔，第 4 步用來列印兩版的差異 |
| `submissions/` | 2 | 234 KB | 第二十一版與第二十六版 h 的上傳檔，程式內的一致性檢查會讀 |

模型權重包共 163 個檔、2,774,306,080 位元組，是層級二的起點。除了模型權重，也放了只在訓練當下產生、往下重算時一定要有的向量檔。每個檔的 SHA-256 列在包內的 `SHA256SUMS.txt`。

| 路徑 | 檔數 | 大小 | 內容 |
|---|---|---|---|
| `runs/v2_*/final.pth` | 16 | 211.0 MB | v2 棋盤模型：認人模型 14 個、等級模型 1 個（`v2_lv_s33`）、舊題專用模型 1 個（`v2_long`）。同資料夾附訓練參數 `args.json` 與訓練過程 `history.csv` |
| `runs/v2_lv_s33/level_head.pth` | 1 | 12 KB | 等級模型的線性分類頭 |
| `runs/lm/lm41～46_model.pt`、`runs/round5_1121/synth/lm/lmR6～R23_model.pt` | 24 | 183.7 MB | LM 組的 24 個注意力認人模型，各附訓練 log |
| 同上兩個資料夾的 `<模型>_train.npz` | 24 | 1,724.0 MB | 各模型對保留玩家棋局算出的盤向量，訓練結束時存下，LM 組做 PLDA 要用 |
| `runs/lm/lm31～36_model.pt` 與 `_train.npz` | 12 | 369.6 MB | 較早訓練的 6 個注意力模型與保留玩家向量，各附訓練 log。最終成員不用，但流程腳本與自我測驗支線把它們和 lm41～46 一起處理 |
| `runs/win/kgAd_adapter.pt` | 1 | 6.0 MB | AD 組的轉換層 |
| `hyb/hybrid_style_24102_expanded/hybrid_24000.pt` | 1 | 8.0 MB | HYB 編碼器，附 `settings.json` 與 `history.json` |
| 同資料夾的 `hybrid_all_embeddings.npz`、`hybrid_heldout.npz` | 2 | 85.9 MB | HYB 訓練結束時匯出的新題向量（原方向）與保留玩家向量，做 8 方向平均要用 |
| `runs/round11_1124/K/codex_inputs/hybrid_style_24102_expanded_t8/` | 5 | 167.4 MB | 計算 HYB 成分時讀的 8 方向平均向量、擬真矩陣與核對用的 `ceiling_audit.json` |
| `runs/kg/feats_*.npz` | 6 | 15.6 MB | KataGo 引擎算出的段位特徵（候選與題目、本人與對手） |
| `runs/v2_*/sw_heldout.npz` | 5 | 2.6 MB | 舊題計分用的白化矩陣 |
| `runs/levers_night_1117/local/ubm_trunkfinal.npz` | 1 | 0.6 MB | NG 組的標準化與主成分 |
| `data/split/habits2_weights.json` | 1 | 101 B | 開局習慣各線索的權重 |

重排模型的權重在層級一資料包裡。KataGo 人類落子模型是第三方模型，請依第八節自行下載。

這兩個資料包沒有放在公開連結。主辦單位需要驗證時請與隊伍聯絡，我們會提供檔案；收到後可以用包內的 `SHA256SUMS.txt` 核對每一個檔。

## 七、交件版和比賽當時程式的差異

比賽當時的程式把專案路徑寫死成本機的絕對路徑。交件版由一支建包工具從原始檔複製而成，原始檔沒有更動。差異只有下面幾類，逐檔的對照（原始檔與交件版各自的 SHA-256、改寫處數）在 `docs/build_report.tsv`。

1. 路徑。絕對路徑一律改成相對於專案根目錄的路徑，Python 執行檔的路徑改成 `python`。這是機械式的字串替換，不影響計算。
2. 十五處非路徑的修改，全文列在 `docs/build_patches.txt`：
   - `experiments/round6/cline28_ltr_cv.py`：特徵檔參數原本只接受絕對路徑，改成也接受存在的相對路徑。
   - LM 成員清單的讀法，五支程式各一處：`experiments/round6/cline28_ltr_data.py`、`experiments/round5/synth_eval_lmset.py`、`experiments/round9/meta_fp_cline28.py`、`experiments/round10_dir/S/s_o1_delta.py`、`hyb/run_competition_trial.py`。原本只把 `C:` 開頭的路徑當成完整路徑，其餘一律在前面接 `runs/`；交件版的腳本寫進清單的是 `runs/` 開頭的相對路徑，所以多認這一種寫法。`cline28_ltr_data.py` 的檔頭說明配合改了一句。
   - `experiments/round11/K/k_real_comp.py`：原本依序重算三個成分，其中兩個最後沒有採用，交件版只留最終檔用到的 HYB。
   - `runs/levers_night_1117/local/run_nt8_all.sh` 三處：原本先切到自己的資料夾再呼叫同資料夾的程式，改成和其他腳本一樣在專案根目錄執行。
   - `src/network.py` 的檔頭說明：原本寫取自官方範例而且沒有修改，實際是節錄，改成符合事實的說明。程式沒有更動。
   - `experiments/selftest_v17v18/stage_resid.sh`、`stage_round4.sh` 與 `tools/queue/stage_adapter.sh`：比較用的小程式原本放在工作階段的暫存資料夾，改指向程式碼包內內容相同的副本。
3. 檔案位置。`tools/queue/` 的排程腳本與各版評估腳本原本在工作階段的暫存資料夾；`hyb/` 的五支程式原本在專案外的另一個資料夾；`docs/gpu_queue.log` 原本是 `runs/gpu_queue.log`。
4. 沒有改動的地方。有 18 支程式在開頭呼叫 Windows 的 `SetPriorityClass`，把自己的優先順序調低，這段照原樣保留，所以這些程式只能在 Windows 執行。其中包括層級一第 3、4 步用到的 `experiments/round6/cline28_ltr_cv.py` 與 `experiments/round11/ltr_real_dump_hd.py`。程式裡的註解也保留比賽期間的原樣（見第八節最後一段）。

## 八、第三方程式與外部資源

| 資源 | 用在哪 | 取得方式與放置位置 |
|---|---|---|
| 官方 baseline 的 `network.py` | `src/network.py` 是官方範例程式的節錄：保留殘差塊與玩家向量網路兩個類別，刪去沒有用到的一個類別。v2 棋盤模型沿用其中的殘差塊，殘差塊的程式沒有更動 | 已在程式碼包內 |
| KataGo v1.18.1 引擎（OpenCL 版） | 段位特徵 Z | 從 KataGo 的 GitHub 發布頁下載 `katago-v1.18.1-opencl-windows-x64.zip`，解到 `tools/katago/opencl/` |
| KataGo 人類落子模型 b18c384nbt-humanv0（引擎格式） | 同上 | 隨 KataGo v1.15.0 發布的 `b18c384nbt-humanv0.bin.gz`，放到 `tools/katago/models/` |
| 同一個模型的 PyTorch 權重 | KG、PB、AD、LM、NG 各組與 O1、HYB 的輸入特徵 | `https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.ckpt`，放到 `external/katago_humanv0_ckpt/` |
| KataGo v1.18.1 原始碼 | 以 import 方式使用其中的 Python 模組，沒有複製進本程式碼包 | 原始碼壓縮檔解到 `external/katago_src_v1.18.1/KataGo-1.18.1/` |

KataGo 的程式碼與上述模型都採 MIT 式授權。四個下載檔的 SHA-256：

```
1710db1903ab921aa6837a9599c8474f8a59f057650217c5d9bc125ee393a9ff  katago-v1.18.1-opencl-windows-x64.zip
637746e44f0efe00ad1245a50aa9bbf0716efe364c43965ead97bd6835d84ab5  b18c384nbt-humanv0.bin.gz
84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27  b18c384nbt-humanv0.ckpt
da0547d274f7cb5a263f8a50898a5fba6e0ec4cf07a839d45dbfebb70e382a8d  KataGo-1.18.1.zip
```

沒有使用官方資料以外的棋譜。

`hyb/` 的五支程式是比賽期間用 OpenAI Codex 協作撰寫的，其餘程式用 Claude Code 協作撰寫與執行。`experiments/round11/K/k_real_comp.py` 依 `hyb/` 的寫法，在專案內重算真實題的 HYB 分數 C_HYB。HYB 編碼器的權重在 2026-11-23 訓練完成，`hyb/` 的五支程式在訓練完成後又修改過，交件版是修改後的版本；現行版能以嚴格模式載入當時的權重，網路結構相同。

程式裡的註解保留比賽期間的原樣。註解中的「主對話」指操作 Claude Code 的主要工作階段；「實驗紀錄」「作業流程」是本隊內部的工作日誌，沒有隨程式碼包公開；提到其他檔名而包內找不到的，是沿革說明，不在執行路徑上。

## 九、已知的限制

- 只在第二節的環境驗證過，其他作業系統沒有測試。
- 層級三與層級二裡要重訓的部分，數值不會和當時逐位元相同，原因見第三節。KataGo 引擎的段位特徵重算後，每池約有 30 到 45 題的第一名會改變，所以這一項請用存好的檔：權重包的 `runs/kg/feats_*.npz`，或層級一資料包的 `runs/comp_real_v21.npz`。
- 大型中間檔（訓練快取約 20 GB、訓練集特徵合計約 133 GB）不在資料包裡，只附產生它們的指令。
