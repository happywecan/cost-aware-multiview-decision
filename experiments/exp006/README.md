# exp006：Kish 有效樣本數相關性感知融合與決策（實驗 A）

- **日期**：2026-12-13
- **執行者**：AGY（程式與實驗設計）／Claude（執行、檢查與解讀）
- **對應研究問題**：
  在連續角度相關誤差場、動態遮擋與無線封包重複環境下，以「成對視角－時間核折減＋Kish 有效樣本數」取代 `exp002`／`exp003` 的離散 8 方位硬去重，並於 `cost_aware` 決策端扣除候選視角與既有觀測的最大相關度 $\rho_{\max}$，能否在維持任務成功率與時間內達標率的前提下，顯著降低 ECE、Brier score 與高信心誤判率，並提升求助正交攝影機的決策價值？

## 目的與假設
依 [`docs/survey/multiview-fusion.md`](../../docs/survey/multiview-fusion.md) 之「實驗 A」設計，將離散 8 方位切分升級為連續視角－時間核相關性感知融合，避免「跨扇區邊界一步即視為 100% 獨立」與「同方位不同距離／攝影機重疊視角」造成的過度自信。

**執行前預期**：
1. **預期 1（校準與過度自信改善）**：在連續角度相關環境下，`exp003_hard_sector` 因相鄰扇區邊界視角與鄰近攝影機仍具部分相關，會出現明顯高信心誤判；`kish_cost_aware` 等 Kish 系列方法預期能將 ECE 與高信心誤判率降至明顯低於 `naive` 與 `exp003_hard_sector`，並改善 Brier score。
2. **預期 2（多視角與求助價值上升）**：在高相關設定（$\gamma_{\text{shared}} = 0.8$）下，`kish_cost_aware` 會比 `move_only` 更積極求助於大夾角的遠距攝影機，使平均完成時間短於同環境之 `move_only` 且維持相近或更高的成功率。

**失敗判定**（符合任一即判定該設計未達預期，結果出來後照實記錄負面結果並分析）：
1. **校準失敗**：在獨立測試集（`seed = 0..499`）上，`kish_cost_aware` 的 ECE 未低於 `exp003_hard_sector`（或差距 `< 0.005`），或高信心誤判率未下降。
2. **過度保守／逾時失敗**：在 `T_LIMIT = 40` 下，因折減過重導致 `decided_confident` 降至 `< 0.85`，或完成時間比同環境之 `move_only` 增加超過 `30%` 卻未換得成功率提升。
3. **決策增益無效**：`kish_cost_aware` 相對於 `kish_passive` 在成功率、完成時間與移動距離上無一改善（即決策端納入 $1 - \rho_{\max}$ 未產生正向選點價值）。

## 設定
- **資料**：程式內合成（`src/exp006.py`），延續 `exp003` 之 `20x12` 地圖與動態臨時障礙物排程，並以 3 階圓周傅立葉平滑潛在偏誤場 $b(\psi)$ 搭配各節點平穩 AR(1) 時間漂移獨立噪聲 $\epsilon_{\text{node}}(t)$（`NODE_DRIFT_TAU = 15.0`）生成觀測誤差，避免與融合端單一高斯核同構造成評估洩漏。
- **資料切分（嚴禁在測試資料上調參）**：
  - 調參集：`seed = 1000..1199`（200 個場景，僅由 `--tune` 使用，搜尋 `sigma_psi` 與 `sigma_t`）。
  - 獨立測試集：`seed = 0..499`（500 個場景；`--quick` 為 `seed = 0..49`），於參數鎖定後一次性執行。
- **參數**：
  - 環境與任務：`R = 7`、`CONF = 0.95`、`T_LIMIT = 40`、`ASK_TIME = 2`、`ALPHA = 0.01`、`GAMMA = 0.005`、`MEM_TTL = 10`、`CAM_REFRESH = 3`、`P_DUP = 0.35`、`P_DYN_EP = 0.85`、`gamma_shared in {0.5, 0.8}`
  - Kish 核與決策預設參數：`sigma_psi = pi / 4`（`45.0` 度）、`sigma_t = 12.0` 步、`RHO_REDUNDANT = 0.95`（執行前可先以 `--tune` 在調參集選定後透過 `--sigma-psi` / `--sigma-t` 鎖定）。
- **比較策略**：
  - `move_only_exp003`、`move_only_kish`（不求助攝影機之移動基線）
  - `naive`（保留封包去重，融合端不折減直接累加）
  - `exp003_hard_sector`（原 8 方位硬去重＋原 `cost_aware` 選點）
  - `kish_passive`（融合端採 Kish 批次折減，選點沿用 `exp003` 規則）
  - `kish_cost_aware`（融合端採 Kish 批次折減 `M_Kish / M`，決策端以 `(1 - rho_max)` 評分）
  - `kish_cost_aware_inc`（增量式對照變體，乘上邊際增量 `Delta M_Kish`）
  - `kish_local_cost_aware`（局部列和反比權重 `1 / sum_k rho_jk` 對照變體）
- **評估指標**：`success`、平均完成時間、`dist`、`msgs`、`decided_confident`、10-bin `ECE`、`Brier Score`、高信心誤判率（`conf >= 0.95` 且 `guess != state`）、`dead_end_hits`。
- **執行指令**：
```bash
python src/exp006.py --tune --quick   # 於調參集快速確認參數搜尋流程
python src/exp006.py --tune           # 於調參集 (seed=1000..1199) 選定 (sigma_psi, sigma_t)
python src/exp006.py --quick          # 測試集前 50 場景快速驗證
python src/exp006.py                  # 完整測試集 (seed=0..499)，輸出至 results/exp006/summary.md (utf-8)
```

## 結果
完整表格：[`results/exp006/summary.md`](../../results/exp006/summary.md)。參數在調參集（seed 1000–1199）選定 `sigma_psi` = 30°、`sigma_t` = 6 步，再跑測試集。

| gamma_shared | 策略 | 成功率 | 完成時間 | 求助次數 | ECE | 高信心誤判率 |
|---|---|---|---|---|---|---|
| 0.5 | exp003_hard_sector | 0.932 | 12.1 | 0.80 | 0.0418 | 0.062 |
| 0.5 | kish_cost_aware | 0.976 | 13.6 | 0.25 | 0.0128 | 0.022 |
| 0.8 | exp003_hard_sector | 0.954 | 12.1 | 0.81 | 0.0221 | 0.040 |
| 0.8 | kish_cost_aware | 0.988 | 13.6 | 0.24 | 0.0208 | 0.012 |

## 解讀
- **校準（預期 1）部分成立**：高信心誤判率在兩種設定都明顯下降。ECE 在 0.5 時明顯改善；在 0.8 時只差 0.0013，低於事先訂的 0.005，依失敗判定第 1 條，這個設定下校準**未達標**。
- **求助價值（預期 2）不成立**：`kish_cost_aware` 的求助次數從約 0.8 次降到約 0.25 次，完成時間只比 `move_only_kish` 短約 0.3–0.4 步。它並沒有更積極向攝影機求助。
- 失敗判定第 2、3 條未觸發：成功率提高，代價是比 `exp003_hard_sector` 多約 1.5 步。
- 局部權重變體 `kish_local_cost_aware` 時間與 ECE 較好，但它是對照變體，需在新的測試種子上確認，不能事後挑它當主方法。

## 限制
1. 觀測仍為基於距離準確率與傅立葉角度場之合成模擬，尚未接入真實攝影機影像偵測器。
2. 角度相關模型假設偏誤僅隨方位角 $\psi$ 與時間步緩慢變化，尚未建模「遠離目標的兩個對角視角受同一全域反光同時誤判」之非幾何共因誤差。
3. 本實驗固定為「實驗 A（Kish 有效樣本數）」；與「實驗 B（Split-CI 群組／獨立分量分解）」之直接配對比較留待後續實驗補齊。

## 下一步
用新的測試種子確認 `kish_local_cost_aware`；並在較緊的時間上限下檢查求助是否有價值。

