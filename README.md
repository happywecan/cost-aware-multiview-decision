# 多視角協同感知下之成本感知決策與環境回饋修正

*Cost-Aware Decision-Making and Environment Feedback-Based Correction in Multi-View Collaborative Perception*

> 這是個人研究計畫的前期實作。目前所有結果都來自**模擬或公開資料**，屬於探索階段，不是研究結論。

## 研究問題

倉儲巡檢車無法確認目標狀態時，應該**自己移動換位、向特定固定攝影機求助，還是直接依現有資訊判斷**？在有時間上限的任務中，「多視角核對 + 短期記憶 + 成本感知決策」能不能比固定規則更快、更準？

## 方法概要

| 策略 | 說明 |
|---|---|
| `solo` | 不移動、不求助，只用起點的觀測 |
| `move_only` | 走最短路徑到看得到目標的位置 |
| `ask_all` | 一開始向所有攝影機求助，不夠再移動 |
| `ask_one` | 只向地圖上看得到目標的一台攝影機求助 |
| `cost_aware` | 本研究：每一步比較判斷 / 移動 / 求助第 k 台的預期收益減去時間與通訊成本 |

指標：任務成功率、端到端完成時間、移動距離、求助次數。

## 目前進度

| 實驗 | 內容 | 狀態 |
|---|---|---|
| exp001 | 合成資料上的基準策略比較，建立指標與實驗流程 | ✅ 完成 |
| exp002 | 修正同視角獨立假設（8 方位視角偏誤與視角去重複） | ✅ 完成 |
| exp003 | 觀測去重（節點 ID + 時間戳）、TTL 短期記憶與動態遮擋 | ✅ 完成 |
| exp004 | 攝影機數量擴展（1／2／4 台）與記憶／去重模組消融比較 | ✅ 完成 |
| exp005 | 真實多視角資料集驗證 | ⏳ 僅草案，資料未下載 |
| exp006 | 相關性感知信心融合（Kish 有效樣本數） | ✅ 完成（誤判下降；求助未增加） |

**exp001：格子地圖倉儲巡檢的五種策略比較**（`src/sim.py`，500 個場景，各策略使用相同地圖與目標）

| 策略 | 成功率 | 平均完成時間 | 平均移動距離 | 平均求助次數 |
|---|---|---|---|---|
| solo | 0.610 | 1.0 步 | 0.0 | 0.00 |
| move_only | 0.978 | 11.3 步 | 5.1 | 0.00 |
| ask_all | 0.960 | 20.5 步 | 5.0 | 5.80 |
| ask_one | 0.966 | 10.9 步 | 5.0 | 0.79 |
| cost_aware | 0.968 | 10.8 步 | 5.0 | 0.70 |

完整結果：[`results/exp001/summary.md`](results/exp001/summary.md)

**初步觀察**：向所有攝影機求助的通訊等待讓完成時間幾乎加倍；成本感知決策和「只問一台」差不多，**沒有明顯勝過單純移動**。

**限制與原因推測**：模擬把「站在同一個位置重複看」當成互相獨立的觀測，所以只要走到可視位置、多看幾次，信心就會很快上升，求助攝影機的價值被低估了。真實情況下，同一視角的誤判（例如遮擋、反光）往往是相關的，換視角才有新資訊。exp002 會修正這個假設。

## 怎麼執行

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/sim.py --quick      # 快速確認可以跑
python src/sim.py              # 完整實驗，輸出到 results/exp001/
python src/exp002.py --quick   # exp002 快速驗證
python src/exp002.py           # exp002 完整實驗，輸出到 results/exp002/
python src/exp003.py --quick   # exp003 快速驗證
python src/exp003.py           # exp003 完整實驗，輸出到 results/exp003/
python src/exp004.py --quick   # exp004 快速驗證
python src/exp004.py           # exp004 完整實驗，輸出到 results/exp004/
```

## 目錄結構

```
src/            模擬與實驗程式
experiments/    每個實驗的日誌（目的、設定、結果、解讀、限制）
results/        實驗輸出（CSV 與摘要表）
docs/           文獻筆記、資料來源、待決問題
```

## 參考文獻

詳細書目與摘要整理見 [`docs/literature.md`](docs/literature.md)。

1. Liu, Y.-C., et al. (2020). When2com: Multi-agent perception via communication graph grouping. *CVPR*, 4106–4115.
2. Hu, Y., et al. (2022). Where2comm: Communication-efficient collaborative perception via spatial confidence maps. *NeurIPS 35*.
3. Chen, Y., & Kurniawati, H. (2023). POMDP planning for object search in partially unknown environment. *NeurIPS 36*.
4. Liu, Z., Bahety, A., & Song, S. (2023). REFLECT: Summarizing robot experiences for failure explanation and correction. *CoRL* (*PMLR* 229).
5. Wu, D., et al. (2025). Generative multi-agent collaboration in embodied AI: A systematic review. *IJCAI*, 10723–10732.
6. Chen, K., et al. (2025). FogROS2-PLR: Probabilistic latency-reliability for cloud robotics. *ICRA* (`arXiv:2410.05562`).
