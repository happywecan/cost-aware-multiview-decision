# 多視角／多次相關觀測之防過度自信信心融合文獻調查與實驗設計

> 本文件由 AI 代理搜尋整理，數字與內容尚未逐篇核對；引用前請打開原文確認。

> **調查範圍與誠實揭露**：本文件依據公開論文書目、預印本摘要與公開搜尋紀錄整理，**未取得所有文獻完整 PDF 全文**；凡摘要與公開頁面未明確載明之數據或細節，均標註「**未確認**」，不作推估或補齊。本文件為公開專案調查紀錄，不含任何個人、學校或機構內部資訊。

---

## 問題背景（對應本專案脈絡）

在標準貝氏更新中，若直接假設每次觀測彼此條件獨立，二元狀態（`0/1`）的對數勝算（log-odds）會以加法累積：

$$\text{logodds}_M = \sum_{j=1}^M \ln\frac{a_j}{1 - a_j} \cdot (2z_j - 1)$$

當同一視角重複觀測、相鄰角度視野重疊，或多個節點共享相同遮擋／反光／先驗模型偏誤時，誤差具有正相關性。直接相加會產生「資訊重複計數（double-counting / data incest）」，使系統在錯誤判斷上迅速突破信心門檻（`CONF = 0.95`）。

本專案在 `exp002`（[`src/exp002.py`](../../src/exp002.py)）已證實：若未修正相關性（`move_only_naive`、`cost_aware_naive`），在 `500` 個場景下雖然 `decided_confident` 達 `1.000`，成功率卻從 `0.974`／`0.968` 暴跌至 `0.766`／`0.768`（見 [`results/exp002/summary.md`](../../results/exp002/summary.md)）。然而目前 `exp002` 與 `exp003`（[`src/exp003.py`](../../src/exp003.py)）僅以「離散 8 方位視角區段（`N_SECTORS = 8`）＋二元硬去重」處理相關性，亦即**同區段完全折減為 0、跨區段或不同攝影機一律視為 100% 獨立**。這無法處理「跨扇區邊界移動一格即變相鄰角度」或「攝影機與巡檢車處於相近視線方位」時的部分相關問題。

以下整理 7 個公開文獻中實際採用的「相關性感知信心融合／防過度自信」做法，最後排出最適合本專案的前 2 名並給出可直接實作的實驗設計。

---

## 一、7 個實際查到的相關性感知信心融合做法

### 總覽比較表

| # | 方法名稱 | 核心機制 | 主要出處 | 計算量／訓練需求 | 對本專案適用性 |
|---|---|---|---|---|---|
| 1 | 成對視角－時間核折減與 Kish 有效樣本數 | 以角度差／時間差核計算 $\rho_{jk}$，用 $M_{\text{Kish}}$ 折減總 log-odds | Yeleussinov et al. (2026), *Automation* | 極低（無需訓練） | **極高（第 1 名）** |
| 2 | 分裂共變異數交集（SCI / GCI 混合） | 區分相關分量（群組內凸平均）與獨立分量（跨群組累加） | Cros et al. (2023); Li et al. (2019) | 低～中（無需訓練） | **高（第 2 名）** |
| 3 | 共享依賴折減對數勝算池 | 驗證集擬合全域折扣係數 $w$ 縮小聚合後 log-odds | Elahi et al. (2026), arXiv | 極低（需驗證集調參） | **中（適合作基線）** |
| 4 | 顯式相關性貝氏分類器融合（CFM） | 以相關 Dirichlet 分布與相關參數 $r$ 建模正相關專家 | Trick & Rothkopf (2022), AISTATS | 中（需先估計相關結構） | **中（動態遮擋難估 $r$）** |
| 5 | 廣義共變異數交集／KL 平均（GCI） | 對機率密度取指數混合／對數勝算做凸加權平均（$\sum \omega_i=1$） | Li et al. (2019); Battistelli & Chisci (2014) | 低（無需訓練） | **低～中（單用會過度保守）** |
| 6 | 相關性感知證據多視角融合（CAFE） | 互補性信任折減＋相關性約束壓抑多視角冗餘證據 | Wang et al. (2026), arXiv | 高（需端到端 NN 訓練） | **低（目前無深度特徵網路）** |
| 7 | 證據／衝突多視角聚合（TMC / ECML）與 DST 警示 | Dirichlet 信念質量＋衝突聚合；長鏈 DST 可能惡化校準 | Han et al. (2021); Xu et al. (2024); Saka (2026) | 高／實證警示風險大 | **不建議直接採用 DST 組合** |

---

### 做法 1：成對視角－時間核相關性折減與 Kish 有效樣本數加權對數勝算

- **出處網址**：<https://doi.org/10.3390/automation7060202>（Yeleussinov, A., Buribayev, Z., Cherikbayeva, L., & Mukhitova, A., 2026, *Correlation-Aware Multi-UAV Detection Fusion for Probabilistic Emergency Mapping*, *Automation*, 7(6), 202）
- **核心做法**：將多台無人機對同一地面網格的重複／重疊視角偵測轉換為機率地圖，並針對 log-odds 累積過度自信的問題，以視角方位差 $\Delta\psi_{jk}$ 與時間差 $\Delta t_{jk}$ 定義兩次觀測之間的成對相關係數：
  $$\rho_{jk} = \exp\left(-\frac{\Delta\psi_{jk}^2}{2\sigma_\psi^2}\right) \cdot \exp\left(-\frac{\Delta t_{jk}^2}{2\sigma_t^2}\right)$$
  接著計算 Kish 風格有效樣本數（effective sample size）：
  $$M_{\text{Kish}} = \frac{M^2}{\mathbf{1}^T \boldsymbol{\rho} \mathbf{1}}$$
  當觀測高度重疊（$\rho_{jk} \to 1$）時，$M_{\text{Kish}} \to 1$；當視角與時間完全分離（$\rho_{jk} \to 0$）時，$M_{\text{Kish}} \to M$。系統據此將多筆觀測的合計對數勝算證據依有效樣本比例折減，並搭配視野遮罩與經驗偵測器校準。
- **用了什麼資料**：幾何精確相機模擬器與偵測器模擬器（其中偵測器模擬器使用 **10,463 張真實標註影像幀** 進行 likelihood 校準），以及 $1\text{ km}^2$ 區域 5 台無人機之協同覆蓋飛行模擬。
- **回報的數字**：
  - 合成模型中位數超額 Brier score（Median Excess Brier Score）：naive 獨立融合為 **23.4%**，相關性感知融合降至 **3.9%**；最差情況（Worst-Case Excess Brier Score）由 **91.5%** 降至 **8.2%**。
  - 飛行模擬緊密叢集視角之預期校準誤差（ECE）：由 naive 的 **0.046** 降至 **0.013**（12 次配對模擬皆一致改善）。
  - 單次觀測增量更新延遲：**1.2 ms**。
  - Voronoi 協同層將覆蓋時間縮短 **3.45–3.47 倍**、重複拍攝率由 **100%** 降至 **18.2%**（部分模擬設定為 **10.0%**），單機失效後可恢復 **99.9%** 覆蓋完整度。
  - （真實無人機外場測試之任務成功率數值：**未確認**。）
- **資料洩漏或評估上的疑慮**：
  1. **校準與模擬分布一致性風險**：偵測器模擬器以真實幀校準後再跑模擬驗證，若核寬度 $(\sigma_\psi, \sigma_t)$ 在相同誤差模型下調校，對真實跨天氣／未知干擾的表現可能偏樂觀。
  2. **非幾何共因盲點**：僅以 $(\Delta\psi_{jk}, \Delta t_{jk})$ 建模相關性，無法捕捉「兩個大角度差視角卻同時受同一全域光源反光影響」的非空間相關誤判。
- **能不能用在本專案**：**極高（可直接落地）**。本專案同樣為網格化場域、二元 `0/1` 狀態累積 `logodds`，且可直觀計算巡檢車與固定攝影機相對於 `target` 的觀測角度 $\psi$ 與時間步 $t$，完全不需改變既有二元觀測介面，能直接取代 `exp002`／`exp003` 的離散 8 區段硬去重。

---

### 做法 2：共享依賴折減對數勝算池（Log-Odds Pooling with Shared Dependence Discount）

- **出處網址**：<https://arxiv.org/abs/2606.13591>（Elahi, A., Curry, M. J., & Di Eugenio, B., 2026, *Confidence Composition for Multiagent Language Model Systems*）
- **核心做法**：指出多代理協作架構在標準對數勝算池化（log-odds pooling）時，會因各代理共享中間推論脈絡與先驗偏差而產生高度相關，造成過度自信的系統級信心分數。作者在 Confidence-Gated Fusion（CGF / A-CGF）架構中引入於驗證集擬合的**共享依賴折減係數（shared dependence discount, $w$）**，對池化後的對數勝算進行全域縮放，抑制重複計算共享資訊所導致的極端信心。
- **用了什麼資料**：5 個公開推論與分類基準（**BoolQ、VAST、EZStance、HatEval、MMLU**），涵蓋 **30 組同質與異質模型配對** 與 **2 種信心估計器**。
- **回報的數字**：
  - 公開摘要載明所提方法在 **AUARC**（Area Under the Accuracy-Rejection Curve）與 **Brier score（t-Brier）** 上一致優於單一代理、標準辯論與選擇性辯論基線，同時維持具競爭力的 **weighted F1-score**。
  - 各資料集具體數值與折減參數 $w$ 大小於公開摘要未載明：**未確認**。
- **資料洩漏或評估上的疑慮**：
  1. **單一純量折扣的解析度不足**：全域固定折扣 $w$ 需依賴驗證集分布，若測試情境中有時觀測完全相同（應大幅折減）、有時來自對角獨立攝影機（不應折減），單一 $w$ 會同時「對獨立證據過度保守」且「對完全重複證據折減不足」。
  2. **領域落差**：原論文針對文字多代理辯論任務，非空間幾何或動態遮擋感知場景。
- **能不能用在本專案**：**部分適用（適合作為消融對照組）**。實作極為簡單（於 `logodds` 累加時乘上純量折扣），適合作為「不考慮角度／節點關係、只做全域溫度／依賴折扣」的極簡對照基線，但預期效能不如能區分角度差異的方法。

---

### 做法 3：顯式相關性貝氏分類器融合／相關 Dirichlet 模型（Correlated Fusion Model, CFM）

- **出處網址**：<https://proceedings.mlr.press/v151/trick22a.html> 與 <https://arxiv.org/abs/2106.01770>（Trick, S., & Rothkopf, C. A., 2022, *Bayesian Classifier Fusion with an Explicit Model of Correlation*, AISTATS 2022, *PMLR* 151）
- **核心做法**：建立階層式貝氏分類器融合模型（CFM），提出新的**相關 Dirichlet 分布（correlated Dirichlet distribution）**，以顯式相關參數（如相關係數 $r$ 與濃度相關參數 $\delta$）刻畫多個機率分類器或專家輸出之間的正相關性。當相關係數 $r = 1$ 時，融合後驗不會不當地縮減不確定性，並在正相關條件下證明具貝氏最佳性（Bayes optimality）。
- **用了什麼資料**：可控相關性與偏誤之**合成資料集**，以及真實世界機率預測資料集 **Bookies A、Bookies B、Bookies C**（英國足球超級聯賽多家莊家賠率預測）。
- **回報的數字**：
  - 摘要與公開資料指出 CFM 在合成資料與 Bookies 資料集上相比獨立融合模型（Independent Fusion Model）能消除正相關造成的過度自信，達成正確的不確定性縮減（並以 Brier score / KL 散度 / 準確率評估）。
  - 公開摘要頁未直接列出具體 Brier / KL / 準確率表格數值：**未確認**。
- **資料洩漏或評估上的疑慮**：
  1. **相關參數已知／可估計假設**：模型需要事先設定或從配對歷史資料估計基礎分類器之間的相關係數 $r$；在非平穩或動態遮擋環境中，$r$ 會隨障礙物出現與否即時改變，靜態估計易失配。
  2. **負相關與多節點擴展限制**：模型主要處理正相關結構，多節點動態增減時推論複雜度高於單純加權 log-odds。
- **能不能用在本專案**：**中等適用**。在本專案若所有固定攝影機位置不變，理論上可離線估計攝影機間的相關性；但巡檢車位置持續移動、且 `exp003` 有動態臨時障礙物改變視野遮擋，在單一回合（40 步內）無法可靠估計每對視角的相關參數 $r$，因此直接落地門檻較高。

---

### 做法 4：相關性感知證據多視角融合（Correlation-Aware Evidential Fusion, CAFE）

- **出處網址**：<https://arxiv.org/abs/2611.33900>（Wang, T., Zuo, M., Xu, C., Zhang, Y., Guan, Z., & Zhao, Y., 2026, *Correlation-Aware Evidential Fusion for Trusted Multi-View Classification*）
- **核心做法**：指出既有證據深度學習多視角分類（如 TMC）假設各視角證據彼此獨立，導致高相關視角重複計數一致證據、稀釋互補資訊。提出 **CAFE** 框架，在視角專家產生之 Dirichlet 證據上施加「**基於互補性的信任折減（complementarity-based trust discounting）**」與「**相關性感知約束（correlation-aware constraints）**」，避免高相關視角造成過度自信。
- **用了什麼資料**：6 個公開多視角分類資料集：**HandWritten、NUS-WIDE-128、Scene15、MSRCV1、100Leaves、YouTube**。
- **回報的數字**：
  - 全 6 個資料集平均分類準確率比最強基線高 **2.4%**。
  - 平均 **ECE 比最強基線降低 11.9%**。
  - 在強視角相關測試下，未考慮相關性之方法準確率下降 **7.5% 至 35.7%**，CAFE 僅下降 **3.4%**。
  - 各資料集逐一準確率與 ECE 明細：**未確認**。
- **資料洩漏或評估上的疑慮**：
  1. **訓練與測試相關型態落差**：折減與約束依賴神經網路在訓練集學得之特徵表徵，若測試時遭遇訓練期未見的物理遮擋或感測器失效模式，學到的相關性約束可能失效。
  2. **未經獨立外顯校準之風險**：見做法 7 之實證提醒，證據理論類方法仍須額外驗證於長鏈序貫融合下的 ECE。
- **能不能用在本專案**：**目前不直接適用（可作未來擴展參考）**。本專案目前為規則／模擬觀測（無深度影像編碼器與多視角訓練集），無法直接套用端到端網路約束；若未來接入真實相機偵測器模型，可借鏡其「互補性折減」設計。

---

### 做法 5：可信／衝突證據多視角融合（TMC / ECML）與序列 DST 過度自信警示

- **出處網址**：
  - TMC：<https://arxiv.org/abs/2102.02051>（Han, Z., Zhang, C., Fu, H., & Zhou, J. T., ICLR 2021）
  - ECML：<https://arxiv.org/abs/2402.16897>（Xu, C., Si, J., Guan, Z., Zhao, W., Wu, Y., & Gao, X., AAAI 2024, *Reliable Conflictive Multi-View Learning*）
  - 校準警示實證：<https://arxiv.org/abs/2608.14617>（Saka, S., 2026, *Calibrated Trust, Not Sharper Prediction: An Empirical Test of Uncertainty Fusion*）
- **核心做法**：TMC 與 ECML 以主觀邏輯（Subjective Logic）／Dirichlet 分布將各視角輸出化為類別信念質量與顯式不確定性 $u$；ECML 進一步設計衝突意見聚合（conflictive opinion aggregation）處理視角互相矛盾的樣本。然而 Saka (2026) 對「序列貝氏勝算更新＋Dempster-Shafer 質量組合（DST）」進行實證測試，指出在缺乏嚴格先驗對齊時，乘法／合取式證據組合會在長證據鏈中變成過度尖銳化（over-sharpening）算子。
- **用了什麼資料**：
  - ECML：6 個公開多視角資料集，含 **HMDB、Scene15、CUB** 等。
  - 校準實證（Saka, 2026）：LexGLUE 與 FairLex 基準中之 **1,000 件歐洲人權法院（ECtHR）真實案件**。
- **回報的數字**：
  - ECML 在 **HMDB** 上比次佳基線 TMDL-OA 提升約 **2.64%**；在 **Scene15 衝突測試子集**準確率為 **56.97% ± 0.52%**（TMC 在無雜訊 HandWritten 常達 97%–98% 以上，原論文完整表列數值：**未確認**）。
  - **Saka (2026) 關鍵負面實證**：將前段估計器與序列貝氏勝算及 DST 組合，使 **ECE 增加超過一倍（約從 0.16 惡化至 0.46）**，AUROC 無顯著提升，且長鏈證據下會於低於隨機準確率的誤判上給出高信心。
- **資料洩漏或評估上的疑慮**：
  1. **人造衝突與真實相關的差異**：ECML 的衝突子集常以手動交換／加噪單一視角建立，未處理「多視角同向卻共享同一偏誤」的相關性（同向錯時不衝突，DST 反而加速鎖死錯誤）。
  2. **長鏈安全性疑慮**：Saka (2026) 明確指出標準 DST 在多步累積下可能「主動不安全（actively unsafe）」。
- **能不能用在本專案**：**不建議採用標準 DST 組合規則**。在本專案（最多 40 步序貫觀測），若將相同或高度相關之觀測以標準 DST 組合，極易重現高信心誤判；但 Saka (2026) 的警示提醒我們必須在實驗指標中加入 **ECE** 與 **高信心誤判率**，不能只看成功率。

---

### 做法 6：廣義共變異數交集／Kullback-Leibler 平均（GCI / EMD / Chernoff Fusion）

- **出處網址**：<https://arxiv.org/abs/1903.06985>（Li, G., Battistelli, G., Yi, W., & Kong, L., 2019, *Distributed Multi-sensor Multi-view Fusion based on Generalized Covariance Intersection*；理論基礎見 Battistelli & Chisci, 2014 *Automatica*）
- **核心做法**：以指數混合密度（Exponential Mixture Density）或 Kullback-Leibler 平均融合未知相關性的多節點後驗分布：$p_{\text{fused}}(x) \propto \prod_{i=1}^M p_i(x)^{\omega_i}$（$\sum_i \omega_i = 1, \omega_i \ge 0$）。在二元 log-odds 空間，這嚴格等價於對各來源對數勝算取**凸加權平均**：
  $$L_{\text{GCI}} = \sum_{i=1}^M \omega_i \ell_i, \quad \sum_{i=1}^M \omega_i = 1$$
  此規則在最壞情況未知相關下保證不發生重複計數與過度自信。
- **用了什麼資料**：分散式多感測器多目標追蹤模擬（有限不同視野 FoV、雜波、時變目標數，**200 次獨立 Monte Carlo 模擬**，以 OSPA cutoff $c=30\text{ m}, p=2$ 評估）。
- **回報的數字**：
  - 公開摘要指出 GCI 結合密度分群在有限視野多視角追蹤下有效降低 OSPA 誤差，但具體 OSPA 數值於公開摘要未載明：**未確認**。
- **資料洩漏或評估上的疑慮**：
  1. **極端保守性（Under-confidence）**：因假設任意來源之間都可能完全相關（$\rho = 1$），即使結合完全獨立的 4 台對角攝影機，融合後總信心的強度仍被壓縮在各單一觀測的凸包內，無法透過互補多視角累積信心。
  2. **低準確來源稀釋效應**：若對距離遠、準確率低的觀測給予非零權重 $\omega_i$，凸平均會反過來拉低原本高準確近距觀測的信心。
- **能不能用在本專案**：**單獨使用不適用（太保守），但作為局部群組內融合極有價值**。若巡檢車只看得到 `acc = 0.75` 的遠距位置，純 GCI 平均永遠無法達到 `CONF = 0.95`；但這正好催生了做法 7（只在「具相關性的群組內」用 GCI 平均，跨獨立群組才相加）。

---

### 做法 7：分裂共變異數交集（Split Covariance Intersection, SCI）與相關／獨立分量分解

- **出處網址**：<https://arxiv.org/abs/2307.14741>（Cros, C., Amblard, P.-O., Prieur, C., & Da Rocha, J.-F., 2023, *Optimality of Split Covariance Intersection Fusion*；擴展見 <https://arxiv.org/abs/2501.07915>）
- **核心做法**：指出標準 CI／GCI 把全部誤差當作相關而過於保守。SCI 將每個估計器的誤差拆分為**具未知相關性的分量**與**確定獨立的分量**，僅對相關分量施加保守凸加權（CI），對獨立分量保留完整加法資訊累加。論文證明在存在獨立誤差分量時，SCI 是所有保守融合規則中最小體積邊界的最佳解。
- **用了什麼資料**：雙估計器狀態與共變異數邊界之**數學最佳性證明**；相關協同定位／追蹤衍生文獻多以狀態空間模擬與多機器人測試場之 RMSE 驗證（`arXiv:2307.14741` 摘要未列出具體模擬數值：**未確認**）。
- **資料洩漏或評估上的疑慮**：
  1. **原生高斯／向量形式轉譯誤差**：SCI 嚴格最佳性證明針對共變異數矩陣 $(P_{\text{corr}}, P_{\text{ind}})$；轉譯至二元分類／log-odds 空間時，拆分為「群組內 GCI 平均＋群組間累加」或「相關比例 $\beta$ 與獨立比例 $1-\beta$ 拆解」屬於結構近似，不保證保持完全相同的最優邊界。
  2. **拆分比例錯誤風險**：若錯誤將高度相關的攝影機歸為獨立分量，仍會殘留過度自信。
- **能不能用在本專案**：**高度適用（結構最契合混雜「同視角共享偏誤＋異質節點獨立雜訊」的系統）**。可將同區域／相近方位觀測歸為同一相關群組並於群組內做 GCI 凸平均（保留最近／最準確資訊而不重複累加），再跨獨立群組（或對確定獨立之感測器分量）做貝氏累加。

---

## 二、前 2 名排序與推薦理由

綜合考慮**與本專案二元 `logodds` 框架的相容度、無須大量標註訓練集即可於模擬與未來實機部署、以及能否直接改善 `cost_aware` 決策品質**，排出前 2 名如下：

### 第 1 名：成對視角－時間核折減與 Kish 有效樣本數融合（做法 1）
1. **直接補齊 `exp002` 紀錄之已知限制**：將目前離散 8 方位切分（`N_SECTORS = 8`）升級為連續視角角度差 $\Delta\psi_{jk}$ 與時間差 $\Delta t_{jk}$ 的平滑相關核，徹底解決「跨扇區邊界一步即視為 100% 獨立」與「同方向不同距離／攝影機與車載重疊角度」的問題。
2. **實證校準效果明確且計算極輕量**：文獻回報在緊密視角下 ECE 從 `0.046` 降至 `0.013`、中位數超額 Brier 從 `23.4%` 降至 `3.9%`，單次更新僅 `1.2 ms`，非常適合本專案 `T_LIMIT = 40` 的即時每步決策迴圈。
3. **可直接強化 `cost_aware` 選點**：候選動作的資訊增益能即時扣掉與已觀測集合的預期相關性（選取真正大夾角的正交攝影機或遠端視角）。

### 第 2 名：分裂共變異數交集概念之二元群組／分量分解融合（做法 7 + 做法 6 混合）
1. **彌補第 1 名「僅靠幾何距離核」的結構盲點**：當不同感測器模態（如車載近距鏡頭 vs. 固定高架廣角攝影機）或不同時間尺度下，既有「共享視角偏誤」又有「節點獨立雜訊」時，SCI 式的「相關部分群組內 GCI 凸平均 + 獨立部分貝氏累加」能在不知精確相關係數 $\rho$ 的情況下給出安全防過度自信邊界，同時克服純 GCI 永遠達不到 `0.95` 門檻的缺陷。
2. **與第 1 名形成清晰互補對照**：第 1 名依賴平滑距離核參數 $(\sigma_\psi, \sigma_t)$ 的參數化近似；第 2 名提供無需精確核曲線、以「群組邊界／獨立比例拆分」達成保守安全與可累加性的結構化替代方案。

---

## 三、前 2 名之可直接實作實驗設計

為避免在測試集上調參（嚴守實驗規範），且避免「融合模型與環境生成模型寫成同一個公式」的自欺式評估（評估洩漏），兩項實驗**共用一個不依賴特定融合核公式的物理啟發環境**，並明確切分調參集與測試集：

- **資料切分（配對比較）**：
  - **調參集（Tuning set）**：`seed = 1000..1199`（200 個場景，用於選定 $\sigma_\psi, \sigma_t$、群組閾值／拆分係數 $\beta$，以及 `cost_aware` 權重）。
  - **獨立測試集（Test set）**：`seed = 0..499`（500 個場景，與 `exp001`–`exp004` 相同隨機種子結構對照，參數鎖定後一次性跑完）。
- **環境升級（連續角度相關＋異質節點雜訊＋既有動態遮擋）**：
  - 保留 `exp003` 之 `20x12` 地圖、動態臨時障礙物排程、無線封包重複（`P_DUP = 0.35`）與攝影機快取更新週期（`CAM_REFRESH = 3`）。
  - **連續角度相關誤差生成（不使用融合端之單一高斯核，改用平滑週期傅立葉場 + 節點獨立噪聲）**：
    - 對每個場景預先生成圓周角度 $[-\pi, \pi)$ 上的平滑潛在偏誤函數 $b(\psi) = \sum_{m=1}^{3} c_m \cos(m\psi + \phi_m)$（標準化為標準常態），刻畫目標周圍「相鄰角度共享反光／遮擋、對角較不相關」的連續性質。
    - 每次有效觀測（距離 $d$、方位角 $\psi$、準確率 $a = \text{acc\_at}(d)$）產生潛在分數：
      $$S = \sqrt{\gamma_{\text{shared}}} \cdot b(\psi) + \sqrt{1 - \gamma_{\text{shared}}} \cdot \epsilon_{\text{node}}$$
      其中 $\epsilon_{\text{node}} \sim \mathcal{N}(0, 1)$ 依節點（每台攝影機 $k$ 或車載當前駐留區段）固定或緩慢隨時間漂移；若 $\Phi(S) < a$ 則觀測正確（$z = \text{state}$），否則誤判（$z = 1 - \text{state}$），預設測試多組相關強度（如 $\gamma_{\text{shared}} \in \{0.5, 0.8\}$，代表中等／高角度相關）。
- **統一新增之核心評估指標**（加在 `DynamicEpisode.result()` 與 `summary.md`）：
  1. `success`（任務成功率）、`time`（平均完成時間）、`dist`、`msgs`、`decided_confident`（時間內達 `CONF = 0.95` 比例）——延續 `exp003`。
  2. **ECE（Expected Calibration Error，10-bin）**：以所有場景結束時之系統信心 `conf()` 與實際是否猜對 `(guess == state)` 計算校準誤差。
  3. **Brier Score**：$\frac{1}{N}\sum (\text{conf}_i - \mathbb{I}[\text{guess}_i == \text{state}_i])^2$（或對類別 1 之機率 $p_1$ 與真實 `state` 計算）。
  4. **高信心誤判率（Overconfident Error Rate）**：`conf() >= CONF` 且 `guess != state` 之場景佔比。

---

### 實驗 A（第 1 名，建議編號 `exp005`）：Kish 核相關性折減與相關性感知決策

#### 1. 實作步驟（對應既有程式結構）
1. **紀錄觀測歷史**：在 `DynamicEpisode` 中將原本只記 `view_id` 的集合擴充為觀測紀錄串列 `accepted_obs: list[tuple[str, float, int, float]]`，儲存 `(node_id, psi, t, raw_delta_logodds)`，其中 $\psi = \text{atan2}(p_y - \text{target}_y, p_x - \text{target}_x)$。
2. **保留封包層級去重**：`ObservationDeduplicator` 仍以 `(node_id, timestamp)` 過濾無線重傳與快取舊幀；**移除**跨方位 8 區段硬過濾（或僅對完全同一格點且時間差為 0 之重複予以跳過），改交由連續 Kish 核處理相關折減。
3. **Kish 有效樣本重加權更新**：
   - 對目前已接受之 $M$ 筆觀測，計算圓周角距 $\Delta\psi_{jk} = \min(|\psi_j - \psi_k|, 2\pi - |\psi_j - \psi_k|)$ 與時間差 $\Delta t_{jk} = |t_j - t_k|$，依 $\rho_{jk} = \exp(-\frac{\Delta\psi_{jk}^2}{2\sigma_\psi^2}) \cdot \exp(-\frac{\Delta t_{jk}^2}{2\sigma_t^2})$ 組成 $M\times M$ 矩陣 $\boldsymbol{\rho}$。
   - 計算 $M_{\text{Kish}} = \frac{M^2}{\sum_{j,k} \rho_{jk}}$，並將總對數勝算更新為：
     $$\text{logodds} = \frac{M_{\text{Kish}}}{M} \sum_{j=1}^M \text{raw\_delta\_logodds}_j$$
   - （同時實作單調增量對照變體：僅對新觀測乘上邊際增量權重 $\Delta M_{\text{Kish}} = \max(0, M_{\text{Kish}}^{(M)} - M_{\text{Kish}}^{(M-1)})$，驗證兩種寫法穩定性。）
4. **升級 `cost_aware` 邊際增益估計（`cost_aware_kish`）**：
   - 在評估向攝影機 $k$ 求助或移動到候選格 $c$ 時，計算候選角度 $\psi_{\text{cand}}$ 與現有 `accepted_obs` 之最大相關度 $\rho_{\max} = \max_{j} \rho(\psi_{\text{cand}}, \psi_j, t_{\text{cand}}, t_j)$，將預期收益調整為：
     $$\text{gain}_{\text{eff}} = (\text{acc\_at}(d) - 0.5) \cdot (1 - \rho_{\max})$$
   - 移動搜尋（取代原本 `nearest_unseen_viewpoint` 只避開已看區段）改為以 $\text{gain}_{\text{eff}} - \alpha \cdot \text{steps}$ 評分所有靜態可視格點，挑選預期淨收益最高（即既近、又能拉開與已看過角度夾角）的目標格點。
5. **對照組設定**：同一測試集上同時比較 (a) `naive`（無折減直接累加）、(b) `exp003_hard_sector`（原 8 區段硬去重）、(c) `kish_passive`（融合端用 Kish 折減，但選點沿用舊規則）、(d) `kish_cost_aware`（融合＋決策端皆納入相關性折減）。

#### 2. 事先的預期
- **預期 1（校準與過度自信改善）**：`exp003_hard_sector` 在連續角度相關環境下因相鄰扇區邊界視角與鄰近攝影機仍具部分相關，會出現明顯高信心誤判；`kish_*` 應能將 ECE 與高信心誤判率降至明顯低於 `naive` 與 `exp003_hard_sector`（目標 ECE 顯著下降且 Brier score 改善）。
- **預期 2（多視角與求助價值上升）**：在高相關設定（$\gamma_{\text{shared}} = 0.8$）下，`kish_cost_aware` 會比 `move_only` 更積極求助於大夾角的遠距攝影機，使平均完成時間短於 `move_only` 且維持相近或更高的成功率。

#### 3. 失敗判定（符合任一即判定該設計未達預期，需記錄負面結果並分析）
1. **校準失敗**：在獨立測試集（`seed = 0..499`）上，`kish_cost_aware` 的 **ECE 未低於 `exp003_hard_sector`（或差距 $< 0.005$）**，或 **高信心誤判率未下降**。
2. **過度保守／逾時失敗**：在 `T_LIMIT = 40` 下，因折減過重導致 `decided_confident` 降至 **`< 0.85`**（相較 `exp003` 原水準 `0.988`–`0.998` 大幅滑落），或完成時間比同環境之 `move_only` 增加超過 **`30%`** 卻未換得成功率提升。
3. **決策增益無效**：`kish_cost_aware` 相對於 `kish_passive` 在成功率、完成時間與移動距離上無一改善（即決策端納入 `1 - rho_max` 未產生正向選點價值）。

---

### 實驗 B（第 2 名，建議編號 `exp006` 或同批對照）：Split-CI 概念群組與獨立分量分解融合

#### 1. 實作步驟（直接與實驗 A 在相同環境與資料切分下比較）
1. **動態相關群組切分（Correlated Grouping）**：
   - 依角度距離閾值 $\theta_{\text{grp}}$（於調參集 `seed = 1000..1199` 選定，例如 $45^\circ$ 或 $60^\circ$）或「同節點連續幀」將 `accepted_obs` 動態歸入若干相關群組 $G_1, G_2, \dots, G_K$；若新觀測與某現存群組中心角度差小於 $\theta_{\text{grp}}$，則歸入該群組（不另開獨立證據通道）。
2. **雙層 Split-LogOdds 融合規則**：
   - **群組內（相關部分，GCI 凸平均）**：對於單一群組 $G_g$ 內的多筆觀測，依觀測品質 $q_j = \text{acc\_at}(d_j) - 0.5$ 正規化權重 $\omega_j = q_j / \sum_{i \in G_g} q_i$（滿足 $\sum \omega_j = 1$），計算群組內保守對數勝算（$\beta \in [0, 1]$ 為於調參集選定之共享偏誤比例）：
     $$\ell^{\text{GCI}}_g = \beta \sum_{j \in G_g} \omega_j \cdot \text{raw\_delta\_logodds}_j$$
   - **異質分量拆解（Split CI 近似）**：將每筆觀測依節點類型（固定攝影機 vs. 巡檢車）拆為「共享視角偏誤部分 $\beta$」與「節點獨立部分 $1 - \beta$」：
     - 共享部分於各群組內透過 $\ell^{\text{GCI}}_g$ 壓抑重複計數，再跨群組（夾角大於 $\theta_{\text{grp}}$）相加；
     - 節點獨立部分則對不同節點（以 `(node_id, view_key)` 去重後）採貝氏加法累加（可依時間步採該節點最新或平均獨立增量）：
       $$\text{logodds} = \sum_{g=1}^K \ell^{\text{GCI}}_g + (1 - \beta)\sum_{\text{distinct nodes}} \text{raw\_delta\_logodds}_{\text{node}}$$
     （當 $\beta = 1.0$ 即退化為純群組 GCI＋跨群組相加；當 $\beta = 0.0$ 則退化為跨節點完全獨立相加。實作時先測試 $\beta = 1.0$ 作為基準，再消融 $\beta < 1.0$ 對異質攝影機混合噪聲之幫助。）
3. **對照組設定**：在與實驗 A 相同的 `seed = 0..499` 測試集上，同時跑：
   - `gci_only`（全域僅一個群組，即做法 6 純凸平均基線）
   - `split_group_only`（$\beta = 1.0$：群組內 GCI、群組間相加）
   - `split_hybrid`（$\beta \in (0, 1)$ 拆解相關與獨立分量）
   - 並與實驗 A 的 `kish_cost_aware` 直接配對比較。

#### 2. 事先的預期
- **預期 1（驗證純 GCI 不可用）**：`gci_only` 會出現嚴重保守（`decided_confident` 大幅偏低、多數場景拖到 `T_LIMIT = 40` 才猜測），驗證為何不能無差別套用標準 CI/GCI。
- **預期 2（Split-CI 恢復累加能力並守住校準）**：`split_group_only` 與 `split_hybrid` 應大幅超越 `gci_only` 的達標率與完成時間；且在多攝影機提供異質獨立雜訊時，能以極少超參數（無須連續核 $\sigma_\psi, \sigma_t$）達到與 `kish_cost_aware` 相近的低 ECE 與高成功率。

#### 3. 失敗判定
1. **過度保守失敗**：`split_group_only`／`split_hybrid` 的 `decided_confident` 低於 `exp003` 原基準超過 **10 個百分點**（即 `< 0.89`），或平均完成時間較 `exp003` 增加超過 **`25%`** 而無校準／成功率收益。
2. **對偶優劣判定（與第 1 名比較）**：若在標準連續角度相關環境下，`split_*` 的 **ECE 高出第 1 名 `kish_cost_aware` 超過 `0.02` 且 Brier score 較差**（表示硬切群組邊界 $\theta_{\text{grp}}$ 無法處理連續遞減的跨群組相關性），同時在異質節點場景亦未比第 1 名更準確，則判定 Split-CI 分組近似劣於連續核折減，後續主線應固定採用第 1 名（或將第 1 名之核函數導入作為動態軟分群依據）。

---

## 參考文獻出處清單

1. Yeleussinov, A., Buribayev, Z., Cherikbayeva, L., & Mukhitova, A. (2026). Correlation-Aware Multi-UAV Detection Fusion for Probabilistic Emergency Mapping. *Automation*, 7(6), 202. <https://doi.org/10.3390/automation7060202>
2. Elahi, A., Curry, M. J., & Di Eugenio, B. (2026). Confidence Composition for Multiagent Language Model Systems. <https://arxiv.org/abs/2606.13591>
3. Trick, S., & Rothkopf, C. A. (2022). Bayesian Classifier Fusion with an Explicit Model of Correlation. *Proceedings of Machine Learning Research (PMLR)*, 151 (AISTATS 2022). <https://proceedings.mlr.press/v151/trick22a.html> / <https://arxiv.org/abs/2106.01770>
4. Wang, T., Zuo, M., Xu, C., Zhang, Y., Guan, Z., & Zhao, Y. (2026). Correlation-Aware Evidential Fusion for Trusted Multi-View Classification. <https://arxiv.org/abs/2611.33900>
5. Han, Z., Zhang, C., Fu, H., & Zhou, J. T. (2021). Trusted Multi-View Classification. *ICLR 2021*. <https://arxiv.org/abs/2102.02051>
6. Xu, C., Si, J., Guan, Z., Zhao, W., Wu, Y., & Gao, X. (2024). Reliable Conflictive Multi-View Learning. *AAAI 2024*. <https://arxiv.org/abs/2402.16897>
7. Saka, S. (2026). Calibrated Trust, Not Sharper Prediction: An Empirical Test of Uncertainty Fusion. <https://arxiv.org/abs/2608.14617>
8. Li, G., Battistelli, G., Yi, W., & Kong, L. (2019). Distributed Multi-sensor Multi-view Fusion based on Generalized Covariance Intersection. <https://arxiv.org/abs/1903.06985>
9. Cros, C., Amblard, P.-O., Prieur, C., & Da Rocha, J.-F. (2023). Optimality of Split Covariance Intersection Fusion. <https://arxiv.org/abs/2307.14741>
