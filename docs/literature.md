# 文獻筆記

> 註記：本文件依據公開書目資料庫與搜尋摘要整理，**皆未取得全文**，未在公開摘要中確認之細節均明確標示，不作推測補充。

---

## 1. When2com (Liu et al., 2020)

- **完整書目**：Liu, Y.-C., Tian, J., Glaser, N., & Kira, Z. (2020). When2com: Multi-agent perception via communication graph grouping. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 4106–4115.
- **DOI**：`10.1109/CVPR42600.2020.00416`
- **取得狀態**：未取得全文（僅依公開書目與搜尋摘要整理）
- **研究問題**：多代理協同感知中，持續向所有代理廣播原始感測資料或完整特徵圖會消耗大量通訊頻寬，並可能引入延遲或無關雜訊。本研究聚焦於解決「何時需要通訊（when to communicate）」與「應與誰通訊（who to communicate with）」。
- **方法**：提出基於通訊圖分群（communication graph grouping）的協同感知框架，依據任務相關性與空間／語意關聯動態建立通訊連結與分群，取代成本高昂的全連結廣播。
- **評估指標**：語意分割之 **mIoU**（Mean Intersection over Union）、每幀通訊負載 **Mbpf**（Megabytes per frame）與平均每位代理連結數（averaged number of links per agent），於 AirSim-MAP 等多代理模擬資料集驗證深度估計與語意分割任務。
- **與本研究的關係及可借用處**：與本研究「避免像 `ask_all` 無差別向所有固定攝影機求助、改依預期收益與通訊代價選擇節點」的核心問題一致；可借用其任務導向的選擇性通訊（pruning unnecessary links）觀念，作為後續將 `cost_aware` 從規則啟發式延伸到學習式通訊圖選擇的基礎。

---

## 2. Where2comm (Hu et al., 2022)

- **完整書目**：Hu, Y., Fang, S., Lei, Z., Zhong, Y., & Chen, S. (2022). Where2comm: Communication-efficient collaborative perception via spatial confidence maps. *Advances in Neural Information Processing Systems (NeurIPS 2022)*, Vol. 35. （另有預印本 `arXiv:2209.12836`）
- **DOI**：`10.52202/068431-0352`
- **取得狀態**：未取得全文（僅依公開書目與搜尋摘要整理）
- **研究問題**：多代理協同感知能藉由交換互補資訊提升感知表現，但受限於「感知效能 vs. 通訊頻寬」的基本權衡，如何在頻寬有限或變動的情況下僅傳遞最關鍵的空間資訊。
- **方法**：提出「空間信心圖（spatial confidence map）」來刻畫感知資訊在空間上的異質性，讓各代理只傳送空間稀疏卻對感知最關鍵區域的特徵訊息，並支援依頻寬動態調整通訊所涵蓋的空間區域。
- **評估指標**：於 OPV2V、V2X-Sim、DAIR-V2X 與 CoPerception-UAVs 四個資料集（涵蓋車端／無人機與相機／LiDAR 模態）評估 3D 物件偵測效能與通訊量（摘要指出在 OPV2V 上達成超過 100,000x 更低通訊量且仍優於 DiscoNet、V2X-ViT；具體偵測指標名稱未於摘要載明，待取得全文確認）。
- **與本研究的關係及可借用處**：直接呼應本研究在單一視角信心不足時才向其他視角索取互補資訊的邏輯；可借用其以「空間信心分布」表達各區域不確定性的想法，未來可作為判斷目標周圍哪些視角區段具備最高邊際資訊增益的依據。

---

## 3. GPOMCP / 部分未知環境 POMDP 目標搜尋 (Chen & Kurniawati, 2023)

- **完整書目**：Chen, Y., & Kurniawati, H. (2023). POMDP planning for object search in partially unknown environment. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, Vol. 36.
- **DOI**：`10.52202/075280-2313`
- **取得狀態**：未取得全文（僅依公開書目與搜尋摘要整理）
- **研究問題**：行動機器人在具家具／貨架遮擋、視野受限（limited FoV）且存在定位誤差的部分未知 3D 室內環境中，如何有效規劃搜尋路徑以找到目標物件。
- **方法**：將問題建構為具擴增狀態空間之部分可觀察馬可夫決策過程（POMDP with a growing state space），提出線上規劃演算法 **GPOMCP**（Growing Partially Observable Monte-Carlo Planning），結合線上 MCTS、信念樹重用與適應擴增狀態空間的 UCB 策略，並引入「guessed target object」與即時更新的網格世界模型，引導機器人在遮擋或無偵測回報區域進行搜尋。
- **評估指標**：於 Gazebo 模擬器以 Fetch 機器人測試四個室內情境，評估 **Success Rate**（搜尋成功率）、**Search Speed / Time-to-Completion**（搜尋速度／完成時間）與 **Computational Requirements**（每步計算時間與記憶體需求）。
- **與本研究的關係及可借用處**：與本研究「巡檢車在貨架與動態遮擋環境下進行目標判斷與移動規劃」高度相關，且成功率與完成時間指標一致；可借用其信念樹更新與無即時回報區域之探索引導概念，作為未來將本研究單步貪婪 `cost_aware` 決策升級為多步前瞻規劃的參考。

---

## 4. REFLECT (Liu et al., 2023)

- **完整書目**：Liu, Z., Bahety, A., & Song, S. (2023). REFLECT: Summarizing robot experiences for failure explanation and correction. *Proceedings of the 7th Conference on Robot Learning (CoRL 2023)*, *PMLR* 229:3468–3484. （預印本 `arXiv:2306.15724`）
- **DOI**：`10.48550/arXiv.2306.15724`（會議版收錄於 PMLR Vol. 229，專屬 PMLR DOI 未於搜尋摘要直接取得）
- **取得狀態**：未取得全文（僅依公開書目與搜尋摘要整理）
- **研究問題**：機器人執行長程複雜操作任務時難以避免失敗，如何從感測紀錄中自動偵測、定位並解釋失敗原因，進而產生修正計畫完成任務。
- **方法**：提出 REFLECT 框架，先將多模態原始感測資料（RGB-D 影像、音訊與機器人內部狀態）壓縮為結構化的階層式經驗摘要（multisensory memory）；再以漸進式失敗推理依序驗證子目標達成度、執行失敗原因與高層規劃錯誤，最後由基於語言的規劃器依失敗解釋產生修正計畫；另建立 **RoboFail** 基準資料集（含模擬與實機失敗案例）。
- **評估指標**：**Exp**（Explanation Quality，人工評估失敗解釋正確性與資訊量）、**Loc**（Failure Localization，失敗發生時間區間之定位準確率）與 **Co-plan**（Correction Planning Success Rate，修正規劃後完成任務的成功率）。
- **與本研究的關係及可借用處**：對應本研究「環境回饋修正」與「短期記憶」模組的核心動機；本研究在 `exp003` 先以輕量化、具 TTL 的「位置區域—失敗動作—觀測結果」紀錄實現避開死角的功能，未來可借用 REFLECT 的階層式經驗摘要與失敗歸因流程來處理更複雜的動態失敗情境。

---

## 5. 具身多代理協作綜述 (Wu et al., 2025)

- **完整書目**：Wu, D., Wei, X., Chen, G., Shen, H., Wang, X., Li, W., Jin, B., et al. (2025). Generative multi-agent collaboration in embodied AI: A systematic review. *Proceedings of the 34th International Joint Conference on Artificial Intelligence (IJCAI 2025)*, 10723–10732. （預印本 `arXiv:2502.11518`；完整共同作者名單因摘要頁截斷，待取得全文補齊）
- **DOI**：`10.24963/ijcai.2025/1190`（預印本 DOI：`10.48550/arXiv.2502.11518`）
- **取得狀態**：未取得全文（僅依公開書目與搜尋摘要整理）
- **研究問題**：全面回顧具身多代理系統（Embodied Multi-Agent Systems, EMAS）如何結合大型基礎模型進行跨代理協作，以解決複雜真實場景中的感知、規劃與執行穩健性問題。
- **方法**：以系統性綜述整理 EMAS 的五大核心面向：(1) 系統拓樸與架構分類（集中式／分散式、星狀／階層式／全連結）；(2) 多模態感知融合與統一語意地圖建構；(3) 任務分解與角色指派；(4) 語意通訊協定；(5) 整合環境回饋、錯誤診斷與自我修正的閉環機制。
- **評估指標**：屬綜述性文獻，公開摘要未列出統一實驗評測指標清單（待取得全文確認各子領域基準指標）。
- **與本研究的關係及可借用處**：協助將本研究定位於「分散／混合式協同感知 + 環境回饋閉環」架構之中；可借用其通訊架構分類與「感知—規劃—通訊—回饋修正」五層分析框架，作為後續實驗擴展與文獻對照的結構參考。

---

## 6. FogROS2-PLR (Chen et al., 2025)

- **完整書目**：Chen, K., Tian, N., Juette, C., Qiu, T., Ren, L., Kubiatowicz, J., & Goldberg, K. (2025). FogROS2-PLR: Probabilistic latency-reliability for cloud robotics. *IEEE International Conference on Robotics and Automation (ICRA 2025)*. （預印本為 2024 年 `arXiv:2410.05562`）
- **DOI**：`10.48550/arXiv.2410.05562`（IEEE 會議版 DOI 未於搜尋摘要直接取得，待確認）
- **取得狀態**：未取得全文（僅依公開書目與搜尋摘要整理）
- **研究問題**：雲端機器人透過無線網路（5G／Wi-Fi）卸載視覺或規劃等重計算時，常受限於網路抖動、基站切換與長尾延遲（$P_{99}$），難以滿足機器人控制與任務的回應期限。
- **方法**：提出 LSC 不可能三角定理（Latency Reliability、Singleton Server、Commodity Infrastructure 至多滿足兩項），並設計可透明代理 ROS 2 通訊的 FogROS2-PLR 架構：透過多條獨立網路介面將請求平行送往多個複製雲端伺服器並採用最先回傳的結果，且以整數規劃最佳化介面與伺服器的配置，以最小化逾時機率。
- **評估指標**：**Deadline Miss Rate / 逾時機率**、**Mean Latency**（平均延遲）與 **$P_{99}$ Tail Latency**（99 百分位長尾延遲），於多 5G 業者連線駕駛與實體機器人追蹤實驗中評估（摘要指出於特定實驗場景可將 $P_{99}$ 延遲降低達 3.7 倍）。
- **與本研究的關係及可借用處**：為本研究設定「向遠端固定攝影機求助有通訊時間代價、任務有時間上限，且多路徑／重傳會產生重複封包」提供真實系統脈絡；可借用其回應期限導向（deadline-aware）的成本權衡思維，並呼應本研究 `exp003` 中以 `(node_id, timestamp)` 過濾重複回傳訊息的設計必要性。
