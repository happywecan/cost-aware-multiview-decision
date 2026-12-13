"""exp006: Kish 有效樣本數相關性感知融合與決策（實驗 A）

依據 docs/survey/multiview-fusion.md「實驗 A」實作：
  1. 連續角度相關環境（不洩漏融合端高斯核）：
     - 每個場景生成圓周平滑傅立葉偏誤場 b(psi)（標準常態）與各節點緩慢漂移之獨立噪聲 eps_node(t)。
     - 混合潛在分數 S = sqrt(gamma_shared) * b(psi) + sqrt(1 - gamma_shared) * eps_node(t)，
       依 Phi(S) < acc_at(d) 產生觀測，測試 gamma_shared in {0.5, 0.8}。
     - 保留 exp003 的 20x12 地圖、動態臨時障礙物排程、CAM_REFRESH=3、P_DUP=0.35 與短期記憶模組。
  2. Kish 有效樣本數融合（保留 (node_id, timestamp) 封包去重，移除 8 方位硬去重）：
     - kish_batch (預設)：logodds = (M_Kish / M) * sum(raw_delta_logodds)
     - kish_inc (增量對照)：每次新觀測乘上 Delta M_Kish = max(0, M_Kish^(M) - M_Kish^(M-1))
     - kish_local (局部權重診斷對照)：w_j = 1 / sum_k rho_jk，避免單群集多筆步驟稀釋遠距獨立視角
  3. 相關性感知決策 (kish_cost_aware)：
     - 計算候選動作與現有觀測集合最大相關度 rho_max，以 gain_eff = (acc_at(d) - 0.5) * (1 - rho_max)
       評估求助攝影機與所有靜態可視移動格點。
  4. 嚴格資料切分：
     - 調參集：seed = 1000..1199（僅透過 --tune 使用）
     - 獨立測試集：seed = 0..499（參數鎖定後一次性跑完）

用法：
  python src/exp006.py --tune --quick   # 於調參集快速確認
  python src/exp006.py --tune           # 於調參集 (seed=1000..1199) 搜尋 (sigma_psi, sigma_t)
  python src/exp006.py --quick          # 測試集前 50 場景快速驗證
  python src/exp006.py                  # 完整測試集 (seed=0..499)，輸出至 results/exp006/
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

try:
    from src import exp002, exp003, sim
except ImportError:
    import exp002
    import exp003
    import sim

DEFAULT_GAMMAS = (0.5, 0.8)
DEFAULT_SIGMA_PSI = math.pi / 4.0  # 45 度（rad），依幾何對稱預鎖定；可用 --tune 於調參集驗證
DEFAULT_SIGMA_T = 12.0             # 時間核寬度（步）
NODE_DRIFT_TAU = 15.0              # 環境端節點獨立噪聲的時間漂移常數（步）
RHO_REDUNDANT = 0.95               # 候選視角與既有觀測幾乎重疊時的略過門檻

TUNE_START_SEED = 1000
TUNE_EPISODES = 200
SIGMA_PSI_GRID = (math.pi / 6.0, math.pi / 4.0, math.pi / 3.0, math.pi / 2.0)
SIGMA_T_GRID = (6.0, 12.0, 24.0, 1e6)

STRATS = [
    "move_only_exp003",
    "move_only_kish",
    "naive",
    "exp003_hard_sector",
    "kish_passive",
    "kish_cost_aware",
    "kish_cost_aware_inc",
    "kish_local_cost_aware",
]


def angle_of(p: tuple[int, int], target: tuple[int, int]) -> float:
    """計算觀測點 p 相對於目標 target 的方位角 psi（弧度，[-pi, pi]）。"""
    return math.atan2(p[1] - target[1], p[0] - target[0])


def circular_angle_diff(psi_a: float, psi_b: float) -> float:
    """計算圓周角度最小夾角 |psi_a - psi_b| in [0, pi]。"""
    diff = abs(psi_a - psi_b) % (2.0 * math.pi)
    return min(diff, 2.0 * math.pi - diff)


class CorrelatedObsDeduplicator:
    """以 (node_id, timestamp) 過濾無線重複封包；可選擇是否啟用 8 方位硬去重。"""

    def __init__(self, use_view_dedup: bool = False):
        self.use_view_dedup = use_view_dedup
        self.seen_keys: set[tuple[str, int]] = set()
        self.accepted_views: set[tuple] = set()
        self.accepted_values: list[int] = []
        self.duplicates_filtered = 0
        self.complementary_msgs = 0
        self.conflicting_msgs = 0

    @property
    def has_conflict(self) -> bool:
        return self.conflicting_msgs > 0

    def process(self, msg: exp003.ObservationMsg) -> tuple[str, bool]:
        """過濾重複封包與（可選）視角區段，回傳 (關係類型, 是否進入融合)。"""
        key = (msg.node_id, msg.timestamp)
        if key in self.seen_keys:
            self.duplicates_filtered += 1
            return "duplicate", False
        self.seen_keys.add(key)

        if msg.status == "occluded" or msg.value is None:
            return "occluded", False

        if self.use_view_dedup and msg.view_id in self.accepted_views:
            self.duplicates_filtered += 1
            return "duplicate", False

        if not self.accepted_values or all(v == msg.value for v in self.accepted_values):
            relation = "complementary"
            self.complementary_msgs += 1
        else:
            relation = "conflicting"
            self.conflicting_msgs += 1

        self.accepted_views.add(msg.view_id)
        self.accepted_values.append(msg.value)
        return relation, True


class CorrelatedDynamicEpisode:
    """具連續角度相關誤差場、動態遮擋、封包去重、短期記憶與 Kish 融合之巡檢場景。"""

    def __init__(
        self,
        seed: int,
        gamma_shared: float = 0.8,
        fusion_mode: str = "kish_batch",
        use_view_dedup: bool = False,
        use_memory: bool = True,
        sigma_psi: float = DEFAULT_SIGMA_PSI,
        sigma_t: float = DEFAULT_SIGMA_T,
        cams: list[tuple[int, int]] | None = None,
    ):
        self.gamma_shared = float(gamma_shared)
        self.fusion_mode = fusion_mode
        self.use_memory = use_memory
        self.sigma_psi = float(sigma_psi)
        self.sigma_t = float(sigma_t)

        rng = np.random.default_rng(seed)
        self.net_rng = np.random.default_rng(seed + 100000)
        corr_rng = np.random.default_rng(seed + 200000)

        self.static_grid, default_cams = sim.make_map(rng)
        self.cams = list(default_cams if cams is None else cams)

        free = [
            (x, y)
            for y in range(sim.H_)
            for x in range(sim.W_)
            if not self.static_grid[y, x]
        ]
        self.target = free[int(rng.integers(len(free)))]
        self.pos = free[int(rng.integers(len(free)))]
        self.state = int(rng.integers(2))

        # 動態臨時障礙物排程（沿用 exp003 設計）
        cam_set = set(self.cams)
        candidates = [
            c
            for c in free
            if c != self.target
            and c != self.pos
            and c not in cam_set
            and 1 <= abs(c[0] - self.target[0]) + abs(c[1] - self.target[1]) <= 3
        ]
        self.dyn_schedule: list[tuple[tuple[int, int], int, int]] = []
        if candidates and rng.random() < exp003.P_DYN_EP:
            k_obs = min(len(candidates), int(rng.integers(1, 4)))
            chosen_idx = rng.choice(len(candidates), size=k_obs, replace=False)
            for idx in chosen_idx:
                cell = candidates[int(idx)]
                t_start = 0 if rng.random() < 0.5 else int(rng.integers(1, 10))
                dur = int(rng.integers(8, 18))
                self.dyn_schedule.append((cell, t_start, t_start + dur))

        # 連續角度相關潛在場：3 階傅立葉高斯場，於任意角度皆嚴格服從 N(0, 1)
        std_mode = math.sqrt(1.0 / 3.0)
        self.fourier_a = corr_rng.normal(0.0, std_mode, size=3)
        self.fourier_b = corr_rng.normal(0.0, std_mode, size=3)

        # 各節點獨立噪聲序列：以平穩 AR(1) 模擬緩慢隨時間漂移，任一步皆服從 N(0, 1)
        max_steps = sim.T_LIMIT + 10
        drift_alpha = math.exp(-1.0 / NODE_DRIFT_TAU)
        innov_std = math.sqrt(max(0.0, 1.0 - drift_alpha * drift_alpha))
        self.node_noise: dict[str, list[float]] = {}
        node_ids = ["robot"] + [f"cam_{k}" for k in range(len(self.cams))]
        for nid in node_ids:
            seq = [float(corr_rng.normal(0.0, 1.0))]
            for _ in range(max_steps):
                seq.append(
                    drift_alpha * seq[-1] + innov_std * float(corr_rng.normal(0.0, 1.0))
                )
            self.node_noise[nid] = seq

        self.mem = exp003.ShortTermMemory(ttl=exp003.MEM_TTL)
        self.dedup = CorrelatedObsDeduplicator(use_view_dedup=use_view_dedup)
        self.visited_sectors: set[int] = set()
        self.observed_cells: set[tuple[int, int]] = set()
        self.asked_valid_cams: set[int] = set()
        self.accepted_obs: list[tuple[str, float, int, float]] = []
        self.prev_m_kish = 0.0

        self.logodds = 0.0
        self.t = 0
        self.dist = 0
        self.msgs = 0
        self.dead_end_hits = 0

    def is_dyn_blocked(self, c: tuple[int, int], now: int) -> bool:
        return any(cell == c and t0 <= now < t1 for cell, t0, t1 in self.dyn_schedule)

    def current_grid(self) -> np.ndarray:
        g = self.static_grid.copy()
        for cell, t0, t1 in self.dyn_schedule:
            if t0 <= self.t < t1:
                g[cell[1], cell[0]] = True
        return g

    def _bias_at(self, psi: float) -> float:
        total = 0.0
        for m in range(1, 4):
            total += (
                float(self.fourier_a[m - 1]) * math.cos(m * psi)
                + float(self.fourier_b[m - 1]) * math.sin(m * psi)
            )
        return total

    def _sample_obs(self, psi: float, node_id: str, obs_t: int, acc: float) -> int:
        seq = self.node_noise[node_id]
        idx = min(max(0, obs_t), len(seq) - 1)
        eps_node = seq[idx]
        s_val = (
            math.sqrt(self.gamma_shared) * self._bias_at(psi)
            + math.sqrt(max(0.0, 1.0 - self.gamma_shared)) * eps_node
        )
        u_prob = 0.5 * (1.0 + math.erf(s_val / math.sqrt(2.0)))
        return self.state if u_prob < acc else 1 - self.state

    def kernel_corr(self, psi_a: float, t_a: int, psi_b: float, t_b: int) -> float:
        """計算兩筆觀測之視角-時間核相關度 rho in (0, 1]。"""
        dpsi = circular_angle_diff(psi_a, psi_b)
        dt = abs(t_a - t_b)
        return math.exp(-0.5 * (dpsi / self.sigma_psi) ** 2) * math.exp(
            -0.5 * (dt / self.sigma_t) ** 2
        )

    def max_corr_with(self, psi_cand: float, t_cand: int) -> float:
        """計算候選視角／時間與既有已接受觀測之間的最大核相關度。"""
        if not self.accepted_obs:
            return 0.0
        return max(
            self.kernel_corr(psi_cand, t_cand, psi_j, t_j)
            for (_, psi_j, t_j, _) in self.accepted_obs
        )

    def _fuse_accepted(
        self,
        node_id: str,
        psi: float,
        obs_t: int,
        raw_delta: float,
    ) -> None:
        self.accepted_obs.append((node_id, psi, obs_t, raw_delta))

        if self.fusion_mode == "additive":
            self.logodds += raw_delta
            return

        m = len(self.accepted_obs)
        psis = np.array([o[1] for o in self.accepted_obs], dtype=float)
        ts = np.array([o[2] for o in self.accepted_obs], dtype=float)
        raws = np.array([o[3] for o in self.accepted_obs], dtype=float)

        dpsi = np.abs(psis[:, None] - psis[None, :])
        dpsi = np.minimum(dpsi, 2.0 * math.pi - dpsi)
        dt = ts[:, None] - ts[None, :]
        rho = np.exp(-0.5 * (dpsi / self.sigma_psi) ** 2) * np.exp(
            -0.5 * (dt / self.sigma_t) ** 2
        )

        if self.fusion_mode == "kish_local":
            weights = 1.0 / np.sum(rho, axis=1)
            self.logodds = float(np.sum(weights * raws))
            return

        m_kish = (m * m) / float(np.sum(rho))
        if self.fusion_mode == "kish_batch":
            self.logodds = (m_kish / m) * float(np.sum(raws))
        elif self.fusion_mode == "kish_inc":
            delta_m = max(0.0, m_kish - self.prev_m_kish)
            self.prev_m_kish = m_kish
            self.logodds += delta_m * raw_delta
        else:
            raise ValueError(f"Unknown fusion_mode: {self.fusion_mode}")

    def observe_robot(self, is_initial: bool = False) -> str:
        ok_static, _ = sim.can_see(self.static_grid, self.pos, self.target)
        if not ok_static:
            return "out_of_range"

        ok_cur, d = sim.can_see(self.current_grid(), self.pos, self.target)
        if not ok_cur:
            if not is_initial:
                self.dead_end_hits += 1
            if self.use_memory:
                self.mem.record(
                    ("cell", self.pos[0], self.pos[1]),
                    "view_occluded",
                    "occluded",
                    self.t,
                )
            return "occluded"

        s = exp002.sector_of(self.pos, self.target)
        self.visited_sectors.add(s)
        self.observed_cells.add(self.pos)
        psi = angle_of(self.pos, self.target)
        a = sim.acc_at(d)
        z = self._sample_obs(psi, "robot", self.t, a)
        raw_delta = float(math.log(a / (1.0 - a))) * (1 if z == 1 else -1)

        msg = exp003.ObservationMsg("robot", self.t, ("sector", s), "valid", z, a)
        rel, accept = self.dedup.process(msg)
        if accept:
            self._fuse_accepted("robot", psi, self.t, raw_delta)
        return rel

    def ask(self, k: int) -> str:
        self.t += sim.ASK_TIME
        self.msgs += 1
        cam_pos = self.cams[k]
        ok_static, _ = sim.can_see(self.static_grid, cam_pos, self.target)
        if not ok_static:
            return "out_of_range"

        frame_ts = (self.t // exp003.CAM_REFRESH) * exp003.CAM_REFRESH
        ok_cur, d = sim.can_see(self.current_grid(), cam_pos, self.target)
        if not ok_cur:
            self.dead_end_hits += 1
            msg = exp003.ObservationMsg(
                f"cam_{k}", frame_ts, ("cam", k), "occluded", None, 0.0
            )
            self.dedup.process(msg)
            if self.use_memory:
                self.mem.record(("cam", k), "cam_occluded", "occluded", self.t)
            return "occluded"

        self.asked_valid_cams.add(k)
        psi = angle_of(cam_pos, self.target)
        a = sim.acc_at(d)
        z = self._sample_obs(psi, f"cam_{k}", frame_ts, a)
        raw_delta = float(math.log(a / (1.0 - a))) * (1 if z == 1 else -1)

        packets = [
            exp003.ObservationMsg(f"cam_{k}", frame_ts, ("cam", k), "valid", z, a)
        ]
        if self.net_rng.random() < exp003.P_DUP:
            packets.append(
                exp003.ObservationMsg(f"cam_{k}", frame_ts, ("cam", k), "valid", z, a)
            )

        last_rel = "duplicate"
        for pkt in packets:
            rel, accept = self.dedup.process(pkt)
            if accept:
                self._fuse_accepted(f"cam_{k}", psi, frame_ts, raw_delta)
            last_rel = rel
        return last_rel

    def step_to(self, c: tuple[int, int]) -> bool:
        self.t += 1
        if self.static_grid[c[1], c[0]] or self.is_dyn_blocked(c, self.t):
            self.dead_end_hits += 1
            if self.use_memory:
                self.mem.record(
                    ("cell", c[0], c[1]),
                    "move_blocked",
                    "blocked_obstacle",
                    self.t,
                )
            return False
        self.pos = c
        self.dist += 1
        self.observe_robot(is_initial=False)
        return True

    def prob_1(self) -> float:
        x = max(-500.0, min(500.0, self.logodds))
        return 1.0 / (1.0 + math.exp(-x))

    def conf(self) -> float:
        p1 = self.prob_1()
        return max(p1, 1.0 - p1)

    def done(self) -> bool:
        return self.conf() >= sim.CONF or self.t >= sim.T_LIMIT

    def result(self) -> dict:
        guess = 1 if self.logodds > 0 else 0
        conf_val = self.conf()
        correct = guess == self.state
        ok = correct and self.t <= sim.T_LIMIT
        brier = (conf_val - (1.0 if correct else 0.0)) ** 2
        overconfident_err = (conf_val >= sim.CONF) and (not correct)
        return dict(
            success=ok,
            time=self.t,
            dist=self.dist,
            msgs=self.msgs,
            decided_confident=conf_val >= sim.CONF,
            conf=conf_val,
            correct=correct,
            brier=brier,
            overconfident_err=overconfident_err,
            duplicates_filtered=self.dedup.duplicates_filtered,
            complementary_msgs=self.dedup.complementary_msgs,
            conflicting_msgs=self.dedup.conflicting_msgs,
            dead_end_hits=self.dead_end_hits,
        )


def _plan_path_exp003(
    ep: CorrelatedDynamicEpisode,
    ignore_sectors: bool = False,
) -> tuple[list[tuple[int, int]] | None, int | None]:
    blocked = ep.mem.blocked_cells(ep.t) if ep.use_memory else set()
    occluded = ep.mem.get_occluded_cells(ep.t) if ep.use_memory else set()
    seen = set() if ignore_sectors else ep.visited_sectors
    return exp003.nearest_unseen_viewpoint(
        ep.static_grid,
        ep.pos,
        ep.target,
        seen,
        blocked_move=blocked,
        occluded_cells=occluded,
    )


def _plan_path_kish(
    ep: CorrelatedDynamicEpisode,
    remaining: int,
) -> tuple[float, list[tuple[int, int]]] | None:
    """以 gain_eff - ALPHA * steps 評分所有靜態可視格點，挑出最佳移動目標與路徑。"""
    blocked = ep.mem.blocked_cells(ep.t) if ep.use_memory else set()
    occluded = ep.mem.get_occluded_cells(ep.t) if ep.use_memory else set()
    dist_map, prev_map = exp003.bfs_avoiding(ep.static_grid, ep.pos, blocked)

    best: tuple[float, int, float, tuple[int, int]] | None = None
    for c, steps in dist_map.items():
        if c in occluded:
            continue
        if ep.accepted_obs and c in ep.observed_cells:
            continue
        ok, vd = sim.can_see(ep.static_grid, c, ep.target)
        if not ok:
            continue
        cost_steps = max(1, steps)
        if cost_steps > remaining:
            continue

        psi_cand = angle_of(c, ep.target)
        t_cand = ep.t + cost_steps
        rho_max = ep.max_corr_with(psi_cand, t_cand)
        if ep.accepted_obs and rho_max >= RHO_REDUNDANT:
            continue

        gain_eff = (sim.acc_at(vd) - 0.5) * (1.0 - rho_max)
        score = gain_eff - sim.ALPHA * cost_steps
        cand_key = (score, -cost_steps, -vd, c)
        if best is None or cand_key[:3] > best[:3]:
            best = cand_key

    if best is None:
        return None
    target_cell = best[3]
    path: list[tuple[int, int]] = []
    cur = target_cell
    while cur != ep.pos:
        path.append(cur)
        cur = prev_map[cur]
    path.reverse()
    return best[0], path


def _cams_seeing_static(ep: CorrelatedDynamicEpisode) -> list[int]:
    return [
        k
        for k, c in enumerate(ep.cams)
        if sim.can_see(ep.static_grid, c, ep.target)[0]
    ]


def _run_exp003_planner(
    ep: CorrelatedDynamicEpisode,
    allow_ask: bool,
    ignore_sectors: bool = False,
) -> None:
    while not ep.done():
        remaining = sim.T_LIMIT - ep.t
        if remaining <= 0:
            break
        options: list[tuple[float, str, object]] = []

        if allow_ask:
            occ_cams = ep.mem.occluded_cams(ep.t) if ep.use_memory else set()
            for k in _cams_seeing_static(ep):
                if k in ep.asked_valid_cams or k in occ_cams:
                    continue
                if sim.ASK_TIME > remaining:
                    continue
                d = sim.can_see(ep.static_grid, ep.cams[k], ep.target)[1]
                gain = sim.acc_at(d) - 0.5
                conflict_bonus = 0.02 if ep.dedup.has_conflict and d <= 5.0 else 0.0
                options.append(
                    (
                        gain + conflict_bonus - sim.ALPHA * sim.ASK_TIME - sim.GAMMA,
                        "ask",
                        k,
                    )
                )

        path, steps = _plan_path_exp003(ep, ignore_sectors=ignore_sectors)
        if path is not None and steps is not None:
            cost_steps = max(1, steps)
            if cost_steps <= remaining:
                target_cell = ep.pos if not path else path[-1]
                vd = sim.can_see(ep.static_grid, target_cell, ep.target)[1]
                gain = sim.acc_at(vd) - 0.5
                options.append((gain - sim.ALPHA * cost_steps, "move", path))

        if not options:
            if ep.use_memory and ep.mem.has_active(ep.t):
                ep.t += 1
                ep.mem.prune(ep.t)
                continue
            break

        options.sort(key=lambda o: o[0], reverse=True)
        _, kind, arg = options[0]
        if kind == "ask":
            ep.ask(int(arg))
        else:
            move_path = arg
            if move_path:
                ep.step_to(move_path[0])
            else:
                ep.t += 1
                ep.observe_robot(is_initial=False)


def _run_kish_planner(ep: CorrelatedDynamicEpisode, allow_ask: bool) -> None:
    while not ep.done():
        remaining = sim.T_LIMIT - ep.t
        if remaining <= 0:
            break
        options: list[tuple[float, str, object]] = []

        if allow_ask:
            occ_cams = ep.mem.occluded_cams(ep.t) if ep.use_memory else set()
            for k in _cams_seeing_static(ep):
                if k in ep.asked_valid_cams or k in occ_cams:
                    continue
                if sim.ASK_TIME > remaining:
                    continue
                d = sim.can_see(ep.static_grid, ep.cams[k], ep.target)[1]
                psi_cand = angle_of(ep.cams[k], ep.target)
                t_cand = ep.t + sim.ASK_TIME
                rho_max = ep.max_corr_with(psi_cand, t_cand)
                if ep.accepted_obs and rho_max >= RHO_REDUNDANT:
                    continue
                gain_eff = (sim.acc_at(d) - 0.5) * (1.0 - rho_max)
                score = gain_eff - sim.ALPHA * sim.ASK_TIME - sim.GAMMA
                options.append((score, "ask", k))

        move_cand = _plan_path_kish(ep, remaining=remaining)
        if move_cand is not None:
            move_score, move_path = move_cand
            options.append((move_score, "move", move_path))

        if not options:
            if ep.use_memory and ep.mem.has_active(ep.t):
                ep.t += 1
                ep.mem.prune(ep.t)
                continue
            break

        options.sort(key=lambda o: o[0], reverse=True)
        best_score, kind, arg = options[0]
        # 若已有至少一筆觀測，且所有非重疊候選之預期淨收益皆 <= 0，僅在有待過期記憶時等待，否則提早停止
        if allow_ask and ep.accepted_obs and best_score <= 0.0:
            if ep.use_memory and ep.mem.has_active(ep.t):
                ep.t += 1
                ep.mem.prune(ep.t)
                continue
            break

        if kind == "ask":
            ep.ask(int(arg))
        else:
            move_path = arg
            if move_path:
                ep.step_to(move_path[0])
            else:
                ep.t += 1
                ep.observe_robot(is_initial=False)


STRATEGY_CFG: dict[str, tuple[str, bool, str, bool, bool]] = {
    # strategy: (fusion_mode, use_view_dedup, planner_kind, allow_ask, ignore_sectors)
    "move_only_exp003": ("additive", True, "exp003", False, False),
    "move_only_kish": ("kish_batch", False, "kish", False, False),
    "naive": ("additive", False, "exp003", True, True),
    "exp003_hard_sector": ("additive", True, "exp003", True, False),
    "kish_passive": ("kish_batch", False, "exp003", True, False),
    "kish_cost_aware": ("kish_batch", False, "kish", True, False),
    "kish_cost_aware_inc": ("kish_inc", False, "kish", True, False),
    "kish_local_cost_aware": ("kish_local", False, "kish", True, False),
}


def run(
    strategy: str,
    seed: int,
    gamma_shared: float = 0.8,
    sigma_psi: float = DEFAULT_SIGMA_PSI,
    sigma_t: float = DEFAULT_SIGMA_T,
) -> dict:
    """於指定隨機種子與相關強度下執行單一策略。"""
    if strategy not in STRATEGY_CFG:
        raise ValueError(f"Unknown strategy: {strategy}")
    fusion_mode, use_view_dedup, planner_kind, allow_ask, ignore_sectors = STRATEGY_CFG[
        strategy
    ]
    ep = CorrelatedDynamicEpisode(
        seed=seed,
        gamma_shared=gamma_shared,
        fusion_mode=fusion_mode,
        use_view_dedup=use_view_dedup,
        sigma_psi=sigma_psi,
        sigma_t=sigma_t,
    )
    ep.observe_robot(is_initial=True)
    if planner_kind == "exp003":
        _run_exp003_planner(ep, allow_ask=allow_ask, ignore_sectors=ignore_sectors)
    else:
        _run_kish_planner(ep, allow_ask=allow_ask)
    return ep.result()


def compute_ece(confs: list[float], corrects: list[bool], n_bins: int = 10) -> float:
    """計算標準 10-bin Expected Calibration Error (ECE)，分箱區間為 [0.0, 1.0]。"""
    if not confs:
        return 0.0
    n = len(confs)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            idx = [i for i, c in enumerate(confs) if lo <= c <= hi]
        else:
            idx = [i for i, c in enumerate(confs) if lo <= c < hi]
        if not idx:
            continue
        bin_acc = sum(1.0 if corrects[i] else 0.0 for i in idx) / len(idx)
        bin_conf = sum(confs[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def summarize_group(rs: list[dict]) -> dict[str, float]:
    """彙整一組場景結果的任務指標與校準指標。"""
    m = lambda k: float(np.mean([float(r[k]) for r in rs]))
    confs = [float(r["conf"]) for r in rs]
    corrects = [bool(r["correct"]) for r in rs]
    return dict(
        success=m("success"),
        time=m("time"),
        dist=m("dist"),
        msgs=m("msgs"),
        decided_confident=m("decided_confident"),
        ece=compute_ece(confs, corrects, n_bins=10),
        brier=m("brier"),
        overconfident_err=m("overconfident_err"),
        dead_end_hits=m("dead_end_hits"),
    )


def format_gamma_table(rows: list[dict], gamma: float, strat_list: list[str]) -> list[str]:
    lines = [
        "| 策略 | 成功率 | 平均完成時間（步） | 平均移動距離 | 平均求助次數 | 達信心門檻 | ECE | Brier Score | 高信心誤判率 | 死角撞擊數 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in strat_list:
        rs = [
            r
            for r in rows
            if abs(float(r["gamma_shared"]) - gamma) < 1e-9 and r["strategy"] == s
        ]
        st = summarize_group(rs)
        lines.append(
            f"| {s} | {st['success']:.3f} | {st['time']:.1f} | {st['dist']:.1f} | "
            f"{st['msgs']:.2f} | {st['decided_confident']:.3f} | {st['ece']:.4f} | "
            f"{st['brier']:.4f} | {st['overconfident_err']:.4f} | {st['dead_end_hits']:.2f} |"
        )
    return lines


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def run_tuning(gammas: list[float], n_tune: int, out_dir: str) -> None:
    """僅於調參集 (seed = 1000..1000+n_tune-1) 搜尋 (sigma_psi, sigma_t)，不接觸測試集。"""
    tune_rows = []
    for sp in SIGMA_PSI_GRID:
        for st_val in SIGMA_T_GRID:
            agg_ece = []
            agg_brier = []
            agg_decided = []
            agg_success = []
            for g in gammas:
                rs = [
                    run(
                        "kish_cost_aware",
                        seed=TUNE_START_SEED + i,
                        gamma_shared=g,
                        sigma_psi=sp,
                        sigma_t=st_val,
                    )
                    for i in range(n_tune)
                ]
                s = summarize_group(rs)
                agg_ece.append(s["ece"])
                agg_brier.append(s["brier"])
                agg_decided.append(s["decided_confident"])
                agg_success.append(s["success"])
            tune_rows.append(
                dict(
                    sigma_psi_deg=round(math.degrees(sp), 1),
                    sigma_psi=round(sp, 6),
                    sigma_t=st_val,
                    mean_success=float(np.mean(agg_success)),
                    mean_decided=float(np.mean(agg_decided)),
                    mean_ece=float(np.mean(agg_ece)),
                    mean_brier=float(np.mean(agg_brier)),
                )
            )

    eligible = [r for r in tune_rows if r["mean_decided"] >= 0.85]
    pool = eligible if eligible else tune_rows
    best = min(pool, key=lambda r: (r["mean_ece"] + r["mean_brier"], -r["mean_success"]))

    os.makedirs(out_dir, exist_ok=True)
    write_csv(os.path.join(out_dir, "tuning.csv"), tune_rows)

    lines = [
        f"exp006 調參集搜尋（seed = {TUNE_START_SEED}..{TUNE_START_SEED + n_tune - 1}，共 {n_tune} 場景；gammas = {gammas}）",
        "",
        "| sigma_psi (deg) | sigma_t | 平均成功率 | 平均達門檻比例 | 平均 ECE | 平均 Brier |",
        "|---|---|---|---|---|---|",
    ]
    for r in tune_rows:
        st_label = "inf" if r["sigma_t"] >= 1e5 else f"{r['sigma_t']:.1f}"
        lines.append(
            f"| {r['sigma_psi_deg']:.1f} | {st_label} | {r['mean_success']:.3f} | "
            f"{r['mean_decided']:.3f} | {r['mean_ece']:.4f} | {r['mean_brier']:.4f} |"
        )
    best_st = "inf" if best["sigma_t"] >= 1e5 else f"{best['sigma_t']:.1f}"
    lines.extend(
        [
            "",
            f"建議鎖定參數（滿足達門檻 >= 0.85 且最小化 ECE + Brier）：`--sigma-psi {best['sigma_psi']} --sigma-t {best['sigma_t']}`（{best['sigma_psi_deg']:.1f} 度，sigma_t={best_st}）",
        ]
    )
    summary = "\n".join(lines)
    with open(os.path.join(out_dir, "tuning_summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--out", default="results/exp006")
    ap.add_argument("--gammas", nargs="+", type=float, default=list(DEFAULT_GAMMAS))
    ap.add_argument("--sigma-psi", type=float, default=DEFAULT_SIGMA_PSI)
    ap.add_argument("--sigma-t", type=float, default=DEFAULT_SIGMA_T)
    ap.add_argument("--tune", action="store_true", help="僅在調參集 seed=1000..1199 搜尋超參數")
    a = ap.parse_args()

    if a.tune:
        n_tune = 40 if a.quick else TUNE_EPISODES
        run_tuning(a.gammas, n_tune=n_tune, out_dir=a.out)
        return

    n = 50 if a.quick else a.episodes
    rows = []
    for g in a.gammas:
        for s in STRATS:
            for i in range(n):
                r = run(
                    s,
                    seed=i,
                    gamma_shared=g,
                    sigma_psi=a.sigma_psi,
                    sigma_t=a.sigma_t,
                )
                r.update(gamma_shared=g, strategy=s, seed=i)
                rows.append(r)

    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "raw.csv"), rows)

    sigma_deg = math.degrees(a.sigma_psi)
    lines = [
        f"exp006（實驗 A：Kish 有效樣本數融合）：{n} 個測試場景（seed = 0..{n - 1}，配對比較），"
        f"sigma_psi={sigma_deg:.1f} 度（{a.sigma_psi:.4f} rad），sigma_t={a.sigma_t:.1f} 步，時間上限 {sim.T_LIMIT} 步",
        "",
    ]
    for g in a.gammas:
        lines.append(f"### gamma_shared = {g:.2f}")
        lines.append("")
        lines.extend(format_gamma_table(rows, g, STRATS))
        lines.append("")

    summary = "\n".join(lines).rstrip()
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
