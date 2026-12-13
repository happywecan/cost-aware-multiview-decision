"""exp003: 觀測去重與短期記憶模組（含動態臨時障礙物遮擋）

在 exp002（固定視角偏誤）的基礎上，實作研究計畫的兩個核心模組：
  1. 觀測去重模組 (ObservationDeduplicator)：
     - 以 (node_id, timestamp) 過濾無線重傳或快取重複訊息；並抑制未變動視角之重複累加。
     - 區分互補 (complementary) 與衝突 (conflicting) 回報。
  2. 具 TTL 有效期限的短期記憶模組 (ShortTermMemory)：
     - 記錄「位置區域—失敗動作—觀測結果」，避免環境未變時反覆進入同一個死角／遮擋區。
     - 超過 TTL 後自動過期，使障礙物移開後能重新評估該路徑或視角。
  3. 動態遮擋環境：目標附近出現 1~3 個臨時障礙物（具持續時間區間），會阻擋移動或視線。

用法：
  python src/exp003.py            # 輸出到 results/exp003/
  python src/exp003.py --quick
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from collections import deque
from dataclasses import dataclass

import numpy as np

try:
    from src import exp002, sim
except ImportError:
    import exp002
    import sim

MEM_TTL = 10      # 短期記憶有效期限（步）
CAM_REFRESH = 3   # 攝影機快取畫面更新週期（步）
P_DUP = 0.35      # 無線通道產生重複封包的機率
P_DYN_EP = 0.85   # 場景出現目標旁臨時障礙物的機率
STRATS = list(sim.STRATS)


@dataclass
class ObservationMsg:
    """跨節點傳輸的觀測訊息格式。"""

    node_id: str
    timestamp: int
    view_id: tuple
    status: str       # "valid" | "occluded"
    value: int | None
    acc: float


@dataclass
class MemoryEntry:
    """短期記憶項目：記錄位置區域、失敗動作、觀測結果與過期時間。"""

    region: tuple
    failed_action: str
    obs_result: str
    created_at: int
    expires_at: int


class ShortTermMemory:
    """具有效期限（TTL）的環境回饋短期記憶。"""

    def __init__(self, ttl: int = MEM_TTL):
        self.ttl = ttl
        self.entries: list[MemoryEntry] = []

    def prune(self, now: int) -> None:
        self.entries = [e for e in self.entries if e.expires_at > now]

    def record(
        self,
        region: tuple,
        failed_action: str,
        obs_result: str,
        now: int,
        ttl: int | None = None,
    ) -> None:
        self.prune(now)
        exp_t = now + (self.ttl if ttl is None else ttl)
        for i, e in enumerate(self.entries):
            if e.region == region and e.failed_action == failed_action:
                self.entries[i] = MemoryEntry(region, failed_action, obs_result, now, exp_t)
                return
        self.entries.append(MemoryEntry(region, failed_action, obs_result, now, exp_t))

    def has_active(self, now: int) -> bool:
        self.prune(now)
        return len(self.entries) > 0

    def blocked_cells(self, now: int) -> set[tuple[int, int]]:
        self.prune(now)
        return {
            (e.region[1], e.region[2])
            for e in self.entries
            if e.failed_action == "move_blocked" and len(e.region) == 3
        }

    def get_occluded_cells(self, now: int) -> set[tuple[int, int]]:
        self.prune(now)
        return {
            (e.region[1], e.region[2])
            for e in self.entries
            if e.failed_action == "view_occluded" and len(e.region) == 3
        }

    def occluded_cams(self, now: int) -> set[int]:
        self.prune(now)
        return {
            e.region[1]
            for e in self.entries
            if e.failed_action == "cam_occluded" and len(e.region) == 2
        }


class ObservationDeduplicator:
    """以 (node_id, timestamp) 過濾重複訊息，並區分互補與衝突回報。"""

    def __init__(self):
        self.seen_keys: set[tuple[str, int]] = set()
        self.accepted_views: dict[tuple, int] = {}
        self.duplicates_filtered = 0
        self.complementary_msgs = 0
        self.conflicting_msgs = 0

    @property
    def has_conflict(self) -> bool:
        return self.conflicting_msgs > 0

    def process(self, msg: ObservationMsg, use_dedup: bool = True) -> tuple[str, bool]:
        """回傳 (關係類型, 是否應更新貝氏後驗)。"""
        key = (msg.node_id, msg.timestamp)
        if use_dedup and key in self.seen_keys:
            self.duplicates_filtered += 1
            return "duplicate", False
        self.seen_keys.add(key)

        if msg.status == "occluded" or msg.value is None:
            return "occluded", False

        if use_dedup and msg.view_id in self.accepted_views:
            self.duplicates_filtered += 1
            return "duplicate", False

        prior_vals = list(self.accepted_views.values())
        if not prior_vals or all(v == msg.value for v in prior_vals):
            relation = "complementary"
            self.complementary_msgs += 1
        else:
            relation = "conflicting"
            self.conflicting_msgs += 1

        self.accepted_views[msg.view_id] = msg.value
        return relation, True


def bfs_avoiding(
    static_grid: np.ndarray,
    start: tuple[int, int],
    blocked: set[tuple[int, int]],
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]:
    """在靜態地圖上進行 BFS，並避開記憶中已知被臨時阻擋的格子。"""
    dist = {start: 0}
    prev = {}
    q = deque([start])
    while q:
        c = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if (
                0 <= n[0] < sim.W_
                and 0 <= n[1] < sim.H_
                and not static_grid[n[1], n[0]]
                and n not in blocked
                and n not in dist
            ):
                dist[n] = dist[c] + 1
                prev[n] = c
                q.append(n)
    return dist, prev


def nearest_unseen_viewpoint(
    static_grid: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    seen_sectors: set[int],
    blocked_move: set[tuple[int, int]] | None = None,
    occluded_cells: set[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]] | None, int | None]:
    """規劃前往尚未看過的視角區段路徑，避開短期記憶中的死角與遮擋位置。"""
    blocked_move = blocked_move or set()
    occluded_cells = occluded_cells or set()
    dist, prev = bfs_avoiding(static_grid, start, blocked_move)
    best = None
    for c, d in dist.items():
        if c in occluded_cells:
            continue
        if exp002.sector_of(c, target) in seen_sectors:
            continue
        ok, dd = sim.can_see(static_grid, c, target)
        if ok and (best is None or (d, dd) < best[:2]):
            best = (d, dd, c)
    if best is None:
        return None, None
    path, c = [], best[2]
    while c != start:
        path.append(c)
        c = prev[c]
    return list(reversed(path)), best[0]


class DynamicEpisode:
    """支援動態臨時障礙物、視角偏誤、去重與短期記憶的巡檢場景。"""

    def __init__(
        self,
        seed: int,
        cams: list[tuple[int, int]] | None = None,
        use_memory: bool = True,
        use_dedup: bool = True,
    ):
        rng = np.random.default_rng(seed)
        self.net_rng = np.random.default_rng(seed + 100000)
        self.static_grid, default_cams = sim.make_map(rng)
        self.cams = list(default_cams if cams is None else cams)
        self.use_memory = use_memory
        self.use_dedup = use_dedup

        free = [
            (x, y)
            for y in range(sim.H_)
            for x in range(sim.W_)
            if not self.static_grid[y, x]
        ]
        self.target = free[int(rng.integers(len(free)))]
        self.pos = free[int(rng.integers(len(free)))]
        self.state = int(rng.integers(2))

        self.sector_u = [float(rng.random()) for _ in range(exp002.N_SECTORS)]
        self.cam_u = [float(rng.random()) for _ in range(len(self.cams))]

        # 在目標周圍產生臨時動態障礙物排程：[(cell, t_start, t_end), ...]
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
        if candidates and rng.random() < P_DYN_EP:
            k_obs = min(len(candidates), int(rng.integers(1, 4)))
            chosen_idx = rng.choice(len(candidates), size=k_obs, replace=False)
            for idx in chosen_idx:
                cell = candidates[int(idx)]
                t_start = 0 if rng.random() < 0.5 else int(rng.integers(1, 10))
                dur = int(rng.integers(8, 18))
                self.dyn_schedule.append((cell, t_start, t_start + dur))

        self.mem = ShortTermMemory(ttl=MEM_TTL)
        self.dedup = ObservationDeduplicator()
        self.visited_sectors: set[int] = set()
        self.asked_valid_cams: set[int] = set()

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
        a = sim.acc_at(d)
        z = self.state if self.sector_u[s] < a else 1 - self.state
        msg = ObservationMsg("robot", self.t, ("sector", s), "valid", z, a)
        rel, accept = self.dedup.process(msg, use_dedup=self.use_dedup)
        if accept:
            self.logodds += float(np.log(a / (1.0 - a))) * (1 if z == 1 else -1)
        return rel

    def ask(self, k: int) -> str:
        self.t += sim.ASK_TIME
        self.msgs += 1
        cam_pos = self.cams[k]
        ok_static, _ = sim.can_see(self.static_grid, cam_pos, self.target)
        if not ok_static:
            return "out_of_range"

        frame_ts = (self.t // CAM_REFRESH) * CAM_REFRESH
        ok_cur, d = sim.can_see(self.current_grid(), cam_pos, self.target)
        if not ok_cur:
            self.dead_end_hits += 1
            msg = ObservationMsg(f"cam_{k}", frame_ts, ("cam", k), "occluded", None, 0.0)
            self.dedup.process(msg, use_dedup=self.use_dedup)
            if self.use_memory:
                self.mem.record(("cam", k), "cam_occluded", "occluded", self.t)
            return "occluded"

        self.asked_valid_cams.add(k)
        a = sim.acc_at(d)
        z = self.state if self.cam_u[k] < a else 1 - self.state
        packets = [ObservationMsg(f"cam_{k}", frame_ts, ("cam", k), "valid", z, a)]
        if self.net_rng.random() < P_DUP:
            packets.append(
                ObservationMsg(f"cam_{k}", frame_ts, ("cam", k), "valid", z, a)
            )

        last_rel = "duplicate"
        for pkt in packets:
            rel, accept = self.dedup.process(pkt, use_dedup=self.use_dedup)
            if accept:
                self.logodds += float(np.log(a / (1.0 - a))) * (1 if z == 1 else -1)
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

    def conf(self) -> float:
        x = max(-500.0, min(500.0, self.logodds))
        p1 = 1.0 / (1.0 + math.exp(-x))
        return max(p1, 1.0 - p1)

    def done(self) -> bool:
        return self.conf() >= sim.CONF or self.t >= sim.T_LIMIT

    def result(self) -> dict:
        guess = 1 if self.logodds > 0 else 0
        ok = (guess == self.state) and self.t <= sim.T_LIMIT
        return dict(
            success=ok,
            time=self.t,
            dist=self.dist,
            msgs=self.msgs,
            decided_confident=self.conf() >= sim.CONF,
            duplicates_filtered=self.dedup.duplicates_filtered,
            complementary_msgs=self.dedup.complementary_msgs,
            conflicting_msgs=self.dedup.conflicting_msgs,
            dead_end_hits=self.dead_end_hits,
        )


def _plan_path(ep: DynamicEpisode) -> tuple[list[tuple[int, int]] | None, int | None]:
    blocked = ep.mem.blocked_cells(ep.t) if ep.use_memory else set()
    occluded = ep.mem.get_occluded_cells(ep.t) if ep.use_memory else set()
    return nearest_unseen_viewpoint(
        ep.static_grid,
        ep.pos,
        ep.target,
        ep.visited_sectors,
        blocked_move=blocked,
        occluded_cells=occluded,
    )


def walk_until_done(ep: DynamicEpisode) -> None:
    while not ep.done():
        path, _ = _plan_path(ep)
        if path is None:
            if ep.use_memory and ep.mem.has_active(ep.t):
                ep.t += 1
                ep.mem.prune(ep.t)
                continue
            break
        if not path:
            ep.t += 1
            ep.observe_robot(is_initial=False)
            continue
        ep.step_to(path[0])


def cams_seeing_static(ep: DynamicEpisode) -> list[int]:
    return [
        k
        for k, c in enumerate(ep.cams)
        if sim.can_see(ep.static_grid, c, ep.target)[0]
    ]


def run(
    strategy: str,
    seed: int,
    cams: list[tuple[int, int]] | None = None,
    use_memory: bool = True,
    use_dedup: bool = True,
) -> dict:
    ep = DynamicEpisode(
        seed=seed,
        cams=cams,
        use_memory=use_memory,
        use_dedup=use_dedup,
    )
    ep.observe_robot(is_initial=True)

    if strategy == "solo":
        ep.t += 1
    elif strategy == "move_only":
        walk_until_done(ep)
    elif strategy == "ask_all":
        for k in range(len(ep.cams)):
            if ep.done():
                break
            ep.ask(k)
        walk_until_done(ep)
    elif strategy == "ask_one":
        vis = cams_seeing_static(ep)
        if vis:
            k = min(
                vis,
                key=lambda idx: sim.can_see(ep.static_grid, ep.cams[idx], ep.target)[1],
            )
            ep.ask(k)
        walk_until_done(ep)
    elif strategy == "cost_aware":
        while not ep.done():
            remaining = sim.T_LIMIT - ep.t
            options = []
            occ_cams = ep.mem.occluded_cams(ep.t) if ep.use_memory else set()
            for k in cams_seeing_static(ep):
                if k in ep.asked_valid_cams or k in occ_cams:
                    continue
                if sim.ASK_TIME > remaining:
                    continue
                d = sim.can_see(ep.static_grid, ep.cams[k], ep.target)[1]
                gain = sim.acc_at(d) - 0.5
                # 若已出現衝突回報，微幅提高對遠距高準確度獨立攝影機的探索傾向
                conflict_bonus = 0.02 if ep.dedup.has_conflict and d <= 5.0 else 0.0
                options.append(
                    (gain + conflict_bonus - sim.ALPHA * sim.ASK_TIME - sim.GAMMA, "ask", k)
                )

            path, steps = _plan_path(ep)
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
                ep.ask(arg)
            else:
                if arg:
                    ep.step_to(arg[0])
                else:
                    ep.t += 1
                    ep.observe_robot(is_initial=False)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return ep.result()


def format_table(rows: list[dict], strat_list: list[str]) -> list[str]:
    lines = [
        "| 策略 | 成功率 | 平均完成時間（步） | 平均移動距離 | 平均求助次數 | 時間內達門檻 | 去重數 | 互補／衝突數 | 死角撞擊數 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in strat_list:
        rs = [r for r in rows if r["strategy"] == s]
        m = lambda k: float(np.mean([float(r[k]) for r in rs]))
        lines.append(
            f"| {s} | {m('success'):.3f} | {m('time'):.1f} | {m('dist'):.1f} | {m('msgs'):.2f} | "
            f"{m('decided_confident'):.3f} | {m('duplicates_filtered'):.2f} | "
            f"{m('complementary_msgs'):.2f} / {m('conflicting_msgs'):.2f} | {m('dead_end_hits'):.2f} |"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--out", default="results/exp003")
    a = ap.parse_args()
    n = 50 if a.quick else a.episodes

    rows = []
    for s in STRATS:
        for i in range(n):
            r = run(s, seed=i)
            r.update(strategy=s, seed=i)
            rows.append(r)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "raw.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = [
        f"exp003：{n} 個場景（動態臨時障礙物 + 視角偏誤 + 觀測去重 + TTL={MEM_TTL} 短期記憶），時間上限 {sim.T_LIMIT} 步",
        "",
        *format_table(rows, STRATS),
    ]
    summary = "\n".join(lines)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
