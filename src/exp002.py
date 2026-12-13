"""exp002: 修正「重複觀測互相獨立」假設 — 視角偏誤與視角去重複實驗

相較於 exp001 (src/sim.py)，本實驗修正以下假設：
  1. 環境端：每個（視角方向區段, 目標）與每個（固定攝影機, 目標）在每個場景都有固定的
     潛在「視角偏誤」隨機數；同一個視角方向再看幾次，只會重複同樣的觀測結果（對或錯）。
  2. 決策端：
     - 主實驗（五種策略）：同一視角不重複累加 log-odds，必須移動到「尚未看過的視角區段」
       或向「尚未詢問的攝影機」求助，才能獲得獨立資訊。
     - 對照組（未修正決策端）：保留 exp001 原地重複累加的行為，驗證忽略視角相關性時
       為何會產生「高信心誤判」。

用法：
  python src/exp002.py            # 輸出到 results/exp002/
  python src/exp002.py --quick
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

try:
    from src import sim
except ImportError:
    import sim

N_SECTORS = 8  # 將目標周圍 360 度切分為 8 個視角區段（每段 45 度）
STRATS = list(sim.STRATS)
NAIVE_STRATS = ["move_only_naive", "cost_aware_naive"]


def sector_of(p: tuple[int, int], target: tuple[int, int]) -> int:
    """計算觀測點 p 相對於目標 target 所在的角度區段 (0..N_SECTORS-1)。"""
    angle = math.atan2(p[1] - target[1], p[0] - target[0])
    return int(((angle + math.pi) / (2.0 * math.pi)) * N_SECTORS) % N_SECTORS


def nearest_unseen_viewpoint(
    grid: np.ndarray,
    start: tuple[int, int],
    target: tuple[int, int],
    seen_sectors: set[int],
) -> tuple[list[tuple[int, int]] | None, int | None]:
    """尋找離 start 最近、能看到 target、且屬於尚未觀測視角區段的格子路徑。"""
    dist, prev = sim.bfs(grid, start)
    best = None
    for c, d in dist.items():
        if sector_of(c, target) in seen_sectors:
            continue
        ok, dd = sim.can_see(grid, c, target)
        if ok and (best is None or (d, dd) < best[:2]):
            best = (d, dd, c)
    if best is None:
        return None, None
    path, c = [], best[2]
    while c != start:
        path.append(c)
        c = prev[c]
    return list(reversed(path)), best[0]


class CorrelatedEpisode:
    """具有固定視角偏誤（同視角重複觀測完全相關）的巡檢場景。"""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.grid, self.cams = sim.make_map(rng)
        free = [
            (x, y)
            for y in range(sim.H_)
            for x in range(sim.W_)
            if not self.grid[y, x]
        ]
        self.target = free[int(rng.integers(len(free)))]
        self.pos = free[int(rng.integers(len(free)))]
        self.state = int(rng.integers(2))

        # 預先為每個視角區段與每台攝影機抽取固定偏誤門檻，確保各策略在同一 seed 下完全配對
        self.sector_u = [float(rng.random()) for _ in range(N_SECTORS)]
        self.cam_u = [float(rng.random()) for _ in range(len(self.cams))]

        self.observed_views: set[tuple] = set()
        self.logodds = 0.0
        self.t = 0
        self.dist = 0
        self.msgs = 0

    def _observe_view(
        self,
        p: tuple[int, int],
        view_id: tuple,
        u_val: float,
        naive_repeat: bool = False,
    ) -> bool:
        ok, d = sim.can_see(self.grid, p, self.target)
        if not ok:
            return False
        if (not naive_repeat) and (view_id in self.observed_views):
            # 同一視角的重複觀測不提供獨立資訊，不重複更新 log-odds
            return True
        self.observed_views.add(view_id)
        a = sim.acc_at(d)
        z = self.state if u_val < a else 1 - self.state
        self.logodds += float(np.log(a / (1.0 - a))) * (1 if z == 1 else -1)
        return True

    def observe_robot(self, naive_repeat: bool = False) -> bool:
        s = sector_of(self.pos, self.target)
        return self._observe_view(
            self.pos, ("sector", s), self.sector_u[s], naive_repeat=naive_repeat
        )

    def ask(self, k: int, naive_repeat: bool = False) -> bool:
        self.t += sim.ASK_TIME
        self.msgs += 1
        return self._observe_view(
            self.cams[k], ("cam", k), self.cam_u[k], naive_repeat=naive_repeat
        )

    def step_to(self, c: tuple[int, int], naive_repeat: bool = False) -> None:
        self.pos = c
        self.t += 1
        self.dist += 1
        self.observe_robot(naive_repeat=naive_repeat)

    def seen_sectors(self) -> set[int]:
        return {v[1] for v in self.observed_views if v[0] == "sector"}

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
        )


def walk_until_unseen_done(ep: CorrelatedEpisode) -> None:
    """持續移動到尚未觀測過的視角區段，直到信心達標、超時或無新視角可看。"""
    while not ep.done():
        path, _ = nearest_unseen_viewpoint(
            ep.grid, ep.pos, ep.target, ep.seen_sectors()
        )
        if path is None:
            break
        if not path:
            ep.t += 1
            ep.observe_robot()
            continue
        ep.step_to(path[0])


def walk_naive_done(ep: CorrelatedEpisode) -> None:
    """對照組：沿用 exp001 原地重複觀測，且誤將相關觀測當作獨立證據累加。"""
    while not ep.done():
        path, _ = sim.nearest_viewpoint(ep.grid, ep.pos, ep.target)
        if path is None:
            break
        if not path:
            ep.t += 1
            ep.observe_robot(naive_repeat=True)
            continue
        ep.step_to(path[0], naive_repeat=True)


def cams_seeing(ep: CorrelatedEpisode) -> list[int]:
    return [k for k, c in enumerate(ep.cams) if sim.can_see(ep.grid, c, ep.target)[0]]


def run(strategy: str, seed: int) -> dict:
    ep = CorrelatedEpisode(seed=seed)
    ep.observe_robot(naive_repeat=(strategy in NAIVE_STRATS))

    if strategy == "solo":
        ep.t += 1
    elif strategy == "move_only":
        walk_until_unseen_done(ep)
    elif strategy == "ask_all":
        for k in range(len(ep.cams)):
            if ep.done():
                break
            ep.ask(k)
        walk_until_unseen_done(ep)
    elif strategy == "ask_one":
        vis = cams_seeing(ep)
        if vis:
            k = min(vis, key=lambda idx: sim.can_see(ep.grid, ep.cams[idx], ep.target)[1])
            ep.ask(k)
        walk_until_unseen_done(ep)
    elif strategy == "cost_aware":
        asked = set()
        while not ep.done():
            remaining = sim.T_LIMIT - ep.t
            options = []
            for k in cams_seeing(ep):
                if k in asked or sim.ASK_TIME > remaining:
                    continue
                d = sim.can_see(ep.grid, ep.cams[k], ep.target)[1]
                gain = sim.acc_at(d) - 0.5
                options.append((gain - sim.ALPHA * sim.ASK_TIME - sim.GAMMA, "ask", k))

            path, steps = nearest_unseen_viewpoint(
                ep.grid, ep.pos, ep.target, ep.seen_sectors()
            )
            if path is not None and steps is not None:
                cost_steps = max(1, steps)
                if cost_steps <= remaining:
                    target_cell = ep.pos if not path else path[-1]
                    vd = sim.can_see(ep.grid, target_cell, ep.target)[1]
                    gain = sim.acc_at(vd) - 0.5
                    options.append((gain - sim.ALPHA * cost_steps, "move", path))

            if not options:
                break
            options.sort(key=lambda o: o[0], reverse=True)
            _, kind, arg = options[0]
            if kind == "ask":
                asked.add(arg)
                ep.ask(arg)
            else:
                if arg:
                    ep.step_to(arg[0])
                else:
                    ep.t += 1
                    ep.observe_robot()
    elif strategy == "move_only_naive":
        walk_naive_done(ep)
    elif strategy == "cost_aware_naive":
        asked = set()
        while not ep.done():
            remaining = sim.T_LIMIT - ep.t
            options = []
            for k in cams_seeing(ep):
                if k in asked or sim.ASK_TIME > remaining:
                    continue
                d = sim.can_see(ep.grid, ep.cams[k], ep.target)[1]
                gain = sim.acc_at(d) - 0.5
                options.append((gain - sim.ALPHA * sim.ASK_TIME - sim.GAMMA, "ask", k))

            path, steps = sim.nearest_viewpoint(ep.grid, ep.pos, ep.target)
            if path is not None and steps is not None and steps + 1 <= remaining:
                vd = 1.0 if not path else sim.can_see(ep.grid, path[-1], ep.target)[1]
                gain = sim.acc_at(vd) - 0.5
                options.append((gain - sim.ALPHA * (steps + 1), "move", path))

            if not options:
                break
            options.sort(key=lambda o: o[0], reverse=True)
            _, kind, arg = options[0]
            if kind == "ask":
                asked.add(arg)
                ep.ask(arg, naive_repeat=True)
            else:
                if arg:
                    ep.step_to(arg[0], naive_repeat=True)
                else:
                    ep.t += 1
                    ep.observe_robot(naive_repeat=True)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return ep.result()


def format_table(rows: list[dict], strat_list: list[str]) -> list[str]:
    lines = [
        "| 策略 | 成功率 | 平均完成時間（步） | 平均移動距離 | 平均求助次數 | 時間內達到信心門檻 |",
        "|---|---|---|---|---|---|",
    ]
    for s in strat_list:
        rs = [r for r in rows if r["strategy"] == s]
        m = lambda k: float(np.mean([float(r[k]) for r in rs]))
        lines.append(
            f"| {s} | {m('success'):.3f} | {m('time'):.1f} | {m('dist'):.1f} | {m('msgs'):.2f} | {m('decided_confident'):.3f} |"
        )
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--out", default="results/exp002")
    a = ap.parse_args()
    n = 50 if a.quick else a.episodes

    all_strats = STRATS + NAIVE_STRATS
    rows = []
    for s in all_strats:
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
        f"exp002：{n} 個場景（配對比較，同視角區段 {N_SECTORS} 方位具固定偏誤），時間上限 {sim.T_LIMIT} 步，求助一次 {sim.ASK_TIME} 步",
        "",
        "### 主實驗：修正視角相關性後（不重複累加同視角，需換視角或求助攝影機）",
        "",
        *format_table(rows, STRATS),
        "",
        "### 對照組：決策端未修正（原地重複累加具偏誤之同一視角）",
        "",
        *format_table(rows, NAIVE_STRATS),
    ]
    summary = "\n".join(lines)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
