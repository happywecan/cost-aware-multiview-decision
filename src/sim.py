"""exp001: 格子地圖倉儲巡檢 — 判斷、移動或求助的策略比較 (toy model)

場景：20x12 格子地圖，有貨架遮擋。巡檢車要在時間上限內判斷某個目標格的狀態（0/1）。
  - 觀測：有視線 (line of sight) 且距離 <= R 才看得到，正確率隨距離下降。
  - 固定攝影機：位置固定，向它求助要付通訊時間；它也可能被貨架擋住。
  - 用貝氏後驗累積多次觀測，信心 >= CONF 才做出判斷；時間到則用當下最可能的狀態。

策略：
  solo        不移動、不求助，只用起點的觀測
  move_only   走最短路徑到能看到目標的位置（不求助）
  ask_all     一開始向所有攝影機求助，不夠再移動
  ask_one     向一台「地圖上看得到目標」的攝影機求助，不夠再移動
  cost_aware  每一步比較「判斷 / 移動 / 求助第 k 台」的預期收益減去時間與通訊成本

這是研究計畫第一、二學期原型的最小版本；短期記憶與觀測去重模組見 AGENTS.md 任務 T3。

用法：
  python src/sim.py            # 輸出到 results/exp001/
  python src/sim.py --quick
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import deque

import numpy as np

W_, H_ = 20, 12
R = 7                 # 視距
CONF = 0.95           # 判斷所需信心
T_LIMIT = 40          # 時間上限（步）
ASK_TIME = 2          # 向一台攝影機求助的往返時間（步）
ALPHA, GAMMA = 0.01, 0.005   # cost_aware 的時間、通訊權重


def acc_at(dist):
    return float(np.clip(0.95 - 0.04 * dist, 0.6, 0.95))


def make_map(rng):
    grid = np.zeros((H_, W_), dtype=bool)          # True = 貨架
    for x in range(3, W_ - 2, 4):                  # 直向貨架排，中間留走道
        for y in range(1, H_ - 1):
            if y not in (H_ // 2,) and rng.random() < 0.85:
                grid[y, x] = True
    cams = [(0, 0), (W_ - 1, 0), (0, H_ - 1), (W_ - 1, H_ - 1), (W_ // 2, 0), (W_ // 2, H_ - 1)]
    return grid, cams


def line_of_sight(grid, a, b):
    (x0, y0), (x1, y1) = a, b
    n = max(abs(x1 - x0), abs(y1 - y0))
    for i in range(1, n):
        x = round(x0 + (x1 - x0) * i / n)
        y = round(y0 + (y1 - y0) * i / n)
        if grid[y, x]:
            return False
    return True


def can_see(grid, p, target):
    d = np.hypot(p[0] - target[0], p[1] - target[1])
    return d <= R and line_of_sight(grid, p, target), d


def bfs(grid, start):
    dist = {start: 0}
    prev = {}
    q = deque([start])
    while q:
        c = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < W_ and 0 <= n[1] < H_ and not grid[n[1], n[0]] and n not in dist:
                dist[n] = dist[c] + 1
                prev[n] = c
                q.append(n)
    return dist, prev


def nearest_viewpoint(grid, start, target):
    dist, prev = bfs(grid, start)
    best = None
    for c, d in dist.items():
        ok, dd = can_see(grid, c, target)
        if ok and (best is None or (d, dd) < best[:2]):
            best = (d, dd, c)
    if best is None:
        return None, None
    path, c = [], best[2]
    while c != start:
        path.append(c)
        c = prev[c]
    return list(reversed(path)), best[0]


class Episode:
    def __init__(self, rng):
        self.rng = rng
        self.grid, self.cams = make_map(rng)
        free = [(x, y) for y in range(H_) for x in range(W_) if not self.grid[y, x]]
        self.target = free[rng.integers(len(free))]
        self.pos = free[rng.integers(len(free))]
        self.state = int(rng.integers(2))
        self.logodds = 0.0
        self.t = self.dist = self.msgs = 0

    def observe_from(self, p):
        ok, d = can_see(self.grid, p, self.target)
        if not ok:
            return False
        a = acc_at(d)
        z = self.state if self.rng.random() < a else 1 - self.state
        self.logodds += np.log(a / (1 - a)) * (1 if z == 1 else -1)
        return True

    def conf(self):
        p1 = 1 / (1 + np.exp(-self.logodds))
        return max(p1, 1 - p1)

    def ask(self, k):
        self.t += ASK_TIME
        self.msgs += 1
        return self.observe_from(self.cams[k])

    def step_to(self, c):
        self.pos = c
        self.t += 1
        self.dist += 1
        self.observe_from(self.pos)

    def done(self):
        return self.conf() >= CONF or self.t >= T_LIMIT

    def result(self):
        guess = 1 if self.logodds > 0 else 0
        ok = (guess == self.state) and self.t <= T_LIMIT
        return dict(success=ok, time=self.t, dist=self.dist, msgs=self.msgs,
                    decided_confident=self.conf() >= CONF)


def walk_until_done(ep):
    while not ep.done():
        path, _ = nearest_viewpoint(ep.grid, ep.pos, ep.target)
        if path is None:
            break
        if not path:                 # 已在可視位置：原地再看一次（耗 1 步）
            ep.t += 1
            ep.observe_from(ep.pos)
            continue
        ep.step_to(path[0])


def cams_seeing(ep):
    return [k for k, c in enumerate(ep.cams) if can_see(ep.grid, c, ep.target)[0]]


def run(strategy, seed):
    ep = Episode(np.random.default_rng(seed))
    ep.observe_from(ep.pos)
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
        vis = cams_seeing(ep)
        if vis:
            k = min(vis, key=lambda k: can_see(ep.grid, ep.cams[k], ep.target)[1])
            ep.ask(k)
        walk_until_done(ep)
    elif strategy == "cost_aware":
        asked = set()
        while not ep.done():
            remaining = T_LIMIT - ep.t
            options = []
            for k in cams_seeing(ep):
                if k in asked or ASK_TIME > remaining:
                    continue
                d = can_see(ep.grid, ep.cams[k], ep.target)[1]
                gain = acc_at(d) - 0.5
                options.append((gain - ALPHA * ASK_TIME - GAMMA, "ask", k))
            path, steps = nearest_viewpoint(ep.grid, ep.pos, ep.target)
            if path is not None and steps is not None and steps + 1 <= remaining:
                vd = 1.0 if not path else can_see(ep.grid, path[-1], ep.target)[1]
                gain = acc_at(vd) - 0.5
                options.append((gain - ALPHA * (steps + 1), "move", path))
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
                    ep.observe_from(ep.pos)
    return ep.result()


STRATS = ["solo", "move_only", "ask_all", "ask_one", "cost_aware"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--out", default="results/exp001")
    a = ap.parse_args()
    n = 50 if a.quick else a.episodes
    rows = []
    for s in STRATS:
        for i in range(n):           # 同一個 seed = 同一張地圖、同一個目標，配對比較
            r = run(s, seed=i)
            r.update(strategy=s, seed=i)
            rows.append(r)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = [f"{n} 個場景（各策略使用相同地圖與目標），時間上限 {T_LIMIT} 步，求助一次 {ASK_TIME} 步", "",
             "| 策略 | 成功率 | 平均完成時間（步） | 平均移動距離 | 平均求助次數 | 時間內達到信心門檻 |",
             "|---|---|---|---|---|---|"]
    for s in STRATS:
        rs = [r for r in rows if r["strategy"] == s]
        m = lambda k: np.mean([float(r[k]) for r in rs])
        lines.append(f"| {s} | {m('success'):.3f} | {m('time'):.1f} | {m('dist'):.1f} | {m('msgs'):.2f} | {m('decided_confident'):.3f} |")
    summary = "\n".join(lines)
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
