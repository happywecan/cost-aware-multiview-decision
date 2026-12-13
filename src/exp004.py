"""exp004: 攝影機數量擴展曲線（1、2、4 台）與模組消融實驗

基於 exp003 的動態遮擋環境與「視角偏誤 + 觀測去重 + 短期記憶」架構，進行兩組實驗：
  1. 攝影機數量擴展（1、2、4 台）：
     比較不同攝影機配置下，五種策略的成功率與完成時間變化曲線：
       - 1 台：[(0, 0)]
       - 2 台：[(0, 0), (19, 11)]（對角線配置）
       - 4 台：[(0, 0), (19, 0), (0, 11), (19, 11)]（四角配置）
  2. 消融比較（固定 4 台攝影機，測試 cost_aware 策略）：
     - full：完整系統（啟用短期記憶 + 啟用觀測去重）
     - no_memory：停用短期記憶（僅保留觀測去重）
     - no_dedup：停用觀測去重（僅保留短期記憶）
     - no_memory_no_dedup：同時停用短期記憶與觀測去重

用法：
  python src/exp004.py            # 輸出到 results/exp004/
  python src/exp004.py --quick
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

try:
    from src import exp003, sim
except ImportError:
    import exp003
    import sim

CAM_CONFIGS: dict[int, list[tuple[int, int]]] = {
    1: [(0, 0)],
    2: [(0, 0), (sim.W_ - 1, sim.H_ - 1)],
    4: [(0, 0), (sim.W_ - 1, 0), (0, sim.H_ - 1), (sim.W_ - 1, sim.H_ - 1)],
}

ABLATION_VARIANTS = [
    ("full", True, True),
    ("no_memory", False, True),
    ("no_dedup", True, False),
    ("no_memory_no_dedup", False, False),
]


def run_scaling(n_episodes: int) -> list[dict]:
    rows = []
    for n_cams, cam_list in CAM_CONFIGS.items():
        for s in exp003.STRATS:
            for i in range(n_episodes):
                r = exp003.run(
                    s,
                    seed=i,
                    cams=cam_list,
                    use_memory=True,
                    use_dedup=True,
                )
                r.update(
                    experiment="scaling",
                    n_cams=n_cams,
                    variant="full",
                    use_memory=True,
                    use_dedup=True,
                    strategy=s,
                    seed=i,
                )
                rows.append(r)
    return rows


def run_ablation(n_episodes: int, n_cams: int = 4) -> list[dict]:
    cam_list = CAM_CONFIGS[n_cams]
    rows = []
    for name, use_mem, use_dedup in ABLATION_VARIANTS:
        for i in range(n_episodes):
            r = exp003.run(
                "cost_aware",
                seed=i,
                cams=cam_list,
                use_memory=use_mem,
                use_dedup=use_dedup,
            )
            r.update(
                experiment="ablation",
                n_cams=n_cams,
                variant=name,
                use_memory=use_mem,
                use_dedup=use_dedup,
                strategy="cost_aware",
                seed=i,
            )
            rows.append(r)
    return rows


def format_scaling_table(rows: list[dict]) -> list[str]:
    lines = [
        "| 攝影機數 | 策略 | 成功率 | 平均完成時間（步） | 平均移動距離 | 平均求助次數 | 時間內達門檻 |",
        "|---|---|---|---|---|---|---|",
    ]
    for n_cams in sorted(CAM_CONFIGS.keys()):
        for s in exp003.STRATS:
            rs = [r for r in rows if r["n_cams"] == n_cams and r["strategy"] == s]
            m = lambda k: float(np.mean([float(r[k]) for r in rs]))
            lines.append(
                f"| {n_cams} | {s} | {m('success'):.3f} | {m('time'):.1f} | "
                f"{m('dist'):.1f} | {m('msgs'):.2f} | {m('decided_confident'):.3f} |"
            )
    return lines


def format_ablation_table(rows: list[dict]) -> list[str]:
    lines = [
        "| 變體 | 短期記憶 | 觀測去重 | 成功率 | 平均完成時間（步） | 平均移動距離 | 平均求助次數 | 去重數 | 死角撞擊數 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, use_mem, use_dedup in ABLATION_VARIANTS:
        rs = [r for r in rows if r["variant"] == name]
        m = lambda k: float(np.mean([float(r[k]) for r in rs]))
        mem_mark = "ON" if use_mem else "OFF"
        dedup_mark = "ON" if use_dedup else "OFF"
        lines.append(
            f"| {name} | {mem_mark} | {dedup_mark} | {m('success'):.3f} | {m('time'):.1f} | "
            f"{m('dist'):.1f} | {m('msgs'):.2f} | {m('duplicates_filtered'):.2f} | {m('dead_end_hits'):.2f} |"
        )
    return lines


def write_csv(path: str, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--out", default="results/exp004")
    a = ap.parse_args()
    n = 50 if a.quick else a.episodes

    scaling_rows = run_scaling(n)
    ablation_rows = run_ablation(n, n_cams=4)
    all_rows = scaling_rows + ablation_rows

    os.makedirs(a.out, exist_ok=True)
    write_csv(os.path.join(a.out, "scaling.csv"), scaling_rows)
    write_csv(os.path.join(a.out, "ablation.csv"), ablation_rows)
    write_csv(os.path.join(a.out, "raw.csv"), all_rows)

    lines = [
        f"exp004：{n} 個場景（動態遮擋 + 視角偏誤），時間上限 {sim.T_LIMIT} 步，MEM_TTL={exp003.MEM_TTL}",
        "",
        "### 1. 攝影機數量擴展（1、2、4 台）",
        "",
        *format_scaling_table(scaling_rows),
        "",
        "### 2. 模組消融比較（4 台攝影機，cost_aware 策略）",
        "",
        *format_ablation_table(ablation_rows),
    ]
    summary = "\n".join(lines)
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
