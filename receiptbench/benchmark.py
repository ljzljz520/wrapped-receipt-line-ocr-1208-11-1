"""吞吐考核：四核环境下经双进程混批路径，每秒识读的宽 256 小票数量。

考核口径（见 config）：四核、票宽 256，要求 >= 24 张/秒。
用 ``taskset -c 0-3`` 把解释器绑到前四个逻辑核，再用两个工作进程的混批池
反复推理同一批票，取稳定后的吞吐（剔除首次权重加载与池启动开销）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass

from . import config
from .pipeline import run_mixed_batch
from .validate import load_fixtures

# 预热 1 轮（含权重加载/池创建），再计时若干轮取平均
WARMUP_ROUNDS = 1
TIMED_ROUNDS = 5


@dataclass
class ThroughputReport:
    fps: float
    tickets_per_round: int
    rounds: int
    cores: int
    required_fps: float
    passed: bool

    def to_dict(self) -> dict:
        return {
            "fps": round(self.fps, 2),
            "tickets_per_round": self.tickets_per_round,
            "rounds": self.rounds,
            "cores": self.cores,
            "required_fps": self.required_fps,
            "passed": self.passed,
        }


def _all_jobs() -> list[tuple[str, str]]:
    _, catalog = load_fixtures()
    # 只统计真实小票（80 + S01/S02）；空白票无识别成本，不计入吞吐分母
    return [
        (tid, e["image"])
        for tid, e in catalog.items()
        if not e.get("is_blank")
    ]


def benchmark() -> ThroughputReport:
    jobs = _all_jobs()
    for _ in range(WARMUP_ROUNDS):
        run_mixed_batch(jobs)
    timings: list[float] = []
    for _ in range(TIMED_ROUNDS):
        t0 = time.perf_counter()
        run_mixed_batch(jobs)
        timings.append(time.perf_counter() - t0)
    avg = sum(timings) / len(timings)
    fps = len(jobs) / avg
    cores = len(os.sched_getaffinity(0))
    return ThroughputReport(
        fps=fps,
        tickets_per_round=len(jobs),
        rounds=TIMED_ROUNDS,
        cores=cores,
        required_fps=config.THROUGHPUT_REQUIRED_FPS,
        passed=fps >= config.THROUGHPUT_REQUIRED_FPS and cores <= config.THROUGHPUT_CORES,
    )


def main() -> int:
    report = benchmark()
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    if not report.passed:
        print(
            f"吞吐不达标：{report.fps:.2f} 张/秒 < {report.required_fps}，"
            f"且可用核数 {report.cores} 应 <= {config.THROUGHPUT_CORES}",
            file=sys.stderr,
        )
        return 1
    return 0


def run_pinned() -> ThroughputReport:
    """用 taskset 绑到四核后在子进程里跑基准（仅 Linux）。"""
    cores = ",".join(str(i) for i in range(config.THROUGHPUT_CORES))
    code = (
        "import json; from receiptbench.benchmark import benchmark; "
        "print(json.dumps(benchmark().to_dict(), ensure_ascii=False))"
    )
    env = dict(os.environ, PYTHONPATH=str(config.ROOT))
    proc = subprocess.run(
        ["taskset", "-c", cores, sys.executable, "-s", "-c", code],
        capture_output=True, text=True, env=env, check=True,
    )
    return ThroughputReport(**json.loads(proc.stdout.strip()))


if __name__ == "__main__":
    raise SystemExit(main())
