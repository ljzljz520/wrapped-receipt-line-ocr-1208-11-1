"""命令行入口：跑全部切批方案、核对并导出可追溯报告。"""
from __future__ import annotations

import json

from . import config
from .pipeline import build_schemes, run_scheme, export_report


def main() -> int:
    results = []
    for scheme in build_schemes():
        result = run_scheme(scheme)
        results.append(result)
        print(f"[方案 {scheme.scheme_id}] {scheme.description}")
        print(f"  批内票数={len(scheme.order)} 核对={json.dumps(result.reconciliation, ensure_ascii=False)}")
        print(f"  补图隔离={json.dumps(result.patch_isolation, ensure_ascii=False)}")
        if not result.reconciliation["cent_exact"] or not result.patch_isolation.get("ok", False):
            return 1
    out = config.DATA_DIR / "runs" / "reconciliation.json"
    export_report(results, out)
    print(f"已导出可追溯报告：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
