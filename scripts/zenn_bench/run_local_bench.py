"""ローカルGPUで固定タスクを実測し results.json に追記する（Phase2 Task2.1 Step5）。

合成ベンチ（fp16 行列積）で「実測パイプラインの疎通＋実GPU値（time/VRAM）の取得」を
行う最小実測。本（有料章）に SDXL/LLM の実タスク値を載せる際は、同じ record_run の
runner を実タスクに差し替える（返り値スキーマは不変）。

実行: python3 run_local_bench.py
"""
import json
import os
from datetime import date

from measure import append_run, record_run

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.json")


def gpu_matmul_task(n=8192, iters=30):
    """n×n の fp16 行列積を iters 回。VRAMを確保しGPUに負荷をかける固定タスク。"""
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    a = torch.randn(n, n, device=dev, dtype=torch.float16)
    b = torch.randn(n, n, device=dev, dtype=torch.float16)
    c = None
    for _ in range(iters):
        c = a @ b
    return c


def main():
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA 不可。CPUフォールバックで実行（peak_vram_mb=None になる）")

    # ローカル所有GPU＝従量課金なし。電力概算は sources.md 側で別管理し、ここは 0 とする
    # （クラウド比較の基準点。est_cost_jpy はクラウド環境を測るとき意味を持つ）
    source = (
        "local RTX4070TiS / fp16 matmul 8192^2 x30 / 自家GPU(従量課金=0) / "
        "driver 591.86 / 計測=measure.record_run"
    )
    rec = record_run(
        env="local-rtx4070tis",
        task="matmul-fp16-8192-x30",
        runner=gpu_matmul_task,
        rate_jpy_per_hr=0.0,
        source=source,
    )
    rec["measured_on"] = date.today().isoformat()

    append_run(rec, path=RESULTS)
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"-> {RESULTS}")


if __name__ == "__main__":
    main()
