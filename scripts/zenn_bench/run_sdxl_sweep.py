"""SDXL の batch / 解像度スイープで attention/VAE slicing のクロスオーバーを実測する。

run_sdxl_bench.py が batch=1・1024固定の「最適化レバー単独適用」を測るのに対し、
本スクリプトは slicing が効き始める点（batch≥N / 高解像度）を実測で特定する。
構成ごとに別プロセスで測る（VRAM累積→WSL sysmem spill 回避 / 既存と同方針）。
batch/解像度を上げると baseline は 16GB を超える。WSLでは OOM せず system memory へ
spill して極端に遅くなる（2stepで25分を実測）ため、構成ごとに warmup を兼ねた 2step
probe で peak_vram を先に確定して親へ通知し（PEAK_PROBE 行）、本計測は親が per-config
timeout で監視する。timeout 超過＝予算超過として over_budget 行を記録する（probe由来の
peak 付き／probe も間に合わない b4 等は peak=null＝>16GBで実用外）。これで「数時間コー
ス」を有界な計測にしつつ全構成の VRAM 知見を取る。

実行（リポジトリルートから・zenn専用venv）:
  ~/zenn/.venv/bin/python scripts/zenn_bench/run_sdxl_sweep.py --smoke  # 疎通(2steps・未追記)
  ~/zenn/.venv/bin/python scripts/zenn_bench/run_sdxl_sweep.py          # 本計測(30steps)→追記
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import date

from measure import append_run, gpu_env_info, record_run
from run_sdxl_bench import DRIVER, PROMPT, SEED, build_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.json")

# slicing のクロスオーバーを見る (batch, 解像度) セル：1024のbatchスイープ＋1536(batch1)。
SWEEP_CELLS = [(1, 1024), (2, 1024), (4, 1024), (1, 1536)]
SWEEP_OPTS = [
    ("none", "baseline"),
    ("attention_slicing", "attn-slicing"),
    ("vae_slicing", "vae-slicing"),
]

SWEEP_TIMEOUT_SEC = 180  # 1構成の本計測の上限秒。超過=16GB予算超過のspillとして打ち切る
# 180sの根拠: 収まる構成の最遅 vae-slicing-b4(build+probe+30step≈112s)に余裕を持たせ、
# spill構成(b2/1536)のprobe(~40-75s)がpeakを出し切る一方、本計測は確実に有界化する。
PROBE_STEPS = 2          # peak_vram確定用の軽い試行（warmup兼用・打ち切り耐性のため先出し）
PEAK_PROBE_PREFIX = "PEAK_PROBE"  # 子→親へ peak を渡す出力行のプレフィックス


def crossover_configs():
    """(optimization × batch × 解像度) のスイープ構成。key で一意選択できる。"""
    cfgs = []
    for opt, short in SWEEP_OPTS:
        for batch, res in SWEEP_CELLS:
            cfgs.append({
                "task": f"sdxl-fp16-{short}-b{batch}-{res}",
                "optimization": opt,
                "batch": batch,
                "resolution": res,
                "key": f"{opt}-b{batch}-{res}",
            })
    return cfgs


def crossover_to_run(key=None):
    """key 指定でその1構成だけ、未指定なら全構成を返す。"""
    cfgs = crossover_configs()
    if key is None:
        return cfgs
    sel = [c for c in cfgs if c["key"] == key]
    if not sel:
        raise SystemExit(
            f"unknown --key {key!r}; valid: {[c['key'] for c in cfgs]}"
        )
    return sel


def sweep_child_argv(python, script, key, smoke):
    """親が構成ごとに spawn する子の argv（key で1構成を指定）。"""
    argv = [python, script, "--key", key]
    if smoke:
        argv.append("--smoke")
    return argv


def parse_peak_probe(text, key):
    """子の出力から `PEAK_PROBE|{key}|{peak_mb}` を探し peak(MB, float)を返す。

    本計測が親の timeout で打ち切られても、probe で先に出した peak をここで拾う。
    行が無い（probe自体が間に合わなかった）場合は None＝>16GBで実用外を表す。
    """
    prefix = f"{PEAK_PROBE_PREFIX}|{key}|"
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(prefix):
            try:
                return float(line[len(prefix):])
            except ValueError:
                return None
    return None


def over_budget_record(cfg, peak_mb, env_info, timeout_sec, steps):
    """timeout で打ち切られた（VRAM予算超過の）構成の記録 dict を組み立てる。

    peak_mb は probe 由来（probe も間に合わなければ None）。wall_sec は None。
    通常の計測行と同じ extra スキーマ（resolution/batch/optimization/key）を保つ。
    """
    res = cfg["resolution"]
    note = (
        f"本計測({steps}steps)が{timeout_sec}sで打ち切り＝16GB予算超過。WSLではOOMせず"
        "system memoryへspillして極端に遅くなる。peak_vram_mbは2-step probe由来"
        "（nullはprobeも未完了＝>16GBで実用外）。"
    )
    source = (
        f"local RTX4070TiS / SDXL-base-1.0 {res}px {steps}steps x{cfg['batch']} / "
        f"fp16 opt={cfg['optimization']} / over budget(>{timeout_sec}s) / driver {DRIVER}"
    )
    return {
        "env": "local-rtx4070tis",
        "task": cfg["task"],
        "wall_sec": None,
        "peak_vram_mb": peak_mb,
        "est_cost_jpy": 0.0,
        "source": source,
        "over_budget": True,
        "note": note,
        **env_info,
        "resolution": f"{res}x{res}",
        "steps": steps,
        "batch": cfg["batch"],
        "optimization": cfg["optimization"],
        "key": cfg["key"],
    }


def build_sweep_runner(pipe, steps, batch, height, width):
    """batch枚を seed固定で生成する runner を返す。"""
    import torch

    def runner():
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        pipe(prompt=PROMPT, num_inference_steps=steps,
             height=height, width=width,
             num_images_per_prompt=batch, generator=gen)

    return runner


def measure_one(cfg, steps, smoke):
    """1構成を現プロセスで測り、smokeでなければ results.json へ追記（worker）。

    まず warmup 兼用の 2step probe で peak_vram を確定し PEAK_PROBE 行で親へ通知する
    （本計測が親の timeout で打ち切られても親が peak を拾えるようにする）。本計測は
    full steps。明示 OOM も一応捕捉（WSLでは通常 spill だが稀な OOM に備える）。
    """
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA不可: SDXL実測にはGPUが必要")
    env_info = gpu_env_info()
    res = cfg["resolution"]
    batch = cfg["batch"]
    source = (
        f"local RTX4070TiS / SDXL-base-1.0 {res}px {steps}steps x{batch} / fp16 "
        f"opt={cfg['optimization']} / 自家GPU(従量=0) / driver {DRIVER} / "
        f"計測=measure.record_run"
    )
    extra = {**env_info, "resolution": f"{res}x{res}", "steps": steps,
             "batch": batch, "optimization": cfg["optimization"], "key": cfg["key"]}
    pipe = build_pipeline(cfg["optimization"])
    # warmup 兼 peak probe: 軽い2stepでpeakを先に確定し親へ通知（打ち切り耐性）。
    # peak_vram はstep数にほぼ非依存ゆえ2stepの値が本計測のpeakとほぼ一致する。
    torch.cuda.reset_peak_memory_stats()
    build_sweep_runner(pipe, PROBE_STEPS, batch, res, res)()
    torch.cuda.synchronize()
    peak_probe = torch.cuda.max_memory_allocated() / (1024 * 1024)
    print(f"{PEAK_PROBE_PREFIX}|{cfg['key']}|{peak_probe}", flush=True)
    # 本計測（full steps）。record_run が peak を測り直す（probeとほぼ一致）。
    try:
        runner = build_sweep_runner(pipe, steps, batch, res, res)
        rec = record_run(
            env="local-rtx4070tis", task=cfg["task"], runner=runner,
            rate_jpy_per_hr=0.0, source=source, extra=extra,
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        rec = {"env": "local-rtx4070tis", "task": cfg["task"], "wall_sec": None,
               "peak_vram_mb": peak_probe, "est_cost_jpy": 0.0, "source": source,
               "oom": True, **extra}
    rec["measured_on"] = date.today().isoformat()
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    if not smoke:
        append_run(rec, path=RESULTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="2stepsで疎通確認のみ（results.jsonへ追記しない）")
    parser.add_argument("--key", default=None,
                        help="単一構成をこのプロセスで測る（親が各構成にspawnする内部用）")
    parser.add_argument("--timeout", type=float, default=SWEEP_TIMEOUT_SEC,
                        help=f"1構成の本計測の上限秒（既定{SWEEP_TIMEOUT_SEC}）。"
                             "超過=16GB予算超過で打ち切りover_budget記録")
    args = parser.parse_args()
    steps = 2 if args.smoke else 30

    if args.key:
        measure_one(crossover_to_run(args.key)[0], steps, args.smoke)
        return

    # parent: 構成ごとに別プロセス＋timeout監視。超過は親が over_budget 行を記録し
    # （probe由来peak付き）スイープを止めない（spillで数時間化する構成を有界化）。
    env_info = gpu_env_info()
    for cfg in crossover_configs():
        argv = sweep_child_argv(sys.executable, os.path.abspath(__file__),
                                cfg["key"], args.smoke)
        print(f"[sweep] {cfg['task']} 計測中（timeout {args.timeout:.0f}s）...", flush=True)
        try:
            cp = subprocess.run(argv, check=False, timeout=args.timeout,
                                capture_output=True, text=True)
            if cp.stdout:
                sys.stdout.write(cp.stdout)
            print(f"[sweep] {cfg['task']} 完了 (rc={cp.returncode})", flush=True)
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout or ""
            if isinstance(out, bytes):
                out = out.decode("utf-8", "replace")
            if out:
                sys.stdout.write(out)
            peak = parse_peak_probe(out, cfg["key"])
            rec = over_budget_record(cfg, peak, env_info, args.timeout, steps)
            rec["measured_on"] = date.today().isoformat()
            print(f"[sweep] {cfg['task']} 予算超過で打ち切り "
                  f"(>{args.timeout:.0f}s, peak={peak})", flush=True)
            print(json.dumps(rec, ensure_ascii=False, indent=2))
            if not args.smoke:
                append_run(rec, path=RESULTS)
    print("smoke OK（各構成を独立プロセスで実行・未追記）"
          if args.smoke else f"-> {RESULTS}")


if __name__ == "__main__":
    main()
