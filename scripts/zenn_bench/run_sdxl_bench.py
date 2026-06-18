"""ローカルGPUで SDXL を実測し results.json に追記する（Phase2 Task2.1）。

最適化レバーをベースラインに対し単独適用した4構成を計測:
  baseline / attention slicing / VAE slicing / model CPU offload。
返り値スキーマは measure.record_run 不変（runner だけ実タスク化）。

実行（リポジトリルートから・zenn専用venvで。依存は ~/.local でなく venv に隔離）:
  ~/zenn/.venv/bin/python scripts/zenn_bench/run_sdxl_bench.py            # 本計測(30steps)→追記
  ~/zenn/.venv/bin/python scripts/zenn_bench/run_sdxl_bench.py --smoke    # 疎通(2steps)→追記しない
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import date

from measure import append_run, child_argv, gpu_env_info, record_run

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results.json")

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
PROMPT = "a photo of an astronaut riding a horse on the moon, highly detailed"
SEED = 1234
DRIVER = "591.86"


def sdxl_configs():
    """SDXL最適化マトリクス（baseline＋各最適化を単独適用・累積しない）。"""
    return [
        {"task": "sdxl-fp16-baseline", "optimization": "none"},
        {"task": "sdxl-fp16-attn-slicing", "optimization": "attention_slicing"},
        {"task": "sdxl-fp16-vae-slicing", "optimization": "vae_slicing"},
        {"task": "sdxl-fp16-model-cpu-offload", "optimization": "model_cpu_offload"},
    ]


def build_pipeline(optimization):
    """構成に応じた SDXL パイプラインを返す（GPU・重み必須）。"""
    import torch
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, use_safetensors=True,
    )
    if optimization == "model_cpu_offload":
        # offload は accelerate がGPU配置を管理するため .to("cuda") しない
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to("cuda")
        if optimization == "attention_slicing":
            pipe.enable_attention_slicing()
        elif optimization == "vae_slicing":
            pipe.enable_vae_slicing()
    return pipe


def make_runner(pipe, steps):
    """seed固定で1枚生成する runner を返す。"""
    import torch

    def runner():
        gen = torch.Generator(device="cuda").manual_seed(SEED)
        pipe(prompt=PROMPT, num_inference_steps=steps,
             height=1024, width=1024, generator=gen)

    return runner


def configs_to_run(only=None):
    """only 指定時はその最適化1構成だけ、未指定なら全構成を返す。"""
    cfgs = sdxl_configs()
    if only is None:
        return cfgs
    sel = [c for c in cfgs if c["optimization"] == only]
    if not sel:
        valid = [c["optimization"] for c in cfgs]
        raise SystemExit(f"unknown --only {only!r}; valid: {valid}")
    return sel


def measure_one(cfg, steps, smoke):
    """1構成を現プロセスで測り、smokeでなければ results.json へ追記する（worker）。"""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA不可: SDXL実測にはGPUが必要")
    env_info = gpu_env_info()
    pipe = build_pipeline(cfg["optimization"])
    runner = make_runner(pipe, steps)
    runner()  # warmup（計測外: 初回確保/コンパイルを除外）
    source = (
        f"local RTX4070TiS / SDXL-base-1.0 1024px {steps}steps x1 / fp16 "
        f"opt={cfg['optimization']} / 自家GPU(従量=0) / driver {DRIVER} / "
        f"計測=measure.record_run"
    )
    rec = record_run(
        env="local-rtx4070tis", task=cfg["task"], runner=runner,
        rate_jpy_per_hr=0.0, source=source,
        extra={**env_info, "resolution": "1024x1024", "steps": steps,
               "batch": 1, "optimization": cfg["optimization"]},
    )
    rec["measured_on"] = date.today().isoformat()
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    if not smoke:
        append_run(rec, path=RESULTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="2stepsで疎通確認のみ（results.jsonへ追記しない）")
    parser.add_argument("--only", default=None,
                        help="単一最適化構成をこのプロセスで測る（親が各構成にspawnする内部用）")
    args = parser.parse_args()
    steps = 2 if args.smoke else 30

    if args.only:
        # worker: 1構成だけをこのフレッシュなプロセス/CUDAコンテキストで測る
        measure_one(configs_to_run(args.only)[0], steps, args.smoke)
        return

    # parent: 構成ごとに別プロセスを起動（VRAM累積→WSL sysmem spill を回避）
    for cfg in sdxl_configs():
        subprocess.run(
            child_argv(sys.executable, os.path.abspath(__file__),
                       cfg["optimization"], args.smoke),
            check=True,
        )
    print("smoke OK（各構成を独立プロセスで実行・results.jsonへは未追記）"
          if args.smoke else f"-> {RESULTS}")


if __name__ == "__main__":
    main()
