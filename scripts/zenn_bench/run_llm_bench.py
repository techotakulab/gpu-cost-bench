"""ローカルGPUで Qwen2.5-7B-Instruct を実測し results.json に追記する（Phase2 Task2.1）。

同一モデル重みを fp16 / 4bit(bitsandbytes) の2構成でロードし VRAM/速度を計測。
返り値スキーマは measure.record_run 不変。

実行（リポジトリルートから・zenn専用venvで。依存は ~/.local でなく venv に隔離）:
  ~/zenn/.venv/bin/python scripts/zenn_bench/run_llm_bench.py            # 本計測(max_new_tokens=256)
  ~/zenn/.venv/bin/python scripts/zenn_bench/run_llm_bench.py --smoke    # 疎通(8tokens)→追記しない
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

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
PROMPT = "GPUのVRAMを節約しつつ画像生成を高速化する方法を3つ、簡潔に説明してください。"
DRIVER = "591.86"


def llm_configs():
    """LLM量子化マトリクス（fp16 / 4bit）。"""
    return [
        {"task": "qwen2.5-7b-fp16", "quant": "fp16"},
        {"task": "qwen2.5-7b-4bit", "quant": "4bit"},
    ]


def build_model(quant):
    """構成に応じたモデル＋トークナイザを返す（GPU・重み必須）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if quant == "4bit":
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, quantization_config=bnb, device_map="cuda",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16,
        ).to("cuda")
    return tok, model


def make_runner(tok, model, max_new_tokens, out):
    """固定プロンプトを greedy 生成する runner を返す。生成トークン数を out に記録。"""
    import torch

    def runner():
        msgs = [{"role": "user", "content": PROMPT}]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
        )
        inputs = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            )
        out["gen_tokens"] = int(gen.shape[-1] - inputs["input_ids"].shape[-1])

    return runner


def configs_to_run(only=None):
    """only 指定時はその量子化1構成だけ、未指定なら全構成を返す。"""
    cfgs = llm_configs()
    if only is None:
        return cfgs
    sel = [c for c in cfgs if c["quant"] == only]
    if not sel:
        valid = [c["quant"] for c in cfgs]
        raise SystemExit(f"unknown --only {only!r}; valid: {valid}")
    return sel


def measure_one(cfg, max_new, smoke):
    """1構成を現プロセスで測り、smokeでなければ results.json へ追記する（worker）。"""
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA不可: LLM実測にはGPUが必要")
    env_info = gpu_env_info()
    tok, model = build_model(cfg["quant"])
    out = {}
    runner = make_runner(tok, model, max_new, out)
    runner()  # warmup（計測外）
    source = (
        f"local RTX4070TiS / Qwen2.5-7B-Instruct / {cfg['quant']} / "
        f"max_new_tokens={max_new} greedy / 自家GPU(従量=0) / driver {DRIVER} / "
        f"計測=measure.record_run"
    )
    rec = record_run(
        env="local-rtx4070tis", task=cfg["task"], runner=runner,
        rate_jpy_per_hr=0.0, source=source,
        extra={**env_info, "quant": cfg["quant"],
               "max_new_tokens": max_new, "gen_tokens": out.get("gen_tokens")},
    )
    rec["measured_on"] = date.today().isoformat()
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    if not smoke:
        append_run(rec, path=RESULTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="8tokensで疎通確認のみ（results.jsonへ追記しない）")
    parser.add_argument("--only", default=None,
                        help="単一量子化構成をこのプロセスで測る（親が各構成にspawnする内部用）")
    args = parser.parse_args()
    max_new = 8 if args.smoke else 256

    if args.only:
        # worker: 1構成だけをこのフレッシュなプロセス/CUDAコンテキストで測る
        measure_one(configs_to_run(args.only)[0], max_new, args.smoke)
        return

    # parent: 構成ごとに別プロセスを起動（VRAM累積→WSL sysmem spill を回避）
    for cfg in llm_configs():
        subprocess.run(
            child_argv(sys.executable, os.path.abspath(__file__),
                       cfg["quant"], args.smoke),
            check=True,
        )
    print("smoke OK（各構成を独立プロセスで実行・results.jsonへは未追記）"
          if args.smoke else f"-> {RESULTS}")


if __name__ == "__main__":
    main()
