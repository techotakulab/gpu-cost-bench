# gpu-cost-bench

画像生成AI（SDXL）とローカルLLM（Qwen2.5-7B）を、家庭向けGPU 1枚で実測した計測コードとデータです。VRAM・生成時間・量子化やオフロードの効果を「感覚でなく数字で」確かめるために回したもので、Zennで公開している解説書の計測パートに対応します。数値はすべてこのコードで自動記録しています。

## 計測環境

| 項目 | 値 |
|---|---|
| GPU | GeForce RTX 4070 Ti SUPER（VRAM 16GB） |
| ドライバ | 591.86 |
| 実行環境 | WSL2（Windows上のLinux） |
| PyTorch / CUDA | 2.6.0+cu124 / 12.4 |
| 画像生成 | Stable Diffusion XL base 1.0（fp16・1024px・30 steps・seed固定） |
| ローカルLLM | Qwen2.5-7B-Instruct（max_new_tokens=256・greedy） |

## 構成

```
scripts/zenn_bench/
  measure.py          # 時間・VRAM・コストを記録する共通部
  run_sdxl_bench.py   # SDXL: baseline / attention slicing / VAE slicing / CPU offload
  run_sdxl_sweep.py   # SDXL: batch・解像度スイープ（slicingのクロスオーバー特定）
  run_llm_bench.py    # LLM: fp16 / 4bit(nf4)
  run_local_bench.py  # 行列積の疎通テスト
  test_*.py           # 純ロジックのテスト（pytest）
  results.json        # 全実測結果
  sources.md          # 数値の裏取り（実測 or 公式出典）
docs/sources/
  cloud-gpu-pricing-2026-sources.md  # クラウドGPU料金の出典（取得日つき）
```

## 実行方法

依存は専用 venv に隔離します（共有環境の他プロジェクトのpinを壊さないため）。

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0
uv pip install --python .venv/bin/python -r scripts/zenn_bench/requirements.txt
uv pip install --python .venv/bin/python pytest

# 純ロジックのテスト（GPU不要）
.venv/bin/python -m pytest scripts/zenn_bench/ -v

# 実測（GPU必須。--smoke は疎通のみで results.json に追記しない）
.venv/bin/python scripts/zenn_bench/run_sdxl_bench.py
.venv/bin/python scripts/zenn_bench/run_sdxl_sweep.py
.venv/bin/python scripts/zenn_bench/run_llm_bench.py
```

各構成は別プロセスで測っています。1プロセスで連続計測すると解放されきらないVRAMが累積し、WSLでは不足分がシステムメモリへ退避（spill）して生成時間が大きく膨らむためです。スイープでは16GBを超える構成があり、上限180秒で打ち切って記録しています。

## 主な結果（詳細は `results.json`）

- **VAE slicing はバッチを増やしたときに効く**。1枚生成では3手法ともVRAMは同じ（約10.7GB）だが、4枚同時生成では baseline が16GBを超えて生成できなくなる一方、VAE slicing は約10.8GBに収め続ける。attention slicing はこの構成ではVRAMを減らさなかった。
- **4bit量子化は速度ではなくVRAMの技術**。Qwen2.5-7B は 4bit が VRAM 5,859MB（fp16の約2.5分の1）まで下がる一方、生成は 13.5秒で fp16 の 6.9秒より遅い。
- **CPU offload は VRAM を半分以下にする代わりに約2.7倍遅くなる**。

## 注意・限界

- 計測は基本的に1回（LLMのfp16のみ2回）です。傾向は読み取れますが、数%の揺れは想定してください。
- 16GBを超えた構成は、エラー停止ではなくWSLでシステムメモリへ退避して極端に遅くなる挙動でした。素のLinuxや別のGPUでは挙動が変わり得ます。
- GPU・ドライバ・ライブラリのバージョン、クラウド料金や為替は計測・取得時点のものです。`sources.md` / `docs/sources/` に取得日を記載しています。
