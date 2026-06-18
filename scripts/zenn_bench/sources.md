# zenn_bench 数値の裏取り（実測 or 公式出典）

Phase2 Task2.2 成果物。有料本（3〜7章）で使う数値は全て **①実測（`results.json`） ②公式/一次出典（本ファイル）** のいずれかで裏取りする（ハルシネーション0＝spec §6・評判保護）。

- **最終更新**: 2026-06-18
- **通貨**: 特記なき限り USD（クラウド料金は変動。円換算は執筆時点の USD/JPY を本文で日付付き明記）。
- **関連**: 実測値 → `scripts/zenn_bench/results.json` ／ クラウド料金の詳細表 → `docs/sources/cloud-gpu-pricing-2026-sources.md`（2026-06-12取得）。

---

## 1. GPUスペック（VRAM・消費電力）

| GPU | VRAM | メモリ/帯域 | 公称電力(TGP/TDP) | 位置づけ |
|---|---|---|---|---|
| **RTX 4070 Ti SUPER**（本書のローカル実測機） | **16GB** | GDDR6X / 256-bit | **285W** | 自家GPU・実測224–283W |
| NVIDIA L4 | 24GB | GDDR6 | **72W** | クラウド省電力（AWS g6 / GCP g2） |
| NVIDIA A10G | 24GB | GDDR6 | ~300W（公式参照） | AWS g5 |
| NVIDIA A100 | 40 / 80GB | HBM2e | 250–400W（構成依存・公式参照） | 大規模（AWS p4 / GCP a2） |
| NVIDIA H100 | 80GB | HBM3 | 350(PCIe)–700W(SXM)（公式参照） | 最上位（GCP a3 等） |
| GeForce RTX 4090（参考） | 24GB | GDDR6X | 450W | コンシューマ最上位 |

**出典**
- RTX 4070 Ti SUPER：NVIDIA公称 **TGP 285W**・**16GB GDDR6X / 256-bit**。Tom's Hardware レビューで確認（実測224–283W）。<https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-4070-ti-super-review/6>（取得 2026-06-16）
- NVIDIA L4：**24GB GDDR6 / 72W**。NVIDIA公式 <https://www.nvidia.com/en-us/data-center/l4/>（取得 2026-06-16）
- A10G / A100 / H100 / 4090：VRAM容量は確定値。TGPは構成依存のため各 NVIDIA 製品/データセンターページの datasheet を一次出典とする（本書で電力に踏み込む場合は当該ページを都度引用）。

---

## 1b. SDXL slicing のクロスオーバー（実測・2026-06-18 grounding）

`run_sdxl_sweep.py` で (baseline / attention slicing / VAE slicing) × (batch 1/2/4 @1024px・batch1 @1536px) を構成ごと別プロセスで実測（`results.json` runs[8..19]・ユーザー `!` grounding 済）。実測機 RTX 4070 Ti SUPER 16GB。**peak_vram は構成ごとに確定＝信頼できる信号／16GB際の wall_sec はメモリ圧で変動する**（memory `reference-gpu-bench-process-isolation`）。

| optimization | b1 / 1024 | b2 / 1024 | b4 / 1024 | b1 / 1536 |
|---|---|---|---|---|
| baseline | 10,736MB / 6.9s | 14,581MB / 66.6s | **>16GB＝実行不可** | 15,539MB / 58.3s |
| attention slicing | 10,736MB / 9.0s | 14,581MB / 59.0s | **>16GB＝実行不可** | 15,539MB / 61.9s |
| **VAE slicing** | 10,736MB / 6.8s | **10,749MB / 13.3s** | **10,778MB（収まる・>180s）** | 15,540MB / >180s |

**確定知見:**
- **クロスオーバー点＝batch=2**。VAE slicing は batch を増やしても VRAM を ~10.7GB に維持。baseline/attn は b2 で 14.6GB、**b4 で 16GB 超＝probe(2step)すら 180s 上限内に終わらず実行不可**。**VAE slicing だけが batch=4 を 16GB GPU で可能にする**。
- VAE slicing は b2 で **低VRAM かつ高速**（13.3s vs baseline 66.6s）＝baseline が 16GB 際で詰まるため。
- **attention slicing は全構成で VRAM 不変（baseline と同値）かつ僅かに遅い**＝この SDXL/diffusers 構成では VRAM 削減効果なし（「効かない定番設定」の実例）。
- **1536px 単画像は slicing 無関係に ~15.5GB**（VAE slicing はバッチ次元を切る機能ゆえ batch=1 では無効）。
- VAE slicing の b4・1536 は「収まる（peak は grounded）が 30step 生成が 180s 上限超」＝VRAM を時間で買うトレードオフ。

計測法: 各構成を独立プロセスで起動し、warmup 兼 2step probe で peak を先取り（`PEAK_PROBE` 行）、本計測(30step)を親が per-config 180s で監視。超過＝予算超過として記録（spill で数時間化する構成を有界化）。スクリプト: `scripts/zenn_bench/run_sdxl_sweep.py`。

---

## 2. 電力コスト基準（ローカル「自家GPU」の実コスト）

`results.json` の `est_cost_jpy` は自家GPU＝従量課金0だが、**実際は電気代が発生**する。クラウドとの公正比較のための基準値:

- **電気料金 目安単価**: **31円/kWh（税込）** ＝ 公益社団法人 全国家庭電気製品公正取引協議会（令和4年7月22日改定・2025年時点も有効）。<https://www.eftc.or.jp/qa/>（取得 2026-06-16）
- **GPU board 電力**: RTX 4070 Ti SUPER 公称 TGP 285W = 0.285kW（推論時の実測はこれ以下＝**上限**として採用）。
- **GPU単体の時間あたり電気代**: 0.285kW × 31円/kWh = **約8.8円/時**（GPUのみ・上限）。

**参考（1タスクあたり・上限見積もり）**
- SDXL baseline 1枚（6.82s）→ 8.8円/時 × 6.82/3600 ≈ **約0.017円**
- LLM fp16 256tok（6.87s）→ ≈ **約0.017円**
- → **いずれも1円未満**。システム全体を400W想定にしても 0.02円台/タスク。**ローカル実行の電気代は事実上無視できるオーダー**（本書の論点＝marginal costは電気代≒0、真のコストは初期投資の償却 vs 稼働率）。

※ 厳密には GPU board(TGP)＋CPU/その他で全体電力は増える。本書は「上限見積もり」として GPU TGP ベースを採用し、その旨を明記する。初期ハードウェア価格（償却分析用）は実勢価格が変動するため、本文で使う際に日付付き出典を別途取得する。

---

## 3. クラウドGPU料金（比較用・詳細は別doc）

詳細表＆全出典 → `docs/sources/cloud-gpu-pricing-2026-sources.md`（2026-06-12取得）。本書で使う主要アンカーのみ再掲:

### AWS EC2（us-east-1／出典 instances.vantage.sh＝AWS公式料金の集計）
- **g6.xlarge（L4 24GB）**: OD $0.805/hr・Spot $0.385/hr <https://instances.vantage.sh/aws/ec2/g6.xlarge>
- **g5.xlarge（A10G 24GB）**: OD $1.006/hr・Spot $0.435/hr <https://instances.vantage.sh/aws/ec2/g5.xlarge>
- 正確な現行額・他リージョンは AWS公式 <https://aws.amazon.com/ec2/pricing/on-demand/>

### GCP（公式が正・リージョン/コミット依存）
- 一次出典: <https://cloud.google.com/compute/gpus-pricing>。GPUは VMファミリで課金: **g2(L4) / a2(A100) / a3(H100)**。
- 参考値（集計サイト・**要公式確認**／2026）: a2-highgpu-1g（A100 40GB）≈ $3.67/hr（VM全体）・a3-highgpu-1g（H100 80GB）≈ $11/hr（VM全体）。出典(集計): gpucost.org / cloudzero 等。**断定せず公式で要確認**。

### その他（最安帯アンカー）
- Runpod（Community）: L4 $0.39/hr・RTX4090 $0.69/hr・A100 80GB $1.39/hr 等 → 別doc参照。
- Lambda / Vast / GPUSOROBAN（国内・円建て）も別doc参照。

---

## 4. 為替（円換算する場合）
- クラウド料金は USD 建て。円換算は **執筆時点の USD/JPY レートを本文で日付付き明記**する（FXは変動・本ファイルでは固定しない）。

---

## 裏取りチェックリスト（本文数値 → 出典）
- ローカル実測（時間/VRAM/トークン）: `results.json` runs[0..7]（matmul/SDXL4/LLM・ユーザーgrounding済・fp16#2のみ暫定）＋ runs[8..19]（SDXL slicingスイープ12行・2026-06-18 grounding・§1b）。
- GPU VRAM/電力: 本ファイル §1（NVIDIA公式 / Tom's Hardware）。
- ローカル電気代: 本ファイル §2（公正取引協議会 31円/kWh × TGP 285W）。
- クラウド料金: 本ファイル §3 ＋ `docs/sources/cloud-gpu-pricing-2026-sources.md`。
- 為替: 本文で日付付き明記（§4）。
