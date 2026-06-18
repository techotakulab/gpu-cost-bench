# 記事②「クラウドGPU料金比較2026」価格出典

- **取得日**: 2026-06-12
- **通貨**: 特記なき限り USD。OD=オンデマンド / Spot=スポット / Community=Runpod Community Cloud
- **注意**: クラウドGPU価格はリージョン・需給・時期で変動する。本記事は「2026年6月時点・各社公式/集計」として出典付きで提示し、変動する旨を明記する（ハルシネーション防止＝spec §6）。

## Runpod（Community Cloud）— https://www.runpod.io/pricing
- RTX A5000 24GB: $0.27/hr
- L4 24GB: $0.39/hr
- RTX 4090 24GB: $0.69/hr
- L40S 48GB: $0.86/hr
- A100 PCIe 80GB: $1.39/hr ／ A100 SXM 80GB: $1.49/hr
- H100 PCIe 80GB: $2.89/hr ／ H100 SXM 80GB: $3.29/hr

## Lambda（lambda.ai・1x オンデマンド）— https://lambda.ai/service/gpu-cloud
- A10 24GB: $1.29/hr
- A100 40GB（PCIe/SXM）: $1.99/hr
- GH200 96GB: $2.29/hr
- H100 SXM 80GB: $4.29/hr
- B200 180GB: $6.99/hr

## AWS EC2（us-east-1）— 出典: instances.vantage.sh（AWS公式料金の集計サイト）
- g6.xlarge（NVIDIA L4 24GB）: OD $0.805/hr, Spot $0.385/hr — https://instances.vantage.sh/aws/ec2/g6.xlarge
- g5.xlarge（NVIDIA A10G 24GB）: OD $1.006/hr, Spot $0.435/hr — https://instances.vantage.sh/aws/ec2/g5.xlarge
- 正確な現行額・他リージョンは AWS公式 https://aws.amazon.com/ec2/pricing/on-demand/ 参照

## GPUSOROBAN（国内・円建て）— https://soroban.highreso.jp/
- 「NVIDIA A4000インスタンスから1時間50円〜」、A100/H100/H200 提供。「AWS/GCP/Azure比で約50%安い」と公称。
- GPU別の詳細料金は /compute・/price・資料DLで要確認（本記事では最低料金アンカーと相対主張のみ採用）。

## Vast.ai — https://vast.ai/pricing
- マーケットプレイス型・需給で変動・秒課金。RTX 3090/4090 帯が最安だが時価。静的な公示価格なし＝具体額は cloud.vast.ai 参照。本記事では「最安帯だが時価・可用性は変動」と定性的に扱う。

## GCP — https://cloud.google.com/compute/gpus-pricing
- L4/A100/H100 を提供。Spot/プリエンプティブルで大幅減という構図はAWSと同様。執筆時点で公式ページから数値を抽出できず、具体額は公式参照（リージョン依存）。本記事では具体額を断定せず公式リンクに委ねる。
