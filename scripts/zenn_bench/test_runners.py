"""SDXL/LLM runner の構成定義テスト（GPU・重み不要で通る純ロジック）。"""


def test_sdxl_configs_order_and_keys():
    from run_sdxl_bench import sdxl_configs

    cfgs = sdxl_configs()
    assert [c["task"] for c in cfgs] == [
        "sdxl-fp16-baseline",
        "sdxl-fp16-attn-slicing",
        "sdxl-fp16-vae-slicing",
        "sdxl-fp16-model-cpu-offload",
    ]
    # 各構成は最適化ラベルを持つ
    assert [c["optimization"] for c in cfgs] == [
        "none", "attention_slicing", "vae_slicing", "model_cpu_offload",
    ]


def test_llm_configs_order_and_keys():
    from run_llm_bench import llm_configs

    cfgs = llm_configs()
    assert [c["task"] for c in cfgs] == ["qwen2.5-7b-fp16", "qwen2.5-7b-4bit"]
    assert [c["quant"] for c in cfgs] == ["fp16", "4bit"]


# --- プロセス分離（構成ごとにフレッシュGPUで測る）の構成選択ロジック ---


def test_sdxl_configs_to_run_returns_all_without_filter():
    from run_sdxl_bench import configs_to_run, sdxl_configs

    assert configs_to_run() == sdxl_configs()


def test_sdxl_configs_to_run_selects_single_optimization():
    from run_sdxl_bench import configs_to_run

    sel = configs_to_run("vae_slicing")
    assert len(sel) == 1
    assert sel[0]["optimization"] == "vae_slicing"
    assert sel[0]["task"] == "sdxl-fp16-vae-slicing"


def test_sdxl_configs_to_run_unknown_raises():
    import pytest

    from run_sdxl_bench import configs_to_run

    with pytest.raises(SystemExit):
        configs_to_run("does-not-exist")


def test_llm_configs_to_run_returns_all_without_filter():
    from run_llm_bench import configs_to_run, llm_configs

    assert configs_to_run() == llm_configs()


def test_llm_configs_to_run_selects_single_quant():
    from run_llm_bench import configs_to_run

    sel = configs_to_run("4bit")
    assert len(sel) == 1
    assert sel[0]["quant"] == "4bit"
    assert sel[0]["task"] == "qwen2.5-7b-4bit"
