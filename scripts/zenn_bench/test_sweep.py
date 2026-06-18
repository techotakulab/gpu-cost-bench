"""SDXLスイープの構成定義テスト（GPU・重み不要で通る純ロジック）。"""


def test_crossover_configs_matrix():
    from run_sdxl_sweep import crossover_configs

    cfgs = crossover_configs()
    assert len(cfgs) == 12  # 3最適化 × 4セル
    keys = [c["key"] for c in cfgs]
    assert len(set(keys)) == 12  # key は一意
    assert {c["batch"] for c in cfgs} == {1, 2, 4}
    assert {c["optimization"] for c in cfgs} == {
        "none", "attention_slicing", "vae_slicing",
    }
    tasks = [c["task"] for c in cfgs]
    assert "sdxl-fp16-baseline-b1-1024" in tasks
    assert "sdxl-fp16-attn-slicing-b4-1024" in tasks
    assert "sdxl-fp16-vae-slicing-b1-1536" in tasks


def test_crossover_to_run_all_single_unknown():
    import pytest

    from run_sdxl_sweep import crossover_configs, crossover_to_run

    assert crossover_to_run() == crossover_configs()
    sel = crossover_to_run("vae_slicing-b2-1024")
    assert len(sel) == 1
    assert sel[0]["batch"] == 2
    assert sel[0]["optimization"] == "vae_slicing"
    with pytest.raises(SystemExit):
        crossover_to_run("does-not-exist")


def test_sweep_child_argv():
    from run_sdxl_sweep import sweep_child_argv

    assert sweep_child_argv("py", "s.py", "none-b1-1024", False) == [
        "py", "s.py", "--key", "none-b1-1024",
    ]
    assert sweep_child_argv("py", "s.py", "none-b1-1024", True) == [
        "py", "s.py", "--key", "none-b1-1024", "--smoke",
    ]


def test_parse_peak_probe():
    from run_sdxl_sweep import parse_peak_probe

    out = (
        "Loading pipeline components...\n"
        "PEAK_PROBE|none-b2-1024|14580.58984375\n"
        "some other log line\n"
        "PEAK_PROBE|vae_slicing-b2-1024|10749.46\n"
    )
    assert parse_peak_probe(out, "none-b2-1024") == 14580.58984375
    assert parse_peak_probe(out, "vae_slicing-b2-1024") == 10749.46
    # 子がprobe前に打ち切られて行が無い場合は None（>16GBで実用外を表す）
    assert parse_peak_probe(out, "none-b4-1024") is None
    assert parse_peak_probe("", "none-b1-1024") is None


def test_over_budget_record():
    from run_sdxl_sweep import crossover_to_run, over_budget_record

    cfg = crossover_to_run("none-b4-1024")[0]
    env_info = {"torch": "2.6.0+cu124", "cuda": "12.4", "gpu": "RTX"}
    rec = over_budget_record(cfg, None, env_info, timeout_sec=120, steps=30)
    assert rec["task"] == "sdxl-fp16-baseline-b4-1024"
    assert rec["key"] == "none-b4-1024"
    assert rec["over_budget"] is True
    assert rec["wall_sec"] is None
    assert rec["peak_vram_mb"] is None  # probe未完了＝>16GB
    assert rec["est_cost_jpy"] == 0.0
    assert rec["batch"] == 4
    assert rec["optimization"] == "none"
    assert rec["resolution"] == "1024x1024"
    assert rec["torch"] == "2.6.0+cu124"  # env_info がマージされる
    assert "120" in rec["source"] or "120" in rec.get("note", "")

    # probeが間に合った構成は peak を保持（grounded）
    rec2 = over_budget_record(cfg, 14580.6, env_info, timeout_sec=120, steps=30)
    assert rec2["peak_vram_mb"] == 14580.6
    assert rec2["over_budget"] is True
