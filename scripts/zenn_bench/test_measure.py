"""measure.record_run のテスト（Phase2 QA実測のコア）。

TDD: 先にこのテストを書き RED を確認してから measure.py を実装する。
record_run は「環境別に同一タスクを実行し time / VRAM / cost を記録」する。
VRAM は torch.cuda が使える環境でのみ実測し、無い環境では None を許容する
（テストはモック runner で torch 非依存に通る）。
"""
import time

import pytest

from measure import record_run


def test_record_run_returns_expected_schema():
    """plan §Task2.1 指定の6キーを持つ dict を返す（モック runner）。"""
    called = {"n": 0}

    def fake_runner():
        called["n"] += 1

    result = record_run(
        env="test-env",
        task="noop",
        runner=fake_runner,
        rate_jpy_per_hr=100.0,
        source="unit-test",
    )

    # runner は1回だけ実行される
    assert called["n"] == 1
    # スキーマ（6キー）を満たす
    assert set(result) >= {
        "env",
        "task",
        "wall_sec",
        "peak_vram_mb",
        "est_cost_jpy",
        "source",
    }
    assert result["env"] == "test-env"
    assert result["task"] == "noop"
    assert result["source"] == "unit-test"
    # 実測時間は非負の float
    assert isinstance(result["wall_sec"], float)
    assert result["wall_sec"] >= 0.0
    # VRAM キーは常に存在（torch 無し環境では None 許容）
    assert "peak_vram_mb" in result
    assert result["peak_vram_mb"] is None or isinstance(result["peak_vram_mb"], float)


def test_est_cost_matches_rate_and_time():
    """est_cost_jpy = rate_jpy_per_hr × wall_sec / 3600 と一致する。"""
    rate = 360.0

    def fake_runner():
        time.sleep(0.02)

    result = record_run(
        env="test-env",
        task="sleep",
        runner=fake_runner,
        rate_jpy_per_hr=rate,
        source="unit-test",
    )

    expected = rate * result["wall_sec"] / 3600.0
    assert result["est_cost_jpy"] == pytest.approx(expected)
    assert result["est_cost_jpy"] >= 0.0


def test_append_run_appends_to_runs_array(tmp_path):
    """append_run は results.json の runs 配列に追記し、複数回で蓄積される。"""
    import json

    from measure import append_run

    p = tmp_path / "results.json"
    rec1 = {
        "env": "e1", "task": "t1", "wall_sec": 1.0,
        "peak_vram_mb": None, "est_cost_jpy": 0.0, "source": "s",
    }
    rec2 = dict(rec1, env="e2")
    append_run(rec1, path=str(p))
    append_run(rec2, path=str(p))
    data = json.loads(p.read_text(encoding="utf-8"))
    assert [r["env"] for r in data["runs"]] == ["e1", "e2"]


def test_append_run_recovers_from_corrupt_file(tmp_path):
    """壊れたJSONでも作り直して追記する（実測の取りこぼし防止）。"""
    import json

    from measure import append_run

    p = tmp_path / "results.json"
    p.write_text("{ broken", encoding="utf-8")
    rec = {
        "env": "e", "task": "t", "wall_sec": 1.0,
        "peak_vram_mb": None, "est_cost_jpy": 0.0, "source": "s",
    }
    append_run(rec, path=str(p))
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 1


def test_record_run_merges_extra():
    """extra dict が返り値にマージされる（行ごとパラメータ）。"""
    def fake_runner():
        pass

    result = record_run(
        env="e", task="t", runner=fake_runner,
        rate_jpy_per_hr=0.0, source="s",
        extra={"resolution": "1024x1024", "steps": 30},
    )
    assert result["resolution"] == "1024x1024"
    assert result["steps"] == 30
    # 既存6キーは維持
    assert set(result) >= {
        "env", "task", "wall_sec", "peak_vram_mb", "est_cost_jpy", "source",
    }


def test_record_run_without_extra_is_exactly_six_keys():
    """extra 未指定なら従来どおり6キーのみ（誤混入防止）。"""
    def fake_runner():
        pass

    result = record_run(
        env="e", task="t", runner=fake_runner, rate_jpy_per_hr=0.0, source="s",
    )
    assert set(result) == {
        "env", "task", "wall_sec", "peak_vram_mb", "est_cost_jpy", "source",
    }


def test_gpu_env_info_has_keys():
    """torch/CUDA/GPU名のキーを常に持つ（torch非依存でも値はNone許容）。"""
    from measure import gpu_env_info

    info = gpu_env_info()
    assert set(info) >= {"torch", "cuda", "gpu"}
    for k in ("torch", "cuda", "gpu"):
        assert k in info
        assert info[k] is None or isinstance(info[k], str)


def test_child_argv_builds_only_command():
    """親が構成ごとに spawn する子プロセスの argv（プロセス分離計測）。"""
    from measure import child_argv

    argv = child_argv("/usr/bin/python", "/x/run.py", "vae_slicing", smoke=False)
    assert argv == ["/usr/bin/python", "/x/run.py", "--only", "vae_slicing"]


def test_child_argv_propagates_smoke_flag():
    """--smoke は子プロセスへ伝播する（疎通時は results.json へ追記しない）。"""
    from measure import child_argv

    argv = child_argv("/usr/bin/python", "/x/run.py", "fp16", smoke=True)
    assert argv == ["/usr/bin/python", "/x/run.py", "--only", "fp16", "--smoke"]

