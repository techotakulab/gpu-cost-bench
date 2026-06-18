"""環境別に同一タスクを実行し time / VRAM / cost を記録する（Phase2 QA実測）。

record_run は runner を実行して wall_sec を計測し、torch.cuda が使える環境では
VRAM ピークも実測する。cost は単価(JPY/時) × 実行時間で算出し、数値の出典(source)
を必ず一緒に残す（本文に載せる値はすべて実測 or 公式出典に紐づける方針）。
"""
import json
import os
import time


def _try_torch_cuda():
    """torch.cuda が実際に使えれば torch モジュールを返す。無ければ None。"""
    try:
        import torch
    except Exception:
        return None
    try:
        if torch.cuda.is_available():
            return torch
    except Exception:
        return None
    return None


def _peak_vram_mb(torch):
    """直近の VRAM ピーク(MB)を返す。torch が None なら None。"""
    if torch is None:
        return None
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def record_run(env, task, runner, rate_jpy_per_hr, source, extra=None):
    """runner() を1回実行し、計測結果の dict を返す。

    extra（dict）を渡すと返り値にマージする（行ごとのパラメータ・環境情報用）。
    返り値の基本キー（plan §Task2.1 のスキーマ）:
      - env:          環境名
      - task:         タスク名
      - wall_sec:     runner の実行時間（秒, float）
      - peak_vram_mb: VRAM ピーク（torch.cuda 環境のみ実測, 無ければ None）
      - est_cost_jpy: rate_jpy_per_hr × wall_sec / 3600
      - source:       単価・計測条件の出典（数値の裏取り用に必須）
    """
    torch = _try_torch_cuda()
    if torch is not None:
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    runner()
    if torch is not None:
        # GPU は非同期実行なので、時間/VRAM を正しく取るため完了を待つ
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0

    result = {
        "env": env,
        "task": task,
        "wall_sec": wall_sec,
        "peak_vram_mb": _peak_vram_mb(torch),
        "est_cost_jpy": rate_jpy_per_hr * wall_sec / 3600.0,
        "source": source,
    }
    if extra:
        result.update(extra)
    return result


def append_run(record, path):
    """results.json（{"runs":[...]}）に record を1件追記する。

    既存ファイルが壊れている / 想定形でない場合は作り直す（実測の取りこぼし防止）。
    """
    data = {"runs": []}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and isinstance(loaded.get("runs"), list):
                data = loaded
        except (json.JSONDecodeError, OSError):
            pass
    data["runs"].append(record)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return path


def gpu_env_info():
    """torch / CUDA / GPU名を返す。取れない項目は None（torch無し環境も安全）。"""
    info = {"torch": None, "cuda": None, "gpu": None}
    try:
        import torch
    except Exception:
        return info
    info["torch"] = getattr(torch, "__version__", None)
    try:
        info["cuda"] = torch.version.cuda
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def child_argv(python, script, only, smoke):
    """親が構成ごとに spawn する子プロセスの argv を組み立てる。

    各構成を別プロセス（フレッシュなCUDAコンテキスト）で測ることで、
    1プロセス内連続実行による VRAM 累積/断片化（→WSL system-memory への
    spill で wall_sec が数十〜数百倍に膨張する現象）を避ける。
    """
    argv = [python, script, "--only", only]
    if smoke:
        argv.append("--smoke")
    return argv

