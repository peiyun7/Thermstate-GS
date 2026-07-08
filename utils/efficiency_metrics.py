import json
import os
import time
from typing import Any, Dict, Iterable, Optional

try:
    import torch
except Exception:  # keep this file importable outside torch environments
    torch = None


def sync_cuda() -> None:
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def get_device_name() -> str:
    if torch is not None and torch.cuda.is_available():
        try:
            return torch.cuda.get_device_name(torch.cuda.current_device())
        except Exception:
            return "cuda"
    return "cpu"


def perf_counter_synced() -> float:
    sync_cuda()
    return time.perf_counter()


def _safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def write_json(path: str, payload: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    return path


def save_training_efficiency(
    model_path: str,
    start_time: float,
    iterations: int,
    filename: str = "training_efficiency.json",
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    end_time = perf_counter_synced()
    elapsed_sec = max(0.0, float(end_time - start_time))
    payload: Dict[str, Any] = {
        "metric_type": "training_time",
        "device": get_device_name(),
        "iterations": int(iterations),
        "training_time_sec": elapsed_sec,
        "training_time_min": elapsed_sec / 60.0,
        "training_time_hour": elapsed_sec / 3600.0,
    }
    if extra:
        payload.update(extra)
    return write_json(os.path.join(model_path, filename), payload)


def save_render_efficiency(
    out_root: str,
    set_name: str,
    iteration: int,
    per_view_ms: Iterable[float],
    filename: str = "render_efficiency.json",
    warmup: int = 5,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    per_view_ms = [float(x) for x in per_view_ms]
    num_views = len(per_view_ms)
    pure_render_time_sec = sum(per_view_ms) / 1000.0
    fps = float(num_views / pure_render_time_sec) if pure_render_time_sec > 0 else 0.0

    if num_views > warmup:
        valid_ms = per_view_ms[warmup:]
    else:
        valid_ms = per_view_ms
    valid_time_sec = sum(valid_ms) / 1000.0
    fps_after_warmup = float(len(valid_ms) / valid_time_sec) if valid_time_sec > 0 else fps

    payload: Dict[str, Any] = {
        "metric_type": "render_fps",
        "device": get_device_name(),
        "set_name": str(set_name),
        "iteration": int(iteration),
        "num_rendered_views": int(num_views),
        "pure_render_time_sec": float(pure_render_time_sec),
        "mean_time_ms": _safe_mean(per_view_ms),
        "fps": float(fps),
        "warmup_skipped_views": int(min(warmup, num_views)),
        "mean_time_ms_after_warmup": _safe_mean(valid_ms),
        "fps_after_warmup": float(fps_after_warmup),
    }
    if extra:
        payload.update(extra)
    return write_json(os.path.join(out_root, filename), payload)


def read_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
