"""Latency distributions for Original AdapTok tiles and reconstructed frames."""

import numpy as np


def latency_summary(windows):
    result = {"windows": windows, "source_frames": sum(w["valid_frames"] for w in windows)}
    for name in ["encode_ms", "decode_ms", "tiling_ms", "stitch_ms", "compute_ms", "read_ms", "write_ms", "metrics_ms"]:
        values = np.array([w[name] for w in windows], dtype=float)
        result[name] = {"total": float(values.sum()), "mean": float(values.mean()),
                        "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95))}
    for label, names in {"neural": ["encode_ms", "decode_ms"], "compute": ["compute_ms"],
                         "pipeline": ["read_ms", "compute_ms", "write_ms"],
                         "neural_cuda_events": ["encode_cuda_ms", "decode_cuda_ms"]}.items():
        durations = np.array([sum(w[k] for k in names) for w in windows])
        per_frame = np.array([d / w["valid_frames"] for d, w in zip(durations, windows)])
        total = float(durations.sum())
        result[label] = {"total_ms": total, "total_fps": result["source_frames"] * 1000 / total if total > 0 else None,
                         "mean_ms_per_frame": total / result["source_frames"],
                         "p50_ms_per_frame": float(np.percentile(per_frame, 50)),
                         "p95_ms_per_frame": float(np.percentile(per_frame, 95))}
    result["metrics_excluded_from_all_fps"] = True
    return result
