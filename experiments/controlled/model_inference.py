"""Frozen SRSA window inference and the feature-level control. CUDA is loaded on demand."""
import copy
import gc
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

from operations import (PUBLIC_SHA, TRAIN_SHA, SCALES, aligned_logits, align_features,
                        block_mean, controlled_views, normalize, robust_stats)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_backend(directory, checkpoint, memory_gib=None, cpu_reference=False):
    """Only the specified snapshot and the two published representations of step 16k are accepted."""
    import torch

    directory = Path(directory).resolve()
    required = {"window_engine.py": "be0eb4990237c3b1c9b9da7c2593aed9624d1d80be7a62ab1aca6e876d10aa26",
                "shifted_attention/evaluation/inference.py": "b31906ccabc6fffa8f0d66a423d275eedcefb38221508a3a92485c91593c766a"}
    for name, digest in required.items():
        if file_sha(directory / name) != digest:
            raise ValueError(f"Unexpected backend source {name}")
    signature = file_sha(checkpoint)
    if signature not in (PUBLIC_SHA, TRAIN_SHA):
        raise ValueError("The checkpoint does not match the frozen 16k release")
    sys.path.insert(0, str(directory))
    from shifted_attention.evaluation import inference
    import window_engine

    if Path(inference.__file__).resolve() != directory / "shifted_attention/evaluation/inference.py":
        raise RuntimeError("A different SRSA module is already loaded. Start a clean Python process.")
    if Path(window_engine.__file__).resolve() != directory / "window_engine.py":
        raise RuntimeError("A different window engine is already loaded. Start a clean Python process.")
    # Match the upstream compatibility shim on PyTorch 2.2 without importing its Linux job runner.
    if not hasattr(torch, "get_autocast_dtype"):
        was_enabled = torch.is_autocast_enabled
        torch.is_autocast_enabled = lambda device="cuda": was_enabled() if device == "cuda" else torch.is_autocast_cpu_enabled()
        torch.get_autocast_dtype = lambda device: torch.get_autocast_gpu_dtype() if device == "cuda" else torch.get_autocast_cpu_dtype()
    if not cpu_reference and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8):
        raise RuntimeError("The measured frozen-model path requires CUDA with BF16 capability")
    if memory_gib is not None and not cpu_reference:
        if memory_gib <= 0:
            raise ValueError("GPU memory limit must be positive")
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(memory_gib * 2**30, 0.8 * free) / total)
    torch.set_num_threads(1)
    predictor = inference.Predictor(checkpoint, "cpu" if cpu_reference else "cuda")
    predictor.model.requires_grad_(False)

    base = window_engine.Engine
    if cpu_reference:
        class EagerCPU(window_engine.Engine):
            @torch.inference_mode()
            def predict(self, values, allow_graph=False):
                x = torch.from_numpy(np.ascontiguousarray(values))
                ticks = torch.arange(x.shape[1], dtype=torch.float64).expand(x.shape[0], -1)
                mask = torch.ones(x.shape[0], x.shape[2], dtype=torch.bool)
                result = self.eager(x, torch.ones_like(x, dtype=torch.bool), ticks, mask)
                return result.float().numpy().copy()
        base = EagerCPU

    class PointEngine(base):
        def eager(self, values, observed, ticks, channels):
            batch, width, _ = values.shape
            parts = []

            def capture(_module, inputs):
                parts.append(inputs[0].reshape(batch, -1, inputs[0].shape[-1]))

            hook = self.pred.model.point_score.register_forward_pre_hook(capture)
            try:
                scores = super().eager(values, observed, ticks, channels)
            finally:
                hook.remove()
            point_vectors = torch.cat(parts, dim=1)[:, :width]
            return torch.cat((scores.unsqueeze(-1), point_vectors.float()), dim=-1)

    return base(predictor), PointEngine(predictor), inference.starts, signature


def read_grid(engine, raw, starts, width=2048, hop=512, shared_stats=None, feature_path=None):
    """Average logits over overlapping windows; optional pre-LayerNorm vectors live on disk."""
    import torch

    length, channels = raw.shape
    width_here = min(width, length)
    offsets = starts(length, width, hop)
    if shared_stats is None:
        capacity = 88 // channels
        normalized = None
    else:
        capacity = (88 * 2048) // (channels * width_here)
        normalized = normalize(raw, shared_stats)
    batch = max(1, min(12, capacity, len(offsets)))
    total = np.zeros(length, dtype=np.float64)
    counts = np.zeros(length, dtype=np.int32)
    features = None
    if feature_path is not None:
        features = np.memmap(feature_path, mode="w+", dtype=np.float32,
                             shape=(length, engine.pred.model.config.final_width))
    cursor = 0
    while cursor < len(offsets):
        positions = offsets[cursor:cursor + batch]
        if normalized is None:
            slices = [raw[a:a + width_here] for a in positions]
            windows = np.stack([normalize(view, robust_stats(view)) for view in slices])
        else:
            windows = np.stack([normalized[a:a + width_here] for a in positions])
        if len(positions) < batch:
            windows = np.concatenate((windows, np.repeat(windows[-1:], batch - len(positions), axis=0)))
        try:
            outputs = engine.predict(windows, allow_graph=len(offsets) >= 3 * batch)
            logits = outputs if features is None else outputs[:, :, 0]
            if cursor == 0:
                sample = raw[positions[0]:positions[0] + width_here]
                stats = robust_stats(sample) if shared_stats is None else shared_stats
                reference = engine.pred.window(sample, np.arange(width_here, dtype=np.float64), stats)
                discrepancy = np.max(np.abs(reference["anomaly_logits"].reshape(-1) - logits[0]))
                if discrepancy > 1e-6:
                    if batch == 1:
                        raise ValueError(f"Frozen single-window parity failed ({discrepancy:g})")
                    batch = max(1, batch // 2)
                    continue
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            engine.graph = None
            engine.active = None
            gc.collect()
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            continue
        for j, start in enumerate(positions):
            span = slice(start, start + width_here)
            total[span] += logits[j]
            counts[span] += 1
            if features is not None:
                features[span] += outputs[j, :, 1:]
        cursor += len(positions)
    if np.any(counts == 0) or not np.isfinite(total).all():
        raise ArithmeticError("A grid point has no finite model output")
    if features is not None:
        for start in range(0, length, 4096):
            span = slice(start, start + 4096)
            features[span] /= counts[span, None]
    return total / counts, features


def feature_scores(head, native, pooled, anchors):
    """Compare pre-LN feature blending with classifying each *same* aligned vector first."""
    import torch

    early = np.empty(len(native), dtype=np.float32)
    late = np.empty_like(early)
    affine_error = 0.
    with torch.inference_mode():
        for start in range(0, len(native), 2048):
            end = min(start + 2048, len(native))
            a = torch.from_numpy(np.asarray(native[start:end]))
            b = torch.from_numpy(align_features(pooled, anchors, np.arange(start, end)))
            mixed = head(0.5 * (a + b))
            classified = 0.5 * (head(a) + head(b))
            after_norm = head[1](0.5 * (head[0](a) + head[0](b)))
            affine_error = max(affine_error, float((after_norm - classified).abs().max()))
            early[start:end] = mixed.flatten().numpy()
            late[start:end] = classified.flatten().numpy()
    if affine_error >= 1e-4 or not np.isfinite(early).all() or not np.isfinite(late).all():
        raise ArithmeticError("The FP32 frozen affine-head invariant failed")
    return early, late, affine_error


def scale_logits(x, engine, starts, scales=SCALES):
    return {d: read_grid(engine, block_mean(x, d), starts)[0] for d in scales}


def control_scores(x, normal_engine, feature_engine, starts, scratch, local_d2=None):
    smooth, decimated, pooled, first, left, right = controlled_views(x)
    shared = robust_stats(x)
    pooled_stats = robust_stats(pooled)
    clock = np.arange(len(x))
    Path(scratch).mkdir(parents=True, exist_ok=True)
    head = copy.deepcopy(normal_engine.pred.model.point_score).cpu().float().eval()
    with tempfile.TemporaryDirectory(prefix="point-vectors-", dir=scratch) as tmp:
        a, native_features = read_grid(feature_engine, x, starts, shared_stats=shared, feature_path=Path(tmp) / "native.f32")
        compressed, coarse_features = read_grid(feature_engine, pooled, starts, shared_stats=shared, feature_path=Path(tmp) / "coarse.f32")
        d = np.interp(clock, right, compressed)
        early, late, error = feature_scores(head, native_features, coarse_features, right)
        del native_features, coarse_features
    result = {"A": a, "D": d, "G_pre": early, "G_score": late, "G_window_score": 0.5 * (a + d),
              "G_window_softplus": (np.logaddexp(0., a) + np.logaddexp(0., d)) / 2}
    result["B"] = read_grid(normal_engine, smooth, starts, shared_stats=shared)[0]
    result["C"] = np.interp(clock, right, read_grid(normal_engine, decimated, starts, shared_stats=shared)[0])
    result["C_first"] = np.interp(clock, left, read_grid(normal_engine, first, starts, shared_stats=shared)[0])
    result["E"] = a if len(x) <= 2048 else read_grid(normal_engine, x, starts, 4096, 1024, shared)[0]
    result["F_record"] = d if all(np.array_equal(u, v) for u, v in zip(shared, pooled_stats)) else np.interp(
        clock, right, read_grid(normal_engine, pooled, starts, shared_stats=pooled_stats)[0])
    if local_d2 is None:
        local_d2 = read_grid(normal_engine, pooled, starts)[0]
    result["F_local"] = aligned_logits(local_d2, len(x), 2, "right")
    if any(z.shape != (len(x),) or not np.isfinite(z).all() for z in result.values()):
        raise ValueError("Non-finite or misaligned A–G score")
    return result, error
