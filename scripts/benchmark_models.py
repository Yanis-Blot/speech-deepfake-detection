"""inference time and memory of every model, same input and same conditions.

python -m scripts.benchmark_models --device cuda
python -m scripts.benchmark_models --device cpu --batch-sizes 1 --runs 30
"""

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch

from src.models import MODELS, build_model

SAMPLE_RATE = 16000
DURATION_S = 4.0


def make_inputs(batch_size, device):
    # same input as in training/test: 4 s clips, no padding
    n_samples = int(SAMPLE_RATE * DURATION_S)
    return {
        "waveform": 0.1 * torch.randn(batch_size, n_samples, device=device),
        "attention_mask": torch.ones(batch_size, n_samples, dtype=torch.bool, device=device),
    }


def sync(device):
    # gpu calls are asynchronous: wait for them to finish before reading the clock
    if device.type == "cuda":
        torch.cuda.synchronize()


def measure_time(model, inputs, device, n_warmup, n_runs):
    times = []
    with torch.inference_mode():
        for i in range(n_warmup + n_runs):
            sync(device)
            start = time.perf_counter()
            model(**inputs)
            sync(device)
            if i >= n_warmup:
                times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def measure_gpu_memory(model, inputs):
    # weights already on the gpu, then peak during one forward pass
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    weights = torch.cuda.memory_allocated()
    with torch.inference_mode():
        model(**inputs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return weights / 2**20, peak / 2**20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)

    # conditions of the measure, to report with the results
    print("torch", torch.__version__, "| device:", device, end="")
    if device.type == "cuda":
        print(" |", torch.cuda.get_device_name(0))
    else:
        print(" | cpu threads:", torch.get_num_threads())

    rows = []
    for name in args.models:
        # weights don't change speed or memory: no checkpoint needed
        model = build_model(name).to(device).eval()
        n_params = sum(p.numel() for p in model.parameters())
        size_mb = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()]) / 2**20

        for batch_size in args.batch_sizes:
            inputs = make_inputs(batch_size, device)
            times = measure_time(model, inputs, device, args.warmup, args.runs)

            row = {
                "model": name,
                "device": device.type,
                "batch_size": batch_size,
                "params": n_params,
                "weights_mb": round(size_mb, 2),
                "median_ms": round(float(np.median(times)), 2),
                "p5_ms": round(float(np.percentile(times, 5)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
                "ms_per_clip": round(float(np.median(times)) / batch_size, 3),
                "clips_per_s": round(batch_size * 1000 / float(np.median(times)), 1),
            }
            if device.type == "cuda":
                weights_gpu, peak = measure_gpu_memory(model, inputs)
                row["gpu_peak_mb"] = round(peak, 1)
                row["gpu_activations_mb"] = round(peak - weights_gpu, 1)

            rows.append(row)
            print(row, flush=True)

        # free the model before the next one
        del model, inputs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = Path("results") / f"benchmark_{device.type}.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("\nsaved to", out_path)


if __name__ == "__main__":
    main()
