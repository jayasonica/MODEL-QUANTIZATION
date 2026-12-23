
import os
import torch
import time


from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def get_directory_size(relative_path):

    directory = PROJECT_ROOT / relative_path

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {directory}"
        )

    files = [f for f in directory.rglob("*") if f.is_file()]

    if not files:
        raise ValueError(f"No files found inside {directory}")

    total_size = sum(f.stat().st_size for f in files)

    return total_size


original_size = get_directory_size("models/original")
quantized_size = get_directory_size("models/dynamic_int8")

print("\n========== MODEL SIZE COMPARISON ==========")

print(f"Original: {original_size / (1024**2):.2f} MB")
print(f"Quantized: {quantized_size / (1024**2):.2f} MB")

compression_ratio = original_size / quantized_size

reduction = (
    (original_size - quantized_size) / original_size
) * 100

print(f"Compression Ratio: {compression_ratio:.2f}x")
print(f"Storage Reduction: {reduction:.2f}%")


def measure_latency(model, inputs, iterations=100, warmup=10):

    model.eval()

    device = next(model.parameters()).device

    def synchronize():

        if device.type == "cuda":
            torch.cuda.synchronize()

    with torch.inference_mode():

        for _ in range(warmup):
            model(**inputs)

    synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        for _ in range(iterations):
            model(**inputs)

    synchronize()

    end = time.perf_counter()

    total_time = end - start

    average_latency = (total_time / iterations) * 1000

    throughput = iterations / total_time

    print("Average Latency:", round(average_latency, 3), "ms")

    print("Throughput:", round(throughput, 2), "requests/sec")

    return average_latency, throughput
