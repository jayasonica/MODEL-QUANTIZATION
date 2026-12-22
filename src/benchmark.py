
import os
import torch
import time

def get_directory_size(path):
    total_size = 0

    for root, directories, files in os.walk(path):
        for filename in files:
            file_path = os.path.join(root, filename)
            total_size += os.path.getsize(file_path)

    return total_size


def print_size(label, size):
    print(label, round(size / (1024 ** 2), 2), "MB")


original_size = get_directory_size("models/original")
quantized_size = get_directory_size("models/dynamic_int8")

print_size("Original Model Size:", original_size)
print_size("Quantized Model Size:", quantized_size)

compression_ratio = original_size / quantized_size

print("Compression Ratio:", round(compression_ratio, 2))


def measure_latency(model, inputs, iterations=30, warmup=5):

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
