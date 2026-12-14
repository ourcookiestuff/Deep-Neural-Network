"""Czas kroku treningu i pamiec: manual vs sdpa dla roznych dlugosci kontekstu.

python bench.py block_sizes=[128,256,512] batch_size=8
"""
import time
from pathlib import Path

import torch

import plots
from model import GPT
from train import CONFIG as TRAIN_CONFIG, amp, model_config, parse_args, sync, train_step

CONFIG = dict(
    block_sizes=[128, 256, 512, 1024],
    batch_size=16,
    warmup=5,
    iters=20,
    out="runs",
)


def bench(cfg, attn, T, device):
    torch.manual_seed(0)
    net = GPT(model_config(dict(TRAIN_CONFIG, block_size=T), attn, vocab_size=65)).to(device)
    opt = torch.optim.AdamW(net.parameters())
    ctx, scaler = amp(device)
    x = torch.randint(0, 65, (cfg["batch_size"], T), device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(cfg["warmup"] + cfg["iters"]):
        sync(device)
        t0 = time.perf_counter()
        train_step(net, opt, scaler, ctx, x, x)
        sync(device)
        if i >= cfg["warmup"]:
            times.append(time.perf_counter() - t0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if device.type == "cuda" else None
    return 1000 * sorted(times)[len(times) // 2], mem


def main():
    cfg = parse_args(dict(CONFIG))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(torch.cuda.get_device_name() if device.type == "cuda" else "CPU", f"| batch {cfg['batch_size']}")
    res = dict(manual=[], sdpa=[])
    for T in cfg["block_sizes"]:
        for attn in res:
            try:
                ms, mem = bench(cfg, attn, T, device)
                print(f"T={T:5d} {attn:6s} {ms:8.1f} ms" + (f" {mem:8.0f} MB" if mem is not None else ""))
            except torch.OutOfMemoryError:
                ms, mem = None, None
                print(f"T={T:5d} {attn:6s} brak pamieci")
            res[attn].append((T, ms, mem))
            if device.type == "cuda":
                torch.cuda.empty_cache()
    plots.plot_bench(res, Path(cfg["out"]) / "bench.png")


if __name__ == "__main__":
    main()
