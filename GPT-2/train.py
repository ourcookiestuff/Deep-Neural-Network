"""Trening GPT-2 na Tiny Shakespeare.

python train.py               # manual i sdpa
python train.py attn=manual   # jeden wariant
"""
import json
import math
import sys
import time
import urllib.request
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

import plots
from model import GPT, GPTConfig

CONFIG = dict(
    attn="all",
    n_layer=6,
    n_head=6,
    n_embd=384,
    block_size=256,
    dropout=0.2,
    batch_size=64,
    max_iters=5000,
    lr=1e-3,
    min_lr=1e-4,
    warmup_iters=100,
    weight_decay=0.1,
    eval_interval=250,
    eval_iters=200,
    sample_tokens=1000,
    seed=1337,
    out="runs",
)

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = Path("data/input.txt")


def parse_args(cfg):
    for arg in sys.argv[1:]:
        k, v = arg.split("=", 1)
        if k not in cfg:
            sys.exit(f"nieznana opcja {k}")
        try:
            cfg[k] = json.loads(v)
        except json.JSONDecodeError:
            cfg[k] = v
    return cfg


def get_data(device):
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    text = DATA_PATH.read_text(encoding="utf-8")
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text], dtype=torch.long, device=device)
    n = int(0.9 * len(ids))
    print(f"{len(text):,} znakow, slownik {len(chars)}")
    return dict(train=ids[:n], val=ids[n:]), chars


def get_batch(data, cfg, gen):
    T = cfg["block_size"]
    ix = torch.randint(len(data) - T - 1, (cfg["batch_size"],), generator=gen).to(data.device)
    chunk = data[ix[:, None] + torch.arange(T + 1, device=data.device)]
    return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def estimate_loss(net, data, cfg, ctx):
    net.eval()
    out = {}
    for split, d in data.items():
        gen = torch.Generator().manual_seed(0)
        losses = []
        for _ in range(cfg["eval_iters"]):
            with ctx:
                losses.append(net(*get_batch(d, cfg, gen))[1].item())
        out[split] = sum(losses) / len(losses)
    net.train()
    return out


def lr_at(cfg, it):
    if it < cfg["warmup_iters"]:
        return cfg["lr"] * (it + 1) / cfg["warmup_iters"]
    p = (it - cfg["warmup_iters"]) / (cfg["max_iters"] - cfg["warmup_iters"])
    return cfg["min_lr"] + 0.5 * (1 + math.cos(math.pi * p)) * (cfg["lr"] - cfg["min_lr"])


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def amp(device):
    dtype = None
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    ctx = torch.autocast(device.type, dtype=dtype) if dtype else nullcontext()
    return ctx, torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)


def train_step(net, opt, scaler, ctx, x, y):
    with ctx:
        _, loss = net(x, y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)


def model_config(cfg, attn, vocab_size):
    return GPTConfig(vocab_size=vocab_size, block_size=cfg["block_size"], n_layer=cfg["n_layer"],
                     n_head=cfg["n_head"], n_embd=cfg["n_embd"], dropout=cfg["dropout"], attn=attn)


def train(cfg, attn, data, chars, device):
    torch.manual_seed(cfg["seed"])
    mcfg = model_config(cfg, attn, len(chars))
    net = GPT(mcfg).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], betas=(0.9, 0.99), weight_decay=cfg["weight_decay"])
    ctx, scaler = amp(device)
    gen = torch.Generator().manual_seed(cfg["seed"])
    print(f"\n{attn}: {sum(p.numel() for p in net.parameters()):,} parametrow, {device}")
    out = Path(cfg["out"]) / attn
    out.mkdir(parents=True, exist_ok=True)

    hist = dict(iter=[], train_loss=[], val_loss=[], time=[])
    step_times = []
    for it in range(cfg["max_iters"] + 1):
        if it % cfg["eval_interval"] == 0 or it == cfg["max_iters"]:
            losses = estimate_loss(net, data, cfg, ctx)
            for k, v in zip(hist, (it, losses["train"], losses["val"], sum(step_times))):
                hist[k].append(v)
            print(f"[{it}/{cfg['max_iters']}] train loss {losses['train']:.4f} | val loss {losses['val']:.4f} | "
                  f"czas treningu {sum(step_times):.0f}s")
            if losses["val"] == min(hist["val_loss"]):
                torch.save(dict(net=net.state_dict(), model_cfg=asdict(mcfg), chars=chars, iter=it), out / "model.pt")
        if it == cfg["max_iters"]:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(cfg, it)
        x, y = get_batch(data["train"], cfg, gen)
        sync(device)
        t0 = time.perf_counter()
        train_step(net, opt, scaler, ctx, x, y)
        sync(device)
        step_times.append(time.perf_counter() - t0)

    best = torch.load(out / "model.pt", map_location=device)
    net.load_state_dict(best["net"])
    net.eval()
    with ctx:
        ids = net.generate(torch.tensor([[chars.index("\n")]], device=device), cfg["sample_tokens"], temperature=0.8)
    text = "".join(chars[i] for i in ids[0].tolist())
    (out / "samples.txt").write_text(text, encoding="utf-8")
    print(f"--- probka ---\n{text[:500]}\n---")

    ms = 1000 * sorted(step_times[10:])[len(step_times[10:]) // 2]  # mediana bez rozgrzewki
    stats = dict(ms_per_iter=ms, train_time=sum(step_times), best_val=min(hist["val_loss"]), best_iter=best["iter"])
    print(f"{attn}: {ms:.1f} ms/iter, czas treningu {stats['train_time']:.0f}s, najlepszy val loss {stats['best_val']:.4f} (iteracja {best['iter']})")
    (out / "history.json").write_text(json.dumps(dict(cfg=dict(cfg, attn=attn), stats=stats, **hist), indent=2))
    return dict(hist=hist, stats=stats)


def main():
    cfg = parse_args(dict(CONFIG))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(torch.cuda.get_device_name() if device.type == "cuda" else "CPU")
    data, chars = get_data(device)
    variants = ["manual", "sdpa"] if cfg["attn"] == "all" else [cfg["attn"]]
    results = {attn: train(cfg, attn, data, chars, device) for attn in variants}
    plots.plot_comparison(results, Path(cfg["out"]) / "comparison.png")


if __name__ == "__main__":
    main()
