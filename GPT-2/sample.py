"""Generowanie tekstu wytrenowanym modelem.

python sample.py run=runs/sdpa prompt="ROMEO:" tokens=500
"""
from pathlib import Path

import torch

from model import GPT, GPTConfig
from train import amp, parse_args

CONFIG = dict(
    run="runs/sdpa",
    prompt="\n",
    tokens=500,
    temperature=0.8,
    seed=0,
)


def main():
    cfg = parse_args(dict(CONFIG))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(cfg["run"]) / "model.pt", map_location=device)
    net = GPT(GPTConfig(**ckpt["model_cfg"])).to(device).eval()
    net.load_state_dict(ckpt["net"])
    chars = ckpt["chars"]

    torch.manual_seed(cfg["seed"])
    idx = torch.tensor([[chars.index(c) for c in cfg["prompt"]]], device=device)
    with amp(device)[0]:
        out = net.generate(idx, cfg["tokens"], cfg["temperature"])
    print("".join(chars[i] for i in out[0].tolist()))


if __name__ == "__main__":
    main()
