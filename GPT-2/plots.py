from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = dict(manual="#257de0", sdpa="#f47230")


def plot_comparison(results, path):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4))
    for attn, r in results.items():
        h, col = r["hist"], COLORS[attn]
        a.plot(h["iter"], h["train_loss"], "--", lw=1.5, color=col, label=f"{attn} train")
        a.plot(h["iter"], h["val_loss"], lw=2, color=col, label=f"{attn} val")
        b.plot(h["time"], h["val_loss"], lw=2, color=col, label=attn)
    a.set(xlabel="iteracja", ylabel="cross-entropy", title="Loss vs iteracje")
    b.set(xlabel="czas treningu [s]", ylabel="val loss", title="Val loss vs czas")
    names = list(results)
    bars = c.bar(names, [results[n]["stats"]["ms_per_iter"] for n in names], color=[COLORS[n] for n in names], width=0.5)
    c.bar_label(bars, fmt="%.1f ms", padding=3)
    c.set(ylabel="ms / iteracje (mediana)", title="Czas iteracji treningu")
    for ax in (a, b, c):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    a.legend(frameon=False)
    b.legend(frameon=False)
    save(fig, path)


def plot_bench(res, path):
    has_mem = any(m is not None for rows in res.values() for _, _, m in rows)
    fig, axes = plt.subplots(1, 2 if has_mem else 1, figsize=(11 if has_mem else 5.5, 4), squeeze=False)
    for attn, rows in res.items():
        rows = [r for r in rows if r[1] is not None]
        T = [r[0] for r in rows]
        axes[0, 0].plot(T, [r[1] for r in rows], "o-", lw=2, color=COLORS[attn], label=attn)
        if has_mem:
            axes[0, 1].plot(T, [r[2] for r in rows], "o-", lw=2, color=COLORS[attn], label=attn)
    axes[0, 0].set(xlabel="dlugosc kontekstu T", ylabel="ms / krok treningu", title="Czas kroku treningu")
    if has_mem:
        axes[0, 1].set(xlabel="dlugosc kontekstu T", ylabel="szczytowa pamiec [MB]", title="Pamiec GPU")
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks([r[0] for r in next(iter(res.values()))], [str(r[0]) for r in next(iter(res.values()))])
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    save(fig, path)


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"zapisano {path}")
