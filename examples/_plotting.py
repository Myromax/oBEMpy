"""Shared plotting helper of the examples (matplotlib is optional)."""

import argparse
from pathlib import Path


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--no-plot", action="store_true", help="only print the results")
    p.add_argument("--out", type=Path, help="save the figures as PNG in this folder instead of showing them")
    return p


def finish(figs, out=None):
    """Show the figures, or save them as <out>/<name>.png."""
    import matplotlib.pyplot as plt

    if out is None:
        plt.show()
        return
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.png", dpi=120, bbox_inches="tight")
        print(f"saved {out / name}.png")
    plt.close("all")
