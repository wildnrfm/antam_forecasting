"""Small display helpers for the notebooks (no logic that affects results)."""
from __future__ import annotations

import os

import pandas as pd

from . import config as C


def show(path: str | None, width: int = 900) -> None:
    """Display a figure file inside the notebook (the file itself stays full size on disk)."""
    from IPython.display import Image, display
    if path and os.path.exists(path):
        display(Image(filename=path, width=width))
    else:
        print(f"(figure not found: {path})")


def show_many(paths, width: int = 900) -> None:
    for p in paths:
        show(p, width)


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(C.OUT_DIR, "tables", name))


def table_path(name: str) -> str:
    return os.path.join(C.OUT_DIR, "tables", name)


def figure_path(name: str) -> str:
    return os.path.join(C.OUT_DIR, "figures", name)


def stop_if(condition: bool, message: str) -> None:
    """Stop the notebook with a readable message (used at the end of a step whose result gates the next one)."""
    if condition:
        raise RuntimeError(message)
