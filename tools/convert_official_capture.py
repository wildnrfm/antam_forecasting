"""Convert the captured data of the official Antam price chart into the price file that the project reads.

Run from the project folder:

    python tools/convert_official_capture.py data/raw/antam/official_chart_capture_2026-11-22.json data/raw/antam/Antam_official_chart.csv

Input  JSON copied from the chart object on logammulia.com/harga-emas (tab "Harga Beli", range 2010-01-01 .. 2026-11-22).
       It is a list with one chart. The series "Harga Beli Emas" sits in chart["cfg"][0]["data"] as {"x": epoch_ms, "y": price};
       the same numbers are in chart["x"][0] and chart["y"][0], and the script requires both copies to agree.
Output CSV with the columns Time (ms), Gold Price, Date: the format read by src/sources.load_antam.

What the script changes, and nothing else:
  * Time zone. The chart stamps are UTC epoch milliseconds (the chart shows them in the browser's local time, WIB, UTC+7).
    The project reader takes stamps as WIB wall-clock written as if it were UTC, so 7 hours are added. A stamp at 00:00 WIB
    (17:00:00 UTC the day before) is the chart's "date only" marker and becomes 00:00:00, which the reader treats as
    "no time recorded".
  * Exact duplicate rows (same stamp and same price) are dropped; the same stamp with two different prices stops the script.
Prices are copied as they are (integers, rupiah per gram). Weekend rows are kept in the file; the reader ignores them.
The output uses "\n" line ends so that its hash is the same on every system.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import pandas as pd

SERIES_NAME = "Harga Beli Emas"
WIB_OFFSET_MS = 7 * 3600 * 1000


def load_series(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8-sig") as fh:
        charts = json.load(fh)
    if not isinstance(charts, list) or not charts:
        raise ValueError("expected a JSON list with at least one chart")
    chart = next((c for c in charts if isinstance(c, dict) and c.get("cfg")), None)
    if chart is None:
        raise ValueError("no chart with a 'cfg' series found")
    series = [s for s in chart["cfg"] if s.get("name") == SERIES_NAME]
    if len(series) != 1:
        names = [s.get("name") for s in chart["cfg"]]
        raise ValueError(f"expected exactly one series named '{SERIES_NAME}', found {names}")
    df = pd.DataFrame(series[0]["data"])
    if list(df.columns) != ["x", "y"]:
        raise ValueError(f"series rows must have exactly the keys x and y, found {list(df.columns)}")
    # the second copy of the same numbers must agree
    xs, ys = chart.get("x"), chart.get("y")
    if xs and ys:
        if not (len(xs[0]) == len(df) and len(ys[0]) == len(df)
                and (pd.Series(xs[0]).to_numpy() == df["x"].to_numpy()).all()
                and (pd.Series(ys[0]).to_numpy() == df["y"].to_numpy()).all()):
            raise ValueError("the two copies of the series (cfg and x/y) disagree")
    return df


def convert(df: pd.DataFrame) -> pd.DataFrame:
    if df["x"].isna().any() or df["y"].isna().any():
        raise ValueError("missing stamp or price")
    if ((df["y"] % 1) != 0).any() or (df["y"] <= 0).any():
        raise ValueError("prices must be positive whole rupiah")
    df = df.astype({"x": "int64", "y": "int64"}).sort_values(["x"], kind="stable").reset_index(drop=True)
    same_stamp = df[df["x"].duplicated(keep=False)]
    if not same_stamp.empty:
        conflict = same_stamp.groupby("x")["y"].nunique()
        if (conflict > 1).any():
            raise ValueError(f"the same stamp carries different prices: {conflict[conflict > 1].index.tolist()[:5]}")
    df = df.drop_duplicates(["x", "y"], keep="first").reset_index(drop=True)
    wib_ms = df["x"] + WIB_OFFSET_MS
    out = pd.DataFrame({
        "Time (ms)": wib_ms.astype("int64"),
        "Gold Price": df["y"].astype("int64"),
        "Date": pd.to_datetime(wib_ms, unit="ms").dt.strftime("%Y-%m-%d %H:%M:%S"),
    })
    if not out["Time (ms)"].is_monotonic_increasing or out["Time (ms)"].duplicated().any():
        raise ValueError("stamps are not strictly increasing after the conversion")
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    src, dst = argv[1], argv[2]
    raw = load_series(src)
    out = convert(raw)
    out.to_csv(dst, index=False, lineterminator="\n")
    with open(src, "rb") as fh:
        sha_in = hashlib.sha256(fh.read()).hexdigest()
    with open(dst, "rb") as fh:
        sha_out = hashlib.sha256(fh.read()).hexdigest()
    print(f"input : {os.path.basename(src)}  {len(raw):,} rows  sha256 {sha_in}")
    print(f"output: {os.path.basename(dst)}  {len(out):,} rows  sha256 {sha_out}")
    print(f"first : {out['Date'].iloc[0]}  {out['Gold Price'].iloc[0]:,}")
    print(f"last  : {out['Date'].iloc[-1]}  {out['Gold Price'].iloc[-1]:,}")
    print(f"exact duplicate rows dropped: {len(raw) - len(out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
