#!/usr/bin/env python3
"""
Omega-ready UF-CHERS raw spectral-point viewer for DIII-D.

This script is based on the UF-CHERS OMFIT module logic that loads raw
signals named TIF01 ... TIF16.  It retrieves the full raw time trace for a
chosen shot, then plots 8 raw data points versus wavelength for a manually
chosen time window around a manually chosen time point.

Example on omega:

    python ufchers_raw_spectrum_omega.py \
        --shot 194371 \
        --time-ms 4102.0 \
        --window-ms 0.05 \
        --channels 1-8 \
        --outdir ./ufchers_raw_194371

For the other 8-channel spectral group:

    python ufchers_raw_spectrum_omega.py --shot 194371 --time-ms 4102.0 --channels 9-16

Notes
-----
- Requires Python MDSplus, numpy, and matplotlib on omega.
- Default MDSplus server is atlas.gat.com:8000.
- Default wavelength grid is taken from the uploaded UF-CHERS module settings:
  [528.13, 528.39, 528.65, 528.91, 529.17, 529.43, 529.70, 529.96] nm.
- Data are cached as .npz in the output directory, so changing only the time
  window does not re-download the full shot.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

# Use a non-interactive backend by default for terminal/batch execution.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_WAVELENGTH_NM = np.array(
    [528.13, 528.39, 528.65, 528.91, 529.17, 529.43, 529.70, 529.96],
    dtype=float,
)


def parse_channels(text: str) -> List[int]:
    """Parse strings such as '1-8', '9-16', or '1,2,3,4,5,6,7,8'."""
    text = str(text).strip()
    if "-" in text and "," not in text:
        a, b = text.split("-", 1)
        a, b = int(a), int(b)
        step = 1 if b >= a else -1
        return list(range(a, b + step, step))
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_wavelengths(text: str | None, expected_len: int) -> np.ndarray:
    if text is None or str(text).strip().lower() in {"default", "module"}:
        wave = DEFAULT_WAVELENGTH_NM.copy()
    else:
        wave = np.array([float(x.strip()) for x in str(text).split(",") if x.strip()], dtype=float)
    if len(wave) != expected_len:
        raise ValueError(
            f"Need exactly {expected_len} wavelength values for {expected_len} channels, "
            f"but got {len(wave)}."
        )
    return wave


def mds_to_numpy(mds_obj) -> np.ndarray:
    """Convert an MDSplus object to a NumPy array."""
    if hasattr(mds_obj, "data"):
        return np.asarray(mds_obj.data())
    return np.asarray(mds_obj)


def connect_mds(server: str, tree: str, shot: int):
    try:
        import MDSplus  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Could not import MDSplus. On omega, load/use an environment with the "
            "MDSplus Python package before running this script."
        ) from exc

    conn = MDSplus.Connection(server)
    # ptdata(...) often works without opening a tree, but opening D3D makes the
    # fallback raw node expressions such as \\TIF01 available when possible.
    try:
        conn.openTree(tree, int(shot))
    except Exception as exc:
        print(f"Warning: conn.openTree({tree!r}, {shot}) failed; will still try ptdata(...). ({exc})")
    return conn


def get_signal_data_and_time(conn, signal: str, shot: int) -> Tuple[np.ndarray, np.ndarray, str, str]:
    """Retrieve one DIII-D pointname and its time base with several fallbacks."""
    signal = signal.upper()
    pairs = [
        (f'ptdata("{signal}", {int(shot)})', f'dim_of(ptdata("{signal}", {int(shot)}))'),
        (f'PTDATA("{signal}", {int(shot)})', f'dim_of(PTDATA("{signal}", {int(shot)}))'),
        (f'\\{signal}', f'dim_of(\\{signal})'),
        (signal, f'dim_of({signal})'),
    ]

    errors = []
    for data_expr, time_expr in pairs:
        try:
            data = mds_to_numpy(conn.get(data_expr)).astype(np.float64, copy=False).squeeze()
            time = mds_to_numpy(conn.get(time_expr)).astype(np.float64, copy=False).squeeze()
            if data.ndim != 1 or time.ndim != 1:
                raise ValueError(f"data/time are not 1-D: data shape={data.shape}, time shape={time.shape}")
            if len(data) == 0:
                raise ValueError("empty data array")
            if len(time) != len(data):
                raise ValueError(f"time length {len(time)} != data length {len(data)}")
            return data, time, data_expr, time_expr
        except Exception as exc:
            errors.append(f"{data_expr} / {time_expr}: {exc}")

    msg = "\n  ".join(errors[-4:])
    raise RuntimeError(f"Failed to read {signal} for shot {shot}. Tried:\n  {msg}")


def maybe_convert_time_to_ms(time: np.ndarray) -> np.ndarray:
    """Best-effort unit guard. DIII-D ptdata time is usually already in ms."""
    time = np.asarray(time, dtype=float)
    finite = time[np.isfinite(time)]
    if finite.size == 0:
        return time
    span = np.nanmax(finite) - np.nanmin(finite)
    # If the full discharge spans only a few seconds numerically, assume seconds.
    if 0 < span < 100.0:
        return time * 1000.0
    return time


def cache_file_name(shot: int, channels: Sequence[int], dtype: str) -> str:
    ch_key = "_".join(str(c) for c in channels)
    return f"ufchers_raw_shot{int(shot)}_ch{ch_key}_{dtype}.npz"


def load_ufchers_raw(
    shot: int,
    channels: Sequence[int],
    server: str,
    tree: str,
    cache_dir: Path,
    force_reload: bool = False,
    dtype: str = "float32",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Retrieve full-shot UF-CHERS raw signals TIFxx.

    Returns
    -------
    time_ms : array, shape (ntime,)
    data : array, shape (nchannel, ntime)
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / cache_file_name(shot, channels, dtype)

    if cache_path.exists() and not force_reload:
        print(f"Loading cached raw data: {cache_path}")
        cached = np.load(cache_path, allow_pickle=False)
        return cached["time_ms"], cached["data"]

    conn = connect_mds(server=server, tree=tree, shot=shot)
    time_ref = None
    rows = []

    for ch in channels:
        signal = f"TIF{int(ch):02d}"
        print(f"Retrieving {signal} for shot {shot} ...", flush=True)
        data_ch, time_ch, data_expr, time_expr = get_signal_data_and_time(conn, signal, shot)
        time_ch = maybe_convert_time_to_ms(time_ch)
        print(f"  ok: {signal}, n={len(data_ch)}, data_expr={data_expr}")

        if time_ref is None:
            time_ref = time_ch
            rows.append(data_ch)
        else:
            if len(time_ch) == len(time_ref) and np.allclose(time_ch, time_ref, rtol=0, atol=1e-9):
                rows.append(data_ch)
            else:
                print(f"  warning: time base differs for {signal}; interpolating to first channel time base")
                rows.append(np.interp(time_ref, time_ch, data_ch, left=np.nan, right=np.nan))

    if time_ref is None:
        raise RuntimeError("No channels were retrieved.")

    data = np.vstack(rows)
    if dtype == "float32":
        data = data.astype(np.float32)
    elif dtype == "float64":
        data = data.astype(np.float64)
    else:
        raise ValueError("dtype must be 'float32' or 'float64'.")

    print(f"Saving cache: {cache_path}")
    np.savez_compressed(
        cache_path,
        shot=np.array([int(shot)], dtype=np.int64),
        channels=np.asarray(channels, dtype=np.int16),
        time_ms=np.asarray(time_ref, dtype=np.float64),
        data=data,
    )
    return np.asarray(time_ref, dtype=np.float64), data


def spectrum_at_time_window(
    time_ms: np.ndarray,
    data: np.ndarray,
    center_ms: float,
    window_ms: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, Tuple[float, float]]:
    """Average raw signal over center_ms +/- window_ms/2 for each channel."""
    if window_ms <= 0:
        raise ValueError("window_ms must be positive.")
    t0 = float(center_ms) - 0.5 * float(window_ms)
    t1 = float(center_ms) + 0.5 * float(window_ms)
    mask = (time_ms >= t0) & (time_ms <= t1)
    n = int(np.count_nonzero(mask))

    if n == 0:
        idx = int(np.nanargmin(np.abs(time_ms - center_ms)))
        print(
            f"Warning: no samples found in [{t0}, {t1}] ms. "
            f"Using nearest sample at t={time_ms[idx]:.6f} ms."
        )
        y_mean = data[:, idx].astype(float)
        y_std = np.zeros(data.shape[0], dtype=float)
        return np.array([time_ms[idx]]), y_mean, y_std, 1, (time_ms[idx], time_ms[idx])

    y = data[:, mask].astype(float)
    y_mean = np.nanmean(y, axis=1)
    y_std = np.nanstd(y, axis=1)
    return time_ms[mask], y_mean, y_std, n, (t0, t1)


def plot_spectrum(
    wavelengths_nm: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    shot: int,
    channels: Sequence[int],
    center_ms: float,
    window_ms: float,
    nsamples: int,
    outpath: Path,
    show_errorbar: bool = True,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.8), dpi=150)
    if show_errorbar and nsamples > 1:
        ax.errorbar(wavelengths_nm, y_mean, yerr=y_std, marker="o", linestyle="none", capsize=3)
    else:
        ax.plot(wavelengths_nm, y_mean, marker="o", linestyle="none")
    for x, y, ch in zip(wavelengths_nm, y_mean, channels):
        ax.annotate(str(ch), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Raw UF-CHERS signal (arb. / MDS units)")
    ax.set_title(
        f"DIII-D {shot}: UF-CHERS raw spectrum\n"
        f"t={center_ms:.6g} ms, window={window_ms:.6g} ms, n={nsamples}"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    print(f"Saved spectrum plot: {outpath}")


def plot_time_traces(
    time_ms: np.ndarray,
    data: np.ndarray,
    channels: Sequence[int],
    shot: int,
    center_ms: float,
    window_ms: float,
    pad_ms: float,
    outpath: Path,
) -> None:
    t0 = center_ms - 0.5 * window_ms - pad_ms
    t1 = center_ms + 0.5 * window_ms + pad_ms
    mask = (time_ms >= t0) & (time_ms <= t1)
    if np.count_nonzero(mask) == 0:
        print("Skipping time-trace plot: no samples in requested plotting range.")
        return

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    for i, ch in enumerate(channels):
        ax.plot(time_ms[mask], data[i, mask], lw=1.0, label=f"ch{ch}")
    ax.axvspan(center_ms - 0.5 * window_ms, center_ms + 0.5 * window_ms, alpha=0.2)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Raw UF-CHERS signal (arb. / MDS units)")
    ax.set_title(f"DIII-D {shot}: selected raw traces around t={center_ms:.6g} ms")
    ax.legend(ncol=4, fontsize=8, frameon=False)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)
    print(f"Saved time-trace plot: {outpath}")


def save_spectrum_table(
    outpath: Path,
    shot: int,
    channels: Sequence[int],
    wavelengths_nm: np.ndarray,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    center_ms: float,
    window_ms: float,
    nsamples: int,
) -> None:
    header = (
        f"shot={shot}, center_ms={center_ms}, window_ms={window_ms}, nsamples={nsamples}\n"
        "channel,wavelength_nm,raw_mean,raw_std"
    )
    table = np.column_stack([np.asarray(channels, dtype=int), wavelengths_nm, y_mean, y_std])
    np.savetxt(outpath, table, delimiter=",", header=header, comments="", fmt=["%d", "%.8g", "%.12g", "%.12g"])
    print(f"Saved spectrum table: {outpath}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieve and plot DIII-D UF-CHERS raw spectral points.")
    parser.add_argument("--shot", type=int, required=True, help="DIII-D shot number")
    parser.add_argument("--time-ms", type=float, required=True, help="Center time for spectral snapshot [ms]")
    parser.add_argument("--window-ms", type=float, default=0.05, help="Averaging window width centered on --time-ms [ms]")
    parser.add_argument("--channels", type=str, default="1-8", help="8-channel spectral group, e.g. '1-8' or '9-16'")
    parser.add_argument("--wavelengths", type=str, default="default", help="Comma-separated 8 wavelength values [nm], or 'default'")
    parser.add_argument("--server", type=str, default="atlas.gat.com:8000", help="MDSplus server")
    parser.add_argument("--tree", type=str, default="D3D", help="MDSplus tree fallback, default D3D")
    parser.add_argument("--outdir", type=str, default="./ufchers_raw_output", help="Output/cache directory")
    parser.add_argument("--force-reload", action="store_true", help="Ignore cache and re-retrieve from MDSplus")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32", help="Cached data dtype")
    parser.add_argument("--no-errorbar", action="store_true", help="Do not show std error bars from the averaging window")
    parser.add_argument("--plot-time-traces", action="store_true", help="Also save a raw time-trace plot around the selected time")
    parser.add_argument("--trace-pad-ms", type=float, default=0.5, help="Extra time range on each side for --plot-time-traces [ms]")
    args = parser.parse_args(argv)

    channels = parse_channels(args.channels)
    if len(channels) != 8:
        raise ValueError(f"This viewer expects exactly 8 channels; got {len(channels)} from {args.channels!r}.")
    wavelengths_nm = parse_wavelengths(args.wavelengths, expected_len=len(channels))

    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    time_ms, data = load_ufchers_raw(
        shot=args.shot,
        channels=channels,
        server=args.server,
        tree=args.tree,
        cache_dir=outdir,
        force_reload=args.force_reload,
        dtype=args.dtype,
    )

    selected_time, y_mean, y_std, nsamples, trange = spectrum_at_time_window(
        time_ms=time_ms,
        data=data,
        center_ms=args.time_ms,
        window_ms=args.window_ms,
    )

    ch_key = "_".join(str(c) for c in channels)
    stem = f"ufchers_raw_spectrum_shot{args.shot}_t{args.time_ms:g}ms_w{args.window_ms:g}ms_ch{ch_key}"
    png_path = outdir / f"{stem}.png"
    csv_path = outdir / f"{stem}.csv"

    plot_spectrum(
        wavelengths_nm=wavelengths_nm,
        y_mean=y_mean,
        y_std=y_std,
        shot=args.shot,
        channels=channels,
        center_ms=args.time_ms,
        window_ms=args.window_ms,
        nsamples=nsamples,
        outpath=png_path,
        show_errorbar=not args.no_errorbar,
    )
    save_spectrum_table(
        outpath=csv_path,
        shot=args.shot,
        channels=channels,
        wavelengths_nm=wavelengths_nm,
        y_mean=y_mean,
        y_std=y_std,
        center_ms=args.time_ms,
        window_ms=args.window_ms,
        nsamples=nsamples,
    )

    print("Selected actual time range [ms]:", trange)
    print("Number of samples in average:", nsamples)
    print("Spectrum values:")
    for ch, wav, val, sig in zip(channels, wavelengths_nm, y_mean, y_std):
        print(f"  ch{ch:02d}: wavelength={wav:9.4f} nm, mean={val: .8e}, std={sig: .8e}")

    if args.plot_time_traces:
        trace_png = outdir / f"ufchers_raw_traces_shot{args.shot}_t{args.time_ms:g}ms_ch{ch_key}.png"
        plot_time_traces(
            time_ms=time_ms,
            data=data,
            channels=channels,
            shot=args.shot,
            center_ms=args.time_ms,
            window_ms=args.window_ms,
            pad_ms=args.trace_pad_ms,
            outpath=trace_png,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
