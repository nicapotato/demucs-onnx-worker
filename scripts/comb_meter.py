#!/usr/bin/env python3
"""Measure the frame-locked comb that htdemucs leaves in its stems.

htdemucs runs an STFT with a 1024-sample hop. Whatever the network adds identically
to every frame comes out of the inverse STFT as a signal that repeats every 1024
samples: a comb of steady tones at multiples of 44100 / 1024 = 43.07 Hz, heard as a
constant high-pitched digital tone under the stem.

The meter averages each block of audio over whole 1024-sample periods ("folding").
Anything that does not repeat at exactly that period averages away; the comb stays.
The same fold at 1019 and 1031 samples, periods the model has no reason to prefer,
is the control: it shows how much ordinary music survives the averaging.

    comb_meter.py STEMS_DIR            every stem in the folder, plus their sum
    comb_meter.py vocals.wav other.mp3 single files
    comb_meter.py STEMS_DIR --without guitar --json

WAV at 44.1 kHz is read directly. Anything else (MP3, other rates) goes through
ffmpeg, which must then be on PATH.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 44100
PERIOD = 1024  # htdemucs STFT hop
CONTROL_PERIODS = (1019, 1031)
BLOCK_PERIODS = 256  # about 5.9 s per block
BANDS: tuple[tuple[float, float], ...] = ((2000.0, 11000.0), (11000.0, 16000.0))
LOCKED_RATIO = 4.0  # a block counts as locked when the fold is 6 dB over the control
STEMS = ("drums", "bass", "other", "vocals", "guitar", "piano")
AUDIO_SUFFIXES = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


def _db(power: float) -> float:
    return float(10.0 * np.log10(max(float(power), 1e-30)))


def _read_wav(path: Path) -> tuple[np.ndarray, int] | None:
    """Mono float64 from a PCM16 WAV, or None when ``wave`` cannot read the file."""
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getsampwidth() != 2:
                return None
            rate = wf.getframerate()
            channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
    except (wave.Error, EOFError):
        return None
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    frames = pcm.reshape(-1, channels)
    if channels == 2:
        # Same downmix as `ffmpeg -ac 1`, so WAV and MP3 stems read on one scale.
        return frames.sum(axis=1) * np.sqrt(0.5), rate
    return frames.mean(axis=1), rate


def load_mono(path: Path) -> np.ndarray:
    """Mono float64 at 44.1 kHz."""
    if path.suffix.lower() == ".wav":
        got = _read_wav(path)
        if got is not None and got[1] == SAMPLE_RATE:
            return got[0]
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"{path}: needs ffmpeg on PATH (only 44.1 kHz PCM16 WAV is read directly)"
        )
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{path}: ffmpeg failed: {proc.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)


def fold_power(
    x: np.ndarray, period: int, blocks: int, block_periods: int, band: tuple[float, float]
) -> np.ndarray:
    """Power, per block and inside ``band``, of the part of ``x`` that repeats every ``period``."""
    used = x[: blocks * block_periods * period].reshape(blocks, block_periods, period)
    spectrum = np.abs(np.fft.rfft(used.mean(axis=1), axis=1)) ** 2 * 2.0 / (period * period)
    freqs = np.fft.rfftfreq(period, 1.0 / SAMPLE_RATE)
    return spectrum[:, (freqs >= band[0]) & (freqs < band[1])].sum(axis=1)


def measure(
    x: np.ndarray,
    *,
    block_periods: int = BLOCK_PERIODS,
    bands: tuple[tuple[float, float], ...] = BANDS,
) -> list[dict[str, float]]:
    """One row per band. Raises ValueError when ``x`` is shorter than one block."""
    blocks = len(x) // (max(CONTROL_PERIODS) * block_periods)
    if blocks < 1:
        need = max(CONTROL_PERIODS) * block_periods / SAMPLE_RATE
        raise ValueError(f"audio is shorter than one {need:.1f} s block")
    rows = []
    for band in bands:
        on = fold_power(x, PERIOD, blocks, block_periods, band)
        off = np.mean(
            [fold_power(x, p, blocks, block_periods, band) for p in CONTROL_PERIODS], axis=0
        )
        excess = np.maximum(on - off, 0.0)
        rows.append({
            "band_lo_hz": band[0],
            "band_hi_hz": band[1],
            "blocks": float(blocks),
            # Level of the 1024-sample fold: comb plus whatever music survives the fold.
            "level_dbfs": _db(float(np.median(on))),
            # The same fold at the control periods: music only.
            "control_dbfs": _db(float(np.median(off))),
            "over_control_db": _db(float(np.median(on))) - _db(float(np.median(off))),
            # Share of the audio where the comb clearly stands out of the music.
            "locked_pct": float(np.mean(on > LOCKED_RATIO * off) * 100.0),
            # Loudest block, with the control level taken off.
            "peak_dbfs": _db(float(excess.max())),
        })
    return rows


def collect(paths: list[Path], without: list[str]) -> list[tuple[str, np.ndarray]]:
    """(label, audio) for each file; a folder adds every stem in it and their sum."""
    out: list[tuple[str, np.ndarray]] = []
    for path in paths:
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
            if not files:
                raise RuntimeError(f"{path}: no audio files")
            stems = {p.stem: load_mono(p) for p in files}
            ordered = [s for s in STEMS if s in stems] + [s for s in stems if s not in STEMS]
            out.extend((f"{path.name}/{name}", stems[name]) for name in ordered)
            kept = [stems[name] for name in ordered if name not in without]
            if len(kept) > 1:
                length = min(len(a) for a in kept)
                label = "mix" + "".join(f" -{name}" for name in without if name in stems)
                out.append((f"{path.name}/{label}", np.sum([a[:length] for a in kept], axis=0)))
        else:
            out.append((path.name, load_mono(path)))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure the 1024-sample frame-locked comb in separated stems."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="Stem folders or audio files")
    parser.add_argument("--without", action="append", default=[], metavar="STEM",
                        help="Leave this stem out of a folder's mix (repeatable)")
    parser.add_argument("--block-periods", type=int, default=BLOCK_PERIODS,
                        help=f"1024-sample periods averaged per block (default {BLOCK_PERIODS})")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = parser.parse_args(argv)

    results = []
    for label, audio in collect(args.paths, args.without):
        try:
            rows = measure(audio, block_periods=args.block_periods)
        except ValueError as exc:
            print(f"{label}: {exc}", file=sys.stderr)
            return 1
        results.append({"name": label, "bands": rows})

    if args.json:
        print(json.dumps(results, indent=2))
        return 0
    width = max(len(r["name"]) for r in results)
    print(f"{'':{width}}  {'band':>10}  {'fold dBFS':>9}  {'vs control':>10}  {'locked':>6}  "
          f"{'peak dBFS':>9}")
    for result in results:
        for row in result["bands"]:
            band = f"{row['band_lo_hz'] / 1000:.0f}-{row['band_hi_hz'] / 1000:.0f} kHz"
            print(f"{result['name']:{width}}  {band:>10}  {row['level_dbfs']:9.1f}  "
                  f"{row['over_control_db']:+8.1f} dB  {row['locked_pct']:5.0f}%  "
                  f"{row['peak_dbfs']:9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
