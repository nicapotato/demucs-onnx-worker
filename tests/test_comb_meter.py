"""The tone meter, and the frame-locked comb it measures in this worker's output.

Baseline for the model test (CPU, 12 s synthetic clip, blocks of 128 periods): the
stems that should be silent (bass, vocals, piano) are 100% locked at -92 to
-103 dBFS; no audible stem is. ``decomb`` takes those bands down by 8 to 15 dB and
to 0% locked. The model test is skipped when the ONNX file is not on this machine.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from demucs_onnx_worker import separate
from demucs_onnx_worker.model_path import find_model

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("comb_meter", ROOT / "scripts" / "comb_meter.py")
assert _spec is not None and _spec.loader is not None
comb_meter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(comb_meter)

SR = comb_meter.SAMPLE_RATE
CLIP_BLOCK_PERIODS = 128  # the 12 s clip holds three blocks
# A locked band louder than this is the fault the meter was written for: stem sets
# from August had it at -65 dBFS, current workers leave it under -90.
MAX_LOCKED_DBFS = -85.0
MIN_DECOMB_DROP_DB = 6.0


def noise(seconds: float, rms: float, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(seconds * SR)) * rms


def comb(samples: int, rms: float, period: int, band: tuple[float, float]) -> np.ndarray:
    rng = np.random.default_rng(1)
    lines = np.arange(int(np.ceil(band[0] * period / SR)), int(np.floor(band[1] * period / SR)))
    spectrum = np.zeros(period // 2 + 1, dtype=np.complex128)
    spectrum[lines] = np.exp(2j * np.pi * rng.random(lines.size))
    pattern = np.fft.irfft(spectrum, period)
    pattern *= rms / np.sqrt(np.mean(pattern**2))
    return np.tile(pattern, samples // period + 1)[:samples]


def test_noise_alone_is_not_locked() -> None:
    for row in comb_meter.measure(noise(30, 0.1)):
        assert abs(row["over_control_db"]) < 1.5
        assert row["locked_pct"] == 0.0


def test_comb_is_found_at_its_level_in_its_band() -> None:
    x = noise(30, 1e-4)
    x += comb(x.size, 1e-3, comb_meter.PERIOD, (11000.0, 16000.0))
    low, high = comb_meter.measure(x)
    assert high["level_dbfs"] == pytest.approx(-60.0, abs=0.5)
    assert high["locked_pct"] == 100.0
    assert low["locked_pct"] == 0.0


def test_other_periods_are_not_reported() -> None:
    x = noise(30, 1e-4)
    x += comb(x.size, 1e-3, 1000, (2000.0, 16000.0))
    for row in comb_meter.measure(x):
        assert row["locked_pct"] == 0.0


def clip() -> np.ndarray:
    """The parity clip of demucs-mac-silicon: tones plus noise bursts, 12 s stereo."""
    rng = np.random.default_rng(1234)
    t = np.arange(SR * 12) / SR
    left = 0.25 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 659 * t)
    burst = (np.sin(2 * np.pi * 2 * t) > 0.6) * rng.standard_normal(t.size) * 0.1
    right = 0.2 * np.sin(2 * np.pi * 330 * t + 0.3) + burst
    return np.stack([left + burst * 0.5, right]).astype(np.float32)


@pytest.fixture(scope="module")
def session():
    try:
        model = find_model(ROOT)
    except FileNotFoundError:
        pytest.skip("no htdemucs_6s ONNX file (run: scripts/fetch_model.sh)")
    return separate.open_session(model, separate.CPU_ONLY)[0]


def measure_stems(stems: dict[str, np.ndarray]) -> dict[str, list[dict[str, float]]]:
    audio = dict(stems, mix=np.sum(list(stems.values()), axis=0))
    return {
        # Same mono downmix as the script uses for files.
        name: comb_meter.measure(a.sum(axis=0) * np.sqrt(0.5), block_periods=CLIP_BLOCK_PERIODS)
        for name, a in audio.items()
    }


def locked_bands(measured: dict[str, list[dict[str, float]]]) -> dict[tuple[str, float], float]:
    return {
        (stem, row["band_lo_hz"]): row["level_dbfs"]
        for stem, rows in measured.items()
        for row in rows
        if row["locked_pct"] == 100.0
    }


def test_comb_stays_inaudible_and_decomb_removes_it(session) -> None:
    mix = clip()
    plain = separate.separate_array(session, mix)
    clean = separate.separate_array(session, mix, decomb=True)

    before = measure_stems(plain)
    was_locked = locked_bands(before)
    assert was_locked, "baseline has no locked band: the clip no longer shows the comb"
    for (stem, band), level in was_locked.items():
        assert level < MAX_LOCKED_DBFS, f"{stem} {band:.0f} Hz: comb at {level:.1f} dBFS"
    for row in before["mix"]:
        assert row["locked_pct"] == 0.0, f"comb audible in the stem mix: {row}"

    after = measure_stems(clean)
    assert locked_bands(after) == {}
    for (stem, band), level in was_locked.items():
        now = next(r for r in after[stem] if r["band_lo_hz"] == band)["level_dbfs"]
        assert level - now >= MIN_DECOMB_DROP_DB, f"{stem} {band:.0f} Hz: {level:.1f} -> {now:.1f}"

    for name in separate.SOURCES:
        removed = plain[name] - clean[name]
        assert float(np.sqrt(np.mean(removed**2))) < 10 ** (-90 / 20), name
        if float(np.sqrt(np.mean(plain[name] ** 2))) > 10 ** (-40 / 20):
            # Stems that carry the clip's audio: nothing a 16-bit file could hold.
            assert float(np.abs(removed).max()) < 1.0 / 32768.0, name
