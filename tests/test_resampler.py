from __future__ import annotations

import builtins
import json

import numpy as np
import pytest
from demucs_onnx._audio import _resample_audio

from demucs_onnx_worker import cli, events
from demucs_onnx_worker.resampler import ResamplerMissing, require_soxr


@pytest.fixture
def no_soxr(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "soxr":
            raise ImportError("No module named 'soxr'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_soxr_is_installed() -> None:
    assert require_soxr()


def test_check_resampler_flag(capsys) -> None:
    assert cli.main(["--check-resampler"]) == 0
    assert capsys.readouterr().out.startswith("soxr ")


def test_check_resampler_flag_fails_without_soxr(no_soxr, capsys) -> None:
    assert cli.main(["--check-resampler"]) == 1
    assert "soxr is missing" in capsys.readouterr().err


def test_missing_soxr_raises(no_soxr) -> None:
    with pytest.raises(ResamplerMissing, match="linear interpolation"):
        require_soxr()


def test_worker_stops_before_separating_without_soxr(no_soxr, capsys, monkeypatch) -> None:
    def never(_args):
        raise AssertionError("the worker went on without soxr")

    monkeypatch.setattr(cli, "_run", never)
    try:
        assert cli.main(["song.wav", "--progress-json"]) == 1
    finally:
        events.set_enabled(False)
    out = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.startswith("{")]
    assert out[-1]["event"] == "error"
    assert "soxr is missing" in out[-1]["message"]


def tone_db(audio: np.ndarray, rate: int, hz: float) -> tuple[float, float]:
    """(level of the ``hz`` tone, level of everything else) in dB re amplitude 1."""
    skip = rate // 10
    y = audio[skip:-skip].astype(np.float64)
    t = np.arange(skip, skip + y.size) / rate
    basis = np.stack([np.sin(2 * np.pi * hz * t), np.cos(2 * np.pi * hz * t)], axis=1)
    coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
    rest = y - basis @ coef
    amplitude = float(np.hypot(*coef))
    rest_peak = float(np.sqrt(np.mean(rest**2)) * np.sqrt(2))
    return 20 * np.log10(amplitude), 20 * np.log10(max(rest_peak, 1e-12))


@pytest.mark.parametrize("hz", [100.0, 1000.0, 11000.0, 15000.0, 19000.0])
def test_48k_to_44k1_keeps_the_passband(hz: float) -> None:
    # Linear interpolation is 2.5 dB down at 15 kHz with images at -40 dB.
    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * hz * t).astype(np.float32)
    out = _resample_audio(np.stack([tone, tone]), 48000, 44100)
    assert out.shape == (2, 44100)
    level, rest = tone_db(out[0], 44100, hz)
    assert abs(level) < 0.1
    assert rest < -90.0


def test_48k_to_44k1_removes_what_44k1_cannot_hold() -> None:
    t = np.arange(48000) / 48000
    tone = np.sin(2 * np.pi * 23000.0 * t).astype(np.float32)
    out = _resample_audio(np.stack([tone, tone]), 48000, 44100)
    skip = 4410
    rms = float(np.sqrt(np.mean(out[0, skip:-skip].astype(np.float64) ** 2)))
    assert 20 * np.log10(max(rms, 1e-12)) < -90.0
