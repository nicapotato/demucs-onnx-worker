from __future__ import annotations

import numpy as np
import pytest

from demucs_onnx_worker import decomb, separate
from demucs_onnx_worker.cli import build_parser
from demucs_onnx_worker.separate import N_CHANNELS, N_SAMPLES, SOURCES

SR = decomb.SAMPLE_RATE
SHAPE = (len(SOURCES), N_CHANNELS, N_SAMPLES)


def db(x: np.ndarray) -> float:
    return float(10 * np.log10(max(float(np.mean(np.square(x, dtype=np.float64))), 1e-30)))


def noise(shape, rms: float, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(shape) * rms).astype(np.float32)


def comb(shape, rms: float, seed: int = 1) -> np.ndarray:
    """A different comb per row: lines at multiples of 44100/1024 Hz, 2 to 16 kHz."""
    rng = np.random.default_rng(seed)
    lines = np.arange(47, 372)
    spectrum = np.zeros((*shape[:-1], decomb.PERIOD // 2 + 1), dtype=np.complex128)
    spectrum[..., lines] = np.exp(2j * np.pi * rng.random((*shape[:-1], lines.size)))
    pattern = np.fft.irfft(spectrum, decomb.PERIOD, axis=-1)
    pattern *= rms / np.sqrt(np.mean(pattern**2, axis=-1, keepdims=True))
    repeats = -(-shape[-1] // decomb.PERIOD)
    return np.tile(pattern, repeats)[..., : shape[-1]].astype(np.float32)


def test_comb_in_a_quiet_stem_is_removed() -> None:
    clean = noise(SHAPE, 1e-6)
    out = decomb.subtract_comb(clean + comb(SHAPE, 1e-5))
    assert out.shape == SHAPE and out.dtype == np.float32
    assert db(out - clean) < -100.0 - 20.0  # the comb went in at -100 dBFS


def test_audio_without_a_comb_is_left_alone() -> None:
    t = np.arange(N_SAMPLES) / SR
    audio = noise(SHAPE, 0.1) + (0.2 * np.sin(2 * np.pi * 3001.7 * t)).astype(np.float32)
    out = decomb.subtract_comb(audio)
    assert db(out - audio) < db(audio) - 50.0


def test_loud_passage_is_not_smeared_into_silence() -> None:
    # A plain fold-and-subtract puts the loud half's average, about -51 dBFS, here.
    half = N_SAMPLES // 2
    audio = np.zeros(SHAPE, dtype=np.float32)
    audio[..., :half] = noise((*SHAPE[:-1], half), 0.1)
    out = decomb.subtract_comb(audio)
    assert db(out[..., half:]) < -90.0


def test_lines_below_2_khz_are_never_touched() -> None:
    # A steady tone on a frame-rate multiple below 2 kHz looks exactly like the comb.
    t = np.arange(N_SAMPLES) / SR
    line = 20 * SR / decomb.PERIOD  # 861 Hz
    audio = np.broadcast_to((0.1 * np.sin(2 * np.pi * line * t)).astype(np.float32), SHAPE)
    pattern = decomb.comb_pattern(audio)
    assert pattern is not None and pattern.shape == (*SHAPE[:-1], decomb.PERIOD)
    # Only the tone's float32 rounding error, which repeats with it, is above 2 kHz.
    assert float(np.abs(pattern).max()) < 1e-7
    assert np.allclose(decomb.subtract_comb(audio), audio, rtol=0, atol=1e-7)


def test_segment_too_short_to_measure_is_returned_as_is() -> None:
    samples = decomb.PERIOD * decomb.GROUPS * decomb.MIN_PERIODS_PER_GROUP - 1
    audio = noise((2, samples), 1e-6) + comb((2, samples), 1e-5)
    assert decomb.comb_pattern(audio) is None
    assert decomb.subtract_comb(audio) is audio


class CombSession:
    """Returns silence plus the same comb in every stem of every chunk."""

    def __init__(self) -> None:
        self.comb = comb(SHAPE, 1e-5)

    def get_providers(self) -> list[str]:
        return separate.CPU_ONLY

    def run(self, _outputs, feeds):
        assert feeds["mix"].shape == (1, N_CHANNELS, N_SAMPLES)
        return [(self.comb + noise(SHAPE, 1e-6, seed=7))[np.newaxis]]


@pytest.mark.parametrize("flag, removed", [(False, False), (True, True)])
def test_separate_array_applies_it_per_chunk_only_when_asked(flag: bool, removed: bool) -> None:
    mix = np.zeros((N_CHANNELS, N_SAMPLES * 2 + 5000), dtype=np.float32)
    kwargs = {"decomb": True} if flag else {}
    stems = separate.separate_array(CombSession(), mix, **kwargs)
    assert list(stems) == list(SOURCES)
    level = db(np.stack(list(stems.values())))
    if removed:
        assert level < -115.0
    else:
        assert level == pytest.approx(-100.0, abs=1.0)


def test_cli_flag_defaults_off() -> None:
    parser = build_parser()
    assert parser.parse_args(["song.wav"]).decomb is False
    assert parser.parse_args(["song.wav", "--decomb"]).decomb is True
    assert parser.parse_args(["song.wav", "--decomb", "--no-decomb"]).decomb is False
