"""Take the frame-locked comb out of one model segment.

htdemucs works on STFT frames 1024 samples apart. Whatever the network adds
identically to every frame of a segment comes out as a signal that repeats every
1024 samples: steady tones at multiples of 43.07 Hz, loudest relative to the music
in stems that should be near silent. It is fixed for the length of a segment, so
it can be measured there and subtracted before the segments are overlap-added.

The measurement folds the segment over whole 1024-sample periods. Music does not
repeat at that period and averages towards zero, but never all the way, so each
comb line is kept only when it is the same in every part of the segment: the
segment is folded in ``GROUPS`` consecutive pieces and a line must stand
``MIN_SNR`` above its own scatter across them. Lines that fail are left alone,
which is what stops a loud passage from being smeared into a quiet one.

Off unless ``--decomb`` is passed. The comb it removes sits at -98 dBFS or lower
in stems that are otherwise silent; on full songs it takes that down by 10-12 dB.
"""

from __future__ import annotations

import numpy as np

PERIOD = 1024  # htdemucs STFT hop, in samples at 44.1 kHz
GROUPS = 16
MIN_PERIODS_PER_GROUP = 4
MIN_SNR = 16.0  # power ratio (12 dB) of a line over the variance of its estimate
MIN_HZ = 2000.0  # below this the fold cannot tell the comb from sustained notes
SAMPLE_RATE = 44100


def comb_pattern(segment: np.ndarray) -> np.ndarray | None:
    """One period of the comb in ``segment`` ``(..., samples)``, as ``(..., PERIOD)``.

    None when the segment is too short to measure."""
    per_group = segment.shape[-1] // PERIOD // GROUPS
    if per_group < MIN_PERIODS_PER_GROUP:
        return None
    lead = segment.shape[:-1]
    used = segment[..., : GROUPS * per_group * PERIOD].astype(np.float64, copy=False)
    folded = used.reshape(*lead, GROUPS, per_group, PERIOD).mean(axis=-2)
    spectra = np.fft.rfft(folded, axis=-1)  # (..., GROUPS, PERIOD // 2 + 1)
    mean = spectra.mean(axis=-2)
    power = np.abs(mean) ** 2
    # Variance of ``mean`` as an estimate, from how much the groups disagree.
    scatter = (np.abs(spectra - mean[..., np.newaxis, :]) ** 2).sum(axis=-2)
    variance = scatter / (GROUPS - 1) / GROUPS
    snr = power / np.maximum(variance, 1e-30)
    keep = snr >= MIN_SNR
    keep[..., : int(np.ceil(MIN_HZ * PERIOD / SAMPLE_RATE))] = False
    gain = np.where(keep, 1.0 - 1.0 / np.maximum(snr, 1.0), 0.0)
    return np.fft.irfft(mean * gain, PERIOD, axis=-1).astype(np.float32)


def subtract_comb(segment: np.ndarray) -> np.ndarray:
    """``segment`` ``(..., samples)`` with its frame-locked comb subtracted."""
    pattern = comb_pattern(segment)
    if pattern is None:
        return segment
    samples = segment.shape[-1]
    repeats = -(-samples // PERIOD)
    tiled = np.tile(pattern, repeats)[..., :samples]
    return (segment - tiled).astype(segment.dtype, copy=False)
