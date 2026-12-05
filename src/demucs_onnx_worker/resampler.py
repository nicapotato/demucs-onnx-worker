"""Insist on soxr for sample-rate conversion.

demucs-onnx resamples with soxr when it can import it, then scipy, then
``np.interp``. The last one is linear interpolation: going from 48 kHz to 44.1 kHz
it costs 2.5 dB at 11-15 kHz and leaves aliases about 40 dB under the music, and it
only logs a warning. A build without soxr is a broken build, so the worker stops
before it separates anything.
"""

from __future__ import annotations


class ResamplerMissing(RuntimeError):
    """soxr cannot be imported."""


def require_soxr() -> str:
    """soxr's version. Raises :class:`ResamplerMissing` when it is not importable."""
    try:
        import soxr
    except ImportError as exc:
        raise ResamplerMissing(
            "soxr is missing from this build, so audio that is not 44.1 kHz would be "
            f"resampled by linear interpolation ({exc}). Reinstall or rebuild the worker."
        ) from exc
    return str(soxr.__version__)
