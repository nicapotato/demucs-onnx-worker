"""ORT provider list for this worker.

demucs-onnx 0.3.5 stopped putting DirectML in ``providers="auto"`` (VRAM and
wrong stems on some cards, StemSplit/demucs-onnx#2). This worker's Windows freeze
is built on ``onnxruntime-directml`` and the GUI only passes ``--device gpu|cpu``,
so ``auto`` still has to mean DirectML when that EP is what the wheel exposes.
"""

from __future__ import annotations

import onnxruntime as ort
from demucs_onnx.providers import resolve_providers as _resolve

from .separate import CPU_ONLY

DML = ["DmlExecutionProvider", "CPUExecutionProvider"]


def resolve_worker_providers(spec: str) -> list[str]:
    """Same as demucs-onnx's ``resolve_providers``, except ``auto`` on a DirectML
    wheel still picks DirectML when CUDA is not available."""
    providers = _resolve(spec)
    if spec != "auto":
        return providers
    available = ort.get_available_providers()
    if (
        providers == CPU_ONLY
        and "DmlExecutionProvider" in available
        and "CUDAExecutionProvider" not in available
    ):
        return list(DML)
    return providers
