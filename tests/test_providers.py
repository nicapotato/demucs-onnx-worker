from __future__ import annotations

from demucs_onnx_worker import providers
from demucs_onnx_worker.separate import CPU_ONLY


def test_auto_passes_through_non_cpu_choice(monkeypatch) -> None:
    # Whatever demucs-onnx picked (CoreML on Mac, CUDA on Linux GPU, …) stays.
    monkeypatch.setattr(
        providers,
        "_resolve",
        lambda _spec: ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    )
    assert providers.resolve_worker_providers("auto") == [
        "CoreMLExecutionProvider",
        "CPUExecutionProvider",
    ]


def test_auto_uses_directml_when_that_is_the_wheel(monkeypatch) -> None:
    # demucs-onnx 0.3.5's auto would return CPU here; the Windows freeze must not.
    monkeypatch.setattr(
        providers.ort,
        "get_available_providers",
        lambda: ["DmlExecutionProvider", "CPUExecutionProvider"],
    )

    def fake_resolve(spec: str) -> list[str]:
        if spec == "auto":
            return list(CPU_ONLY)
        if spec == "dml":
            return list(providers.DML)
        return list(CPU_ONLY)

    monkeypatch.setattr(providers, "_resolve", fake_resolve)
    assert providers.resolve_worker_providers("auto") == providers.DML
    assert providers.resolve_worker_providers("cpu") == CPU_ONLY
    assert providers.resolve_worker_providers("dml") == providers.DML


def test_auto_prefers_cuda_over_directml(monkeypatch) -> None:
    monkeypatch.setattr(
        providers.ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        providers,
        "_resolve",
        lambda _spec: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert providers.resolve_worker_providers("auto") == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
