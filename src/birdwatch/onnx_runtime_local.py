"""ONNX Runtime helpers — CPU only, never cloud providers."""

from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)

# Explicit allow-list. Do NOT use AzureExecutionProvider / any remote EP.
_LOCAL_PROVIDERS = ("CPUExecutionProvider",)


def make_session(model_path: Path | str, *, threads: int = 2):
    """
    Create an InferenceSession that runs entirely on this machine.

    onnxruntime wheels may list AzureExecutionProvider as *available*, but we
    never select it — audio/video never leaves the station for inference.
    """
    import onnxruntime as ort

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    so = ort.SessionOptions()
    so.inter_op_num_threads = max(1, threads)
    so.intra_op_num_threads = max(1, threads)
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Critical for 24/7 station RAM: default CPU mem arena grows to multi‑GB and
    # never returns pages to the OS → dashboard freezes after hours of visits.
    so.enable_mem_pattern = False
    so.enable_cpu_mem_arena = False

    available = set(ort.get_available_providers())
    providers = [p for p in _LOCAL_PROVIDERS if p in available]
    if not providers:
        raise RuntimeError(
            f"No local ONNX providers. Available={ort.get_available_providers()}"
        )

    sess = ort.InferenceSession(str(path), sess_options=so, providers=providers)
    used = sess.get_providers()
    if any("Azure" in p or "Cloud" in p for p in used):
        raise RuntimeError(f"Refusing non-local ONNX providers: {used}")
    log.info("ONNX local session %s providers=%s", path.name, used)
    return sess
