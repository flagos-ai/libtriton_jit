"""Initialize vendor Python backends before discovering Triton plugins."""

import os


def initialize_backend():
    backend = os.environ.get("TRITON_JIT_BACKEND", "").upper()
    if backend == "NPU":
        # torch_npu imports torch._dynamo, which must see a fully initialized
        # Triton module rather than the one currently discovering its plugins.
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
    elif backend in ("MTGPU", "MUSA"):
        # On MUSA 4.3.x, importing triton before torch/torch_musa registers
        # TORCH_LIBRARY("triton") twice when torch is imported later.
        os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        try:
            import torch  # noqa: F401
            import torch_musa  # noqa: F401
        except ImportError:
            pass
