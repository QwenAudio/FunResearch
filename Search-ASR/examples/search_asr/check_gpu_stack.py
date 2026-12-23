"""Read-only compatibility check. Never invokes a package manager."""
from importlib import metadata
import sys


def main():
    errors = []
    for name, expected in (("torch", "2.10.0"), ("vllm", "0.19.1")):
        try:
            actual = metadata.version(name)
        except metadata.PackageNotFoundError:
            actual = "not installed"
        if actual.split("+")[0] != expected:
            errors.append(f"{name}: expected {expected}, found {actual}")
    if not errors:
        try:
            import torch
            import vllm
            if torch.version.cuda != "12.8":
                errors.append(f"expected a CUDA 12.8 Torch build, found {torch.version.cuda!r}")
            if not torch.cuda.is_available():
                errors.append("no CUDA GPU visible to Torch; check the driver and CUDA_VISIBLE_DEVICES")
        except Exception as exc:
            errors.append(f"GPU stack import failed: {exc}")
    if errors:
        sys.exit("\n".join(errors + ["Prepare the GPU environment yourself; nothing was installed."]))
    print(f"GPU stack OK: Torch {torch.__version__}, vLLM {vllm.__version__}, CUDA {torch.version.cuda}")


if __name__ == "__main__":
    main()
