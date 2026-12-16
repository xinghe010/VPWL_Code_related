import argparse
import json
import os
import platform

import torch
import torch_geometric
import torch_scatter

from lpwl_v72.main import verify_frozen_method


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    package_dir = os.path.join(project_root, "lpwl_v72")
    hashes = verify_frozen_method(project_root, package_dir)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    report = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_geometric": torch_geometric.__version__,
        "torch_scatter": getattr(torch_scatter, "__version__", "unknown"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "frozen_method_sha256": hashes,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
