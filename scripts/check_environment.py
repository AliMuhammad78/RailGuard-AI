import sys
import platform
from importlib.metadata import version, PackageNotFoundError

print("=" * 55)
print("RAILGUARD AI - ENVIRONMENT CHECK")
print("=" * 55)

print(f"Python: {sys.version.split()[0]}")
print(f"Platform: {platform.system()}")

packages = [
    "torch",
    "torchvision",
    "ultralytics",
    "opencv-python",
    "numpy",
    "shapely",
    "yt-dlp",
    "lap",
    "tqdm",
]

print("\nPACKAGE STATUS")
print("-" * 55)

for package in packages:
    try:
        print(f"[OK] {package:20} {version(package)}")
    except PackageNotFoundError:
        print(f"[MISSING] {package}")

print("\nGPU STATUS")
print("-" * 55)

try:
    import torch

    print(f"CUDA Available: {torch.cuda.is_available()}")
    print(f"CUDA Version: {torch.version.cuda}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        memory = torch.cuda.get_device_properties(0).total_memory
        print(f"VRAM: {memory / 1024**3:.2f} GB")

except ImportError:
    print("PyTorch is not installed.")

print("=" * 55) 