"""Compile OpenPCDet's CPU IoU kernel without CUDA (stub cuda headers; the CPU code uses no CUDA calls)."""
import os
from torch.utils.cpp_extension import load
H = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(H, "OpenPCDet", "pcdet", "ops", "iou3d_nms", "src")
def build(build_dir=None):
    build_dir = build_dir or os.path.join(H, "build_iou3d_cpu")
    os.makedirs(build_dir, exist_ok=True)
    return load("opcdet_iou3d_cpu", [os.path.join(H, "iou3d_cpu_bind.cpp"), os.path.join(SRC, "iou3d_cpu.cpp")],
                extra_include_paths=[SRC, os.path.join(H, "cuda_stub")], build_directory=build_dir, verbose=False)
if __name__ == "__main__":
    m = build(); print("built", m.__file__)
