// Minimal binding of OpenPCDet's CPU rotated-IoU kernel (pcdet/ops/iou3d_nms/src/iou3d_cpu.cpp)
#include <torch/extension.h>
#include "iou3d_cpu.h"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("boxes_iou_bev_cpu", &boxes_iou_bev_cpu, "OpenPCDet boxes_iou_bev_cpu");
  m.def("boxes_aligned_iou_bev_cpu", &boxes_aligned_iou_bev_cpu, "OpenPCDet boxes_aligned_iou_bev_cpu");
}
