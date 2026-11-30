# Open-Source Credits and License Notes

This project uses or references the following third-party software. The links below point to upstream projects and license information. Preserve the required notices when redistributing the corresponding components.

## Active application dependencies

| Component | Use in Namma Space | Upstream license / notice |
|---|---|---|
| [Three.js](https://github.com/mrdoob/three.js) | Browser-side 3D rendering, controls, and model viewing | MIT: https://threejs.org/license/ |
| [Vite](https://github.com/vitejs/vite) | Frontend development server and production bundler | MIT: https://github.com/vitejs/vite/blob/main/LICENSE |
| [OpenCV](https://github.com/opencv/opencv) / `opencv-python` | Image processing, optical flow, feature tracking, and geometry utilities | OpenCV 4.5.0 and later: Apache-2.0. https://opencv.org/license/ |
| [NumPy](https://github.com/numpy/numpy) | Numerical arrays and geometry calculations | BSD-3-Clause: https://github.com/numpy/numpy/blob/main/LICENSE.txt |
| [PyTorch](https://github.com/pytorch/pytorch) and TorchVision | Neural-network inference and tensor operations | PyTorch describes its license as BSD-style; see the upstream license and notices: https://github.com/pytorch/pytorch/blob/main/LICENSE |
| [MiDaS](https://github.com/isl-org/MiDaS) by Intel ISL | Monocular relative-depth model code | MIT: https://github.com/isl-org/MiDaS/blob/master/LICENSE |
| [gen-efficientnet-pytorch](https://github.com/rwightman/gen-efficientnet-pytorch) | EfficientNet implementation used by the MiDaS_small model path | Apache-2.0: https://github.com/rwightman/gen-efficientnet-pytorch/blob/master/LICENSE |
| [timm / PyTorch Image Models](https://github.com/huggingface/pytorch-image-models) | Installed Python model utility dependency | Apache-2.0 for code: https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE |

## YOLO / Ultralytics

YOLOv8n object detection is enabled in the current Round 2 backend branch and is installed through `ultralytics`. The code can skip detections if model initialization fails, so confirm `yolo_loaded: true` in `/api/health` before claiming the hosted demo has object detection working.

Ultralytics publishes its code under [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/main/LICENSE) and offers separate licensing for use cases that cannot comply with AGPL obligations. Review the current license and seek appropriate guidance before incorporating it into a commercial/proprietary distribution. Also verify the exact YOLO checkpoint terms independently; code and weights do not necessarily share identical terms.

## Important model-weight caveat

A software repository's code license does not automatically settle the license or permitted use of every pretrained checkpoint or training dataset. Verify the terms for the exact MiDaS_small and EfficientNet checkpoint files used by the deployed version, including their training-data provenance, before making a commercial-use compliance claim. The timm project specifically warns that some pretrained weights may have dataset-related terms that need separate review: https://github.com/huggingface/pytorch-image-models#licenses.

## Attribution practice

- Keep the upstream copyright and license notices when redistributing source or binaries.
- Include applicable Apache-2.0 NOTICE files and license texts with redistributed components.
- Record exact package versions from the lockfiles / installed environment for the final submission.
- This file is a project-level attribution summary, not a legal opinion or a complete Software Bill of Materials. Transitive dependencies may carry additional notices; inspect the installed package metadata before commercial distribution.
