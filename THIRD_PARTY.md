# Third-party components

| Component | Use and license |
| --- | --- |
| [Ultralytics 8.4.0](https://github.com/ultralytics/ultralytics/tree/v8.4.0) | Model definitions and losses; [AGPL-3.0](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) |
| [PyTorch](https://github.com/pytorch/pytorch) / [torchvision](https://github.com/pytorch/vision) | Detector runtime; BSD-style licenses |
| NumPy / Pillow / SciPy | Numerical and image processing; BSD-3-Clause / HPND / BSD-3-Clause |
| [Blender](https://www.blender.org/) | Renderer; GPL |
| [ProxyFL](https://github.com/DuowenC/FSSLlib/tree/f732a279d0ea4f9e9c7d9022164dc96ef6c0ab78) | Independently implemented detector adaptation |

## Dataset attribution

| Dataset | Source | Included sample |
| --- | --- | --- |
| Tomato | Zhang et al. · [ScienceDB](https://doi.org/10.57760/sciencedb.j00001.00946) · [Data paper](https://doi.org/10.11922/11-6035.csd.2023.0154.zh) | [Weak light, 1.png](examples/tomato_trimodal/manifest.json) |
| DroneVehicle | [VisDrone](https://github.com/VisDrone/DroneVehicle) · [McCheng mirror](https://huggingface.co/datasets/McCheng/DroneVehicle) | [Validation, 00001](examples/dronevehicle/source.json) |

Dataset samples and third-party assets retain their respective terms. Original generated assets use [CC BY 4.0](ASSET_LICENSE.md). Source code uses [AGPL-3.0](LICENSE).

## Method references

- Detection metrics · [COCO](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [TIDE](https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123480562.pdf)
- Input perturbations · [Michaelis et al.](https://arxiv.org/abs/1907.07484) · [Piekenbrinck et al.](https://openaccess.thecvf.com/content/CVPR2024W/MULA/papers/Piekenbrinck_RGB-D_Cube_R-CNN_3D_Object_Detection_with_Selective_Modality_Dropout_CVPRW_2024_paper.pdf)
- Delayed updates · [Xie et al.](https://arxiv.org/abs/1903.03934)
