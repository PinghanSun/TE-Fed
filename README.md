# TE-Fed

Federated semi-supervised multimodal object detection.

| Contents | Links |
| --- | --- |
| Datasets | [Tomato](https://doi.org/10.57760/sciencedb.j00001.00946) · [DroneVehicle](https://github.com/VisDrone/DroneVehicle) · [Sample inputs](examples/) |
| Setup | [Environment](pyproject.toml) · [Configurations](configs/) · [Data preparation](scripts/prepare_manifest.py) |
| Training | [CLI](src/tefed/cli.py) · [Detector](src/tefed/model.py) · [Federated training](src/tefed/engine.py) |
| Correction | [Selection and verification](src/tefed/core.py) · [Rendering](src/tefed/rendering.py) · [Protocol checks](scripts/verify_correction_protocol.py) |
| Evaluation | [Inference](src/tefed/inference.py) · [Box AP](src/tefed/metrics.py) · [Input perturbations](src/tefed/robustness.py) · [State lag](scripts/evaluate_state_lag.py) |
| Analysis | [Detection errors](scripts/audit_detection_series.py) · [Run statistics and energy](scripts/analyze_runs.py) · [Tests](tests/) |

[Code license](LICENSE) · [Asset license](ASSET_LICENSE.md) · [Third-party terms](THIRD_PARTY.md)
