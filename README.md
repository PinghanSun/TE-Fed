# TE-Fed

Federated multimodal object detection.

```mermaid
flowchart LR
    C[Candidate] -->|qualified| L[Local training]
    C -->|eligible rejection| D[Descriptor]
    D -->|allocate and render| V{Verify on stored route}
    B[Round-start experts] --> V
    V -->|retain| P[Case pool]
    P -->|later round and state match| L
    L --> A[Federated aggregation]
    A --> R[Router update]
    R -->|next round| C
```

## Run with Python 3.12

```bash
uv sync --locked --extra cpu
uv run --no-sync python examples/correction_cycle.py
uv run --no-sync python scripts/verify_correction_protocol.py
```

The example measures two RGB variants with fixed expert responses and trains on the retained case. The checker exhausts bounded inputs for candidate qualification, verification and reuse.

[Prepare data](docs/data.md) · [Train and evaluate](docs/training.md) · [Code license](LICENSE) · [Asset license](ASSET_LICENSE.md) · [Third-party terms](THIRD_PARTY.md) · [Cite](CITATION.cff)
