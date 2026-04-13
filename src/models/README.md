# Models Module

## Purpose
Define multimodal neural architectures and model construction utilities.

## Module
- `biometric_model.py`

## Implemented Components
- `IrisNet`
- `FingerprintNet`
- `BiometricFusionModel`
- `build_model(...)`

## Current Design
- Separate modality backbones
- Feature fusion head
- Classification head
- Checkpoint loading helper paths included

## Extension Tasks
1. Add configurable backbone depth.
2. Add attention/gated fusion alternatives.
3. Add embedding export mode for retrieval scenarios.
4. Add unit tests for shape-contract guarantees.
