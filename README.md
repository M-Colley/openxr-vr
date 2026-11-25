# `openxr-vr` — OpenXR Pedestrian VR Client & Comfort Transformer

Installable Unity 6 LTS OpenXR human-in-the-loop pedestrian VR client, non-blocking `ZeroMQ` + `LabStreamingLayer` bridge, and causal Transformer subjective comfort & hesitation encoder for multi-simulator pedestrian co-simulation.

## Contents
- `unity-package/io.github.m-colley.openxr-vr/` — Installable **Unity 6 LTS UPM Package** (`package.json`, `.asmdef`, 90–120 Hz HMD/eye-gaze telemetry, handheld virtual smartphone task, spatial EV AVAS & `880 Hz` APS audio, LSL physiology markers).
- `src/openxr_vr/` — Non-blocking `ZeroMQ` (`msgpack`) + `LabStreamingLayer` (`pylsl`) server decoupling `20 Hz` co-simulation from `90–120 Hz` HMD rendering, plus the Causal Transformer subjective comfort & hesitation classifier.
