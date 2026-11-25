"""Pytest suite for `openxr-vr` (Unity 6 OpenXR UPM, ZeroMQ/LSL Bridge & Comfort Transformer)."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from openxr_vr import (
    COMFORT_FEATURE_NAMES,
    FEATURE_NAMES,
    CausalComfortHesitationEncoder,
    HeadlessOpenXrMockClient,
    OpenXrZmqLslBridge,
    compute_head_yaw_entropy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_focused_vr_scope_excludes_carla_modules() -> None:
    """Verify `openxr-vr` contains strictly VR modules and no CARLA files."""
    py_files = {
        p.name
        for p in (REPO_ROOT / "src" / "openxr_vr").glob("*.py")
    }
    assert py_files == {"__init__.py", "comfort_transformer.py", "zmq_lsl_bridge.py"}
    assert not (REPO_ROOT / "openscenario").exists()


def test_unity_6_lts_upm_manifest_and_runtime_scripts() -> None:
    """Verify Unity 6000.0 LTS UPM package.json, .asmdef, and all 5 C# runtime scripts."""
    upm_root = REPO_ROOT / "unity-package" / "io.github.m-colley.openxr-vr"
    pkg_json = json.loads((upm_root / "package.json").read_text(encoding="utf-8"))
    assert pkg_json["name"] == "io.github.m-colley.openxr-vr"
    assert pkg_json["unity"] == "6000.0"
    assert pkg_json["license"] == "MIT"
    assert "com.unity.xr.openxr" in pkg_json["dependencies"]

    asmdef = json.loads(
        (upm_root / "Runtime" / "OpenXrPedestrian.asmdef").read_text(encoding="utf-8")
    )
    assert asmdef["name"] == "OpenXrPedestrian"
    assert "Unity.XR.OpenXR" in asmdef["references"]

    expected_scripts = [
        "OpenXrZeroMqClient.cs",
        "VirtualSmartphoneController.cs",
        "EyeGazeRaycaster.cs",
        "SpatialAvasApsAudio.cs",
        "LslPhysiologyBridge.cs",
    ]
    for script_name in expected_scripts:
        cs_path = upm_root / "Runtime" / script_name
        assert cs_path.exists()
        content = cs_path.read_text(encoding="utf-8")
        assert "namespace OpenXrPedestrian" in content
        assert f"class {script_name.removesuffix('.cs')}" in content


def test_causal_comfort_and_hesitation_transformer(tmp_path: Path) -> None:
    """Verify Causal Transformer subjective comfort & hesitation separation and checkpointing."""
    assert len(COMFORT_FEATURE_NAMES) == 9
    assert FEATURE_NAMES == COMFORT_FEATURE_NAMES
    ent = compute_head_yaw_entropy(np.linspace(-2.5, 2.5, 25))
    assert 0.5 < ent <= 1.0

    ckpt = tmp_path / "comfort_encoder.pt"
    encoder = CausalComfortHesitationEncoder(checkpoint_path=ckpt, device="cpu", seed=202606)
    assert ckpt.exists()

    calm_win = np.zeros((40, 9), dtype=np.float32)
    calm_win[:, 1] = 1.0    # steady speed
    calm_win[:, 6] = 0.08   # generous TTC (>12 s)
    calm_win[:, 7] = 3.0    # spacious Voronoi personal area
    calm_win[:, 8] = 1.2    # well-lit Esc

    conflict_win = np.zeros((40, 9), dtype=np.float32)
    conflict_win[:, 0] = -2.2  # sharp deceleration jerk
    conflict_win[:, 1] = 0.10  # hesitation micro-pause
    conflict_win[:, 3] = 0.85  # high head-scanning entropy
    conflict_win[:, 6] = 1.85  # tight TTC (~0.54 s)
    conflict_win[:, 7] = 0.5   # crowded
    conflict_win[:, 8] = 0.15  # dark night Esc

    res_calm = encoder.predict_window(calm_win)
    res_conflict = encoder.predict_window(conflict_win)

    assert res_calm["comfort_score"] > res_conflict["comfort_score"] + 0.30
    assert res_conflict["hesitation_prob"] > res_calm["hesitation_prob"] + 0.30


def test_zeromq_msgpack_and_pylsl_round_trip() -> None:
    """Verify non-blocking 20 Hz <-> 90 Hz ZeroMQ MsgPack round-trip + LSL markers."""
    encoder = CausalComfortHesitationEncoder(device="cpu", seed=202606)
    bridge = OpenXrZmqLslBridge(
        host="127.0.0.1",
        pub_port=0,
        sub_port=0,
        enable_lsl=True,
        comfort_encoder=encoder,
    )
    client = HeadlessOpenXrMockClient(
        host="127.0.0.1",
        server_pub_port=bridge.pub_port,
        server_sub_port=bridge.sub_port,
    )
    try:
        time.sleep(0.06)
        world_pkt = {
            "topic": "openxr.world_frame",
            "sim_time_s": 8.25,
            "tick_id": 165,
            "vehicles": [{"id": "cav_01", "xyz": [16.0, -1.65, 0.0], "ehmi_mode": 2}],
        }
        alert_pkt = {
            "topic": "v2p.alerts",
            "cav_id": "cav_01",
            "target_ped_id": "P07",
            "ttc_s": 2.10,
            "safe_to_cross": False,
        }

        deadline = time.time() + 1.5
        wf, al, ego = None, None, None
        k = 0
        while time.time() < deadline and (wf is None or al is None or ego is None):
            if wf is None or al is None:
                bridge.publish_world_frame(world_pkt)
                bridge.publish_v2p_alert(alert_pkt)
            client.send_vr_ego(
                {
                    "participant_id": "P07",
                    "sim_time_s": 8.25 + k / 90.0,
                    "hmd_xyz": [0.0, -4.2 + 0.012 * k, 1.65],
                    "eye_gaze_dir_xyz": [0.94, 0.32, -0.10],
                    "gaze_hit_actor_id": "cav_01",
                    "virtual_phone_active": False,
                    "pupil_diameter_mm": 4.25,
                    "min_ttc_s": 2.10,
                    "esc_lux": 8.5,
                }
            )
            k += 1
            wf, al = client.poll_server_messages()
            ego = bridge.poll_vr_ego()
            time.sleep(0.011)

        assert wf is not None and wf["tick_id"] == 165
        assert al is not None and al["target_ped_id"] == "P07"
        assert ego is not None and ego["participant_id"] == "P07"
        assert any(m.startswith("V2P:P07:") for m in bridge.published_lsl_markers)

        live_eval = bridge.evaluate_live_comfort()
        assert 0.0 <= live_eval["comfort_score"] <= 1.0
        assert 0.0 <= live_eval["hesitation_prob"] <= 1.0
    finally:
        client.close()
        bridge.close()
