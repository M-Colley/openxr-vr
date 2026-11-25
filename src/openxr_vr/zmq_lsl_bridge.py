"""Non-blocking ZeroMQ (PUB/SUB MsgPack) + LabStreamingLayer (pylsl) 90 Hz OpenXR Bridge."""
from __future__ import annotations

from collections import deque
import math
import os
from typing import Any

import msgpack
import numpy as np
import zmq

from openxr_vr.comfort_transformer import (
    CausalComfortHesitationEncoder,
    compute_head_yaw_entropy,
)


def _extract_bound_port(sock: zmq.Socket) -> int:
    endpoint = str(sock.getsockopt_string(zmq.LAST_ENDPOINT))
    return int(endpoint.rsplit(":", 1)[-1])


class OpenXrZmqLslBridge:
    """
    Non-blocking ZeroMQ (`PUB/SUB` `msgpack`) + LabStreamingLayer (`pylsl`) bridge
    decoupling `20 Hz` traffic co-simulation from `90-120 Hz` Unity 6 OpenXR HMD rendering.

      - Publishes `openxr.world_frame` and `v2p.alerts` on `pub_port`
      - Subscribes to `openxr.vr_ego` (`90-120 Hz` HMD pose + eye gaze + smartphone) on `sub_port`
      - Pushes synchronized event markers over `pylsl.StreamOutlet` when `enable_lsl=True`.
    """

    SIM_RATE_HZ: float = 20.0
    OPENXR_RATE_HZ: float = 90.0

    def __init__(
        self,
        host: str = "127.0.0.1",
        pub_port: int | None = None,
        sub_port: int | None = None,
        enable_lsl: bool = True,
        comfort_encoder: CausalComfortHesitationEncoder | None = None,
    ) -> None:
        self.host = host
        req_pub = int(os.environ.get("ZMQ_VR_PUB_PORT", "5556")) if pub_port is None else int(pub_port)
        req_sub = int(os.environ.get("ZMQ_VR_SUB_PORT", "5557")) if sub_port is None else int(sub_port)

        self._ctx = zmq.Context.instance()
        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.LINGER, 0)
        try:
            self._pub.bind(f"tcp://{self.host}:{req_pub}")
        except zmq.ZMQError:
            self._pub.bind(f"tcp://{self.host}:0")
        self.pub_port = _extract_bound_port(self._pub)

        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.LINGER, 0)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"openxr.vr_ego")
        try:
            self._sub.bind(f"tcp://{self.host}:{req_sub}")
        except zmq.ZMQError:
            self._sub.bind(f"tcp://{self.host}:0")
        self.sub_port = _extract_bound_port(self._sub)

        self._lsl_outlet: Any = None
        self.published_lsl_markers: list[str] = []
        if enable_lsl:
            try:
                import pylsl

                info = pylsl.StreamInfo(
                    name="OpenXrPedestrianMarkers",
                    type="Markers",
                    channel_count=1,
                    nominal_srate=0.0,
                    channel_format="string",
                    source_id=f"openxr_vr_{self.pub_port}",
                )
                self._lsl_outlet = pylsl.StreamOutlet(info)
            except Exception:
                self._lsl_outlet = None

        self.comfort_encoder = comfort_encoder
        self.latest_vr_ego: dict[str, Any] | None = None
        self.ego_packets_received: int = 0
        self._feature_ring: deque[np.ndarray] = deque(maxlen=40)
        self._prev_hmd_xyz: np.ndarray | None = None
        self._prev_speed_ms: float = 0.0
        self._yaw_rates: deque[float] = deque(maxlen=20)
        self._prev_gaze_yaw: float | None = None

    def push_lsl_marker(self, marker: str) -> None:
        self.published_lsl_markers.append(marker)
        if self._lsl_outlet is not None:
            try:
                self._lsl_outlet.push_sample([marker])
            except Exception:
                pass

    def publish_world_frame(self, payload: dict[str, Any]) -> bytes:
        packed = msgpack.packb(payload, use_bin_type=True)
        try:
            self._pub.send_multipart([b"openxr.world_frame", packed], flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            pass
        return packed

    def publish_v2p_alert(self, alert: dict[str, Any]) -> bytes:
        packed = msgpack.packb(alert, use_bin_type=True)
        try:
            self._pub.send_multipart([b"v2p.alerts", packed], flags=zmq.NOBLOCK)
        except zmq.ZMQError:
            pass
        self.push_lsl_marker(
            f"V2P:{alert.get('target_ped_id', 'unknown')}:{float(alert.get('ttc_s', 0.0)):.2f}"
        )
        return packed

    def poll_vr_ego(self) -> dict[str, Any] | None:
        while True:
            try:
                parts = self._sub.recv_multipart(flags=zmq.NOBLOCK)
                if len(parts) >= 2:
                    pkt = msgpack.unpackb(parts[1], raw=False)
                    self.latest_vr_ego = pkt
                    self.ego_packets_received += 1
                    self._ingest_ego_sample(pkt)
            except zmq.Again:
                break
        return self.latest_vr_ego

    def _ingest_ego_sample(self, pkt: dict[str, Any], dt_nom_s: float = 1.0 / 90.0) -> None:
        hmd = np.asarray(pkt.get("hmd_xyz", [0.0, 0.0, 1.65]), dtype=float)
        if self._prev_hmd_xyz is not None:
            disp = float(np.linalg.norm(hmd[:2] - self._prev_hmd_xyz[:2]))
            speed = disp / max(dt_nom_s, 1e-4)
        else:
            speed = float(pkt.get("speed_ms", 1.2))
        jerk = (speed - self._prev_speed_ms) / max(dt_nom_s, 1e-4)
        self._prev_hmd_xyz = hmd
        self._prev_speed_ms = speed

        gdir = np.asarray(pkt.get("eye_gaze_dir_xyz", [1.0, 0.0, 0.0]), dtype=float)
        yaw = math.atan2(float(gdir[1]), float(gdir[0]))
        if self._prev_gaze_yaw is not None:
            dyaw = math.atan2(
                math.sin(yaw - self._prev_gaze_yaw), math.cos(yaw - self._prev_gaze_yaw)
            )
            self._yaw_rates.append(dyaw / max(dt_nom_s, 1e-4))
        self._prev_gaze_yaw = yaw

        hit_id = str(pkt.get("gaze_hit_actor_id", ""))
        phone_active = bool(pkt.get("virtual_phone_active", False))
        min_ttc = max(0.25, float(pkt.get("min_ttc_s", 8.0)))
        esc_lux = float(pkt.get("esc_lux", 10.0))

        feat = np.array(
            [
                float(np.clip(jerk * 0.05, -3.0, 3.0)),
                float(np.clip(speed / 1.36, 0.0, 1.5)),
                float(abs(pkt.get("lateral_deviation_m", 0.05))),
                compute_head_yaw_entropy(np.asarray(self._yaw_rates, dtype=float)),
                1.0 if hit_id.startswith("cav") or hit_id.startswith("veh") else 0.0,
                1.0 if phone_active else 0.0,
                1.0 / min_ttc,
                float(pkt.get("voronoi_space_m2", 2.5)),
                min(1.5, esc_lux / 10.0),
            ],
            dtype=np.float32,
        )
        self._feature_ring.append(feat)

    def evaluate_live_comfort(self) -> dict[str, float]:
        if self.comfort_encoder is None:
            self.comfort_encoder = CausalComfortHesitationEncoder(device="cpu")
        if not self._feature_ring:
            default_win = np.zeros((40, 9), dtype=np.float32)
            default_win[:, 1] = 1.0
            default_win[:, 7] = 2.5
            default_win[:, 8] = 1.0
            return self.comfort_encoder.predict_window(default_win)
        win = np.stack(list(self._feature_ring), axis=0)
        return self.comfort_encoder.predict_window(win)

    def close(self) -> None:
        for sock in (self._pub, self._sub):
            try:
                sock.close(0)
            except Exception:
                pass


class HeadlessOpenXrMockClient:
    """
    Headless mock OpenXR client (mirroring `OpenXrZeroMqClient.cs` in Unity 6 LTS)
    for hardware-in-the-loop replay and automated CI integration tests.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        server_pub_port: int = 5556,
        server_sub_port: int = 5557,
    ) -> None:
        self._ctx = zmq.Context.instance()
        self._sub = self._ctx.socket(zmq.SUB)
        self._sub.setsockopt(zmq.LINGER, 0)
        self._sub.setsockopt(zmq.SUBSCRIBE, b"openxr.world_frame")
        self._sub.setsockopt(zmq.SUBSCRIBE, b"v2p.alerts")
        self._sub.connect(f"tcp://{host}:{int(server_pub_port)}")

        self._pub = self._ctx.socket(zmq.PUB)
        self._pub.setsockopt(zmq.LINGER, 0)
        self._pub.connect(f"tcp://{host}:{int(server_sub_port)}")

        self.latest_world_frame: dict[str, Any] | None = None
        self.latest_v2p_alert: dict[str, Any] | None = None

    def send_vr_ego(self, ego_packet: dict[str, Any]) -> bytes:
        packed = msgpack.packb(ego_packet, use_bin_type=True)
        self._pub.send_multipart([b"openxr.vr_ego", packed], flags=zmq.NOBLOCK)
        return packed

    def poll_server_messages(self) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        while True:
            try:
                parts = self._sub.recv_multipart(flags=zmq.NOBLOCK)
                if len(parts) >= 2:
                    topic = parts[0].decode("utf-8", errors="ignore")
                    data = msgpack.unpackb(parts[1], raw=False)
                    if topic == "openxr.world_frame":
                        self.latest_world_frame = data
                    elif topic == "v2p.alerts":
                        self.latest_v2p_alert = data
            except zmq.Again:
                break
        return self.latest_world_frame, self.latest_v2p_alert

    def close(self) -> None:
        for sock in (self._sub, self._pub):
            try:
                sock.close(0)
            except Exception:
                pass
