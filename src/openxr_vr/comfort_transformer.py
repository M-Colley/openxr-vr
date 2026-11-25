"""Causal Transformer Subjective Comfort & Hesitation Encoder (`openxr-vr`)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

COMFORT_FEATURE_NAMES: tuple[str, ...] = (
    "longitudinal_jerk_ms3",
    "speed_ratio_v_v0",
    "lateral_deviation_m",
    "head_yaw_entropy",
    "fixation_vehicle_share",
    "fixation_phone_share",
    "inv_min_ttc_s",
    "voronoi_space_m2",
    "illuminance_esc_norm",
)
FEATURE_NAMES: tuple[str, ...] = COMFORT_FEATURE_NAMES


def compute_head_yaw_entropy(yaw_rates_rad_s: np.ndarray, n_bins: int = 7) -> float:
    """Compute normalized Shannon head-scanning entropy `H(dot(phi_head)) in [0, 1]`."""
    arr = np.asarray(yaw_rates_rad_s, dtype=float)
    if arr.size < 2:
        return 0.0
    hist, _ = np.histogram(np.clip(arr, -3.0, 3.0), bins=n_bins, range=(-3.0, 3.0))
    total = float(hist.sum())
    if total <= 0.0:
        return 0.0
    p = hist[hist > 0].astype(float) / total
    ent = -float(np.sum(p * np.log(p)))
    return float(ent / math.log(n_bins))


class ComfortHesitationTransformer(nn.Module):
    """
    Causal Transformer `f_theta(Z_{t-W:t}) -> (s_comfort in [0, 1], p_hesitate in [0, 1])`
    ingesting 2.0 s sliding windows (`W = 40` steps at `20 Hz`) of 9 multimodal OpenXR features.
    """

    def __init__(
        self,
        in_features: int = 9,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        max_len: int = 40,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.input_proj = nn.Linear(in_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=96,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.skip_proj = nn.Linear(in_features, 2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 2),
        )

    def forward(self, z_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = z_seq.shape[1]
        h = self.input_proj(z_seq) + self.pos_emb[:, :seq_len, :]
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=z_seq.device),
            diagonal=1,
        )
        enc = self.encoder(h, mask=causal_mask)
        recent_mean = z_seq[:, -min(10, seq_len) :, :].mean(dim=1)
        logits = self.head(enc[:, -1, :]) + self.skip_proj(recent_mean)
        probs = torch.sigmoid(logits)
        return probs[:, 0], probs[:, 1]


class CausalComfortHesitationEncoder:
    """Calibrated inference & checkpoint wrapper around `ComfortHesitationTransformer`."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str | None = None,
        seed: int = 202606,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        torch.manual_seed(seed)
        self.model = ComfortHesitationTransformer().to(self.device)
        if checkpoint_path is not None and Path(checkpoint_path).exists():
            ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["state_dict"])
        else:
            self._calibrate_psychophysical_prior(seed=seed)
            if checkpoint_path is not None:
                self.save(checkpoint_path)
        self.model.eval()

    def _calibrate_psychophysical_prior(self, n_samples: int = 512, seed: int = 202606) -> None:
        rng = np.random.default_rng(seed)
        traj_means = np.zeros((n_samples, 1, 9), dtype=np.float32)
        traj_means[:, 0, 0] = rng.uniform(-2.2, 2.2, size=n_samples)
        traj_means[:, 0, 1] = rng.uniform(0.0, 1.25, size=n_samples)
        traj_means[:, 0, 2] = rng.uniform(0.0, 0.5, size=n_samples)
        traj_means[:, 0, 3] = rng.uniform(0.0, 1.0, size=n_samples)
        traj_means[:, 0, 4] = rng.uniform(0.0, 1.0, size=n_samples)
        traj_means[:, 0, 5] = rng.uniform(0.0, 0.8, size=n_samples)
        traj_means[:, 0, 6] = rng.uniform(0.0, 2.2, size=n_samples)
        traj_means[:, 0, 7] = rng.uniform(0.4, 4.0, size=n_samples)
        traj_means[:, 0, 8] = rng.uniform(0.1, 1.5, size=n_samples)

        step_noise = rng.normal(0.0, 0.08, size=(n_samples, 40, 9)).astype(np.float32)
        x_np = traj_means + step_noise
        x_np[:, :, 1:] = np.maximum(0.0, x_np[:, :, 1:])

        tail = x_np[:, -10:, :].mean(axis=1)
        comfort_raw = (
            0.65
            + 0.25 * tail[:, 1]
            - 0.38 * tail[:, 6]
            + 0.08 * np.minimum(tail[:, 7], 2.5)
            + 0.14 * np.minimum(tail[:, 8], 1.0)
            - 0.16 * np.abs(tail[:, 0])
        )
        hesitate_raw = (
            2.2 * (0.45 - tail[:, 1])
            + 1.10 * tail[:, 6]
            + 0.80 * tail[:, 3]
            + 0.45 * np.abs(tail[:, 0])
            - 0.40
        )
        y_comfort = np.clip(comfort_raw, 0.02, 0.98).astype(np.float32)
        y_hesitate = (1.0 / (1.0 + np.exp(-hesitate_raw))).astype(np.float32)

        x_t = torch.as_tensor(x_np, device=self.device)
        yc_t = torch.as_tensor(y_comfort, device=self.device)
        yh_t = torch.as_tensor(y_hesitate, device=self.device)

        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=6e-3)
        loss_fn = nn.MSELoss()
        for _ in range(120):
            sc, ph = self.model(x_t)
            loss = loss_fn(sc, yc_t) + loss_fn(ph, yh_t)
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.model.eval()

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict()}, p)
        return p

    @torch.no_grad()
    def predict_window(self, window_tx9: np.ndarray) -> dict[str, float]:
        """Infer `{"comfort_score": s_comfort, "hesitation_prob": p_hesitate, "hesitating": 0/1}`."""
        arr = np.asarray(window_tx9, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if len(arr) < 40:
            pad = np.repeat(arr[:1], 40 - len(arr), axis=0)
            arr = np.concatenate([pad, arr], axis=0)
        elif len(arr) > 40:
            arr = arr[-40:]
        x_t = torch.as_tensor(arr, device=self.device).unsqueeze(0)
        sc, ph = self.model(x_t)
        c_val = float(sc[0].item())
        h_val = float(ph[0].item())
        return {
            "comfort_score": c_val,
            "hesitation_prob": h_val,
            "hesitating": float(h_val >= 0.5),
        }
