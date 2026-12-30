"""Unified VenueRevision, CameraSession, MediaSource, and differentiable CameraModel.

Unifies three broadcast camera models behind one NumPy + PyTorch interface:
1. `legacy_ptz`: pan/tilt/roll + log-focal + 1-term radial division around [960, 540].
2. `chongqing_sp26`: SP26.1 per-frame optical center & rotation, off-center principal
   point `[cx_px, cy_px]`, two-term polynomial radial distortion `(k1, k2)`, `valid`
   guard, `ice_xy` vs `backproject_print` separation, and per-landing-point `ground_info`.
3. `ankara_zf6pub`: A3-2 / zf6pub rolling-shutter per-row rotation, optical center,
   focal length, relative row readout time `dt`, two-term division + tangential +
   log-aspect distortion, and single-pass moving-point `dt * velocity` compensation.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .ptz import CENTER, basis as ptz_basis, plane as ptz_plane, project as ptz_project, ray as ptz_ray, undist as ptz_undist


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: str | Path) -> str:
    with open(Path(path), "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _canon_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _check_non_negative_index(idx: Any, length: int, name: str = "index") -> np.ndarray | int:
    """Reject negative indices (especially `-1` missing sentinels!) so `-1` never reads the last frame."""
    if isinstance(idx, (int, np.integer)):
        i = int(idx)
        if i < 0 or i >= length:
            raise IndexError(f"{name}={i} out of valid range [0, {length}) (negative sentinel forbidden)")
        return i
    arr = np.asarray(idx)
    if arr.dtype == bool:
        if arr.shape != (length,):
            raise IndexError(f"Boolean mask shape {arr.shape} != ({length},)")
        return arr
    arr_i = arr.astype(np.int64)
    if np.any(arr_i < 0) or np.any(arr_i >= length):
        bad = arr_i[(arr_i < 0) | (arr_i >= length)][:5].tolist()
        raise IndexError(f"{name} contains out-of-range/negative indices {bad} for length {length}")
    return arr_i


def _rot_to_ptz_approx(R: np.ndarray, focal_px: np.ndarray, k1: np.ndarray | None = None) -> np.ndarray:
    """Approximate 5-col `[pan, tilt, roll, ln(f), k]` descriptor ONLY for legacy metadata fields."""
    R = np.asarray(R, dtype=np.float64)
    f = np.asarray(focal_px, dtype=np.float64)
    front = R[..., 2, :]
    pan = np.arctan2(front[..., 0], front[..., 1])
    tilt = -np.arcsin(np.clip(front[..., 2], -1.0, 1.0))
    cp, sp = np.cos(pan), np.sin(pan)
    right0 = np.stack([cp, -sp, np.zeros_like(cp)], axis=-1)
    ct, st = np.cos(tilt), np.sin(tilt)
    down0 = np.stack([-sp * st, -cp * st, -ct], axis=-1)
    right = R[..., 0, :]
    roll = np.arctan2(np.sum(right * down0, axis=-1), np.sum(right * right0, axis=-1))
    k = np.zeros_like(pan) if k1 is None else np.asarray(k1, dtype=np.float64)
    return np.stack([pan, tilt, roll, np.log(np.maximum(f, 1.0)), k], axis=-1)


@dataclass(frozen=True)
class PixelMapping:
    """Reversible pixel-center transform between working image coordinates and native calibration raster.

    Pixel center `(0, 0)` is the center of the top-left pixel.
    Forward pipeline: native -> crop at `crop_xy` -> scale by `scale_xy` -> pad by `pad_xy` -> working.
    `to_native` inverts `pad -> scale -> crop` back to native calibration pixel centers.
    """

    native_size_px: tuple[int, int] = (1920, 1080)
    working_size_px: tuple[int, int] = (1920, 1080)
    crop_xy: tuple[float, float] = (0.0, 0.0)
    scale_xy: tuple[float, float] = (1.0, 1.0)
    pad_xy: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_resize(cls, working_width: int, working_height: int, native_width: int = 1920, native_height: int = 1080) -> "PixelMapping":
        return cls(
            native_size_px=(int(native_width), int(native_height)),
            working_size_px=(int(working_width), int(working_height)),
            crop_xy=(0.0, 0.0),
            scale_xy=(float(working_width) / float(native_width), float(working_height) / float(native_height)),
            pad_xy=(0.0, 0.0),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "PixelMapping":
        if not d:
            return cls()
        return cls(
            native_size_px=tuple(int(x) for x in d.get("native_size_px", (1920, 1080))),  # type: ignore[arg-type]
            working_size_px=tuple(int(x) for x in d.get("working_size_px", (1920, 1080))),  # type: ignore[arg-type]
            crop_xy=tuple(float(x) for x in d.get("crop_xy", (0.0, 0.0))),  # type: ignore[arg-type]
            scale_xy=tuple(float(x) for x in d.get("scale_xy", (1.0, 1.0))),  # type: ignore[arg-type]
            pad_xy=tuple(float(x) for x in d.get("pad_xy", (0.0, 0.0))),  # type: ignore[arg-type]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "native_size_px": list(self.native_size_px),
            "working_size_px": list(self.working_size_px),
            "crop_xy": list(self.crop_xy),
            "scale_xy": list(self.scale_xy),
            "pad_xy": list(self.pad_xy),
        }

    @property
    def is_identity(self) -> bool:
        return (
            self.native_size_px == self.working_size_px
            and self.crop_xy == (0.0, 0.0)
            and self.scale_xy == (1.0, 1.0)
            and self.pad_xy == (0.0, 0.0)
        )

    def to_native(self, uv_work: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv_work, dtype=np.float64)
        if self.is_identity:
            return uv.copy()
        pad = np.asarray(self.pad_xy, dtype=np.float64)
        scale = np.asarray(self.scale_xy, dtype=np.float64)
        crop = np.asarray(self.crop_xy, dtype=np.float64)
        return (uv - pad + 0.5) / scale - 0.5 + crop

    def from_native(self, uv_native: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv_native, dtype=np.float64)
        if self.is_identity:
            return uv.copy()
        pad = np.asarray(self.pad_xy, dtype=np.float64)
        scale = np.asarray(self.scale_xy, dtype=np.float64)
        crop = np.asarray(self.crop_xy, dtype=np.float64)
        return (uv - crop + 0.5) * scale - 0.5 + pad

    def from_native_torch(self, uv_native: torch.Tensor) -> torch.Tensor:
        if self.is_identity:
            return uv_native
        pad = uv_native.new_tensor(self.pad_xy)
        scale = uv_native.new_tensor(self.scale_xy)
        crop = uv_native.new_tensor(self.crop_xy)
        return (uv_native - crop + 0.5) * scale - 0.5 + pad


@dataclass(frozen=True)
class MediaSource:
    source_sha256: str
    pixel_mapping: PixelMapping = PixelMapping()
    pixel_aspect_ratio: tuple[int, int] = (1, 1)
    scan_mode: str = "progressive"
    time_base: tuple[int, int] = (1, 1000)
    first_source_pts: int = 0
    source_frame_interval: tuple[int, int] = (0, 0)
    calibration_frame_offset: int = 0
    added_end_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_sha256": self.source_sha256,
            "pixel_mapping": self.pixel_mapping.to_dict(),
            "pixel_aspect_ratio": list(self.pixel_aspect_ratio),
            "scan_mode": self.scan_mode,
            "time_base": list(self.time_base),
            "first_source_pts": int(self.first_source_pts),
            "source_frame_interval": list(self.source_frame_interval),
            "calibration_frame_offset": int(self.calibration_frame_offset),
            "added_end_frames": int(self.added_end_frames),
        }


@dataclass(frozen=True)
class VenueRevision:
    venue_id: str
    version: str
    scale_basis: str
    length_m: float
    width_m: float
    radii_ne_nw_sw_se_m: tuple[float, float, float, float]
    ice_z_m: float = 0.0
    wall_top_m: float = 1.15
    source_sha256: str = ""
    extra: dict[str, Any] | None = None

    @property
    def nominal_dim_m(self) -> np.ndarray:
        return np.array([self.length_m, self.width_m, float(np.mean(self.radii_ne_nw_sw_se_m))], dtype=np.float64)

    def signed_distance(self, xy: np.ndarray) -> np.ndarray:
        p = np.asarray(xy, dtype=np.float64)[..., :2]
        rad = np.asarray(self.radii_ne_nw_sw_se_m, dtype=np.float64)
        quad = np.where(p[..., 1] >= 0.0, np.where(p[..., 0] >= 0.0, 0, 1), np.where(p[..., 0] >= 0.0, 3, 2))
        r = rad[quad]
        half = np.array([0.5 * self.length_m, 0.5 * self.width_m], dtype=np.float64)
        q = np.abs(p) - half + r[..., None]
        return np.sqrt(np.sum(np.maximum(q, 0.0) ** 2, axis=-1)) + np.minimum(np.max(q, axis=-1), 0.0) - r

    def to_dict(self) -> dict[str, Any]:
        return {
            "venue_id": self.venue_id,
            "version": self.version,
            "scale_basis": self.scale_basis,
            "length_m": self.length_m,
            "width_m": self.width_m,
            "radii_ne_nw_sw_se_m": list(self.radii_ne_nw_sw_se_m),
            "ice_z_m": self.ice_z_m,
            "wall_top_m": self.wall_top_m,
            "source_sha256": self.source_sha256,
        }


@dataclass(frozen=True)
class CameraSession:
    session_id: str
    station: str
    mount_kind: str
    lens_id: str
    exposure_range_j: tuple[int, int]
    allow_human_observations: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "station": self.station,
            "mount_kind": self.mount_kind,
            "lens_id": self.lens_id,
            "exposure_range_j": list(self.exposure_range_j),
            "allow_human_observations": self.allow_human_observations,
        }


@dataclass(frozen=True)
class CameraRayResult:
    origin_m: np.ndarray
    direction: np.ndarray
    rel_time_s: np.ndarray
    valid: np.ndarray
    risk: dict[str, Any]


# ---------------------------------------------------------------------------
# Differentiable PyTorch & NumPy Math Primitives
# ---------------------------------------------------------------------------

def _ankara_spin_np(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    x, y, z = np.moveaxis(vector, -1, 0)
    q = x * 0.0
    K = np.stack([q, -z, y, z, q, -x, -y, x, q], axis=-1).reshape(x.shape + (3, 3))
    angle = np.linalg.norm(vector, axis=-1)
    a = np.sinc(angle / np.pi)
    b = 0.5 * np.sinc(0.5 * angle / np.pi) ** 2
    return np.eye(3) + a[..., None, None] * K + b[..., None, None] * (K @ K)


def _ankara_spin_torch(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    q = torch.zeros_like(x)
    K = torch.stack([q, -z, y, z, q, -x, -y, x, q], dim=-1).reshape(x.shape + (3, 3))
    angle2 = (vector * vector).sum(dim=-1)
    angle = torch.sqrt(angle2.clamp_min(1e-24))
    small = angle2 < 1e-10
    a = torch.where(small, 1.0 - angle2 / 6.0 + (angle2 * angle2) / 120.0, torch.sin(angle) / angle)
    half2 = 0.25 * angle2
    half = 0.5 * angle
    sinc_half = torch.where(small, 1.0 - half2 / 6.0 + (half2 * half2) / 120.0, torch.sin(half) / half)
    b = 0.5 * sinc_half * sinc_half
    eye = torch.eye(3, dtype=vector.dtype, device=vector.device)
    return eye + a[..., None, None] * K + b[..., None, None] * torch.matmul(K, K)


def _ankara_optical_center_np(rig: np.ndarray, R: np.ndarray, focal: np.ndarray) -> np.ndarray:
    rig = np.asarray(rig, dtype=np.float64)
    a = np.log(np.asarray(focal, dtype=np.float64) / 5000.0)
    v = a / np.sqrt(1.0 + a * a)
    d = rig[..., 3] + rig[..., 4] * a + rig[..., 8] * (v * v) + rig[..., 9] * (v * v * v)
    H_z = rig[..., 2] - rig[..., 7]
    H = np.stack([rig[..., 0], rig[..., 1], H_z], axis=-1)
    return (
        H
        + rig[..., 5, None] * R[..., 0, :]
        - rig[..., 7, None] * R[..., 1, :]
        + d[..., None] * R[..., 2, :]
    )


def _ankara_optical_center_torch(rig: torch.Tensor, R: torch.Tensor, focal: torch.Tensor) -> torch.Tensor:
    a = torch.log(focal / 5000.0)
    v = a * torch.rsqrt(1.0 + a * a)
    d = rig[..., 3] + rig[..., 4] * a + rig[..., 8] * (v * v) + rig[..., 9] * (v * v * v)
    H = torch.stack([rig[..., 0], rig[..., 1], rig[..., 2] - rig[..., 7]], dim=-1)
    return (
        H
        + rig[..., 5].unsqueeze(-1) * R[..., 0, :]
        - rig[..., 7].unsqueeze(-1) * R[..., 1, :]
        + d.unsqueeze(-1) * R[..., 2, :]
    )


def _ankara_tangent_np(pixel: np.ndarray, d: np.ndarray) -> np.ndarray:
    p = (pixel - CENTER) * 0.001
    p2 = np.sum(p * p, axis=-1, keepdims=True)
    pd = np.sum(p * d, axis=-1, keepdims=True)
    return p2 * d + 2.0 * pd * p


def _ankara_tangent_torch(pixel: torch.Tensor, d: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    p = (pixel - center) * 0.001
    p2 = (p * p).sum(dim=-1, keepdim=True)
    pd = (p * d).sum(dim=-1, keepdim=True)
    return p2 * d + 2.0 * pd * p


# ---------------------------------------------------------------------------
# Base & Concrete Camera Models
# ---------------------------------------------------------------------------

class CameraModel:
    """Abstract exposure-indexed camera model supporting NumPy geometry & PyTorch autograd."""

    kind: str = "base"
    has_rolling_shutter: bool = False

    def __init__(
        self,
        *,
        venue: VenueRevision,
        media: MediaSource,
        sessions: tuple[CameraSession, ...],
        ids: np.ndarray,
        valid: np.ndarray,
        dissolve: np.ndarray,
        shot: np.ndarray,
        label: np.ndarray,
        table_sha256: str = "",
        frame_base: str = "delivery",
    ) -> None:
        for sess in sessions:
            if not sess.allow_human_observations:
                raise ValueError(
                    f"CameraSession {sess.session_id!r} (station={sess.station!r}) is diagnostic-only "
                    f"and forbidden from providing monocular human fitting observations"
                )
        self.venue = venue
        self.media = media
        self.sessions = sessions
        self.ids = np.asarray(ids, dtype=np.int64)
        self.valid = np.asarray(valid, dtype=bool)
        self.dissolve = np.asarray(dissolve, dtype=bool)
        self.shot = np.asarray(shot, dtype=np.int64)
        self.label = np.asarray(label, dtype="<U24")
        self.table_sha256 = table_sha256
        self.frame_base = frame_base
        self.n_exposures = int(len(self.ids))

    def _resolve_j(self, j: Any | None) -> np.ndarray | int | slice:
        if j is None:
            return slice(None)
        return _check_non_negative_index(j, self.n_exposures, "exposure_j")

    def require_valid(self, j: Any | None = None) -> None:
        sel = self._resolve_j(j)
        v = self.valid[sel]
        if not bool(np.all(v)):
            if isinstance(sel, int):
                raise ValueError(f"Exposure j={sel} (f={int(self.ids[sel])}) has no calibrated camera ({self.label[sel]})")
            bad_j = np.flatnonzero(~np.asarray(v, dtype=bool))[:5].tolist()
            raise ValueError(f"Uncalibrated camera exposures requested at indices {bad_j}")

    def to_native_pixels(self, uv: np.ndarray) -> np.ndarray:
        return self.media.pixel_mapping.to_native(uv)

    def from_native_pixels(self, uv_native: np.ndarray) -> np.ndarray:
        return self.media.pixel_mapping.from_native(uv_native)

    def rotation_matrices(self, j: Any | None = None) -> np.ndarray:
        raise NotImplementedError

    def optical_centers(self, j: Any | None = None) -> np.ndarray:
        raise NotImplementedError

    def focal_px(self, j: Any | None = None) -> np.ndarray:
        raise NotImplementedError

    def principal_px(self, j: Any | None = None) -> np.ndarray:
        raise NotImplementedError

    def ray(
        self,
        uv: np.ndarray,
        j: Any | None = None,
        *,
        unit: bool = True,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> CameraRayResult:
        raise NotImplementedError

    def ray_world(
        self,
        uv: np.ndarray,
        j: Any | None = None,
        *,
        unit: bool = True,
        working_coords: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        res = self.ray(uv, j=j, unit=unit, working_coords=working_coords, strict_valid=False)
        return res.origin_m, res.direction

    def undistort_normalized(self, uv: np.ndarray, j: Any | None = None, *, working_coords: bool = True) -> np.ndarray:
        """Camera-frame `(x/z, y/z)` tangent coordinates from raw image pixels."""
        _, d = self.ray_world(uv, j=j, unit=False, working_coords=working_coords)
        R = self.rotation_matrices(j)
        while R.ndim < d.ndim + 1:
            R = np.expand_dims(R, axis=-3)
        cam_v = np.einsum("...ij,...j->...i", R, d)
        return cam_v[..., :2] / np.where(np.abs(cam_v[..., 2:]) > 1e-10, cam_v[..., 2:], np.nan)

    def plane(
        self,
        uv: np.ndarray,
        j: Any | None = None,
        z: float = 0.0,
        axis: int = 2,
        *,
        rink_only: bool = False,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> np.ndarray:
        res = self.ray(uv, j=j, unit=True, working_coords=working_coords, strict_valid=strict_valid)
        origin, d = res.origin_m, res.direction
        den = d[..., axis]
        with np.errstate(invalid="ignore", divide="ignore"):
            t = (np.asarray(z, dtype=np.float64) - origin[..., axis]) / np.where(np.abs(den) > 1e-10, den, np.nan)
        p = origin + np.where(t > 0.0, t, np.nan)[..., None] * d
        if rink_only:
            inside = self.venue.signed_distance(p[..., :2]) <= 1e-8
            p = np.where(inside[..., None], p, np.nan)
        return p

    def project(
        self,
        xyz: np.ndarray,
        j: Any | None = None,
        *,
        velocity: np.ndarray | None = None,
        motion_compensated: bool = False,
        clip: bool = False,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> np.ndarray:
        raise NotImplementedError

    def to_torch(self, tensor_fn: Any) -> Any:
        raise NotImplementedError

    def slice_exposures(self, j_indices: Any) -> "CameraModel":
        raise NotImplementedError

    def quality_weights(self) -> np.ndarray:
        return np.where(self.dissolve, 0.62, 1.0).astype(np.float64)

    def digest(self) -> str:
        payload = {
            "kind": self.kind,
            "has_rolling_shutter": self.has_rolling_shutter,
            "frame_base": self.frame_base,
            "table_sha256": self.table_sha256,
            "venue": self.venue.to_dict(),
            "media": self.media.to_dict(),
            "sessions": [s.to_dict() for s in self.sessions],
            "n_exposures": self.n_exposures,
            "valid_count": int(self.valid.sum()),
            "ids_sha256": _sha_bytes(np.ascontiguousarray(self.ids).tobytes()),
            "valid_sha256": _sha_bytes(np.ascontiguousarray(self.valid).tobytes()),
            "params_sha256": self._params_sha256(),
        }
        return _sha_bytes(_canon_json(payload))

    def _params_sha256(self) -> str:
        raise NotImplementedError

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "has_rolling_shutter": self.has_rolling_shutter,
            "frame_base": self.frame_base,
            "table_sha256": self.table_sha256,
            "camera_digest": self.digest(),
            "venue": self.venue.to_dict(),
            "media": self.media.to_dict(),
            "sessions": [s.to_dict() for s in self.sessions],
        }


# ---------------------------------------------------------------------------
# 1. Legacy PTZ Camera Model
# ---------------------------------------------------------------------------

class _LegacyPTZTorch:
    has_rolling_shutter = False

    def __init__(self, model: "LegacyPTZCameraModel", tensor_fn: Any) -> None:
        self.model = model
        safe_cam = np.where(model.valid[:, None], np.nan_to_num(model._cam, nan=0.0), np.array([0.0, 0.12, 0.0, 8.5, 0.0]))
        safe_center = np.where(model.valid[:, None], np.nan_to_num(model._center, nan=0.0), np.array([0.0, -15.0, 2.0]))
        self.R = tensor_fn(ptz_basis(safe_cam))
        self.center = tensor_fn(safe_center)
        self.f = tensor_fn(np.exp(safe_cam[:, 3]))
        self.dist = tensor_fn(safe_cam[:, 4])
        self.principal = tensor_fn([960.0, 540.0])

    def project(
        self,
        x: torch.Tensor,
        *,
        velocity: torch.Tensor | None = None,
        motion_compensated: bool = False,
        working_coords: bool = True,
    ) -> torch.Tensor:
        if motion_compensated and velocity is not None:
            raise ValueError("Motion time offset must only be compensated once")
        # Static shutter: relative row exposure time is strictly 0.0
        delta = x - self.center[:, None]
        xyz = torch.bmm(delta, self.R.transpose(1, 2))
        p = xyz[:, :, :2] * (self.f[:, None, None] / xyz[:, :, 2:].clamp_min(0.01))
        k = self.dist[:, None, None] * p.square().sum(2, keepdim=True) * 1e-6
        uv_nat = self.principal + p * (2.0 / (1.0 + torch.sqrt((1.0 - 4.0 * k).clamp_min(0.01))))
        return self.model.media.pixel_mapping.from_native_torch(uv_nat) if working_coords else uv_nat


class LegacyPTZCameraModel(CameraModel):
    kind = "legacy_ptz"
    has_rolling_shutter = False

    def __init__(
        self,
        *,
        cam: np.ndarray,
        center: np.ndarray,
        venue: VenueRevision,
        media: MediaSource,
        sessions: tuple[CameraSession, ...],
        ids: np.ndarray,
        valid: np.ndarray,
        dissolve: np.ndarray,
        shot: np.ndarray,
        label: np.ndarray,
        table_sha256: str = "",
        frame_base: str = "delivery",
    ) -> None:
        super().__init__(
            venue=venue,
            media=media,
            sessions=sessions,
            ids=ids,
            valid=valid,
            dissolve=dissolve,
            shot=shot,
            label=label,
            table_sha256=table_sha256,
            frame_base=frame_base,
        )
        self._cam = np.asarray(cam, dtype=np.float64).copy()
        if self._cam.shape[1] == 4:
            self._cam = np.column_stack([self._cam, np.zeros(len(self._cam))])
        self._center = np.asarray(center, dtype=np.float64).copy()
        self._cam[~self.valid] = np.nan
        self._center[~self.valid] = np.nan

    def _params_sha256(self) -> str:
        c = np.nan_to_num(self._cam[self.valid], nan=0.0)
        o = np.nan_to_num(self._center[self.valid], nan=0.0)
        return _sha_bytes(np.ascontiguousarray(c).tobytes() + np.ascontiguousarray(o).tobytes())

    def rotation_matrices(self, j: Any | None = None) -> np.ndarray:
        sel = self._resolve_j(j)
        v = self.valid[sel]
        c = np.where(np.asarray(v)[..., None], np.nan_to_num(self._cam[sel], nan=0.0), 0.0)
        R = ptz_basis(c)
        return np.where(np.asarray(v)[..., None, None], R, np.nan)

    def optical_centers(self, j: Any | None = None) -> np.ndarray:
        sel = self._resolve_j(j)
        return self._center[sel].copy()

    def focal_px(self, j: Any | None = None) -> np.ndarray:
        sel = self._resolve_j(j)
        return np.exp(self._cam[sel, 3])

    def principal_px(self, j: Any | None = None) -> np.ndarray:
        sel = self._resolve_j(j)
        shape = np.shape(self.ids[sel]) + (2,)
        out = np.broadcast_to(CENTER, shape).copy()
        out[~np.asarray(self.valid[sel])] = np.nan
        return out

    def ray(
        self,
        uv: np.ndarray,
        j: Any | None = None,
        *,
        unit: bool = True,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> CameraRayResult:
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        uv_nat = self.to_native_pixels(uv) if working_coords else np.asarray(uv, dtype=np.float64)
        cam = self._cam[sel]
        ctr = self._center[sel]
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        dis_mask = np.asarray(self.dissolve[sel], dtype=bool)
        if uv_nat.ndim > cam.ndim:
            extra = uv_nat.ndim - cam.ndim
            for _ in range(extra):
                cam = np.expand_dims(cam, axis=-2)
                ctr = np.expand_dims(ctr, axis=-2)
                v_mask = np.expand_dims(v_mask, axis=-1)
                dis_mask = np.expand_dims(dis_mask, axis=-1)
        safe_cam = np.where(v_mask[..., None], np.nan_to_num(cam, nan=0.0), np.array([0.0, 0.12, 0.0, 8.5, 0.0]))
        d = ptz_ray(uv_nat, safe_cam)
        if unit:
            d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
        origin = np.broadcast_to(ctr, d.shape).copy()
        d = np.where(v_mask[..., None], d, np.nan)
        origin = np.where(v_mask[..., None], origin, np.nan)
        rel_t = np.zeros(d.shape[:-1], dtype=np.float64)
        qual = np.broadcast_to(np.where(v_mask, np.where(dis_mask, "conditional", "supported"), "unavailable"), d.shape[:-1])
        return CameraRayResult(origin_m=origin, direction=d, rel_time_s=rel_t, valid=np.broadcast_to(v_mask, d.shape[:-1]), risk={"quality": qual})

    def project(
        self,
        xyz: np.ndarray,
        j: Any | None = None,
        *,
        velocity: np.ndarray | None = None,
        motion_compensated: bool = False,
        clip: bool = False,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> np.ndarray:
        if motion_compensated and velocity is not None:
            raise ValueError("Motion time offset must only be compensated once")
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        pts = np.asarray(xyz, dtype=np.float64)
        cam = self._cam[sel]
        ctr = self._center[sel]
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while cam.ndim < pts.ndim:
            cam = np.expand_dims(cam, axis=-2)
            ctr = np.expand_dims(ctr, axis=-2)
            v_mask = np.expand_dims(v_mask, axis=-1)
        safe_cam = np.where(v_mask[..., None], np.nan_to_num(cam, nan=0.0), np.array([0.0, 0.12, 0.0, 8.5, 0.0]))
        safe_ctr = np.where(v_mask[..., None], np.nan_to_num(ctr, nan=0.0), np.array([0.0, -15.0, 2.0]))
        R = ptz_basis(safe_cam)
        v = np.einsum("...ij,...j->...i", R, pts - safe_ctr)
        depth = v[..., 2:]
        uv = v[..., :2] * (np.exp(safe_cam[..., 3:4]) / np.where(depth > 1e-8, depth, np.nan))
        k = safe_cam[..., 4:5] * np.sum(uv * uv, axis=-1, keepdims=True) * 1e-6
        uv_nat = CENTER + uv * (2.0 / (1.0 + np.sqrt(np.maximum(0.01, 1.0 - 4.0 * k))))
        uv_nat = np.where(v_mask[..., None], uv_nat, np.nan)
        if clip:
            w_px, h_px = self.media.pixel_mapping.native_size_px
            inside = np.all((uv_nat >= 0.0) & (uv_nat <= [w_px - 1.0, h_px - 1.0]), axis=-1)
            uv_nat = np.where(inside[..., None], uv_nat, np.nan)
        return self.from_native_pixels(uv_nat) if working_coords else uv_nat

    def to_torch(self, tensor_fn: Any) -> _LegacyPTZTorch:
        return _LegacyPTZTorch(self, tensor_fn)

    def slice_exposures(self, j_indices: Any) -> "LegacyPTZCameraModel":
        idx = _check_non_negative_index(j_indices, self.n_exposures, "j_indices")
        return LegacyPTZCameraModel(
            cam=self._cam[idx],
            center=self._center[idx],
            venue=self.venue,
            media=self.media,
            sessions=self.sessions,
            ids=self.ids[idx],
            valid=self.valid[idx],
            dissolve=self.dissolve[idx],
            shot=self.shot[idx],
            label=self.label[idx],
            table_sha256=self.table_sha256,
            frame_base=self.frame_base,
        )


# ---------------------------------------------------------------------------
# 2. Chongqing SP26.1 Camera Model
# ---------------------------------------------------------------------------

class _ChongqingSP26Torch:
    has_rolling_shutter = False

    def __init__(self, model: "ChongqingSP26CameraModel", tensor_fn: Any) -> None:
        self.model = model
        v = model.valid
        safe_C = np.where(v[:, None], np.nan_to_num(model._C, nan=0.0), np.array([0.0, -17.5, 3.2]))
        eye3 = np.broadcast_to(np.eye(3), model._R.shape)
        safe_R = np.where(v[:, None, None], np.nan_to_num(model._R, nan=0.0), eye3)
        safe_f = np.where(v, np.nan_to_num(model._focal, nan=4000.0), 4000.0)
        safe_pp = np.where(v[:, None], np.nan_to_num(model._pp, nan=0.0), np.array([960.0, 540.0]))
        safe_k1 = np.where(v, np.nan_to_num(model._k1, nan=0.0), 0.0)
        safe_k2 = np.where(v, np.nan_to_num(model._k2, nan=0.0), 0.0)
        self.center = tensor_fn(safe_C)
        self.R = tensor_fn(safe_R)
        self.f = tensor_fn(safe_f)
        self.pp = tensor_fn(safe_pp)
        self.k1 = tensor_fn(safe_k1)
        self.k2 = tensor_fn(safe_k2)

    def project(
        self,
        x: torch.Tensor,
        *,
        velocity: torch.Tensor | None = None,
        motion_compensated: bool = False,
        working_coords: bool = True,
    ) -> torch.Tensor:
        if motion_compensated and velocity is not None:
            raise ValueError("Motion time offset must only be compensated once")
        # Exact differentiable match to Chongqing SP26.1 Camera.project.
        w = torch.bmm(x - self.center[:, None], self.R.transpose(1, 2))
        depth = w[:, :, 2:].clamp_min(0.01)
        d = w[:, :, :2] * (self.f[:, None, None] / depth)
        r = (d * d).sum(dim=-1, keepdim=True) * 1e-6
        r = torch.clamp(r, max=1.42 ** 2)
        poly = 1.0 + r * (self.k1[:, None, None] + self.k2[:, None, None] * r)
        factor = torch.clamp(poly, min=0.78)
        uv_nat = self.pp[:, None, :] + d * factor
        return self.model.media.pixel_mapping.from_native_torch(uv_nat) if working_coords else uv_nat


class ChongqingSP26CameraModel(CameraModel):
    kind = "chongqing_sp26"
    has_rolling_shutter = False

    def __init__(
        self,
        *,
        C: np.ndarray,
        R: np.ndarray,
        focal_px: np.ndarray,
        pp_px: np.ndarray,
        k1: np.ndarray,
        k2: np.ndarray,
        quality: np.ndarray,
        flags_str: np.ndarray,
        master_f: np.ndarray,
        master_pts: np.ndarray,
        effective_print_depth_m: float,
        refraction_index: float,
        venue: VenueRevision,
        media: MediaSource,
        sessions: tuple[CameraSession, ...],
        ids: np.ndarray,
        valid: np.ndarray,
        dissolve: np.ndarray,
        shot: np.ndarray,
        label: np.ndarray,
        table_sha256: str = "",
        frame_base: str = "delivery",
    ) -> None:
        super().__init__(
            venue=venue,
            media=media,
            sessions=sessions,
            ids=ids,
            valid=valid,
            dissolve=dissolve,
            shot=shot,
            label=label,
            table_sha256=table_sha256,
            frame_base=frame_base,
        )
        self._C = np.where(self.valid[:, None], np.asarray(C, dtype=np.float64), np.nan)
        self._R = np.where(self.valid[:, None, None], np.asarray(R, dtype=np.float64), np.nan)
        self._focal = np.where(self.valid, np.asarray(focal_px, dtype=np.float64), np.nan)
        self._pp = np.where(self.valid[:, None], np.asarray(pp_px, dtype=np.float64), np.nan)
        self._k1 = np.where(self.valid, np.asarray(k1, dtype=np.float64), np.nan)
        self._k2 = np.where(self.valid, np.asarray(k2, dtype=np.float64), np.nan)
        self.quality = np.asarray(quality, dtype="<U16")
        self.flags_str = np.asarray(flags_str, dtype="<U96")
        self.master_f = np.asarray(master_f, dtype=np.int64)
        self.master_pts = np.asarray(master_pts, dtype=np.int64)
        self.effective_print_depth_m = float(effective_print_depth_m)
        self.refraction_index = float(refraction_index)

    def _params_sha256(self) -> str:
        v = self.valid
        parts = [
            self._C[v],
            self._R[v],
            self._focal[v],
            self._pp[v],
            self._k1[v],
            self._k2[v],
            self.master_f,
        ]
        return _sha_bytes(b"".join(np.ascontiguousarray(a).tobytes() for a in parts))

    def quality_weights(self) -> np.ndarray:
        w = np.ones(self.n_exposures, dtype=np.float64)
        w[self.quality == "conditional"] = 0.88
        w[self.quality == "weak"] = 0.55
        w[self.dissolve] *= 0.62
        w[~self.valid] = 0.0
        return w

    def rotation_matrices(self, j: Any | None = None) -> np.ndarray:
        return self._R[self._resolve_j(j)].copy()

    def optical_centers(self, j: Any | None = None) -> np.ndarray:
        return self._C[self._resolve_j(j)].copy()

    def focal_px(self, j: Any | None = None) -> np.ndarray:
        return self._focal[self._resolve_j(j)].copy()

    def principal_px(self, j: Any | None = None) -> np.ndarray:
        return self._pp[self._resolve_j(j)].copy()

    def project(
        self,
        xyz: np.ndarray,
        j: Any | None = None,
        *,
        velocity: np.ndarray | None = None,
        motion_compensated: bool = False,
        clip: bool = False,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> np.ndarray:
        if motion_compensated and velocity is not None:
            raise ValueError("Motion time offset must only be compensated once")
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        pts = np.asarray(xyz, dtype=np.float64)
        C = self._C[sel]
        R = self._R[sel]
        f = self._focal[sel]
        pp = self._pp[sel]
        k1 = self._k1[sel]
        k2 = self._k2[sel]
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while C.ndim < pts.ndim:
            C = np.expand_dims(C, axis=-2)
            R = np.expand_dims(R, axis=-3)
            f = np.expand_dims(f, axis=-1)
            pp = np.expand_dims(pp, axis=-2)
            k1 = np.expand_dims(k1, axis=-1)
            k2 = np.expand_dims(k2, axis=-1)
            v_mask = np.expand_dims(v_mask, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.einsum("...ij,...j->...i", R, pts - C)
            depth = w[..., 2]
            d = w[..., :2] * (f / np.where(depth > 1e-8, depth, np.nan))[..., None]
            r = np.minimum(1.42 ** 2, np.sum(d * d, axis=-1) * 1e-6)
            factor = np.maximum(0.78, 1.0 + r * (k1 + k2 * r))
            uv_nat = pp + d * factor[..., None]
        uv_nat = np.where(v_mask[..., None], uv_nat, np.nan)
        if clip:
            w_px, h_px = self.media.pixel_mapping.native_size_px
            inside = np.all((uv_nat >= 0.0) & (uv_nat <= [w_px - 1.0, h_px - 1.0]), axis=-1)
            uv_nat = np.where(inside[..., None], uv_nat, np.nan)
        return self.from_native_pixels(uv_nat) if working_coords else uv_nat

    def ray(
        self,
        uv: np.ndarray,
        j: Any | None = None,
        *,
        unit: bool = True,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> CameraRayResult:
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        uv_nat = self.to_native_pixels(uv) if working_coords else np.asarray(uv, dtype=np.float64)
        C = self._C[sel]
        R = self._R[sel]
        f = self._focal[sel]
        pp = self._pp[sel]
        k1 = self._k1[sel]
        k2 = self._k2[sel]
        qual = np.asarray(self.quality[sel])
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while pp.ndim < uv_nat.ndim:
            C = np.expand_dims(C, axis=-2)
            R = np.expand_dims(R, axis=-3)
            f = np.expand_dims(f, axis=-1)
            pp = np.expand_dims(pp, axis=-2)
            k1 = np.expand_dims(k1, axis=-1)
            k2 = np.expand_dims(k2, axis=-1)
            qual = np.expand_dims(qual, axis=-1)
            v_mask = np.expand_dims(v_mask, axis=-1)

        with np.errstate(invalid="ignore", divide="ignore"):
            x = uv_nat - pp
            r2 = np.sum(x * x, axis=-1) * 1e-6
            s = np.ones_like(r2)
            for _ in range(7):
                r = np.minimum(r2 * s * s, 1.42 ** 2)
                q = 1.0 + (k1 + k2 * r) * r
                h = np.where(r >= 1.42 ** 2, q, 1.0 + (3.0 * k1 + 5.0 * k2 * r) * r)
                s = s - (s * np.maximum(0.78, q) - 1.0) / np.maximum(0.15, h)
            cam_vec = np.concatenate([x * (s / f)[..., None], np.ones_like(s)[..., None]], axis=-1)
            d = np.einsum("...i,...ij->...j", cam_vec, R)
            if unit:
                d = d / np.sqrt(np.sum(d * d, axis=-1))[..., None]
        origin = np.where(v_mask[..., None], np.broadcast_to(C, d.shape), np.nan)
        d = np.where(v_mask[..., None], d, np.nan)
        rel_t = np.zeros(d.shape[:-1], dtype=np.float64)
        return CameraRayResult(
            origin_m=origin,
            direction=d,
            rel_time_s=rel_t,
            valid=np.broadcast_to(v_mask, d.shape[:-1]),
            risk={"quality": np.broadcast_to(qual, d.shape[:-1])},
        )

    def ice_xy(self, uv: np.ndarray, j: Any | None = None, *, rink_only: bool = False, working_coords: bool = True, strict_valid: bool = False) -> np.ndarray:
        """Ice surface contact XY (`Z = 0`). Use this for skate blades and body contact."""
        return self.plane(uv, j=j, z=0.0, axis=2, rink_only=rink_only, working_coords=working_coords, strict_valid=strict_valid)[..., :2]

    def backproject_print(self, uv: np.ndarray, j: Any | None = None, *, working_coords: bool = True, strict_valid: bool = True) -> np.ndarray:
        """Sub-ice printed ink XY (refractive model). Never use for skate blades or human contact."""
        a = self.ice_xy(uv, j=j, working_coords=working_coords, strict_valid=strict_valid)
        sel = self._resolve_j(j)
        C_xy = self._C[sel][..., :2]
        C_z = self._C[sel][..., 2]
        while C_xy.ndim < a.ndim:
            C_xy = np.expand_dims(C_xy, axis=-2)
            C_z = np.expand_dims(C_z, axis=-1)
        b = a - C_xy
        H = self.effective_print_depth_m
        N = self.refraction_index
        s = H / np.sqrt((N * N - 1.0) * np.sum(b * b, axis=-1) + (N * C_z) ** 2)
        return a + b * s[..., None]

    def project_print(self, xy: np.ndarray, j: Any | None = None, *, clip: bool = False, working_coords: bool = True, strict_valid: bool = True) -> np.ndarray:
        """Project sub-ice printed ink XY to image pixels."""
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        p_xy = np.asarray(xy, dtype=np.float64)
        C_xy = self._C[sel][..., :2]
        C_z = self._C[sel][..., 2]
        while C_xy.ndim < p_xy.ndim:
            C_xy = np.expand_dims(C_xy, axis=-2)
            C_z = np.expand_dims(C_z, axis=-1)
        b = p_xy - C_xy
        r = np.sqrt(np.sum(b * b, axis=-1))
        t = r.copy()
        H = self.effective_print_depth_m
        N = self.refraction_index
        for _ in range(8):
            t = r - H * t / np.sqrt((N * N - 1.0) * t * t + (N * C_z) ** 2)
        a = C_xy + b * (t / np.maximum(1e-12, r))[..., None]
        xyz = np.concatenate([a, np.zeros_like(a[..., :1])], axis=-1)
        return self.project(xyz, j=j, clip=clip, working_coords=working_coords, strict_valid=strict_valid)

    def ground_info(self, uv: np.ndarray, j: Any | None = None, *, working_coords: bool = True, strict_valid: bool = False) -> dict[str, Any]:
        """Per-landing-point sensitivity and heuristic quality on the ice plane."""
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        u_nat = self.to_native_pixels(uv) if working_coords else np.asarray(uv, dtype=np.float64)
        a = self.ice_xy(u_nat, j=j, working_coords=False, strict_valid=strict_valid)
        C_xy = self._C[sel][..., :2]
        views = np.asarray(self.label[sel])
        quals = np.asarray(self.quality[sel])
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while C_xy.ndim < a.ndim:
            C_xy = np.expand_dims(C_xy, axis=-2)
            views = np.expand_dims(views, axis=-1)
            quals = np.expand_dims(quals, axis=-1)
            v_mask = np.expand_dims(v_mask, axis=-1)

        v = a - C_xy
        r = np.sqrt(np.sum(v * v, axis=-1))
        axis = v / np.maximum(1e-9, r)[..., None]
        delta = np.eye(2) * 0.125
        j_sel_exp = j
        p_plus = self.ice_xy(u_nat[..., None, :] + delta, j=j_sel_exp, working_coords=False, strict_valid=False)
        p_minus = self.ice_xy(u_nat[..., None, :] - delta, j=j_sel_exp, working_coords=False, strict_valid=False)
        J = (p_plus - p_minus) / 0.25
        depth = np.sqrt(np.sum(((J @ axis[..., None])[..., 0]) ** 2, axis=-1))
        cross_vec = np.stack([-axis[..., 1], axis[..., 0]], axis=-1)
        transverse = np.sqrt(np.sum(((J @ cross_vec[..., None])[..., 0]) ** 2, axis=-1))
        w_px, h_px = self.media.pixel_mapping.native_size_px
        on_img = np.all((u_nat >= 0.0) & (u_nat <= [w_px - 1.0, h_px - 1.0]), axis=-1)
        inside = v_mask & on_img & (self.venue.signed_distance(a) <= 0.001)
        base = np.where(inside, quals, "outside")
        far = np.isin(views, ("low", "right")) & (r >= 36.0)
        very = inside & (far | (depth >= 0.32) | ~np.isfinite(depth))
        watch = inside & (base == "supported") & (depth > 0.095)
        status = np.where(~v_mask, "unavailable", np.where(very, "weak", np.where(watch, "conditional", base)))
        # Continuous damping weight: weak points remain active (>0) so observations are kept,
        # while preventing a single far-field weak point from dictating whole-body depth or lift-off.
        depth_trust = np.where(
            ~v_mask,
            0.0,
            np.where(status == "weak", 0.22, np.where(status == "conditional", 0.68, 1.0)),
        )
        return {
            "xy_m": a,
            "range_m": r,
            "depth_m_per_px": depth,
            "cross_m_per_px": transverse,
            "inside": inside,
            "far_low": far,
            "quality": status,
            "depth_trust": depth_trust,
        }

    def to_torch(self, tensor_fn: Any) -> _ChongqingSP26Torch:
        return _ChongqingSP26Torch(self, tensor_fn)

    def slice_exposures(self, j_indices: Any) -> "ChongqingSP26CameraModel":
        idx = _check_non_negative_index(j_indices, self.n_exposures, "j_indices")
        return ChongqingSP26CameraModel(
            C=self._C[idx],
            R=self._R[idx],
            focal_px=self._focal[idx],
            pp_px=self._pp[idx],
            k1=self._k1[idx],
            k2=self._k2[idx],
            quality=self.quality[idx],
            flags_str=self.flags_str[idx],
            master_f=self.master_f[idx],
            master_pts=self.master_pts[idx],
            effective_print_depth_m=self.effective_print_depth_m,
            refraction_index=self.refraction_index,
            venue=self.venue,
            media=self.media,
            sessions=self.sessions,
            ids=self.ids[idx],
            valid=self.valid[idx],
            dissolve=self.dissolve[idx],
            shot=self.shot[idx],
            label=self.label[idx],
            table_sha256=self.table_sha256,
            frame_base=self.frame_base,
        )


# ---------------------------------------------------------------------------
# 3. Ankara A3-2 / zf6pub Rolling-Shutter Camera Model
# ---------------------------------------------------------------------------

class _AnkaraZF6PubTorch:
    has_rolling_shutter = True

    def __init__(self, model: "AnkaraZF6PubCameraModel", tensor_fn: Any) -> None:
        self.model = model
        v = model.valid
        eye3 = np.broadcast_to(np.eye(3), model._R.shape)
        safe_R = np.where(v[:, None, None], np.nan_to_num(model._R, nan=0.0), eye3)
        safe_f = np.where(v, np.nan_to_num(model._f, nan=5000.0), 5000.0)
        safe_k = np.where(v, np.nan_to_num(model._k, nan=0.0), 0.0)
        safe_ex = np.where(v[:, None], np.nan_to_num(model._ex, nan=0.0), 0.0)
        safe_tw = np.where(v[:, None], np.nan_to_num(model._tw, nan=0.0), 0.0)
        default_rig = np.array([0.0, -15.0, 1.6, 0.13, 0.0, 0.0, 0.25, 0.05, 0.0, 0.0])
        safe_rig = np.where(v[:, None], np.nan_to_num(model._rig, nan=0.0), default_rig)
        safe_ro = np.where(v, np.nan_to_num(model._readout, nan=0.0), 0.0)
        safe_C0 = _ankara_optical_center_np(safe_rig, safe_R, safe_f)

        self.R = tensor_fn(safe_R)
        self.f = tensor_fn(safe_f)
        self.k = tensor_fn(safe_k)
        self.ex = tensor_fn(safe_ex)
        self.tw = tensor_fn(safe_tw)
        self.rig = tensor_fn(safe_rig)
        self.readout = tensor_fn(safe_ro)
        self.center = tensor_fn(safe_C0)
        self.center_px = tensor_fn([960.0, 540.0])

    def _image(self, y: torch.Tensor, f_row: torch.Tensor) -> torch.Tensor:
        z = y[..., 2].clamp_min(0.01)
        norm = y[..., :2] / z.unsqueeze(-1)
        q = norm * f_row.unsqueeze(-1)
        r = (q * q).sum(dim=-1) * 1e-6
        a = r * self.k[:, None]
        b = self.ex[:, None, 3] * r * r
        g = torch.ones_like(r)
        for _ in range(7):
            v = g * g
            denom = torch.clamp((2.0 * a + 4.0 * b * v) * g - 1.0, max=-0.1)
            g = g - ((a + b * v) * v + 1.0 - g) / denom
        uv = q * g.unsqueeze(-1)
        aspect_y = torch.exp(self.ex[:, None, 2])
        uv = torch.stack([uv[..., 0], uv[..., 1] * aspect_y], dim=-1)
        target = uv + self.center_px + self.ex[:, None, :2]
        result = target
        d_tan = self.ex[:, None, 4:6]
        for _ in range(8):
            result = target - _ankara_tangent_torch(result, d_tan, self.center_px)
        return result

    def project(
        self,
        x: torch.Tensor,
        *,
        velocity: torch.Tensor | None = None,
        motion_compensated: bool = False,
        working_coords: bool = True,
    ) -> torch.Tensor:
        if motion_compensated and velocity is not None:
            raise ValueError("Ankara rolling-shutter motion time offset must only be compensated once")
        v_row = torch.full(x.shape[:-1], 540.0, dtype=x.dtype, device=x.device)
        uv = torch.zeros(x.shape[:-1] + (2,), dtype=x.dtype, device=x.device)
        for _ in range(8):
            phase = (v_row - 540.0) / 1080.0
            R_spin = _ankara_spin_torch(-phase.unsqueeze(-1) * self.tw[:, None, :3])
            R_row = torch.matmul(R_spin, self.R[:, None, :, :])
            f_row = self.f[:, None] * torch.exp(phase * self.tw[:, None, 3])
            C_row = _ankara_optical_center_torch(self.rig[:, None, :], R_row, f_row)
            rel = x - C_row
            if velocity is not None:
                dt = phase * self.readout[:, None]
                rel = rel + dt.unsqueeze(-1) * velocity
            y_cam = torch.einsum("...ij,...j->...i", R_row, rel)
            uv = self._image(y_cam, f_row)
            v_row = uv[..., 1].clamp(-324.0, 1404.0)
        return self.model.media.pixel_mapping.from_native_torch(uv) if working_coords else uv


class AnkaraZF6PubCameraModel(CameraModel):
    kind = "ankara_zf6pub"
    has_rolling_shutter = True

    def __init__(
        self,
        *,
        R: np.ndarray,
        f: np.ndarray,
        k: np.ndarray,
        ex: np.ndarray,
        tw: np.ndarray,
        rig: np.ndarray,
        readout_s: np.ndarray,
        coverage: np.ndarray,
        extrapolated: np.ndarray,
        cal_frame: np.ndarray,
        sec: np.ndarray,
        anchor_id: np.ndarray,
        venue: VenueRevision,
        media: MediaSource,
        sessions: tuple[CameraSession, ...],
        ids: np.ndarray,
        valid: np.ndarray,
        dissolve: np.ndarray,
        shot: np.ndarray,
        label: np.ndarray,
        table_sha256: str = "",
        frame_base: str = "calibration_series",
    ) -> None:
        super().__init__(
            venue=venue,
            media=media,
            sessions=sessions,
            ids=ids,
            valid=valid,
            dissolve=dissolve,
            shot=shot,
            label=label,
            table_sha256=table_sha256,
            frame_base=frame_base,
        )
        self._R = np.where(self.valid[:, None, None], np.asarray(R, dtype=np.float64), np.nan)
        self._f = np.where(self.valid, np.asarray(f, dtype=np.float64), np.nan)
        self._k = np.where(self.valid, np.asarray(k, dtype=np.float64), np.nan)
        self._ex = np.where(self.valid[:, None], np.asarray(ex, dtype=np.float64), np.nan)
        self._tw = np.where(self.valid[:, None], np.asarray(tw, dtype=np.float64), np.nan)
        self._rig = np.where(self.valid[:, None], np.asarray(rig, dtype=np.float64), np.nan)
        self._readout = np.where(self.valid, np.asarray(readout_s, dtype=np.float64), np.nan)
        self.coverage = np.asarray(coverage, dtype=np.int32)
        self.extrapolated = np.asarray(extrapolated, dtype=bool)
        self.cal_frame = np.asarray(cal_frame, dtype=np.int64)
        self.sec = np.asarray(sec, dtype=np.float64)
        self.anchor_id = np.asarray(anchor_id, dtype=np.int64)
        with np.errstate(invalid="ignore"):
            C_mid = _ankara_optical_center_np(
                np.where(self.valid[:, None], self._rig, 0.0),
                np.where(self.valid[:, None, None], self._R, np.eye(3)),
                np.where(self.valid, self._f, 5000.0),
            )
        self._C_mid = np.where(self.valid[:, None], C_mid, np.nan)

    def _params_sha256(self) -> str:
        v = self.valid
        parts = [
            self._R[v],
            self._f[v],
            self._k[v],
            self._ex[v],
            self._tw[v],
            self._rig[v],
            self._readout[v],
            self.coverage,
            self.cal_frame,
        ]
        return _sha_bytes(b"".join(np.ascontiguousarray(a).tobytes() for a in parts))

    def quality_weights(self) -> np.ndarray:
        w = np.ones(self.n_exposures, dtype=np.float64)
        w[self.coverage == 3] = 0.85
        w[self.coverage == 4] = 0.45
        w[self.extrapolated] *= 0.65
        w[self.dissolve] *= 0.62
        w[~self.valid] = 0.0
        return w

    def rotation_matrices(self, j: Any | None = None) -> np.ndarray:
        return self._R[self._resolve_j(j)].copy()

    def optical_centers(self, j: Any | None = None) -> np.ndarray:
        return self._C_mid[self._resolve_j(j)].copy()

    def focal_px(self, j: Any | None = None) -> np.ndarray:
        return self._f[self._resolve_j(j)].copy()

    def principal_px(self, j: Any | None = None) -> np.ndarray:
        sel = self._resolve_j(j)
        ex = self._ex[sel]
        return CENTER + ex[..., :2]

    def row(self, v_native: np.ndarray, j: Any | None = None, *, strict_valid: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact match to `ankara.py::Camera.row(v)`: `(R_row, C_row, f_row, rel_time_s)`."""
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        v_arr = np.asarray(v_native, dtype=np.float64)
        R = self._R[sel]
        f = self._f[sel]
        tw = self._tw[sel]
        rig = self._rig[sel]
        ro = self._readout[sel]
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while f.ndim < v_arr.ndim:
            R = np.expand_dims(R, axis=-3)
            f = np.expand_dims(f, axis=-1)
            tw = np.expand_dims(tw, axis=-2)
            rig = np.expand_dims(rig, axis=-2)
            ro = np.expand_dims(ro, axis=-1)
            v_mask = np.expand_dims(v_mask, axis=-1)
        phase = (v_arr - 540.0) / 1080.0
        safe_tw = np.where(v_mask[..., None], np.nan_to_num(tw, nan=0.0), 0.0)
        safe_R = np.where(v_mask[..., None, None], np.nan_to_num(R, nan=0.0), np.eye(3))
        safe_f = np.where(v_mask, np.nan_to_num(f, nan=5000.0), 5000.0)
        safe_rig = np.where(v_mask[..., None], np.nan_to_num(rig, nan=0.0), np.array([0.0, -15.0, 1.6, 0.13, 0.0, 0.0, 0.25, 0.05, 0.0, 0.0]))
        safe_ro = np.where(v_mask, np.nan_to_num(ro, nan=0.0), 0.0)

        R_row = _ankara_spin_np(-phase[..., None] * safe_tw[..., :3]) @ safe_R
        f_row = safe_f * np.exp(phase * safe_tw[..., 3])
        C_row = _ankara_optical_center_np(safe_rig, R_row, f_row)
        dt = phase * safe_ro
        R_row = np.where(v_mask[..., None, None], R_row, np.nan)
        C_row = np.where(v_mask[..., None], C_row, np.nan)
        f_row = np.where(v_mask, f_row, np.nan)
        dt = np.where(v_mask, dt, np.nan)
        return R_row, C_row, f_row, dt

    def ray(
        self,
        uv: np.ndarray,
        j: Any | None = None,
        *,
        unit: bool = True,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> CameraRayResult:
        """Exact match to `ankara.py::Camera.ray(uv)`."""
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        uv_nat = self.to_native_pixels(uv) if working_coords else np.asarray(uv, dtype=np.float64)
        R_row, C_row, f_row, dt = self.row(uv_nat[..., 1], j=j, strict_valid=strict_valid)
        k = self._k[sel]
        ex = self._ex[sel]
        cov = np.asarray(self.coverage[sel])
        ext = np.asarray(self.extrapolated[sel])
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while k.ndim < uv_nat.ndim - 1:
            k = np.expand_dims(k, axis=-1)
            ex = np.expand_dims(ex, axis=-2)
            cov = np.expand_dims(cov, axis=-1)
            ext = np.expand_dims(ext, axis=-1)
            v_mask = np.expand_dims(v_mask, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = uv_nat + _ankara_tangent_np(uv_nat, ex[..., 4:6]) - CENTER - ex[..., :2]
            p = p.copy()
            p[..., 1] *= np.exp(-ex[..., 2])
            rho = np.sum(p * p, axis=-1) * 1e-6
            denom = f_row * (1.0 + rho * (k + rho * ex[..., 3]))
            a = R_row[..., 2, :] + np.einsum("...i,...ij->...j", p / denom[..., None], R_row[..., :2, :])
            if unit:
                a = a / np.linalg.norm(a, axis=-1, keepdims=True)
        C_out = np.where(v_mask[..., None], C_row, np.nan)
        a_out = np.where(v_mask[..., None], a, np.nan)
        dt_out = np.where(v_mask, dt, np.nan)
        direct = v_mask & (~ext) & np.isin(cov, [1, 2])
        supported = v_mask & (~ext) & np.isin(cov, [1, 2, 3])
        weak = cov == 4
        qual = np.where(~v_mask, "unavailable", np.where(weak | ext, "weak", np.where(cov == 3, "conditional", "supported")))
        return CameraRayResult(
            origin_m=C_out,
            direction=a_out,
            rel_time_s=np.broadcast_to(dt_out, a_out.shape[:-1]),
            valid=np.broadcast_to(v_mask, a_out.shape[:-1]),
            risk={
                "quality": np.broadcast_to(qual, a_out.shape[:-1]),
                "coverage": np.broadcast_to(cov, a_out.shape[:-1]),
                "direct": np.broadcast_to(direct, a_out.shape[:-1]),
                "supported": np.broadcast_to(supported, a_out.shape[:-1]),
                "extrapolated": np.broadcast_to(ext, a_out.shape[:-1]),
            },
        )

    def _image_np(self, y: np.ndarray, f_row: np.ndarray, k: np.ndarray, ex: np.ndarray) -> np.ndarray:
        z = y[..., 2]
        norm = y[..., :2] / np.where(z > 1e-7, z, np.nan)[..., None]
        q = norm * f_row[..., None]
        r = np.sum(q * q, axis=-1) * 1e-6
        a = r * k
        b = ex[..., 3] * r * r
        g = np.ones_like(r)
        for _ in range(7):
            v = g * g
            g = g - ((a + b * v) * v + 1.0 - g) / np.minimum(-0.1, (2.0 * a + 4.0 * b * v) * g - 1.0)
        uv = q * g[..., None]
        uv = uv.copy()
        uv[..., 1] *= np.exp(ex[..., 2])
        target = uv + CENTER + ex[..., :2]
        result = target
        for _ in range(8):
            result = target - _ankara_tangent_np(result, ex[..., 4:6])
        return result

    def project(
        self,
        xyz: np.ndarray,
        j: Any | None = None,
        *,
        velocity: np.ndarray | None = None,
        motion_compensated: bool = False,
        clip: bool = False,
        working_coords: bool = True,
        strict_valid: bool = False,
    ) -> np.ndarray:
        """Exact match to `ankara.py::Camera.project(xyz, velocity=..., inside=clip)`."""
        if motion_compensated and velocity is not None:
            raise ValueError("Ankara rolling-shutter motion time offset must only be compensated once")
        if strict_valid:
            self.require_valid(j)
        sel = self._resolve_j(j)
        pts = np.asarray(xyz, dtype=np.float64)
        vel = None if velocity is None else np.broadcast_to(np.asarray(velocity, dtype=np.float64), pts.shape)
        k = self._k[sel]
        ex = self._ex[sel]
        v_mask = np.asarray(self.valid[sel], dtype=bool)
        while k.ndim < pts.ndim - 1:
            k = np.expand_dims(k, axis=-1)
            ex = np.expand_dims(ex, axis=-2)
            v_mask = np.expand_dims(v_mask, axis=-1)

        v_row = np.full(pts.shape[:-1], 540.0, dtype=np.float64)
        jump = np.zeros_like(v_row)
        uv = np.full(pts.shape[:-1] + (2,), np.nan, dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for _ in range(12):
                R_row, C_row, f_row, dt = self.row(v_row, j=j, strict_valid=False)
                rel = pts - C_row
                if vel is not None:
                    rel = rel + dt[..., None] * vel
                uv = self._image_np(np.einsum("...ij,...j->...i", R_row, rel), f_row, k, ex)
                next_v = np.clip(uv[..., 1], -324.0, 1404.0)
                jump = np.abs(next_v - v_row)
                if not np.any((jump > 1e-8) & np.isfinite(jump)):
                    break
                v_row = np.where(np.isfinite(next_v), next_v, v_row)
        ok = v_mask & np.isfinite(uv).all(axis=-1) & (jump < 1e-4)
        if clip:
            ok &= np.all((uv >= -0.5) & (uv < [1919.5, 1079.5]), axis=-1)
        uv_nat = np.where(ok[..., None], uv, np.nan)
        return self.from_native_pixels(uv_nat) if working_coords else uv_nat

    def to_torch(self, tensor_fn: Any) -> _AnkaraZF6PubTorch:
        return _AnkaraZF6PubTorch(self, tensor_fn)

    def slice_exposures(self, j_indices: Any) -> "AnkaraZF6PubCameraModel":
        idx = _check_non_negative_index(j_indices, self.n_exposures, "j_indices")
        return AnkaraZF6PubCameraModel(
            R=self._R[idx],
            f=self._f[idx],
            k=self._k[idx],
            ex=self._ex[idx],
            tw=self._tw[idx],
            rig=self._rig[idx],
            readout_s=self._readout[idx],
            coverage=self.coverage[idx],
            extrapolated=self.extrapolated[idx],
            cal_frame=self.cal_frame[idx],
            sec=self.sec[idx],
            anchor_id=self.anchor_id[idx],
            venue=self.venue,
            media=self.media,
            sessions=self.sessions,
            ids=self.ids[idx],
            valid=self.valid[idx],
            dissolve=self.dissolve[idx],
            shot=self.shot[idx],
            label=self.label[idx],
            table_sha256=self.table_sha256,
            frame_base=self.frame_base,
        )


# ---------------------------------------------------------------------------
# Loaders & Archive Serialization (`work/cameras.npz`)
# ---------------------------------------------------------------------------

def _build_sessions_from_shots(shot: np.ndarray, label: np.ndarray, valid: np.ndarray, prefix: str) -> tuple[CameraSession, ...]:
    sessions: list[CameraSession] = []
    if len(shot) == 0:
        return ()
    cuts = np.r_[0, np.flatnonzero((np.diff(shot) != 0) | (np.diff(valid.astype(int)) != 0)) + 1, len(shot)]
    for idx_s, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
        st = str(label[a]) or "uncalibrated"
        is_val = bool(valid[a])
        sessions.append(
            CameraSession(
                session_id=f"{prefix}:S{int(shot[a]):02d}:{idx_s:03d}:{st}",
                station=st,
                mount_kind="fixed" if is_val and st in ("main", "low", "left", "right") else ("moving" if is_val else "closeup"),
                lens_id=f"{prefix}:{st}:default",
                exposure_range_j=(int(a), int(b)),
                allow_human_observations=True,
            )
        )
    return tuple(sessions)


def load_chongqing_sp26_model(
    delivery_dir: str | Path,
    clip_name: str,
    *,
    media: MediaSource | None = None,
    expected_clip_sha256: str | None = None,
    expected_delivery_frames: int | None = None,
    station_override: str | None = None,
) -> tuple[ChongqingSP26CameraModel, dict[str, np.ndarray]]:
    """Load Chongqing SP26.1 (`venue.json`, `index.json`, `cameras/<slug>.csv`) aligned once to delivery `f`."""
    root = Path(delivery_dir).resolve()
    index_path = root / "index.json"
    index_doc = json.loads(index_path.read_text(encoding="utf-8-sig"))
    venue_path = root / index_doc["venue"]
    venue_doc = json.loads(venue_path.read_text(encoding="utf-8-sig"))

    # Guard against binding Chongqing diagnostic/rinkside 2nd camera (`other_axis_estimates_m`) to human solver!
    other_axes = ((venue_doc.get("mounts") or {}).get("other_axis_estimates_m") or {})
    if station_override and (station_override in other_axes or station_override.startswith("side")):
        raise ValueError(
            f"Station {station_override!r} is a rinkside 2nd diagnostic camera and cannot provide human fitting observations"
        )

    clip_key = None
    for k, meta in (index_doc.get("clips") or {}).items():
        if clip_name in (k, meta.get("slug"), meta.get("name")):
            clip_key = k
            break
    if clip_key is None:
        raise KeyError(f"Clip {clip_name!r} not found in Chongqing SP26.1 index.json")
    cinfo = index_doc["clips"][clip_key]
    if expected_clip_sha256 and str(cinfo.get("r1_clip_sha256", "")).lower() != expected_clip_sha256.lower():
        raise ValueError(f"Chongqing SP26.1 clip SHA-256 mismatch for {clip_name!r}")

    csv_path = root / cinfo["path"]
    table_sha = _sha_bytes(_sha_file(venue_path).encode() + _sha_file(index_path).encode() + _sha_file(csv_path).encode())
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        rows_all = list(csv.DictReader(handle))
    if len(rows_all) != int(cinfo["frames"]):
        raise ValueError(f"Incomplete Chongqing SP26.1 CSV {csv_path}: {len(rows_all)} != {cinfo['frames']}")
    if expected_delivery_frames is not None and len(rows_all) != int(expected_delivery_frames):
        raise ValueError(
            f"Chongqing SP26.1 table is already in delivery frame base ({len(rows_all)} frames) "
            f"but expected_delivery_frames={expected_delivery_frames}; check for double padding compensation"
        )

    f_all = np.array([int(r["f"]) for r in rows_all], dtype=np.int64)
    if not np.array_equal(f_all, np.arange(len(rows_all), dtype=np.int64)):
        raise ValueError("Chongqing SP26.1 f column is not 0..F-1")
    repeat_f = np.array([bool(int(r["repeat"])) for r in rows_all], dtype=bool)
    j_of_f = np.array([int(r["j"]) for r in rows_all], dtype=np.int64)
    u_of_f = np.array([int(r["u"]) for r in rows_all], dtype=np.int64)
    master_f_all = np.array([int(r["master_f"]) for r in rows_all], dtype=np.int64)
    master_pts_all = np.array([int(r["master_pts"]) for r in rows_all], dtype=np.int64)

    exp_rows = [r for r in rows_all if not int(r["repeat"])]
    J = len(exp_rows)
    ids = np.array([int(r["f"]) for r in exp_rows], dtype=np.int64)
    valid = np.array([bool(int(r["valid"])) for r in exp_rows], dtype=bool)
    dissolve = np.array([bool(int(r["dissolve"])) for r in exp_rows], dtype=bool)
    shot = np.array([int(r["shot"]) for r in exp_rows], dtype=np.int64)
    label = np.array([str(r["view"]) for r in exp_rows], dtype="<U24")
    bad_views = sorted({str(v) for v in label.tolist() if str(v) in other_axes or str(v).startswith("side")})
    if bad_views:
        raise ValueError(
            f"Chongqing SP26.1 table contains diagnostic/rinkside 2nd-camera views {bad_views} forbidden for human fitting"
        )
    quality = np.array([str(r["quality"]) for r in exp_rows], dtype="<U16")
    flags_str = np.array([str(r["flags"]) for r in exp_rows], dtype="<U96")
    master_f_j = np.array([int(r["master_f"]) for r in exp_rows], dtype=np.int64)
    master_pts_j = np.array([int(r["master_pts"]) for r in exp_rows], dtype=np.int64)
    u_of_j = np.array([int(r["u"]) for r in exp_rows], dtype=np.int64)

    def _fcol(key: str) -> np.ndarray:
        return np.array([float(r[key]) if r[key] else np.nan for r in exp_rows], dtype=np.float64)

    C = np.column_stack([_fcol("camera_x_m"), _fcol("camera_y_m"), _fcol("camera_z_m")])
    R = np.stack([[_fcol(f"R{a}{b}") for b in range(3)] for a in range(3)], axis=0).transpose(2, 0, 1)
    focal = _fcol("focal_px")
    pp = np.column_stack([_fcol("cx_px"), _fcol("cy_px")])
    k1 = _fcol("k1")
    k2 = _fcol("k2")

    rk = venue_doc["rink"]
    opt = venue_doc["optical"]
    bds = venue_doc["boards"]
    venue = VenueRevision(
        venue_id=str(venue_doc["id"]),
        version=str(index_doc.get("version", "SP26.1")),
        scale_basis=str(rk.get("length_scale", "length fixed to 60 m, width estimated")),
        length_m=float(rk["length_m"]),
        width_m=float(rk["width_m"]),
        radii_ne_nw_sw_se_m=tuple(float(rk["radii_m"][k]) for k in ("NE", "NW", "SW", "SE")),  # type: ignore[arg-type]
        ice_z_m=float(opt.get("ice_z_m", 0.0)),
        wall_top_m=float(bds["top_z_m"]),
        source_sha256=_sha_file(venue_path),
    )
    tb = tuple(int(x) for x in index_doc.get("time_base", [1, 16000]))
    media_obj = media or MediaSource(
        source_sha256=str(cinfo.get("r1_clip_sha256", "")),
        pixel_mapping=PixelMapping(
            native_size_px=tuple(int(x) for x in index_doc.get("source_size_px", [1920, 1080])),  # type: ignore[arg-type]
            working_size_px=tuple(int(x) for x in index_doc.get("source_size_px", [1920, 1080])),  # type: ignore[arg-type]
        ),
        time_base=tb,  # type: ignore[arg-type]
        first_source_pts=int(master_pts_all[0]),
        source_frame_interval=(int(cinfo["master_f_at_clip_0"]), int(cinfo["master_f_at_clip_0"]) + len(rows_all)),
        calibration_frame_offset=int(cinfo.get("calibration_frame_offset", 0)),
        added_end_frames=int(cinfo.get("added_end_frames", 0)),
    )
    sessions = _build_sessions_from_shots(shot, label, valid, f"sp26:{clip_key}")
    model = ChongqingSP26CameraModel(
        C=C,
        R=R,
        focal_px=focal,
        pp_px=pp,
        k1=k1,
        k2=k2,
        quality=quality,
        flags_str=flags_str,
        master_f=master_f_j,
        master_pts=master_pts_j,
        effective_print_depth_m=float(opt["effective_print_depth_m"]),
        refraction_index=float(opt["refraction_index"]),
        venue=venue,
        media=media_obj,
        sessions=sessions,
        ids=ids,
        valid=valid,
        dissolve=dissolve,
        shot=shot,
        label=label,
        table_sha256=table_sha,
        frame_base="delivery",
    )
    frame_clock = {
        "f": f_all,
        "repeat": repeat_f,
        "source_to_view": j_of_f,
        "view_to_source": ids,
        "view_to_capture": u_of_j,
        "u_per_f": u_of_f,
        "master_f": master_f_all,
        "master_pts": master_pts_all,
        "pts_s": (master_pts_all - master_pts_all[0]) * (float(tb[0]) / float(tb[1])),
    }
    return model, frame_clock


def load_ankara_zf6pub_model(
    camera_dir: str | Path,
    series_slug: str,
    *,
    delivery_frames: int,
    calibration_frame_offset: int = 0,
    added_end_frames: int = 0,
    view_to_source: np.ndarray | None = None,
    shot_per_j: np.ndarray | None = None,
    dissolve_per_j: np.ndarray | None = None,
    media: MediaSource | None = None,
) -> tuple[AnkaraZF6PubCameraModel, dict[str, np.ndarray]]:
    """Load Ankara A3-2 / zf6pub (`world.json` + `series/<slug>.npz`) aligning the calibration-series frame base once.

    Delivery frames outside `[calibration_frame_offset, calibration_frame_offset + series_len)` (such as
    uncalibrated opening prefixes or padded closing frames) get `cal_frame = -1` and
    `valid = False`, never borrowing frame `0` or `-1` (`series_len - 1`).
    """
    root = Path(camera_dir).resolve()
    world_path = root / "world.json"
    world = json.loads(world_path.read_text(encoding="utf-8-sig"))
    series_path = root / "series" / f"{series_slug}.npz"
    if not series_path.is_file():
        raise FileNotFoundError(f"Ankara series file not found: {series_path}")
    table_sha = _sha_bytes(_sha_file(world_path).encode() + _sha_file(series_path).encode())

    with np.load(series_path, allow_pickle=False) as s_npz:
        s_data = {k: s_npz[k] for k in s_npz.files}
    series_len = int(len(s_data["frame"]))
    if int(delivery_frames) != int(calibration_frame_offset) + series_len + int(added_end_frames):
        raise ValueError(
            f"Ankara frame-base alignment mismatch for {series_slug!r}: "
            f"delivery_frames={delivery_frames} != calibration_frame_offset({calibration_frame_offset}) + "
            f"series_len({series_len}) + added_end_frames({added_end_frames})"
        )

    ids = np.arange(delivery_frames, dtype=np.int64) if view_to_source is None else np.asarray(view_to_source, dtype=np.int64)
    J = len(ids)
    cal_idx = ids - int(calibration_frame_offset)
    mapped = (cal_idx >= 0) & (cal_idx < series_len)
    cal_frame = np.where(mapped, cal_idx, -1).astype(np.int64)

    valid = np.zeros(J, dtype=bool)
    station_idx = np.full(J, -1, dtype=np.int32)
    coverage = np.full(J, -1, dtype=np.int32)
    anchor_id = np.full(J, -1, dtype=np.int64)
    sec = np.full(J, np.nan, dtype=np.float64)
    R = np.full((J, 3, 3), np.nan, dtype=np.float64)
    f = np.full(J, np.nan, dtype=np.float64)
    k = np.full(J, np.nan, dtype=np.float64)
    ex = np.full((J, 6), np.nan, dtype=np.float64)
    tw = np.full((J, 4), np.nan, dtype=np.float64)
    rig_arr = np.full((J, 10), np.nan, dtype=np.float64)
    readout = np.full(J, np.nan, dtype=np.float64)
    extrapolated = np.zeros(J, dtype=bool)
    label = np.full(J, "closeup", dtype="<U24")
    shot_from_table = np.full(J, -1, dtype=np.int64)

    m_pos = np.flatnonzero(mapped)
    c_pos = cal_frame[m_pos]
    s_valid = s_data["valid"][c_pos].astype(bool)
    valid[m_pos] = s_valid
    station_idx[m_pos] = s_data["station"][c_pos].astype(np.int32)
    coverage[m_pos] = s_data["coverage"][c_pos].astype(np.int32)
    anchor_id[m_pos] = s_data["anchor_id"][c_pos].astype(np.int64)
    sec[m_pos] = s_data["sec"][c_pos].astype(np.float64)
    shot_from_table[m_pos] = s_data["shot"][c_pos].astype(np.int64)

    stations_meta = world["stations"]
    cam_names = ("main", "left", "right")
    v_pos = m_pos[s_valid]
    vc_pos = cal_frame[v_pos]
    R[v_pos] = s_data["R"][vc_pos].astype(np.float64)
    f[v_pos] = s_data["f"][vc_pos].astype(np.float64)
    k[v_pos] = s_data["k"][vc_pos].astype(np.float64)
    ex[v_pos] = s_data["ex"][vc_pos].astype(np.float64)
    tw[v_pos] = s_data["tw"][vc_pos].astype(np.float64)

    for st_code, st_name in enumerate(cam_names):
        st_info = stations_meta[st_name]
        lo, hi = st_info["range_f_px"]
        mask_st = valid & (station_idx == st_code)
        if np.any(mask_st):
            label[mask_st] = st_name
            rig_arr[mask_st] = np.asarray(st_info["rig"], dtype=np.float64)
            readout[mask_st] = float(st_info["readout_s"])
            extrapolated[mask_st] = (f[mask_st] < lo - 1e-4) | (f[mask_st] > hi + 1e-4)

    if shot_per_j is not None:
        shot = np.asarray(shot_per_j, dtype=np.int64)
    else:
        # Assign distinct monotone shot IDs to unmapped prefix/suffix segments so unmapped frames never merge into a calibrated shot!
        shot = shot_from_table.copy()
        next_shot = int(shot[shot >= 0].max() + 1) if np.any(shot >= 0) else 0
        if np.any(cal_idx < 0):
            shot[cal_idx < 0] = -1
        if np.any(cal_idx >= series_len):
            shot[cal_idx >= series_len] = next_shot
        if np.any(shot < 0):
            shot = np.where(shot < 0, 0, shot + 1)

    dissolve = np.zeros(J, dtype=bool) if dissolve_per_j is None else np.asarray(dissolve_per_j, dtype=bool)
    rk = world["rink"]
    cr = float(rk["corner_radius_m"])
    venue = VenueRevision(
        venue_id="ankara_2026.zf6pub",
        version=f"{world.get('version', 'A3-2')}/{world.get('solution', 'zf6pub')}",
        scale_basis=str(world.get("scale", "Nominal 60 x 30 m convention")),
        length_m=float(rk["length_m"]),
        width_m=float(rk["width_m"]),
        radii_ne_nw_sw_se_m=(cr, cr, cr, cr),
        ice_z_m=float(rk.get("flat_Z", 0.0)),
        wall_top_m=float(rk.get("top_ref_Z", 1.047854225541804)),
        source_sha256=_sha_file(world_path),
    )
    raster = tuple(int(x) for x in world.get("raster", [1920, 1080]))
    media_obj = media or MediaSource(
        source_sha256="",
        pixel_mapping=PixelMapping(native_size_px=raster, working_size_px=raster),  # type: ignore[arg-type]
        calibration_frame_offset=int(calibration_frame_offset),
        added_end_frames=int(added_end_frames),
    )
    sessions = _build_sessions_from_shots(shot, label, valid, f"zf6pub:{series_slug}")
    model = AnkaraZF6PubCameraModel(
        R=R,
        f=f,
        k=k,
        ex=ex,
        tw=tw,
        rig=rig_arr,
        readout_s=readout,
        coverage=coverage,
        extrapolated=extrapolated,
        cal_frame=cal_frame,
        sec=sec,
        anchor_id=anchor_id,
        venue=venue,
        media=media_obj,
        sessions=sessions,
        ids=ids,
        valid=valid,
        dissolve=dissolve,
        shot=shot,
        label=label,
        table_sha256=table_sha,
        frame_base="calibration_series",
    )
    alignment = {
        "view_to_source": ids,
        "cal_frame": cal_frame,
        "mapped": mapped,
        "valid": valid,
        "coverage": coverage,
        "station": station_idx,
        "extrapolated": extrapolated,
    }
    return model, alignment


def save_camera_archive(
    path: str | Path,
    model: CameraModel,
    *,
    local_body: np.ndarray | None = None,
    local_angles: np.ndarray | None = None,
    extra_provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize any unified `CameraModel` into `work/cameras.npz` without losing model fidelity."""
    J = model.n_exposures
    lb = np.zeros(J, dtype=bool) if local_body is None else np.asarray(local_body, dtype=bool)
    la = np.tile([0.0, 0.12, 0.0], (J, 1)) if local_angles is None else np.asarray(local_angles, dtype=np.float64)

    R = model.rotation_matrices()
    C = model.optical_centers()
    f = model.focal_px()
    if isinstance(model, LegacyPTZCameraModel):
        cam_5 = model._cam.copy()
    elif isinstance(model, ChongqingSP26CameraModel):
        cam_5 = _rot_to_ptz_approx(np.nan_to_num(R, nan=0.0), np.nan_to_num(f, nan=4000.0), np.nan_to_num(model._k1, nan=0.0))
        cam_5[~model.valid] = np.nan
    elif isinstance(model, AnkaraZF6PubCameraModel):
        cam_5 = _rot_to_ptz_approx(np.nan_to_num(R, nan=0.0), np.nan_to_num(f, nan=5000.0), np.nan_to_num(model._k, nan=0.0))
        cam_5[~model.valid] = np.nan
    else:
        raise TypeError(f"Unsupported CameraModel {type(model)!r}")

    payload: dict[str, Any] = {
        "ids": model.ids,
        "cam": cam_5,
        "center": C,
        "R_exact": R,
        "focal_exact": f,
        "principal_exact": model.principal_px(),
        "dim": model.venue.nominal_dim_m,
        "label": model.label,
        "shot": model.shot,
        "valid": model.valid,
        "dissolve": model.dissolve,
        "local_body": lb,
        "local_angles": la,
        "camera_model_kind": np.array(model.kind),
        "camera_meta_json": np.array(json.dumps(model.metadata_dict(), sort_keys=True, ensure_ascii=False)),
    }
    if isinstance(model, ChongqingSP26CameraModel):
        payload.update(
            cq_k1=model._k1,
            cq_k2=model._k2,
            cq_quality=model.quality,
            cq_flags=model.flags_str,
            cq_master_f=model.master_f,
            cq_master_pts=model.master_pts,
            cq_print_depth_m=np.float64(model.effective_print_depth_m),
            cq_refraction_index=np.float64(model.refraction_index),
        )
    elif isinstance(model, AnkaraZF6PubCameraModel):
        payload.update(
            ank_k=model._k,
            ank_ex=model._ex,
            ank_tw=model._tw,
            ank_rig=model._rig,
            ank_readout_s=model._readout,
            ank_coverage=model.coverage,
            ank_extrapolated=model.extrapolated,
            ank_cal_frame=model.cal_frame,
            ank_sec=model.sec,
            ank_anchor_id=model.anchor_id,
        )
    if extra_provenance:
        payload.update(extra_provenance)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **payload)
    return {"path": out_path.as_posix(), "sha256": _sha_file(out_path), "camera_digest": model.digest()}


def load_camera_model_from_archive(data: dict[str, Any]) -> CameraModel:
    """Reconstruct exact `CameraModel` (`legacy_ptz`, `chongqing_sp26`, or `ankara_zf6pub`) from `cameras.npz`."""
    ids = np.asarray(data["ids"], dtype=np.int64)
    valid = np.asarray(data["valid"], dtype=bool)
    dissolve = np.asarray(data.get("dissolve", np.zeros_like(valid)), dtype=bool)
    shot = np.asarray(data["shot"], dtype=np.int64)
    label = np.asarray(data["label"], dtype="<U24")
    dim = np.asarray(data.get("dim", [60.0, 30.0, 8.5]), dtype=np.float64)

    kind = str(data["camera_model_kind"].item()) if "camera_model_kind" in data else "legacy_ptz"
    meta = json.loads(str(data["camera_meta_json"].item())) if "camera_meta_json" in data else {}

    v_doc = meta.get("venue") or {}
    radii = tuple(float(x) for x in v_doc.get("radii_ne_nw_sw_se_m", [dim[2]] * 4))
    venue = VenueRevision(
        venue_id=str(v_doc.get("venue_id", "legacy_venue")),
        version=str(v_doc.get("version", "v1")),
        scale_basis=str(v_doc.get("scale_basis", "legacy rink dimensions")),
        length_m=float(v_doc.get("length_m", dim[0])),
        width_m=float(v_doc.get("width_m", dim[1])),
        radii_ne_nw_sw_se_m=radii,  # type: ignore[arg-type]
        ice_z_m=float(v_doc.get("ice_z_m", 0.0)),
        wall_top_m=float(v_doc.get("wall_top_m", 1.15)),
        source_sha256=str(v_doc.get("source_sha256", "")),
    )
    m_doc = meta.get("media") or {}
    media = MediaSource(
        source_sha256=str(m_doc.get("source_sha256", "")),
        pixel_mapping=PixelMapping.from_dict(m_doc.get("pixel_mapping")),
        pixel_aspect_ratio=tuple(int(x) for x in m_doc.get("pixel_aspect_ratio", [1, 1])),  # type: ignore[arg-type]
        scan_mode=str(m_doc.get("scan_mode", "progressive")),
        time_base=tuple(int(x) for x in m_doc.get("time_base", [1, 1000])),  # type: ignore[arg-type]
        first_source_pts=int(m_doc.get("first_source_pts", 0)),
        source_frame_interval=tuple(int(x) for x in m_doc.get("source_frame_interval", [0, 0])),  # type: ignore[arg-type]
        calibration_frame_offset=int(m_doc.get("calibration_frame_offset", 0)),
        added_end_frames=int(m_doc.get("added_end_frames", 0)),
    )
    raw_sessions = meta.get("sessions")
    if raw_sessions:
        sessions = tuple(
            CameraSession(
                session_id=str(s["session_id"]),
                station=str(s["station"]),
                mount_kind=str(s["mount_kind"]),
                lens_id=str(s["lens_id"]),
                exposure_range_j=(int(s["exposure_range_j"][0]), int(s["exposure_range_j"][1])),
                allow_human_observations=bool(s.get("allow_human_observations", True)),
            )
            for s in raw_sessions
        )
    else:
        sessions = _build_sessions_from_shots(shot, label, valid, kind)

    table_sha = str(meta.get("table_sha256", ""))
    frame_base = str(meta.get("frame_base", "delivery"))

    if kind == "chongqing_sp26":
        return ChongqingSP26CameraModel(
            C=np.asarray(data["center"], dtype=np.float64),
            R=np.asarray(data["R_exact"], dtype=np.float64),
            focal_px=np.asarray(data["focal_exact"], dtype=np.float64),
            pp_px=np.asarray(data["principal_exact"], dtype=np.float64),
            k1=np.asarray(data["cq_k1"], dtype=np.float64),
            k2=np.asarray(data["cq_k2"], dtype=np.float64),
            quality=np.asarray(data["cq_quality"], dtype="<U16"),
            flags_str=np.asarray(data["cq_flags"], dtype="<U96"),
            master_f=np.asarray(data["cq_master_f"], dtype=np.int64),
            master_pts=np.asarray(data["cq_master_pts"], dtype=np.int64),
            effective_print_depth_m=float(data["cq_print_depth_m"]),
            refraction_index=float(data["cq_refraction_index"]),
            venue=venue,
            media=media,
            sessions=sessions,
            ids=ids,
            valid=valid,
            dissolve=dissolve,
            shot=shot,
            label=label,
            table_sha256=table_sha,
            frame_base=frame_base,
        )
    if kind == "ankara_zf6pub":
        return AnkaraZF6PubCameraModel(
            R=np.asarray(data["R_exact"], dtype=np.float64),
            f=np.asarray(data["focal_exact"], dtype=np.float64),
            k=np.asarray(data["ank_k"], dtype=np.float64),
            ex=np.asarray(data["ank_ex"], dtype=np.float64),
            tw=np.asarray(data["ank_tw"], dtype=np.float64),
            rig=np.asarray(data["ank_rig"], dtype=np.float64),
            readout_s=np.asarray(data["ank_readout_s"], dtype=np.float64),
            coverage=np.asarray(data["ank_coverage"], dtype=np.int32),
            extrapolated=np.asarray(data["ank_extrapolated"], dtype=bool),
            cal_frame=np.asarray(data["ank_cal_frame"], dtype=np.int64),
            sec=np.asarray(data["ank_sec"], dtype=np.float64),
            anchor_id=np.asarray(data["ank_anchor_id"], dtype=np.int64),
            venue=venue,
            media=media,
            sessions=sessions,
            ids=ids,
            valid=valid,
            dissolve=dissolve,
            shot=shot,
            label=label,
            table_sha256=table_sha,
            frame_base=frame_base,
        )
    return LegacyPTZCameraModel(
        cam=np.asarray(data["cam"], dtype=np.float64),
        center=np.asarray(data["center"], dtype=np.float64),
        venue=venue,
        media=media,
        sessions=sessions,
        ids=ids,
        valid=valid,
        dissolve=dissolve,
        shot=shot,
        label=label,
        table_sha256=table_sha,
        frame_base=frame_base,
    )
