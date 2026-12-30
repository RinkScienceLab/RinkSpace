"""Native entity, body, and independent skate-gear binding for solver and export.

Consumes an explicitly configured entity registry (`rinkscience.entity_binding/1.1`).
Contains no hardcoded external workspace paths, no implicit `library/` or `latest`
fallbacks, and no athlete-, program-, or frame-specific special cases.
"""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .skeleton import BOOT_SECTIONS, GEAR, LENGTHS

ENTITY_SCHEMA_VERSION = "rinkscience.entity_binding/1.1"
BODY_GEOMETRY_HASH_SPEC = "body_geometry_hash/v1"
GEAR_GEOMETRY_HASH_SPEC = "gear_geometry_hash/v1"
APPEARANCE_HASH_SPEC = "appearance_hash/v1"
BINDING_DIGEST_SPEC = "program_binding_digest/v1"
STAGE_PROVENANCE_SPEC = "ice.stage_provenance/v1"

SEGMENT_NAMES: tuple[str, ...] = (
    "femur",
    "tibia",
    "trunk",
    "upper",
    "fore",
    "shoulder",
    "hip",
    "neck",
    "ears",
    "nose",
    "palm",
)
REQUIRED_GEAR_FIELDS: tuple[str, ...] = (
    "rail",
    "ankle_up",
    "ankle_back",
    "tip_lift",
    "tail_lift",
)
ROCKER_POINT_NAMES: tuple[str, ...] = ("tail", "rear", "mid", "fore", "pick")
CANONICAL_DECIMALS = 9


class BindingError(ValueError):
    """Structured error raised whenever entity binding or artifact provenance fails."""

    error_code = "binding_error"

    def __init__(
        self,
        message: str,
        *,
        program_key: str | None = None,
        conflict_field: str | None = None,
        entry_point: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.program_key = program_key
        self.conflict_field = conflict_field
        self.entry_point = entry_point
        self.details = details or {}


class MissingProfileError(BindingError):
    error_code = "missing_profile"


class MissingGearError(BindingError):
    error_code = "missing_gear"


class WrongAthleteError(BindingError):
    error_code = "wrong_athlete"


class OverlappingRevisionError(BindingError):
    error_code = "overlapping_revision"


class SegmentCompensationError(BindingError):
    error_code = "segment_compensation"


class HashMismatchError(BindingError):
    error_code = "hash_mismatch"


class ProgramIdentityMismatchError(BindingError):
    error_code = "program_identity_mismatch"


class StaleBindingError(BindingError):
    error_code = "stale_binding"


class ArtifactIntegrityError(BindingError):
    error_code = "artifact_integrity_mismatch"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    with open(Path(path), "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_float(value: Any, *, field_name: str) -> str:
    if value is None or isinstance(value, bool):
        raise HashMismatchError(
            f"Field {field_name!r} must be a finite real number, got {value!r}",
            conflict_field=field_name,
        )
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise HashMismatchError(
            f"Field {field_name!r} is not numeric: {value!r}",
            conflict_field=field_name,
        ) from exc
    if not math.isfinite(f):
        raise HashMismatchError(
            f"Field {field_name!r} must be finite, got {f!r}",
            conflict_field=field_name,
        )
    rounded = round(f, CANONICAL_DECIMALS)
    if rounded == 0.0:
        rounded = 0.0
    return f"{rounded:.{CANONICAL_DECIMALS}f}"


def derive_model_net_height_m(
    segments_m: dict[str, float],
    bare_ankle_m: float,
    ear_to_vertex_m: float,
) -> float:
    return float(
        float(bare_ankle_m)
        + float(segments_m["tibia"])
        + float(segments_m["femur"])
        + float(segments_m["trunk"])
        + float(segments_m["neck"])
        + float(ear_to_vertex_m)
    )


def compute_body_geometry_hash(
    *,
    units: str,
    segments_m: dict[str, float],
    bare_ankle_m: float,
    ear_to_vertex_m: float,
    segment_endpoints: dict[str, dict[str, Any]],
) -> str:
    if units != "m":
        raise HashMismatchError(f"Unsupported body units {units!r}; expected 'm'", conflict_field="units")
    missing = [name for name in SEGMENT_NAMES if name not in segments_m]
    if missing:
        raise HashMismatchError(f"Missing required body segments: {missing}", conflict_field="segments_m")
    extra = sorted(set(segments_m) - set(SEGMENT_NAMES))
    if extra:
        raise HashMismatchError(f"Unexpected body segments: {extra}", conflict_field="segments_m")

    norm_segments: dict[str, str] = {}
    for name in sorted(SEGMENT_NAMES):
        val = float(segments_m[name])
        if not math.isfinite(val) or val <= 0.0:
            raise HashMismatchError(
                f"Body segment {name!r} must be positive and finite, got {val!r}",
                conflict_field=f"segments_m.{name}",
            )
        norm_segments[name] = canonical_float(val, field_name=f"segments_m.{name}")

    missing_ep = [name for name in SEGMENT_NAMES if name not in segment_endpoints]
    if missing_ep:
        raise HashMismatchError(
            f"Missing segment endpoint definitions: {missing_ep}",
            conflict_field="segment_endpoints",
        )
    norm_endpoints: dict[str, Any] = {}
    for name in sorted(SEGMENT_NAMES):
        ep = segment_endpoints[name]
        ep_entry: dict[str, Any] = {"direction": str(ep["direction"])}
        if "left" in ep and "right" in ep:
            ep_entry["left"] = [str(x) for x in ep["left"]]
            ep_entry["right"] = [str(x) for x in ep["right"]]
        elif "pair" in ep:
            ep_entry["pair"] = [str(x) for x in ep["pair"]]
        else:
            raise HashMismatchError(
                f"Endpoint definition for {name!r} must define 'left'/'right' or 'pair'",
                conflict_field=f"segment_endpoints.{name}",
            )
        norm_endpoints[name] = ep_entry

    payload = {
        "spec_version": BODY_GEOMETRY_HASH_SPEC,
        "units": units,
        "numeric_rounding_m": f"1e-{CANONICAL_DECIMALS}",
        "segments_m": norm_segments,
        "bare_ankle_m": canonical_float(bare_ankle_m, field_name="bare_ankle_m"),
        "ear_to_vertex_m": canonical_float(ear_to_vertex_m, field_name="ear_to_vertex_m"),
        "segment_endpoints": norm_endpoints,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def compute_gear_geometry_hash(
    *,
    units: str,
    gear_scale: float | None,
    gear_m: dict[str, float] | None,
    rocker_5pt_local_m: dict[str, list[float]] | None,
    boot_sections_m: list[list[float]] | None,
) -> str:
    if units != "m":
        raise MissingGearError(f"Unsupported gear units {units!r}; expected 'm'", conflict_field="gear.units")
    if gear_scale is None or not math.isfinite(float(gear_scale)) or float(gear_scale) <= 0.0:
        raise MissingGearError(f"Missing or invalid gear_scale: {gear_scale!r}", conflict_field="gear.gear_scale")
    if not isinstance(gear_m, dict):
        raise MissingGearError("Missing gear_m geometry dictionary", conflict_field="gear.gear_m")

    norm_gear: dict[str, str] = {}
    for field in sorted(REQUIRED_GEAR_FIELDS):
        if field not in gear_m or gear_m[field] is None:
            raise MissingGearError(f"Missing required gear parameter gear_m.{field}", conflict_field=f"gear.gear_m.{field}")
        val = float(gear_m[field])
        if not math.isfinite(val) or val <= 0.0:
            raise MissingGearError(
                f"Gear parameter gear_m.{field} must be positive and finite, got {val!r}",
                conflict_field=f"gear.gear_m.{field}",
            )
        norm_gear[field] = canonical_float(val, field_name=f"gear_m.{field}")

    if not isinstance(rocker_5pt_local_m, dict):
        raise MissingGearError("Missing rocker_5pt_local_m", conflict_field="gear.rocker_5pt_local_m")
    norm_rocker: dict[str, list[str]] = {}
    for pt in ROCKER_POINT_NAMES:
        if pt not in rocker_5pt_local_m or len(rocker_5pt_local_m[pt]) != 2:
            raise MissingGearError(
                f"Invalid rocker_5pt_local_m entry for {pt!r}",
                conflict_field=f"gear.rocker_5pt_local_m.{pt}",
            )
        norm_rocker[pt] = [
            canonical_float(rocker_5pt_local_m[pt][0], field_name=f"rocker.{pt}.F"),
            canonical_float(rocker_5pt_local_m[pt][1], field_name=f"rocker.{pt}.U"),
        ]

    if not boot_sections_m or any(len(row) != 4 for row in boot_sections_m):
        raise MissingGearError("Missing or malformed boot_sections_m", conflict_field="gear.boot_sections_m")
    norm_sections = [
        [canonical_float(v, field_name=f"boot_sections_m[{i}][{j}]") for j, v in enumerate(row)]
        for i, row in enumerate(boot_sections_m)
    ]

    payload = {
        "spec_version": GEAR_GEOMETRY_HASH_SPEC,
        "units": units,
        "numeric_rounding_m": f"1e-{CANONICAL_DECIMALS}",
        "gear_scale": canonical_float(gear_scale, field_name="gear_scale"),
        "gear_m": norm_gear,
        "rocker_5pt_local_m": norm_rocker,
        "boot_sections_m": norm_sections,
    }
    return sha256_bytes(canonical_json_bytes(payload))


def compute_appearance_hash(appearance_fields: dict[str, Any]) -> str:
    payload = {
        "spec_version": APPEARANCE_HASH_SPEC,
        "cover_mode": appearance_fields.get("cover_mode"),
        "exterior_color": appearance_fields.get("exterior_color"),
        "exposed_white_region": appearance_fields.get("exposed_white_region"),
        "costume_brief": appearance_fields.get("costume_brief"),
        "boot_tape_detail": appearance_fields.get("boot_tape_detail"),
        "appearance_confidence": appearance_fields.get("appearance_confidence"),
    }
    return sha256_bytes(canonical_json_bytes(payload))


def compute_binding_digest(
    *,
    program_key: str,
    event_id: str,
    segment_id: str,
    relative_results: str,
    delivery_clip_sha256: str,
    athlete_id: str,
    body_revision_id: str,
    body_geometry_hash: str,
    gear_revision_id: str,
    gear_geometry_hash: str,
    appearance_id: str,
    appearance_hash: str,
) -> str:
    payload = {
        "spec_version": BINDING_DIGEST_SPEC,
        "program_key": program_key,
        "event_id": event_id,
        "segment_id": segment_id,
        "relative_results": relative_results,
        "delivery_clip_sha256": delivery_clip_sha256,
        "athlete_id": athlete_id,
        "body_revision_id": body_revision_id,
        "body_geometry_hash": body_geometry_hash,
        "gear_revision_id": gear_revision_id,
        "gear_geometry_hash": gear_geometry_hash,
        "appearance_id": appearance_id,
        "appearance_hash": appearance_hash,
    }
    return sha256_bytes(canonical_json_bytes(payload))


@dataclass(frozen=True)
class ResolvedBinding:
    program_key: str
    event_id: str
    segment_id: str
    relative_results: str
    delivery_clip_sha256: str
    hz: float
    athlete_id: str
    athlete_record: dict[str, Any]
    body_revision_id: str
    body_geometry_hash: str
    body_scale: float
    segments_m: dict[str, float]
    bare_ankle_m: float
    ear_to_vertex_m: float
    model_net_height_m: float
    segment_endpoints: dict[str, Any]
    neutral_torso_chain: dict[str, Any]
    gear_revision_id: str
    gear_geometry_hash: str
    gear_scale: float
    gear_m: dict[str, float]
    rocker_5pt_local_m: dict[str, list[float]]
    boot_sections_m: list[list[float]]
    mounting_coords_m: dict[str, Any]
    appearance_id: str
    appearance_hash: str
    appearance_record: dict[str, Any]
    binding_digest: str
    derived_boot_lift_m: float
    derived_skating_height_m: float
    registry_path: str
    registry_sha256: str

    @property
    def leg_ratio(self) -> float:
        base_leg = (LENGTHS["femur"] + LENGTHS["tibia"]) * self.body_scale
        return float((self.segments_m["femur"] + self.segments_m["tibia"]) / base_leg)

    def rocker_5pt_array(self) -> np.ndarray:
        return np.array([self.rocker_5pt_local_m[k] for k in ROCKER_POINT_NAMES], dtype=np.float64)

    def boot_sections_array(self) -> np.ndarray:
        return np.asarray(self.boot_sections_m, dtype=np.float64)

    def body_model_summary(self) -> dict[str, Any]:
        return {
            "program_key": self.program_key,
            "athlete_id": self.athlete_id,
            "id": self.athlete_id,
            "event_id": self.event_id,
            "segment_id": self.segment_id,
            "relative_results": self.relative_results,
            "delivery_clip_sha256": self.delivery_clip_sha256,
            "body_revision_id": self.body_revision_id,
            "body_geometry_hash": self.body_geometry_hash,
            "gear_revision_id": self.gear_revision_id,
            "gear_geometry_hash": self.gear_geometry_hash,
            "appearance_id": self.appearance_id,
            "appearance_hash": self.appearance_hash,
            "binding_digest": self.binding_digest,
            "units": "m",
            "scale": self.body_scale,
            "segments_m": dict(self.segments_m),
            "bare_ankle_m": self.bare_ankle_m,
            "ear_to_vertex_m": self.ear_to_vertex_m,
            "boot_lift_m": self.derived_boot_lift_m,
            "body_height_m": self.model_net_height_m,
            "skating_height_m": self.derived_skating_height_m,
            "gear_scale": self.gear_scale,
            "gear_m": dict(self.gear_m),
            "rocker_5pt_local_m": {k: list(v) for k, v in self.rocker_5pt_local_m.items()},
        }

    def cache_signature(self) -> dict[str, Any]:
        return {
            "schema_version": ENTITY_SCHEMA_VERSION,
            "program_key": self.program_key,
            "event_id": self.event_id,
            "segment_id": self.segment_id,
            "relative_results": self.relative_results,
            "delivery_clip_sha256": self.delivery_clip_sha256,
            "athlete_id": self.athlete_id,
            "body_revision_id": self.body_revision_id,
            "body_geometry_hash": self.body_geometry_hash,
            "gear_revision_id": self.gear_revision_id,
            "gear_geometry_hash": self.gear_geometry_hash,
            "appearance_id": self.appearance_id,
            "appearance_hash": self.appearance_hash,
            "binding_digest": self.binding_digest,
            "registry_sha256": self.registry_sha256,
        }


def _parse_iso_date(value: str | None, *, field_name: str, program_key: str | None = None) -> dt.date | None:
    if value is None:
        return None
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError as exc:
        raise BindingError(
            f"Invalid ISO date {value!r} for {field_name}",
            program_key=program_key,
            conflict_field=field_name,
        ) from exc


def _extract_event_ids(win: dict[str, Any]) -> set[str]:
    return set(win.get("bound_event_ids") or win.get("event_ids") or [])


def _intervals_overlap(
    start_a: dt.date | None,
    end_a: dt.date | None,
    start_b: dt.date | None,
    end_b: dt.date | None,
) -> bool:
    if end_a is not None and start_b is not None and end_a <= start_b:
        return False
    if end_b is not None and start_a is not None and end_b <= start_a:
        return False
    return True


def _window_applies(
    rev: dict[str, Any],
    *,
    event_id: str | None,
    program_date: dt.date | None,
    program_key: str | None,
) -> bool:
    ew = rev.get("effective_window") or {}
    mode = ew.get("mode", "event_bound_unknown_date")
    if mode in ("event_bound_unknown_date", "event_set"):
        events = _extract_event_ids(ew)
        if not events:
            raise BindingError(
                f"Event-bound BodyRevision {rev.get('body_revision_id')} has empty bound_event_ids",
                program_key=program_key,
                conflict_field="effective_window.bound_event_ids",
            )
        return True if event_id is None else (event_id in events)
    if mode == "date_interval":
        start = _parse_iso_date(ew.get("effective_start_date"), field_name="effective_start_date", program_key=program_key)
        end = _parse_iso_date(ew.get("effective_end_date"), field_name="effective_end_date", program_key=program_key)
        if start is not None and end is not None and end <= start:
            raise BindingError(
                f"Empty or inverted half-open interval [{start}, {end}) on {rev.get('body_revision_id')}",
                program_key=program_key,
                conflict_field="effective_window",
            )
        if program_date is None:
            events = _extract_event_ids(ew)
            return bool(events and event_id is not None and event_id in events)
        if start is not None and program_date < start:
            return False
        if end is not None and program_date >= end:
            return False
        return True
    raise BindingError(
        f"Unsupported effective_window mode {mode!r}",
        program_key=program_key,
        conflict_field="effective_window.mode",
    )


def _check_active_overlaps(
    active_revs: list[dict[str, Any]],
    *,
    athlete_id: str,
    program_key: str | None,
    entry_point: str,
) -> None:
    for i in range(len(active_revs)):
        for j in range(i + 1, len(active_revs)):
            ra, rb = active_revs[i], active_revs[j]
            ewa, ewb = ra.get("effective_window") or {}, rb.get("effective_window") or {}
            ma = ewa.get("mode", "event_bound_unknown_date")
            mb = ewb.get("mode", "event_bound_unknown_date")
            if ma in ("event_bound_unknown_date", "event_set") and mb in ("event_bound_unknown_date", "event_set"):
                overlap = sorted(_extract_event_ids(ewa) & _extract_event_ids(ewb))
                if overlap:
                    raise OverlappingRevisionError(
                        f"[{entry_point}] Overlapping active BodyRevisions for {athlete_id!r} on {overlap}: "
                        f"{ra.get('body_revision_id')} vs {rb.get('body_revision_id')}",
                        program_key=program_key,
                        conflict_field="effective_window.bound_event_ids",
                        entry_point=entry_point,
                    )
            elif ma == "date_interval" and mb == "date_interval":
                sa = _parse_iso_date(ewa.get("effective_start_date"), field_name="effective_start_date", program_key=program_key)
                ea = _parse_iso_date(ewa.get("effective_end_date"), field_name="effective_end_date", program_key=program_key)
                sb = _parse_iso_date(ewb.get("effective_start_date"), field_name="effective_start_date", program_key=program_key)
                eb = _parse_iso_date(ewb.get("effective_end_date"), field_name="effective_end_date", program_key=program_key)
                if _intervals_overlap(sa, ea, sb, eb):
                    raise OverlappingRevisionError(
                        f"[{entry_point}] Overlapping active date intervals for {athlete_id!r}: "
                        f"{ra.get('body_revision_id')} vs {rb.get('body_revision_id')}",
                        program_key=program_key,
                        conflict_field="effective_window",
                        entry_point=entry_point,
                    )
            else:
                raise OverlappingRevisionError(
                    f"[{entry_point}] Mixed active effective_window modes for {athlete_id!r}: "
                    f"{ra.get('body_revision_id')} ({ma}) vs {rb.get('body_revision_id')} ({mb})",
                    program_key=program_key,
                    conflict_field="effective_window.mode",
                    entry_point=entry_point,
                )


def _extract_chain_reference_segments(body_rev: dict[str, Any]) -> dict[str, float] | None:
    chain = body_rev.get("neutral_torso_chain") or {}
    mapping = {
        "femur": chain.get("femur_m"),
        "tibia": chain.get("tibia_m"),
        "trunk": chain.get("trunk_neutral_m"),
        "upper": chain.get("upper_m"),
        "fore": chain.get("fore_m"),
        "shoulder": chain.get("shoulder_width_m"),
        "hip": chain.get("pelvis_width_m"),
        "neck": chain.get("neck_neutral_m"),
        "ears": chain.get("ears_m"),
        "nose": chain.get("nose_m"),
        "palm": chain.get("palm_m"),
    }
    if all(v is not None for v in mapping.values()):
        return {k: float(v) for k, v in mapping.items()}
    return None


def _validate_body_dict(
    body_rev: dict[str, Any] | None,
    *,
    expected_athlete_id: str,
    expected_hash: str,
    program_key: str,
    entry_point: str,
    reference_segments: dict[str, float] | None = None,
) -> str:
    if not isinstance(body_rev, dict):
        raise MissingProfileError(
            f"[{entry_point}] Missing BodyRevision for {program_key!r}",
            program_key=program_key,
            conflict_field="body_revision_id",
            entry_point=entry_point,
        )
    if body_rev.get("athlete_id") != expected_athlete_id:
        raise WrongAthleteError(
            f"[{entry_point}] BodyRevision {body_rev.get('body_revision_id')} belongs to "
            f"{body_rev.get('athlete_id')!r}, expected {expected_athlete_id!r}",
            program_key=program_key,
            conflict_field="athlete_id",
            entry_point=entry_point,
        )
    segs = body_rev.get("segments_m")
    if not isinstance(segs, dict):
        raise HashMismatchError(
            f"[{entry_point}] BodyRevision {body_rev.get('body_revision_id')} missing segments_m",
            program_key=program_key,
            conflict_field="segments_m",
            entry_point=entry_point,
        )
    bare_ankle = float(body_rev["bare_ankle_m"])
    ear_to_vertex = float(body_rev["ear_to_vertex_m"])
    actual_hash = compute_body_geometry_hash(
        units=str(body_rev.get("units", "m")),
        segments_m=segs,
        bare_ankle_m=bare_ankle,
        ear_to_vertex_m=ear_to_vertex,
        segment_endpoints=body_rev.get("segment_endpoints") or {},
    )
    stored_hash = str(body_rev.get("body_geometry_hash", ""))
    recomputed_net = derive_model_net_height_m(segs, bare_ankle, ear_to_vertex)
    stored_net = float(body_rev.get("model_net_height_m", recomputed_net))

    if actual_hash != stored_hash or actual_hash != expected_hash:
        ref = reference_segments or _extract_chain_reference_segments(body_rev) or {}
        diffs = {
            k: float(segs[k]) - float(ref[k])
            for k in SEGMENT_NAMES
            if k in segs and k in ref and abs(float(segs[k]) - float(ref[k])) > 1e-9
        }
        height_invariant = abs(recomputed_net - stored_net) < 1e-6
        leg_invariant = (
            "femur" in diffs
            and "tibia" in diffs
            and abs((float(segs["femur"]) + float(segs["tibia"])) - (float(ref["femur"]) + float(ref["tibia"]))) < 1e-6
        )
        if diffs and (height_invariant or leg_invariant):
            raise SegmentCompensationError(
                f"[{entry_point}] Segment compensation detected on {body_rev.get('body_revision_id')}: "
                f"changed={sorted(diffs)} with total height/leg-length invariant",
                program_key=program_key,
                conflict_field="segments_m:" + ",".join(sorted(diffs)),
                entry_point=entry_point,
                details={"changed_segments_delta_m": diffs, "actual_hash": actual_hash, "expected_hash": expected_hash},
            )
        raise HashMismatchError(
            f"[{entry_point}] Body geometry hash mismatch for {body_rev.get('body_revision_id')}",
            program_key=program_key,
            conflict_field="body_geometry_hash",
            entry_point=entry_point,
            details={"stored_hash": stored_hash, "expected_hash": expected_hash, "actual_hash": actual_hash},
        )
    if abs(recomputed_net - stored_net) > 1e-6:
        raise HashMismatchError(
            f"[{entry_point}] Body net height mismatch on {body_rev.get('body_revision_id')}",
            program_key=program_key,
            conflict_field="model_net_height_m",
            entry_point=entry_point,
        )
    return actual_hash


def _validate_gear_dict(
    gear_rev: dict[str, Any] | None,
    *,
    expected_athlete_id: str,
    expected_hash: str,
    program_key: str,
    entry_point: str,
) -> str:
    if not isinstance(gear_rev, dict):
        raise MissingGearError(
            f"[{entry_point}] Missing GearRevision for {program_key!r}; fallback to body scale is forbidden",
            program_key=program_key,
            conflict_field="gear_revision_id",
            entry_point=entry_point,
        )
    if gear_rev.get("athlete_id") != expected_athlete_id:
        raise WrongAthleteError(
            f"[{entry_point}] GearRevision {gear_rev.get('gear_revision_id')} belongs to "
            f"{gear_rev.get('athlete_id')!r}, expected {expected_athlete_id!r}",
            program_key=program_key,
            conflict_field="athlete_id",
            entry_point=entry_point,
        )
    actual_hash = compute_gear_geometry_hash(
        units=str(gear_rev.get("units", "m")),
        gear_scale=gear_rev.get("gear_scale"),
        gear_m=gear_rev.get("gear_m"),
        rocker_5pt_local_m=gear_rev.get("rocker_5pt_local_m"),
        boot_sections_m=gear_rev.get("boot_sections_m"),
    )
    stored_hash = str(gear_rev.get("gear_geometry_hash", ""))
    if actual_hash != stored_hash or actual_hash != expected_hash:
        raise HashMismatchError(
            f"[{entry_point}] Gear geometry hash mismatch for {gear_rev.get('gear_revision_id')}",
            program_key=program_key,
            conflict_field="gear_geometry_hash",
            entry_point=entry_point,
            details={"stored_hash": stored_hash, "expected_hash": expected_hash, "actual_hash": actual_hash},
        )
    gm = gear_rev["gear_m"]
    rk = gear_rev["rocker_5pt_local_m"]
    rail = float(gm["rail"])
    if (
        abs(float(rk["tail"][0]) + 0.5 * rail) > 1e-6
        or abs(float(rk["pick"][0]) - 0.5 * rail) > 1e-6
        or abs(float(rk["tail"][1]) - float(gm["tail_lift"])) > 1e-6
        or abs(float(rk["pick"][1]) - float(gm["tip_lift"])) > 1e-6
        or abs(float(rk["mid"][0])) > 1e-9
        or abs(float(rk["mid"][1])) > 1e-9
    ):
        raise HashMismatchError(
            f"[{entry_point}] Gear rocker_5pt_local_m endpoints disagree with gear_m on {gear_rev.get('gear_revision_id')}",
            program_key=program_key,
            conflict_field="rocker_5pt_local_m",
            entry_point=entry_point,
        )
    mc = gear_rev.get("mounting_coords_m") or {}
    ab = float(gm["ankle_back"])
    au = float(gm["ankle_up"])
    if "ankle_in_rail_frame_FLu" in mc:
        af, _, au_v = [float(x) for x in mc["ankle_in_rail_frame_FLu"]]
        if abs(af + ab) > 1e-6 or abs(au_v - au) > 1e-6:
            raise HashMismatchError(
                f"[{entry_point}] Gear mounting_coords_m.ankle_in_rail_frame_FLu disagrees with gear_m",
                program_key=program_key,
                conflict_field="mounting_coords_m.ankle_in_rail_frame_FLu",
                entry_point=entry_point,
            )
    if "rail_mid_from_ankle_FLu" in mc:
        mf, _, mu_v = [float(x) for x in mc["rail_mid_from_ankle_FLu"]]
        if abs(mf - ab) > 1e-6 or abs(mu_v + au) > 1e-6:
            raise HashMismatchError(
                f"[{entry_point}] Gear mounting_coords_m.rail_mid_from_ankle_FLu disagrees with gear_m",
                program_key=program_key,
                conflict_field="mounting_coords_m.rail_mid_from_ankle_FLu",
                entry_point=entry_point,
            )
    return actual_hash


def load_registry_file(registry_path: str | Path) -> tuple[dict[str, Any], str, Path]:
    path = Path(registry_path).resolve()
    if not path.is_file():
        raise MissingProfileError(
            f"Authoritative entity registry file does not exist: {path}",
            conflict_field="registry_path",
        )
    raw_bytes = path.read_bytes()
    digest = sha256_bytes(raw_bytes)
    doc = json.loads(raw_bytes.decode("utf-8-sig"))
    if not isinstance(doc, dict) or doc.get("schema_version") != ENTITY_SCHEMA_VERSION:
        raise BindingError(
            f"Unsupported entity registry schema_version {doc.get('schema_version')!r} in {path}",
            conflict_field="schema_version",
        )
    return doc, digest, path


def resolve_program_binding(
    registry: dict[str, Any] | str | Path,
    program_key: str,
    *,
    manifest: dict[str, Any] | str | Path | None = None,
    expected_clip_sha256: str | None = None,
    expected_event_id: str | None = None,
    expected_segment_id: str | None = None,
    registry_path_hint: str = "<in-memory>",
    registry_sha256_hint: str = "",
    entry_point: str = "resolve_program_binding",
) -> ResolvedBinding:
    """Resolve and strictly validate body, independent gear, and separate appearance for `program_key`."""
    if isinstance(registry, (str, Path)):
        reg_doc, reg_sha, reg_path = load_registry_file(registry)
        reg_path_str = reg_path.as_posix()
    elif isinstance(registry, dict):
        reg_doc = registry
        reg_path_str = registry_path_hint
        reg_sha = registry_sha256_hint or sha256_bytes(canonical_json_bytes(reg_doc))
    else:
        raise MissingProfileError(
            f"[{entry_point}] Authoritative entity registry is required",
            program_key=program_key,
            conflict_field="registry",
            entry_point=entry_point,
        )

    pbs = reg_doc.get("program_bindings") or {}
    if program_key not in pbs:
        raise MissingProfileError(
            f"[{entry_point}] Unknown program_key {program_key!r} in registry",
            program_key=program_key,
            conflict_field="program_key",
            entry_point=entry_point,
        )
    pb = pbs[program_key]
    if pb.get("program_key") != program_key:
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] Registry key {program_key!r} != ProgramBinding.program_key {pb.get('program_key')!r}",
            program_key=program_key,
            conflict_field="program_key",
            entry_point=entry_point,
        )

    if manifest is not None:
        if isinstance(manifest, (str, Path)):
            mpath = Path(manifest).resolve()
            if not mpath.is_file():
                raise MissingProfileError(
                    f"[{entry_point}] Manifest file does not exist: {mpath}",
                    program_key=program_key,
                    conflict_field="manifest_path",
                    entry_point=entry_point,
                )
            manifest_doc = json.loads(mpath.read_text(encoding="utf-8-sig"))
        else:
            manifest_doc = manifest
        entries = [p for p in (manifest_doc.get("programs") or []) if p.get("key") == program_key]
        if len(entries) != 1:
            raise ProgramIdentityMismatchError(
                f"[{entry_point}] Program {program_key!r} not uniquely present in manifest (found {len(entries)})",
                program_key=program_key,
                conflict_field="manifest.programs",
                entry_point=entry_point,
            )
        mentry = entries[0]
        if mentry.get("relative_results") != pb.get("relative_results"):
            raise ProgramIdentityMismatchError(
                f"[{entry_point}] Manifest relative_results mismatch for {program_key!r}",
                program_key=program_key,
                conflict_field="relative_results",
                entry_point=entry_point,
            )
        if str(mentry.get("delivery_clip_sha256", "")).lower() != str(pb.get("delivery_clip_sha256", "")).lower():
            raise ProgramIdentityMismatchError(
                f"[{entry_point}] Manifest delivery_clip_sha256 mismatch for {program_key!r}",
                program_key=program_key,
                conflict_field="delivery_clip_sha256",
                entry_point=entry_point,
            )

    clip_sha = str(pb["delivery_clip_sha256"]).lower()
    if expected_clip_sha256 is not None and clip_sha != str(expected_clip_sha256).lower():
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] Clip SHA-256 mismatch for {program_key!r}: "
            f"bound={clip_sha[:12]}... vs actual={str(expected_clip_sha256).lower()[:12]}...",
            program_key=program_key,
            conflict_field="delivery_clip_sha256",
            entry_point=entry_point,
        )
    if expected_event_id is not None and pb.get("event_id") != expected_event_id:
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] event_id mismatch for {program_key!r}: "
            f"bound={pb.get('event_id')!r} vs project={expected_event_id!r}",
            program_key=program_key,
            conflict_field="event_id",
            entry_point=entry_point,
        )
    if expected_segment_id is not None and pb.get("segment_id") != expected_segment_id:
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] segment_id mismatch for {program_key!r}: "
            f"bound={pb.get('segment_id')!r} vs project={expected_segment_id!r}",
            program_key=program_key,
            conflict_field="segment_id",
            entry_point=entry_point,
        )

    athletes = reg_doc.get("athletes") or {}
    athlete_id = str(pb["athlete_id"])
    if athlete_id not in athletes:
        raise MissingProfileError(
            f"[{entry_point}] Athlete {athlete_id!r} missing from registry",
            program_key=program_key,
            conflict_field="athlete_id",
            entry_point=entry_point,
        )

    body_revs = reg_doc.get("body_revisions") or {}
    active_for_athlete = [
        r for r in body_revs.values()
        if r.get("athlete_id") == athlete_id and r.get("status") == "active"
    ]
    if not active_for_athlete:
        raise MissingProfileError(
            f"[{entry_point}] No active BodyRevision for athlete {athlete_id!r}",
            program_key=program_key,
            conflict_field="body_revisions.status",
            entry_point=entry_point,
        )
    _check_active_overlaps(
        active_for_athlete,
        athlete_id=athlete_id,
        program_key=program_key,
        entry_point=entry_point,
    )
    pdate = _parse_iso_date(pb.get("program_date"), field_name="program_date", program_key=program_key)
    matching_active = [
        r for r in active_for_athlete
        if _window_applies(r, event_id=pb.get("event_id"), program_date=pdate, program_key=program_key)
    ]
    if len(matching_active) == 0:
        raise MissingProfileError(
            f"[{entry_point}] No active BodyRevision covers athlete={athlete_id!r}, event={pb.get('event_id')!r}",
            program_key=program_key,
            conflict_field="effective_window",
            entry_point=entry_point,
        )
    if len(matching_active) > 1:
        raise OverlappingRevisionError(
            f"[{entry_point}] Multiple active BodyRevisions cover athlete={athlete_id!r}",
            program_key=program_key,
            conflict_field="effective_window",
            entry_point=entry_point,
        )

    body_rev_id = str(pb["body_revision_id"])
    if body_rev_id not in body_revs:
        raise MissingProfileError(
            f"[{entry_point}] Bound body_revision_id {body_rev_id!r} missing from registry",
            program_key=program_key,
            conflict_field="body_revision_id",
            entry_point=entry_point,
        )
    if body_rev_id != matching_active[0].get("body_revision_id"):
        raise OverlappingRevisionError(
            f"[{entry_point}] Program {program_key!r} body_revision_id={body_rev_id!r} "
            f"disagrees with unique active revision {matching_active[0].get('body_revision_id')!r}",
            program_key=program_key,
            conflict_field="body_revision_id",
            entry_point=entry_point,
        )
    body_rev = body_revs[body_rev_id]
    ref_chain = (pb.get("reference_chain") or {}).get("neutral_torso_chain") or {}
    ref_segs = None
    if ref_chain:
        ref_segs = _extract_chain_reference_segments({"neutral_torso_chain": ref_chain})
    body_hash = _validate_body_dict(
        body_rev,
        expected_athlete_id=athlete_id,
        expected_hash=str(pb["body_geometry_hash"]),
        program_key=program_key,
        entry_point=entry_point,
        reference_segments=ref_segs,
    )

    gear_revs = reg_doc.get("gear_revisions") or {}
    gear_rev_id = str(pb["gear_revision_id"])
    if gear_rev_id not in gear_revs:
        raise MissingGearError(
            f"[{entry_point}] Bound gear_revision_id {gear_rev_id!r} missing from registry; fallback forbidden",
            program_key=program_key,
            conflict_field="gear_revision_id",
            entry_point=entry_point,
        )
    gear_rev = gear_revs[gear_rev_id]
    gear_hash = _validate_gear_dict(
        gear_rev,
        expected_athlete_id=athlete_id,
        expected_hash=str(pb["gear_geometry_hash"]),
        program_key=program_key,
        entry_point=entry_point,
    )

    appearances = reg_doc.get("appearances") or {}
    appearance_id = str(pb["appearance_id"])
    if appearance_id not in appearances:
        raise MissingProfileError(
            f"[{entry_point}] Bound appearance_id {appearance_id!r} missing from registry",
            program_key=program_key,
            conflict_field="appearance_id",
            entry_point=entry_point,
        )
    app_rec = appearances[appearance_id]
    if app_rec.get("program_key") != program_key or app_rec.get("athlete_id") != athlete_id:
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] Appearance {appearance_id!r} identity mismatch for {program_key!r}",
            program_key=program_key,
            conflict_field="appearance_id",
            entry_point=entry_point,
        )
    app_hash = compute_appearance_hash(app_rec)
    if app_hash != app_rec.get("appearance_hash") or app_hash != pb.get("appearance_hash"):
        raise HashMismatchError(
            f"[{entry_point}] Appearance hash mismatch for {appearance_id!r}",
            program_key=program_key,
            conflict_field="appearance_hash",
            entry_point=entry_point,
        )

    digest = compute_binding_digest(
        program_key=program_key,
        event_id=str(pb["event_id"]),
        segment_id=str(pb["segment_id"]),
        relative_results=str(pb["relative_results"]),
        delivery_clip_sha256=clip_sha,
        athlete_id=athlete_id,
        body_revision_id=body_rev_id,
        body_geometry_hash=body_hash,
        gear_revision_id=gear_rev_id,
        gear_geometry_hash=gear_hash,
        appearance_id=appearance_id,
        appearance_hash=app_hash,
    )
    if digest != pb.get("binding_digest"):
        raise StaleBindingError(
            f"[{entry_point}] ProgramBinding binding_digest mismatch for {program_key!r}",
            program_key=program_key,
            conflict_field="binding_digest",
            entry_point=entry_point,
        )

    segs_m = {k: float(body_rev["segments_m"][k]) for k in SEGMENT_NAMES}
    gear_m = {k: float(gear_rev["gear_m"][k]) for k in REQUIRED_GEAR_FIELDS}
    bare_ankle = float(body_rev["bare_ankle_m"])
    ear_to_vertex = float(body_rev["ear_to_vertex_m"])
    net_height = float(body_rev["model_net_height_m"])
    boot_lift = float(gear_m["ankle_up"] - bare_ankle)
    skating_height = float(net_height + boot_lift)
    if "derived_boot_lift_m" in pb and abs(float(pb["derived_boot_lift_m"]) - boot_lift) > 1e-6:
        raise HashMismatchError(
            f"[{entry_point}] derived_boot_lift_m mismatch for {program_key!r}",
            program_key=program_key,
            conflict_field="derived_boot_lift_m",
            entry_point=entry_point,
        )
    if "derived_skating_height_m" in pb and abs(float(pb["derived_skating_height_m"]) - skating_height) > 1e-6:
        raise HashMismatchError(
            f"[{entry_point}] derived_skating_height_m mismatch for {program_key!r}",
            program_key=program_key,
            conflict_field="derived_skating_height_m",
            entry_point=entry_point,
        )

    return ResolvedBinding(
        program_key=program_key,
        event_id=str(pb["event_id"]),
        segment_id=str(pb["segment_id"]),
        relative_results=str(pb["relative_results"]),
        delivery_clip_sha256=clip_sha,
        hz=float(pb["hz"]),
        athlete_id=athlete_id,
        athlete_record=dict(athletes[athlete_id]),
        body_revision_id=body_rev_id,
        body_geometry_hash=body_hash,
        body_scale=float(body_rev["scale"]),
        segments_m=segs_m,
        bare_ankle_m=bare_ankle,
        ear_to_vertex_m=ear_to_vertex,
        model_net_height_m=net_height,
        segment_endpoints=dict(body_rev["segment_endpoints"]),
        neutral_torso_chain=dict(body_rev.get("neutral_torso_chain") or {}),
        gear_revision_id=gear_rev_id,
        gear_geometry_hash=gear_hash,
        gear_scale=float(gear_rev["gear_scale"]),
        gear_m=gear_m,
        rocker_5pt_local_m={k: [float(v[0]), float(v[1])] for k, v in gear_rev["rocker_5pt_local_m"].items()},
        boot_sections_m=[[float(x) for x in row] for row in gear_rev["boot_sections_m"]],
        mounting_coords_m=dict(gear_rev.get("mounting_coords_m") or {}),
        appearance_id=appearance_id,
        appearance_hash=app_hash,
        appearance_record=dict(app_rec),
        binding_digest=digest,
        derived_boot_lift_m=boot_lift,
        derived_skating_height_m=skating_height,
        registry_path=reg_path_str,
        registry_sha256=reg_sha,
    )


def validate_all_programs_in_registry(
    registry_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
) -> dict[str, ResolvedBinding]:
    reg_doc, reg_sha, reg_file = load_registry_file(registry_path)
    manifest_doc = None
    if manifest_path is not None:
        manifest_doc = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
        m_keys = [p["key"] for p in (manifest_doc.get("programs") or [])]
        if len(m_keys) != len(set(m_keys)):
            raise BindingError("Duplicate program keys in manifest", conflict_field="manifest.programs")
        if set(m_keys) != set((reg_doc.get("program_bindings") or {}).keys()):
            raise BindingError(
                "Registry program_bindings keys do not match manifest program keys",
                conflict_field="program_bindings",
            )
    resolved: dict[str, ResolvedBinding] = {}
    for pk in sorted((reg_doc.get("program_bindings") or {}).keys()):
        resolved[pk] = resolve_program_binding(
            reg_doc,
            pk,
            manifest=manifest_doc,
            registry_path_hint=reg_file.as_posix(),
            registry_sha256_hint=reg_sha,
            entry_point="validate_all_programs_in_registry",
        )
    return resolved


def _detect_known_athlete_in_registry(
    root: Path,
    project_rec: dict[str, Any],
    reg_doc: dict[str, Any],
    *,
    clip_sha: str | None,
) -> str | None:
    """Return matching `athlete_id` if project metadata or clip identifies an athlete already in `reg_doc`."""
    meta: dict[str, Any] = {}
    if (root / "meta.json").is_file():
        meta = json.loads((root / "meta.json").read_text(encoding="utf-8-sig"))
    athletes = reg_doc.get("athletes") or {}
    if clip_sha:
        for pb in (reg_doc.get("program_bindings") or {}).values():
            if str(pb.get("delivery_clip_sha256", "")).lower() == clip_sha.lower():
                return str(pb.get("athlete_id") or "<known_clip>")
    cand_aid = str(project_rec.get("athlete_id") or meta.get("athlete_id") or "").strip()
    if cand_aid and cand_aid in athletes:
        return cand_aid
    cand_isu = str(project_rec.get("isu_id") or meta.get("isu_id") or "").strip().lower()
    if cand_isu:
        for aid, arec in athletes.items():
            if str(arec.get("isu_id") or "").strip().lower() == cand_isu:
                return str(aid)
    skater_text = " ".join(
        str(x)
        for x in (
            project_rec.get("skater_name"),
            project_rec.get("skater"),
            meta.get("skater_name"),
            meta.get("skater"),
        )
        if x
    ).strip().lower()
    if skater_text:
        for aid, arec in athletes.items():
            for nm_field in ("display_name", "name_en", "athlete_id"):
                nm = str(arec.get(nm_field) or "").strip().lower()
                if nm and nm in skater_text:
                    return str(aid)
    return None


def load_project_binding(
    folder: str | Path = ".",
    *,
    require: bool = False,
    expected_clip_sha256: str | None = None,
    entry_point: str = "load_project_binding",
) -> ResolvedBinding | None:
    """Resolve authoritative entity binding configured on `folder/ice-project.json`."""
    root = Path(folder).resolve()
    proj_file = root / "ice-project.json"
    cfg: dict[str, Any] | None = None
    project_rec: dict[str, Any] = {}
    if proj_file.is_file():
        project_rec = json.loads(proj_file.read_text(encoding="utf-8-sig"))
        if isinstance(project_rec.get("entity_binding"), dict):
            cfg = project_rec["entity_binding"]

    require_eff = bool(require or project_rec.get("require_entity_binding"))
    env_reg = os.environ.get("ICE_ENTITY_REGISTRY", "").strip()
    env_pk = os.environ.get("ICE_PROGRAM_KEY", "").strip()
    if cfg is None and env_reg and env_pk:
        cfg = {
            "registry": env_reg,
            "program_key": env_pk,
            "manifest": os.environ.get("ICE_SOURCE_MANIFEST", "").strip() or None,
        }

    clip_sha = expected_clip_sha256
    if clip_sha is None:
        if (root / "input.mp4").is_file():
            clip_sha = sha256_file(root / "input.mp4")
        elif project_rec.get("source_sha256"):
            clip_sha = str(project_rec["source_sha256"])

    # Never allow a known athlete in a configured registry to fall back to unbound `ice/body.py` re-estimation!
    fallback_reg_raw = (
        (cfg.get("registry") if isinstance(cfg, dict) else None)
        or project_rec.get("entity_registry")
        or env_reg
        or None
    )
    if (cfg is None or not cfg.get("program_key")) and fallback_reg_raw:
        f_reg_path = Path(str(fallback_reg_raw))
        if not f_reg_path.is_absolute():
            f_reg_path = (root / f_reg_path).resolve()
        reg_doc_check, _, _ = load_registry_file(f_reg_path)
        known_aid = _detect_known_athlete_in_registry(root, project_rec, reg_doc_check, clip_sha=clip_sha)
        if known_aid is not None:
            raise MissingProfileError(
                f"[{entry_point}] Known athlete {known_aid!r} in registry cannot run unbound or fall back "
                f"to per-clip body estimation; configure explicit program_key binding",
                conflict_field="entity_binding.program_key",
                entry_point=entry_point,
                details={"athlete_id": known_aid, "registry": f_reg_path.as_posix()},
            )

    if cfg is None:
        if require_eff:
            raise MissingProfileError(
                f"[{entry_point}] Missing explicit entity_binding configuration in {proj_file}",
                conflict_field="ice-project.json:entity_binding",
                entry_point=entry_point,
            )
        return None

    reg_raw = cfg.get("registry") or project_rec.get("entity_registry") or env_reg
    pk_raw = cfg.get("program_key")
    if not reg_raw or not pk_raw:
        raise MissingProfileError(
            f"[{entry_point}] entity_binding requires explicit 'registry' and 'program_key'",
            program_key=str(pk_raw) if pk_raw else None,
            conflict_field="entity_binding",
            entry_point=entry_point,
        )
    reg_path = Path(reg_raw)
    if not reg_path.is_absolute():
        reg_path = (root / reg_path).resolve()

    manifest_raw = cfg.get("manifest")
    manifest_path: Path | None = None
    if manifest_raw:
        mp = Path(manifest_raw)
        manifest_path = mp if mp.is_absolute() else (root / mp).resolve()

    meta_file = root / "meta.json"
    exp_event = None
    exp_seg = None
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
        exp_event = meta.get("event_id")
        exp_seg = meta.get("segment_id")

    return resolve_program_binding(
        reg_path,
        str(pk_raw),
        manifest=manifest_path,
        expected_clip_sha256=clip_sha,
        expected_event_id=exp_event,
        expected_segment_id=exp_seg,
        entry_point=entry_point,
    )


def verify_cached_binding_signature(
    cached: dict[str, Any] | None,
    binding: ResolvedBinding,
    *,
    artifact_label: str,
    entry_point: str = "verify_cached_binding_signature",
) -> None:
    """Reject missing, wrong-program, wrong-clip, wrong-gear, wrong-body, or stale cached artifacts."""
    if not isinstance(cached, dict):
        raise ArtifactIntegrityError(
            f"[{entry_point}] {artifact_label} lacks entity_binding metadata",
            program_key=binding.program_key,
            conflict_field=f"{artifact_label}:entity_binding",
            entry_point=entry_point,
        )
    expected = binding.cache_signature()
    for key in (
        "program_key",
        "event_id",
        "segment_id",
        "relative_results",
        "delivery_clip_sha256",
        "athlete_id",
        "body_revision_id",
        "body_geometry_hash",
        "gear_revision_id",
        "gear_geometry_hash",
        "appearance_id",
        "appearance_hash",
        "binding_digest",
    ):
        got = cached.get(key)
        want = expected[key]
        if str(got or "").lower() != str(want).lower() if "sha256" in key or "hash" in key or "digest" in key else got != want:
            err_cls = ProgramIdentityMismatchError if key in ("program_key", "relative_results", "delivery_clip_sha256") else StaleBindingError
            raise err_cls(
                f"[{entry_point}] {artifact_label} {key} mismatch: cached={got!r} vs active={want!r}",
                program_key=binding.program_key,
                conflict_field=f"{artifact_label}:{key}",
                entry_point=entry_point,
                details={"artifact": artifact_label, "field": key, "cached": got, "expected": want},
            )


def stamp_npz_provenance(
    binding: ResolvedBinding | None,
    *,
    camera_digest: str | None = None,
    step_name: str = "",
) -> dict[str, Any]:
    """Build compact provenance fields to embed directly inside intermediate `.npz` archives."""
    meta: dict[str, Any] = {
        "spec": STAGE_PROVENANCE_SPEC,
        "step_name": step_name,
        "camera_digest": camera_digest or "",
    }
    if binding is not None:
        meta["entity_binding"] = binding.cache_signature()
    return {"ice_provenance_json": np.array(json.dumps(meta, sort_keys=True, ensure_ascii=False))}


def verify_npz_provenance(
    npz_path: str | Path,
    *,
    binding: ResolvedBinding | None = None,
    expected_file_sha256: str | None = None,
    expected_camera_digest: str | None = None,
    entry_point: str = "verify_npz_provenance",
) -> dict[str, Any]:
    """Verify on-disk `.npz` existence, file SHA-256, active entity binding, and camera digest."""
    path = Path(npz_path)
    pk = binding.program_key if binding is not None else None
    if not path.is_file():
        raise ArtifactIntegrityError(
            f"[{entry_point}] Missing required artifact {path.as_posix()}",
            program_key=pk,
            conflict_field=f"missing:{path.name}",
            entry_point=entry_point,
        )
    actual_sha = sha256_file(path)
    if expected_file_sha256 is not None and actual_sha.lower() != expected_file_sha256.lower():
        raise ArtifactIntegrityError(
            f"[{entry_point}] File SHA-256 mismatch on {path.name}: "
            f"logged={expected_file_sha256[:12]}... vs disk={actual_sha[:12]}...",
            program_key=pk,
            conflict_field=f"file_sha256:{path.name}",
            entry_point=entry_point,
            details={"logged_sha256": expected_file_sha256, "disk_sha256": actual_sha},
        )
    prov: dict[str, Any] = {}
    with np.load(path, allow_pickle=False) as archive:
        if "ice_provenance_json" in archive:
            prov = json.loads(str(archive["ice_provenance_json"].item()))
        elif binding is not None:
            raise ArtifactIntegrityError(
                f"[{entry_point}] Artifact {path.name} lacks embedded ice_provenance_json",
                program_key=pk,
                conflict_field=f"{path.name}:ice_provenance_json",
                entry_point=entry_point,
            )
        if binding is not None:
            verify_cached_binding_signature(
                prov.get("entity_binding"),
                binding,
                artifact_label=path.name,
                entry_point=entry_point,
            )
            if "segment_names" in archive and "segment_m" in archive:
                seg_map = dict(
                    zip(
                        [str(x) for x in archive["segment_names"].tolist()],
                        [float(x) for x in archive["segment_m"].tolist()],
                    )
                )
                for k, want_v in binding.segments_m.items():
                    if k not in seg_map or abs(seg_map[k] - want_v) > 1e-7:
                        raise ArtifactIntegrityError(
                            f"[{entry_point}] {path.name} segment {k!r} disagrees with active BodyRevision",
                            program_key=pk,
                            conflict_field=f"{path.name}:segment_m.{k}",
                            entry_point=entry_point,
                        )
            if "gear_names" in archive and "gear_m" in archive:
                gear_map = dict(
                    zip(
                        [str(x) for x in archive["gear_names"].tolist()],
                        [float(x) for x in archive["gear_m"].tolist()],
                    )
                )
                for k, want_v in binding.gear_m.items():
                    if k not in gear_map or abs(gear_map[k] - want_v) > 1e-7:
                        raise ArtifactIntegrityError(
                            f"[{entry_point}] {path.name} gear {k!r} disagrees with active GearRevision",
                            program_key=pk,
                            conflict_field=f"{path.name}:gear_m.{k}",
                            entry_point=entry_point,
                        )
        if expected_camera_digest:
            got_cam = str(prov.get("camera_digest") or "")
            if got_cam != expected_camera_digest:
                raise ArtifactIntegrityError(
                    f"[{entry_point}] {path.name} camera_digest mismatch: "
                    f"artifact={got_cam[:12]}... vs active={expected_camera_digest[:12]}...",
                    program_key=pk,
                    conflict_field=f"{path.name}:camera_digest",
                    entry_point=entry_point,
                )
    return {"path": path.as_posix(), "sha256": actual_sha, "provenance": prov}


RESULT_BINDING_REF_SCHEMA = "rinkscience.result_binding_ref/1.0"


def build_result_binding_reference(
    binding: ResolvedBinding,
    results_dir: str | Path,
) -> dict[str, Any]:
    """Emit a self-contained cryptographic result-binding reference for newly exported `results/`."""
    res_dir = Path(results_dir).resolve()
    pose_sha = sha256_file(res_dir / "pose.npz")
    schema_sha = sha256_file(res_dir / "schema.json")
    summary_sha = sha256_file(res_dir / "summary.json")
    events_sha = sha256_file(res_dir / "events.json") if (res_dir / "events.json").is_file() else ""
    return {
        "schema": RESULT_BINDING_REF_SCHEMA,
        "program_key": binding.program_key,
        "event_id": binding.event_id,
        "segment_id": binding.segment_id,
        "relative_results": binding.relative_results,
        "delivery_clip_sha256": binding.delivery_clip_sha256,
        "hz": binding.hz,
        "athlete_id": binding.athlete_id,
        "body_revision_id": binding.body_revision_id,
        "body_geometry_hash": binding.body_geometry_hash,
        "gear_revision_id": binding.gear_revision_id,
        "gear_geometry_hash": binding.gear_geometry_hash,
        "gear_scale": binding.gear_scale,
        "gear_m": dict(binding.gear_m),
        "rocker_5pt_local_m": {k: list(v) for k, v in binding.rocker_5pt_local_m.items()},
        "boot_sections_m": [list(row) for row in binding.boot_sections_m],
        "mounting_coords_m": dict(binding.mounting_coords_m),
        "appearance_id": binding.appearance_id,
        "appearance_hash": binding.appearance_hash,
        "appearance_record": dict(binding.appearance_record),
        "binding_digest": binding.binding_digest,
        "derived_boot_lift_m": binding.derived_boot_lift_m,
        "derived_skating_height_m": binding.derived_skating_height_m,
        "pose_sha256": pose_sha,
        "schema_sha256": schema_sha,
        "summary_sha256": summary_sha,
        "events_sha256": events_sha,
        "results_dir": res_dir.as_posix(),
    }


def bind_program_to_existing_athlete(
    registry: dict[str, Any] | str | Path,
    *,
    program_key: str,
    athlete_id: str,
    event_id: str,
    segment_id: str,
    relative_results: str,
    delivery_clip_sha256: str,
    hz: float,
    gear_revision_id: str,
    gear_scale: float | None = None,
    gear_m: dict[str, float] | None = None,
    rocker_5pt_local_m: dict[str, list[float]] | None = None,
    boot_sections_m: list[list[float]] | None = None,
    appearance_id: str,
    appearance_fields: dict[str, Any],
    program_date: str | None = None,
    pose_sha256: str | None = None,
    slug: str | None = None,
    entry_point: str = "bind_program_to_existing_athlete",
) -> tuple[dict[str, Any], ResolvedBinding]:
    """Bind a new program for an existing athlete by reusing their unique active BodyRevision in the applicable period.

    Never copies, modifies, or re-estimates BodyRevision, and never guesses cross-period growth when date is unknown.
    """
    from copy import deepcopy

    if isinstance(registry, (str, Path)):
        reg_doc, _, _ = load_registry_file(registry)
    else:
        reg_doc = registry
    doc = deepcopy(reg_doc)
    pbs = doc.setdefault("program_bindings", {})
    if program_key in pbs:
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] program_key {program_key!r} already exists in registry",
            program_key=program_key,
            conflict_field="program_key",
            entry_point=entry_point,
        )
    athletes = doc.get("athletes") or {}
    if athlete_id not in athletes:
        raise MissingProfileError(
            f"[{entry_point}] Athlete {athlete_id!r} missing from registry",
            program_key=program_key,
            conflict_field="athlete_id",
            entry_point=entry_point,
        )

    body_revs = doc.get("body_revisions") or {}
    active_for_athlete = [
        r for r in body_revs.values()
        if r.get("athlete_id") == athlete_id and r.get("status") == "active"
    ]
    if not active_for_athlete:
        raise MissingProfileError(
            f"[{entry_point}] No active BodyRevision for athlete {athlete_id!r}",
            program_key=program_key,
            conflict_field="body_revisions.status",
            entry_point=entry_point,
        )
    _check_active_overlaps(active_for_athlete, athlete_id=athlete_id, program_key=program_key, entry_point=entry_point)
    pdate = _parse_iso_date(program_date, field_name="program_date", program_key=program_key)
    matching_active = [
        r for r in active_for_athlete
        if _window_applies(r, event_id=event_id, program_date=pdate, program_key=program_key)
    ]
    if len(matching_active) == 0:
        raise MissingProfileError(
            f"[{entry_point}] No active BodyRevision covers athlete={athlete_id!r}, event={event_id!r}, date={program_date!r}",
            program_key=program_key,
            conflict_field="effective_window",
            entry_point=entry_point,
        )
    if len(matching_active) > 1:
        raise OverlappingRevisionError(
            f"[{entry_point}] Multiple active BodyRevisions cover athlete={athlete_id!r}",
            program_key=program_key,
            conflict_field="effective_window",
            entry_point=entry_point,
        )
    body_rev = matching_active[0]
    body_rev_id = str(body_rev["body_revision_id"])
    body_hash = str(body_rev["body_geometry_hash"])

    gears = doc.setdefault("gear_revisions", {})
    if gear_revision_id in gears:
        gear_rev = gears[gear_revision_id]
        gear_hash = _validate_gear_dict(
            gear_rev,
            expected_athlete_id=athlete_id,
            expected_hash=str(gear_rev.get("gear_geometry_hash", "")),
            program_key=program_key,
            entry_point=entry_point,
        )
    else:
        gear_hash = compute_gear_geometry_hash(
            units="m",
            gear_scale=gear_scale,
            gear_m=gear_m,
            rocker_5pt_local_m=rocker_5pt_local_m,
            boot_sections_m=boot_sections_m,
        )
        assert gear_m is not None and rocker_5pt_local_m is not None and boot_sections_m is not None and gear_scale is not None
        ab = float(gear_m["ankle_back"])
        au = float(gear_m["ankle_up"])
        gear_rev = {
            "gear_revision_id": gear_revision_id,
            "athlete_id": athlete_id,
            "status": "active",
            "units": "m",
            "gear_scale": float(gear_scale),
            "gear_m": {k: float(gear_m[k]) for k in REQUIRED_GEAR_FIELDS},
            "rocker_5pt_local_m": {k: [float(rocker_5pt_local_m[k][0]), float(rocker_5pt_local_m[k][1])] for k in ROCKER_POINT_NAMES},
            "boot_sections_m": [[float(x) for x in row] for row in boot_sections_m],
            "mounting_coords_m": {
                "ankle_in_rail_frame_FLu": [-ab, 0.0, au],
                "rail_mid_from_ankle_FLu": [ab, 0.0, -au],
            },
            "gear_geometry_hash": gear_hash,
        }
        gears[gear_revision_id] = gear_rev

    apps = doc.setdefault("appearances", {})
    app_rec = dict(appearance_fields)
    app_rec.update(
        {
            "appearance_id": appearance_id,
            "program_key": program_key,
            "athlete_id": athlete_id,
            "affects_body_geometry": False,
            "affects_gear_geometry": False,
        }
    )
    app_hash = compute_appearance_hash(app_rec)
    app_rec["appearance_hash"] = app_hash
    apps[appearance_id] = app_rec

    clip_sha = str(delivery_clip_sha256).lower()
    boot_lift = float(gear_rev["gear_m"]["ankle_up"]) - float(body_rev["bare_ankle_m"])
    skating_height = float(body_rev["model_net_height_m"]) + boot_lift
    digest = compute_binding_digest(
        program_key=program_key,
        event_id=event_id,
        segment_id=segment_id,
        relative_results=relative_results,
        delivery_clip_sha256=clip_sha,
        athlete_id=athlete_id,
        body_revision_id=body_rev_id,
        body_geometry_hash=body_hash,
        gear_revision_id=gear_revision_id,
        gear_geometry_hash=gear_hash,
        appearance_id=appearance_id,
        appearance_hash=app_hash,
    )
    pb_entry: dict[str, Any] = {
        "program_key": program_key,
        "event_id": event_id,
        "segment_id": segment_id,
        "slug": slug or Path(relative_results).parent.name,
        "relative_results": relative_results,
        "delivery_clip_sha256": clip_sha,
        "hz": float(hz),
        "athlete_id": athlete_id,
        "body_revision_id": body_rev_id,
        "body_geometry_hash": body_hash,
        "gear_revision_id": gear_revision_id,
        "gear_geometry_hash": gear_hash,
        "appearance_id": appearance_id,
        "appearance_hash": app_hash,
        "binding_digest": digest,
        "derived_boot_lift_m": boot_lift,
        "derived_skating_height_m": skating_height,
        "program_date": program_date,
        "is_body_build_source": False,
    }
    if pose_sha256 is not None:
        pb_entry["pose_sha256"] = str(pose_sha256).lower()
    pbs[program_key] = pb_entry

    resolved = resolve_program_binding(doc, program_key, entry_point=entry_point)
    return doc, resolved


def update_program_result_reference(
    profile_or_registry: dict[str, Any] | str | Path,
    program_key: str,
    results_dir: str | Path,
    *,
    entry_point: str = "update_program_result_reference",
) -> dict[str, Any]:
    """Return a copy of `profile_or_registry` with `program_bindings[program_key].pose_sha256` updated to verified `results_dir`.

    Never modifies `athletes` or `body_revisions`, never alters source files on disk, and strictly verifies
    clip SHA-256 and embedded `entity_binding` provenance before updating the result reference.
    """
    from copy import deepcopy

    if isinstance(profile_or_registry, (str, Path)):
        raw_doc = json.loads(Path(profile_or_registry).read_text(encoding="utf-8-sig"))
    else:
        raw_doc = profile_or_registry
    doc = deepcopy(raw_doc)
    pbs = doc.get("program_bindings") or {}
    if program_key not in pbs:
        raise MissingProfileError(
            f"[{entry_point}] Unknown program_key {program_key!r}",
            program_key=program_key,
            conflict_field="program_key",
            entry_point=entry_point,
        )
    pb = pbs[program_key]
    res_dir = Path(results_dir).resolve()
    pose_path = res_dir / "pose.npz"
    schema_path = res_dir / "schema.json"
    summary_path = res_dir / "summary.json"
    for req_p in (pose_path, schema_path, summary_path):
        if not req_p.is_file():
            raise ArtifactIntegrityError(
                f"[{entry_point}] Missing exported artifact {req_p}",
                program_key=program_key,
                conflict_field=req_p.name,
                entry_point=entry_point,
            )
    schema_doc = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    summary_doc = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    src_sha = str(schema_doc.get("source_sha256") or (summary_doc.get("source") or {}).get("sha256") or "").lower()
    if src_sha != str(pb.get("delivery_clip_sha256", "")).lower():
        raise ProgramIdentityMismatchError(
            f"[{entry_point}] Clip SHA-256 mismatch when updating result reference for {program_key!r}",
            program_key=program_key,
            conflict_field="delivery_clip_sha256",
            entry_point=entry_point,
        )
    eb = schema_doc.get("entity_binding") or summary_doc.get("entity_binding")
    if isinstance(eb, dict):
        if eb.get("program_key") and eb.get("program_key") != program_key:
            raise ProgramIdentityMismatchError(
                f"[{entry_point}] Exported program_key {eb.get('program_key')!r} != {program_key!r}",
                program_key=program_key,
                conflict_field="entity_binding.program_key",
                entry_point=entry_point,
            )
        if (eb.get("athlete_id") or eb.get("id")) != pb.get("athlete_id"):
            raise WrongAthleteError(
                f"[{entry_point}] Exported athlete_id {(eb.get('athlete_id') or eb.get('id'))!r} != {pb.get('athlete_id')!r}",
                program_key=program_key,
                conflict_field="entity_binding.athlete_id",
                entry_point=entry_point,
            )
        for hkey in ("body_revision_id", "body_geometry_hash", "gear_revision_id", "gear_geometry_hash", "binding_digest"):
            if eb.get(hkey) and pb.get(hkey) and eb.get(hkey) != pb.get(hkey):
                raise StaleBindingError(
                    f"[{entry_point}] Exported {hkey} {eb.get(hkey)!r} != registry {pb.get(hkey)!r}",
                    program_key=program_key,
                    conflict_field=f"entity_binding.{hkey}",
                    entry_point=entry_point,
                )
    pb["pose_sha256"] = sha256_file(pose_path).lower()
    pb["delivery_results"] = res_dir.as_posix()
    return doc
