#!/usr/bin/env python3
"""Generate an independent outer-head mask from the T1 in a ScanIP SIP archive.

Runs in ordinary Python, not in the Simpleware scripting console. The SIP writer
preserves the existing archive members and appends one 8-bit mask and its header
metadata. Tested on the supplied projects (SIP format 2.26); native
Simpleware 2024.06 opening remains a separate compatibility check.
"""
from __future__ import annotations

import argparse
import hashlib
import copy
import ctypes
import errno
import math
import os
import re
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy import ndimage as ndi
from mri_boundary_refinement import refine_boundary
from deep_recess_repair import propose_repair
from surface_branches import prune_weak_surface_branches
from quality_control import audit_coverage

VERSION = "0.10.0-dev"
HEADER_NAME = "sipHeaderFile.sip"
CONNECTIVITY = ndi.generate_binary_structure(3, 1)
_SLICE_COUNT_TARGET_VOXELS = 4_000_000


@dataclass(frozen=True)
class Settings:
    background: str = "auto"
    mask_name: str = "Uniform_auto"
    threshold: float | None = None
    threshold_scale: float = 0.5
    closing_mm: float = 2.0
    smooth_sigma_mm: float = 0.0
    boundary_recovery_mm: float = 0.0
    background_index: int | None = None
    boundary_fit_mm: float = 0.0
    boundary_fit_fraction: float = 0.4
    surface_sigma_mm: float = 0.0
    trim_thin_extensions: bool = True
    ear_detail: bool = False
    clean_surface_spurs: bool = False
    protect_initial_foreground: bool = True
    seal_small_gaps: bool = True
    boundary_polish: bool = False
    mask_policy: str = "mri-boundary"
    weak_branch_cleanup: bool = True
    no_smoothing: bool = True

    @classmethod
    def legacy_smoothed(cls, **overrides):
        """Explicit historical profile; never used by the no-smoothing launchers."""
        values = dict(no_smoothing=False, smooth_sigma_mm=0.65,
                      surface_sigma_mm=0.65, boundary_fit_mm=3.0,
                      ear_detail=True, clean_surface_spurs=True, boundary_polish=True,
                      weak_branch_cleanup=False)
        values.update(overrides)
        return cls(**values)

    def __post_init__(self):
        if not isinstance(self.no_smoothing, bool):
            raise ValueError("no_smoothing must be a boolean")
        if self.no_smoothing and (self.smooth_sigma_mm != 0 or self.surface_sigma_mm != 0
                                  or self.boundary_fit_mm != 0 or self.ear_detail
                                  or self.clean_surface_spurs or self.boundary_polish):
            raise ValueError("The no-smoothing policy requires zero mask/surface sigma and disables Gaussian-dependent boundary, ear and spur refinements")
        if self.mask_policy not in ("mri-boundary", "filled-envelope"):
            raise ValueError("mask_policy must be mri-boundary or filled-envelope")
        if not isinstance(self.trim_thin_extensions, bool):
            raise ValueError("trim_thin_extensions must be a boolean")
        if not isinstance(self.ear_detail, bool):
            raise ValueError("ear_detail must be a boolean")
        if not isinstance(self.clean_surface_spurs, bool):
            raise ValueError("clean_surface_spurs must be a boolean")
        if not isinstance(self.protect_initial_foreground, bool):
            raise ValueError("protect_initial_foreground must be a boolean")
        if not isinstance(self.seal_small_gaps, bool):
            raise ValueError("seal_small_gaps must be a boolean")
        if not isinstance(self.boundary_polish, bool):
            raise ValueError("boundary_polish must be a boolean")
        if not isinstance(self.weak_branch_cleanup, bool):
            raise ValueError("weak_branch_cleanup must be a boolean")
        limits = {"threshold_scale": (0, 1, False), "closing_mm": (0, 10, True),
                  "smooth_sigma_mm": (0, 3, True), "boundary_recovery_mm": (0, 3, True),
                  "boundary_fit_mm": (0, 5, True), "boundary_fit_fraction": (0, 1, False),
                  "surface_sigma_mm": (0, 2, True)}
        for name, (lower, upper, inclusive) in limits.items():
            value = getattr(self, name)
            try:
                valid = (not isinstance(value, (bool, np.bool_)) and math.isfinite(value)
                         and (value >= lower if inclusive else value > lower)
                         and (value < upper if name == "boundary_fit_fraction" else value <= upper))
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise ValueError(f"Invalid {name}: {value!r}; use a finite value "
                                 f"between {lower} and {upper}")
        if self.threshold is not None:
            try:
                valid_threshold = not isinstance(self.threshold, (bool, np.bool_)) and math.isfinite(self.threshold)
            except (TypeError, ValueError):
                valid_threshold = False
            if not valid_threshold:
                raise ValueError("Threshold must be finite")
        if not isinstance(self.background, str) or not self.background.strip():
            raise ValueError("Background name must be nonempty")
        if (self.background_index is not None
                and (isinstance(self.background_index, bool) or not isinstance(self.background_index, int)
                     or self.background_index < 1)):
            raise ValueError("Background index must be a positive integer")
        for label, value in (("Mask", self.mask_name),):
            if (not isinstance(value, str) or not value.strip()
                    or any(char in value for char in ("\r\n\x00[]" if label == "Mask" else "\r\n\x00"))):
                raise ValueError(f"{label} name must be nonempty and contain no line breaks or brackets")


def validate_grid(image: np.ndarray, spacing: tuple[float, ...]) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or any(n < 3 for n in image.shape):
        raise ValueError("Image must be a 3D array with at least three voxels on every axis")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise ValueError("Image must contain real numeric intensities")
    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinity")
    if len(spacing) != 3 or not all(np.isfinite(v) and v > 0 for v in spacing):
        raise ValueError("Voxel spacing must contain three finite, positive values in ZYX order")


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def header_entry(line: str) -> tuple[str, str] | None:
    """Read a header field without depending on spacing around its delimiter."""
    key, separator, value = line.partition(":=")
    return (key.strip(), value.strip()) if separator else None


def parse_header(text: str) -> dict[str, str]:
    result = {}
    for line in text.splitlines():
        entry = header_entry(line)
        if entry is not None:
            key, value = entry
            if key in result:
                raise ValueError(f"Repeated SIP header key: {key}")
            result[key] = value
    return result


def select_background(header: dict[str, str], requested: str = "auto",
                      requested_index: int | None = None) -> tuple[int, dict]:
    """Resolve common T1 names and unambiguous single-image projects.

    Multiple plausible images require explicit selection. Image-name selection
    does not establish MRI contrast or anatomical suitability on its own.
    """
    available = [{"index": index, "name": header[f"background name [{index}]"]}
                 for index in range(1, int(header["number of backgrounds"]) + 1)]
    listing = "; ".join(f"{item['index']}: {item['name']!r}" for item in available) or "none"

    def fail(reason):
        raise ValueError(reason + f". Available image backgrounds: {listing}. "
                         "Select the T1 image with --background NAME or --background-index NUMBER")

    def result(item, method):
        return item["index"], {"method": method, "selected_name": item["name"],
                               "selected_index": item["index"], "available_backgrounds": available}

    if requested_index is not None:
        matches = [item for item in available if item["index"] == requested_index]
        if len(matches) != 1:
            fail(f"Image background index {requested_index} does not exist")
        return result(matches[0], "explicit_index")
    if requested.strip().casefold() != "auto":
        matches = [item for item in available if item["name"].strip().casefold() == requested.strip().casefold()]
        if len(matches) != 1:
            fail(f"Need exactly one image background named {requested!r}")
        return result(matches[0], "explicit_name")
    if not available:
        fail("The project contains no MRI image backgrounds")

    exclusions = {"mask", "masks", "label", "labels", "seg", "segmentation", "segmented",
                  "aseg", "posterior", "posteriors", "probability", "probabilities",
                  "flair", "t2", "t2w", "t2weighted", "dwi", "adc"}
    t1_words = {"t1", "t1w", "t1wi", "t1weighted"}
    sequence_words = {"mprage", "bravo"}
    candidates, exact = [], []
    for item in available:
        words = set(re.findall(r"[a-z0-9]+", item["name"].casefold()))
        if words & exclusions:
            continue
        compact = re.sub(r"[^a-z0-9]", "", item["name"].casefold())
        if compact in t1_words:
            exact.append(item)
        if compact in t1_words or words & (t1_words | sequence_words):
            candidates.append(item)
    if len(exact) == 1 and len(candidates) == 1:
        return result(exact[0], "automatic_canonical_t1_name")
    if len(exact) > 1:
        fail("More than one image background has the same canonical T1 name")
    if len(candidates) == 1:
        return result(candidates[0], "automatic_t1_name_variant")
    if len(candidates) > 1:
        fail("More than one image background appears to be a T1 image")
    if len(available) == 1:
        words = set(re.findall(r"[a-z0-9]+", available[0]["name"].casefold()))
        if not words & exclusions:
            return result(available[0], "automatic_single_image")
        fail("The only image background appears to be another contrast or a label image")
    fail("Cannot identify a unique T1 image from the image background names")


class SipProject:
    def __init__(self, path: Path, background_name: str = "auto", background_index: int | None = None,
                 *, load_image: bool = True):
        self.path = Path(path).resolve()
        self.source_sha256 = sha256_file(self.path)
        with ZipFile(self.path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("SIP archive contains repeated member names")
            self.header_bytes = archive.read(HEADER_NAME)
            self.header_bom = b"\xef\xbb\xbf" if self.header_bytes.startswith(b"\xef\xbb\xbf") else b""
            self.header_text = self.header_bytes.decode("utf-8-sig")
            self.header = parse_header(self.header_text)
            h = self.header
            if int(h["sip major version"]) != 2 or not 0 <= int(h["sip minor version"]) <= 26:
                raise ValueError("Writer supports SIP format 2 with minor version <= 26 only")
            if int(h["number of masks"]) < 0 or int(h["number of backgrounds"]) < 0:
                raise ValueError("SIP image and mask counts must be nonnegative")
            self.shape = (int(h["number of slices"]), int(h["matrix size [2]"]),
                          int(h["matrix size [1]"]))
            if any(value < 3 for value in self.shape):
                raise ValueError("T1 volume must have at least three voxels along each axis")
            self.spacing = (float(h["centre-centre slice separation (pixels)"]),
                            float(h["scaling factor (mm/pixel) [2]"]),
                            float(h["scaling factor (mm/pixel) [1]"]))
            if not all(np.isfinite(v) and v > 0 for v in self.spacing):
                raise ValueError("Voxel spacing must be finite and positive")
            self.background_index, self.background_selection = select_background(h, background_name, background_index)
            self.background_member = h[f"background filename [{self.background_index}]"]
            pixel_type = h[f"background pixel type [{self.background_index}]"].upper()
            types = {"FLOAT": "f4", "DOUBLE": "f8", "UCHAR": "u1", "USHORT": "u2",
                     "UNSIGNED_CHAR": "u1", "UNSIGNED_SHORT": "u2", "SHORT": "i2"}
            if pixel_type not in types:
                raise ValueError(f"Unsupported T1 pixel type {pixel_type!r}")
            order = h.get("imagedata byte order", "LITTLEENDIAN").upper()
            if order not in ("LITTLEENDIAN", "BIGENDIAN"):
                raise ValueError(f"Unsupported image byte order {order!r}")
            dtype = np.dtype(("<" if order == "LITTLEENDIAN" else ">") + types[pixel_type])
            expected_bytes = math.prod(self.shape) * dtype.itemsize
            if archive.getinfo(self.background_member).file_size != expected_bytes:
                raise ValueError("T1 byte count does not match SIP dimensions and pixel type")
            self.image = None
            self.background_sha256 = None
            if load_image:
                raw = archive.read(self.background_member)
                self.background_sha256 = hashlib.sha256(raw).hexdigest()
                # Preserve DOUBLE data: downcasting can erase small contrasts
                # on a high offset. Integer types here are exact in float32.
                native = np.float64 if dtype.itemsize == 8 else np.float32
                self.image = np.frombuffer(raw, dtype=dtype).reshape(self.shape).astype(native)
            if load_image and not np.isfinite(self.image).all():
                raise ValueError("T1 contains NaN or infinity; correct input before segmentation")
            if load_image and self.background_selection["method"] == "automatic_single_image":
                sample = self.image.ravel()[::max(1, self.image.size // 262144)]
                if np.unique(sample).size <= 32:
                    name = self.background_selection["selected_name"]
                    raise ValueError(f"The only image background {name!r} has few distinct intensity values "
                                     "and may be a label image. Confirm that it is the T1 MRI, then "
                                     f"select it explicitly with --background {name!r}")
            # Geometry copied to the new mask must describe the same sampling grid.
            self.transform = np.array([
                [float(h[f"background transform to absolute origin matrix {row}{col}[{self.background_index}]"])
                 for col in range(4)] for row in range(4)])
            if not np.isfinite(self.transform).all():
                raise ValueError("Background transform must contain finite values")
            if not np.allclose(self.transform[3], (0, 0, 0, 1)):
                raise ValueError("Unsupported background transform")
            if not np.allclose(self.transform[:3, :3].T @ self.transform[:3, :3], np.eye(3), atol=1e-5):
                raise ValueError("Scaled or sheared background transforms are not supported")
            if int(h.get("number of bytes per pixel", "1")) != 1:
                raise ValueError("Only 8-bit SIP masks are supported by this writer")
            if h.get("hasMPRSettings", "0") != "0":
                raise ValueError("SIP with MPR settings needs export to a supported grid first")
        if sha256_file(self.path) != self.source_sha256:
            raise ValueError("Source SIP changed while loading")

    def masks(self) -> list[tuple[int, str, str]]:
        h = self.header
        return [(index, h[f"mask name [{index}]"], h[f"mask filename [{index}]"])
                for index in range(1, int(h["number of masks"]) + 1)]

    def read_mask_values(self, name: str) -> np.ndarray | None:
        matches = [(index, filename) for index, mask_name, filename in self.masks()
                   if mask_name.casefold() == name.casefold()]
        if not matches:
            return None
        if len(matches) != 1:
            raise ValueError(f"Ambiguous mask name {name!r}")
        index, filename = matches[0]
        h = self.header
        transform = np.array([[float(h.get(f"mask transform to absolute origin matrix {r}{c}[{index}]",
                                          str(int(r == c)))) for c in range(4)] for r in range(4)])
        if not np.allclose(transform, self.transform):
            raise ValueError(f"Mask {name!r} has a different transform from T1")
        with ZipFile(self.path) as archive:
            try:
                raw = archive.read(filename)
            except KeyError as error:
                raise ValueError(f"Mask {name!r} references a missing archive member") from error
        if len(raw) != math.prod(self.shape):
            raise ValueError(f"Mask {name!r} is not an 8-bit mask on the T1 grid")
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.shape)

    def read_mask(self, name: str) -> np.ndarray | None:
        values = self.read_mask_values(name)
        return None if values is None else values >= 128


def automatic_threshold(image: np.ndarray, scale: float) -> tuple[float, dict]:
    """First split of three-class Otsu, relaxed toward air to retain dark scalp.

    The scale is a pilot setting, not a generally validated MRI threshold. The
    existing uniform mask is never consulted by this function or generate_mask.
    """
    # Winsorize isolated negative spikes as well as bright outliers. A single
    # extreme voxel must not move the whole-volume histogram toward air.
    lower = float(np.percentile(image, 0.05))
    upper = float(np.percentile(image, 99.95))
    if upper <= lower:
        raise ValueError("T1 has insufficient intensity variation")
    hist, edges = np.histogram(np.clip(image, lower, upper), bins=256,
                               range=(lower, float(np.nextafter(upper, np.inf))))
    probability = hist.astype(np.float64) / hist.sum()
    weight = np.cumsum(probability)
    moment = np.cumsum(probability * np.arange(256))
    best_score, first, second = -np.inf, None, None
    for index in range(254):
        if weight[index] <= 0:
            continue
        other = np.arange(index + 1, 255)
        middle_weight = weight[other] - weight[index]
        high_weight = 1 - weight[other]
        score = moment[index] ** 2 / weight[index]
        score = score + np.divide((moment[other] - moment[index]) ** 2, middle_weight,
                                 out=np.full(other.size, -np.inf), where=middle_weight > 1e-12)
        score = score + np.divide((moment[-1] - moment[other]) ** 2, high_weight,
                                 out=np.full(other.size, -np.inf), where=high_weight > 1e-12)
        winner = int(np.argmax(score))
        if score[winner] > best_score:
            best_score, first, second = float(score[winner]), index, int(other[winner])
    method = "three_class_otsu_lower_split_relaxed"
    if first is None or not np.isfinite(best_score):
        # Flat synthetic images and some preprocessed scans have only two classes.
        valid = (weight[:-1] > 1e-12) & (1 - weight[:-1] > 1e-12)
        score = np.full(255, -np.inf)
        score[valid] = moment[:-1][valid] ** 2 / weight[:-1][valid] + (
            (moment[-1] - moment[:-1][valid]) ** 2 / (1 - weight[:-1][valid]))
        if not np.isfinite(score).any():
            raise ValueError("Cannot find two nonempty intensity classes")
        first = int(np.argmax(score))
        second = None
        method = "two_class_otsu_relaxed"
    otsu_split = float(edges[first + 1])
    threshold = lower + scale * (otsu_split - lower)
    return threshold, {"method": method,
                       "histogram_lower": lower, "histogram_upper": upper,
                       "histogram_percentiles": [0.05, 99.95],
                       "low_outlier_voxels": int(np.count_nonzero(image < lower)),
                       "high_outlier_voxels": int(np.count_nonzero(image > upper)),
                       "otsu_first_split": otsu_split,
                       "otsu_second_split": float(edges[second + 1]) if second is not None else None,
                       "threshold_scale": scale}


def largest_component(mask: np.ndarray) -> tuple[np.ndarray, list[int]]:
    labels, count = ndi.label(mask, structure=CONNECTIVITY)
    if count == 0:
        raise ValueError("Segmentation produced an empty mask")
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes)), sorted((int(n) for n in sizes[1:]), reverse=True)


def preserve_supported_connections(allowed: np.ndarray, proposed: np.ndarray,
                                   protected: np.ndarray) -> tuple[np.ndarray, dict]:
    """Cancel only cut regions that disconnect retained, supported tissue.

    A single protected voxel must not cancel unrelated ear or spur cleanup.
    Restore complete connected cut regions touching a detached protected
    component, then relabel. Restored voxels always belonged to the allowed
    pre-cut mask; this cannot invent a new bridge outside that mask. Callers
    still reject the edit if any protected tissue remains disconnected.
    """
    if (allowed.dtype != np.bool_ or proposed.dtype != np.bool_ or protected.dtype != np.bool_
            or allowed.shape != proposed.shape or allowed.shape != protected.shape
            or np.any(proposed & ~allowed) or np.any(protected & ~allowed)):
        raise ValueError("Connection protection requires boolean masks on the same allowed grid")
    result = proposed.copy()
    cut_labels, cut_count = ndi.label(allowed & ~result, structure=CONNECTIVITY)
    restored = np.zeros(cut_count + 1, dtype=bool)
    info = {"cancelled_cut_regions": 0, "restored_voxels": 0, "passes": 0}
    for iteration in range(min(cut_count + 1, 9)):
        labels, count = ndi.label(result, structure=CONNECTIVITY)
        if not count:
            return result, info
        sizes = np.bincount(labels.ravel()); sizes[0] = 0
        main = labels == int(np.argmax(sizes))
        lost = protected & ~main
        if not lost.any():
            info.update({"cancelled_cut_regions": int(restored.sum()),
                         "restored_voxels": int(np.count_nonzero(main & ~proposed)),
                         "passes": iteration})
            return main, info
        ids = np.unique(labels[lost]); ids = ids[ids != 0]
        fragments = np.isin(labels, ids) if len(ids) else np.zeros_like(result)
        # Protected voxels removed directly are protected too, even though
        # ordinary callers nominate only retained, non-cut tissue here.
        adjacent = ndi.binary_dilation(fragments, structure=CONNECTIVITY) | lost
        regions = np.unique(cut_labels[adjacent]); regions = regions[regions != 0]
        if not len(regions) or np.all(restored[regions]):
            return main, info
        restored[regions] = True
        result |= restored[cut_labels]
    return largest_component(result)[0], info


def fill_in_three_planes(mask: np.ndarray, passes: int = 3) -> np.ndarray:
    """Fill slice holes with independent 4-connected labels, then 3D cavities.

    A center-plane structure labels all slices of a plane in one C call while
    preventing links between adjacent slices. This is equivalent to applying
    binary_fill_holes to each slice; axis and pass order remain unchanged.
    """
    output = mask.copy()
    for _ in range(passes):
        before = int(np.count_nonzero(output))
        for axis in range(3):
            structure = np.zeros((3, 3, 3), dtype=bool)
            selection = [slice(None)] * 3
            selection[axis] = 1
            structure[tuple(selection)] = ndi.generate_binary_structure(2, 1)
            labels, count = ndi.label(~output, structure=structure)
            outside = np.zeros(count + 1, dtype=bool)
            outside[0] = True
            for edge_axis in range(3):
                if edge_axis == axis:
                    continue
                for edge in (0, -1):
                    face = [slice(None)] * 3
                    face[edge_axis] = edge
                    outside[labels[tuple(face)]] = True
            output |= ~outside[labels]
            del labels, outside
        output = ndi.binary_fill_holes(output)
        if int(np.count_nonzero(output)) == before:
            break
    return output


def physical_ball(radius_mm: float, spacing: tuple[float, ...]) -> np.ndarray:
    if (not np.isfinite(radius_mm) or radius_mm < 0 or len(spacing) != 3
            or not all(np.isfinite(v) and v > 0 for v in spacing)):
        raise ValueError("Physical radius and voxel spacing must be finite and nonnegative/positive")
    with np.errstate(over="ignore", divide="ignore"):
        extent_float = np.ceil(radius_mm / np.array(spacing))
    if not np.isfinite(extent_float).all() or np.any(extent_float > 1_000_000):
        raise ValueError("Closing kernel is too large for this voxel spacing; reduce --closing-mm")
    extent = extent_float.astype(int)
    if math.prod(2 * int(value) + 1 for value in extent) > 8_000_000:
        raise ValueError("Closing kernel is too large for this voxel spacing; reduce --closing-mm")
    grids = np.ogrid[tuple(slice(-value, value + 1) for value in extent)]
    distance = sum((grid * step) ** 2 for grid, step in zip(grids, spacing))
    return distance <= radius_mm ** 2 + 1e-8


def mask_bounds(mask: np.ndarray, spacing: tuple[float, ...], padding_mm: float) -> tuple[slice, ...]:
    bounds = []
    for axis in range(3):
        indices = np.flatnonzero(np.any(mask, axis=tuple(i for i in range(3) if i != axis)))
        if not indices.size:
            raise ValueError("Cannot find bounds of an empty mask")
        pad = int(math.ceil(padding_mm / spacing[axis]))
        bounds.append(slice(max(0, int(indices[0]) - pad),
                            min(mask.shape[axis], int(indices[-1]) + pad + 1)))
    return tuple(bounds)


def recover_boundary(image: np.ndarray, core: np.ndarray, spacing: tuple[float, ...],
                     threshold: float, radius_mm: float) -> tuple[np.ndarray, dict]:
    """Recover nearby low-signal tissue using a measured local air-noise level.

    Direct recovery is limited in physical distance. Subsequent filling can also
    close cavities. No reference or previous segmentation enters this function.
    """
    info = {"enabled": radius_mm > 0, "direct_growth_limit_mm": radius_mm,
            "air_shell_mm": [2.0, 5.0], "air_percentile": 99.5,
            "direct_recovered_voxels": 0, "new_cavity_fill_voxels": 0,
            "total_added_voxels": 0, "flags": []}
    if radius_mm <= 0:
        return core, info
    distance = ndi.distance_transform_edt(~core, sampling=spacing).astype(np.float32)
    air_values = image[(distance > 2.0) & (distance <= 5.0)]
    if air_values.size < 100:
        info["flags"].append("insufficient_air_for_boundary_recovery")
        return core, info
    noise = float(np.percentile(air_values, 99.5))
    lower = float(np.percentile(image, 0.05))
    floor = lower + 0.25 * (threshold - lower)
    recovery_threshold = max(noise, floor)
    info.update({"air_sample_voxels": int(air_values.size),
                 "air_signal_99_5_percentile": noise,
                 "recovery_signal_threshold": recovery_threshold})
    if recovery_threshold >= threshold:
        info["flags"].append("air_not_separated_from_tissue_recovery_skipped")
        return core, info
    allowed = core | ((distance <= radius_mm + 1e-6) & (image >= recovery_threshold))
    grown = ndi.binary_propagation(core, structure=CONNECTIVITY, mask=allowed)
    direct_count = int(np.count_nonzero(grown & ~core))
    filled = fill_in_three_planes(grown)
    added = int(np.count_nonzero(filled & ~core))
    info.update({"direct_recovered_voxels": direct_count,
                 "new_cavity_fill_voxels": added - direct_count,
                 "proposed_added_fraction": added / int(np.count_nonzero(core))})
    # A recovery step should refine the boundary, not rebuild a large missing head.
    if info["proposed_added_fraction"] > 0.03:
        info["flags"].append("large_boundary_change_recovery_skipped")
        return core, info
    info["total_added_voxels"] = added
    if added:
        info["maximum_added_distance_mm"] = float(distance[filled & ~core].max())
    return filled, info


def interior_distance_with_cut_caps(mask: np.ndarray, spacing: tuple[float, ...],
                                    radius_mm: float) -> tuple[np.ndarray, list[str]]:
    """Ignore truncated scan caps when measuring inward skin-band depth.

    A broad object cross-section reaching the image edge (or at most 2 mm of
    empty border frames away) is extended only for the distance calculation.
    The actual output mask is never extended into those empty frames.
    """
    extended = mask.copy()
    protected = []
    for axis, names in enumerate((("z0", "zmax"), ("y0", "ymax"), ("x0", "xmax"))):
        counts = mask.sum(axis=tuple(i for i in range(3) if i != axis))
        occupied = np.flatnonzero(counts)
        if not occupied.size:
            continue
        lo, hi = int(occupied[0]), int(occupied[-1])
        margin = int(math.ceil(2.0 / spacing[axis]))
        minimum_area = max(100, .1 * float(counts.max()))
        if lo <= margin and counts[lo] >= minimum_area:
            protected.append(names[0])
            selection = [slice(None)] * 3
            selection[axis] = slice(0, lo)
            extended[tuple(selection)] = np.expand_dims(np.take(extended, lo, axis=axis), axis)
        if mask.shape[axis] - 1 - hi <= margin and counts[hi] >= minimum_area:
            protected.append(names[1])
            selection = [slice(None)] * 3
            selection[axis] = slice(hi + 1, None)
            extended[tuple(selection)] = np.expand_dims(np.take(extended, hi, axis=axis), axis)
    # Edge copies cannot contain a closer zero than the corresponding boundary
    # zero already inside the grid. Avoid a large, redundant padded EDT volume.
    # All-foreground grids have special SciPy EDT behavior; keep the old path.
    if not extended.all():
        return ndi.distance_transform_edt(extended, sampling=spacing), protected
    padding = tuple((int(math.ceil(radius_mm / step)) + 1,) * 2 for step in spacing)
    padded = np.pad(extended, padding, mode="edge")
    distance = ndi.distance_transform_edt(padded, sampling=spacing)
    crop = tuple(slice(start, -end) for start, end in padding)
    return distance[crop].copy(), protected


def slice_hole_counts(mask: np.ndarray) -> dict[str, int]:
    """Count exact 2D cavities with independent-plane, bounded-size slabs.

    The labeling structure never connects adjacent slices. A slab boundary
    therefore cannot open a cavity. Up to four million voxels are labeled
    together; when one plane alone exceeds that target, process one plane.
    This changes only QC counting, never the mask.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 3 or mask.dtype != np.bool_:
        raise ValueError("Slice cavity counting requires a boolean 3D mask")
    names = ("XY", "XZ", "YZ")
    if not mask.size or not mask.any() or mask.all():
        return dict.fromkeys(names, 0)
    structure = np.zeros((3, 3, 3), dtype=bool)
    structure[1] = ndi.generate_binary_structure(2, 1)
    result = {}
    for axis, name in enumerate(names):
        view = np.moveaxis(mask, axis, 0)
        plane_voxels = math.prod(view.shape[1:])
        width = max(1, _SLICE_COUNT_TARGET_VOXELS // plane_voxels)
        holes = 0
        for start in range(0, len(view), width):
            slab = view[start:start + width]
            labels, count = ndi.label(~slab, structure=structure)
            outside = np.zeros(count + 1, dtype=bool)
            outside[0] = True
            for edge_axis in (1, 2):
                for edge in (0, -1):
                    face = [slice(None)] * 3
                    face[edge_axis] = edge
                    outside[labels[tuple(face)]] = True
            holes += slab.size - int(np.count_nonzero(outside[labels]))
        result[name] = holes
    return result


def _small_slice_gap_candidates(mask: np.ndarray, spacing: tuple[float, ...],
                                envelope: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Nominate bounded holes independently in all three native planes.

    Center-plane connectivity labels all slices in one call without linking
    neighboring slices. All axes read the same mask, so their union is
    independent of axis order. No existing/reference mask is consulted.
    """
    additions = np.zeros_like(mask)
    counts = []
    for axis in range(3):
        plane_axes = [i for i in range(3) if i != axis]
        plane_spacing = tuple(spacing[i] for i in plane_axes)
        structure = np.zeros((3, 3, 3), dtype=bool)
        center = [slice(None)] * 3; center[axis] = 1
        structure[tuple(center)] = ndi.generate_binary_structure(2, 1)
        labels, count = ndi.label(~mask, structure=structure)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        eligible = (sizes > 0) & (sizes * math.prod(plane_spacing) <= 50.0 + 1e-6)
        eligible[0] = False
        # Air touching an in-plane image border is exterior, not a slice hole.
        for boundary_axis in plane_axes:
            for end in (0, -1):
                eligible[np.unique(np.take(labels, end, axis=boundary_axis))] = False
        accepted = np.zeros(count + 1, dtype=bool)
        if eligible.any():
            regions = ndi.find_objects(labels)
            for index in np.flatnonzero(eligible):
                region = regions[index - 1]
                span = [(region[i].stop - region[i].start) * spacing[i] for i in plane_axes]
                if np.linalg.norm(span) > 20.0 + 1e-6:
                    continue
                component = labels[region] == index
                if not np.all(envelope[region][component]):
                    continue
                patch = np.squeeze(component, axis=axis)
                distance = ndi.distance_transform_edt(np.pad(patch, 1), sampling=plane_spacing)
                if distance.max() <= 2.0 + 1e-6:
                    accepted[index] = True
            additions |= accepted[labels]
        counts.append(int(accepted.sum()))
    return additions, counts


def seal_small_slice_gaps(mask: np.ndarray, spacing: tuple[float, ...],
                          envelope: np.ndarray | None = None,
                          enabled: bool = True) -> tuple[np.ndarray, dict]:
    """Seal narrow slice holes left by surface refinement, preserving recesses.

    This is a bounded Uniform-mask topology rule, not a tissue classifier.
    Additions must be inside the pre-fit automatic envelope, no more than
    2 mm from the original foreground, at most 50 mm2 per
    slice hole and 20 mm across. A cut that seals a larger exterior cavity is
    cancelled. The total addition is limited to 0.1% of the input mask.
    """
    if (not isinstance(mask, np.ndarray) or mask.ndim != 3 or mask.dtype != np.bool_
            or any(n < 3 for n in mask.shape)):
        raise ValueError("Small-gap cleanup requires a 3D boolean mask")
    if len(spacing) != 3 or not all(np.isfinite(s) and s > 0 for s in spacing):
        raise ValueError("Small-gap cleanup needs three finite positive spacings")
    if envelope is None:
        envelope = np.ones_like(mask)
    if (not isinstance(envelope, np.ndarray) or envelope.shape != mask.shape
            or envelope.dtype != np.bool_):
        raise ValueError("Small-gap envelope must be boolean on the same grid")
    info = {"enabled": enabled, "maximum_hole_area_mm2": 50.0,
            "maximum_in_plane_center_distance_mm": 2.0, "maximum_hole_span_mm": 20.0,
            "maximum_added_fraction": .001, "filled_voxels": 0,
            "passes": [], "flags": []}
    if not enabled or not mask.any():
        return mask, info
    original_count = int(np.count_nonzero(mask))
    # Fix the permitted band before iterating, so successive plane fills
    # cannot creep farther away from the original mask.
    permitted = envelope & ndi.binary_dilation(mask, structure=physical_ball(2.0, spacing))
    output = mask.copy()
    for _ in range(12):
        additions, components = _small_slice_gap_candidates(output, spacing, permitted)
        if not additions.any():
            break
        proposed = output | additions
        cavities = ndi.binary_fill_holes(proposed) & ~proposed
        rejected_count = 0
        if cavities.any():
            # Do not close the entrance of a larger, legitimate air recess.
            # Cancel only added components bordering a newly enclosed cavity.
            labels, count = ndi.label(additions, structure=CONNECTIVITY)
            rejected = np.zeros(count + 1, dtype=bool)
            rejected[np.unique(labels[ndi.binary_dilation(cavities, structure=CONNECTIVITY)])] = True
            rejected[0] = False
            rejected_mask = rejected[labels]
            rejected_count = int(np.count_nonzero(rejected_mask))
            additions &= ~rejected_mask
            proposed = output | additions
            if np.any(ndi.binary_fill_holes(proposed) & ~proposed):
                raise ValueError("Small-gap cleanup cannot preserve the open exterior cavity")
        added = int(np.count_nonzero(additions))
        info["passes"].append({"candidate_components_by_axis": components,
                               "added_voxels": added,
                               "rejected_cavity_closure_voxels": rejected_count})
        if not added:
            break
        total_added = int(np.count_nonzero(proposed & ~mask))
        if total_added > .001 * original_count:
            info["proposed_added_voxels"] = total_added
            info["flags"].append("small_gap_large_change_skipped")
            return mask, info
        output = proposed
    else:
        info["flags"].append("small_gap_pass_limit_skipped")
        return mask, info
    info["filled_voxels"] = int(np.count_nonzero(output & ~mask))
    if info["filled_voxels"]:
        info["flags"].append("small_slice_gaps_filled_review_required")
    return output, info


def fit_outer_boundary(image: np.ndarray, mask: np.ndarray, spacing: tuple[float, ...],
                       signal_threshold: float, radius_mm: float,
                       fraction: float, keep_signal: float | None = None) -> tuple[np.ndarray, dict]:
    """Retract outside-connected low signal within a bounded surface band.

    Local bright-tissue signal estimates compensate for spatial intensity
    variation. Only outside-connected candidates are removed; dark enclosed
    skull and cavities remain part of the solid head volume. No reference mask
    enters this operation. This is a pilot rule, not an anatomical classifier.
    """
    info = {"enabled": radius_mm > 0, "maximum_inward_band_mm": radius_mm,
            "local_tissue_fraction": fraction, "removed_voxels": 0, "flags": []}
    if radius_mm <= 0:
        return mask, info
    outside_distance = ndi.distance_transform_edt(~mask, sampling=spacing)
    air_values = image[(outside_distance > 2) & (outside_distance <= 5)]
    del outside_distance
    if air_values.size < 100:
        info["flags"].append("insufficient_air_for_boundary_fit")
        return mask, info
    air = float(np.percentile(air_values, 99.5))
    info["air_signal_99_5_percentile"] = air
    if air >= signal_threshold:
        info["flags"].append("air_not_separated_from_tissue_boundary_fit_skipped")
        return mask, info
    bright = mask & (image >= signal_threshold)
    sigma = np.array([2.0 / step for step in spacing])
    weight = ndi.gaussian_filter(bright.astype(np.float32), sigma, mode="nearest")
    tissue = ndi.gaussian_filter(np.where(bright, image, 0), sigma, mode="nearest")
    tissue /= np.maximum(weight, 1e-6)
    tissue[weight < .01] = signal_threshold
    local_threshold = air + fraction * np.maximum(tissue - air, 0)
    if keep_signal is not None:
        local_threshold = np.minimum(local_threshold, keep_signal)
        info["foreground_signal_protected_at"] = float(keep_signal)
    smooth_image = ndi.gaussian_filter(image, np.array([.5 / step for step in spacing]), mode="nearest")
    inside_distance, protected_caps = interior_distance_with_cut_caps(mask, spacing, radius_mm)
    info["protected_truncated_faces"] = protected_caps
    band = inside_distance <= radius_mm + 1e-6
    # Smoothing alone must not erode a narrow but strongly supported feature
    # such as a rim of skin. Both the raw and smoothed image must be low-signal.
    candidates = band & (smooth_image < local_threshold) & (image < local_threshold)
    # Eligibility is now boolean. Release the float fields before flood fills,
    # relabeling and optional connection-distance volumes reach their peak.
    del bright, weight, tissue, local_threshold, smooth_image, band
    allowed = ~mask | candidates
    exterior = ndi.binary_propagation(~mask, structure=CONNECTIVITY, mask=allowed)
    fitted = mask & ~exterior
    smooth_mask = ndi.gaussian_filter(fitted.astype(np.float32),
                                      np.array([.65 / step for step in spacing]), mode="nearest") >= .5
    fitted &= smooth_mask | ~candidates
    # The final generation stage also fills enclosed holes in native slices.
    fitted = ndi.binary_fill_holes(fitted) & mask
    if not fitted.any():
        info["flags"].append("empty_boundary_fit_skipped")
        return mask, info
    disconnected_proposal = fitted
    fitted, _ = largest_component(fitted)
    protected_lost = mask & ~fitted & ~candidates
    if np.any(protected_lost):
        # A tiny, bright feature may have been disconnected when a low-signal
        # bridge was trimmed. Restore only a local patch of the original mask.
        # This cannot add voxels outside the pre-fit segmentation. If a small
        # physical patch cannot reconnect it, retain the previous mask instead.
        repair_distance = ndi.distance_transform_edt(~protected_lost, sampling=spacing)
        unpatched = fitted
        step = float(min(spacing))
        maximum_repair = 2 * radius_mm + float(max(spacing))
        steps = min(32, max(1, int(math.ceil(maximum_repair / step))))
        for repair_radius in np.linspace(min(step, maximum_repair), maximum_repair, steps):
            patch = mask & (repair_distance <= repair_radius + 1e-6)
            repaired, _ = largest_component(unpatched | patch)
            if not np.any(protected_lost & ~repaired):
                fitted = repaired
                info["connection_patch_voxels"] = int(np.count_nonzero(fitted & ~unpatched))
                info["connection_patch_radius_mm"] = float(repair_radius)
                info["flags"].append("local_tissue_connection_restored")
                break
    removed = mask & ~fitted
    removed_count = int(np.count_nonzero(removed))
    info["proposed_removed_fraction"] = removed_count / int(np.count_nonzero(mask))
    protected_lost = int(np.count_nonzero(removed & ~candidates))
    if protected_lost:
        # A remote retained feature must not cancel every unrelated surface
        # correction when a bounded local bridge patch cannot reconnect it.
        fitted, repair = preserve_supported_connections(
            mask, disconnected_proposal, mask & ~candidates)
        info["connection_protection"] = repair
        removed = mask & ~fitted
        removed_count = int(np.count_nonzero(removed))
        info["proposed_removed_fraction"] = removed_count / int(np.count_nonzero(mask))
        protected_lost = int(np.count_nonzero(removed & ~candidates))
    info["protected_tissue_voxels_at_risk"] = protected_lost
    if protected_lost:
        # Keeping the largest component must not silently discard a detached
        # bright ear or voxels deeper than the permitted refinement band.
        info["flags"].append("protected_tissue_disconnect_boundary_fit_skipped")
        return mask, info
    if info["proposed_removed_fraction"] > .10:
        info["flags"].append("large_boundary_removal_fit_skipped")
        return mask, info
    info["removed_voxels"] = removed_count
    info["added_voxels"] = int(np.count_nonzero(fitted & ~mask))
    info["maximum_removed_depth_mm"] = float(inside_distance[removed].max()) if removed_count else 0
    for name, current in (("before", mask), ("after", fitted)):
        surface = current & ~ndi.binary_erosion(current, structure=CONNECTIVITY)
        for axis in range(3):
            for edge in (0, -1):
                selection = [slice(None)] * 3
                selection[axis] = edge
                surface[tuple(selection)] = False
        info[f"{name}_outer_surface_voxels"] = int(np.count_nonzero(surface))
        info[f"{name}_air_like_surface_voxels"] = int(np.count_nonzero(surface & (image <= air)))
    return fitted, info


def refine_surface_folds(image: np.ndarray, original: np.ndarray, current: np.ndarray,
                         spacing: tuple[float, ...], signal_threshold: float,
                         enabled: bool = True, keep_signal: float | None = None) -> tuple[np.ndarray, dict]:
    """Recover thin supported rims and open exterior recesses around broad folds.

    Shape and MRI signal nominate regions without reference masks or native-axis
    anatomical assumptions. These are surface-fold candidates, not confirmed
    ears. Changes stay inside the pre-fit mask and an 8 mm surface band. Only
    exterior-connected low signal is cut; enclosed 3D cavities remain filled.
    """
    info = {"enabled": enabled, "bulk_radius_mm": 20.0, "surface_band_mm": 8.0,
            "region_padding_mm": 3.0, "minimum_feature_volume_mm3": 80.0,
            "feature_long_span_mm": [20.0, 80.0], "minimum_second_span_mm": 10.0,
            "minimum_second_first_variance_ratio": .12,
            "maximum_third_second_variance_ratio": .25,
            "maximum_thickness_variance_mm2": 6.25,
            "minimum_bright_feature_fraction": .35, "local_tissue_fraction": .2,
            "maximum_changed_fraction": .01, "added_voxels": 0, "removed_voxels": 0,
            "review_points_zyx": [], "regions": [], "flags": []}
    if not enabled:
        return current, info
    inside, caps = interior_distance_with_cut_caps(original, spacing, 20)
    info["protected_truncated_faces"] = caps
    bulk = inside >= 20
    if not bulk.any():
        info["flags"].append("ear_detail_insufficient_bulk_skipped")
        return current, info
    bulk, _ = largest_component(bulk)
    distance = ndi.distance_transform_edt(~bulk, sampling=spacing)
    protrusions = original & (distance > 20)
    del distance, bulk
    labels, count = ndi.label(protrusions, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    regions = ndi.find_objects(labels)
    spacing_array = np.asarray(spacing, dtype=np.float64)
    voxel_volume = float(np.prod(spacing_array))
    padding = np.ceil(3 / spacing_array).astype(int)
    region_mask = np.zeros_like(current)
    boxes = []
    for index, region in enumerate(regions, start=1):
        if region is None or sizes[index] * voxel_volume < 80:
            continue
        # Components reaching an image or processing cut face are uncertain.
        if any(part.start == 0 or part.stop == current.shape[a] for a, part in enumerate(region)):
            continue
        span = np.array([part.stop - part.start - 1 for part in region]) * spacing_array
        if not (20 <= max(span) <= 80 and np.sort(span)[-2] >= 10):
            continue
        selected = labels[region] == index
        points = np.argwhere(selected) * spacing_array
        points -= points.mean(axis=0)
        eigen = np.linalg.eigvalsh(points.T @ points / len(points))
        if (eigen[2] <= 0 or eigen[1] <= 0 or eigen[1] / eigen[2] < .12
                or eigen[0] > 6.25 or eigen[0] / eigen[1] > .25):
            continue
        bright_fraction = float(np.mean(image[region][selected] >= signal_threshold))
        if bright_fraction < .35:
            continue
        box = tuple(slice(int(max(0, part.start - padding[a])),
                          int(min(current.shape[a], part.stop + padding[a])))
                    for a, part in enumerate(region))
        region_mask[box] = True
        boxes.append(box)
        info["regions"].append({"bounds_zyx": [[p.start, p.stop - 1] for p in box],
                                "bright_fraction": bright_fraction,
                                "feature_volume_mm3": float(sizes[index] * voxel_volume)})
    del labels, protrusions
    region_mask &= original & (inside <= 8)
    del inside
    info["candidate_region_voxels"] = int(np.count_nonzero(region_mask))
    if not region_mask.any():
        return current, info
    outside_distance = ndi.distance_transform_edt(~original, sampling=spacing)
    air_values = image[(outside_distance > 2) & (outside_distance <= 5)]
    del outside_distance
    if air_values.size < 100:
        info["flags"].append("ear_detail_insufficient_air_skipped")
        return current, info
    air = float(np.percentile(air_values, 99.5))
    info["air_signal_99_5_percentile"] = air
    if air >= signal_threshold:
        info["flags"].append("ear_detail_air_not_separated_skipped")
        return current, info
    bright = original & (image >= signal_threshold)
    sigma = 2 / spacing_array
    weight = ndi.gaussian_filter(bright.astype(np.float32), sigma, mode="nearest")
    tissue = ndi.gaussian_filter(np.where(bright, image, 0), sigma, mode="nearest")
    tissue /= np.maximum(weight, 1e-6)
    tissue[weight < .01] = signal_threshold
    local_threshold = air + .2 * np.maximum(tissue - air, 0)
    if keep_signal is not None:
        local_threshold = np.minimum(local_threshold, keep_signal)
        info["foreground_signal_protected_at"] = float(keep_signal)
    smooth_image = ndi.gaussian_filter(image, .5 / spacing_array, mode="nearest")
    candidates = region_mask & (image < local_threshold) & (smooth_image < local_threshold)
    restored = current | region_mask
    exterior = ndi.binary_propagation(~restored, structure=CONNECTIVITY, mask=~restored | candidates)
    fitted = ndi.binary_fill_holes(restored & ~exterior)
    fitted, _ = largest_component(fitted)
    protected_lost = int(np.count_nonzero(current & ~fitted & ~candidates))
    info["protected_existing_voxels_at_risk"] = protected_lost
    if protected_lost:
        fitted, repair = preserve_supported_connections(
            ndi.binary_fill_holes(restored), ndi.binary_fill_holes(restored & ~exterior), current & ~candidates)
        info["connection_protection"] = repair
        protected_lost = int(np.count_nonzero(current & ~fitted & ~candidates))
        info["protected_existing_voxels_after_repair"] = protected_lost
    if protected_lost:
        info["flags"].append("ear_detail_protected_disconnect_skipped")
        return current, info
    added = int(np.count_nonzero(fitted & ~current))
    removed = int(np.count_nonzero(current & ~fitted))
    fraction = (added + removed) / int(np.count_nonzero(current))
    info["proposed_changed_fraction"] = fraction
    if fraction > .01:
        info["flags"].append("ear_detail_large_change_skipped")
        return current, info
    info.update({"added_voxels": added, "removed_voxels": removed,
                 "changed_voxels": added + removed})
    if added + removed:
        changed = fitted ^ current
        priorities = []
        for box in boxes:
            points = np.argwhere(changed[box])
            if len(points):
                center = points.mean(axis=0)
                point = points[np.argmin(np.sum(((points - center) * spacing_array) ** 2, axis=1))]
                point += np.array([part.start for part in box])
                priorities.append((len(points), point.tolist()))
        for _, point in sorted(priorities, key=lambda item: item[0], reverse=True):
            if all(np.linalg.norm((np.array(point) - other) * spacing_array) >= 10
                   for other in info["review_points_zyx"]):
                info["review_points_zyx"].append(point)
        info["flags"].append("ear_detail_changed_review_required")
    return fitted, info


def clean_surface_spurs(image: np.ndarray, mask: np.ndarray, spacing: tuple[float, ...],
                        signal_threshold: float, protected: np.ndarray | None = None,
                        enabled: bool = True) -> tuple[np.ndarray, dict]:
    """Prune weak narrow appendages and shallow spikes without a manual mask.

    The support test uses the MRI threshold, not literal black pixels: an MRI
    ghost can have appreciable signal. Automatic fold regions are protected.
    Wide sheets and strong thin structures are retained conservatively.
    """
    info = {"enabled": enabled, "bulk_radius_mm": 3.0, "strand_core_distance_mm": 4.0,
            "small_tip_core_distance_mm": 5.0, "minimum_region_volume_mm3": 8.0,
            "maximum_small_tip_volume_mm3": 100.0, "maximum_transverse_variance_mm2": 9.0,
            "maximum_strand_variance_ratio": .2, "maximum_strand_bright_fraction": .5,
            "maximum_small_tip_bright_fraction": .25, "surface_sigma_mm": .6,
            "surface_band_mm": 1.5, "cut_face_margin_mm": 2.0,
            "maximum_removed_fraction": .005, "removed_voxels": 0,
            "regions": [], "review_points_zyx": [], "flags": []}
    if not enabled:
        return mask, info
    if protected is None:
        protected = np.zeros_like(mask)
    elif protected.shape != mask.shape or protected.dtype != np.bool_:
        raise ValueError("Protected fold regions must be boolean on the mask grid")
    steps = np.asarray(spacing, dtype=np.float64)
    voxel_volume = float(np.prod(steps))
    inside, caps = interior_distance_with_cut_caps(mask, spacing, 3)
    info["protected_truncated_faces"] = caps
    core = inside >= 3
    if not core.any():
        info["flags"].append("surface_cleanup_insufficient_bulk_skipped")
        return mask, info
    core, _ = largest_component(core)
    distance = ndi.distance_transform_edt(~core, sampling=spacing)
    cut = np.zeros_like(mask)
    for cutoff, small_tip in ((4.0, False), (5.0, True)):
        labels, count = ndi.label(mask & (distance > cutoff), structure=CONNECTIVITY)
        sizes = np.bincount(labels.ravel())
        for index, region in enumerate(ndi.find_objects(labels), start=1):
            if region is None or sizes[index] * voxel_volume < 8:
                continue
            if any(part.start * steps[a] < 2 or (mask.shape[a] - part.stop) * steps[a] < 2
                   for a, part in enumerate(region)):
                continue
            selected = labels[region] == index
            bright_fraction = float(np.mean(image[region][selected] >= signal_threshold))
            if small_tip:
                eligible = sizes[index] * voxel_volume <= 100 and bright_fraction < .25
            else:
                if bright_fraction >= .5:
                    continue
                points = np.argwhere(selected) * steps
                points -= points.mean(axis=0)
                eigen = np.linalg.eigvalsh(points.T @ points / len(points))
                eligible = eigen[2] >= 9 and eigen[1] <= 9 and eigen[1] / eigen[2] < .2
            if eligible:
                cut[region] |= selected
                info["regions"].append({"bounds_zyx": [[p.start, p.stop - 1] for p in region],
                                        "kind": "weak_small_tip" if small_tip else "weak_strand",
                                        "bright_fraction": bright_fraction,
                                        "candidate_voxels": int(sizes[index])})
    del labels, distance, core
    cut &= ~protected
    provisional = mask & ~cut
    shape = ndi.gaussian_filter(provisional.astype(np.float32), .6 / steps, mode="nearest")
    smooth = ndi.gaussian_filter(image, .5 / steps, mode="nearest")
    candidates = (provisional & (shape < .5) & (image < signal_threshold)
                  & (smooth < signal_threshold) & (inside <= 1.5) & ~protected)
    for axis, step in enumerate(steps):
        width = int(math.ceil(2 / step))
        face = [slice(None)] * 3
        face[axis] = slice(0, width)
        candidates[tuple(face)] = False
        face[axis] = slice(mask.shape[axis] - width, None)
        candidates[tuple(face)] = False
    coordinates = np.argwhere(candidates)
    info["surface_candidates"] = len(coordinates)
    if len(coordinates) > 50_000:
        info["flags"].append("surface_cleanup_many_candidates_skipped")
        return mask, info
    extent = np.ceil(2 / steps).astype(int)
    polish = np.zeros_like(mask)
    sheets_kept = 0
    for point in coordinates:
        lower, upper = np.maximum(0, point - extent), np.minimum(mask.shape, point + extent + 1)
        region = tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))
        points = np.argwhere(provisional[region]) * steps
        points -= points.mean(axis=0)
        eigen = np.linalg.eigvalsh(points.T @ points / len(points))
        sheet = (eigen[1] > .5 and eigen[1] / max(eigen[2], 1e-8) > .25
                 and eigen[0] / eigen[1] < .15)
        if sheet:
            sheets_kept += 1
        else:
            polish[tuple(point)] = True
    cut |= polish
    info["thin_sheet_voxels_preserved"] = sheets_kept
    info["surface_spikes_proposed_voxels"] = int(np.count_nonzero(polish))
    proposed, _ = largest_component(ndi.binary_fill_holes(mask & ~cut))
    # Pruning one weak voxel can detach supported tissue. Reconnect only a
    # small local patch of the existing mask; do not silently drop that tissue.
    lost = mask & ~proposed & ~cut
    if lost.any():
        for radius in (1.0, 2.0):
            patch = mask & ndi.binary_dilation(lost, structure=physical_ball(radius, spacing))
            repaired, _ = largest_component(ndi.binary_fill_holes((mask & ~cut) | patch))
            if not np.any(mask & ~repaired & ~cut):
                info["connection_patch_voxels"] = int(np.count_nonzero(repaired & ~proposed))
                info["connection_patch_radius_mm"] = radius
                proposed = repaired
                break
    if np.any(mask & ~proposed & (~cut | protected)):
        proposed, repair = preserve_supported_connections(
            mask, ndi.binary_fill_holes(mask & ~cut), mask & (~cut | protected))
        info["connection_protection"] = repair
        if np.any(mask & ~proposed & (~cut | protected)):
            info["flags"].append("surface_cleanup_protected_disconnect_skipped")
            return mask, info
    removed = mask & ~proposed
    count = int(np.count_nonzero(removed))
    info["proposed_removed_fraction"] = count / int(np.count_nonzero(mask))
    if info["proposed_removed_fraction"] > .005:
        info["flags"].append("surface_cleanup_large_removal_skipped")
        return mask, info
    info["removed_voxels"] = count
    if count:
        labels, n = ndi.label(removed, structure=CONNECTIVITY)
        sizes = np.bincount(labels.ravel())
        regions = ndi.find_objects(labels)
        for index in sorted(range(1, n + 1), key=lambda i: sizes[i], reverse=True)[:8]:
            region = regions[index - 1]
            points = np.argwhere(labels[region] == index)
            center = points.mean(axis=0)
            point = points[np.argmin(np.sum(((points - center) * steps) ** 2, axis=1))]
            point += np.array([part.start for part in region])
            if all(np.linalg.norm((point - other) * steps) >= 5 for other in info["review_points_zyx"]):
                info["review_points_zyx"].append(point.tolist())
        info["flags"].append("surface_spurs_cleaned_review_required")
    return proposed, info


def trim_thin_extensions(mask: np.ndarray, spacing: tuple[float, ...],
                         enabled: bool = True, *, image: np.ndarray | None = None,
                         signal_threshold: float | None = None) -> tuple[np.ndarray, dict]:
    """Conservatively trim long, locally line-shaped attachments to the mask.

    A physical 3 mm erosion identifies the bulk object. Only voxels farther
    than 5 mm from it are considered. Local 10 mm boxes are evaluated by PCA
    in physical coordinates: a second/first principal-variance ratio below
    0.2 indicates a line rather than a broad thin sheet. Proposed connected
    cuts must span at least 3 mm to leave isolated short features alone.
    An MRI support check protects retained fragments from collateral loss.
    Mask-only callers protect every retained fragment. This is a shape rule,
    not a tissue classifier. No reference mask or image orientation is used.
    """
    info = {"enabled": enabled, "bulk_radius_mm": 3.0, "minimum_core_distance_mm": 5.0,
            "pca_neighborhood_halfwidth_mm": 5.0, "line_variance_ratio_cutoff": .2,
            "minimum_removal_span_mm": 3.0,
            "maximum_removal_fraction": .005, "removed_voxels": 0, "flags": []}
    if (image is None) != (signal_threshold is None):
        raise ValueError("Thin-extension MRI protection requires both image and signal threshold")
    if image is not None:
        validate_grid(image, spacing)
        if (image.shape != mask.shape or isinstance(signal_threshold, (bool, np.bool_))
                or not isinstance(signal_threshold, (int, float, np.integer, np.floating))
                or not math.isfinite(signal_threshold)):
            raise ValueError("Thin-extension MRI protection needs the same grid and a finite threshold")
    if not enabled:
        return mask, info
    ball = physical_ball(3, spacing)
    # A centered physical ball makes border_value=1 equivalent to the old
    # edge-replicated erosion, including truncated scan faces.
    core = ndi.binary_erosion(mask, structure=ball, border_value=1)
    if not core.any():
        info["flags"].append("thin_cleanup_insufficient_bulk_skipped")
        return mask, info
    core, _ = largest_component(core)
    distance = ndi.distance_transform_edt(~core, sampling=spacing)
    candidate_mask = mask & (distance > 5)
    coordinates = np.argwhere(candidate_mask)
    info["candidate_voxels"] = len(coordinates)
    if len(coordinates) > 50_000:
        info["flags"].append("thin_cleanup_many_candidates_skipped")
        return mask, info
    spacing_array = np.asarray(spacing, dtype=np.float64)
    extent = np.ceil(5 / spacing_array).astype(int)
    removal = np.zeros_like(mask)
    for point in coordinates:
        lower = np.maximum(0, point - extent)
        upper = np.minimum(mask.shape, point + extent + 1)
        patch = mask[tuple(slice(int(a), int(b)) for a, b in zip(lower, upper))]
        samples = np.argwhere(patch) * spacing_array
        if len(samples) < 8:
            continue
        samples -= samples.mean(axis=0)
        eigenvalues = np.linalg.eigvalsh(samples.T @ samples / len(samples))
        if eigenvalues[2] > 1 and eigenvalues[1] / eigenvalues[2] < .2:
            removal[tuple(point)] = True
    if not removal.any():
        return mask, info
    info["pca_line_voxels"] = int(np.count_nonzero(removal))
    # A connected thin region whose majority is line-shaped can include a
    # rounded end. Trim that far-from-bulk region together with the line.
    # Broad sheets remain unless at least half their local samples are lines.
    labels, count = ndi.label(candidate_mask, structure=CONNECTIVITY)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    line_counts = np.bincount(labels[removal], minlength=count + 1)
    line_regions = (line_counts > 0) & (2 * line_counts >= sizes)
    line_regions[0] = False
    info["line_dominated_regions"] = int(np.count_nonzero(line_regions))
    removal |= candidate_mask & line_regions[labels]
    # A locally line-shaped neighborhood can nominate only one or two surface
    # voxels. Require a physical span before cutting, rather than treating
    # those short features as long extensions. Use connected cuts, not the
    # whole candidate region, so nearby broad tissue cannot supply the span.
    cut_labels, cut_count = ndi.label(removal, structure=CONNECTIVITY)
    keep_cut = np.zeros(cut_count + 1, dtype=bool)
    for index, region in enumerate(ndi.find_objects(cut_labels), start=1):
        if region is not None:
            span = np.array([part.stop - part.start - 1 for part in region]) * spacing_array
            keep_cut[index] = np.linalg.norm(span) >= info["minimum_removal_span_mm"]
    filtered_removal = keep_cut[cut_labels]
    info["short_candidates_kept_voxels"] = int(np.count_nonzero(removal & ~filtered_removal))
    removal = filtered_removal
    if not removal.any():
        return mask, info
    disconnected_proposal = mask & ~removal
    proposed, _ = largest_component(disconnected_proposal)
    detached = disconnected_proposal & ~proposed
    info["noncandidate_detached_voxels"] = int(np.count_nonzero(detached))
    if detached.any():
        # A retained fragment may be dark tissue near the body or a bright
        # thin rim. Small, distant weak ghost fragments need not cancel a
        # legitimate strand cut. Distances and volumes are physical units.
        protected = detached.copy()
        if image is not None:
            support = mask & (distance <= 4.0) & (image >= signal_threshold)
            if support.any():
                support_distance = ndi.distance_transform_edt(~support, sampling=spacing)
                labels, count = ndi.label(detached, structure=CONNECTIVITY)
                sizes = np.bincount(labels.ravel(), minlength=count + 1)
                selected = np.zeros(count + 1, dtype=bool)
                for index, region in enumerate(ndi.find_objects(labels), start=1):
                    if region is None:
                        continue
                    component = labels[region] == index
                    near = float(support_distance[region][component].min())
                    bright = float(np.mean(image[region][component] >= signal_threshold))
                    selected[index] = near <= 5.0 + 1e-6 or (
                        sizes[index] * float(np.prod(spacing)) >= 8.0 - 1e-6
                        and (near <= 10.0 + 1e-6 or bright >= .5))
                protected = selected[labels]
                info["retained_fragment_support"] = {
                    "minimum_volume_mm3": 8.0, "near_body_distance_mm": 10.0,
                    "small_fragment_near_body_distance_mm": 5.0,
                    "minimum_bright_fraction": .5}
            # Without a confident body sample, preserve all retained tissue.
        info["protected_detached_voxels"] = int(np.count_nonzero(protected))
        if protected.any():
            proposed, repair = preserve_supported_connections(
                mask, disconnected_proposal, proposed | protected)
            info["connection_protection"] = repair
        if np.any(protected & ~proposed):
            info["flags"].append("thin_cleanup_retained_tissue_disconnect_skipped")
            return mask, info
    removed = mask & ~proposed
    count = int(np.count_nonzero(removed))
    fraction = count / int(np.count_nonzero(mask))
    info.update({"line_voxels": int(np.count_nonzero(removal)),
                 "proposed_removed_voxels": count, "proposed_removed_fraction": fraction})
    if fraction > .005:
        info["flags"].append("thin_cleanup_large_removal_skipped")
        return mask, info
    info["removed_voxels"] = count
    if not count:
        return proposed, info
    info["removed_bounds_zyx"] = [(int(v.min()), int(v.max())) for v in np.where(removed)]
    info["flags"].append("thin_extensions_trimmed_review_required")
    return proposed, info


def generate_mask(image: np.ndarray, spacing: tuple[float, ...], settings: Settings,
                  intermediates: dict | None = None, progress=None,
                  branch_cut_face_axes: tuple[int, ...] = (0, 1, 2)) -> tuple[np.ndarray, dict]:
    stage_times = {}
    current_stage, stage_started = None, time.perf_counter()

    def stage(name):
        nonlocal current_stage, stage_started
        now = time.perf_counter()
        if current_stage is not None:
            stage_times[current_stage] = round(now - stage_started, 4)
        current_stage, stage_started = name, now
        if name is not None and progress is not None:
            progress(name)

    stage("Thresholding MRI")
    validate_grid(image, spacing)
    if not np.issubdtype(image.dtype, np.floating):
        image = image.astype(np.float32)
    if settings.threshold is None:
        threshold, threshold_details = automatic_threshold(image, settings.threshold_scale)
    else:
        threshold = settings.threshold
        threshold_details = {"method": "explicit_threshold"}
    if not np.isfinite(threshold) or not float(image.min()) < threshold < float(image.max()):
        raise ValueError("Threshold must be between the T1 minimum and maximum")
    mask, sizes = largest_component(image >= threshold)
    if sizes[0] < 500:
        raise ValueError("Largest foreground component is smaller than 500 voxels")
    initial_count = int(np.count_nonzero(mask))
    full_shape = image.shape
    # Work on a padded region around the head to reduce memory and processing.
    bounds = mask_bounds(mask, spacing, 6 + settings.closing_mm + 4 * settings.smooth_sigma_mm
                         + settings.boundary_recovery_mm)
    mask = mask[bounds]
    work_image = image[bounds]
    stage("Closing gaps and filling the volume")
    if settings.closing_mm:
        ball = physical_ball(settings.closing_mm, spacing)
        padding = tuple((size // 2 + 1, size // 2 + 1) for size in ball.shape)
        # Edge replication keeps a truncated inferior neck from being eroded.
        padded = np.pad(mask, padding, mode="edge")
        closed = ndi.binary_closing(padded, structure=ball)
        crop = tuple(slice(start, -end) for start, end in padding)
        mask = closed[crop]
    mask = fill_in_three_planes(mask)
    if settings.smooth_sigma_mm:
        sigma = np.array([settings.smooth_sigma_mm / step for step in spacing])
        mask = ndi.gaussian_filter(mask.astype(np.float32), sigma=sigma, mode="nearest") >= 0.5
    mask = fill_in_three_planes(mask, passes=12)
    mask, final_sizes = largest_component(mask)
    before_recovery = mask.copy()
    mask, recovery = recover_boundary(work_image, mask, spacing, threshold, settings.boundary_recovery_mm)
    before_fit = mask.copy()
    stage("Outer boundary Gaussian fit disabled" if settings.no_smoothing else "Refining the outer boundary")
    mask, boundary_fit = fit_outer_boundary(
        work_image, mask, spacing, threshold_details.get("otsu_first_split", threshold),
        settings.boundary_fit_mm, settings.boundary_fit_fraction,
        threshold if settings.protect_initial_foreground else None)
    # Boundary retraction can open an internal slice hole to a cut scan face,
    # nose passage or ear recess. Complete the solid Uniform volume last.
    before_final_fill = int(np.count_nonzero(mask))
    mask = fill_in_three_planes(mask, passes=12)
    mask, _ = largest_component(mask)
    fill_added = int(np.count_nonzero(mask)) - before_final_fill
    stage("Checking thin extensions")
    before_trim = mask
    mask, thin_cleanup = trim_thin_extensions(
        mask, spacing, settings.trim_thin_extensions, image=work_image,
        signal_threshold=threshold_details.get("otsu_first_split", threshold))
    if thin_cleanup["removed_voxels"]:
        before_refill = int(np.count_nonzero(mask))
        mask = fill_in_three_planes(mask, passes=12)
        mask, _ = largest_component(mask)
        fill_added += int(np.count_nonzero(mask)) - before_refill
    thin_cleanup["net_removed_after_filling_voxels"] = int(np.count_nonzero(before_trim & ~mask))
    if "removed_bounds_zyx" in thin_cleanup:
        thin_cleanup["removed_bounds_zyx"] = [
            [a + bounds[i].start, b + bounds[i].start]
            for i, (a, b) in enumerate(thin_cleanup["removed_bounds_zyx"])]
    before_ear = mask.copy() if intermediates is not None else None
    stage("Gaussian ear refinement disabled" if settings.no_smoothing else "Refining ear detail")
    mask, ear_detail = refine_surface_folds(
        work_image, before_fit, mask, spacing,
        threshold_details.get("otsu_first_split", threshold), settings.ear_detail,
        threshold if settings.protect_initial_foreground else None)
    for region in ear_detail["regions"]:
        region["bounds_zyx"] = [[a + bounds[i].start, b + bounds[i].start]
                                 for i, (a, b) in enumerate(region["bounds_zyx"])]
    ear_detail["review_points_zyx"] = [[v + bounds[i].start for i, v in enumerate(point)]
                                       for point in ear_detail["review_points_zyx"]]
    before_cleanup = mask.copy() if intermediates is not None else None
    protected_folds = np.zeros_like(mask)
    for region in ear_detail["regions"]:
        selection = tuple(slice(a - bounds[i].start, b - bounds[i].start + 1)
                          for i, (a, b) in enumerate(region["bounds_zyx"]))
        protected_folds[selection] = True
    stage("Gaussian spur refinement disabled" if settings.no_smoothing else "Cleaning stray branches and surface spikes")
    mask, surface_cleanup = clean_surface_spurs(
        work_image, mask, spacing, threshold_details.get("otsu_first_split", threshold),
        protected_folds, settings.clean_surface_spurs)
    surface_cleanup["review_points_zyx"] = [[v + bounds[i].start for i, v in enumerate(point)]
                                             for point in surface_cleanup["review_points_zyx"]]
    for region in surface_cleanup["regions"]:
        region["bounds_zyx"] = [[a + bounds[i].start, b + bounds[i].start]
                                 for i, (a, b) in enumerate(region["bounds_zyx"])]
    stage("Sealing small enclosed surface gaps")
    mask, gap_sealing = seal_small_slice_gaps(mask, spacing, before_fit, settings.seal_small_gaps)
    stage("Gaussian boundary polish disabled" if settings.no_smoothing else "Refining the MRI-supported boundary")
    if settings.boundary_polish and settings.boundary_fit_mm > 0:
        mask, boundary_polish = refine_boundary(work_image, mask, spacing,
            connection_repair=preserve_supported_connections,
            protected_foreground=mask & before_fit & ~before_recovery)
    else:
        boundary_polish = {"enabled": False, "changed_voxels": 0, "flags": []}
    stage("Checking enclosed cavities")
    final_holes = slice_hole_counts(mask)
    folds_changed = (ear_detail["added_voxels"] + ear_detail["removed_voxels"] > 0
                     or boundary_polish["changed_voxels"] > 0)
    if any(final_holes.values()) and not (folds_changed or surface_cleanup["removed_voxels"]):
        raise ValueError(f"Final cavity filling did not converge: {final_holes}")
    cavities_3d = int(np.count_nonzero(ndi.binary_fill_holes(mask) & ~mask))
    if cavities_3d:
        raise ValueError(f"Final mask has {cavities_3d} enclosed 3D cavity voxels")
    final_filling = {"added_voxels": fill_added,
                     "remaining_slice_hole_voxels": final_holes,
                     "remaining_3d_cavity_voxels": cavities_3d,
                     "slice_hole_policy": "Small narrow slice gaps are sealed within the pre-fit envelope; larger exterior-connected recesses are retained; enclosed 3D cavities are not allowed" if settings.seal_small_gaps else "Outside-connected surface-fold recesses may appear enclosed in individual 2D slices; enclosed 3D cavities are filled",
                     "outside_prefit_mask_voxels": int(np.count_nonzero(mask & ~before_fit))}
    full_mask = np.zeros(full_shape, dtype=bool)
    full_mask[bounds] = mask
    mask = full_mask
    if intermediates is not None:
        core = np.zeros(full_shape, dtype=bool)
        core[bounds] = before_recovery
        intermediates["before_recovery"] = core
        before_fit_full = np.zeros(full_shape, dtype=bool)
        before_fit_full[bounds] = before_fit
        intermediates["before_boundary_fit"] = before_fit_full
        before_ear_full = np.zeros(full_shape, dtype=bool)
        before_ear_full[bounds] = before_ear
        intermediates["before_ear_refinement"] = before_ear_full
        before_cleanup_full = np.zeros(full_shape, dtype=bool)
        before_cleanup_full[bounds] = before_cleanup
        intermediates["before_surface_cleanup"] = before_cleanup_full
    # Run bounded external-branch cleanup on the original grid. A broad scan
    # truncation must never be confused with the edge of a processing crop.
    stage("Checking low-signal external branches" if settings.weak_branch_cleanup else "External branch cleanup disabled")
    if intermediates is not None:
        intermediates["before_weak_branch_cleanup"] = mask.copy()
    full_protected = None
    if settings.weak_branch_cleanup:
        full_protected = np.zeros(full_shape, dtype=bool)
        full_protected[bounds] = protected_folds
    mask, weak_branches = prune_weak_surface_branches(
        image, mask, spacing, threshold_details.get("otsu_first_split", threshold),
        protected=full_protected, enabled=settings.weak_branch_cleanup,
        protected_cut_axes=branch_cut_face_axes)
    full_mask = mask
    if weak_branches["removed_voxels"]:
        final_filling.update({
            "remaining_slice_hole_voxels": slice_hole_counts(mask),
            "remaining_3d_cavity_voxels": int(np.count_nonzero(ndi.binary_fill_holes(mask) & ~mask)),
            "outside_prefit_mask_voxels": int(np.count_nonzero(mask[bounds] & ~before_fit))})
    envelope_filling = {"enabled": False, "added_voxels": 0, "flags": []}
    if settings.mask_policy == "filled-envelope":
        stage("Applying the selected filled-envelope policy")
        if intermediates is not None:
            intermediates["before_envelope_fill"] = mask.copy()
        # Run on the original grid so field-of-view exclusions and reported
        # coordinates retain their meaning. This step uses the mask alone;
        # labels and reference files never enter generation.
        mask, envelope_filling = propose_repair(mask, spacing)
        envelope_filling["enabled"] = True
        full_mask = mask
        if ndi.label(mask, structure=CONNECTIVITY)[1] != 1:
            raise ValueError("Filled-envelope policy produced disconnected foreground")
        cavities_3d = int(np.count_nonzero(ndi.binary_fill_holes(mask) & ~mask))
        if cavities_3d:
            raise ValueError("Filled-envelope policy left an enclosed 3D cavity")
        final_filling.update({
            "filled_envelope_added_voxels": envelope_filling["added_voxels"],
            "remaining_slice_hole_voxels": slice_hole_counts(mask),
            "remaining_3d_cavity_voxels": cavities_3d,
            "outside_prefit_mask_voxels": int(np.count_nonzero(mask[bounds] & ~before_fit)),
            "slice_hole_policy": "Enclosed 3D cavities are filled; bounded compact deep recesses receive a fill proposal. Other exterior-connected recesses can remain and require review. This geometry rule does not establish anatomical truth."})
    stage("Completing the volume and checking every slice")
    final_components = int(ndi.label(mask, structure=CONNECTIVITY)[1])
    cavities_3d = int(np.count_nonzero(ndi.binary_fill_holes(mask) & ~mask))
    if final_components != 1 or cavities_3d:
        raise ValueError("Final output must have one foreground component and zero enclosed 3D cavities")
    final_filling["remaining_3d_cavity_voxels"] = cavities_3d
    count = int(np.count_nonzero(mask))
    flags = (recovery["flags"] + boundary_fit["flags"] + thin_cleanup["flags"]
             + ear_detail["flags"] + surface_cleanup["flags"] + gap_sealing["flags"]
             + boundary_polish["flags"] + weak_branches["flags"] + envelope_filling["flags"])
    if len(sizes) > 1 and sizes[1] / sizes[0] > 0.05:
        flags.append("large_disconnected_foreground_removed")
    if count / mask.size > 0.7 or count / mask.size < 0.02:
        flags.append("unusual_volume_fraction")
    if count / initial_count > 2.0:
        flags.append("large_volume_increase_during_filling")
    before_count = int(np.count_nonzero(before_fit))
    actual_removed = int(np.count_nonzero(before_fit & ~full_mask[bounds]))
    actual_added = int(np.count_nonzero(full_mask[bounds] & ~before_fit))
    # Report net, final changes as well as the proposed boundary-fit change.
    # Filling may restore some removed voxels; that distinction matters in QC.
    final_filling.update({"net_removed_from_prefit_voxels": actual_removed,
                          "net_added_to_prefit_voxels": actual_added,
                          "net_changed_fraction_of_prefit": (actual_removed + actual_added) / before_count})
    if (actual_removed + actual_added) / before_count > .05:
        flags.append("substantial_final_boundary_change")
    border_faces = [name for axis, ends in enumerate((("z0", "zmax"), ("y0", "ymax"), ("x0", "xmax")))
                    for index, name in ((0, ends[0]), (-1, ends[1]))
                    if np.any(np.take(mask, index, axis=axis))]
    stage("Auditing acquisition coverage")
    coverage = audit_coverage(image, mask, spacing)
    flags.extend(coverage['flags'])
    stage(None)
    details = {"threshold": float(threshold), "threshold_details": threshold_details,
               "acquisition_coverage": coverage,
               "no_smoothing_policy": {"enabled": settings.no_smoothing,
                   "mask_sigma_mm": settings.smooth_sigma_mm,
                   "SIP_surface_sigma_mm": settings.surface_sigma_mm,
                   "Gaussian_dependent_refinements_disabled": not (settings.boundary_fit_mm or settings.ear_detail or settings.clean_surface_spurs or settings.boundary_polish),
                   "gap_closing_radius_mm": settings.closing_mm,
                   "cavity_filling_retained": True,
                   "interpretation": "No Gaussian smoothing; morphological gap closing and cavity/recess filling remain explicit segmentation operations"},
               "thresholded_component_voxels": initial_count,
               "initial_largest_components_voxels": sizes[:5],
               "final_voxels": count, "final_components": final_components,
               "final_volume_mL": count * math.prod(spacing) / 1000,
               "before_recovery_voxels": int(np.count_nonzero(before_recovery)),
               "boundary_recovery": recovery,
               "boundary_fit": boundary_fit,
               "thin_extension_cleanup": thin_cleanup,
               "ear_detail": ear_detail,
               "surface_cleanup": surface_cleanup,
               "small_gap_sealing": gap_sealing,
                "boundary_polish": boundary_polish,
               "weak_branch_cleanup": weak_branches,
               "mask_policy": settings.mask_policy,
               "envelope_filling": envelope_filling,
               "stage_seconds": stage_times,
               "final_filling": final_filling,
               "processing_region_shape_zyx": work_image.shape,
               "filling_volume_ratio": count / initial_count,
               "touching_image_faces": border_faces, "flags": flags,
               "qc_status": "REVIEW_REQUIRED",
               "qc_reason": "Pilot algorithm; no automatic acceptance or anatomical correctness guarantee"}
    return mask, details


def compare_masks(auto: np.ndarray, reference: np.ndarray, spacing: tuple[float, ...]) -> dict:
    if auto.shape != reference.shape or auto.dtype != np.bool_ or reference.dtype != np.bool_:
        raise ValueError("Comparison requires boolean masks on the same grid")
    na, nr = int(auto.sum()), int(reference.sum())
    intersection = int(np.count_nonzero(auto & reference))
    if not na or not nr:
        raise ValueError("Surface comparison requires nonempty masks")
    voxel_mL = math.prod(spacing) / 1000
    bounds = mask_bounds(auto | reference, spacing, 1.0)
    a = auto[bounds]
    r = reference[bounds]
    a_surface = a & ~ndi.binary_erosion(a, structure=CONNECTIVITY)
    r_surface = r & ~ndi.binary_erosion(r, structure=CONNECTIVITY)
    a_to_r = ndi.distance_transform_edt(~r_surface, sampling=spacing)[a_surface]
    r_to_a = ndi.distance_transform_edt(~a_surface, sampling=spacing)[r_surface]
    a_worst = np.argwhere(a_surface)[int(np.argmax(a_to_r))]
    r_worst = np.argwhere(r_surface)[int(np.argmax(r_to_a))]
    origin = np.array([item.start for item in bounds])
    reference_cavities = int(np.count_nonzero(ndi.binary_fill_holes(r) & ~r))
    distances = np.concatenate([a_to_r, r_to_a])
    return {"reference_role": "Existing mask for comparison; not confirmed ground truth",
            "automatic_voxels": na, "intersection_voxels": intersection,
            "reference_voxels": nr, "reference_volume_mL": nr * voxel_mL,
            "disagreeing_voxels": na + nr - 2 * intersection,
            "dice": 2 * intersection / (na + nr) if na + nr else 1,
            "jaccard": intersection / (na + nr - intersection),
            "overlap_fraction_of_auto": intersection / na,
            "overlap_fraction_of_reference": intersection / nr,
            "auto_only_mL": (na - intersection) * voxel_mL,
            "reference_only_mL": (nr - intersection) * voxel_mL,
            "signed_volume_difference_mL": (na - nr) * voxel_mL,
            "mean_symmetric_surface_distance_mm": float(distances.mean()),
            "surface_distance_95th_percentile_mm": float(np.percentile(distances, 95)),
            "hausdorff_95_mm": float(max(np.percentile(a_to_r, 95), np.percentile(r_to_a, 95))),
            "automatic_to_reference_surface_mean_mm": float(a_to_r.mean()),
            "reference_to_automatic_surface_mean_mm": float(r_to_a.mean()),
            "automatic_surface_outlier_zyx": (a_worst + origin).tolist(),
            "reference_surface_outlier_zyx": (r_worst + origin).tolist(),
            "automatic_to_reference_surface_max_mm": float(a_to_r.max()),
            "reference_to_automatic_surface_max_mm": float(r_to_a.max()),
            "reference_enclosed_3d_cavity_voxels": reference_cavities,
            "surface_review_note": "Surface differences can include holes or recesses in either mask; "
                                   "outlier locations are review points, not confirmed errors",
            "distance_definition": "Euclidean distances between boundary voxel centers in millimeters; "
                                   "pooled mean/percentile are voxel-count weighted; HD95 is the maximum "
                                   "of the two directed 95th percentiles",
            "maximum_surface_distance_mm": float(distances.max())}


def updated_header(project: SipProject, name: str, filename: str) -> str:
    if any(old_name.casefold() == name.casefold() for _, old_name, _ in project.masks()):
        raise ValueError(f"Mask {name!r} already exists; select another --mask-name")
    if not name.strip() or any(char in name for char in "\r\n\x00[]"):
        raise ValueError("Mask name must be nonempty and cannot contain line breaks or brackets")
    count = int(project.header["number of masks"])
    if count < 0:
        raise ValueError("SIP number of masks must be nonnegative")
    index = count + 1
    lines = [f"mask filename [{index}] := {filename}", f"mask name [{index}] := {name}",
             f"mask id [{index}] := {uuid.uuid4()}",
             f"mask colour red [{index}] := 0", f"mask colour green [{index}] := 255",
             f"mask colour blue [{index}] := 255", f"mask visible property [{index}] := 1",
             f"mask opacity property [{index}] := 1", f"mask[{index}].materialMetallic := 0",
             f"mask[{index}].materialRoughness := 0.5"]
    for row in range(4):
        for col in range(4):
            lines.append(f"mask transform to absolute origin matrix {row}{col}[{index}] := "
                         f"{project.transform[row, col]:.17g}")
    # Some projects have no active mask, use a negative sentinel, or write the
    # delimiter with different spacing. Select by field name, not its old value.
    # Parsing also rejects duplicate fields instead of guessing which to change.
    fields = parse_header(project.header_text)
    for required in ("number of masks", "active background index"):
        if required not in fields:
            raise ValueError(f"Cannot locate required SIP header field: {required}")
    newline_match = re.search(r"\r\n|\n|\r", project.header_text)
    newline = newline_match.group() if newline_match else "\r\n"
    updates = {"number of masks": str(index), "active mask index": str(index),
               "active background index": str(project.background_index)}
    result = []
    for line in project.header_text.splitlines(keepends=True):
        entry = header_entry(line)
        key = entry[0] if entry is not None else None
        ending_match = re.search(r"(\r\n|\n|\r)$", line)
        ending = ending_match.group() if ending_match else ""
        if key == "active background index":
            result.extend(item + newline for item in lines)
            if "active mask index" not in fields:
                result.append(f"{key} := {project.background_index}{ending or newline}")
                result.append(f"active mask index := {index}{ending}")
                continue
        if key in updates:
            result.append(f"{key} := {updates[key]}{ending}")
        elif key is not None and re.fullmatch(r"mask visible property \[\d+\]", key):
            # Hide comparisons; their arrays and other metadata are preserved.
            result.append(f"{key} := 0{ending}")
        else:
            result.append(line)
    text = "".join(result)
    written = parse_header(text)
    if any(written.get(key) != value for key, value in updates.items()):
        raise ValueError("New mask selection failed header verification")
    return text


def encode_surface_values(mask: np.ndarray, spacing: tuple[float, ...],
                          sigma_mm: float) -> tuple[np.ndarray, dict]:
    """Store a graded boundary while retaining the exact >=128 voxel selection.

    These values support subvoxel surface interpolation; they are not tissue
    probabilities. Native ScanIP rendering still needs a user-side check.
    """
    if mask.dtype != np.bool_:
        raise ValueError("Surface encoding requires a boolean mask")
    if not np.isfinite(sigma_mm) or sigma_mm < 0:
        raise ValueError("Surface sigma must be finite and nonnegative")
    if sigma_mm == 0:
        values = mask.astype(np.uint8) * 255
    else:
        field = ndi.gaussian_filter(mask.astype(np.float32),
                                    np.array([sigma_mm / step for step in spacing]), mode="nearest")
        values = np.rint(field * 255).astype(np.uint8)
        values[mask] = np.maximum(values[mask], 128)
        values[~mask] = np.minimum(values[~mask], 127)
    if not np.array_equal(values >= 128, mask):
        raise ValueError("Surface encoding changed the voxel selection")
    return values, {"method": "binary_mask_values" if sigma_mm == 0 else "graded_boundary_with_exact_binary_selection",
                    "sigma_mm": sigma_mm, "binary_cutoff": 128,
                    "binary_selection_unchanged": True,
                    "intermediate_value_voxels": int(np.count_nonzero((values > 0) & (values < 255))),
                    "interpretation": "Surface interpolation values, not tissue probabilities",
                    "weighted_value_volume_mL": float(values.sum(dtype=np.uint64)) / 255 * math.prod(spacing) / 1000}


def publish_new_file(temporary: Path, output: Path) -> None:
    """Commit a verified file without ever replacing an existing destination.

    Staging is in the destination directory. Windows rename has no-replace
    semantics; on POSIX an exclusive hard link provides the same guarantee.
    Unsupported filesystems fail without exposing a partial final SIP.
    """
    if os.name == "nt":
        os.rename(temporary, output)
    else:
        # Linux provides an atomic no-replace rename, avoiding the extra link
        # even on filesystems that implement hard links through a copy layer.
        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL(None, use_errno=True)
            rename = getattr(libc, "renameat2", None)
            if rename is not None:
                rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                                   ctypes.c_char_p, ctypes.c_uint]
                rename.restype = ctypes.c_int
                if rename(-100, os.fsencode(temporary), -100, os.fsencode(output), 1) == 0:
                    return
                number = ctypes.get_errno()
                if number not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                    raise OSError(number, os.strerror(number), str(output))
        os.link(temporary, output)
        temporary.unlink()


def write_project(project: SipProject, output: Path, mask: np.ndarray, name: str) -> dict:
    """Preserve every original data member, verify, then publish one SIP."""
    output = Path(output).absolute()
    if output.resolve() == project.path:
        raise ValueError("Output must differ from source")
    if os.path.lexists(output):
        raise FileExistsError(f"Output already exists: {output}")
    if mask.shape != project.shape or mask.dtype not in (np.dtype(bool), np.dtype(np.uint8)):
        raise ValueError("New mask must be boolean or uint8 on the selected image grid")
    # updated_header also rejects ambiguous or already occupied names.
    filename = f"Mask{len(project.masks()) + 1}_{uuid.uuid4().hex}_auto.raw"
    header = project.header_bom + updated_header(project, name, filename).encode("utf-8")
    mask_values = mask.astype(np.uint8) * 255 if mask.dtype == np.bool_ else mask
    new_bytes = mask_values.tobytes(order="C")
    if sha256_file(project.path) != project.source_sha256:
        raise ValueError("Source SIP changed since loading")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".uniform_", dir=output.parent))
    temp_path = staging / "project.tmp"
    try:
        hashes = {}
        with ZipFile(project.path) as source, ZipFile(temp_path, "w", compression=ZIP_DEFLATED,
                                                    compresslevel=6, allowZip64=True) as target:
            target.comment = source.comment
            for item in source.infolist():
                if item.filename == HEADER_NAME:
                    if source.read(item) != project.header_bytes:
                        raise ValueError("Source SIP header changed since loading")
                    target.writestr(copy.copy(item), header)
                else:
                    digest = hashlib.sha256()
                    with source.open(item) as reader, target.open(copy.copy(item), "w") as writer:
                        for chunk in iter(lambda: reader.read(4 * 1024 * 1024), b""):
                            digest.update(chunk)
                            writer.write(chunk)
                    hashes[item.filename] = digest.hexdigest()
                    if (item.filename == project.background_member and project.background_sha256 is not None
                            and hashes[item.filename] != project.background_sha256):
                        raise ValueError("Source MRI changed since loading")
            target.writestr(filename, new_bytes)
        # A full read verifies CRC as well as SHA256. Each preserved output
        # member is decompressed once, rather than repeated testzip/hash passes.
        with ZipFile(temp_path) as target:
            if set(target.namelist()) != set(hashes) | {HEADER_NAME, filename}:
                raise ValueError("Output archive member list changed")
            for member, digest in hashes.items():
                with target.open(member) as stream:
                    if sha256_stream(stream) != digest:
                        raise ValueError(f"An original project member changed: {member}")
            if target.read(HEADER_NAME) != header or target.read(filename) != new_bytes:
                raise ValueError("New header or mask failed byte verification")
        reread = SipProject(temp_path, background_index=project.background_index, load_image=False)
        index = len(project.masks()) + 1
        if (reread.header.get("active mask index") != str(index)
                or reread.shape != project.shape or reread.spacing != project.spacing
                or not np.array_equal(reread.transform, project.transform)
                or not np.array_equal(reread.read_mask_values(name), mask_values)):
            raise ValueError("Output geometry, active mask or mask values failed round-trip verification")
        if sha256_file(project.path) != project.source_sha256:
            raise ValueError("Source SIP changed during processing")
        # Windows _commit/FlushFileBuffers requires write access. Opening this
        # read-only works on Linux but raises EBADF on Windows. Keep the file
        # writable for flushing, then close it before Windows renames it.
        with temp_path.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        publish_new_file(temp_path, output)
    finally:
        shutil.rmtree(staging)
    return {"original_members_unchanged_except_header": True, "new_mask_round_trip": True,
            "new_mask_values_round_trip": True, "source_sha256_unchanged": True,
            "archive_crc": "passed", "member_verification": "streamed_sha256",
            "native_simpleware_open": "NOT_TESTED"}


def available_mask_name(project: SipProject, requested: str) -> str:
    used = {name.casefold() for _, name, _ in project.masks()}
    if requested.casefold() not in used:
        return requested
    base = requested + "_v" + VERSION.replace(".", "")
    if base.casefold() not in used:
        return base
    for number in range(2, 10000):
        candidate = f"{base}_{number}"
        if candidate.casefold() not in used:
            return candidate
    raise ValueError("Too many existing masks with this name")


def available_output_path(directory: Path, stem: str) -> Path:
    for number in range(1, 10000):
        suffix = "" if number == 1 else f"_{number:03d}"
        candidate = directory / f"{stem}_UniformAuto{suffix}.sip"
        if not os.path.lexists(candidate):
            return candidate
    raise FileExistsError("Too many existing outputs with this name")


def process_one(input_path: Path, output_dir: Path, settings: Settings) -> dict:
    """Generate independently from MRI; success creates only one new SIP.

    Returned measurements stay in memory for callers/tests. Existing/manual
    masks are never used to generate or accept the segmentation.
    """
    started = time.monotonic()
    input_path, output_dir = Path(input_path).resolve(), Path(output_dir).resolve()
    project = SipProject(input_path, settings.background, settings.background_index)
    name = available_mask_name(project, settings.mask_name)
    print(f"  Image {project.background_selection['selected_name']!r}; grid {project.shape}", flush=True)
    mask, metrics = generate_mask(project.image, project.spacing, settings,
                                  progress=lambda message: print(f"  {message}", flush=True))
    severe = {"unusual_volume_fraction", "large_volume_increase_during_filling",
              "large_disconnected_foreground_removed", "substantial_final_boundary_change"}
    failed = sorted(severe.intersection(metrics["flags"]))
    if failed:
        raise ValueError("Segmentation failed plausibility checks: " + ", ".join(failed)
                         + ". Check the selected T1 image and threshold")
    surface_values, encoding = encode_surface_values(mask, project.spacing, settings.surface_sigma_mm)
    output = available_output_path(output_dir, input_path.stem)
    print("  Saving and verifying SIP", flush=True)
    verification = write_project(project, output, surface_values, name)
    print(f"  Saved {output} (active mask: {name})", flush=True)
    return {"version": VERSION, "output_project": str(output), "mask_name": name,
            "background_selection": project.background_selection, "metrics": metrics,
            "surface_encoding": encoding, "verification": verification,
            "elapsed_seconds": round(time.monotonic() - started, 3)}


def plan_case_directories(inputs: list[Path], relative_root: Path) -> dict[Path, Path]:
    """Keep recursive input hierarchy; disambiguate case aliases for Windows."""
    relative = {path: path.relative_to(relative_root) for path in inputs}
    counts = {}
    for value in relative.values():
        key = value.with_suffix("").as_posix().casefold()
        counts[key] = counts.get(key, 0) + 1
    planned = {}
    for path, value in relative.items():
        key = value.with_suffix("").as_posix().casefold()
        parent = value.parent
        if counts[key] > 1:
            # Only conflicting cases get a separate subfolder.
            parent /= value.stem + "__" + hashlib.sha256(value.as_posix().encode("utf-8")).hexdigest()[:12]
        planned[path] = parent
    return planned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"Auto Uniform {VERSION}")
    parser.add_argument("input", type=Path, help="One SIP file or a folder of SIP files")
    parser.add_argument("--output", type=Path, default=Path("output"), help="Destination folder; creates SIP files only")
    parser.add_argument("--recursive", action="store_true")
    generated = parser.add_mutually_exclusive_group()
    generated.add_argument("--include-generated", action="store_true",
                           help="For folders, also process earlier _UniformAuto SIP projects")
    generated.add_argument("--skip-generated", action="store_false", dest="include_generated",
                           help="For folders, omit earlier _UniformAuto SIP projects (default)")
    parser.set_defaults(include_generated=False)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--background", default="auto", help="T1 image name; default is automatic selection")
    selection.add_argument("--background-index", type=int, default=None)
    parser.add_argument("--mask-name", default="Uniform_auto", help="New mask name; existing names get a version suffix")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold-scale", type=float, default=.5)
    parser.add_argument("--closing-mm", type=float, default=2.)
    parser.add_argument("--smooth-sigma-mm", type=float, default=0.)
    parser.add_argument("--boundary-recovery-mm", type=float, default=0.)
    parser.add_argument("--boundary-fit-mm", type=float, default=0.)
    parser.add_argument("--boundary-fit-fraction", type=float, default=.4)
    parser.add_argument("--surface-sigma-mm", type=float, default=0.)
    smoothing_policy = parser.add_mutually_exclusive_group()
    smoothing_policy.add_argument("--no-smoothing", action="store_true", dest="no_smoothing", default=True,
                                  help="Forbid Gaussian-dependent stages and graded SIP boundaries (default)")
    smoothing_policy.add_argument("--allow-smoothing", action="store_false", dest="no_smoothing",
                        help="Permit explicitly requested historical smoothing parameters; default is no smoothing")
    parser.add_argument("--keep-thin-extensions", action="store_false", dest="trim_thin_extensions")
    parser.add_argument("--no-ear-detail", action="store_false", dest="ear_detail")
    parser.add_argument("--keep-surface-spurs", action="store_false", dest="clean_surface_spurs")
    parser.add_argument("--keep-small-gaps", action="store_false", dest="seal_small_gaps",
                        help="Retain small slice gaps from the surface-fold refinement")
    parser.add_argument("--no-boundary-polish", action="store_false", dest="boundary_polish",
                        help="Disable the experimental MRI boundary refinement")
    branches = parser.add_mutually_exclusive_group()
    branches.add_argument("--weak-branch-cleanup", dest="weak_branch_cleanup", action="store_true",
                          help="Enable bounded low-signal external branch cleanup (default); review edits")
    branches.add_argument("--no-weak-branch-cleanup", dest="weak_branch_cleanup", action="store_false",
                          help="Disable external branch cleanup for comparison")
    parser.set_defaults(weak_branch_cleanup=True)
    parser.add_argument("--mask-policy", choices=("mri-boundary", "filled-envelope"),
                        default="filled-envelope",
                        help="filled-envelope adds a bounded deep-recess fill proposal; review required")
    parser.set_defaults(ear_detail=False, clean_surface_spurs=False, boundary_polish=False)
    args = parser.parse_args(argv)
    try:
        settings = Settings(background=args.background, mask_name=args.mask_name, threshold=args.threshold,
                            threshold_scale=args.threshold_scale, closing_mm=args.closing_mm,
                            smooth_sigma_mm=args.smooth_sigma_mm, boundary_recovery_mm=args.boundary_recovery_mm,
                            background_index=args.background_index, boundary_fit_mm=args.boundary_fit_mm,
                            boundary_fit_fraction=args.boundary_fit_fraction, surface_sigma_mm=args.surface_sigma_mm,
                            trim_thin_extensions=args.trim_thin_extensions, ear_detail=args.ear_detail,
                             clean_surface_spurs=args.clean_surface_spurs, seal_small_gaps=args.seal_small_gaps,
                             boundary_polish=args.boundary_polish, mask_policy=args.mask_policy,
                             weak_branch_cleanup=args.weak_branch_cleanup, no_smoothing=args.no_smoothing)
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    source, output_root = args.input.resolve(), args.output.resolve()
    if source.is_file():
        if source.suffix.casefold() != ".sip":
            parser.error("Input file must have a .sip extension")
        inputs, relative_root = [source], source.parent
    elif source.is_dir():
        if output_root == source or output_root in source.parents:
            parser.error("Choose an output folder separate from, or inside, the input folder")
        files = source.rglob("*") if args.recursive else source.iterdir()
        inputs = sorted(p for p in files if p.is_file() and p.suffix.casefold() == ".sip"
                        and output_root not in p.resolve().parents
                        and (args.include_generated
                             or not re.search(r"_UniformAuto(?:_[0-9]+)?$", p.stem, re.I)))
        relative_root = source
    else:
        parser.error("Input does not exist")
    if not inputs:
        parser.error("No new SIP input files found")
    planned = plan_case_directories(inputs, relative_root)
    failures = 0
    for number, path in enumerate(inputs, 1):
        print(f"[{number}/{len(inputs)}] {path.relative_to(relative_root)}", flush=True)
        try:
            process_one(path, output_root / planned[path], settings)
        except KeyboardInterrupt:
            print("Interrupted. Completed SIP files are preserved.", file=sys.stderr, flush=True)
            return 130
        except Exception as error:
            failures += 1
            print(f"  FAILED: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
    print(f"Finished: {len(inputs) - failures} saved, {failures} failed. Output: {output_root}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
