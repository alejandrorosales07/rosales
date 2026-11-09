"""Lossless native NRRD copies for Slicer readers without NIfTI-2 support.

Format: https://teem.sourceforge.net/nrrd/format.html . Native array axis 0
is fastest on disk. Geometry is RAS in millimeters, printed at double precision.
Original NIfTI files and coded forms are retained separately, never rewritten.
"""

from pathlib import Path
import gzip, re, zlib
import numpy as np


def write_native_nrrd(values, affine, path, *, metadata=None):
    path = Path(path)
    a = np.asarray(values)
    geometry = np.asarray(affine, dtype=np.float64)
    names = {
        "i1": "signed char",
        "u1": "unsigned char",
        "i2": "short",
        "u2": "ushort",
        "i4": "int",
        "u4": "uint",
        "i8": "longlong",
        "u8": "ulonglong",
        "f4": "float",
        "f8": "double",
    }
    key = a.dtype.kind + str(a.dtype.itemsize)
    if a.ndim != 3 or key not in names or not np.isfinite(a).all():
        raise ValueError("Finite real 3D scalar array required")
    if (
        geometry.shape != (4, 4)
        or not np.isfinite(geometry).all()
        or not np.array_equal(geometry[3], [0, 0, 0, 1])
        or abs(np.linalg.det(geometry[:3, :3])) < 1e-12
    ):
        raise ValueError("Valid affine required")
    vector = lambda x: "(" + ",".join(format(float(v), ".17g") for v in x) + ")"
    fields = [
        "NRRD0005",
        "# Lossless viewer copy; original NIfTI is retained.",
        "type: " + names[key],
        "dimension: 3",
        "space: right-anterior-superior",
        "sizes: " + " ".join(map(str, a.shape)),
        "space directions: " + " ".join(vector(geometry[:3, j]) for j in range(3)),
        "kinds: domain domain domain",
        "endian: little",
        "encoding: gzip",
        'space units: "mm" "mm" "mm"',
        "space origin: " + vector(geometry[:3, 3]),
        "",
        "",
    ]
    if metadata:
        import re

        custom = []
        for k, v in metadata.items():
            if (
                not re.fullmatch(
                    r"(Segmentation_[A-Za-z0-9_]+|Segment[0-9]+_[A-Za-z0-9_]+)", k
                )
                or not isinstance(v, str)
                or any(c in v for c in "\r\n\x00")
            ):
                raise ValueError("Invalid segmentation metadata")
            custom.append(k + ":=" + v)
        fields = fields[:-2] + custom + ["", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        f.write("\n".join(fields).encode("ascii"))
        with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as stream:
            stream.write(
                a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes(order="F")
            )
    return dict(
        array_values_preserved=True,
        spatial_resampling=False,
        original_NIfTI_unchanged=True,
        reason="NIfTI-2 compatibility for Slicer; no quantization or header precision reduction",
        format="NRRD0005 RAS millimeters, little endian, gzip",
    )


def segment_extent(values, label):
    """Exact inclusive native bounds without allocating all voxel coordinates."""
    mask = np.asarray(values) == label
    if not mask.any():
        return [0, -1, 0, -1, 0, -1]
    result = []
    for axis in range(3):
        occupied = np.flatnonzero(
            mask.any(axis=tuple(i for i in range(3) if i != axis))
        )
        result.extend([int(occupied[0]), int(occupied[-1])])
    return result


def verify_native_nrrd(path, values, affine, *, schema=None, match_colors=False):
    """Verify the bounded, attached 3-D NRRD format emitted by this workbench.

    This deliberately is not an arbitrary NRRD importer. It verifies the actual
    label data and Slicer metadata even if a caller has updated a checksum.
    """
    values = np.asarray(values)
    geometry = np.asarray(affine)
    header = {}
    limit = 131072

    def vectors(text, count):
        parts = re.findall(r"\(([^()]*)\)", text)
        if len(parts) != count or re.sub(r"\([^()]*\)", "", text).strip():
            raise ValueError("Invalid native NRRD geometry")
        try:
            result = np.array([[float(v) for v in part.split(",")] for part in parts])
        except ValueError as error:
            raise ValueError("Invalid native NRRD geometry") from error
        if result.shape != (count, 3) or not np.isfinite(result).all():
            raise ValueError("Invalid native NRRD geometry")
        return result

    with Path(path).open("rb") as stream:
        if stream.readline() != b"NRRD0005\n":
            raise ValueError("Expected workbench native NRRD0005")
        while True:
            line = stream.readline(limit + 1)
            limit -= len(line)
            if limit < 0 or not line:
                raise ValueError("Missing or excessive native NRRD header")
            if line == b"\n":
                break
            try:
                text = line.decode("ascii").rstrip("\n")
            except UnicodeDecodeError as error:
                raise ValueError("Native NRRD header must be ASCII") from error
            if text.startswith("#"):
                continue
            separator = ":=" if ":=" in text else ": "
            if separator not in text:
                raise ValueError("Malformed native NRRD field")
            key, value = text.split(separator, 1)
            if key in header:
                raise ValueError("Duplicate native NRRD field: " + key)
            header[key] = value
        expected = {
            "dimension": "3",
            "space": "right-anterior-superior",
            "kinds": "domain domain domain",
            "endian": "little",
            "encoding": "gzip",
            "space units": '"mm" "mm" "mm"',
        }
        if any(header.get(k) != v for k, v in expected.items()):
            raise ValueError("Native NRRD format or units changed")
        try:
            shape = tuple(int(v) for v in header["sizes"].split())
        except (KeyError, ValueError) as error:
            raise ValueError("Invalid native NRRD dimensions") from error
        types = {
            "signed char": "i1",
            "unsigned char": "u1",
            "short": "i2",
            "ushort": "u2",
            "int": "i4",
            "uint": "u4",
            "longlong": "i8",
            "ulonglong": "u8",
            "float": "f4",
            "double": "f8",
        }
        if shape != values.shape or len(shape) != 3 or header.get("type") not in types:
            raise ValueError("Native NRRD shape or type changed")
        other = np.eye(4)
        other[:3, :3] = vectors(header.get("space directions", ""), 3).T
        other[:3, 3] = vectors(header.get("space origin", ""), 1)[0]
        if not np.array_equal(other, geometry):
            raise ValueError("Native NRRD physical geometry changed")
        dtype = np.dtype("<" + types[header["type"]])
        size = int(values.size) * dtype.itemsize
        try:
            with gzip.GzipFile(fileobj=stream, mode="rb") as compressed:
                payload = compressed.read(size + 1)
        except (OSError, EOFError, zlib.error) as error:
            raise ValueError("Invalid native NRRD gzip payload") from error
        if len(payload) != size or not np.array_equal(
            np.frombuffer(payload, dtype=dtype).reshape(shape, order="F"), values
        ):
            raise ValueError("Native NRRD voxel values differ from scientific data")
    if schema is not None:
        expected = {
            "Segmentation_SourceRepresentation": "Binary labelmap",
            "Segmentation_ContainedRepresentationNames": "Binary labelmap|",
            "Segmentation_ReferenceImageExtentOffset": "0 0 0",
        }
        if any(header.get(k) != v for k, v in expected.items()):
            raise ValueError("Slicer native labelmap representation changed")
        parameters = {}
        for item in header.get("Segmentation_ConversionParameters", "").split("&"):
            parts = item.split("|")
            if len(parts) != 3 or parts[0] in parameters:
                raise ValueError("Invalid Slicer conversion parameters")
            try:
                parameters[parts[0]] = float(parts[1])
            except ValueError as error:
                raise ValueError("Invalid Slicer conversion parameters") from error
        if parameters != {
            "Smoothing factor": 0.0,
            "Joint smoothing": 0.0,
            "Decimation factor": 0.0,
        }:
            raise ValueError("Slicer smoothing or decimation parameters changed")
        indices = {
            int(m.group(1))
            for key in header
            if (m := re.match(r"Segment([0-9]+)_", key))
        }
        if indices != set(range(len(schema["labels"]))):
            raise ValueError("Slicer segment inventory changed")
        for i, row in enumerate(schema["labels"]):
            prefix = f"Segment{i}_"
            expected = {
                "ID": f"Tissue_{row['id']}",
                "Name": row["name"],
                "Layer": "0",
                "LabelValue": str(row["id"]),
                "Tags": "Segmentation.Status:inprogress|",
            }
            if any(header.get(prefix + k) != v for k, v in expected.items()):
                raise ValueError("Slicer segment name, ID or review state changed")
            try:
                extent = [int(v) for v in header.get(prefix + "Extent", "").split()]
                color = np.array(
                    [float(v) for v in header.get(prefix + "Color", "").split()]
                )
            except ValueError as error:
                raise ValueError("Invalid Slicer segment extent or color") from error
            if extent != segment_extent(values, row["id"]):
                raise ValueError("Slicer segment extent differs from its native voxels")
            if (
                color.shape != (3,)
                or not np.isfinite(color).all()
                or np.any((color < 0) | (color > 1))
                or (match_colors and not np.array_equal(color, row["rgba"][:3]))
            ):
                raise ValueError("Slicer segment color does not match review schema")
    return dict(
        voxel_values_exact=True,
        native_geometry_exact=True,
        segment_names_and_IDs_checked=schema is not None,
    )


def write_segmentation(values, affine, path, schema):
    """Named, nonoverlapping native labelmap; source IDs and all voxels retained."""
    from .core import validate_schema

    allowed = validate_schema(schema)
    v = np.asarray(values)
    if v.ndim != 3 or not np.isin(v, [0, *allowed]).all():
        raise ValueError("Declared integer segment values required")
    metadata = {
        "Segmentation_SourceRepresentation": "Binary labelmap",
        "Segmentation_ContainedRepresentationNames": "Binary labelmap|",
        "Segmentation_ReferenceImageExtentOffset": "0 0 0",
        "Segmentation_ConversionParameters": "Smoothing factor|0.0|No smoothing&Joint smoothing|0|No joint smoothing&Decimation factor|0.0|No decimation",
    }
    for i, row in enumerate(schema["labels"]):
        prefix = f"Segment{i}_"
        extent = " ".join(map(str, segment_extent(v, row["id"])))
        metadata.update(
            {
                prefix + "ID": f"Tissue_{row['id']}",
                prefix + "Name": row["name"],
                prefix + "NameAutoGenerated": "0",
                prefix + "Color": " ".join(
                    format(float(x), ".17g") for x in row["rgba"][:3]
                ),
                prefix + "ColorAutoGenerated": "0",
                prefix + "LabelValue": str(row["id"]),
                prefix + "Layer": "0",
                prefix + "Extent": extent,
                prefix + "Tags": "Segmentation.Status:inprogress|",
            }
        )
    dtype = np.uint8 if max(allowed) <= 255 else np.uint16
    result = write_native_nrrd(v.astype(dtype), affine, path, metadata=metadata)
    result.update(
        reason="Named native Slicer segmentation with original source IDs",
        segment_count=len(schema["labels"]),
        smoothing_factor=0.0,
    )
    return result
