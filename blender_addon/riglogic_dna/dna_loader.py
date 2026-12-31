"""Read-only DNA file loader, metadata reader, and coordinate/unit conversions.

Kept strictly separate from RigLogic runtime evaluation.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
from mathutils import Euler, Matrix, Vector

_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")


def ensure_lib_path() -> str:
    if _LIB_DIR not in sys.path:
        sys.path.insert(0, _LIB_DIR)
    return _LIB_DIR


def import_dna_module():
    ensure_lib_path()
    import dna  # type: ignore

    return dna


def _direction_to_blender_vec(direction_val: int, dna_mod) -> tuple[float, float, float]:
    """Map dna.Direction_* to Blender right-handed Z-up axes.

    Blender convention:
      +X = character/world right (screen-right in Front Ortho view)
      -Y = front (facing Front Ortho camera at -Y looking +Y), +Y = back
      +Z = up
    Verify against Maya Y-up RH (x=right, y=up, z=front):
      (x, y, z) -> (x, -z, y), det = +1 (proper rotation, winding preserved).
    Verify against Unreal Z-up LH (x=front, y=right, z=up):
      (x, y, z) -> (y, -x, z), det = +1.
    """
    mapping = {
        # Anatomical character directions in Blender Front Ortho (-Y front, +Z up):
        # character left (clavicle_l) = +X (screen-right), character right = -X (screen-left).
        # Gives det = +1.0 and flip_winding = False for MetaHuman (X:left, Y:up, Z:front).
        dna_mod.Direction_left: (1.0, 0.0, 0.0),
        dna_mod.Direction_right: (-1.0, 0.0, 0.0),
        dna_mod.Direction_up: (0.0, 0.0, 1.0),
        dna_mod.Direction_down: (0.0, 0.0, -1.0),
        dna_mod.Direction_front: (0.0, -1.0, 0.0),
        dna_mod.Direction_back: (0.0, 1.0, 0.0),
    }
    if direction_val not in mapping:
        raise ValueError(f"Unsupported DNA direction enum value: {direction_val}")
    return mapping[direction_val]


def _direction_name(val: int, dna_mod) -> str:
    for name in ("right", "left", "up", "down", "front", "back"):
        if val == getattr(dna_mod, f"Direction_{name}", None):
            return name
    return f"unknown({val})"


def _enum_name(val: int, dna_mod, prefix: str, names: tuple[str, ...]) -> str:
    for name in names:
        if val == getattr(dna_mod, f"{prefix}{name}", None):
            return name
    return f"unknown({val})"


def _read_rotation_sign(reader, dna_mod) -> tuple[float, float, float]:
    """Read per-axis rotation sign safely from DNA DescriptorReader."""
    rs = reader.getRotationSign()
    neg = getattr(dna_mod, "RotationDirection_negative", None)

    def _axis_val(candidates: tuple[str, ...]) -> float:
        for attr in candidates:
            if hasattr(rs, attr):
                return -1.0 if getattr(rs, attr) == neg else 1.0
        return 1.0

    sx = _axis_val(("xAxis", "x", "xSign"))
    sy = _axis_val(("yAxis", "y", "ySign"))
    sz = _axis_val(("zAxis", "z", "zSign"))
    return (sx, sy, sz)


def basis_matrix_from_coordinate_system(cs, dna_mod) -> tuple[Matrix, np.ndarray, float]:
    """Return (Matrix3x3, ndarray3x3, det) mapping DNA vectors -> Blender vectors."""
    col_x = _direction_to_blender_vec(cs.x, dna_mod)
    col_y = _direction_to_blender_vec(cs.y, dna_mod)
    col_z = _direction_to_blender_vec(cs.z, dna_mod)

    np_m = np.array(
        [
            [col_x[0], col_y[0], col_z[0]],
            [col_x[1], col_y[1], col_z[1]],
            [col_x[2], col_y[2], col_z[2]],
        ],
        dtype=np.float64,
    )
    det = float(np.linalg.det(np_m))
    bl_m = Matrix((np_m[0].tolist(), np_m[1].tolist(), np_m[2].tolist()))
    return bl_m, np_m, det


def rotation_sequence_to_blender_order(seq_val: int, dna_mod) -> str:
    for order in ("xyz", "xzy", "yxz", "yzx", "zxy", "zyx"):
        if seq_val == getattr(dna_mod, f"RotationSequence_{order}", None):
            return order.upper()
    return "XYZ"


@dataclass
class ConversionSpec:
    unit_scale: float
    rotation_to_radians: float
    basis_3x3: Matrix
    basis_np: np.ndarray
    basis_det: float
    euler_order: str
    rotation_sign: tuple[float, float, float]
    flip_winding: bool
    translation_unit_name: str
    rotation_unit_name: str
    coord_sys_name: str
    rotation_sequence_name: str
    winding_name: str

    def local_trs_to_blender_matrix(
        self,
        t_xyz: tuple[float, float, float],
        r_xyz: tuple[float, float, float],
        s_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> Matrix:
        """Convert a DNA local TRS transform to a Blender 4x4 local Matrix."""
        vec_t = self.basis_3x3 @ (Vector(t_xyz) * self.unit_scale)

        sx, sy, sz = self.rotation_sign
        rx = r_xyz[0] * self.rotation_to_radians * sx
        ry = r_xyz[1] * self.rotation_to_radians * sy
        rz = r_xyz[2] * self.rotation_to_radians * sz
        rot_dna = Euler((rx, ry, rz), self.euler_order).to_matrix()
        rot_bl = self.basis_3x3 @ rot_dna @ self.basis_3x3.transposed()

        mat_t = Matrix.Translation(vec_t)
        mat_r = rot_bl.to_4x4()
        mat_s = Matrix.Diagonal((s_xyz[0], s_xyz[1], s_xyz[2], 1.0))
        return mat_t @ mat_r @ mat_s


class DNADocument:
    """Keeps FileStream alive alongside BinaryStreamReader (read-only)."""

    def __init__(self, filepath: str, layer: int | None = None):
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"DNA file not found: {filepath}")
        self.filepath = os.path.abspath(filepath)
        self.dna = import_dna_module()
        data_layer = self.dna.DataLayer_All if layer is None else layer
        self._stream = self.dna.FileStream(
            self.filepath,
            self.dna.FileStream.AccessMode_Read,
            self.dna.FileStream.OpenMode_Binary,
        )
        self.reader = self.dna.BinaryStreamReader(self._stream, data_layer)
        self.reader.read()
        if not self.dna.Status.isOk():
            status = self.dna.Status.get()
            raise RuntimeError(f"Failed to read DNA '{self.filepath}': {status.message}")

    def close(self) -> None:
        self.reader = None
        self._stream = None

    def __enter__(self) -> "DNADocument":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def build_conversion_spec(reader, dna_mod) -> ConversionSpec:
    t_unit = reader.getTranslationUnit()
    r_unit = reader.getRotationUnit()
    cs = reader.getCoordinateSystem()
    rot_seq = reader.getRotationSequence()
    winding = reader.getFaceWindingOrder()

    if t_unit == dna_mod.TranslationUnit_cm:
        unit_scale = 0.01
        t_name = "cm"
    elif t_unit == dna_mod.TranslationUnit_m:
        unit_scale = 1.0
        t_name = "m"
    else:
        raise ValueError(f"Unsupported DNA TranslationUnit: {t_unit}")

    if r_unit == dna_mod.RotationUnit_degrees:
        r_to_rad = math.pi / 180.0
        r_name = "degrees"
    elif r_unit == dna_mod.RotationUnit_radians:
        r_to_rad = 1.0
        r_name = "radians"
    else:
        raise ValueError(f"Unsupported DNA RotationUnit: {r_unit}")

    basis_3x3, basis_np, det = basis_matrix_from_coordinate_system(cs, dna_mod)
    euler_order = rotation_sequence_to_blender_order(rot_seq, dna_mod)
    rot_sign = _read_rotation_sign(reader, dna_mod)

    is_cw = winding == dna_mod.FaceWindingOrder_cw
    flip_winding = bool(is_cw ^ (det < 0.0))

    cs_name = (
        f"X:{_direction_name(cs.x, dna_mod)} "
        f"Y:{_direction_name(cs.y, dna_mod)} "
        f"Z:{_direction_name(cs.z, dna_mod)}"
    )
    winding_name = "cw" if is_cw else "ccw"

    return ConversionSpec(
        unit_scale=unit_scale,
        rotation_to_radians=r_to_rad,
        basis_3x3=basis_3x3,
        basis_np=basis_np,
        basis_det=det,
        euler_order=euler_order,
        rotation_sign=rot_sign,
        flip_winding=flip_winding,
        translation_unit_name=t_name,
        rotation_unit_name=r_name,
        coord_sys_name=cs_name,
        rotation_sequence_name=euler_order.lower(),
        winding_name=winding_name,
    )


def compute_neutral_local_matrices(reader, spec: ConversionSpec) -> list[Matrix]:
    """Compute Blender-space neutral local 4x4 matrices indexed by DNA joint index."""
    j_count = reader.getJointCount()
    mats: list[Matrix] = []
    for i in range(j_count):
        t = reader.getNeutralJointTranslation(i)
        r = reader.getNeutralJointRotation(i)
        mats.append(
            spec.local_trs_to_blender_matrix(
                (float(t[0]), float(t[1]), float(t[2])),
                (float(r[0]), float(r[1]), float(r[2])),
                (1.0, 1.0, 1.0),
            )
        )
    return mats


def compute_neutral_world_matrices(reader, local_mats: list[Matrix]) -> list[Matrix]:
    """Accumulate parent->child world neutral matrices (DNA root has parent == self)."""
    j_count = len(local_mats)
    world: list[Matrix | None] = [None] * j_count
    visiting: set[int] = set()

    def _resolve(idx: int) -> Matrix:
        cached = world[idx]
        if cached is not None:
            return cached
        if idx in visiting:
            raise RuntimeError(f"Cycle detected in DNA joint hierarchy at index {idx}")
        visiting.add(idx)
        parent_idx = reader.getJointParentIndex(idx)
        if parent_idx == idx or parent_idx >= j_count:
            mat = local_mats[idx].copy()
        else:
            mat = _resolve(parent_idx) @ local_mats[idx]
        visiting.remove(idx)
        world[idx] = mat
        return mat

    return [_resolve(i) for i in range(j_count)]


def resolve_character_name(filepath: str, dna_name: str = "") -> str:
    """Resolve character display name via ExportManifest.json -> folder name -> DNA name."""
    folder = os.path.dirname(os.path.abspath(filepath))
    manifest_path = os.path.join(folder, "ExportManifest.json")
    if os.path.isfile(manifest_path):
        try:
            import json
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            mh_name = str(data.get("metaHumanName", "")).strip()
            if mh_name:
                return mh_name
        except Exception:
            pass
    if dna_name and dna_name.strip():
        return dna_name.strip()
    return os.path.basename(folder) or os.path.splitext(os.path.basename(filepath))[0]


def extract_metadata(filepath: str) -> dict[str, Any]:
    """Read DNA descriptor + definition counts without loading geometry/rig evaluation."""
    with DNADocument(filepath) as doc:
        r = doc.reader
        d = doc.dna
        spec = build_conversion_spec(r, d)
        meta_kv = {}
        for i in range(r.getMetaDataCount()):
            k = r.getMetaDataKey(i)
            meta_kv[k] = r.getMetaDataValue(k)
        return {
            "filepath": doc.filepath,
            "name": r.getName(),
            "format": f"{r.getFileFormatGeneration()}.{r.getFileFormatVersion()}",
            "archetype": _enum_name(
                r.getArchetype(), d, "Archetype_", ("asian", "black", "caucasian", "hispanic", "alien", "other")
            ),
            "gender": _enum_name(r.getGender(), d, "Gender_", ("male", "female", "other")),
            "age": r.getAge(),
            "db_name": r.getDBName(),
            "db_complexity": r.getDBComplexity(),
            "db_max_lod": r.getDBMaxLOD(),
            "lod_count": r.getLODCount(),
            "translation_unit": spec.translation_unit_name,
            "rotation_unit": spec.rotation_unit_name,
            "coordinate_system": spec.coord_sys_name,
            "rotation_sequence": spec.rotation_sequence_name,
            "rotation_sign": f"({spec.rotation_sign[0]:+.0f}, {spec.rotation_sign[1]:+.0f}, {spec.rotation_sign[2]:+.0f})",
            "face_winding": spec.winding_name,
            "unit_scale_to_m": spec.unit_scale,
            "flip_winding": spec.flip_winding,
            "joint_count": r.getJointCount(),
            "mesh_count": r.getMeshCount(),
            "gui_control_count": r.getGUIControlCount(),
            "raw_control_count": r.getRawControlCount(),
            "blend_shape_channel_count": r.getBlendShapeChannelCount(),
            "animated_map_count": r.getAnimatedMapCount(),
            "metadata_kv": meta_kv,
        }