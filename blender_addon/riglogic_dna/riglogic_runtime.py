"""RigLogic runtime evaluation wrapper for Blender.

Kept strictly separate from DNA reading/writing. Looks up joints and blend shapes by name.
Applies evaluated joint transforms relative to the neutral/bind pose:
    pose_bone.matrix_basis = M_local_rest.inverted() @ M_local_eval
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import bpy
from mathutils import Matrix, Quaternion

from .dna_loader import (
    ConversionSpec,
    DNADocument,
    build_conversion_spec,
    compute_neutral_local_matrices,
    ensure_lib_path,
)


def import_riglogic_module():
    ensure_lib_path()
    import riglogic  # type: ignore

    return riglogic


@dataclass
class RigSession:
    armature_name: str
    dna_path: str
    lod: int
    riglogic_mod: object
    rl: object
    ri: object
    spec: ConversionSpec
    joint_names: list[str]
    neutral_local_mats: list[Matrix]
    neutral_local_invs: list[Matrix]
    gui_control_names: list[str]
    raw_control_names: list[str]
    blend_shape_channel_names: list[str]
    joint_stride: int
    neutral_values: list[float] = field(default_factory=list)
    mesh_names: list[str] = field(default_factory=list)


_SESSIONS: dict[str, RigSession] = {}


def resolve_rig_armature(context) -> bpy.types.Object | None:
    """Return active Armature, or parent Armature when one of its child meshes is selected."""
    obj = context.view_layer.objects.active
    if obj is None:
        return None
    if obj.type == "ARMATURE":
        return obj
    if obj.type == "MESH" and obj.parent is not None and obj.parent.type == "ARMATURE":
        return obj.parent
    return None


def get_session(armature_name: str) -> RigSession | None:
    return _SESSIONS.get(armature_name)


def unload_session(armature_name: str) -> None:
    sess = _SESSIONS.pop(armature_name, None)
    if sess is not None:
        sess.ri = None
        sess.rl = None


def unload_all_sessions() -> None:
    for key in list(_SESSIONS.keys()):
        unload_session(key)


def load_session(arm_obj: bpy.types.Object, dna_path: str | None = None, lod: int | None = None) -> RigSession:
    path = dna_path or str(arm_obj.get("rl_dna_path", ""))
    if not path:
        raise ValueError("No DNA path associated with the selected armature.")
    use_lod = int(arm_obj.get("rl_lod", 0)) if lod is None else int(lod)

    riglogic_mod = import_riglogic_module()
    with DNADocument(path) as doc:
        r = doc.reader
        d = doc.dna
        spec = build_conversion_spec(r, d)
        joint_names = [r.getJointName(i) for i in range(r.getJointCount())]
        neutral_local = compute_neutral_local_matrices(r, spec)
        neutral_invs = [m.inverted() for m in neutral_local]
        gui_names = [r.getGUIControlName(i) for i in range(r.getGUIControlCount())]
        raw_names = [r.getRawControlName(i) for i in range(r.getRawControlCount())]
        bs_names = [r.getBlendShapeChannelName(i) for i in range(r.getBlendShapeChannelCount())]

        rl = riglogic_mod.RigLogic(r)
        ri = riglogic_mod.RigInstance(rl)
        max_lod = max(rl.getLODCount() - 1, 0)
        clamped_lod = max(0, min(use_lod, max_lod))
        ri.setLOD(clamped_lod)

        neutral_flat = [float(v) for v in rl.getNeutralJointValues()]
        j_count = len(joint_names)
        joint_stride = (len(neutral_flat) // j_count) if j_count > 0 else 9

    mesh_names_raw = arm_obj.get("rl_mesh_names_json", "[]")
    try:
        mesh_names = json.loads(mesh_names_raw) if isinstance(mesh_names_raw, str) else []
    except Exception:
        mesh_names = []

    sess = RigSession(
        armature_name=arm_obj.name,
        dna_path=path,
        lod=clamped_lod,
        riglogic_mod=riglogic_mod,
        rl=rl,
        ri=ri,
        spec=spec,
        joint_names=joint_names,
        neutral_local_mats=neutral_local,
        neutral_local_invs=neutral_invs,
        gui_control_names=gui_names,
        raw_control_names=raw_names,
        blend_shape_channel_names=bs_names,
        joint_stride=joint_stride,
        neutral_values=neutral_flat,
        mesh_names=mesh_names,
    )
    _SESSIONS[arm_obj.name] = sess
    return sess


def reset_controls(sess: RigSession) -> None:
    for i in range(sess.ri.getGUIControlCount()):
        sess.ri.setGUIControl(i, 0.0)
    for i in range(sess.ri.getRawControlCount()):
        sess.ri.setRawControl(i, 0.0)


def _eval_joint_to_blender_matrix(sess: RigSession, delta_vals: list[float], j_idx: int) -> Matrix:
    """Combine neutralValues + jointDeltas (RigInstance.getJointOutputs returns deltas)."""
    stride = sess.joint_stride
    base = j_idx * stride
    n = sess.neutral_values
    if stride == 9:
        # Layout: tx, ty, tz, rx, ry, rz, sx, sy, sz
        tx, ty, tz, rx, ry, rz, sx, sy, sz = (n[base + k] + delta_vals[base + k] for k in range(9))
        return sess.spec.local_trs_to_blender_matrix((tx, ty, tz), (rx, ry, rz), (sx, sy, sz))
    if stride == 10:
        # Layout: tx, ty, tz, qx, qy, qz, qw, sx, sy, sz
        tx, ty, tz = (n[base + k] + delta_vals[base + k] for k in range(3))
        sx, sy, sz = (n[base + 7 + k] + delta_vals[base + 7 + k] for k in range(3))
        vec_t = sess.spec.basis_3x3 @ (Matrix.Translation((tx, ty, tz)).to_translation() * sess.spec.unit_scale)
        # Matches examples/Advanced.cpp: q_final = q_bind * q_delta
        q_bind = Quaternion((n[base + 6], n[base + 3], n[base + 4], n[base + 5]))
        q_delta = Quaternion((delta_vals[base + 6], delta_vals[base + 3], delta_vals[base + 4], delta_vals[base + 5]))
        q_bl_src = q_bind @ q_delta
        if q_bl_src.magnitude > 0.0:
            q_bl_src.normalize()
        rot_dna = q_bl_src.to_matrix()
        rot_bl = sess.spec.basis_3x3 @ rot_dna @ sess.spec.basis_3x3.transposed()
        return Matrix.Translation(vec_t) @ rot_bl.to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0))
    raise RuntimeError(f"Unexpected RigLogic joint output stride: {stride}")


def _target_meshes(arm_obj: bpy.types.Object, sess: RigSession) -> list[bpy.types.Object]:
    found: list[bpy.types.Object] = []
    seen: set[str] = set()
    for name in sess.mesh_names:
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.type == "MESH" and obj.name not in seen:
            found.append(obj)
            seen.add(obj.name)
    for child in arm_obj.children:
        if child.type == "MESH" and child.name not in seen:
            found.append(child)
            seen.add(child.name)
    return found


def evaluate(arm_obj: bpy.types.Object, sess: RigSession, control_mode: str = "GUI") -> dict[str, int]:
    """Evaluate RigLogic and apply joint transforms + shape key values by name."""
    if control_mode == "GUI":
        sess.rl.mapGUIToRawControls(sess.ri)
    sess.rl.calculate(sess.ri)

    joint_outputs = sess.ri.getJointOutputs()
    bs_outputs = sess.ri.getBlendShapeOutputs()

    updated_bones = 0
    pose_bones = arm_obj.pose.bones
    for j_idx, j_name in enumerate(sess.joint_names):
        pb = pose_bones.get(j_name)
        if pb is None:
            continue
        mat_eval = _eval_joint_to_blender_matrix(sess, joint_outputs, j_idx)
        pb.matrix_basis = sess.neutral_local_invs[j_idx] @ mat_eval
        updated_bones += 1

    # Map blend shape channel name -> evaluated weight
    bs_by_name = {
        sess.blend_shape_channel_names[i]: float(bs_outputs[i])
        for i in range(min(len(bs_outputs), len(sess.blend_shape_channel_names)))
    }
    updated_shapes = 0
    for mesh_obj in _target_meshes(arm_obj, sess):
        sk_data = mesh_obj.data.shape_keys
        if sk_data is None:
            continue
        key_blocks = sk_data.key_blocks
        for ch_name, val in bs_by_name.items():
            kb = key_blocks.get(ch_name)
            if kb is not None:
                kb.value = val
                updated_shapes += 1

    arm_obj.update_tag()
    return {"bones": updated_bones, "shape_keys": updated_shapes}