"""Build Blender Armature, Meshes, UVs, Normals, Skin Weights, and Shape Keys from DNA.

Uses bpy.data directly wherever possible; mode_set is only used inside edit_bones creation
and the prior active object/mode is restored in a finally block.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np

from .dna_loader import (
    DNADocument,
    build_conversion_spec,
    compute_neutral_local_matrices,
    compute_neutral_world_matrices,
)


@dataclass
class ImportOptions:
    lod: int = 0
    import_armature: bool = True
    import_meshes: bool = True
    import_uvs: bool = True
    import_normals: bool = True
    import_skin_weights: bool = True
    import_blend_shapes: bool = True
    bone_length: float = 0.02


def _get_or_create_collection(name: str, context) -> bpy.types.Collection:
    coll = bpy.data.collections.new(name)
    context.scene.collection.children.link(coll)
    return coll


def _build_armature(context, coll, reader, spec, rig_name: str, lod: int, bone_length: float) -> bpy.types.Object:
    joint_count = reader.getJointCount()
    joint_names = [reader.getJointName(i) for i in range(joint_count)]
    local_mats = compute_neutral_local_matrices(reader, spec)
    world_mats = compute_neutral_world_matrices(reader, local_mats)

    arm_data = bpy.data.armatures.new(f"{rig_name}_Armature")
    arm_obj = bpy.data.objects.new(f"{rig_name}_LOD{lod}", arm_data)
    coll.objects.link(arm_obj)

    prev_active = context.view_layer.objects.active
    prev_mode = prev_active.mode if prev_active is not None else None
    try:
        if prev_active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")

        edit_bones = arm_data.edit_bones
        created_bones: list[bpy.types.EditBone] = []
        for i in range(joint_count):
            eb = edit_bones.new(joint_names[i])
            eb.head = (0.0, 0.0, 0.0)
            eb.tail = (0.0, max(bone_length, 0.001), 0.0)
            eb.matrix = world_mats[i]
            created_bones.append(eb)

        for i in range(joint_count):
            p_idx = reader.getJointParentIndex(i)
            if p_idx != i and p_idx < joint_count:
                created_bones[i].parent = created_bones[p_idx]
                created_bones[i].use_connect = False

        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        if prev_active is not None and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active
            if prev_mode and prev_mode != "OBJECT":
                try:
                    bpy.ops.object.mode_set(mode=prev_mode)
                except RuntimeError:
                    pass

    return arm_obj


def _build_mesh_object(
    coll,
    reader,
    spec,
    mesh_idx: int,
    joint_names: list[str],
    arm_obj: bpy.types.Object | None,
    options: ImportOptions,
) -> bpy.types.Object:
    mesh_name = reader.getMeshName(mesh_idx)
    v_count = reader.getVertexPositionCount(mesh_idx)
    xs = reader.getVertexPositionXs(mesh_idx)
    ys = reader.getVertexPositionYs(mesh_idx)
    zs = reader.getVertexPositionZs(mesh_idx)

    verts_dna = np.column_stack((xs, ys, zs)).astype(np.float64)
    verts_bl = (verts_dna @ spec.basis_np.T) * spec.unit_scale

    layout_pos_ids = reader.getVertexLayoutPositionIndices(mesh_idx)
    layout_uv_ids = reader.getVertexLayoutTextureCoordinateIndices(mesh_idx)
    layout_nrm_ids = reader.getVertexLayoutNormalIndices(mesh_idx)

    face_count = reader.getFaceCount(mesh_idx)
    faces: list[tuple[int, ...]] = []
    face_layouts: list[tuple[int, ...]] = []
    for f_idx in range(face_count):
        fl = list(reader.getFaceVertexLayoutIndices(mesh_idx, f_idx))
        if spec.flip_winding:
            fl.reverse()
        face_layouts.append(tuple(fl))
        faces.append(tuple(layout_pos_ids[li] for li in fl))

    mesh = bpy.data.meshes.new(mesh_name)
    mesh.from_pydata(verts_bl.tolist(), [], faces)
    mesh.update()

    # UVs aligned strictly with face_layouts loop order
    if options.import_uvs and reader.getVertexTextureCoordinateCount(mesh_idx) > 0:
        us = reader.getVertexTextureCoordinateUs(mesh_idx)
        vs = reader.getVertexTextureCoordinateVs(mesh_idx)
        uv_layer = mesh.uv_layers.new(name="UVMap")
        flat_uvs: list[float] = []
        for fl in face_layouts:
            for li in fl:
                uv_idx = layout_uv_ids[li]
                flat_uvs.append(float(us[uv_idx]))
                flat_uvs.append(float(vs[uv_idx]))
        if len(flat_uvs) == len(uv_layer.data) * 2:
            uv_layer.data.foreach_set("uv", flat_uvs)

    # Custom split normals aligned strictly with face_layouts loop order
    if options.import_normals and reader.getVertexNormalCount(mesh_idx) > 0:
        nxs = reader.getVertexNormalXs(mesh_idx)
        nys = reader.getVertexNormalYs(mesh_idx)
        nzs = reader.getVertexNormalZs(mesh_idx)
        nrms_dna = np.column_stack((nxs, nys, nzs)).astype(np.float64)
        nrms_bl = nrms_dna @ spec.basis_np.T
        norms = np.linalg.norm(nrms_bl, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        nrms_bl /= norms

        loop_normals: list[tuple[float, float, float]] = []
        for fl in face_layouts:
            for li in fl:
                ni = layout_nrm_ids[li]
                row = nrms_bl[ni]
                loop_normals.append((float(row[0]), float(row[1]), float(row[2])))
        if len(loop_normals) == len(mesh.loops):
            mesh.normals_split_custom_set(loop_normals)

    obj = bpy.data.objects.new(mesh_name, mesh)
    coll.objects.link(obj)

    # Skin weights mapped by joint NAME (never assuming index match with Blender)
    if options.import_skin_weights and reader.getSkinWeightsCount(mesh_idx) > 0:
        groups_by_name: dict[str, bpy.types.VertexGroup] = {}
        sw_count = min(reader.getSkinWeightsCount(mesh_idx), v_count)
        for v_idx in range(sw_count):
            weights = reader.getSkinWeightsValues(mesh_idx, v_idx)
            j_indices = reader.getSkinWeightsJointIndices(mesh_idx, v_idx)
            for w, j_idx in zip(weights, j_indices):
                if w <= 0.0 or j_idx >= len(joint_names):
                    continue
                j_name = joint_names[j_idx]
                vg = groups_by_name.get(j_name)
                if vg is None:
                    vg = obj.vertex_groups.new(name=j_name)
                    groups_by_name[j_name] = vg
                vg.add((v_idx,), float(w), "REPLACE")

    # Blend shapes imported as Shape Keys named from DefinitionReader
    if options.import_blend_shapes and reader.getBlendShapeTargetCount(mesh_idx) > 0:
        obj.shape_key_add(name="Basis", from_mix=False)
        target_count = reader.getBlendShapeTargetCount(mesh_idx)
        for t_idx in range(target_count):
            ch_idx = reader.getBlendShapeChannelIndex(mesh_idx, t_idx)
            ch_name = reader.getBlendShapeChannelName(ch_idx)
            v_ids = np.asarray(reader.getBlendShapeTargetVertexIndices(mesh_idx, t_idx), dtype=np.int64)
            sk = obj.shape_key_add(name=ch_name, from_mix=False)
            sk.value = 0.0
            if v_ids.size == 0:
                continue
            dxs = reader.getBlendShapeTargetDeltaXs(mesh_idx, t_idx)
            dys = reader.getBlendShapeTargetDeltaYs(mesh_idx, t_idx)
            dzs = reader.getBlendShapeTargetDeltaZs(mesh_idx, t_idx)
            deltas_dna = np.column_stack((dxs, dys, dzs)).astype(np.float64)
            deltas_bl = (deltas_dna @ spec.basis_np.T) * spec.unit_scale
            coords = verts_bl.copy()
            coords[v_ids] += deltas_bl
            sk.data.foreach_set("co", coords.astype(np.float32).ravel())

    if arm_obj is not None:
        mod = obj.modifiers.new(name="RigLogic_Armature", type="ARMATURE")
        mod.object = arm_obj
        obj.parent = arm_obj

    return obj


def import_dna_to_scene(context, dna_path: str, options: ImportOptions) -> dict[str, Any]:
    """Import DNA into a new collection. Never modifies the source .dna file."""
    with DNADocument(dna_path) as doc:
        r = doc.reader
        d = doc.dna
        lod_count = r.getLODCount()
        if options.lod < 0 or options.lod >= lod_count:
            raise ValueError(f"LOD {options.lod} out of range (available: 0..{max(lod_count - 1, 0)})")

        spec = build_conversion_spec(r, d)
        rig_name = r.getName() or "RigLogicCharacter"
        coll = _get_or_create_collection(f"RL_{rig_name}_LOD{options.lod}", context)

        joint_names = [r.getJointName(i) for i in range(r.getJointCount())]
        arm_obj = None
        if options.import_armature and joint_names:
            arm_obj = _build_armature(
                context, coll, r, spec, rig_name, options.lod, options.bone_length
            )

        imported_meshes: list[str] = []
        if options.import_meshes:
            mesh_indices = list(r.getMeshIndicesForLOD(options.lod))
            for mesh_idx in mesh_indices:
                mesh_obj = _build_mesh_object(
                    coll, r, spec, mesh_idx, joint_names, arm_obj, options
                )
                imported_meshes.append(mesh_obj.name)

        if arm_obj is not None:
            arm_obj["rl_dna_path"] = doc.filepath
            arm_obj["rl_lod"] = int(options.lod)
            arm_obj["rl_name"] = rig_name
            arm_obj["rl_format"] = f"{r.getFileFormatGeneration()}.{r.getFileFormatVersion()}"
            arm_obj["rl_mesh_names_json"] = json.dumps(imported_meshes)
            arm_obj["rl_joint_names_json"] = json.dumps(joint_names)

        return {
            "collection": coll.name,
            "armature": arm_obj.name if arm_obj is not None else None,
            "meshes": imported_meshes,
            "joint_count": len(joint_names),
            "lod": options.lod,
            "format": f"{r.getFileFormatGeneration()}.{r.getFileFormatVersion()}",
            "translation_unit": spec.translation_unit_name,
            "rotation_unit": spec.rotation_unit_name,
            "coordinate_system": spec.coord_sys_name,
            "flip_winding": spec.flip_winding,
        }