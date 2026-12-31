"""End-to-end headless verification in Blender 5.3.0 against a synthetic DNA file."""

import hashlib
import os
import sys
import tempfile

import bpy
from mathutils import Matrix

ADDON_PARENT = r"C:\Repositories\Custom_OpenRigLogic\blender_addon"
sys.path.insert(0, ADDON_PARENT)

import riglogic_dna  # noqa: E402
from riglogic_dna import dna_loader, mesh_builder, riglogic_runtime  # noqa: E402

dna_mod = dna_loader.import_dna_module()
print("ROTATION_SIGN_ATTRS:", [n for n in dir(dna_mod.RotationSign) if not n.startswith("_")])
print("COORDSYS_ATTRS:", [n for n in dir(dna_mod.CoordinateSystem) if not n.startswith("_")])

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

riglogic_dna.register()
try:
    fd, tmp_dna = tempfile.mkstemp(suffix=".dna")
    os.close(fd)
    try:
        # Build a small valid Maya Y-up RH / cm / degrees DNA with joints, mesh, UVs, normals, skin, blend shape
        ws = dna_mod.FileStream(tmp_dna, dna_mod.FileStream.AccessMode_Write, dna_mod.FileStream.OpenMode_Binary)
        w = dna_mod.BinaryStreamWriter(ws)
        w.setName("verify_rig")
        w.setLODCount(1)
        w.setTranslationUnit(dna_mod.TranslationUnit_cm)
        w.setRotationUnit(dna_mod.RotationUnit_degrees)
        cs = dna_mod.CoordinateSystem(); cs.x = dna_mod.Direction_right; cs.y = dna_mod.Direction_up; cs.z = dna_mod.Direction_front; w.setCoordinateSystem(cs)
        w.setJointName(0, "root")
        w.setJointName(1, "head")
        w.setJointIndices(0, [0, 1])
        w.setLODJointMapping(0, 0)
        w.setJointHierarchy([0, 0])
        w.setNeutralJointTranslations([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
        w.setNeutralJointRotations([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

        w.setMeshName(0, "head_lod0_mesh")
        w.setMeshIndices(0, [0])
        w.setLODMeshMapping(0, 0)
        w.setVertexPositions(0, [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]])
        w.setVertexTextureCoordinates(0, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        w.setVertexNormals(0, [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
        w.setVertexLayouts(0, [[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        w.setFaceVertexLayoutIndices(0, 0, [0, 1, 2])
        w.setMaximumInfluencePerVertex(0, 1)
        w.setSkinWeightsValues(0, 0, [1.0])
        w.setSkinWeightsJointIndices(0, 0, [0])
        w.setSkinWeightsValues(0, 1, [1.0])
        w.setSkinWeightsJointIndices(0, 1, [1])
        w.setSkinWeightsValues(0, 2, [1.0])
        w.setSkinWeightsJointIndices(0, 2, [1])

        w.setBlendShapeChannelName(0, "smile")
        w.setBlendShapeChannelIndices(0, [0])
        w.setLODBlendShapeChannelMapping(0, 0)
        w.setBlendShapeChannelIndex(0, 0, 0)
        w.setBlendShapeTargetDeltas(0, 0, [[0.0, 1.0, 0.0]])
        w.setBlendShapeTargetVertexIndices(0, 0, [2])

        w.setRawControlName(0, "CTRL_smile")
        w.setJointRowCount(18)
        w.setJointColumnCount(1)
        w.setJointGroupJointIndices(0, [1])
        w.setJointGroupLODs(0, [1])
        w.setJointGroupInputIndices(0, [0])
        w.setJointGroupOutputIndices(0, [10])  # head.ty
        w.setJointGroupValues(0, [5.0])  # +5 cm on +Y (up -> Blender +Z = +0.05 m)

        w.setBlendShapeChannelLODs([1])
        w.setBlendShapeChannelInputIndices([0])
        w.setBlendShapeChannelOutputIndices([0])

        w.write()
        assert dna_mod.Status.isOk(), dna_mod.Status.get().message
        del w, ws

        hash_before = sha256_file(tmp_dna)

        props = bpy.context.scene.riglogic_props
        props.dna_path = tmp_dna
        assert bpy.ops.riglogic.inspect_dna() == {"FINISHED"}
        print("META_OK:", props.meta_format, props.meta_translation_unit, props.meta_coord_sys, "rot_sign:", props.meta_rot_sign, "winding:", props.meta_winding)

        assert bpy.ops.riglogic.import_dna() == {"FINISHED"}
        arm_obj = bpy.data.objects["verify_rig_LOD0"]
        mesh_obj = bpy.data.objects["head_lod0_mesh"]
        # Maya Y-up (0, 10, 0) cm -> Blender Z-up (0, 0, 0.10) m
        head_bone_pos = arm_obj.data.bones["head"].head_local
        print("HEAD_BONE_LOCAL:", tuple(round(v, 6) for v in head_bone_pos))
        assert (head_bone_pos - Matrix.Translation((0.0, 0.0, 0.10)).to_translation()).length < 1e-5
        assert "smile" in mesh_obj.data.shape_keys.key_blocks
        assert "head" in mesh_obj.vertex_groups
        assert "UVMap" in mesh_obj.data.uv_layers

        bpy.context.view_layer.objects.active = arm_obj
        assert bpy.ops.riglogic.load_session() == {"FINISHED"}
        sess = riglogic_runtime.get_session(arm_obj.name)

        # Neutral evaluation -> pose matrix_basis == identity
        stats_neutral = riglogic_runtime.evaluate(arm_obj, sess, "RAW")
        neutral_err = max(
            abs(arm_obj.pose.bones["head"].matrix_basis[r][c] - Matrix.Identity(4)[r][c])
            for r in range(4) for c in range(4)
        )
        print("NEUTRAL_BASIS_ERR:", neutral_err, "STATS:", stats_neutral)
        assert neutral_err < 1e-5

        # Drive raw control to 1.0 -> head moves +0.05m on Blender +Z, smile shape key = 1.0
        sess.ri.setRawControl(0, 1.0)
        stats_active = riglogic_runtime.evaluate(arm_obj, sess, "RAW")
        delta_pos = arm_obj.pose.bones["head"].matrix_basis.to_translation()
        smile_val = mesh_obj.data.shape_keys.key_blocks["smile"].value
        print("ACTIVE_HEAD_DELTA:", tuple(round(v, 6) for v in delta_pos), "SMILE:", smile_val, "STATS:", stats_active)
        assert abs(delta_pos.z - 0.05) < 1e-5
        assert abs(smile_val - 1.0) < 1e-5

        hash_after = sha256_file(tmp_dna)
        assert hash_before == hash_after, "Source DNA file was modified!"
        print("DNA_READONLY_HASH_OK:", hash_before == hash_after)
        print("VERIFY_ADDON_PASS")
    finally:
        if os.path.exists(tmp_dna):
            os.remove(tmp_dna)
finally:
    riglogic_dna.unregister()