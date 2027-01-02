"""Headless verification in Blender 5.3.0 against real UE 5.9 MHC_Queen Head + Body DNA."""

import hashlib
import os
import sys
import time

import bpy
from mathutils import Matrix

sys.path.insert(0, r"C:\Repositories\Custom_OpenRigLogic\blender_addon")
import riglogic_dna  # noqa: E402
from riglogic_dna import dna_loader, riglogic_runtime  # noqa: E402

HEAD_DNA = r"C:\Users\azizh\OneDrive\Belgeler\Blender Projects\MHC\MHC_Queen\head.dna"
BODY_DNA = r"C:\Users\azizh\OneDrive\Belgeler\Blender Projects\MHC\MHC_Queen\body.dna"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


assert os.path.isfile(HEAD_DNA) and os.path.isfile(BODY_DNA), "MHC_Queen DNA files not found"
h_before = sha256_file(HEAD_DNA)
b_before = sha256_file(BODY_DNA)

riglogic_dna.register()
try:
    props = bpy.context.scene.riglogic_props
    props.head_dna_path = HEAD_DNA
    props.body_dna_path = ""
    props.head_lod = 0
    props.body_lod = 0
    props.attach_head_to_body = True

    # Inspect head should auto-fill sibling body.dna
    assert bpy.ops.riglogic.inspect_head() == {"FINISHED"}
    assert os.path.abspath(props.body_dna_path) == os.path.abspath(BODY_DNA)
    assert bpy.ops.riglogic.inspect_body() == {"FINISHED"}
    print("HEAD_META:", props.head_meta_format, props.head_meta_coord_sys, "LODs:", props.head_meta_lod_count, "GUI:", props.head_meta_gui_count, "Raw:", props.head_meta_raw_count)
    print("BODY_META:", props.body_meta_format, props.body_meta_coord_sys, "LODs:", props.body_meta_lod_count, "GUI:", props.body_meta_gui_count, "Raw:", props.body_meta_raw_count)

    t0 = time.perf_counter()
    assert bpy.ops.riglogic.import_both() == {"FINISHED"}
    print(f"IMPORT_BOTH_SEC: {time.perf_counter() - t0:.2f}")

    head_arm = bpy.data.objects["MHC_Queen_Head_LOD0"]
    body_arm = bpy.data.objects["MHC_Queen_Body_LOD0"]
    print("COLLECTION_OBJECTS:", len(bpy.data.collections["RL_MHC_Queen"].objects))

    # Orientation proof: anatomical left (+X), det = +1.0, flip_winding = False
    cl = body_arm.data.bones["clavicle_l"].head_local
    cr = body_arm.data.bones["clavicle_r"].head_local
    hd = body_arm.data.bones["head"].head_local
    print("BODY_CLAV_L:", tuple(round(v, 5) for v in cl))
    print("BODY_CLAV_R:", tuple(round(v, 5) for v in cr))
    print("BODY_HEAD:", tuple(round(v, 5) for v in hd))
    assert cl.x > 0.0 and cr.x < 0.0, f"Unexpected L/R sign: cl={cl}, cr={cr}"

    with dna_loader.DNADocument(HEAD_DNA) as doc:
        spec = dna_loader.build_conversion_spec(doc.reader, doc.dna)
        print("HEAD_SPEC:", "det=", spec.basis_det, "flip_winding=", spec.flip_winding)
        assert abs(spec.basis_det - 1.0) < 1e-6 and not spec.flip_winding

    # Attachment check
    c = head_arm.pose.bones["spine_04"].constraints.get("RL_AttachToBody")
    assert c is not None and c.target == body_arm and c.subtarget == "spine_04"
    print("ATTACH_CONSTRAINT_OK:", c.name, "->", c.target.name, c.subtarget)

    # Child mesh auto-resolves parent armature
    head_mesh = bpy.data.objects["head_lod0_mesh"]
    bpy.context.view_layer.objects.active = head_mesh
    assert riglogic_runtime.resolve_rig_armature(bpy.context) == head_arm

    # Head RigLogic session (GUI mode)
    assert bpy.ops.riglogic.load_session() == {"FINISHED"}
    h_sess = riglogic_runtime.get_session(head_arm.name)
    assert props.control_mode == "GUI"
    h_stats = riglogic_runtime.evaluate(head_arm, h_sess, "GUI")
    h_err = max(
        abs(pb.matrix_basis[r][col] - Matrix.Identity(4)[r][col])
        for pb in head_arm.pose.bones for r in range(4) for col in range(4)
    )
    print("HEAD_NEUTRAL_ERR:", round(h_err, 7), "STATS:", h_stats)
    assert h_err < 1e-4

    # Body RigLogic session (auto-switches to RAW because gui_control_count == 0)
    bpy.context.view_layer.objects.active = body_arm
    assert bpy.ops.riglogic.load_session() == {"FINISHED"}
    b_sess = riglogic_runtime.get_session(body_arm.name)
    assert props.control_mode == "RAW"
    b_stats = riglogic_runtime.evaluate(body_arm, b_sess, "RAW")
    b_err = max(
        abs(pb.matrix_basis[r][col] - Matrix.Identity(4)[r][col])
        for pb in body_arm.pose.bones for r in range(4) for col in range(4)
    )
    print("BODY_NEUTRAL_ERR:", round(b_err, 7), "STATS:", b_stats)
    assert b_err < 1e-4

    # Read-only hash proof on both source files
    assert sha256_file(HEAD_DNA) == h_before
    assert sha256_file(BODY_DNA) == b_before
    print("DNA_READONLY_HASH_OK: True")
    print("VERIFY_HEAD_BODY_PASS")
finally:
    riglogic_dna.unregister()