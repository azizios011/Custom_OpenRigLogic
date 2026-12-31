"""Blender 5.3 add-on: MHC Creator workspace, DNA import, RigLogic, landmarks, UE 5.9 conform."""

from __future__ import annotations

bl_info = {
    "name": "MHC Creator (RigLogic & DNA)",
    "author": "Custom_OpenRigLogic",
    "version": (0, 4, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar (N) > RigLogic | Workspace: MHC Creator",
    "description": "MHC Creator workspace, Head/Body DNA importer (UE 5.9), live RigLogic, custom-mesh body landmarks & headless UE conform",
    "category": "Import-Export",
}

import os

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)
from bpy_extras.io_utils import ImportHelper

from . import (
    body_landmarks,
    dna_loader,
    mesh_builder,
    mesh_fitter,
    riglogic_runtime,
    ue_conform_bridge,
    ui_panel,
    workspace_setup,
)

_SUPPRESS_CALLBACK = False


def _effective_mode(props, sess) -> str:
    if sess.ri.getGUIControlCount() == 0:
        return "RAW"
    return props.control_mode


def _on_control_value_update(self, context):
    if _SUPPRESS_CALLBACK:
        return
    props = context.scene.riglogic_props
    arm_obj = riglogic_runtime.resolve_rig_armature(context)
    if arm_obj is None:
        return
    sess = riglogic_runtime.get_session(arm_obj.name)
    if sess is None:
        return
    mode = _effective_mode(props, sess)
    if mode == "GUI":
        if 0 <= self.index < sess.ri.getGUIControlCount():
            sess.ri.setGUIControl(self.index, float(self.value))
    else:
        if 0 <= self.index < sess.ri.getRawControlCount():
            sess.ri.setRawControl(self.index, float(self.value))
    if props.auto_evaluate:
        riglogic_runtime.evaluate(arm_obj, sess, mode)


def _populate_control_items(props, sess) -> None:
    global _SUPPRESS_CALLBACK
    _SUPPRESS_CALLBACK = True
    try:
        mode = _effective_mode(props, sess)
        if mode == "RAW" and props.control_mode != "RAW":
            props.control_mode = "RAW"
        props.controls.clear()
        if mode == "GUI":
            names = sess.gui_control_names
            count = sess.ri.getGUIControlCount()
            getter = sess.ri.getGUIControl
        else:
            names = sess.raw_control_names
            count = sess.ri.getRawControlCount()
            getter = sess.ri.getRawControl

        for i in range(min(count, len(names))):
            item = props.controls.add()
            item.index = i
            item.name = names[i]
            item.value = float(getter(i))
        props.control_page = 0
    finally:
        _SUPPRESS_CALLBACK = False


def _on_control_mode_update(self, context):
    if _SUPPRESS_CALLBACK:
        return
    arm_obj = riglogic_runtime.resolve_rig_armature(context)
    if arm_obj is None:
        return
    sess = riglogic_runtime.get_session(arm_obj.name)
    if sess is not None:
        _populate_control_items(self, sess)


def _store_metadata(props, prefix: str, meta: dict) -> None:
    setattr(props, f"{prefix}_meta_loaded", True)
    setattr(props, f"{prefix}_meta_name", str(meta["name"]))
    setattr(props, f"{prefix}_meta_format", str(meta["format"]))
    setattr(props, f"{prefix}_meta_translation_unit", str(meta["translation_unit"]))
    setattr(props, f"{prefix}_meta_rotation_unit", str(meta["rotation_unit"]))
    setattr(props, f"{prefix}_meta_coord_sys", str(meta["coordinate_system"]))
    setattr(props, f"{prefix}_meta_rot_seq", str(meta["rotation_sequence"]))
    setattr(props, f"{prefix}_meta_rot_sign", str(meta["rotation_sign"]))
    setattr(props, f"{prefix}_meta_winding", str(meta["face_winding"]))
    setattr(props, f"{prefix}_meta_lod_count", int(meta["lod_count"]))
    setattr(props, f"{prefix}_meta_joint_count", int(meta["joint_count"]))
    setattr(props, f"{prefix}_meta_mesh_count", int(meta["mesh_count"]))
    setattr(props, f"{prefix}_meta_gui_count", int(meta["gui_control_count"]))
    setattr(props, f"{prefix}_meta_raw_count", int(meta["raw_control_count"]))
    setattr(props, f"{prefix}_meta_bs_count", int(meta["blend_shape_channel_count"]))


def _autofill_sibling(props, picked_path: str, sibling_attr: str, sibling_filename: str) -> None:
    if getattr(props, sibling_attr):
        return
    candidate = os.path.join(os.path.dirname(os.path.abspath(picked_path)), sibling_filename)
    if os.path.isfile(candidate):
        setattr(props, sibling_attr, candidate)


def _make_import_options(props, role: str, lod: int) -> mesh_builder.ImportOptions:
    return mesh_builder.ImportOptions(
        lod=lod,
        role=role,
        import_armature=props.import_armature,
        import_meshes=props.import_meshes,
        import_uvs=props.import_uvs,
        import_normals=props.import_normals,
        import_skin_weights=props.import_skin_weights,
        import_blend_shapes=props.import_blend_shapes,
        bone_length=props.bone_length,
    )


def _on_overlay_toggle(self, context):
    for area in context.screen.areas if context.screen else ():
        if area.type == "VIEW_3D":
            area.tag_redraw()


class RL_ControlItem(bpy.types.PropertyGroup):
    index: IntProperty(default=0)
    name: StringProperty(default="")
    value: FloatProperty(
        name="Value",
        default=0.0,
        min=-1.0,
        max=1.0,
        soft_min=-1.0,
        soft_max=1.0,
        update=_on_control_value_update,
    )


class RL_SceneProps(bpy.types.PropertyGroup):
    show_importer_when_nonempty: BoolProperty(
        name="Show DNA Importer",
        default=False,
        description="In MHC Creator workspace, DNA Importer auto-shows when empty; toggle to reopen when objects exist",
    )
    custom_mesh_body_only: BoolProperty(
        name="Body Only",
        default=True,
        description="Run body-only conform & adjust DNA head onto the fitted body",
    )
    keep_dna_height: BoolProperty(
        name="Keep DNA Height",
        default=True,
        description="Normalize custom target height to source DNA height so the fitted mesh keeps DNA scale with custom proportions",
    )
    show_landmarks_overlay: BoolProperty(
        name="Show Landmarks Overlay",
        default=True,
        update=_on_overlay_toggle,
    )
    use_landmarks_in_solve: BoolProperty(
        name="Use Landmarks in UE Solve",
        default=True,
        description="Send detected/adjusted landmark positions as key_point_targets to UE 5.9",
    )
    surface_fit_strength: FloatProperty(
        name="Surface Fit",
        default=0.85,
        min=0.0,
        max=1.0,
        description="Project RBF-aligned body onto bulky target mesh surface (0 = landmarks only)",
    )
    surface_fit_smooth_passes: IntProperty(
        name="Smooth Passes",
        default=4,
        min=0,
        max=20,
        description="Volume-preserving Taubin smoothing iterations after surface projection",
    )
    surface_fit_strength: FloatProperty(
        name="Surface Fit",
        default=0.85,
        min=0.0,
        max=1.0,
        description="Project RBF-aligned body onto bulky target mesh surface (0 = landmarks only)",
    )
    surface_fit_smooth_passes: IntProperty(
        name="Smooth Passes",
        default=4,
        min=0,
        max=20,
        description="Volume-preserving Taubin smoothing iterations after surface projection",
    )

    head_dna_path: StringProperty(name="Head DNA", subtype="FILE_PATH", description="Read-only path to head.dna")
    body_dna_path: StringProperty(name="Body DNA", subtype="FILE_PATH", description="Read-only path to body.dna")
    head_lod: IntProperty(name="Head LOD", default=0, min=0, max=15)
    body_lod: IntProperty(name="Body LOD", default=0, min=0, max=15)
    bone_length: FloatProperty(name="Bone Length (m)", default=0.02, min=0.001, max=1.0)
    attach_head_to_body: BoolProperty(
        name="Attach Head to Body",
        default=True,
        description="Constrain Head root bone (e.g. spine_04) to matching Body bone by name",
    )
    import_armature: BoolProperty(name="Armature", default=True)
    import_meshes: BoolProperty(name="Meshes", default=True)
    import_uvs: BoolProperty(name="UVs", default=True)
    import_normals: BoolProperty(name="Normals", default=True)
    import_skin_weights: BoolProperty(name="Skin Weights", default=True)
    import_blend_shapes: BoolProperty(name="Shape Keys", default=True)

    head_meta_loaded: BoolProperty(default=False)
    head_meta_name: StringProperty(default="")
    head_meta_format: StringProperty(default="")
    head_meta_translation_unit: StringProperty(default="")
    head_meta_rotation_unit: StringProperty(default="")
    head_meta_coord_sys: StringProperty(default="")
    head_meta_rot_seq: StringProperty(default="")
    head_meta_rot_sign: StringProperty(default="")
    head_meta_winding: StringProperty(default="")
    head_meta_lod_count: IntProperty(default=0)
    head_meta_joint_count: IntProperty(default=0)
    head_meta_mesh_count: IntProperty(default=0)
    head_meta_gui_count: IntProperty(default=0)
    head_meta_raw_count: IntProperty(default=0)
    head_meta_bs_count: IntProperty(default=0)

    body_meta_loaded: BoolProperty(default=False)
    body_meta_name: StringProperty(default="")
    body_meta_format: StringProperty(default="")
    body_meta_translation_unit: StringProperty(default="")
    body_meta_rotation_unit: StringProperty(default="")
    body_meta_coord_sys: StringProperty(default="")
    body_meta_rot_seq: StringProperty(default="")
    body_meta_rot_sign: StringProperty(default="")
    body_meta_winding: StringProperty(default="")
    body_meta_lod_count: IntProperty(default=0)
    body_meta_joint_count: IntProperty(default=0)
    body_meta_mesh_count: IntProperty(default=0)
    body_meta_gui_count: IntProperty(default=0)
    body_meta_raw_count: IntProperty(default=0)
    body_meta_bs_count: IntProperty(default=0)

    control_mode: EnumProperty(
        name="Control Mode",
        items=[
            ("GUI", "GUI", "Drive GUI controls (mapped to Raw before calculate)"),
            ("RAW", "Raw", "Drive Raw controls directly"),
        ],
        default="GUI",
        update=_on_control_mode_update,
    )
    auto_evaluate: BoolProperty(name="Auto Evaluate", default=True)
    control_filter: StringProperty(name="Filter", default="")
    control_page: IntProperty(name="Page", default=0, min=0)
    control_page_size: IntProperty(name="Page Size", default=24, min=1, max=200)
    controls: CollectionProperty(type=RL_ControlItem)

    ue_cmd_exe: StringProperty(
        name="UnrealEditor-Cmd.exe",
        subtype="FILE_PATH",
        default=ue_conform_bridge.DEFAULT_UE_CMD,
    )
    ue_uproject: StringProperty(
        name="UE 5.9 Project",
        subtype="FILE_PATH",
        default=ue_conform_bridge.DEFAULT_UPROJECT,
    )
    ue_conform_output_dir: StringProperty(
        name="Output Root Folder",
        subtype="DIR_PATH",
        default=os.path.join(os.path.dirname(ue_conform_bridge.DEFAULT_UPROJECT), "Saved", "RLBridgeExports"),
    )
    ue_conform_name: StringProperty(name="Character Name", default="MatchedMH")
    ue_conform_keep_asset: BoolProperty(
        name="Keep UE Character Asset",
        default=False,
        description="If off, temporary assets under /Game/_RLBridgeTmp/ are deleted after export",
    )
    ue_conform_auto_import: BoolProperty(
        name="Auto-Import Exported DNA",
        default=True,
    )
    ue_conform_last_status: StringProperty(default="")


class RIGLOGIC_OT_open_mhc_workspace(bpy.types.Operator):
    bl_idname = "riglogic.open_mhc_workspace"
    bl_label = "Open MHC Creator Workspace"

    def execute(self, context):
        ws, tuned = workspace_setup.open_or_create_mhc_workspace(context)
        self.report({"INFO"}, f"Workspace '{ws.name}' ready ({tuned} viewport(s) tuned)")
        return {"FINISHED"}


class RIGLOGIC_OT_apply_viewport_preset(bpy.types.Operator):
    bl_idname = "riglogic.apply_viewport_preset"
    bl_label = "Apply MetaHuman Viewport Preset"

    def execute(self, context):
        ws = context.window.workspace if context.window is not None else None
        tuned = workspace_setup.apply_preset_to_workspace(ws, window=context.window) if ws is not None else 0
        self.report({"INFO"}, f"Applied MetaHuman preset to {tuned} viewport(s)")
        return {"FINISHED"}


CUSTOM_MESH_PREFIX = "CustomMesh_"
CUSTOM_MESH_COLLECTION = "RL_CustomMeshes"


def _next_consistent_custom_name() -> str:
    idx = 1
    while True:
        candidate = f"{CUSTOM_MESH_PREFIX}{idx:03d}"
        if candidate not in bpy.data.objects and f"{candidate}_Mesh" not in bpy.data.meshes:
            return candidate
        idx += 1


def _world_bbox(obj: bpy.types.Object):
    from mathutils import Vector

    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _place_custom_mesh_beside_existing(context, target: bpy.types.Object, exclude_objs: set[bpy.types.Object], gap: float = 0.35) -> str:
    """Rename target consistently, move into RL_CustomMeshes, and place beside existing meshes."""
    from mathutils import Vector

    name = _next_consistent_custom_name()
    target.name = name
    target.data.name = f"{name}_Mesh"

    coll = bpy.data.collections.get(CUSTOM_MESH_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(CUSTOM_MESH_COLLECTION)
        context.scene.collection.children.link(coll)
    for c in list(target.users_collection):
        c.objects.unlink(target)
    coll.objects.link(target)

    context.view_layer.update()
    ref_meshes = [
        o for o in context.scene.objects
        if o.type == "MESH" and o not in exclude_objs and o != target
    ]
    move_root = target
    while move_root.parent is not None:
        move_root = move_root.parent

    t_min_x, t_max_x, t_min_y, t_max_y, t_min_z, _t_max_z = _world_bbox(target)
    t_cx = 0.5 * (t_min_x + t_max_x)
    t_half_w = 0.5 * (t_max_x - t_min_x)
    t_cy = 0.5 * (t_min_y + t_max_y)

    # First compute offset that centers X/Y and seats feet at Z=0 (canonical UE origin)
    origin_shift = Vector((-t_cx, -t_cy, -t_min_z))
    if ref_meshes:
        ref_max_x = max(_world_bbox(o)[1] for o in ref_meshes)
        place_x = ref_max_x + gap + t_half_w
        display_shift = Vector((place_x - t_cx, -t_cy, -t_min_z))
    else:
        display_shift = origin_shift.copy()

    move_root.location += display_shift
    context.view_layer.update()

    # Store display offset relative to canonical UE origin (so FBX + keypoints stay centered in UE)
    rel_offset = display_shift - origin_shift
    target["rl_origin_offset"] = [float(rel_offset.x), float(rel_offset.y), float(rel_offset.z)]
    target["rl_is_custom_target"] = True
    return name


class RIGLOGIC_OT_import_custom_mesh(bpy.types.Operator, ImportHelper):
    bl_idname = "riglogic.import_custom_mesh"
    bl_label = "Import Custom Mesh"
    bl_description = "Import FBX / OBJ / GLB / glTF custom mesh next to MetaHuman with consistent naming and auto landmarks"
    filter_glob: StringProperty(default="*.fbx;*.obj;*.glb;*.gltf", options={"HIDDEN"})

    def execute(self, context):
        path = bpy.path.abspath(self.filepath)
        ext = os.path.splitext(path)[1].lower()
        before = set(bpy.data.objects)
        try:
            if ext == ".fbx":
                bpy.ops.import_scene.fbx(filepath=path)
            elif ext == ".obj":
                bpy.ops.wm.obj_import(filepath=path)
            elif ext in (".glb", ".gltf"):
                bpy.ops.import_scene.gltf(filepath=path)
            else:
                self.report({"ERROR"}, f"Unsupported mesh format: {ext}")
                return {"CANCELLED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Import failed: {exc}")
            return {"CANCELLED"}

        new_objs = {o for o in bpy.data.objects if o not in before}
        new_meshes = [o for o in new_objs if o.type == "MESH"]
        if not new_meshes:
            self.report({"ERROR"}, "No mesh objects were imported.")
            return {"CANCELLED"}

        target = max(new_meshes, key=lambda o: len(o.data.vertices))
        consistent_name = _place_custom_mesh_beside_existing(context, target, new_objs)
        target["rl_source_file"] = path

        bpy.ops.object.select_all(action="DESELECT")
        target.select_set(True)
        context.view_layer.objects.active = target

        props = context.scene.riglogic_props
        props.ue_conform_name = consistent_name
        lms = body_landmarks.detect_body_landmarks(target)
        n = body_landmarks.create_landmark_markers(context, lms, target.name)
        props.show_landmarks_overlay = True
        self.report({"INFO"}, f"Imported '{consistent_name}' ({len(target.data.vertices)} verts), detected {n} landmarks")
        return {"FINISHED"}


class RIGLOGIC_OT_detect_landmarks(bpy.types.Operator):
    bl_idname = "riglogic.detect_landmarks"
    bl_label = "Detect & Draw Landmarks"
    bl_description = "Detect anatomical body landmarks on the active Mesh and draw editable markers"

    def execute(self, context):
        obj = context.view_layer.objects.active
        if obj is None or obj.type != "MESH":
            self.report({"ERROR"}, "Select a Mesh object first.")
            return {"CANCELLED"}
        try:
            lms = body_landmarks.detect_body_landmarks(obj)
            n = body_landmarks.create_landmark_markers(context, lms, obj.name)
            context.scene.riglogic_props.show_landmarks_overlay = True
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        for area in context.screen.areas if context.screen else ():
            if area.type == "VIEW_3D":
                area.tag_redraw()
        self.report({"INFO"}, f"Detected {n} body landmarks on '{obj.name}'")
        return {"FINISHED"}


class RIGLOGIC_OT_clear_landmarks(bpy.types.Operator):
    bl_idname = "riglogic.clear_landmarks"
    bl_label = "Clear Landmarks"

    def execute(self, context):
        removed = body_landmarks.clear_landmark_markers()
        for area in context.screen.areas if context.screen else ():
            if area.type == "VIEW_3D":
                area.tag_redraw()
        self.report({"INFO"}, f"Cleared {removed} landmark marker(s)")
        return {"FINISHED"}


class RIGLOGIC_OT_inspect_head(bpy.types.Operator):
    bl_idname = "riglogic.inspect_head"
    bl_label = "Inspect Head DNA"

    def execute(self, context):
        props = context.scene.riglogic_props
        path = bpy.path.abspath(props.head_dna_path)
        try:
            meta = dna_loader.extract_metadata(path)
            _store_metadata(props, "head", meta)
            _autofill_sibling(props, path, "body_dna_path", "body.dna")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Head DNA {meta['format']}: {meta['lod_count']} LODs, {meta['joint_count']} joints")
        return {"FINISHED"}


class RIGLOGIC_OT_inspect_body(bpy.types.Operator):
    bl_idname = "riglogic.inspect_body"
    bl_label = "Inspect Body DNA"

    def execute(self, context):
        props = context.scene.riglogic_props
        path = bpy.path.abspath(props.body_dna_path)
        try:
            meta = dna_loader.extract_metadata(path)
            _store_metadata(props, "body", meta)
            _autofill_sibling(props, path, "head_dna_path", "head.dna")
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Body DNA {meta['format']}: {meta['lod_count']} LODs, {meta['joint_count']} joints")
        return {"FINISHED"}


class RIGLOGIC_OT_import_head(bpy.types.Operator):
    bl_idname = "riglogic.import_head"
    bl_label = "Import Head DNA"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.riglogic_props
        path = bpy.path.abspath(props.head_dna_path)
        try:
            res = mesh_builder.import_dna_to_scene(
                context, path, _make_import_options(props, "head", props.head_lod)
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported Head LOD {res['lod']} ({res['format']}): {res['joint_count']} joints, {len(res['meshes'])} meshes")
        return {"FINISHED"}


class RIGLOGIC_OT_import_body(bpy.types.Operator):
    bl_idname = "riglogic.import_body"
    bl_label = "Import Body DNA"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.riglogic_props
        path = bpy.path.abspath(props.body_dna_path)
        try:
            res = mesh_builder.import_dna_to_scene(
                context, path, _make_import_options(props, "body", props.body_lod)
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported Body LOD {res['lod']} ({res['format']}): {res['joint_count']} joints, {len(res['meshes'])} meshes")
        return {"FINISHED"}


class RIGLOGIC_OT_import_both(bpy.types.Operator):
    bl_idname = "riglogic.import_both"
    bl_label = "Import Head + Body DNA"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.riglogic_props
        head_path = bpy.path.abspath(props.head_dna_path)
        body_path = bpy.path.abspath(props.body_dna_path)
        try:
            res = mesh_builder.import_head_and_body(
                context,
                head_path,
                body_path,
                _make_import_options(props, "head", props.head_lod),
                _make_import_options(props, "body", props.body_lod),
                attach=props.attach_head_to_body,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        attached = ", ".join(res["attached_bones"]) or "none"
        self.report(
            {"INFO"},
            f"Imported {res['collection']} (Head {len(res['head']['meshes'])}m, Body {len(res['body']['meshes'])}m, attached: {attached})",
        )
        return {"FINISHED"}


class RIGLOGIC_OT_load_session(bpy.types.Operator):
    bl_idname = "riglogic.load_session"
    bl_label = "Load RigLogic Session"

    def execute(self, context):
        props = context.scene.riglogic_props
        arm_obj = riglogic_runtime.resolve_rig_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select a RigLogic Armature or child mesh.")
            return {"CANCELLED"}
        try:
            sess = riglogic_runtime.load_session(arm_obj)
            _populate_control_items(props, sess)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"RigLogic ready for {arm_obj.name} (LOD {sess.lod}, mode {_effective_mode(props, sess)})")
        return {"FINISHED"}


class RIGLOGIC_OT_unload_session(bpy.types.Operator):
    bl_idname = "riglogic.unload_session"
    bl_label = "Unload RigLogic Session"

    def execute(self, context):
        arm_obj = riglogic_runtime.resolve_rig_armature(context)
        if arm_obj is not None:
            riglogic_runtime.unload_session(arm_obj.name)
            context.scene.riglogic_props.controls.clear()
        return {"FINISHED"}


class RIGLOGIC_OT_evaluate(bpy.types.Operator):
    bl_idname = "riglogic.evaluate"
    bl_label = "Evaluate RigLogic"

    def execute(self, context):
        props = context.scene.riglogic_props
        arm_obj = riglogic_runtime.resolve_rig_armature(context)
        if arm_obj is None:
            self.report({"ERROR"}, "Select a RigLogic Armature or child mesh.")
            return {"CANCELLED"}
        sess = riglogic_runtime.get_session(arm_obj.name)
        if sess is None:
            self.report({"ERROR"}, "Load RigLogic session first.")
            return {"CANCELLED"}
        stats = riglogic_runtime.evaluate(arm_obj, sess, _effective_mode(props, sess))
        self.report({"INFO"}, f"Updated {stats['bones']} bones, {stats['shape_keys']} shape keys")
        return {"FINISHED"}


class RIGLOGIC_OT_reset_controls(bpy.types.Operator):
    bl_idname = "riglogic.reset_controls"
    bl_label = "Reset Neutral"

    def execute(self, context):
        props = context.scene.riglogic_props
        arm_obj = riglogic_runtime.resolve_rig_armature(context)
        if arm_obj is None:
            return {"CANCELLED"}
        sess = riglogic_runtime.get_session(arm_obj.name)
        if sess is None:
            return {"CANCELLED"}
        riglogic_runtime.reset_controls(sess)
        _populate_control_items(props, sess)
        riglogic_runtime.evaluate(arm_obj, sess, _effective_mode(props, sess))
        return {"FINISHED"}


class RIGLOGIC_OT_fit_dna_to_custom(bpy.types.Operator):
    bl_idname = "riglogic.fit_dna_to_custom"
    bl_label = "Create Adjusted DNA Mesh (Left)"
    bl_description = "Duplicate source DNA Body (+ adjusted DNA Head if Body Only) on the LEFT of MHC, warped to match CustomMesh"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.riglogic_props
        mesh_obj = context.view_layer.objects.active
        if mesh_obj is None or mesh_obj.type != "MESH":
            self.report({"ERROR"}, "Select a Custom Mesh object first.")
            return {"CANCELLED"}
        try:
            res = mesh_fitter.fit_dna_to_custom_mesh(
                context,
                mesh_obj,
                body_only=props.custom_mesh_body_only,
                keep_dna_height=props.keep_dna_height,
                surface_fit=props.surface_fit_strength,
                smooth_passes=props.surface_fit_smooth_passes,
                gap=0.35,
            )
            sf = res["surface_fit"]
            props.ue_conform_last_status = f"Fitted: avg {sf['mean_after_m']*1000:.1f}mm (was {sf['mean_before_m']*1000:.1f}mm)"
        except Exception as exc:
            props.ue_conform_last_status = f"Fit err: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report(
            {"INFO"},
            f"Created {res['collection']} ({res['fitted_body_verts']} body verts, {res['fitted_head_meshes']} head meshes)",
        )
        return {"FINISHED"}


class RIGLOGIC_OT_ue_conform_match(bpy.types.Operator):
    bl_idname = "riglogic.ue_conform_match"
    bl_label = "Match Selected Mesh to MetaHuman (UE 5.9)"

    def execute(self, context):
        props = context.scene.riglogic_props
        mesh_obj = context.view_layer.objects.active
        if mesh_obj is None or mesh_obj.type != "MESH":
            self.report({"ERROR"}, "Select a Mesh object.")
            return {"CANCELLED"}

        mode = "BODY_ONLY" if props.custom_mesh_body_only else "COMBINED"
        kp_targets = None
        if props.use_landmarks_in_solve:
            lms = body_landmarks.get_active_landmarks()
            if not lms:
                lms = body_landmarks.detect_body_landmarks(mesh_obj)
                body_landmarks.create_landmark_markers(context, lms, mesh_obj.name)
            origin_offset = ue_conform_bridge.get_origin_offset(mesh_obj)
            kp_targets = body_landmarks.build_ue_key_point_targets(
                lms, lambda p: ue_conform_bridge._blender_pos_m_to_ue_cm(p - origin_offset)
            )

        try:
            res = ue_conform_bridge.run_ue_conform(
                context=context,
                mesh_obj=mesh_obj,
                ue_cmd_exe=bpy.path.abspath(props.ue_cmd_exe),
                uproject_path=bpy.path.abspath(props.ue_uproject),
                output_root=bpy.path.abspath(props.ue_conform_output_dir),
                asset_name=props.ue_conform_name,
                mode=mode,
                keep_ue_asset=props.ue_conform_keep_asset,
                key_point_targets=kp_targets,
            )
            props.ue_conform_last_status = f"Exported: {os.path.basename(res['output_dir'])}"
            if res.get("head_dna"):
                props.head_dna_path = res["head_dna"]
            if res.get("body_dna"):
                props.body_dna_path = res["body_dna"]
            if props.ue_conform_auto_import:
                if res.get("head_dna") and res.get("body_dna"):
                    mesh_builder.import_head_and_body(
                        context,
                        res["head_dna"],
                        res["body_dna"],
                        _make_import_options(props, "head", props.head_lod),
                        _make_import_options(props, "body", props.body_lod),
                        attach=props.attach_head_to_body,
                    )
                elif res.get("body_dna"):
                    mesh_builder.import_dna_to_scene(
                        context,
                        res["body_dna"],
                        _make_import_options(props, "body", props.body_lod),
                    )
                elif res.get("posed_dna"):
                    mesh_builder.import_dna_to_scene(
                        context,
                        res["posed_dna"],
                        _make_import_options(props, "body", 0),
                    )
        except Exception as exc:
            props.ue_conform_last_status = f"Error: {exc}"
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"UE 5.9 conform done ({mode}): {res['output_dir']}")
        return {"FINISHED"}


CLASSES = (
    RL_ControlItem,
    RL_SceneProps,
    RIGLOGIC_OT_open_mhc_workspace,
    RIGLOGIC_OT_apply_viewport_preset,
    RIGLOGIC_OT_import_custom_mesh,
    RIGLOGIC_OT_detect_landmarks,
    RIGLOGIC_OT_clear_landmarks,
    RIGLOGIC_OT_inspect_head,
    RIGLOGIC_OT_inspect_body,
    RIGLOGIC_OT_import_head,
    RIGLOGIC_OT_import_body,
    RIGLOGIC_OT_import_both,
    RIGLOGIC_OT_load_session,
    RIGLOGIC_OT_unload_session,
    RIGLOGIC_OT_evaluate,
    RIGLOGIC_OT_reset_controls,
    RIGLOGIC_OT_fit_dna_to_custom,
    RIGLOGIC_OT_ue_conform_match,
) + ui_panel.CLASSES


def register():
    dna_loader.ensure_lib_path()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.riglogic_props = bpy.props.PointerProperty(type=RL_SceneProps)
    body_landmarks.register_draw_handler()


def unregister():
    body_landmarks.unregister_draw_handler()
    riglogic_runtime.unload_all_sessions()
    if hasattr(bpy.types.Scene, "riglogic_props"):
        del bpy.types.Scene.riglogic_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)