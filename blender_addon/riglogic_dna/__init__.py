"""Blender 5.3 add-on: MHC Creator workspace, DNA import, RigLogic, UE 5.9 headless conform."""

from __future__ import annotations

bl_info = {
    "name": "MHC Creator (RigLogic & DNA)",
    "author": "Custom_OpenRigLogic",
    "version": (0, 3, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar (N) > RigLogic | Workspace: MHC Creator",
    "description": "MHC Creator workspace, read-only Head/Body DNA importer (UE 5.9), live RigLogic, and headless UE 5.9 conform bridge",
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

from . import dna_loader, mesh_builder, riglogic_runtime, ue_conform_bridge, ui_panel, workspace_setup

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
    ue_conform_mode: EnumProperty(
        name="Conform Mode",
        items=[
            ("BODY_ONLY", "Body Only", "Conform body topology without portrait landmark tracking"),
            ("COMBINED", "Combined", "Render front portrait PNG and conform combined body + face"),
        ],
        default="BODY_ONLY",
    )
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
    bl_description = "Create or switch to the MHC Creator workspace with MetaHuman viewport settings"

    def execute(self, context):
        ws, tuned = workspace_setup.open_or_create_mhc_workspace(context)
        self.report({"INFO"}, f"Workspace '{ws.name}' ready ({tuned} viewport(s) tuned)")
        return {"FINISHED"}


class RIGLOGIC_OT_apply_viewport_preset(bpy.types.Operator):
    bl_idname = "riglogic.apply_viewport_preset"
    bl_label = "Apply MetaHuman Viewport Preset"
    bl_description = "Apply 65mm lens, tight clipping, studio cavity shading, and clean overlays"

    def execute(self, context):
        ws = context.window.workspace if context.window is not None else None
        tuned = workspace_setup.apply_preset_to_workspace(ws, window=context.window) if ws is not None else 0
        self.report({"INFO"}, f"Applied MetaHuman preset to {tuned} viewport(s)")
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


class RIGLOGIC_OT_ue_conform_match(bpy.types.Operator):
    bl_idname = "riglogic.ue_conform_match"
    bl_label = "Match Selected Mesh to MetaHuman (UE 5.9)"
    bl_description = "Run UE 5.9 UnrealEditor-Cmd.exe headlessly to conform and export versioned DNA files"

    def execute(self, context):
        props = context.scene.riglogic_props
        mesh_obj = context.view_layer.objects.active
        if mesh_obj is None or mesh_obj.type != "MESH":
            self.report({"ERROR"}, "Select a Mesh object.")
            return {"CANCELLED"}
        try:
            res = ue_conform_bridge.run_ue_conform(
                context=context,
                mesh_obj=mesh_obj,
                ue_cmd_exe=bpy.path.abspath(props.ue_cmd_exe),
                uproject_path=bpy.path.abspath(props.ue_uproject),
                output_root=bpy.path.abspath(props.ue_conform_output_dir),
                asset_name=props.ue_conform_name,
                mode=props.ue_conform_mode,
                keep_ue_asset=props.ue_conform_keep_asset,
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
        self.report({"INFO"}, f"UE 5.9 conform done: {res['output_dir']}")
        return {"FINISHED"}


CLASSES = (
    RL_ControlItem,
    RL_SceneProps,
    RIGLOGIC_OT_open_mhc_workspace,
    RIGLOGIC_OT_apply_viewport_preset,
    RIGLOGIC_OT_inspect_head,
    RIGLOGIC_OT_inspect_body,
    RIGLOGIC_OT_import_head,
    RIGLOGIC_OT_import_body,
    RIGLOGIC_OT_import_both,
    RIGLOGIC_OT_load_session,
    RIGLOGIC_OT_unload_session,
    RIGLOGIC_OT_evaluate,
    RIGLOGIC_OT_reset_controls,
    RIGLOGIC_OT_ue_conform_match,
) + ui_panel.CLASSES


def register():
    dna_loader.ensure_lib_path()
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.riglogic_props = bpy.props.PointerProperty(type=RL_SceneProps)


def unregister():
    riglogic_runtime.unload_all_sessions()
    if hasattr(bpy.types.Scene, "riglogic_props"):
        del bpy.types.Scene.riglogic_props
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)