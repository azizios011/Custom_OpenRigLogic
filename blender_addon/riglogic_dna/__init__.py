"""Blender 5.3 add-on for MetaHuman DNA import & RigLogic runtime evaluation."""

from __future__ import annotations

bl_info = {
    "name": "RigLogic DNA Importer & Evaluator",
    "author": "Custom_OpenRigLogic",
    "version": (0, 1, 0),
    "blender": (5, 3, 0),
    "location": "View3D > Sidebar (N) > RigLogic",
    "description": "Read-only MetaHuman DNA importer (UE 5.9 / DNA 2.8) and live RigLogic evaluator",
    "category": "Import-Export",
}

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)

from . import dna_loader, mesh_builder, riglogic_runtime, ui_panel

_SUPPRESS_CALLBACK = False


def _on_control_value_update(self, context):
    if _SUPPRESS_CALLBACK:
        return
    props = context.scene.riglogic_props
    arm_obj = context.view_layer.objects.active
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return
    sess = riglogic_runtime.get_session(arm_obj.name)
    if sess is None:
        return
    if props.control_mode == "GUI":
        if 0 <= self.index < sess.ri.getGUIControlCount():
            sess.ri.setGUIControl(self.index, float(self.value))
    else:
        if 0 <= self.index < sess.ri.getRawControlCount():
            sess.ri.setRawControl(self.index, float(self.value))
    if props.auto_evaluate:
        riglogic_runtime.evaluate(arm_obj, sess, props.control_mode)


def _populate_control_items(props, sess) -> None:
    global _SUPPRESS_CALLBACK
    _SUPPRESS_CALLBACK = True
    try:
        props.controls.clear()
        if props.control_mode == "GUI":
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
    arm_obj = context.view_layer.objects.active
    if arm_obj is None or arm_obj.type != "ARMATURE":
        return
    sess = riglogic_runtime.get_session(arm_obj.name)
    if sess is not None:
        _populate_control_items(self, sess)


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
    dna_path: StringProperty(
        name="DNA File",
        subtype="FILE_PATH",
        description="Read-only path to a MetaHuman .dna file",
    )
    import_lod: IntProperty(name="LOD", default=0, min=0, max=15)
    bone_length: FloatProperty(name="Bone Length (m)", default=0.02, min=0.001, max=1.0)
    import_armature: BoolProperty(name="Armature", default=True)
    import_meshes: BoolProperty(name="Meshes", default=True)
    import_uvs: BoolProperty(name="UVs", default=True)
    import_normals: BoolProperty(name="Normals", default=True)
    import_skin_weights: BoolProperty(name="Skin Weights", default=True)
    import_blend_shapes: BoolProperty(name="Shape Keys", default=True)

    meta_loaded: BoolProperty(default=False)
    meta_name: StringProperty(default="")
    meta_format: StringProperty(default="")
    meta_translation_unit: StringProperty(default="")
    meta_rotation_unit: StringProperty(default="")
    meta_coord_sys: StringProperty(default="")
    meta_rot_seq: StringProperty(default="")
    meta_rot_sign: StringProperty(default="")
    meta_winding: StringProperty(default="")
    meta_lod_count: IntProperty(default=0)
    meta_joint_count: IntProperty(default=0)
    meta_mesh_count: IntProperty(default=0)
    meta_gui_count: IntProperty(default=0)
    meta_raw_count: IntProperty(default=0)
    meta_bs_count: IntProperty(default=0)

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


class RIGLOGIC_OT_inspect_dna(bpy.types.Operator):
    bl_idname = "riglogic.inspect_dna"
    bl_label = "Inspect DNA"
    bl_description = "Read DNA header/descriptor metadata (read-only)"

    def execute(self, context):
        props = context.scene.riglogic_props
        path = bpy.path.abspath(props.dna_path)
        try:
            meta = dna_loader.extract_metadata(path)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        props.meta_loaded = True
        props.meta_name = str(meta["name"])
        props.meta_format = str(meta["format"])
        props.meta_translation_unit = str(meta["translation_unit"])
        props.meta_rotation_unit = str(meta["rotation_unit"])
        props.meta_coord_sys = str(meta["coordinate_system"])
        props.meta_rot_seq = str(meta["rotation_sequence"])
        props.meta_rot_sign = str(meta["rotation_sign"])
        props.meta_winding = str(meta["face_winding"])
        props.meta_lod_count = int(meta["lod_count"])
        props.meta_joint_count = int(meta["joint_count"])
        props.meta_mesh_count = int(meta["mesh_count"])
        props.meta_gui_count = int(meta["gui_control_count"])
        props.meta_raw_count = int(meta["raw_control_count"])
        props.meta_bs_count = int(meta["blend_shape_channel_count"])
        self.report({"INFO"}, f"DNA {meta['format']}: {meta['name']} ({meta['lod_count']} LODs)")
        return {"FINISHED"}


class RIGLOGIC_OT_import_dna(bpy.types.Operator):
    bl_idname = "riglogic.import_dna"
    bl_label = "Import DNA"
    bl_description = "Import DNA armature, meshes, UVs, normals, skin weights, and shape keys"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props = context.scene.riglogic_props
        path = bpy.path.abspath(props.dna_path)
        opts = mesh_builder.ImportOptions(
            lod=props.import_lod,
            import_armature=props.import_armature,
            import_meshes=props.import_meshes,
            import_uvs=props.import_uvs,
            import_normals=props.import_normals,
            import_skin_weights=props.import_skin_weights,
            import_blend_shapes=props.import_blend_shapes,
            bone_length=props.bone_length,
        )
        try:
            res = mesh_builder.import_dna_to_scene(context, path, opts)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self.report(
            {"INFO"},
            f"Imported LOD {res['lod']} ({res['format']}): {res['joint_count']} joints, {len(res['meshes'])} meshes",
        )
        return {"FINISHED"}


class RIGLOGIC_OT_load_session(bpy.types.Operator):
    bl_idname = "riglogic.load_session"
    bl_label = "Load RigLogic Session"
    bl_description = "Initialize RigLogic runtime for the active armature"

    def execute(self, context):
        props = context.scene.riglogic_props
        arm_obj = context.view_layer.objects.active
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object.")
            return {"CANCELLED"}
        fallback_path = bpy.path.abspath(props.dna_path) if props.dna_path else None
        try:
            dna_path = str(arm_obj.get("rl_dna_path", "")) or fallback_path
            sess = riglogic_runtime.load_session(arm_obj, dna_path=dna_path)
            _populate_control_items(props, sess)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"RigLogic ready for {arm_obj.name} (LOD {sess.lod})")
        return {"FINISHED"}


class RIGLOGIC_OT_unload_session(bpy.types.Operator):
    bl_idname = "riglogic.unload_session"
    bl_label = "Unload RigLogic Session"

    def execute(self, context):
        arm_obj = context.view_layer.objects.active
        if arm_obj is not None:
            riglogic_runtime.unload_session(arm_obj.name)
            context.scene.riglogic_props.controls.clear()
        return {"FINISHED"}


class RIGLOGIC_OT_evaluate(bpy.types.Operator):
    bl_idname = "riglogic.evaluate"
    bl_label = "Evaluate RigLogic"

    def execute(self, context):
        props = context.scene.riglogic_props
        arm_obj = context.view_layer.objects.active
        if arm_obj is None or arm_obj.type != "ARMATURE":
            self.report({"ERROR"}, "Select an Armature object.")
            return {"CANCELLED"}
        sess = riglogic_runtime.get_session(arm_obj.name)
        if sess is None:
            self.report({"ERROR"}, "Load RigLogic session first.")
            return {"CANCELLED"}
        stats = riglogic_runtime.evaluate(arm_obj, sess, props.control_mode)
        self.report({"INFO"}, f"Updated {stats['bones']} bones, {stats['shape_keys']} shape keys")
        return {"FINISHED"}


class RIGLOGIC_OT_reset_controls(bpy.types.Operator):
    bl_idname = "riglogic.reset_controls"
    bl_label = "Reset Neutral"

    def execute(self, context):
        props = context.scene.riglogic_props
        arm_obj = context.view_layer.objects.active
        if arm_obj is None or arm_obj.type != "ARMATURE":
            return {"CANCELLED"}
        sess = riglogic_runtime.get_session(arm_obj.name)
        if sess is None:
            return {"CANCELLED"}
        riglogic_runtime.reset_controls(sess)
        _populate_control_items(props, sess)
        riglogic_runtime.evaluate(arm_obj, sess, props.control_mode)
        return {"FINISHED"}


CLASSES = (
    RL_ControlItem,
    RL_SceneProps,
    RIGLOGIC_OT_inspect_dna,
    RIGLOGIC_OT_import_dna,
    RIGLOGIC_OT_load_session,
    RIGLOGIC_OT_unload_session,
    RIGLOGIC_OT_evaluate,
    RIGLOGIC_OT_reset_controls,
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