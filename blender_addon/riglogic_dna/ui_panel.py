"""Blender 3D Viewport N-Panel UI for RigLogic / DNA (UE 5.9 / DNA 2.8)."""

from __future__ import annotations

import bpy

from . import riglogic_runtime


def _active_rig_armature(context) -> bpy.types.Object | None:
    obj = context.view_layer.objects.active
    if obj is not None and obj.type == "ARMATURE":
        return obj
    return None


class RIGLOGIC_PT_dna_import(bpy.types.Panel):
    bl_label = "DNA Importer (UE 5.9)"
    bl_idname = "RIGLOGIC_PT_dna_import"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props

        row = layout.row(align=True)
        row.prop(props, "dna_path", text="")
        row.operator("riglogic.inspect_dna", text="", icon="FILE_REFRESH")

        if props.meta_loaded:
            box = layout.box()
            col = box.column(align=True)
            col.label(text=f"Name: {props.meta_name}", icon="INFO")
            col.label(text=f"DNA Format: {props.meta_format}")
            col.label(text=f"Units: {props.meta_translation_unit} / {props.meta_rotation_unit}")
            col.label(text=f"Axes: {props.meta_coord_sys}")
            col.label(text=f"Rot: {props.meta_rot_seq}  Sign: {props.meta_rot_sign}  Wind: {props.meta_winding}")
            col.label(
                text=f"LODs: {props.meta_lod_count}  Joints: {props.meta_joint_count}  Meshes: {props.meta_mesh_count}"
            )
            col.label(
                text=f"GUI: {props.meta_gui_count}  Raw: {props.meta_raw_count}  BS: {props.meta_bs_count}"
            )

        opt_box = layout.box()
        opt_box.label(text="Import Options", icon="IMPORT")
        opt_box.prop(props, "import_lod")
        opt_box.prop(props, "bone_length")

        grid = opt_box.grid_flow(columns=2, align=True)
        grid.prop(props, "import_armature")
        grid.prop(props, "import_meshes")
        grid.prop(props, "import_uvs")
        grid.prop(props, "import_normals")
        grid.prop(props, "import_skin_weights")
        grid.prop(props, "import_blend_shapes")

        layout.operator("riglogic.import_dna", text="Import DNA (Read-Only)", icon="IMPORT")


class RIGLOGIC_PT_rig_eval(bpy.types.Panel):
    bl_label = "RigLogic Live Evaluation"
    bl_idname = "RIGLOGIC_PT_rig_eval"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props
        arm_obj = _active_rig_armature(context)

        if arm_obj is None:
            layout.label(text="Select an imported RigLogic Armature.", icon="ARMATURE_DATA")
            return

        sess = riglogic_runtime.get_session(arm_obj.name)
        row = layout.row(align=True)
        row.operator("riglogic.load_session", text="Load / Reload", icon="PLAY" if sess is None else "FILE_REFRESH")
        if sess is not None:
            row.operator("riglogic.unload_session", text="Unload", icon="CANCEL")

        if sess is None:
            dna_hint = arm_obj.get("rl_dna_path", "")
            if dna_hint:
                layout.label(text=f"Ready: {arm_obj.name} (LOD {arm_obj.get('rl_lod', 0)})", icon="CHECKMARK")
            else:
                layout.label(text="No rl_dna_path on armature; uses panel path.", icon="INFO")
            return

        box = layout.box()
        box.label(
            text=f"{sess.armature_name} | LOD {sess.lod} | stride {sess.joint_stride}",
            icon="OUTLINER_OB_ARMATURE",
        )
        box.prop(props, "control_mode", expand=True)
        box.prop(props, "auto_evaluate")

        btn_row = box.row(align=True)
        btn_row.operator("riglogic.evaluate", text="Evaluate Now", icon="ANIM")
        btn_row.operator("riglogic.reset_controls", text="Reset Neutral", icon="LOOP_BACK")

        filter_row = layout.row(align=True)
        filter_row.prop(props, "control_filter", text="", icon="VIEWZOOM")
        layout.prop(props, "control_page")

        filt = props.control_filter.strip().lower()
        matching = [
            (idx, item)
            for idx, item in enumerate(props.controls)
            if not filt or filt in item.name.lower()
        ]
        page_size = max(1, props.control_page_size)
        total_pages = max(1, (len(matching) + page_size - 1) // page_size)
        page = max(0, min(props.control_page, total_pages - 1))
        start = page * page_size
        end = start + page_size

        layout.label(text=f"Controls: {len(matching)} matched (page {page + 1}/{total_pages})")
        col = layout.column(align=True)
        for _idx, item in matching[start:end]:
            col.prop(item, "value", text=item.name, slider=True)


CLASSES = (
    RIGLOGIC_PT_dna_import,
    RIGLOGIC_PT_rig_eval,
)