"""Blender 3D Viewport N-Panel UI for MetaHuman Head + Body DNA & RigLogic (UE 5.9)."""

from __future__ import annotations

import bpy

from . import riglogic_runtime


def _draw_meta_box(layout, props, prefix: str, title: str):
    if not getattr(props, f"{prefix}_meta_loaded"):
        return
    box = layout.box()
    col = box.column(align=True)
    name = getattr(props, f"{prefix}_meta_name") or "(unnamed)"
    fmt = getattr(props, f"{prefix}_meta_format")
    col.label(text=f"{title}: {name} (DNA {fmt})", icon="INFO")
    col.label(
        text=f"Units: {getattr(props, f'{prefix}_meta_translation_unit')} / {getattr(props, f'{prefix}_meta_rotation_unit')} | {getattr(props, f'{prefix}_meta_coord_sys')}"
    )
    col.label(
        text=f"LODs: {getattr(props, f'{prefix}_meta_lod_count')} | Joints: {getattr(props, f'{prefix}_meta_joint_count')} | Meshes: {getattr(props, f'{prefix}_meta_mesh_count')}"
    )
    col.label(
        text=f"GUI: {getattr(props, f'{prefix}_meta_gui_count')} | Raw: {getattr(props, f'{prefix}_meta_raw_count')} | BS: {getattr(props, f'{prefix}_meta_bs_count')}"
    )


class RIGLOGIC_PT_dna_import(bpy.types.Panel):
    bl_label = "DNA Importer (UE 5.9)"
    bl_idname = "RIGLOGIC_PT_dna_import"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props

        # Head DNA
        head_box = layout.box()
        head_box.label(text="Head DNA", icon="USER")
        row = head_box.row(align=True)
        row.prop(props, "head_dna_path", text="")
        row.operator("riglogic.inspect_head", text="", icon="FILE_REFRESH")
        head_box.prop(props, "head_lod", text="Head LOD")
        _draw_meta_box(head_box, props, "head", "Head")

        # Body DNA
        body_box = layout.box()
        body_box.label(text="Body DNA", icon="ARMATURE_DATA")
        row = body_box.row(align=True)
        row.prop(props, "body_dna_path", text="")
        row.operator("riglogic.inspect_body", text="", icon="FILE_REFRESH")
        body_box.prop(props, "body_lod", text="Body LOD")
        _draw_meta_box(body_box, props, "body", "Body")

        # Shared import options
        opt_box = layout.box()
        opt_box.label(text="Import Options", icon="IMPORT")
        opt_box.prop(props, "bone_length")
        opt_box.prop(props, "attach_head_to_body")

        grid = opt_box.grid_flow(columns=2, align=True)
        grid.prop(props, "import_armature")
        grid.prop(props, "import_meshes")
        grid.prop(props, "import_uvs")
        grid.prop(props, "import_normals")
        grid.prop(props, "import_skin_weights")
        grid.prop(props, "import_blend_shapes")

        btn_row = layout.row(align=True)
        btn_row.operator("riglogic.import_head", text="Import Head", icon="USER")
        btn_row.operator("riglogic.import_body", text="Import Body", icon="ARMATURE_DATA")
        layout.operator("riglogic.import_both", text="Import Both (Head + Body)", icon="IMPORT")


class RIGLOGIC_PT_rig_eval(bpy.types.Panel):
    bl_label = "RigLogic Live Evaluation"
    bl_idname = "RIGLOGIC_PT_rig_eval"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props
        arm_obj = riglogic_runtime.resolve_rig_armature(context)

        if arm_obj is None:
            layout.label(text="Select a RigLogic Armature or mesh.", icon="ARMATURE_DATA")
            return

        sess = riglogic_runtime.get_session(arm_obj.name)
        role_tag = str(arm_obj.get("rl_role", "rig")).upper()
        row = layout.row(align=True)
        row.operator("riglogic.load_session", text=f"Load {role_tag}" if sess is None else f"Reload {role_tag}", icon="PLAY" if sess is None else "FILE_REFRESH")
        if sess is not None:
            row.operator("riglogic.unload_session", text="Unload", icon="CANCEL")

        if sess is None:
            layout.label(text=f"Target: {arm_obj.name} (LOD {arm_obj.get('rl_lod', 0)})", icon="CHECKMARK")
            return

        box = layout.box()
        box.label(
            text=f"{sess.armature_name} | LOD {sess.lod} | stride {sess.joint_stride}",
            icon="OUTLINER_OB_ARMATURE",
        )
        if len(sess.gui_control_names) > 0:
            box.prop(props, "control_mode", expand=True)
        else:
            box.label(text="Mode: RAW (no GUI controls in DNA)", icon="INFO")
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