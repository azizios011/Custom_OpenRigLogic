"""Blender 3D Viewport N-Panel UI for MHC Creator workspace, DNA import, RigLogic, and UE 5.9 Conform."""

from __future__ import annotations

import bpy

from . import body_landmarks, riglogic_runtime, workspace_setup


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


class RIGLOGIC_PT_mhc_workspace(bpy.types.Panel):
    bl_label = "MHC Creator Workspace"
    bl_idname = "RIGLOGIC_PT_mhc_workspace"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props
        in_ws = workspace_setup.is_in_mhc_workspace(context)
        empty = workspace_setup.is_viewport_empty(context)

        row = layout.row(align=True)
        row.operator(
            "riglogic.open_mhc_workspace",
            text="Open MHC Creator" if not in_ws else "MHC Creator Active",
            icon="WORKSPACE",
        )
        row.operator("riglogic.apply_viewport_preset", text="", icon="VIEW3D")

        if in_ws and not empty:
            layout.prop(props, "show_importer_when_nonempty", text="Show DNA Importer", toggle=True)

        # Quick Custom Mesh -> Landmark Detection -> Headless UE 5.9 Match directly under Show DNA Importer
        cm_box = layout.box()
        cm_box.label(text="Custom Mesh -> MetaHuman", icon="MESH_DATA")
        cm_box.operator("riglogic.import_custom_mesh", text="Import Custom Mesh (FBX/OBJ/GLB)", icon="IMPORT")
        cm_box.prop(props, "custom_mesh_body_only", text="Body Only")

        active_obj = context.view_layer.objects.active
        target_ok = active_obj is not None and active_obj.type == "MESH"
        if target_ok:
            cm_box.label(text=f"Target: {active_obj.name}", icon="CHECKMARK")
        else:
            cm_box.label(text="Target: select a Mesh", icon="INFO")

        lm_row = cm_box.row(align=True)
        lm_detect = lm_row.row(align=True)
        lm_detect.enabled = target_ok
        lm_detect.operator("riglogic.detect_landmarks", text="Detect & Draw Landmarks", icon="CON_TRACKTO")
        lm_row.operator("riglogic.clear_landmarks", text="", icon="TRASH")

        lm_count = len(body_landmarks.get_active_landmarks())
        tog_row = cm_box.row(align=True)
        tog_row.prop(props, "show_landmarks_overlay", text="Overlay")
        tog_row.prop(props, "use_landmarks_in_solve", text="Use in Solve")
        if lm_count > 0:
            cm_box.label(text=f"Landmarks: {lm_count} active (orange=UE pinned)", icon="DOT")

        surf_row = cm_box.row(align=True)
        surf_row.prop(props, "surface_fit_strength", text="Surface Fit", slider=True)
        surf_row.prop(props, "surface_fit_smooth_passes", text="Smooth")
        surf_row = cm_box.row(align=True)
        surf_row.prop(props, "surface_fit_strength", text="Surface Fit", slider=True)
        surf_row.prop(props, "surface_fit_smooth_passes", text="Smooth")
        fit_row = cm_box.row()
        fit_row.enabled = target_ok
        fit_row.operator("riglogic.fit_dna_to_custom", text="Create Adjusted DNA Mesh (Left)", icon="MOD_MESHDEFORM")
        match_row = cm_box.row()
        match_row.enabled = target_ok
        match_row.operator("riglogic.ue_conform_match", text="Match Against MetaHuman (UE)", icon="MOD_SHRINKWRAP")
        if props.ue_conform_last_status:
            cm_box.label(text=props.ue_conform_last_status, icon="INFO")


class RIGLOGIC_PT_dna_import(bpy.types.Panel):
    bl_label = "DNA Importer (UE 5.9)"
    bl_idname = "RIGLOGIC_PT_dna_import"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"

    @classmethod
    def poll(cls, context):
        if workspace_setup.is_in_mhc_workspace(context):
            if workspace_setup.is_viewport_empty(context):
                return True
            props = getattr(context.scene, "riglogic_props", None)
            return bool(props and props.show_importer_when_nonempty)
        return True

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props

        head_box = layout.box()
        head_box.label(text="Head DNA", icon="USER")
        row = head_box.row(align=True)
        row.prop(props, "head_dna_path", text="")
        row.operator("riglogic.inspect_head", text="", icon="FILE_REFRESH")
        head_box.prop(props, "head_lod", text="Head LOD")
        _draw_meta_box(head_box, props, "head", "Head")

        body_box = layout.box()
        body_box.label(text="Body DNA", icon="ARMATURE_DATA")
        row = body_box.row(align=True)
        row.prop(props, "body_dna_path", text="")
        row.operator("riglogic.inspect_body", text="", icon="FILE_REFRESH")
        body_box.prop(props, "body_lod", text="Body LOD")
        _draw_meta_box(body_box, props, "body", "Body")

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
        row.operator(
            "riglogic.load_session",
            text=f"Load {role_tag}" if sess is None else f"Reload {role_tag}",
            icon="PLAY" if sess is None else "FILE_REFRESH",
        )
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


class RIGLOGIC_PT_ue_conform(bpy.types.Panel):
    bl_label = "UE 5.9 Conform Settings"
    bl_idname = "RIGLOGIC_PT_ue_conform"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "RigLogic"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.riglogic_props
        layout.prop(props, "ue_cmd_exe", text="UE Cmd")
        layout.prop(props, "ue_uproject", text="Project")
        layout.prop(props, "ue_conform_output_dir", text="Out Dir")
        layout.prop(props, "ue_conform_name", text="Name")
        layout.prop(props, "ue_conform_keep_asset")
        layout.prop(props, "ue_conform_auto_import")


CLASSES = (
    RIGLOGIC_PT_mhc_workspace,
    RIGLOGIC_PT_dna_import,
    RIGLOGIC_PT_rig_eval,
    RIGLOGIC_PT_ue_conform,
)