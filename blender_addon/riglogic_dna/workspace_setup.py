"""MHC Creator workspace builder & MetaHuman-tuned 3D Viewport preset (pure Python)."""

from __future__ import annotations

import math

import bpy
from mathutils import Euler, Vector

WORKSPACE_NAME = "MHC Creator"


def is_viewport_empty(context) -> bool:
    """Return True when the scene has no mesh or armature objects."""
    for obj in context.scene.objects:
        if obj.type in {"MESH", "ARMATURE"}:
            return False
    return True


def is_in_mhc_workspace(context) -> bool:
    ws = getattr(context, "workspace", None)
    return ws is not None and ws.name == WORKSPACE_NAME


def apply_metahuman_viewport_settings(area: bpy.types.Area, window: bpy.types.Window | None = None) -> None:
    """Apply clean studio framing, lens, clipping, shading, and overlays for MetaHuman work."""
    if area.type != "VIEW_3D":
        return
    space = area.spaces.active
    if space is None or space.type != "VIEW_3D":
        return

    # 65 mm lens avoids facial wide-angle distortion; tight clip_start prevents eye/lash clipping
    space.lens = 65.0
    space.clip_start = 0.005
    space.clip_end = 100.0
    space.show_region_ui = True
    space.show_region_toolbar = True

    # Studio solid shading with subtle cavity for pore/sculpt readability
    shading = space.shading
    shading.type = "SOLID"
    if hasattr(shading, "light"):
        shading.light = "STUDIO"
    if hasattr(shading, "color_type"):
        shading.color_type = "MATERIAL"
    if hasattr(shading, "show_cavity"):
        shading.show_cavity = True
    if hasattr(shading, "cavity_type"):
        shading.cavity_type = "BOTH"
    if hasattr(shading, "cavity_ridge_factor"):
        shading.cavity_ridge_factor = 0.6
    if hasattr(shading, "cavity_valley_factor"):
        shading.cavity_valley_factor = 0.6
    if hasattr(shading, "show_object_outline"):
        shading.show_object_outline = False
    if hasattr(shading, "background_type"):
        shading.background_type = "VIEWPORT"
    if hasattr(shading, "background_color"):
        shading.background_color = (0.09, 0.095, 0.105)

    # Declutter viewport overlays while keeping bones usable
    ov = space.overlay
    if hasattr(ov, "show_cursor"):
        ov.show_cursor = False
    if hasattr(ov, "show_relationship_lines"):
        ov.show_relationship_lines = False
    if hasattr(ov, "show_extras"):
        ov.show_extras = False
    if hasattr(ov, "show_bones"):
        ov.show_bones = True
    if hasattr(ov, "show_floor"):
        ov.show_floor = True
    if hasattr(ov, "show_axis_x"):
        ov.show_axis_x = True
    if hasattr(ov, "show_axis_y"):
        ov.show_axis_y = True

    # Frame a ~1.75 m character facing -Y from Blender Front Ortho/Perspective direction
    r3d = space.region_3d
    if r3d is not None:
        r3d.view_perspective = "PERSP"
        r3d.view_location = Vector((0.0, 0.0, 1.05))
        r3d.view_distance = 2.6
        r3d.view_rotation = Euler((math.radians(90.0), 0.0, 0.0), "XYZ").to_quaternion()

    # Open the RigLogic sidebar tab if possible
    for region in area.regions:
        if region.type == "UI" and hasattr(region, "active_panel_category"):
            try:
                region.active_panel_category = "RigLogic"
            except Exception:
                pass

    area.tag_redraw()


def apply_preset_to_workspace(ws: bpy.types.WorkSpace, window: bpy.types.Window | None = None) -> int:
    count = 0
    for screen in ws.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                apply_metahuman_viewport_settings(area, window=window)
                count += 1
    return count


def open_or_create_mhc_workspace(context) -> tuple[bpy.types.WorkSpace, int]:
    """Create (or reuse) the 'MHC Creator' workspace, activate it, and tune its viewports."""
    ws = bpy.data.workspaces.get(WORKSPACE_NAME)
    if ws is None:
        prev_ws = context.window.workspace if context.window is not None else None
        if context.window is not None and bpy.ops.workspace.duplicate.poll():
            bpy.ops.workspace.duplicate()
            ws = context.window.workspace
            ws.name = WORKSPACE_NAME
        else:
            ws = bpy.data.workspaces.new(WORKSPACE_NAME) if hasattr(bpy.data.workspaces, "new") else prev_ws
    if context.window is not None and ws is not None and context.window.workspace != ws:
        context.window.workspace = ws

    tuned = apply_preset_to_workspace(ws, window=context.window) if ws is not None else 0
    return ws, tuned