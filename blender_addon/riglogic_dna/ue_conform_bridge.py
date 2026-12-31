"""Blender-side bridge that calls UE 5.9 headlessly (UnrealEditor-Cmd.exe -nullrhi).

Exports the selected mesh to a versioned job directory, optionally renders a front-facing
portrait PNG with explicit Blender->UE camera conversion for COMBINED mode, runs
ue_conform_worker.py, and returns the newly exported .dna file paths.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Any

import bpy
from mathutils import Vector

DEFAULT_UE_CMD = r"C:\Users\azizh\Epic Games\UE_5.9\Engine\Binaries\Win64\UnrealEditor-Cmd.exe"
DEFAULT_UPROJECT = r"C:\Users\azizh\OneDrive\Belgeler\Unreal Projects\Custom_MHC\Custom_MHC.uproject"
_WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ue_conform_worker.py")


def make_versioned_output_dir(root_dir: str, base_name: str) -> str:
    """Create a fresh versioned output folder so existing .dna files are never overwritten."""
    os.makedirs(root_dir, exist_ok=True)
    safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in base_name.strip()) or "MatchedMH"
    for idx in range(1, 10000):
        candidate = os.path.join(root_dir, f"{safe}_v{idx:03d}")
        if not os.path.exists(candidate):
            os.makedirs(candidate, exist_ok=False)
            return candidate
    raise RuntimeError(f"Could not allocate versioned folder under {root_dir}")


def _blender_pos_m_to_ue_cm(v: Vector) -> list[float]:
    """Explicit conversion matching imported FBX & UE MetaHuman (+Y front, +X char-left, +Z up, cm)."""
    return [float(v.x * 100.0), float(-v.y * 100.0), float(v.z * 100.0)]


def get_origin_offset(mesh_obj: bpy.types.Object) -> Vector:
    raw = mesh_obj.get("rl_origin_offset")
    if raw is not None and len(raw) == 3:
        return Vector((float(raw[0]), float(raw[1]), float(raw[2])))
    return Vector((0.0, 0.0, 0.0))


def _export_selected_fbx(context, mesh_obj: bpy.types.Object, fbx_path: str) -> None:
    prev_active = context.view_layer.objects.active
    prev_sel = list(context.selected_objects)
    offset = get_origin_offset(mesh_obj)
    move_obj = mesh_obj
    while move_obj.parent is not None:
        move_obj = move_obj.parent
    prev_loc = move_obj.location.copy()
    try:
        if offset.length > 1e-6:
            move_obj.location = prev_loc - offset
            context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        mesh_obj.select_set(True)
        context.view_layer.objects.active = mesh_obj
        # Explicit scale & axis record: scale=1.0, FBX_SCALE_ALL, forward='X', up='Z'
        bpy.ops.export_scene.fbx(
            filepath=fbx_path,
            use_selection=True,
            object_types={"MESH"},
            global_scale=1.0,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL",
            axis_forward="X",
            axis_up="Z",
            use_mesh_modifiers=True,
            mesh_smooth_type="FACE",
        )
    finally:
        if offset.length > 1e-6:
            move_obj.location = prev_loc
            context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        for o in prev_sel:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active is not None and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active


def _render_front_portrait(context, mesh_obj: bpy.types.Object, png_path: str, size: int = 1024) -> dict[str, Any]:
    """Render a clean, well-lit front-facing portrait of mesh_obj and return UE camera metadata."""
    corners = [mesh_obj.matrix_world @ Vector(c) for c in mesh_obj.bound_box]
    min_x = min(v.x for v in corners)
    max_x = max(v.x for v in corners)
    min_y = min(v.y for v in corners)
    max_z = max(v.z for v in corners)
    min_z = min(v.z for v in corners)
    height = max(max_z - min_z, 0.2)
    cx = 0.5 * (min_x + max_x)
    # Focus upper ~12% of standing mesh height (head region)
    head_z = max_z - height * 0.11 if height > 0.6 else 0.5 * (min_z + max_z)
    fov_deg = 35.0
    half_span = max(0.18, height * 0.14) if height > 0.6 else max(0.18, height * 0.65)
    dist = half_span / math.tan(math.radians(fov_deg * 0.5))
    cam_pos = Vector((cx, min_y - dist, head_z))

    scene = context.scene
    prev_cam = scene.camera
    prev_res_x, prev_res_y = scene.render.resolution_x, scene.render.resolution_y
    prev_fmt = scene.render.image_settings.file_format
    prev_path = scene.render.filepath

    cam_data = bpy.data.cameras.new("_RL_PortraitCam")
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(fov_deg)
    cam_obj = bpy.data.objects.new("_RL_PortraitCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)  # looks straight along +Y

    light_data = bpy.data.lights.new("_RL_PortraitLight", type="SUN")
    light_data.energy = 3.0
    light_obj = bpy.data.objects.new("_RL_PortraitLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.rotation_euler = (math.radians(75.0), 0.0, math.radians(-20.0))

    try:
        scene.camera = cam_obj
        scene.render.resolution_x = size
        scene.render.resolution_y = size
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = png_path
        bpy.ops.render.render(write_still=True)
    finally:
        scene.camera = prev_cam
        scene.render.resolution_x = prev_res_x
        scene.render.resolution_y = prev_res_y
        scene.render.image_settings.file_format = prev_fmt
        scene.render.filepath = prev_path
        bpy.data.objects.remove(cam_obj, do_unlink=True)
        bpy.data.cameras.remove(cam_data, do_unlink=True)
        bpy.data.objects.remove(light_obj, do_unlink=True)
        bpy.data.lights.remove(light_data, do_unlink=True)

    return {
        "location_cm": _blender_pos_m_to_ue_cm(cam_pos),
        "rotation_deg": [0.0, -90.0, 0.0],  # looks toward -Y in UE (matches example_conform_from_custom_mesh.py)
        "fov_deg": fov_deg,
    }


def run_ue_conform(
    context,
    mesh_obj: bpy.types.Object,
    ue_cmd_exe: str,
    uproject_path: str,
    output_root: str,
    asset_name: str,
    mode: str = "BODY_ONLY",
    keep_ue_asset: bool = False,
    key_point_targets: dict[str, list[float]] | None = None,
    timeout_sec: int = 600,
) -> dict[str, Any]:
    """Export mesh, optionally render portrait, execute UE 5.9 headless conform, return result dict."""
    if not os.path.isfile(ue_cmd_exe):
        raise FileNotFoundError(f"UnrealEditor-Cmd.exe not found: {ue_cmd_exe}")
    if not os.path.isfile(uproject_path):
        raise FileNotFoundError(f".uproject not found: {uproject_path}")
    if mesh_obj is None or mesh_obj.type != "MESH":
        raise ValueError("Select a Mesh object to match to MetaHuman.")

    run_dir = make_versioned_output_dir(output_root, asset_name)
    fbx_path = os.path.join(run_dir, f"{asset_name}_target.fbx")
    job_path = os.path.join(run_dir, "job.json")
    result_path = os.path.join(run_dir, "result.json")
    log_path = os.path.join(run_dir, "ue_conform.log")
    portrait_path = os.path.join(run_dir, "portrait.png")

    _export_selected_fbx(context, mesh_obj, fbx_path)
    cam_meta: dict[str, Any] = {}
    if mode.upper() == "COMBINED":
        cam_meta = _render_front_portrait(context, mesh_obj, portrait_path)
    else:
        portrait_path = ""

    job = {
        "mesh_fbx": fbx_path,
        "portrait_png": portrait_path,
        "camera": cam_meta,
        "mode": mode.upper(),
        "output_dir": run_dir,
        "asset_name": os.path.basename(run_dir),
        "result_json": result_path,
        "keep_ue_asset": bool(keep_ue_asset),
        "key_point_targets": key_point_targets or {},
    }
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2)

    cmd = [
        ue_cmd_exe,
        uproject_path,
        "-nullrhi",
        "-nosplash",
        "-unattended",
        "-nop4",
        f"-ExecutePythonScript={_WORKER_SCRIPT}",
        f"-rl_job={job_path}",
    ]
    env = os.environ.copy()
    env["RL_CONFORM_JOB_JSON"] = job_path

    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"EXIT_CODE: {proc.returncode}\n\n=== STDOUT ===\n{proc.stdout}\n\n=== STDERR ===\n{proc.stderr}\n")

    if not os.path.isfile(result_path):
        raise RuntimeError(f"UE worker exited ({proc.returncode}) without result.json. See log: {log_path}")

    with open(result_path, "r", encoding="utf-8") as f:
        result = json.load(f)
    result["log_path"] = log_path
    result["exit_code"] = proc.returncode
    if not result.get("ok"):
        raise RuntimeError(f"UE conform failed: {result.get('error', 'unknown')} (log: {log_path})")
    return result