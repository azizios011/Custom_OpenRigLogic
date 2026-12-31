"""Headless Unreal Engine 5.9 worker for MetaHuman custom-mesh conforming.

Invoked via:
    UnrealEditor-Cmd.exe "<project.uproject>" -nullrhi -nosplash -unattended -nop4
        -ExecutePythonScript="ue_conform_worker.py" -rl_job="<job.json>"

Never modifies engine files or overwrites pre-existing .dna files.
Cleans up temporary assets under /Game/_RLBridgeTmp/<run_id> on exit.
"""

import json
import os
import sys
import traceback

import unreal


def _parse_job_path() -> str:
    for arg in sys.argv:
        if arg.startswith("-rl_job="):
            return arg.split("=", 1)[1].strip('"')
    env_path = os.environ.get("RL_CONFORM_JOB_JSON", "")
    if env_path:
        return env_path
    raise RuntimeError("Missing -rl_job=<path> argument or RL_CONFORM_JOB_JSON env var.")


def _import_fbx_as_static_mesh(fbx_path: str, dest_folder: str, mesh_name: str):
    task = unreal.AssetImportTask()
    task.filename = fbx_path
    task.destination_path = dest_folder
    task.destination_name = mesh_name
    task.replace_existing = True
    task.automated = True
    task.save = False

    opts = unreal.FbxImportUI()
    opts.import_mesh = True
    opts.import_as_skeletal = False
    opts.import_materials = False
    opts.import_textures = False
    opts.import_animations = False
    opts.mesh_type_to_import = unreal.FBXImportType.FBXIT_STATIC_MESH
    opts.static_mesh_import_data.combine_meshes = True
    opts.static_mesh_import_data.auto_generate_collision = False
    opts.static_mesh_import_data.convert_scene = True
    task.options = opts

    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    asset_path = f"{dest_folder}/{mesh_name}"
    mesh = unreal.EditorAssetLibrary.load_asset(asset_path)
    if mesh is None:
        raise RuntimeError(f"Failed to import FBX '{fbx_path}' as StaticMesh at {asset_path}")
    return mesh, asset_path


def _write_result(result_path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    job_path = _parse_job_path()
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)

    result_path = job["result_json"]
    output_dir = job["output_dir"]
    asset_name = job["asset_name"]
    mode = job.get("mode", "BODY_ONLY").upper()
    fbx_path = job["mesh_fbx"]
    portrait_png = job.get("portrait_png", "")
    cam_cfg = job.get("camera", {})
    keep_ue_asset = bool(job.get("keep_ue_asset", False))

    os.makedirs(output_dir, exist_ok=True)
    tmp_folder = f"/Game/_RLBridgeTmp/{asset_name}"
    char_folder = "/Game/RLBridgeCharacters" if keep_ue_asset else tmp_folder
    char_path = f"{char_folder}/{asset_name}"

    result = {
        "ok": False,
        "mode": mode,
        "output_dir": output_dir,
        "posed_dna": "",
        "head_dna": "",
        "body_dna": "",
        "mesh_bounds_cm": {},
        "warnings": [],
        "error": "",
    }

    mh_sub = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    character = None
    conform_ok = False
    tmp_assets_to_delete = []

    try:
        target_mesh, mesh_asset_path = _import_fbx_as_static_mesh(fbx_path, tmp_folder, f"{asset_name}_Target")
        tmp_assets_to_delete.append(mesh_asset_path)

        bounds = target_mesh.get_bounds()
        result["mesh_bounds_cm"] = {
            "origin": [round(bounds.origin.x, 2), round(bounds.origin.y, 2), round(bounds.origin.z, 2)],
            "extent": [round(bounds.box_extent.x, 2), round(bounds.box_extent.y, 2), round(bounds.box_extent.z, 2)],
        }
        unreal.log(f"RL_CONFORM bounds cm: {result['mesh_bounds_cm']}")

        body_vertices, body_indices, *_ = mh_sub.get_mesh_data_for_conforming(target_mesh)
        if not body_vertices or not body_indices:
            raise RuntimeError("get_mesh_data_for_conforming returned empty topology.")

        asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
        character = asset_tools.create_asset(
            asset_name=asset_name,
            package_path=char_folder,
            asset_class=unreal.MetaHumanCharacter,
            factory=unreal.new_object(type=unreal.MetaHumanCharacterFactoryNew),
        )
        if character is None:
            raise RuntimeError(f"Failed to create MetaHumanCharacter at {char_path}")

        if not mh_sub.try_add_object_to_edit(character):
            raise RuntimeError(f"Unable to open MetaHumanCharacter for editing: {char_path}")

        conform_params = unreal.ConformTargetParams()
        target_mesh_key = unreal.MetaHumanCharacterTargetMeshKey()

        if mode == "COMBINED":
            if not portrait_png or not os.path.isfile(portrait_png):
                raise RuntimeError(f"COMBINED mode requires portrait_png; missing: {portrait_png}")
            image_size, pixels = unreal.PromotedFrameUtils.get_promoted_frame_as_pixel_array_from_disk(portrait_png)
            if image_size.x <= 0 or image_size.y <= 0:
                raise RuntimeError(f"Failed to load portrait PNG: {portrait_png}")
            track_res = mh_sub.track_face_landmarks_from_image(pixels, image_size.x, image_size.y)
            if isinstance(track_res, tuple) and len(track_res) == 1:
                track_res = track_res[0]
            curve_tracking = track_res if (track_res and hasattr(track_res, "items")) else None
            if not curve_tracking:
                raise RuntimeError("No face landmarks detected on rendered portrait PNG.")

            conform_params.conform_target_mesh.target_parts_type = unreal.TargetPartsType.COMBINED
            conform_params.conform_target_mesh.body_vertices = body_vertices
            conform_params.conform_target_mesh.body_vertex_indices = body_indices
            conform_params.estimate_body_joints_from_mesh = True
            conform_params.auto_solve = True
            conform_params.body_conform_solve_settings.pipeline_name = "combined"

            loc = cam_cfg.get("location_cm", [0.0, 0.0, 165.0])
            rot = cam_cfg.get("rotation_deg", [0.0, 180.0, 0.0])
            view_info = unreal.MinimalViewInfo()
            view_info.location = unreal.Vector(float(loc[0]), float(loc[1]), float(loc[2]))
            view_info.rotation = unreal.Rotator(pitch=float(rot[0]), yaw=float(rot[1]), roll=float(rot[2]))
            view_info.fov = float(cam_cfg.get("fov_deg", 40.0))
            view_info.aspect_ratio = float(image_size.x) / float(image_size.y)
            view_info.projection_mode = unreal.CameraProjectionMode.PERSPECTIVE

            conform_params.curve_tracking_points = curve_tracking
            conform_params.camera_view_info = view_info
            conform_params.image_size = image_size
            target_mesh_key.combined_mesh = target_mesh
        else:
            conform_params.conform_target_mesh.target_parts_type = unreal.TargetPartsType.BODY_ONLY
            conform_params.conform_target_mesh.body_vertices = body_vertices
            conform_params.conform_target_mesh.body_vertex_indices = body_indices
            target_mesh_key.body_mesh = target_mesh

        kp_targets_raw = job.get("key_point_targets", {})
        if kp_targets_raw:
            kp_map = {}
            for k_str, xyz in kp_targets_raw.items():
                vi = int(k_str)
                if 0 <= vi < len(body_vertices) or True:
                    kp_map[vi] = unreal.Vector3f(float(xyz[0]), float(xyz[1]), float(xyz[2]))
            conform_params.key_point_targets = kp_map
            result["key_point_count"] = len(kp_map)
            unreal.log(f"RL_CONFORM key_point_targets={len(kp_map)}")

        unreal.log(f"RL_CONFORM running mode={mode}, verts={len(body_vertices)}, tris={len(body_indices) // 3}")
        if not mh_sub.conform_to_target_meshes(character, target_mesh_key, conform_params):
            raise RuntimeError("conform_to_target_meshes returned False.")

        # 1. Export conformed posed DNA directly to disk (external_path only).
        posed_params = unreal.MetaHumanPosedDNAExportParams()
        posed_params.target_mesh_key = target_mesh_key
        posed_params.external_path = output_dir
        posed_params.asset_name = f"{asset_name}_Posed"
        unreal.MetaHumanCharacterExportBlueprintLibrary.export_posed_dna(character, posed_params)
        posed_dna_file = os.path.join(output_dir, f"{asset_name}_Posed.dna")
        if os.path.isfile(posed_dna_file):
            result["posed_dna"] = posed_dna_file

        # 2. Commit posed state back to canonical A-pose and propagate to face.
        mh_sub.commit_posed_state_as_a_pose(character, target_mesh_key)

        # 3. Attempt separate Head + Body DNA export (may require auto-rigging on some setups).
        try:
            dna_params = unreal.MetaHumanDNAExportParams()
            dna_params.external_path = output_dir
            dna_params.dna_head = True
            dna_params.dna_body = True
            unreal.MetaHumanCharacterExportBlueprintLibrary.export_dna(character, dna_params)
            h_file = os.path.join(output_dir, f"{asset_name}_Head.dna")
            b_file = os.path.join(output_dir, f"{asset_name}_Body.dna")
            if os.path.isfile(h_file):
                result["head_dna"] = h_file
            if os.path.isfile(b_file):
                result["body_dna"] = b_file
        except Exception as exp_exc:
            result["warnings"].append(f"export_dna skipped/failed: {exp_exc}")

        if keep_ue_asset:
            unreal.EditorAssetLibrary.save_asset(char_path, only_if_is_dirty=True)
            result["ue_character_asset"] = char_path

        conform_ok = True
        result["ok"] = True
        unreal.log("RL_CONFORM_OK")
    except Exception as exc:
        result["error"] = f"{exc}\n{traceback.format_exc()}"
        unreal.log_error(f"RL_CONFORM_FAILED: {result['error']}")
    finally:
        if character is not None and mh_sub.is_object_added_for_editing(character):
            mh_sub.remove_object_to_edit(character)
        if not keep_ue_asset and unreal.EditorAssetLibrary.does_asset_exist(char_path):
            unreal.EditorAssetLibrary.delete_asset(char_path)
        for asset_p in tmp_assets_to_delete:
            if unreal.EditorAssetLibrary.does_asset_exist(asset_p):
                unreal.EditorAssetLibrary.delete_asset(asset_p)
        if unreal.EditorAssetLibrary.does_directory_exist(tmp_folder):
            unreal.EditorAssetLibrary.delete_directory(tmp_folder)
        _write_result(result_path, result)

    if not conform_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()