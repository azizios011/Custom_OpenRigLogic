"""Pure-Blender bipedal body landmark detector, editable marker Empties, and GPU overlay.

Maps semantic anatomical landmarks onto standing bipedal meshes (including bulky/tall
stylized characters like a Hulk mesh) and pairs key points with verified UE 5.9
SKM_Body preset vertex indices from get_preset_body_key_points().
"""

from __future__ import annotations

import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector

try:
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    _HAS_GPU = True
except Exception:
    _HAS_GPU = False

LANDMARKS_COLLECTION = "RL_Landmarks"

# Verified non-null SKM_Body vertex indices from UE 5.9 get_preset_body_key_points()
# (SKM_Body vertex count = 30,455; bounds X=[-45.72, 45.72], Y=[-9.91, 24.24], Z=[-0.21, 130.92] cm)
UE59_BODY_VERTEX_MAP: dict[str, int] = {
    "neck_base": 3847,   # P18
    "shoulder_l": 3805,  # P19 (+X in Blender / +X in UE)
    "shoulder_r": 13952, # P42 (-X)
    "hand_l": 630,       # P20 (+X)
    "hand_r": 7768,      # P13 (-X)
    "hip_l": 2940,       # P2
    "knee_l": 1011,      # P8
    "ankle_l": 1238,     # P46
    "ankle_r": 27855,    # P62
    "toe_l": 734,        # P12
    "toe_r": 12042,      # P26
    "heel_l": 3661,      # P31
    "heel_r": 28291,     # P92
}

BONE_LINKS: tuple[tuple[str, str], ...] = (
    ("head_top", "neck_base"),
    ("neck_base", "chest"),
    ("chest", "pelvis"),
    ("neck_base", "shoulder_l"),
    ("shoulder_l", "elbow_l"),
    ("elbow_l", "wrist_l"),
    ("wrist_l", "hand_l"),
    ("neck_base", "shoulder_r"),
    ("shoulder_r", "elbow_r"),
    ("elbow_r", "wrist_r"),
    ("wrist_r", "hand_r"),
    ("pelvis", "hip_l"),
    ("hip_l", "knee_l"),
    ("knee_l", "ankle_l"),
    ("ankle_l", "toe_l"),
    ("ankle_l", "heel_l"),
    ("pelvis", "hip_r"),
    ("hip_r", "knee_r"),
    ("knee_r", "ankle_r"),
    ("ankle_r", "toe_r"),
    ("ankle_r", "heel_r"),
)

_DRAW_HANDLE_VIEW = None
_DRAW_HANDLE_PIXEL = None


def _get_world_verts(mesh_obj: bpy.types.Object) -> np.ndarray:
    mesh = mesh_obj.data
    n = len(mesh.vertices)
    if n == 0:
        raise ValueError(f"Mesh '{mesh_obj.name}' has no vertices.")
    local = np.empty(n * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", local)
    local = local.reshape((n, 3))
    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    return local @ mw[:3, :3].T + mw[:3, 3]


def _slice_mask(z: np.ndarray, z_center: float, half_band: float) -> np.ndarray:
    return np.abs(z - z_center) <= half_band


def _safe_mean(pts: np.ndarray, fallback: np.ndarray) -> Vector:
    if len(pts) == 0:
        return Vector((float(fallback[0]), float(fallback[1]), float(fallback[2])))
    m = pts.mean(axis=0)
    return Vector((float(m[0]), float(m[1]), float(m[2])))


def _arm_cluster_at_x(verts: np.ndarray, x_target: float, band_x: float, z_min: float, z_max: float, fallback: Vector) -> Vector:
    mask = (np.abs(verts[:, 0] - x_target) <= band_x) & (verts[:, 2] >= z_min) & (verts[:, 2] <= z_max)
    pts = verts[mask]
    return _safe_mean(pts, np.array([fallback.x, fallback.y, fallback.z], dtype=np.float64))


def detect_body_landmarks(mesh_obj: bpy.types.Object, body_only_headless: bool = False) -> dict[str, Vector]:
    """Detect semantic bipedal body landmarks in Blender world space (Z-up, -Y front, +X char-left)."""
    V = _get_world_verts(mesh_obj)
    min_pt = V.min(axis=0)
    max_pt = V.max(axis=0)
    min_x, min_y, min_z = float(min_pt[0]), float(min_pt[1]), float(min_pt[2])
    max_x, max_y, max_z = float(max_pt[0]), float(max_pt[1]), float(max_pt[2])
    H = max(max_z - min_z, 1e-3)
    cx = float(np.median(V[:, 0]))
    band = max(H * 0.025, 0.01)

    xs, ys, zs = V[:, 0], V[:, 1], V[:, 2]

    # Head top & neck constriction (works on full-body Hulk or headless SKM_Body)
    head_top_pts = V[zs >= max_z - 0.03 * H]
    head_top = _safe_mean(head_top_pts, np.array([cx, 0.5 * (min_y + max_y), max_z]))

    if body_only_headless:
        neck_z = max_z - 0.02 * H
        # Centre of the top boundary ring (the shoulder seam loop the head mesh sits on). Only the very
        # top of the loop is used so the traps/cape do not pull the centre backwards.
        neck_base = _safe_mean(V[zs >= max_z - 0.004 * H], np.array([cx, head_top.y, max_z]))
    else:
        # Find narrowest X-width slice in upper torso/neck region (0.74..0.90 of total height)
        best_w = float("inf")
        neck_z = min_z + 0.82 * H
        for frac in np.linspace(0.74, 0.90, 17):
            zc = min_z + float(frac) * H
            s = V[_slice_mask(zs, zc, band)]
            if len(s) < 6:
                continue
            w = float(s[:, 0].max() - s[:, 0].min())
            if w < best_w:
                best_w = w
                neck_z = zc
        neck_pts = V[_slice_mask(zs, neck_z, band)]
        neck_base = _safe_mean(neck_pts, np.array([cx, 0.5 * (min_y + max_y), neck_z]))

    # For a headless body keep the heuristics anchored to the pre-change reference height (neck_z), so
    # only the returned neck_base landmark itself changes.
    body_h = max(neck_z - min_z, 1e-3)

    # Estimate torso half-width from waist/lower-rib slice (0.58..0.68 of body_h)
    waist_pts = V[_slice_mask(zs, min_z + 0.63 * body_h, 0.03 * body_h)]
    # Keep central cluster away from hanging/A-pose hands
    waist_center = waist_pts[np.abs(waist_pts[:, 0] - cx) <= 0.22 * (max_x - min_x)]
    if len(waist_center) < 10:
        waist_center = waist_pts
    torso_half_w = max(float(np.percentile(np.abs(waist_center[:, 0] - cx), 92)) if len(waist_center) else 0.14 * body_h, 0.06 * body_h)

    # Shoulders sit near 0.93 * body_h at ~torso_half_w * 1.15 on +/- X
    sh_z = min_z + 0.93 * body_h
    sh_pts = V[_slice_mask(zs, sh_z, 0.04 * body_h)]
    sh_l_x = cx + min(torso_half_w * 1.15, (max_x - cx) * 0.45)
    sh_r_x = cx - min(torso_half_w * 1.15, (cx - min_x) * 0.45)
    shoulder_l = _safe_mean(
        sh_pts[(sh_pts[:, 0] > cx + 0.5 * torso_half_w) & (sh_pts[:, 0] < sh_l_x + 0.08 * body_h)],
        np.array([sh_l_x, neck_base.y, sh_z]),
    )
    shoulder_r = _safe_mean(
        sh_pts[(sh_pts[:, 0] < cx - 0.5 * torso_half_w) & (sh_pts[:, 0] > sh_r_x - 0.08 * body_h)],
        np.array([sh_r_x, neck_base.y, sh_z]),
    )

    # Hands: extreme +X (left) and -X (right) tips in upper/mid body height
    arm_band = V[(zs >= min_z + 0.20 * body_h) & (zs <= min_z + 1.05 * body_h)]
    if len(arm_band) < 10:
        arm_band = V
    x_hi = float(np.percentile(arm_band[:, 0], 99.6))
    x_lo = float(np.percentile(arm_band[:, 0], 0.4))
    hand_l = _safe_mean(arm_band[arm_band[:, 0] >= x_hi - 0.02 * (max_x - min_x)], np.array([max_x, neck_base.y, min_z + 0.60 * body_h]))
    hand_r = _safe_mean(arm_band[arm_band[:, 0] <= x_lo + 0.02 * (max_x - min_x)], np.array([min_x, neck_base.y, min_z + 0.60 * body_h]))

    # Elbows & wrists interpolated along the arm span and snapped to mesh slice centroid
    arm_x_band = max((max_x - min_x) * 0.04, 0.02)
    elbow_l = _arm_cluster_at_x(arm_band, shoulder_l.x + 0.45 * (hand_l.x - shoulder_l.x), arm_x_band, min_z + 0.25 * body_h, max_z, shoulder_l.lerp(hand_l, 0.45))
    wrist_l = _arm_cluster_at_x(arm_band, shoulder_l.x + 0.80 * (hand_l.x - shoulder_l.x), arm_x_band, min_z + 0.25 * body_h, max_z, shoulder_l.lerp(hand_l, 0.80))
    elbow_r = _arm_cluster_at_x(arm_band, shoulder_r.x + 0.45 * (hand_r.x - shoulder_r.x), arm_x_band, min_z + 0.25 * body_h, max_z, shoulder_r.lerp(hand_r, 0.45))
    wrist_r = _arm_cluster_at_x(arm_band, shoulder_r.x + 0.80 * (hand_r.x - shoulder_r.x), arm_x_band, min_z + 0.25 * body_h, max_z, shoulder_r.lerp(hand_r, 0.80))

    # Chest (most forward central vertex around 0.80 * body_h; Blender front is -Y)
    chest_pts = V[_slice_mask(zs, min_z + 0.80 * body_h, 0.04 * body_h) & (np.abs(xs - cx) <= 0.45 * torso_half_w)]
    if len(chest_pts) > 0:
        idx_front = int(np.argmin(chest_pts[:, 1]))
        chest = Vector((float(chest_pts[idx_front, 0]), float(chest_pts[idx_front, 1]), float(chest_pts[idx_front, 2])))
    else:
        chest = Vector((cx, min_y, min_z + 0.80 * body_h))

    # Pelvis / crotch split: lowest central vertex in 0.42..0.68 * body_h
    crotch_pts = V[(np.abs(xs - cx) <= 0.25 * torso_half_w) & (zs >= min_z + 0.35 * body_h) & (zs <= min_z + 0.65 * body_h)]
    if len(crotch_pts) > 0:
        pelvis_z = float(np.percentile(crotch_pts[:, 2], 5))
        pelvis_y = float(np.median(crotch_pts[:, 1]))
        pelvis = Vector((cx, pelvis_y, pelvis_z))
    else:
        pelvis = Vector((cx, neck_base.y, min_z + 0.54 * body_h))

    # Hips (left/right outer centroids slightly above crotch)
    hip_slice = V[_slice_mask(zs, pelvis.z + 0.08 * body_h, 0.03 * body_h)]
    hip_l = _safe_mean(hip_slice[(hip_slice[:, 0] > cx) & (hip_slice[:, 0] < cx + torso_half_w * 1.4)], np.array([cx + torso_half_w, pelvis.y, pelvis.z + 0.08 * body_h]))
    hip_r = _safe_mean(hip_slice[(hip_slice[:, 0] < cx) & (hip_slice[:, 0] > cx - torso_half_w * 1.4)], np.array([cx - torso_half_w, pelvis.y, pelvis.z + 0.08 * body_h]))

    # Ankles (around 0.08 * body_h)
    ankle_z = min_z + 0.08 * body_h
    ankle_slice = V[_slice_mask(zs, ankle_z, 0.025 * body_h)]
    ankle_l = _safe_mean(ankle_slice[ankle_slice[:, 0] > cx], np.array([cx + 0.08 * body_h, pelvis.y, ankle_z]))
    ankle_r = _safe_mean(ankle_slice[ankle_slice[:, 0] < cx], np.array([cx - 0.08 * body_h, pelvis.y, ankle_z]))

    # Knees (midpoint Z between ankle and pelvis)
    knee_z = 0.5 * (ankle_z + pelvis.z)
    knee_slice = V[_slice_mask(zs, knee_z, 0.03 * body_h)]
    knee_l = _safe_mean(knee_slice[knee_slice[:, 0] > cx], np.array([ankle_l.x, pelvis.y, knee_z]))
    knee_r = _safe_mean(knee_slice[knee_slice[:, 0] < cx], np.array([ankle_r.x, pelvis.y, knee_z]))

    # Toes (most forward -Y) & heels (most backward +Y) in bottom foot slice
    foot_pts = V[zs <= min_z + 0.045 * body_h]
    foot_l = foot_pts[foot_pts[:, 0] > cx]
    foot_r = foot_pts[foot_pts[:, 0] < cx]

    def _extreme_y(pts: np.ndarray, take_min: bool, fallback: Vector) -> Vector:
        if len(pts) == 0:
            return fallback
        i = int(np.argmin(pts[:, 1]) if take_min else np.argmax(pts[:, 1]))
        return Vector((float(pts[i, 0]), float(pts[i, 1]), float(pts[i, 2])))

    toe_l = _extreme_y(foot_l, True, Vector((ankle_l.x, min_y, min_z)))
    heel_l = _extreme_y(foot_l, False, Vector((ankle_l.x, max_y, min_z)))
    toe_r = _extreme_y(foot_r, True, Vector((ankle_r.x, min_y, min_z)))
    heel_r = _extreme_y(foot_r, False, Vector((ankle_r.x, max_y, min_z)))

    return {
        "head_top": head_top,
        "neck_base": neck_base,
        "chest": chest,
        "shoulder_l": shoulder_l,
        "elbow_l": elbow_l,
        "wrist_l": wrist_l,
        "hand_l": hand_l,
        "shoulder_r": shoulder_r,
        "elbow_r": elbow_r,
        "wrist_r": wrist_r,
        "hand_r": hand_r,
        "pelvis": pelvis,
        "hip_l": hip_l,
        "hip_r": hip_r,
        "knee_l": knee_l,
        "knee_r": knee_r,
        "ankle_l": ankle_l,
        "ankle_r": ankle_r,
        "toe_l": toe_l,
        "toe_r": toe_r,
        "heel_l": heel_l,
        "heel_r": heel_r,
    }


def _get_or_create_landmarks_collection(context) -> bpy.types.Collection:
    coll = bpy.data.collections.get(LANDMARKS_COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(LANDMARKS_COLLECTION)
        context.scene.collection.children.link(coll)
    return coll


def clear_landmark_markers() -> int:
    coll = bpy.data.collections.get(LANDMARKS_COLLECTION)
    if coll is None:
        return 0
    removed = 0
    for obj in list(coll.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
        removed += 1
    bpy.data.collections.remove(coll)
    return removed


def create_landmark_markers(context, landmarks: dict[str, Vector], target_mesh_name: str, marker_size: float = 0.025) -> int:
    """Create draggable Empty markers in RL_Landmarks so users can tweak detected positions."""
    clear_landmark_markers()
    coll = _get_or_create_landmarks_collection(context)
    for lm_name, pos in landmarks.items():
        emp = bpy.data.objects.new(f"LM_{lm_name}", None)
        emp.empty_display_type = "SPHERE"
        emp.empty_display_size = marker_size
        emp.location = pos
        emp["rl_landmark_name"] = lm_name
        emp["rl_landmark_target"] = target_mesh_name
        if lm_name in UE59_BODY_VERTEX_MAP:
            emp["rl_ue_vertex_index"] = int(UE59_BODY_VERTEX_MAP[lm_name])
        coll.objects.link(emp)
    return len(landmarks)


def get_active_landmarks() -> dict[str, Vector]:
    """Read live landmark world positions (reflecting any manual drags in the viewport)."""
    coll = bpy.data.collections.get(LANDMARKS_COLLECTION)
    if coll is None:
        return {}
    out: dict[str, Vector] = {}
    for obj in coll.objects:
        lm_name = obj.get("rl_landmark_name")
        if lm_name:
            out[str(lm_name)] = obj.matrix_world.to_translation().copy()
    return out


def build_ue_key_point_targets(landmarks: dict[str, Vector], blender_to_ue_fn) -> dict[str, list[float]]:
    """Return JSON-serializable {str(mh_vertex_index): [x_cm, y_cm, z_cm]} for UE 5.9 solver."""
    targets: dict[str, list[float]] = {}
    for lm_name, pos in landmarks.items():
        if lm_name in UE59_BODY_VERTEX_MAP:
            v_idx = UE59_BODY_VERTEX_MAP[lm_name]
            targets[str(v_idx)] = blender_to_ue_fn(pos)
    return targets


def _draw_view_cb():
    if not _HAS_GPU:
        return
    scene = bpy.context.scene
    props = getattr(scene, "riglogic_props", None)
    if props is None or not props.show_landmarks_overlay:
        return
    lms = get_active_landmarks()
    if not lms:
        return

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.blend_set("ALPHA")
    gpu.state.depth_test_set("NONE")

    line_coords: list[tuple[float, float, float]] = []
    for a, b in BONE_LINKS:
        if a in lms and b in lms:
            line_coords.append(tuple(lms[a]))
            line_coords.append(tuple(lms[b]))
    if line_coords:
        gpu.state.line_width_set(2.0)
        shader.bind()
        shader.uniform_float("color", (0.15, 0.90, 1.0, 0.85))
        batch = batch_for_shader(shader, "LINES", {"pos": line_coords})
        batch.draw(shader)

    pts_ue = [tuple(p) for k, p in lms.items() if k in UE59_BODY_VERTEX_MAP]
    pts_ref = [tuple(p) for k, p in lms.items() if k not in UE59_BODY_VERTEX_MAP]

    gpu.state.point_size_set(10.0)
    if pts_ue:
        shader.bind()
        shader.uniform_float("color", (1.0, 0.55, 0.10, 1.0))  # orange = pinned to UE 5.9 vertex index
        batch_for_shader(shader, "POINTS", {"pos": pts_ue}).draw(shader)
    if pts_ref:
        shader.bind()
        shader.uniform_float("color", (0.30, 1.0, 0.45, 1.0))  # green = guide-only landmark
        batch_for_shader(shader, "POINTS", {"pos": pts_ref}).draw(shader)

    gpu.state.blend_set("NONE")
    gpu.state.depth_test_set("LESS_EQUAL")


def _draw_pixel_cb():
    if not _HAS_GPU:
        return
    ctx = bpy.context
    props = getattr(ctx.scene, "riglogic_props", None)
    if props is None or not props.show_landmarks_overlay:
        return
    region = ctx.region
    rv3d = ctx.region_data
    if region is None or rv3d is None:
        return
    lms = get_active_landmarks()
    if not lms:
        return

    font_id = 0
    blf.size(font_id, 12)
    for name, pos in lms.items():
        coord_2d = view3d_utils.location_3d_to_region_2d(region, rv3d, pos)
        if coord_2d is None:
            continue
        is_ue = name in UE59_BODY_VERTEX_MAP
        blf.color(font_id, *(1.0, 0.72, 0.30, 1.0) if is_ue else (0.55, 1.0, 0.65, 1.0))
        blf.position(font_id, coord_2d.x + 7.0, coord_2d.y + 4.0, 0.0)
        blf.draw(font_id, name)


def register_draw_handler() -> None:
    global _DRAW_HANDLE_VIEW, _DRAW_HANDLE_PIXEL
    if not _HAS_GPU or bpy.app.background:
        return
    if _DRAW_HANDLE_VIEW is None:
        _DRAW_HANDLE_VIEW = bpy.types.SpaceView3D.draw_handler_add(_draw_view_cb, (), "WINDOW", "POST_VIEW")
    if _DRAW_HANDLE_PIXEL is None:
        _DRAW_HANDLE_PIXEL = bpy.types.SpaceView3D.draw_handler_add(_draw_pixel_cb, (), "WINDOW", "POST_PIXEL")


def unregister_draw_handler() -> None:
    global _DRAW_HANDLE_VIEW, _DRAW_HANDLE_PIXEL
    if _DRAW_HANDLE_VIEW is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE_VIEW, "WINDOW")
        _DRAW_HANDLE_VIEW = None
    if _DRAW_HANDLE_PIXEL is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_DRAW_HANDLE_PIXEL, "WINDOW")
        _DRAW_HANDLE_PIXEL = None