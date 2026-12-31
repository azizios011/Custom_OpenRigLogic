"""Pure-Blender DNA Body RBF fitter + BVHTree Surface/Volume Fit + DNA Head adjustment.

Creates a non-destructive copy of the source DNA Body (and all DNA Head meshes when Body Only
is checked) inside collection RL_Fitted_<CustomName>, positioned to the LEFT (-X) of the
source MetaHuman. Never modifies source MHC objects, CustomMesh objects, or .dna files.
"""

from __future__ import annotations

from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import body_landmarks, mesh_builder, ue_conform_bridge


def _world_bbox(obj: bpy.types.Object) -> tuple[float, float, float, float, float, float]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))


def _collection_bbox(objects: list[bpy.types.Object]) -> tuple[float, float, float, float, float, float]:
    bboxes = [_world_bbox(o) for o in objects if o.type == "MESH"]
    if not bboxes:
        bboxes = [_world_bbox(o) for o in objects]
    return (
        min(b[0] for b in bboxes),
        max(b[1] for b in bboxes),
        min(b[2] for b in bboxes),
        max(b[3] for b in bboxes),
        min(b[4] for b in bboxes),
        max(b[5] for b in bboxes),
    )


def _find_source_mhc(context, exclude_obj: bpy.types.Object | None = None):
    body_arm = None
    head_arm = None
    for obj in context.scene.objects:
        if obj.type != "ARMATURE" or obj.get("rl_is_fitted"):
            continue
        role = obj.get("rl_role")
        if role == "body" and body_arm is None:
            body_arm = obj
        elif role == "head" and head_arm is None:
            head_arm = obj

    body_mesh = None
    if body_arm is not None:
        children = [c for c in body_arm.children if c.type == "MESH" and c != exclude_obj]
        if children:
            body_mesh = max(children, key=lambda o: len(o.data.vertices))
    if body_mesh is None:
        for obj in context.scene.objects:
            if (
                obj.type == "MESH"
                and obj != exclude_obj
                and not obj.get("rl_is_custom_target")
                and not obj.get("rl_is_fitted")
                and "body_lod" in obj.name.lower()
            ):
                body_mesh = obj
                break
    return body_mesh, body_arm, head_arm


class _BiharmonicRBF3D:
    """Regularized 3D biharmonic RBF with linear affine term: f(x) = sum w_i ||x-s_i|| + A x + b."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, reg: float = 1e-4):
        src = np.asarray(src, dtype=np.float64)
        dst = np.asarray(dst, dtype=np.float64)
        n = src.shape[0]
        if n < 4:
            raise ValueError(f"Need at least 4 landmark pairs for 3D RBF fit, got {n}.")
        self.src = src
        diff = src[:, None, :] - src[None, :, :]
        K = np.linalg.norm(diff, axis=2) + np.eye(n) * reg
        P = np.hstack([np.ones((n, 1), dtype=np.float64), src])
        M = np.zeros((n + 4, n + 4), dtype=np.float64)
        M[:n, :n] = K
        M[:n, n:] = P
        M[n:, :n] = P.T
        rhs = np.zeros((n + 4, 3), dtype=np.float64)
        rhs[:n, :] = dst
        sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
        self.weights = sol[:n, :]
        self.bias = sol[n, :]
        self.linear = sol[n + 1:, :]

    def eval(self, pts: np.ndarray, chunk_size: int = 8192) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float64)
        out = np.empty_like(pts)
        for i in range(0, len(pts), chunk_size):
            chunk = pts[i : i + chunk_size]
            d = np.linalg.norm(chunk[:, None, :] - self.src[None, :, :], axis=2)
            out[i : i + chunk_size] = d @ self.weights + chunk @ self.linear + self.bias
        return out


def _duplicate_hierarchy(arm_obj, root_meshes, coll, name_prefix: str):
    new_arm = None
    if arm_obj is not None:
        new_arm = arm_obj.copy()
        new_arm.data = arm_obj.data.copy()
        new_arm.name = f"{name_prefix}_Armature"
        new_arm["rl_is_fitted"] = True
        coll.objects.link(new_arm)

    new_meshes = []
    for m in root_meshes:
        nm = m.copy()
        nm.data = m.data.copy()
        nm.name = f"{name_prefix}_{m.name}"
        nm["rl_is_fitted"] = True
        coll.objects.link(nm)
        if new_arm is not None:
            nm.parent = new_arm
            nm.matrix_parent_inverse = m.matrix_parent_inverse.copy()
            for mod in nm.modifiers:
                if mod.type == "ARMATURE" and mod.object == arm_obj:
                    mod.object = new_arm
        new_meshes.append(nm)
    return new_arm, new_meshes


def _warp_armature_bones(context, arm_obj: bpy.types.Object, rbf: _BiharmonicRBF3D) -> None:
    prev_active = context.view_layer.objects.active
    prev_mode = prev_active.mode if prev_active is not None else None
    try:
        if prev_active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")

        ebs = list(arm_obj.data.edit_bones)
        if not ebs:
            return
        mw = np.array(arm_obj.matrix_world, dtype=np.float64)
        mw_inv = np.linalg.inv(mw)
        heads = np.array([tuple(eb.head) for eb in ebs], dtype=np.float64)
        tails = np.array([tuple(eb.tail) for eb in ebs], dtype=np.float64)
        heads_new = (rbf.eval(heads @ mw[:3, :3].T + mw[:3, 3])) @ mw_inv[:3, :3].T + mw_inv[:3, 3]
        tails_new = (rbf.eval(tails @ mw[:3, :3].T + mw[:3, 3])) @ mw_inv[:3, :3].T + mw_inv[:3, 3]
        for i, eb in enumerate(ebs):
            h = Vector(heads_new[i].tolist())
            t = Vector(tails_new[i].tolist())
            if (t - h).length < 1e-4:
                t = h + Vector((0.0, 0.01, 0.0))
            eb.head = h
            eb.tail = t
        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        if prev_active is not None and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active
            if prev_mode and prev_mode != "OBJECT":
                try:
                    bpy.ops.object.mode_set(mode=prev_mode)
                except RuntimeError:
                    pass


def _warp_mesh_vertices(mesh_obj: bpy.types.Object, rbf: _BiharmonicRBF3D) -> None:
    me = mesh_obj.data
    n = len(me.vertices)
    if n == 0:
        return
    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    pts_l = flat.reshape((n, 3))
    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    pts_new_l = rbf.eval(pts_l @ mw[:3, :3].T + mw[:3, 3]) @ mw_inv[:3, :3].T + mw_inv[:3, 3]
    me.vertices.foreach_set("co", pts_new_l.astype(np.float32).ravel())
    me.update()


def _build_target_bvh_canonical(target_obj: bpy.types.Object, origin_offset: Vector) -> BVHTree:
    """Build a BVHTree of target_obj in canonical centered space (world - origin_offset)."""
    me = target_obj.data
    n = len(me.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    pts_l = flat.reshape((n, 3))
    mw = np.array(target_obj.matrix_world, dtype=np.float64)
    off = np.array([origin_offset.x, origin_offset.y, origin_offset.z], dtype=np.float64)
    pts_w = pts_l @ mw[:3, :3].T + mw[:3, 3] - off
    polys = [tuple(p.vertices) for p in me.polygons]
    return BVHTree.FromPolygons(pts_w.tolist(), polys)


def _build_edge_arrays(me: bpy.types.Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    e_count = len(me.edges)
    v_count = len(me.vertices)
    edges = np.empty(e_count * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape((e_count, 2))
    u = edges[:, 0]
    v = edges[:, 1]
    deg = np.zeros(v_count, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    deg[deg == 0.0] = 1.0
    return u, v, deg


def _taubin_smooth_inplace(
    pts: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    deg: np.ndarray,
    weights: np.ndarray,
    iterations: int,
    lam: float = 0.45,
    mu: float = -0.47,
) -> np.ndarray:
    """Volume-preserving Taubin smoothing weighted by vertex mask w."""
    out = pts.copy()
    w_col = weights[:, None]
    for _ in range(iterations):
        for factor in (lam, mu):
            acc = np.zeros_like(out)
            np.add.at(acc, u, out[v])
            np.add.at(acc, v, out[u])
            lap = acc / deg[:, None] - out
            out += (factor * w_col) * lap
    return out


def _measure_bvh_distance(pts_w: np.ndarray, bvh: BVHTree) -> tuple[float, float]:
    dists = np.empty(len(pts_w), dtype=np.float64)
    for i, row in enumerate(pts_w):
        loc, _nrm, _idx, d = bvh.find_nearest(Vector((float(row[0]), float(row[1]), float(row[2]))))
        dists[i] = float(d) if loc is not None else 0.0
    return float(dists.mean()), float(np.percentile(dists, 95))


def _surface_volume_fit(
    mesh_obj: bpy.types.Object,
    target_bvh: BVHTree,
    strength: float = 0.85,
    smooth_passes: int = 4,
    outer_iters: int = 3,
) -> dict[str, float]:
    """Project RBF-aligned DNA body onto bulky target surface using normal ray-casts + Taubin smoothing."""
    me = mesh_obj.data
    n = len(me.vertices)
    if n == 0 or strength <= 0.0:
        return {"mean_before_m": 0.0, "p95_before_m": 0.0, "mean_after_m": 0.0, "p95_after_m": 0.0}

    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot_w = mw[:3, :3]

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    pts_w = flat.reshape((n, 3)) @ rot_w.T + mw[:3, 3]

    mean_before, p95_before = _measure_bvh_distance(pts_w, target_bvh)

    min_z = float(pts_w[:, 2].min())
    max_z = float(pts_w[:, 2].max())
    body_h = max(max_z - min_z, 0.2)
    max_x_abs = max(float(np.abs(pts_w[:, 0]).max()), 0.2)
    max_dist = 0.22 * body_h

    # Protection mask: keep neck seam watertight (0.0), protect soles & delicate fingertips
    w_neck = np.clip((max_z - 0.015 * body_h - pts_w[:, 2]) / (0.045 * body_h), 0.0, 1.0)
    w_sole = np.clip((pts_w[:, 2] - (min_z + 0.008 * body_h)) / (0.020 * body_h), 0.25, 1.0)
    w_hand = np.where(np.abs(pts_w[:, 0]) > 0.88 * max_x_abs, 0.35, 1.0)
    mask = w_neck * w_sole * w_hand

    u, v, deg = _build_edge_arrays(me)
    step_weights = (0.45, 0.65, 0.85)[:outer_iters] if outer_iters <= 3 else [min(0.85, 0.35 + 0.2 * k) for k in range(outer_iters)]

    for it_idx, step_w in enumerate(step_weights):
        me.vertices.foreach_set("co", (pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]).astype(np.float32).ravel())
        me.update()
        nrm_flat = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("normal", nrm_flat)
        nrms_w = nrm_flat.reshape((n, 3)) @ rot_w.T
        nrm_lens = np.linalg.norm(nrms_w, axis=1, keepdims=True)
        nrm_lens[nrm_lens == 0.0] = 1.0
        nrms_w /= nrm_lens

        target_pts = pts_w.copy()
        for i in range(n):
            wi = float(mask[i])
            if wi <= 1e-3:
                continue
            p_vec = Vector((float(pts_w[i, 0]), float(pts_w[i, 1]), float(pts_w[i, 2])))
            n_vec = Vector((float(nrms_w[i, 0]), float(nrms_w[i, 1]), float(nrms_w[i, 2])))

            best_loc = None
            best_dist = max_dist
            for sign in (1.0, -1.0):
                loc, hit_nrm, _fidx, dist = target_bvh.ray_cast(p_vec, n_vec * sign, max_dist)
                if loc is not None and dist < best_dist and (hit_nrm.dot(n_vec) > -0.35):
                    best_loc = loc
                    best_dist = dist

            if best_loc is None:
                loc, hit_nrm, _fidx, dist = target_bvh.find_nearest(p_vec, max_dist)
                if loc is not None and (hit_nrm.dot(n_vec) > -0.25):
                    best_loc = loc

            if best_loc is not None:
                target_pts[i, 0] = best_loc.x
                target_pts[i, 1] = best_loc.y
                target_pts[i, 2] = best_loc.z

        blend = (step_w * strength) * mask[:, None]
        pts_w = pts_w + blend * (target_pts - pts_w)

        passes = smooth_passes if it_idx == len(step_weights) - 1 else max(2, smooth_passes // 2)
        if passes > 0:
            pts_w = _taubin_smooth_inplace(pts_w, u, v, deg, mask, iterations=passes)

    pts_l = pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]
    me.vertices.foreach_set("co", pts_l.astype(np.float32).ravel())
    me.update()

    mean_after, p95_after = _measure_bvh_distance(pts_w, target_bvh)
    return {
        "mean_before_m": round(mean_before, 5),
        "p95_before_m": round(p95_before, 5),
        "mean_after_m": round(mean_after, 5),
        "p95_after_m": round(p95_after, 5),
    }


def _create_fitted_collection(context, base_name: str) -> bpy.types.Collection:
    idx = 1
    while True:
        name = f"RL_Fitted_{base_name}" if idx == 1 else f"RL_Fitted_{base_name}_{idx:02d}"
        if name not in bpy.data.collections:
            coll = bpy.data.collections.new(name)
            context.scene.collection.children.link(coll)
            return coll
        idx += 1


def _place_collection_left_of(context, created_objs: list[bpy.types.Object], ref_objs: list[bpy.types.Object], gap: float = 0.35) -> Vector:
    context.view_layer.update()
    _f_min_x, f_max_x, f_min_y, f_max_y, f_min_z, _ = _collection_bbox(created_objs)
    r_min_x, _r_max_x, r_min_y, r_max_y, _r_min_z, _ = _collection_bbox(ref_objs)
    shift = Vector((
        (r_min_x - gap) - f_max_x,
        0.5 * (r_min_y + r_max_y) - 0.5 * (f_min_y + f_max_y),
        -f_min_z,
    ))
    roots = {o for o in created_objs if o.parent is None or o.parent not in created_objs}
    for root in roots:
        root.location += shift
    context.view_layer.update()
    return shift


def _adjust_head_to_fitted_body(
    head_arm: bpy.types.Object | None,
    head_meshes: list[bpy.types.Object],
    orig_body_lms: dict[str, Vector],
    fitted_body_lms: dict[str, Vector],
    src_target_lms: dict[str, Vector],
) -> dict[str, Any]:
    orig_neck = orig_body_lms["neck_base"]
    fit_neck = fitted_body_lms["neck_base"]
    orig_sh_span = max((orig_body_lms["shoulder_l"] - orig_body_lms["shoulder_r"]).length, 0.1)
    fit_sh_span = max((fitted_body_lms["shoulder_l"] - fitted_body_lms["shoulder_r"]).length, 0.1)
    sh_ratio = fit_sh_span / orig_sh_span

    if "head_top" in src_target_lms and "neck_base" in src_target_lms:
        target_head_h = max(src_target_lms["head_top"].z - src_target_lms["neck_base"].z, 0.10)
        orig_head_h = 0.27
        if head_meshes:
            hb = _collection_bbox(head_meshes)
            orig_head_h = max(hb[5] - orig_neck.z, 0.15)
        h_ratio = target_head_h / orig_head_h
        scale_factor = float(np.clip(0.55 * h_ratio + 0.45 * sh_ratio, 0.5, 2.2))
    else:
        scale_factor = float(np.clip(sh_ratio, 0.5, 2.2))

    mat_adjust = (
        Matrix.Translation(fit_neck)
        @ Matrix.Diagonal((scale_factor, scale_factor, scale_factor, 1.0))
        @ Matrix.Translation(-orig_neck)
    )
    roots = [head_arm] if head_arm is not None else head_meshes
    for root in roots:
        root.matrix_world = mat_adjust @ root.matrix_world

    return {
        "scale_factor": round(scale_factor, 4),
        "orig_neck": tuple(round(v, 4) for v in orig_neck),
        "fit_neck": tuple(round(v, 4) for v in fit_neck),
    }


def fit_dna_to_custom_mesh(
    context,
    target_mesh: bpy.types.Object,
    body_only: bool = True,
    surface_fit: float = 0.85,
    smooth_passes: int = 4,
    gap: float = 0.35,
) -> dict[str, Any]:
    """RBF landmark fit + BVHTree surface/volume fit + adjusted DNA Head placed left of source MHC."""
    if target_mesh is None or target_mesh.type != "MESH":
        raise ValueError("Select a target Custom Mesh object first.")

    src_body_mesh, src_body_arm, src_head_arm = _find_source_mhc(context, exclude_obj=target_mesh)
    if src_body_mesh is None:
        raise RuntimeError("No source DNA Body mesh found in scene. Import Head/Body DNA first.")

    src_lms = body_landmarks.detect_body_landmarks(src_body_mesh, body_only_headless=True)
    tgt_lms = body_landmarks.get_active_landmarks()
    if not tgt_lms:
        tgt_lms = body_landmarks.detect_body_landmarks(target_mesh, body_only_headless=False)

    origin_offset = ue_conform_bridge.get_origin_offset(target_mesh)
    tgt_lms_canonical = {k: (v - origin_offset) for k, v in tgt_lms.items()}

    pair_keys = [
        k for k in (
            "neck_base", "chest", "shoulder_l", "elbow_l", "wrist_l", "hand_l",
            "shoulder_r", "elbow_r", "wrist_r", "hand_r",
            "pelvis", "hip_l", "hip_r", "knee_l", "knee_r",
            "ankle_l", "ankle_r", "toe_l", "toe_r", "heel_l", "heel_r",
        )
        if k in src_lms and k in tgt_lms_canonical
    ]
    src_pts = np.array([tuple(src_lms[k]) for k in pair_keys], dtype=np.float64)
    dst_pts = np.array([tuple(tgt_lms_canonical[k]) for k in pair_keys], dtype=np.float64)

    rbf = _BiharmonicRBF3D(src_pts, dst_pts, reg=2e-4)

    base_name = target_mesh.name
    coll = _create_fitted_collection(context, base_name)
    created_objs: list[bpy.types.Object] = []

    body_children = [c for c in src_body_arm.children if c.type == "MESH"] if src_body_arm else [src_body_mesh]
    fit_body_arm, fit_body_meshes = _duplicate_hierarchy(src_body_arm, body_children, coll, f"{base_name}_FitBody")
    if fit_body_arm is not None:
        _warp_armature_bones(context, fit_body_arm, rbf)
        created_objs.append(fit_body_arm)
    for bm in fit_body_meshes:
        _warp_mesh_vertices(bm, rbf)
        created_objs.append(bm)

    fit_body_main = max(fit_body_meshes, key=lambda o: len(o.data.vertices))
    warped_src_pts = rbf.eval(src_pts)
    lm_err_m = float(np.max(np.linalg.norm(warped_src_pts - dst_pts, axis=1)))

    # Stage 2: BVHTree Surface/Volume Fit onto bulky target silhouette + Taubin smooth
    surf_stats = {"mean_before_m": 0.0, "p95_before_m": 0.0, "mean_after_m": 0.0, "p95_after_m": 0.0}
    if surface_fit > 0.0:
        target_bvh = _build_target_bvh_canonical(target_mesh, origin_offset)
        surf_stats = _surface_volume_fit(
            fit_body_main,
            target_bvh,
            strength=float(surface_fit),
            smooth_passes=int(smooth_passes),
        )

    context.view_layer.update()
    fit_lms_post = body_landmarks.detect_body_landmarks(fit_body_main, body_only_headless=True)

    head_info: dict[str, Any] = {}
    fit_head_arm = None
    fit_head_meshes: list[bpy.types.Object] = []
    if body_only and src_head_arm is not None:
        src_head_children = [c for c in src_head_arm.children if c.type == "MESH"]
        fit_head_arm, fit_head_meshes = _duplicate_hierarchy(src_head_arm, src_head_children, coll, f"{base_name}_FitHead")
        head_info = _adjust_head_to_fitted_body(
            fit_head_arm, fit_head_meshes, src_lms, fit_lms_post, tgt_lms_canonical
        )
        if fit_head_arm is not None:
            for pb in fit_head_arm.pose.bones:
                for c in [c for c in pb.constraints if c.name == "RL_AttachToBody"]:
                    pb.constraints.remove(c)
            created_objs.append(fit_head_arm)
        created_objs.extend(fit_head_meshes)

    ref_objs: list[bpy.types.Object] = [src_body_mesh]
    if src_head_arm is not None:
        ref_objs.extend([c for c in src_head_arm.children if c.type == "MESH"])
    shift = _place_collection_left_of(context, created_objs, ref_objs, gap=gap)

    return {
        "collection": coll.name,
        "fitted_body_mesh": fit_body_main.name,
        "fitted_body_verts": len(fit_body_main.data.vertices),
        "fitted_head_meshes": len(fit_head_meshes),
        "landmark_pairs": len(pair_keys),
        "rbf_max_landmark_err_m": round(lm_err_m, 6),
        "surface_fit": surf_stats,
        "head_adjust": head_info,
        "shift_xyz": tuple(round(v, 4) for v in shift),
    }