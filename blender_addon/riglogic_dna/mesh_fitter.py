"""Pure-Blender DNA Body + Head fitter (height-normalized proportions, neck-plane split, safe RBF head).

- Non-destructively normalizes the target mesh height to match source MHC height when
  keep_dna_height=True (so the fitted character keeps DNA height with custom proportions).
- Splits target logically at neck_base.z (no polygon cuts):
    * Body zone: 21-landmark RBF + BVHTree surface/volume fit + Taubin smoothing.
    * Head zone: smooth low-frequency envelope RBF anchored to FitBody's neck ring,
      applied across all 9 head meshes + head bones + sparse shape-key deltas, while
      keeping eyeballs uniformly scaled & spherical.
- Places the new fitted character to the LEFT (-X) of source MHC.
- Never modifies source MHC, CustomMesh, or original .dna files.
"""

from __future__ import annotations

from typing import Any

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import body_landmarks, ue_conform_bridge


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


def _mesh_world_verts(obj: bpy.types.Object) -> np.ndarray:
    me = obj.data
    n = len(me.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    pts_l = flat.reshape((n, 3))
    mw = np.array(obj.matrix_world, dtype=np.float64)
    return pts_l @ mw[:3, :3].T + mw[:3, 3]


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

    def local_jacobian(self, pt: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        """Finite-difference 3x3 Jacobian df/dx at pt (for preserving shape keys & eyeball scale)."""
        p = np.asarray(pt, dtype=np.float64).reshape((1, 3))
        probes = np.repeat(p, 6, axis=0)
        for k in range(3):
            probes[2 * k, k] += eps
            probes[2 * k + 1, k] -= eps
        vals = self.eval(probes)
        J = np.empty((3, 3), dtype=np.float64)
        for k in range(3):
            J[:, k] = (vals[2 * k] - vals[2 * k + 1]) / (2.0 * eps)
        return J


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
        heads_new = rbf.eval(heads @ mw[:3, :3].T + mw[:3, 3]) @ mw_inv[:3, :3].T + mw_inv[:3, 3]
        tails_new = rbf.eval(tails @ mw[:3, :3].T + mw[:3, 3]) @ mw_inv[:3, :3].T + mw_inv[:3, 3]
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


def _warp_mesh_vertices(mesh_obj: bpy.types.Object, rbf: _BiharmonicRBF3D, warp_shape_keys: bool = False) -> int:
    me = mesh_obj.data
    n = len(me.vertices)
    if n == 0:
        return 0
    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot_w = mw[:3, :3]
    rot_inv = mw_inv[:3, :3]

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    orig_local = flat.reshape((n, 3))
    orig_world = orig_local @ rot_w.T + mw[:3, 3]
    new_world = rbf.eval(orig_world)
    new_local = new_world @ rot_inv.T + mw_inv[:3, 3]

    me.vertices.foreach_set("co", new_local.astype(np.float32).ravel())

    sk_updated = 0
    if warp_shape_keys and me.shape_keys is not None and len(me.shape_keys.key_blocks) > 0:
        # Transform sparse blend-shape deltas by the smooth mean local Jacobian (fast, keeps RigLogic shapes intact)
        center_w = orig_world.mean(axis=0)
        J_local = rot_inv @ rbf.local_jacobian(center_w, eps=0.01) @ rot_w
        kbs = me.shape_keys.key_blocks
        basis_kb = kbs[0]
        basis_flat = np.empty(n * 3, dtype=np.float64)
        basis_kb.data.foreach_get("co", basis_flat)
        basis_local = basis_flat.reshape((n, 3))
        basis_kb.data.foreach_set("co", new_local.astype(np.float32).ravel())
        for kb in kbs[1:]:
            sk_flat = np.empty(n * 3, dtype=np.float64)
            kb.data.foreach_get("co", sk_flat)
            delta = sk_flat.reshape((n, 3)) - basis_local
            warped_delta = delta @ J_local.T
            kb.data.foreach_set("co", (new_local + warped_delta).astype(np.float32).ravel())
            sk_updated += 1

    me.update()
    return sk_updated


def _warp_eyeball_rigid_uniform(mesh_obj: bpy.types.Object, rbf: _BiharmonicRBF3D) -> float:
    """Move eyeball to warped socket center and scale uniformly so it stays 100% spherical."""
    me = mesh_obj.data
    n = len(me.vertices)
    if n == 0:
        return 1.0
    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    pts_w = flat.reshape((n, 3)) @ mw[:3, :3].T + mw[:3, 3]
    center_w = pts_w.mean(axis=0)
    new_center_w = rbf.eval(center_w.reshape((1, 3)))[0]

    J = rbf.local_jacobian(center_w, eps=0.005)
    sv = np.linalg.svd(J, compute_uv=False)
    uni_scale = float(np.clip(np.cbrt(max(float(sv[0] * sv[1] * sv[2]), 1e-6)), 0.5, 2.2))

    new_pts_w = new_center_w + (pts_w - center_w) * uni_scale
    new_pts_l = new_pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]
    me.vertices.foreach_set("co", new_pts_l.astype(np.float32).ravel())
    me.update()
    return uni_scale


def _build_target_bvh_canonical(
    target_obj: bpy.types.Object,
    origin_offset: Vector,
    scale_to_mhc: float,
    z_clip_max: float | None = None,
) -> BVHTree:
    pts_w = _mesh_world_verts(target_obj)
    off = np.array([origin_offset.x, origin_offset.y, origin_offset.z], dtype=np.float64)
    pts_c = (pts_w - off) * scale_to_mhc
    me = target_obj.data
    if z_clip_max is None:
        polys = [tuple(p.vertices) for p in me.polygons]
    else:
        polys = [tuple(p.vertices) for p in me.polygons if pts_c[list(p.vertices), 2].min() <= z_clip_max]
    return BVHTree.FromPolygons(pts_c.tolist(), polys)


def _build_edge_arrays(me: bpy.types.Mesh):
    e_count = len(me.edges)
    v_count = len(me.vertices)
    edges = np.empty(e_count * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape((e_count, 2))
    u, v = edges[:, 0], edges[:, 1]
    deg = np.zeros(v_count, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    deg[deg == 0.0] = 1.0
    return u, v, deg


def _taubin_smooth_inplace(pts, u, v, deg, weights, iterations: int, lam: float = 0.45, mu: float = -0.47):
    out = pts.copy()
    w_col = weights[:, None]
    for _ in range(iterations):
        for factor in (lam, mu):
            acc = np.zeros_like(out)
            np.add.at(acc, u, out[v])
            np.add.at(acc, v, out[u])
            out += (factor * w_col) * (acc / deg[:, None] - out)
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
    max_dist = 0.24 * body_h

    w_neck = np.clip((max_z - 0.015 * body_h - pts_w[:, 2]) / (0.045 * body_h), 0.0, 1.0)
    w_sole = np.clip((pts_w[:, 2] - (min_z + 0.008 * body_h)) / (0.020 * body_h), 0.25, 1.0)
    w_hand = 1.0 - 0.85 * np.clip((np.abs(pts_w[:, 0]) - 0.76 * max_x_abs) / (0.18 * max_x_abs), 0.0, 1.0)
    mask = w_neck * w_sole * w_hand

    u, v, deg = _build_edge_arrays(me)
    step_weights = (0.45, 0.65, 0.85)[:outer_iters]

    for it_idx, step_w in enumerate(step_weights):
        me.vertices.foreach_set("co", (pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]).astype(np.float32).ravel())
        me.update()
        nrm_flat = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("normal", nrm_flat)
        nrms_w = nrm_flat.reshape((n, 3)) @ rot_w.T
        lens = np.linalg.norm(nrms_w, axis=1, keepdims=True)
        lens[lens == 0.0] = 1.0
        nrms_w /= lens

        target_pts = pts_w.copy()
        for i in range(n):
            if mask[i] <= 1e-3:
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

    me.vertices.foreach_set("co", (pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]).astype(np.float32).ravel())
    me.update()

    mean_after, p95_after = _measure_bvh_distance(pts_w, target_bvh)
    return {
        "mean_before_m": round(mean_before, 5),
        "p95_before_m": round(p95_before, 5),
        "mean_after_m": round(mean_after, 5),
        "p95_after_m": round(p95_after, 5),
    }


def _slice_envelope_points(pts: np.ndarray, z_fracs: tuple[float, ...], z_min: float, z_max: float) -> np.ndarray:
    """Extract 4 cardinal envelope points (left/+X, right/-X, front/-Y, back/+Y) at each height slice."""
    h = max(z_max - z_min, 0.05)
    band = max(0.06 * h, 0.008)
    out = []
    for f in z_fracs:
        zc = z_min + f * h
        s = pts[np.abs(pts[:, 2] - zc) <= band]
        if len(s) < 8:
            s = pts
        # Use robust percentiles so single stray vertices/hair don't spike the envelope
        x_hi = float(np.percentile(s[:, 0], 96))
        x_lo = float(np.percentile(s[:, 0], 4))
        y_lo = float(np.percentile(s[:, 1], 4))   # front (-Y in Blender)
        y_hi = float(np.percentile(s[:, 1], 96))  # back (+Y in Blender)
        cx = 0.5 * (x_hi + x_lo)
        cy = 0.5 * (y_hi + y_lo)
        out.append([x_hi, cy, zc])
        out.append([x_lo, cy, zc])
        out.append([cx, y_lo, zc])
        out.append([cx, y_hi, zc])
    # Add crown point
    top = pts[pts[:, 2] >= z_max - 0.03 * h]
    if len(top) > 0:
        out.append([float(top[:, 0].mean()), float(top[:, 1].mean()), float(z_max)])
    else:
        out.append([float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(z_max)])
    return np.array(out, dtype=np.float64)


def _drape_head_cape_to_body(head_obj: bpy.types.Object, fit_body_mesh: bpy.types.Object, neck_cut_z: float) -> int:
    """Gently drape ONLY the lower chest/shoulder cape of head_lod0_mesh onto FitBody (no spikes!)."""
    me = head_obj.data
    n = len(me.vertices)
    if n == 0:
        return 0
    mw = np.array(head_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot_w = mw[:3, :3]

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    orig_local = flat.reshape((n, 3))
    pts_w = orig_local @ rot_w.T + mw[:3, 3]

    # Build BVHTree of FitBody in world space
    fb_pts = _mesh_world_verts(fit_body_mesh)
    fb_polys = [tuple(p.vertices) for p in fit_body_mesh.data.polygons]
    fb_bvh = BVHTree.FromPolygons(fb_pts.tolist(), fb_polys)

    # Mask: 1.0 well below neck_01 (shoulder/chest cape), smoothly fading to 0.0 at neck_01 + 0.02 m
    fade_top = neck_cut_z + 0.02
    fade_bot = neck_cut_z - 0.06
    cape_w = np.clip((fade_top - pts_w[:, 2]) / max(fade_top - fade_bot, 1e-4), 0.0, 1.0)
    cape_indices = np.nonzero(cape_w > 1e-3)[0]
    if len(cape_indices) == 0:
        return 0

    new_pts_w = pts_w.copy()
    max_snap = 0.08
    for idx in cape_indices:
        p = Vector((float(pts_w[idx, 0]), float(pts_w[idx, 1]), float(pts_w[idx, 2])))
        loc, hit_nrm, _fidx, dist = fb_bvh.find_nearest(p, max_snap)
        if loc is not None:
            # Keep cape just 1.5 mm outside FitBody surface so there is zero Z-fighting
            target = loc + hit_nrm * 0.0015
            w = float(cape_w[idx])
            new_pts_w[idx, 0] = pts_w[idx, 0] + w * (target.x - pts_w[idx, 0])
            new_pts_w[idx, 1] = pts_w[idx, 1] + w * (target.y - pts_w[idx, 1])
            new_pts_w[idx, 2] = pts_w[idx, 2] + w * (target.z - pts_w[idx, 2])

    u, v, deg = _build_edge_arrays(me)
    new_pts_w = _taubin_smooth_inplace(new_pts_w, u, v, deg, cape_w, iterations=4)
    delta_w = new_pts_w - pts_w
    new_local = new_pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]
    me.vertices.foreach_set("co", new_local.astype(np.float32).ravel())

    if me.shape_keys is not None and len(me.shape_keys.key_blocks) > 0:
        delta_l = delta_w @ mw_inv[:3, :3].T
        for kb in me.shape_keys.key_blocks:
            sk_flat = np.empty(n * 3, dtype=np.float64)
            kb.data.foreach_get("co", sk_flat)
            kb.data.foreach_set("co", (sk_flat.reshape((n, 3)) + delta_l).astype(np.float32).ravel())

    me.update()
    return int(len(cape_indices))


def _fit_dna_head_non_destructive(
    context,
    fit_head_arm: bpy.types.Object | None,
    fit_head_meshes: list[bpy.types.Object],
    target_pts_canonical: np.ndarray,
    tgt_neck_z: float,
    fit_body_mesh: bpy.types.Object,
) -> dict[str, Any]:
    """Uniformly scale & seat DNA Head (all 9 meshes + bones + shape keys) on FitBody's neck cylinder.

    Avoids non-uniform shoulder-cape RBF spikes and preserves spherical eyeballs and facial proportions.
    """
    head_main = max(fit_head_meshes, key=lambda o: len(o.data.vertices))
    h_pts = _mesh_world_verts(head_main)
    fb_pts = _mesh_world_verts(fit_body_mesh)

    # Exact anatomical neck_01 pivot from MetaHuman head armature (ignores chest/shoulder cape)
    src_neck_pos = None
    if fit_head_arm is not None and "neck_01" in fit_head_arm.data.bones:
        nb = fit_head_arm.data.bones["neck_01"]
        src_neck_pos = fit_head_arm.matrix_world @ nb.head_local
    if src_neck_pos is None:
        src_neck_pos = Vector((float(np.median(h_pts[:, 0])), float(np.median(h_pts[:, 1])), float(fb_pts[:, 2].max()) - 0.08))

    src_h_max_z = float(h_pts[:, 2].max())
    src_skull_h = max(src_h_max_z - src_neck_pos.z, 0.16)

    # Central skull filter on target (excludes wide Hulk traps/shoulders!)
    tgt_cx = float(np.median(target_pts_canonical[:, 0]))
    tgt_head_zone = target_pts_canonical[
        (target_pts_canonical[:, 2] >= tgt_neck_z - 0.01)
        & (np.abs(target_pts_canonical[:, 0] - tgt_cx) <= 0.18)
    ]
    if len(tgt_head_zone) < 25:
        tgt_head_zone = target_pts_canonical[target_pts_canonical[:, 2] >= tgt_neck_z - 0.02]

    tgt_crown_z = float(np.percentile(tgt_head_zone[:, 2], 99.5)) if len(tgt_head_zone) >= 10 else src_h_max_z
    tgt_skull_h = max(tgt_crown_z - tgt_neck_z, 0.16)
    h_ratio = tgt_skull_h / src_skull_h

    # Uniform scale keeps eyeballs perfectly spherical, lips/lids intact, and shape keys exact
    scale_factor = float(np.clip(h_ratio, 0.78, 1.35))

    # Seat strictly on FitBody's central neck cylinder (|x - cx| < 0.11 m excludes bulky Hulk traps!)
    fb_cx = float(np.median(fb_pts[:, 0]))
    fb_neck_pts = fb_pts[
        (fb_pts[:, 2] >= tgt_neck_z - 0.04)
        & (fb_pts[:, 2] <= tgt_neck_z + 0.05)
        & (np.abs(fb_pts[:, 0] - fb_cx) <= 0.11)
    ]
    if len(fb_neck_pts) >= 8:
        fit_neck_pos = Vector((
            float(np.median(fb_neck_pts[:, 0])),
            float(np.median(fb_neck_pts[:, 1])),
            float(tgt_neck_z),
        ))
    else:
        fit_neck_pos = Vector((fb_cx, float(src_neck_pos.y), float(tgt_neck_z)))

    # Clear inherited attach constraints so uniform transform & left placement stay exact
    if fit_head_arm is not None:
        for pb in fit_head_arm.pose.bones:
            for c in [c for c in pb.constraints if c.name == "RL_AttachToBody"]:
                pb.constraints.remove(c)

    # Apply one clean uniform similarity transform to head root (moves all 9 meshes, bones & shape keys coherently)
    mat_adjust = (
        Matrix.Translation(fit_neck_pos)
        @ Matrix.Diagonal((scale_factor, scale_factor, scale_factor, 1.0))
        @ Matrix.Translation(-src_neck_pos)
    )
    roots = [fit_head_arm] if fit_head_arm is not None else fit_head_meshes
    for root in roots:
        root.matrix_world = mat_adjust @ root.matrix_world
    context.view_layer.update()

    # Gently drape ONLY the lower overlapping chest/shoulder cape onto FitBody (zero bat-wing spikes!)
    cape_verts = _drape_head_cape_to_body(head_main, fit_body_mesh, fit_neck_pos.z)

    h_post = _mesh_world_verts(head_main)
    sk_count = max(len(head_main.data.shape_keys.key_blocks) - 1, 0) if head_main.data.shape_keys else 0
    return {
        "skipped": False,
        "mode": "uniform_similarity_plus_cape_drape",
        "scale_factor": round(scale_factor, 4),
        "cape_verts_draped": cape_verts,
        "shape_keys_preserved": sk_count,
        "skull_h_m": round(float(h_post[:, 2].max() - fit_neck_pos.z), 3),
        "head_z_range": [round(float(h_post[:, 2].min()), 3), round(float(h_post[:, 2].max()), 3)],
        "fit_neck_z": round(float(fit_neck_pos.z), 3),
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


def fit_dna_to_custom_mesh(
    context,
    target_mesh: bpy.types.Object,
    body_only: bool = True,
    keep_dna_height: bool = True,
    surface_fit: float = 0.85,
    smooth_passes: int = 4,
    gap: float = 0.35,
) -> dict[str, Any]:
    """Fit DNA Body (+ smooth non-destructive DNA Head) onto target mesh proportions, placed left of MHC."""
    if target_mesh is None or target_mesh.type != "MESH":
        raise ValueError("Select a target Custom Mesh object first.")

    src_body_mesh, src_body_arm, src_head_arm = _find_source_mhc(context, exclude_obj=target_mesh)
    if src_body_mesh is None:
        raise RuntimeError("No source DNA Body mesh found in scene. Import Head/Body DNA first.")

    src_head_children = [c for c in src_head_arm.children if c.type == "MESH"] if src_head_arm is not None else []
    src_all_objs = [src_body_mesh] + src_head_children
    mhc_bbox = _collection_bbox(src_all_objs)
    mhc_total_h = max(mhc_bbox[5] - mhc_bbox[4], 0.5)

    tgt_bbox = _world_bbox(target_mesh)
    tgt_total_h = max(tgt_bbox[5] - tgt_bbox[4], 0.1)
    scale_to_mhc = (mhc_total_h / tgt_total_h) if keep_dna_height else 1.0

    src_lms = body_landmarks.detect_body_landmarks(src_body_mesh, body_only_headless=True)
    tgt_lms = body_landmarks.get_active_landmarks()
    if not tgt_lms:
        tgt_lms = body_landmarks.detect_body_landmarks(target_mesh, body_only_headless=False)

    origin_offset = ue_conform_bridge.get_origin_offset(target_mesh)
    tgt_lms_norm = {k: (v - origin_offset) * scale_to_mhc for k, v in tgt_lms.items()}

    # Non-destructive target vertices in normalized canonical space
    off_np = np.array([origin_offset.x, origin_offset.y, origin_offset.z], dtype=np.float64)
    tgt_pts_norm = (_mesh_world_verts(target_mesh) - off_np) * scale_to_mhc
    tgt_neck_z = float(tgt_lms_norm["neck_base"].z)

    pair_keys = [
        k for k in (
            "neck_base", "chest", "shoulder_l", "elbow_l", "wrist_l", "hand_l",
            "shoulder_r", "elbow_r", "wrist_r", "hand_r",
            "pelvis", "hip_l", "hip_r", "knee_l", "knee_r",
            "ankle_l", "ankle_r", "toe_l", "toe_r", "heel_l", "heel_r",
        )
        if k in src_lms and k in tgt_lms_norm
    ]
    src_pts = np.array([tuple(src_lms[k]) for k in pair_keys], dtype=np.float64)
    dst_pts = np.array([tuple(tgt_lms_norm[k]) for k in pair_keys], dtype=np.float64)
    rbf = _BiharmonicRBF3D(src_pts, dst_pts, reg=2e-4)

    base_name = target_mesh.name
    coll = _create_fitted_collection(context, base_name)
    created_objs: list[bpy.types.Object] = []

    # 1. Duplicate & warp DNA Body (RBF + BVHTree surface fit limited to BODY zone below neck plane)
    body_children = [c for c in src_body_arm.children if c.type == "MESH"] if src_body_arm else [src_body_mesh]
    fit_body_arm, fit_body_meshes = _duplicate_hierarchy(src_body_arm, body_children, coll, f"{base_name}_FitBody")
    if fit_body_arm is not None:
        _warp_armature_bones(context, fit_body_arm, rbf)
        created_objs.append(fit_body_arm)
    for bm in fit_body_meshes:
        _warp_mesh_vertices(bm, rbf, warp_shape_keys=False)
        created_objs.append(bm)

    fit_body_main = max(fit_body_meshes, key=lambda o: len(o.data.vertices))
    lm_err_m = float(np.max(np.linalg.norm(rbf.eval(src_pts) - dst_pts, axis=1)))

    surf_stats = {"mean_before_m": 0.0, "p95_before_m": 0.0, "mean_after_m": 0.0, "p95_after_m": 0.0}
    if surface_fit > 0.0:
        # Non-destructive body zone cutoff: z <= neck_base.z + small overlap
        body_bvh = _build_target_bvh_canonical(
            target_mesh,
            origin_offset,
            scale_to_mhc=scale_to_mhc,
            z_clip_max=tgt_neck_z + 0.05 * mhc_total_h,
        )
        surf_stats = _surface_volume_fit(
            fit_body_main,
            body_bvh,
            strength=float(surface_fit),
            smooth_passes=int(smooth_passes),
        )

    context.view_layer.update()

    # 2. When Body Only is checked: fit DNA Head smoothly across all 9 meshes + head bones + shape keys
    head_info: dict[str, Any] = {}
    fit_head_arm = None
    fit_head_meshes: list[bpy.types.Object] = []
    if body_only and src_head_arm is not None:
        fit_head_arm, fit_head_meshes = _duplicate_hierarchy(src_head_arm, src_head_children, coll, f"{base_name}_FitHead")
        head_info = _fit_dna_head_non_destructive(
            context,
            fit_head_arm,
            fit_head_meshes,
            tgt_pts_norm,
            tgt_neck_z,
            fit_body_main,
        )
        if fit_head_arm is not None:
            created_objs.append(fit_head_arm)
        created_objs.extend(fit_head_meshes)

    shift = _place_collection_left_of(context, created_objs, src_all_objs, gap=gap)
    final_bbox = _collection_bbox(created_objs)

    return {
        "collection": coll.name,
        "scale_to_mhc": round(scale_to_mhc, 4),
        "mhc_height_m": round(mhc_total_h, 4),
        "fitted_height_m": round(final_bbox[5] - final_bbox[4], 4),
        "fitted_body_mesh": fit_body_main.name,
        "fitted_body_verts": len(fit_body_main.data.vertices),
        "fitted_head_meshes": len(fit_head_meshes),
        "landmark_pairs": len(pair_keys),
        "rbf_max_landmark_err_m": round(lm_err_m, 6),
        "surface_fit": surf_stats,
        "head_fit": head_info,
        "shift_xyz": tuple(round(v, 4) for v in shift),
    }