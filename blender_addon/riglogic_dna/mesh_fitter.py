"""Pure-Blender DNA Body + Head fitter (watertight target proxy, bone-masked hands/toes, exact 92-vert seam stitch).

- Non-destructively normalizes the target mesh height to match source MHC height when
  keep_dna_height=True (so the fitted character keeps DNA height with custom proportions).
- Body zone: 21-landmark RBF + bone-weight-masked surface fit onto a watertight Voxel-Remesh
  proxy of the target (clothes, double layers and internal shells collapse into one outer
  surface) using inside/outside-aware, normal-consistent projection (100% protects
  palms/fingers/toes from collapse) + Taubin smoothing. Hands ride rigidly on the fitted wrist.
- Head zone:
    * body_only=True: preserves MHC facial identity & spherical eyeballs. The head is scaled about
      its own shoulder seam loop and landed on the fitted body loop, its neck is squashed/thickened
      onto the target neck (chin on the target jaw line, face rigid above the chin), and the exact
      92-vertex seam is stitched 1-to-1 (0.0 mm gap).
    * body_only=False: smooth low-frequency 3D head-envelope RBF anchored to FitBody's
      seam + target skull bounds (keeping eyeballs spherical and warping all shape keys via
      local Jacobian), followed by exact 92-vertex seam stitching.
- Places the new fitted character to the LEFT (-X) of source MHC.
- Never modifies source MHC, CustomMesh, or original .dna files.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import body_landmarks, ue_conform_bridge


_HAND_VG_TOKENS = ("hand_", "thumb_", "index_", "middle_", "ring_", "pinky_")
_PALM_VG_TOKENS = ("hand_", "metacarpal", "palm")  # the smooth slab of the hand; everything else in _HAND_VG_TOKENS is fingers
_TOE_VG_TOKENS = ("toe_", "bigtoe_", "indextoe_", "middletoe_", "ringtoe_", "littletoe_", "ball_")
RAY_NEAREST_RATIO = 2.5  # inside a solid, a normal-ray exit farther than this x nearest wall is foreign tissue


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


def _vertex_group_weight_sum(
    obj: bpy.types.Object,
    tokens: tuple[str, ...],
    side: str | None = None,
    exclude: tuple[str, ...] | None = None,
) -> np.ndarray:
    me = obj.data
    n = len(me.vertices)
    weights = np.zeros(n, dtype=np.float64)
    if not obj.vertex_groups:
        return weights

    def _match(name: str) -> bool:
        low = name.lower()
        return (
            any(tok in low for tok in tokens)
            and (side is None or low.endswith(f"_{side}"))
            and (exclude is None or not any(tok in low for tok in exclude))
        )

    matched = {vg.index for vg in obj.vertex_groups if _match(vg.name)}
    if not matched:
        return weights
    for i, v in enumerate(me.vertices):
        w = 0.0
        for g in v.groups:
            if g.group in matched:
                w += g.weight
        if w > 0.0:
            weights[i] = min(w, 1.0)
    return weights


def _extract_seam_pair_indices(
    body_obj: bpy.types.Object,
    head_obj: bpy.types.Object,
    max_pair_dist: float = 2e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Pair the matching open boundary edge-loop vertices between body_lod0 and head_lod0."""
    def _boundary_pts(obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray]:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        mw = obj.matrix_world
        pairs = [(v.index, mw @ v.co) for v in bm.verts if v.is_boundary]
        bm.free()
        if not pairs:
            return np.empty((0,), dtype=np.int64), np.empty((0, 3), dtype=np.float64)
        idx = np.array([p[0] for p in pairs], dtype=np.int64)
        pts = np.array([(p[1].x, p[1].y, p[1].z) for p in pairs], dtype=np.float64)
        return idx, pts

    b_idx, b_pts = _boundary_pts(body_obj)
    h_idx, h_pts = _boundary_pts(head_obj)
    if len(b_idx) == 0 or len(h_idx) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)

    dists = np.linalg.norm(h_pts[:, None, :] - b_pts[None, :, :], axis=2)
    nearest = dists.argmin(axis=1)
    min_d = dists[np.arange(len(h_idx)), nearest]
    valid = min_d <= max_pair_dist
    return b_idx[nearest[valid]], h_idx[valid]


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


def _remap_armature_bones(context, arm_obj: bpy.types.Object, fn) -> None:
    """Apply a world-space point map fn(N,3)->(N,3) to every bone head and tail.

    Each bone is set explicitly: connected children do not follow a moved parent via the API.
    """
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
        to_w = lambda pts_l: pts_l @ mw[:3, :3].T + mw[:3, 3]
        to_l = lambda pts_w: pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]
        heads_l = np.array([tuple(eb.head) for eb in ebs], dtype=np.float64)
        tails_l = np.array([tuple(eb.tail) for eb in ebs], dtype=np.float64)
        stacked = np.vstack([heads_l, tails_l])
        mapped_l = to_l(fn(to_w(stacked)))
        heads_new, tails_new = mapped_l[: len(ebs)], mapped_l[len(ebs) :]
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


def _warp_armature_bones(context, arm_obj: bpy.types.Object, rbf: _BiharmonicRBF3D) -> None:
    _remap_armature_bones(context, arm_obj, rbf.eval)


def _sync_head_collar_bones(
    context,
    fit_head_arm: bpy.types.Object | None,
    fit_body_arm: bpy.types.Object | None,
    bone_names: tuple[str, ...] = ("spine_04", "spine_05", "clavicle_l", "clavicle_r", "neck_01"),
) -> None:
    """Copy shared lower-neck/collar bone positions from FitBody_Armature onto FitHead_Armature."""
    if fit_head_arm is None or fit_body_arm is None:
        return
    body_pose_world: dict[str, tuple[Vector, Vector]] = {}
    bm_w = fit_body_arm.matrix_world
    for bname in bone_names:
        b = fit_body_arm.data.bones.get(bname)
        if b is not None:
            body_pose_world[bname] = (bm_w @ b.head_local, bm_w @ b.tail_local)
    if not body_pose_world:
        return

    prev_active = context.view_layer.objects.active
    prev_mode = prev_active.mode if prev_active is not None else None
    try:
        if prev_active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.objects.active = fit_head_arm
        bpy.ops.object.mode_set(mode="EDIT")
        hm_inv = fit_head_arm.matrix_world.inverted()
        for bname, (wh, wt) in body_pose_world.items():
            eb = fit_head_arm.data.edit_bones.get(bname)
            if eb is not None:
                h = hm_inv @ wh
                t = hm_inv @ wt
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


_PROXY_VOXEL_FRACTION = 0.0018  # proxy voxel size as a fraction of target height (~2 mm for a 1.13 m scan)


def _build_target_proxy_mesh(target_obj: bpy.types.Object, voxel_size: float, coll: bpy.types.Collection) -> bpy.types.Mesh | None:
    """Watertight outer-surface proxy of the target via OpenVDB Voxel Remesh.

    Scans routinely contain several shells, double layers (clothes over skin) and holes; projecting
    straight onto them snaps vertices onto interior surfaces. The remesher unions everything into one
    manifold outer surface accurate to about half a voxel. The proxy object only exists for the
    duration of the evaluation and is removed again.
    """
    proxy = target_obj.copy()  # shares mesh data; modifiers are per-object
    proxy.name = f"_RL_PROXY_{target_obj.name}"
    proxy.parent = None
    proxy.matrix_world = target_obj.matrix_world.copy()
    proxy.modifiers.clear()
    proxy.hide_render = True
    coll.objects.link(proxy)
    try:
        proxy.hide_set(True)
    except RuntimeError:
        pass
    try:
        rm = proxy.modifiers.new("RLProxy", 'REMESH')
        rm.mode = 'VOXEL'
        rm.voxel_size = float(voxel_size)
        rm.use_smooth_shade = False
        rm.adaptivity = 0.0
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        return bpy.data.meshes.new_from_object(proxy.evaluated_get(dg), depsgraph=dg)
    except Exception:
        return None
    finally:
        bpy.data.objects.remove(proxy, do_unlink=True)


def _build_target_bvh_canonical(
    target_obj: bpy.types.Object,
    origin_offset: Vector,
    scale_to_mhc: float,
    z_clip_max: float | None = None,
    coll: bpy.types.Collection | None = None,
    voxel_size: float | None = None,
) -> tuple[BVHTree, int, bool]:
    """BVH of the target's outer surface in canonical (centred, DNA-height) space.

    With voxel_size > 0 the target is first solidified into a watertight proxy (clothes, double
    layers and internal shells collapse into one outer surface). Faces whose centroid lies above
    z_clip_max are dropped so e.g. a target head can never attract the DNA shoulder seam.
    Returns (bvh, face_count, used_proxy).
    """
    mw = np.array(target_obj.matrix_world, dtype=np.float64)
    off = np.array([origin_offset.x, origin_offset.y, origin_offset.z], dtype=np.float64)
    proxy_mesh = None
    if voxel_size and voxel_size > 0.0:
        host = coll or (target_obj.users_collection[0] if target_obj.users_collection else bpy.context.scene.collection)
        proxy_mesh = _build_target_proxy_mesh(target_obj, voxel_size, host)
        if proxy_mesh is not None and len(proxy_mesh.polygons) == 0:
            bpy.data.meshes.remove(proxy_mesh)
            proxy_mesh = None
    me = proxy_mesh if proxy_mesh is not None else target_obj.data
    try:
        n = len(me.vertices)
        flat = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("co", flat)
        pts_c = (flat.reshape((n, 3)) @ mw[:3, :3].T + mw[:3, 3] - off) * scale_to_mhc
        polys = [tuple(p.vertices) for p in me.polygons]
        if z_clip_max is not None and polys:
            try:
                idx = np.array(polys, dtype=np.int32)
                polys = [polys[i] for i in np.nonzero(pts_c[idx, 2].mean(axis=1) <= z_clip_max)[0]]
            except ValueError:  # mixed polygon sizes
                polys = [p for p in polys if float(pts_c[list(p), 2].mean()) <= z_clip_max]
        return BVHTree.FromPolygons(pts_c.tolist(), polys), len(polys), proxy_mesh is not None
    finally:
        if proxy_mesh is not None:
            bpy.data.meshes.remove(proxy_mesh)


def _slice_xwidth(pts: np.ndarray, z_center: float, half_band: float) -> float:
    s = pts[np.abs(pts[:, 2] - z_center) <= half_band]
    if len(s) < 6:
        return float("inf")
    return float(s[:, 0].max() - s[:, 0].min())


def _target_has_head(pts: np.ndarray, neck_z: float) -> bool:
    """True when the silhouette above the neck is wider than the neck itself, i.e. a jaw/skull is present.

    The neck width is sampled *below* the narrowest-slice landmark because earlobes and the jaw
    underside inflate a slice taken exactly at the jaw line.
    """
    z = pts[:, 2]
    h = max(float(z.max() - z.min()), 0.1)
    band = max(0.004 * h, 0.004)
    neck_w = _slice_xwidth(pts, neck_z - 0.02 * h, band)
    head_w = _slice_xwidth(pts, neck_z + 0.03 * h, band)
    return bool(np.isfinite(head_w) and np.isfinite(neck_w) and head_w > 1.10 * neck_w)


def _target_neck_base_z(pts: np.ndarray, shoulder_z: float, jaw_z: float) -> float:
    """Lowest slice above the shoulders where the X-width has narrowed to the neck (traps -> neck)."""
    z = pts[:, 2]
    h = max(float(z.max() - z.min()), 0.1)
    band = max(0.004 * h, 0.004)
    zs = np.arange(shoulder_z, jaw_z + band, 0.0025 * h)
    widths = np.array([_slice_xwidth(pts, float(zc), band) for zc in zs])
    finite = np.isfinite(widths)
    if finite.sum() < 4:
        return float(jaw_z)
    limit = 1.08 * float(widths[finite].min())
    hit = np.nonzero(finite & (widths <= limit))[0]
    return float(zs[hit[0]]) if len(hit) else float(jaw_z)


def _measure_bvh_distance(pts_w: np.ndarray, bvh: BVHTree, mask: np.ndarray | None = None) -> dict[str, float]:
    eval_pts = pts_w[mask > 0.1] if (mask is not None and np.any(mask > 0.1)) else pts_w
    dists = np.empty(len(eval_pts), dtype=np.float64)
    for i, row in enumerate(eval_pts):
        loc, _nrm, _idx, d = bvh.find_nearest(Vector((float(row[0]), float(row[1]), float(row[2]))))
        dists[i] = float(d) if loc is not None else 0.0
    return {
        "mean": float(dists.mean()),
        "p95": float(np.percentile(dists, 95)),
        "p99": float(np.percentile(dists, 99)),
        "max": float(dists.max()),
    }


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


def _compute_body_fit_mask(
    mesh_obj: bpy.types.Object,
    pts_w: np.ndarray,
    arm_obj: bpy.types.Object | None,
    seam_indices: np.ndarray | None,
    collar_fit: float = 0.9,
    palm_fit: float = 0.55,
) -> np.ndarray:
    """Smooth surface-fit weight: 0 on fingers/toes, partial on the palm, smooth fade across the wrist.

    Fingers are fully protected by bone weights (their pose never matches a scan's, so projecting them
    would collapse them), the palm is a smooth slab and is fitted partially so a slender DNA hand
    fills out a bulkier target hand, and there is no distance cuff at the wrist so the DNA wrist ring
    is expanded onto the target wrist instead of being frozen inside the forearm. The shoulder seam
    loop is slightly damped so the DNA head's neck does not have to flare all the way to a much
    thicker target neck.
    """
    n = len(pts_w)
    min_z = float(pts_w[:, 2].min())
    max_z = float(pts_w[:, 2].max())
    body_h = max(max_z - min_z, 0.2)

    def _smoothstep(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    vg_finger = _vertex_group_weight_sum(mesh_obj, _HAND_VG_TOKENS, exclude=_PALM_VG_TOKENS)
    vg_palm = _vertex_group_weight_sum(mesh_obj, _PALM_VG_TOKENS)
    if np.any(vg_finger > 0.02) or np.any(vg_palm > 0.02):
        w_hand = 1.0 - _smoothstep((vg_finger - 0.15) / 0.60)
        w_hand *= 1.0 - float(palm_fit) * _smoothstep((vg_palm - 0.20) / 0.60)
    else:
        max_x_abs = max(float(np.abs(pts_w[:, 0]).max()), 0.2)
        w_hand = 1.0 - np.clip((np.abs(pts_w[:, 0]) - 0.72 * max_x_abs) / (0.12 * max_x_abs), 0.0, 1.0)

    vg_toe = _vertex_group_weight_sum(mesh_obj, _TOE_VG_TOKENS)
    if np.any(vg_toe > 0.02):
        w_toe = 1.0 - np.clip(vg_toe / 0.12, 0.0, 1.0)
    else:
        w_toe = np.ones(n, dtype=np.float64)

    w_sole = np.clip((pts_w[:, 2] - (min_z + 0.008 * body_h)) / (0.020 * body_h), 0.35, 1.0)

    w_neck = np.ones(n, dtype=np.float64)
    if seam_indices is not None and len(seam_indices) > 0:
        seam_z = float(pts_w[seam_indices, 2].mean())
        w_neck = 1.0 - (1.0 - float(collar_fit)) * _smoothstep((pts_w[:, 2] - (seam_z - 0.09)) / 0.09)

    return w_hand * w_toe * w_sole * w_neck


def _compatible_wall_hit(
    p: Vector, n_vec: Vector, bvh: BVHTree, ray_max: float, loc: Vector, loc_nrm: Vector, dist: float
) -> Vector | None:
    """Wall point a vertex reaches along its own normal, or None.

    An inside vertex exits along +n, an outside one enters along -n; the wall must face the same way
    as the vertex normal (dot > 0.2) so limbs never snap onto the far side of a narrow gap or onto an
    opposite-facing wall, and for an inside vertex it must lie within RAY_NEAREST_RATIO of the nearest
    wall (a compatible wall far beyond it is foreign tissue - e.g. a torso vertex buried in a target
    arm whose +n ray finds the arm's outer wall).
    """
    inside = (p - loc).dot(loc_nrm) < 0.0
    hit, hit_nrm, _fi, hit_dist = bvh.ray_cast(p, n_vec if inside else -n_vec, ray_max)
    if hit is not None and hit_nrm.dot(n_vec) > 0.2 and (not inside or hit_dist <= RAY_NEAREST_RATIO * dist):
        return hit
    return None


def _project_to_outer_surface(
    pts_w: np.ndarray,
    nrms_w: np.ndarray,
    mask: np.ndarray,
    bvh: BVHTree,
    ray_max: float,
    near_max: float,
    step: float,
    max_step: float,
    trust_normal: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Pull each masked vertex toward the nearest *compatible* wall of a watertight target.

    A vertex inside the solid exits along +n, one outside enters along -n; the wall hit must face the
    same way as the vertex normal (dot > 0.2) so limbs never snap onto the far side of a narrow gap or
    onto an opposite-facing wall. Fallbacks: an inside vertex takes the nearest surface point (for a
    vertex inside a solid the nearest wall is always a legitimate way out - this is what flattens
    ridges with sideways-facing flanks such as genitals onto a clothed target), an outside vertex only
    takes it when that patch faces the same way. Two guards keep the ray honest for inside vertices:
    the exit must be within RAY_NEAREST_RATIO of the nearest wall (a compatible wall far beyond it is
    foreign tissue - e.g. a torso vertex buried in a target arm whose +n ray finds the arm's outer
    wall), and vertices flagged in trust_normal=False have locally incoherent normals (a tangled
    armpit web inside a fused target arm/torso mass) and skip the ray entirely. Moves are capped at
    max_step so nothing jumps across the body in one iteration.
    """
    new = pts_w.copy()
    hits = 0
    for i in np.nonzero(mask > 1e-3)[0]:
        p = Vector(pts_w[i].tolist())
        n_vec = Vector(nrms_w[i].tolist())
        loc, loc_nrm, _fi, dist = bvh.find_nearest(p, near_max)
        if loc is None:
            continue
        inside = (p - loc).dot(loc_nrm) < 0.0
        best = None
        if trust_normal is None or trust_normal[i]:
            best = _compatible_wall_hit(p, n_vec, bvh, ray_max, loc, loc_nrm, dist)
        if best is None and (inside or loc_nrm.dot(n_vec) > 0.1):
            best = loc
        if best is None:
            continue
        disp = best - p
        length = disp.length
        if length > max_step:
            disp = disp * (max_step / length)
        new[i] = pts_w[i] + np.array(disp) * step
        hits += 1
    return new, hits


def _align_protected_hands(
    pts_before: np.ndarray, pts_after: np.ndarray, vg_finger: np.ndarray, vg_palm: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Carry fully protected finger vertices along with the net displacement of their partially fitted palm.

    The palm is a smooth slab and is surface-fitted; the fingers stay rigid, so they must follow
    wherever the fitted palm ended up.
    """
    follow = vg_finger > 0.4
    anchor = vg_palm > 0.6
    if not follow.any() or not anchor.any():
        return pts_after, np.zeros(3)
    shift = (pts_after[anchor] - pts_before[anchor]).mean(axis=0)
    t = np.clip((vg_finger - 0.4) / 0.3, 0.0, 1.0)
    w = (t * t * (3.0 - 2.0 * t))[:, None]
    return pts_after + w * shift, shift


def _translate_bones_by(context, arm_obj, tokens: tuple[str, ...], side: str, delta_world: np.ndarray) -> int:
    """Move every <token>_<side> bone (hand + fingers) rigidly by a world-space delta.

    Each bone is set explicitly because connected children do not follow a moved parent via the API.
    """
    if arm_obj is None or float(np.linalg.norm(delta_world)) < 1e-6:
        return 0
    d_local = arm_obj.matrix_world.to_3x3().inverted() @ Vector([float(v) for v in delta_world])
    moved = 0
    prev_active = context.view_layer.objects.active
    prev_mode = prev_active.mode if prev_active is not None else None
    try:
        if prev_active is not None and prev_mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        for eb in arm_obj.data.edit_bones:
            low = eb.name.lower()
            if low.endswith(f"_{side}") and any(tok in low for tok in tokens):
                eb.head = eb.head + d_local
                eb.tail = eb.tail + d_local
                moved += 1
        bpy.ops.object.mode_set(mode="OBJECT")
    finally:
        if prev_active is not None and prev_active.name in bpy.data.objects:
            context.view_layer.objects.active = prev_active
            if prev_mode and prev_mode != "OBJECT":
                try:
                    bpy.ops.object.mode_set(mode=prev_mode)
                except RuntimeError:
                    pass
    return moved


def _normal_coherence(nrms_w: np.ndarray, u: np.ndarray, v: np.ndarray, deg: np.ndarray, min_coherence: float = 0.6) -> np.ndarray:
    """Per-vertex flag: normal coherent with its edge neighbours (|mean neighbour normal| > min).

    Smooth skin is well above the threshold; tangled patches (armpit web buried inside a fused target
    arm/torso mass, collapsed folds) fall below it, and random orientations average ~1/sqrt(degree).
    """
    acc = np.zeros_like(nrms_w)
    np.add.at(acc, u, nrms_w[v])
    np.add.at(acc, v, nrms_w[u])
    return np.linalg.norm(acc, axis=1) / deg > float(min_coherence)


def _find_stuck_vertices(
    pts_w: np.ndarray, nrms_w: np.ndarray, mask: np.ndarray, bvh: BVHTree, ray_max: float, near_max: float, stuck_dist: float = 0.015
) -> np.ndarray:
    """Vertices of a midline fold/groove that the target does not have (e.g. genitals under shorts).

    A vertex is stuck when it is buried inside the target, has no compatible normal-ray exit, no wall
    within stuck_dist, and its normal points across the body midline with nothing in the way: such a
    surface can only exist where the target has a matching groove. For these the nearest wall is
    ambiguous (a fold on the pelvis's medial axis is equidistant from the front and the back), so the
    nearest-point fallback would shred the fold across the body. Inner-thigh vertices are not caught
    because their ray hits their own thigh wall before reaching the midline. Stuck patches are
    protected during the fit and relaxed open afterwards by _relax_stuck_patch.
    """
    stuck = np.zeros(len(pts_w), dtype=bool)
    cx = float(np.median(pts_w[:, 0]))
    for i in np.nonzero(mask > 0.5)[0]:
        p = Vector(pts_w[i].tolist())
        n_vec = Vector(nrms_w[i].tolist())
        loc, loc_nrm, _fi, dist = bvh.find_nearest(p, near_max)
        if loc is None or (p - loc).dot(loc_nrm) >= 0.0:
            continue
        hit, hit_nrm, _fi, hit_dist = bvh.ray_cast(p, n_vec, ray_max)
        if hit is not None and hit_nrm.dot(n_vec) > 0.2 and hit_dist <= RAY_NEAREST_RATIO * dist:
            continue
        if dist <= stuck_dist or abs(n_vec.x) < 1e-6:
            continue
        t_cross = (cx - p.x) / n_vec.x
        if 0.0 < t_cross < (hit_dist if hit is not None else ray_max):
            stuck[i] = True
    return stuck


def _ray_guided_targets(
    pts0: np.ndarray, nrms0: np.ndarray, region: np.ndarray, bvh: BVHTree, ray_max: float, near_max: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-region-vertex wall target reached by the vertex's own normal ray from its pre-fit position.

    A vertex's own facing is the most reliable guide to which enclosing wall it belongs on (a
    downward-facing genital underside belongs on the crotch underside, a pubic vertex on the shorts
    front), so the stuck-patch relax pulls it there instead of to whatever wall happens to be nearest
    from the harmonic sheet (which collapses a horizontal shelf onto the front panel). Vertices whose
    ray finds no compatible wall (the stuck core itself, fallback fringe) get no target. Returns
    (has_target, targets).
    """
    has = np.zeros(len(pts0), dtype=bool)
    targets = pts0.copy()
    for i in np.nonzero(region)[0]:
        p = Vector(pts0[i].tolist())
        n_vec = Vector(nrms0[i].tolist())
        loc, loc_nrm, _fi, dist = bvh.find_nearest(p, near_max)
        if loc is None:
            continue
        hit = _compatible_wall_hit(p, n_vec, bvh, ray_max, loc, loc_nrm, dist)
        if hit is not None:
            has[i] = True
            targets[i] = hit
    return has, targets


def _grow_edge_rings(region: np.ndarray, u: np.ndarray, v: np.ndarray, rings: int) -> np.ndarray:
    """Dilate a vertex mask by `rings` edge rings."""
    out = region.copy()
    for _ in range(max(int(rings), 0)):
        grow = out.copy()
        grow[u[out[v]]] = True
        grow[v[out[u]]] = True
        out = grow
    return out


def _connected_components(mask: np.ndarray, u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
    """Edge-connected components of a vertex mask as index arrays, largest first."""
    sel = mask[u] & mask[v]
    adj: dict[int, list[int]] = {}
    for a, b in zip(u[sel].tolist(), v[sel].tolist()):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen: set[int] = set()
    comps: list[np.ndarray] = []
    for i in np.nonzero(mask)[0].tolist():
        if i in seen:
            continue
        seen.add(i)
        stack = [i]
        comp: list[int] = []
        while stack:
            k = stack.pop()
            comp.append(k)
            for j in adj.get(k, ()):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        comps.append(np.array(comp, dtype=np.int64))
    comps.sort(key=len, reverse=True)
    return comps


def _relax_stuck_patch(
    pts_w: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    region: np.ndarray,
    bvh: BVHTree,
    guide_mask: np.ndarray | None = None,
    guide_targets: np.ndarray | None = None,
    unfold_iters: int = 400,
    conform_iters: int = 12,
    even_iters: int = 8,
    target_smooth: float = 0.5,
) -> np.ndarray:
    """Spread a protected no-counterpart patch (e.g. genitals under shorts) across the walls that enclose it.

    The target has no groove here, so the patch cannot keep its shape: it must be spread over the
    enclosing walls (shorts front, crotch underside, inner thighs). Phase 1 relaxes the patch with its
    fitted neighbours fixed until it converges to the harmonic interpolation of that boundary - one
    coherent, overlap-free sheet. Only then does phase 2 alternate gentle relaxation with a pull toward
    a wall: pulling first would send the two flanks to opposite walls. Guided vertices (see
    _ray_guided_targets) are pulled to the wall their own normal reaches; the rest take the nearest
    wall. Wall targets are blurred across edge neighbours before pulling so adjacent vertices on the
    equidistant line between two walls never split onto different walls (that split shreds the patch
    into a starburst). Phase 3 slides the seated vertices along their walls (tangential Laplacian, then
    re-seat) so slivers and spikes left by the wall choice spread evenly instead of stretching faces.
    Runs on the patch subgraph only.
    """
    n = len(pts_w)
    guided = np.zeros(n, dtype=bool) if guide_mask is None else guide_mask
    involved = _grow_edge_rings(region, u, v, 1)
    inv_idx = np.nonzero(involved)[0]
    local = np.full(n, -1, dtype=np.int64)
    local[involved] = np.arange(int(involved.sum()))
    sel = (local[u] >= 0) & (local[v] >= 0) & (region[u] | region[v])
    lu, lv = local[u[sel]], local[v[sel]]
    m = int(involved.sum())
    deg = np.zeros(m)
    np.add.at(deg, lu, 1)
    np.add.at(deg, lv, 1)
    deg[deg == 0.0] = 1.0
    w = region[involved].astype(np.float64)
    ridx = np.nonzero(region[involved])[0]
    guided_local = guided[inv_idx]
    out = pts_w.copy()
    P = pts_w[involved].copy()

    def _laplacian(lam: float) -> None:
        nonlocal P
        acc = np.zeros_like(P)
        np.add.at(acc, lu, P[lv])
        np.add.at(acc, lv, P[lu])
        P += (lam * w)[:, None] * (acc / deg[:, None] - P)

    for _ in range(unfold_iters):
        _laplacian(0.5)
    for _ in range(conform_iters):
        _laplacian(0.2)
        tgt = P.copy()
        for k in ridx:
            if guided_local[k]:
                tgt[k] = guide_targets[inv_idx[k]]
                continue
            loc = bvh.find_nearest(Vector(P[k].tolist()))[0]
            if loc is not None:
                tgt[k] = loc
        acc = np.zeros_like(P)
        np.add.at(acc, lu, tgt[lv])
        np.add.at(acc, lv, tgt[lu])
        blurred = (1.0 - target_smooth) * tgt + target_smooth * (acc / deg[:, None])
        P[ridx] += 0.5 * (blurred[ridx] - P[ridx])
    for _ in range(even_iters):
        acc = np.zeros_like(P)
        np.add.at(acc, lu, P[lv])
        np.add.at(acc, lv, P[lu])
        d = acc / deg[:, None] - P
        for k in ridx:
            loc, nrm, _fi, _d = bvh.find_nearest(Vector(P[k].tolist()))
            if loc is None:
                continue
            nn = np.array(nrm)
            d[k] -= np.dot(d[k], nn) * nn
        P[ridx] += 0.5 * d[ridx]
        for k in ridx:
            loc = bvh.find_nearest(Vector(P[k].tolist()))[0]
            if loc is not None:
                P[k] += 0.5 * (np.array(loc) - P[k])
    out[involved] = P
    return out


def _surface_volume_fit(
    mesh_obj: bpy.types.Object,
    target_bvh: BVHTree,
    arm_obj: bpy.types.Object | None = None,
    seam_indices: np.ndarray | None = None,
    strength: float = 0.85,
    smooth_passes: int = 4,
    relax_rings: int = 3,
    min_stuck_component: int = 8,
) -> dict[str, Any]:
    """Project the RBF-aligned body onto a watertight target surface, smoothing between later passes.

    Projection-only passes first (deeply buried regions reach the surface without being smoothed back
    into place), then alternating projection + Taubin smoothing, then a final full-strength projection
    with one light smoothing pass. Patches the target has no counterpart for (stuck vertices, plus
    `relax_rings` of neighbours) are then spread harmonically across their enclosing walls, and fully
    protected hands are re-attached to their surface-fitted wrist rings.
    """
    me = mesh_obj.data
    n = len(me.vertices)
    stats: dict[str, Any] = {
        "mean_before_m": 0.0, "p95_before_m": 0.0, "mean_after_m": 0.0, "p95_after_m": 0.0,
        "p99_after_m": 0.0, "max_after_m": 0.0, "stuck_verts": 0, "relax_verts": 0, "relax_guided": 0,
        "hand_shift_m": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    }
    if n == 0 or strength <= 0.0:
        return stats

    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot_w = mw[:3, :3]

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    pts_w = flat.reshape((n, 3)) @ rot_w.T + mw[:3, 3]
    pts_rbf = pts_w.copy()

    mask = _compute_body_fit_mask(mesh_obj, pts_w, arm_obj, seam_indices)

    min_z = float(pts_w[:, 2].min())
    max_z = float(pts_w[:, 2].max())
    body_h = max(max_z - min_z, 0.2)
    ray_max_dist = 0.09 * body_h
    near_max_dist = 0.12 * body_h
    max_step = 0.08 * body_h

    u, v, deg = _build_edge_arrays(me)

    def _write_and_normals() -> np.ndarray:
        me.vertices.foreach_set("co", (pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]).astype(np.float32).ravel())
        me.update()
        nrm_flat = np.empty(n * 3, dtype=np.float64)
        me.vertices.foreach_get("normal", nrm_flat)
        nrms_w = nrm_flat.reshape((n, 3)) @ rot_w.T
        lens = np.linalg.norm(nrms_w, axis=1, keepdims=True)
        lens[lens == 0.0] = 1.0
        return nrms_w / lens

    # Geometry with no counterpart on the target (folds, detail under clothes) is protected and
    # spread over its enclosing walls at the end instead of being shredded by the projection.
    fittable = mask > 0.5
    nrms0 = _write_and_normals()
    stuck = _find_stuck_vertices(pts_w, nrms0, mask, target_bvh, ray_max_dist, near_max_dist)
    # A genuine no-counterpart patch is a cluster; isolated flags are normal-direction noise.
    for comp in _connected_components(stuck, u, v):
        if len(comp) < int(min_stuck_component):
            stuck[comp] = False
    mask = mask * (~stuck)
    before = _measure_bvh_distance(pts_w, target_bvh, mask=mask)

    # Smooth even across the wrist transition (not on fingers themselves)
    smooth_mask = np.clip(mask + 0.15 * (1.0 - mask) * (mask > 0.0), 0.0, 1.0)

    def _project(step: float) -> None:
        nonlocal pts_w
        nrms_w = _write_and_normals()
        trust = _normal_coherence(nrms_w, u, v, deg)
        pts_w, _hits = _project_to_outer_surface(pts_w, nrms_w, mask, target_bvh, ray_max_dist, near_max_dist, step, max_step, trust)

    # Phase 1 - projection only. Regions the RBF buried deeply (a narrow DNA upper back inside a much
    # thicker target torso travels 10+ cm) would be handed back to their still-buried neighbours by
    # smoothing between early passes, so get everything out to the surface first.
    for step_w in (0.5, 0.8, 1.0):
        _project(step_w * strength)
    # Phase 2 - alternate projection with Taubin smoothing to settle jitter and tangled patches.
    for it_idx, step_w in enumerate((0.85, 1.0)):
        _project(step_w * strength)
        passes = smooth_passes if it_idx == 1 else max(2, smooth_passes // 2)
        if passes > 0:
            pts_w = _taubin_smooth_inplace(pts_w, u, v, deg, smooth_mask, iterations=passes)

    # Land on the surface, then one light pass to remove isolated spikes without shrinking detail.
    _project(strength)
    pts_w = _taubin_smooth_inplace(pts_w, u, v, deg, smooth_mask * 0.5, iterations=1)

    # Spread the protected no-counterpart patches across the walls that enclose them. The stuck test
    # is per-vertex (normal direction), so the stuck core is interleaved with neighbours that took the
    # nearest-wall fallback; the relax region is grown a few rings so its fixed boundary lies on clean,
    # directly fitted ground instead of on that interleaved fringe. The seam loop stays stitched and
    # fully protected fingers/toes are never pulled in.
    if stuck.any():
        relax = _grow_edge_rings(stuck, u, v, relax_rings) & fittable
        if seam_indices is not None and len(seam_indices) > 0:
            relax[seam_indices] = False
        guided, guide_targets = _ray_guided_targets(pts_rbf, nrms0, relax, target_bvh, ray_max_dist, near_max_dist)
        pts_w = _relax_stuck_patch(pts_w, u, v, relax, target_bvh, guide_mask=guided, guide_targets=guide_targets)
        stats["relax_verts"] = int(relax.sum())
        stats["relax_guided"] = int(guided.sum())

    hand_shifts: list[np.ndarray] = []
    for side in ("l", "r"):
        vg_finger = _vertex_group_weight_sum(mesh_obj, _HAND_VG_TOKENS, side=side, exclude=_PALM_VG_TOKENS)
        vg_palm = _vertex_group_weight_sum(mesh_obj, _PALM_VG_TOKENS, side=side)
        pts_w, shift = _align_protected_hands(pts_rbf, pts_w, vg_finger, vg_palm)
        hand_shifts.append(shift)

    me.vertices.foreach_set("co", (pts_w @ mw_inv[:3, :3].T + mw_inv[:3, 3]).astype(np.float32).ravel())
    me.update()

    after = _measure_bvh_distance(pts_w, target_bvh, mask=mask)
    stats.update({
        "mean_before_m": round(before["mean"], 5),
        "p95_before_m": round(before["p95"], 5),
        "mean_after_m": round(after["mean"], 5),
        "p95_after_m": round(after["p95"], 5),
        "p99_after_m": round(after["p99"], 5),
        "max_after_m": round(after["max"], 5),
        "stuck_verts": int(stuck.sum()),
        "hand_shift_m": [[round(float(v), 5) for v in s] for s in hand_shifts],
    })
    return stats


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
        x_hi = float(np.percentile(s[:, 0], 96))
        x_lo = float(np.percentile(s[:, 0], 4))
        y_lo = float(np.percentile(s[:, 1], 4))
        y_hi = float(np.percentile(s[:, 1], 96))
        cx = 0.5 * (x_hi + x_lo)
        cy = 0.5 * (y_hi + y_lo)
        out.append([x_hi, cy, zc])
        out.append([x_lo, cy, zc])
        out.append([cx, y_lo, zc])
        out.append([cx, y_hi, zc])
    top = pts[pts[:, 2] >= z_max - 0.03 * h]
    if len(top) > 0:
        out.append([float(top[:, 0].mean()), float(top[:, 1].mean()), float(z_max)])
    else:
        out.append([float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(z_max)])
    return np.array(out, dtype=np.float64)


def _geodesic_ring_distances(me: bpy.types.Mesh, seed_indices: np.ndarray, max_rings: int = 16) -> np.ndarray:
    """BFS edge-ring distance from seed boundary loop on mesh."""
    n = len(me.vertices)
    adj: list[list[int]] = [[] for _ in range(n)]
    e_count = len(me.edges)
    edges = np.empty(e_count * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", edges)
    edges = edges.reshape((e_count, 2))
    for a, b in edges:
        ia, ib = int(a), int(b)
        adj[ia].append(ib)
        adj[ib].append(ia)

    dist = np.full(n, max_rings + 1, dtype=np.int32)
    q: deque[int] = deque()
    for s in seed_indices:
        si = int(s)
        if dist[si] > 0:
            dist[si] = 0
            q.append(si)
    while q:
        cur = q.popleft()
        nd = int(dist[cur]) + 1
        if nd > max_rings:
            continue
        for nb in adj[cur]:
            if dist[nb] > nd:
                dist[nb] = nd
                q.append(nb)
    return dist


def _stitch_head_seam_to_body(
    head_obj: bpy.types.Object,
    fit_body_mesh: bpy.types.Object,
    body_seam_indices: np.ndarray,
    head_seam_indices: np.ndarray,
    chin_stop_z: float,
    max_rings: int = 14,
) -> dict[str, Any]:
    """Pin head_lod0's 92 seam vertices 1-to-1 onto FitBody's 92 seam vertices and blend smoothly up the neck."""
    if len(body_seam_indices) == 0 or len(head_seam_indices) == 0:
        return {"seam_verts": 0, "max_seam_err_mm": 0.0}

    me = head_obj.data
    n = len(me.vertices)
    mw = np.array(head_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot_w = mw[:3, :3]
    rot_inv = mw_inv[:3, :3]

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    orig_local = flat.reshape((n, 3))
    pts_w = orig_local @ rot_w.T + mw[:3, 3]

    fb_pts_w = _mesh_world_verts(fit_body_mesh)
    p_body_seam = fb_pts_w[body_seam_indices]
    p_head_seam = pts_w[head_seam_indices]
    seam_delta = p_body_seam - p_head_seam

    ring_dist = _geodesic_ring_distances(me, head_seam_indices, max_rings=max_rings)
    blend_idx = np.nonzero((ring_dist > 0) & (ring_dist <= max_rings) & (pts_w[:, 2] <= chin_stop_z))[0]

    new_pts_w = pts_w.copy()
    if len(blend_idx) > 0:
        q_pts = pts_w[blend_idx]
        d2 = np.sum((q_pts[:, None, :] - p_head_seam[None, :, :]) ** 2, axis=2) + 1e-5
        inv_d = 1.0 / d2
        inv_d /= inv_d.sum(axis=1, keepdims=True)
        interp_delta = inv_d @ seam_delta

        t = np.clip(ring_dist[blend_idx].astype(np.float64) / float(max_rings), 0.0, 1.0)
        z_fade = np.clip((chin_stop_z - q_pts[:, 2]) / 0.05, 0.0, 1.0)
        w = 0.5 * (1.0 + np.cos(np.pi * t)) * z_fade
        new_pts_w[blend_idx] += w[:, None] * interp_delta

    # Hard-pin exact 92-vertex seam 1-to-1
    new_pts_w[head_seam_indices] = p_body_seam

    # Smooth ONLY interior neck transition rings (ring 0 and upper head stay locked)
    u, v, deg = _build_edge_arrays(me)
    smooth_w = np.zeros(n, dtype=np.float64)
    if len(blend_idx) > 0:
        ring_t = ring_dist[blend_idx].astype(np.float64) / float(max_rings)
        smooth_w[blend_idx] = np.sin(np.pi * np.clip(ring_t, 0.0, 1.0)) * 0.85
    smooth_w[head_seam_indices] = 0.0
    new_pts_w = _taubin_smooth_inplace(new_pts_w, u, v, deg, smooth_w, iterations=4)
    new_pts_w[head_seam_indices] = p_body_seam

    delta_l = (new_pts_w - pts_w) @ rot_inv.T
    new_local = new_pts_w @ rot_inv.T + mw_inv[:3, 3]
    me.vertices.foreach_set("co", new_local.astype(np.float32).ravel())

    if me.shape_keys is not None and len(me.shape_keys.key_blocks) > 0:
        for kb in me.shape_keys.key_blocks:
            sk_flat = np.empty(n * 3, dtype=np.float64)
            kb.data.foreach_get("co", sk_flat)
            kb.data.foreach_set("co", (sk_flat.reshape((n, 3)) + delta_l).astype(np.float32).ravel())

    me.update()
    max_err_mm = float(np.max(np.linalg.norm(new_pts_w[head_seam_indices] - p_body_seam, axis=1))) * 1000.0
    return {"seam_verts": int(len(head_seam_indices)), "max_seam_err_mm": round(max_err_mm, 4)}


def _head_seam_to_chin_offset(head_pts_w: np.ndarray, head_seam_indices: np.ndarray) -> float:
    """Height of the chin above the top of the head's shoulder seam loop (0.0 if it cannot be found).

    The chin is the lowest front-centre vertex clearly in front of the neck's own front surface at
    the loop top, which keeps the throat and the shoulder cape out of the measurement.
    """
    if len(head_seam_indices) == 0:
        return 0.0
    seam = head_pts_w[head_seam_indices]
    loop_top = float(seam[:, 2].max())
    cx = float(seam[:, 0].mean())
    neck = head_pts_w[
        (np.abs(head_pts_w[:, 0] - cx) < 0.05)
        & (head_pts_w[:, 2] >= loop_top - 0.01)
        & (head_pts_w[:, 2] <= loop_top + 0.02)
    ]
    if len(neck) < 10:
        return 0.0
    neck_front_y = float(neck[:, 1].min())
    cand = head_pts_w[
        (np.abs(head_pts_w[:, 0] - cx) < 0.045)
        & (head_pts_w[:, 1] < neck_front_y - 0.01)
        & (head_pts_w[:, 2] > loop_top + 0.01)
    ]
    if len(cand) < 3:
        return 0.0
    return float(cand[:, 2].min() - loop_top)


def _remap_mesh_vertices(mesh_obj: bpy.types.Object, fn) -> None:
    """Apply a world-space point map fn(N,3)->(N,3) to a mesh; every shape key gets the same per-vertex delta."""
    me = mesh_obj.data
    n = len(me.vertices)
    if n == 0:
        return
    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    mw_inv = np.linalg.inv(mw)
    rot_w = mw[:3, :3]
    rot_inv = mw_inv[:3, :3]

    flat = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", flat)
    orig_local = flat.reshape((n, 3))
    orig_world = orig_local @ rot_w.T + mw[:3, 3]
    new_local = fn(orig_world) @ rot_inv.T + mw_inv[:3, 3]
    delta_l = new_local - orig_local

    me.vertices.foreach_set("co", new_local.astype(np.float32).ravel())
    if me.shape_keys is not None and len(me.shape_keys.key_blocks) > 0:
        for kb in me.shape_keys.key_blocks:
            kb_flat = np.empty(n * 3, dtype=np.float64)
            kb.data.foreach_get("co", kb_flat)
            kb.data.foreach_set("co", (kb_flat.reshape((n, 3)) + delta_l).astype(np.float32).ravel())
    me.update()


def _fit_head_neck_to_target(
    context,
    fit_head_arm,
    fit_head_meshes: list[bpy.types.Object],
    head_main: bpy.types.Object,
    head_seam_indices: np.ndarray,
    z_loop_top: float,
    jaw_z: float,
    target_pts_canonical: np.ndarray,
) -> dict[str, Any]:
    """Squash the DNA head's neck onto the target jaw line and thicken it toward the target neck.

    Everything below the chin counts as neck: its height is remapped so the chin lands on the target
    jaw line and its cross-section is scaled elliptically toward the target neck width, fading to 1
    at the chin and laterally away from the neck axis so the shoulder cape stays untouched.
    Everything above the chin rides along rigidly, so the face, eyeballs and all shape keys keep
    their shape. The same map is applied to the head bones.
    """
    h_pts = _mesh_world_verts(head_main)
    seam = h_pts[head_seam_indices]
    cx, cy = float(seam[:, 0].mean()), float(seam[:, 1].mean())
    chin_off = _head_seam_to_chin_offset(h_pts, head_seam_indices)
    h_c = float(np.clip(chin_off, 0.03, 0.16))  # MHC chin height above the loop top
    h_t = float(np.clip(jaw_z - z_loop_top, 0.015, 1.6 * h_c))  # target neck height
    r_c = h_t / h_c
    shift_up = h_c - h_t  # rigid shift applied to everything above the chin

    def _pct_width(a: np.ndarray) -> float:
        return float(np.percentile(a, 95) - np.percentile(a, 5)) if len(a) else 0.0

    mhc_neck = h_pts[
        (np.abs(h_pts[:, 0] - cx) < 0.09)
        & (h_pts[:, 2] >= z_loop_top)
        & (h_pts[:, 2] <= z_loop_top + 0.9 * h_c)
    ]
    tgt_neck = target_pts_canonical[
        (target_pts_canonical[:, 2] >= z_loop_top + 0.004)
        & (target_pts_canonical[:, 2] <= z_loop_top + h_t - 0.004)
        & (np.abs(target_pts_canonical[:, 0] - cx) < 0.12)
    ]
    sx = sy = 1.0
    if len(mhc_neck) > 50 and len(tgt_neck) > 50:
        sx = float(np.clip(_pct_width(tgt_neck[:, 0]) / max(_pct_width(mhc_neck[:, 0]), 1e-3), 0.9, 1.5))
        sy = float(np.clip(_pct_width(tgt_neck[:, 1]) / max(_pct_width(mhc_neck[:, 1]), 1e-3), 0.9, 1.5))

    def _xf(P: np.ndarray) -> np.ndarray:
        out = P.copy()
        h = P[:, 2] - z_loop_top
        below = h <= h_c
        out[below, 2] = z_loop_top + h[below] * r_c
        out[~below, 2] = P[~below, 2] - shift_up
        t = np.clip((out[:, 2] - z_loop_top) / h_t, 0.0, 1.0)
        fade = 1.0 - t * t * (3.0 - 2.0 * t)
        radial = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
        u = np.clip((radial - 0.07) / 0.05, 0.0, 1.0)
        lat = 1.0 - u * u * (3.0 - 2.0 * u)
        w = fade * lat
        out[:, 0] = cx + (P[:, 0] - cx) * (1.0 + (sx - 1.0) * w)
        out[:, 1] = cy + (P[:, 1] - cy) * (1.0 + (sy - 1.0) * w)
        return out

    for hm in fit_head_meshes:
        _remap_mesh_vertices(hm, _xf)
    if fit_head_arm is not None:
        _remap_armature_bones(context, fit_head_arm, _xf)
    context.view_layer.update()
    return {
        "chin_offset_src_m": round(chin_off, 4),
        "neck_height_ratio": round(r_c, 4),
        "neck_widen_xy": [round(sx, 4), round(sy, 4)],
        "chin_z": round(z_loop_top + h_t, 4),
        "chin_stop_z": round(z_loop_top + h_t - 0.005, 4),
    }


def _fit_dna_head_non_destructive(
    context,
    fit_body_arm: bpy.types.Object | None,
    fit_body_mesh: bpy.types.Object,
    fit_head_arm: bpy.types.Object | None,
    fit_head_meshes: list[bpy.types.Object],
    target_pts_canonical: np.ndarray,
    tgt_lms_norm: dict[str, Vector],
    body_seam_indices: np.ndarray,
    head_seam_indices: np.ndarray,
    body_only: bool,
    fit_neck: bool = True,
) -> dict[str, Any]:
    """Anchor DNA Head crown/XY to target head + FitBody seam, optionally fit skull envelope, and stitch 92-vert seam."""
    head_main = max(fit_head_meshes, key=lambda o: len(o.data.vertices))
    h_pts = _mesh_world_verts(head_main)
    fb_pts = _mesh_world_verts(fit_body_mesh)

    if fit_head_arm is not None:
        for pb in fit_head_arm.pose.bones:
            for c in [c for c in pb.constraints if c.name == "RL_AttachToBody"]:
                pb.constraints.remove(c)

    src_neck_pos = None
    if fit_head_arm is not None and "neck_01" in fit_head_arm.data.bones:
        src_neck_pos = fit_head_arm.matrix_world @ fit_head_arm.data.bones["neck_01"].head_local
    if src_neck_pos is None:
        src_neck_pos = Vector((float(np.median(h_pts[:, 0])), float(np.median(h_pts[:, 1])), float(h_pts[:, 2].min()) + 0.09))

    seam_center = (
        fb_pts[body_seam_indices].mean(axis=0)
        if len(body_seam_indices)
        else np.array([float(np.median(fb_pts[:, 0])), float(np.median(fb_pts[:, 1])), float(fb_pts[:, 2].max()) - 0.03])
    )
    fit_seam_mean_z = float(seam_center[2])

    tgt_head_top = tgt_lms_norm.get("head_top")
    tgt_cx = float(tgt_head_top.x) if tgt_head_top is not None else float(seam_center[0])
    tgt_cy = float(tgt_head_top.y) if tgt_head_top is not None else float(seam_center[1])
    tgt_crown_z = float(np.percentile(target_pts_canonical[:, 2], 99.8))

    tgt_head_zone = target_pts_canonical[
        (target_pts_canonical[:, 2] >= max(fit_seam_mean_z + 0.02, tgt_crown_z - 0.25))
        & (np.abs(target_pts_canonical[:, 0] - tgt_cx) <= 0.16)
        & (np.abs(target_pts_canonical[:, 1] - tgt_cy) <= 0.18)
    ]
    if len(tgt_head_zone) < 25:
        tgt_head_zone = target_pts_canonical[target_pts_canonical[:, 2] >= tgt_crown_z - 0.25]

    src_crown_z = float(h_pts[:, 2].max())
    src_skull_pts = h_pts[h_pts[:, 2] >= src_neck_pos.z + 0.03]
    if len(src_skull_pts) < 25:
        src_skull_pts = h_pts
    src_skull_center = Vector((
        float(np.median(src_skull_pts[:, 0])),
        float(np.median(src_skull_pts[:, 1])),
        src_crown_z,
    ))

    src_skull_h = max(src_crown_z - src_neck_pos.z, 0.18)
    tgt_jaw_base_z = max(fit_seam_mean_z + 0.02, tgt_crown_z - 0.265)
    tgt_skull_h = max(tgt_crown_z - tgt_jaw_base_z, 0.18)
    scale_factor = float(np.clip(tgt_skull_h / src_skull_h, 0.88, 1.25))

    tgt_head_cx = float(np.median(tgt_head_zone[:, 0])) if len(tgt_head_zone) else float(seam_center[0])
    tgt_head_cy = float(np.median(tgt_head_zone[:, 1])) if len(tgt_head_zone) else float(seam_center[1])
    dst_crown_anchor = Vector((
        0.35 * float(seam_center[0]) + 0.65 * tgt_head_cx,
        0.35 * float(seam_center[1]) + 0.65 * tgt_head_cy,
        tgt_crown_z,
    ))

    if body_only:
        # Keep the MHC identity: scale about the head's own shoulder seam loop and land that loop on
        # the fitted body loop. (_fit_head_neck_to_target below then puts the chin on the target jaw.)
        h_seam_c = (
            h_pts[head_seam_indices].mean(axis=0)
            if len(head_seam_indices)
            else np.array([src_neck_pos.x, src_neck_pos.y, src_neck_pos.z], dtype=np.float64)
        )
        mat_adjust = (
            Matrix.Translation(Vector(seam_center.tolist()))
            @ Matrix.Diagonal((scale_factor, scale_factor, scale_factor, 1.0))
            @ Matrix.Translation(-Vector(h_seam_c.tolist()))
        )
    else:
        mat_adjust = (
            Matrix.Translation(dst_crown_anchor)
            @ Matrix.Diagonal((scale_factor, scale_factor, scale_factor, 1.0))
            @ Matrix.Translation(-src_skull_center)
        )
    roots = [fit_head_arm] if fit_head_arm is not None else fit_head_meshes
    for root in roots:
        root.matrix_world = mat_adjust @ root.matrix_world
    context.view_layer.update()

    placed_neck_z = float((mat_adjust @ src_neck_pos).z)
    env_z_min = max(fit_seam_mean_z + 0.045, tgt_crown_z - 0.22)

    neck_info: dict[str, Any] = {}
    if body_only and fit_neck and len(body_seam_indices) and len(head_seam_indices):
        h_placed = _mesh_world_verts(head_main)
        z_loop_top = max(float(fb_pts[body_seam_indices][:, 2].max()), float(h_placed[head_seam_indices][:, 2].max()))
        jaw_z = float(tgt_lms_norm["neck_base"].z) if "neck_base" in tgt_lms_norm else z_loop_top + 0.05
        neck_info = _fit_head_neck_to_target(
            context,
            fit_head_arm,
            fit_head_meshes,
            head_main,
            head_seam_indices,
            z_loop_top=z_loop_top,
            jaw_z=jaw_z,
            target_pts_canonical=target_pts_canonical,
        )

    eye_scales: list[float] = []
    if not body_only and len(tgt_head_zone) >= 40 and len(body_seam_indices) >= 16:
        h_placed = _mesh_world_verts(head_main)
        fb_now = _mesh_world_verts(fit_body_mesh)

        step = max(1, len(head_seam_indices) // 16)
        s_seam = h_placed[head_seam_indices[::step]]
        d_seam = fb_now[body_seam_indices[::step]]

        src_env_pts = h_placed[h_placed[:, 2] >= env_z_min - 0.01]
        dst_env_pts = tgt_head_zone[tgt_head_zone[:, 2] >= env_z_min - 0.01]
        if len(src_env_pts) >= 32 and len(dst_env_pts) >= 32:
            src_env = _slice_envelope_points(
                src_env_pts,
                z_fracs=(0.18, 0.45, 0.70, 0.90),
                z_min=env_z_min,
                z_max=float(h_placed[:, 2].max()),
            )
            dst_env = _slice_envelope_points(
                dst_env_pts,
                z_fracs=(0.18, 0.45, 0.70, 0.90),
                z_min=env_z_min,
                z_max=tgt_crown_z,
            )
            rbf_head = _BiharmonicRBF3D(
                np.vstack([s_seam, src_env]),
                np.vstack([d_seam, dst_env]),
                reg=6e-3,
            )
            if fit_head_arm is not None:
                _warp_armature_bones(context, fit_head_arm, rbf_head)
            for hm in fit_head_meshes:
                lname = hm.name.lower()
                if "eyeleft" in lname or "eyeright" in lname:
                    eye_scales.append(round(_warp_eyeball_rigid_uniform(hm, rbf_head), 4))
                else:
                    _warp_mesh_vertices(hm, rbf_head, warp_shape_keys=True)
            context.view_layer.update()

    _sync_head_collar_bones(context, fit_head_arm, fit_body_arm, bone_names=("spine_04", "spine_05", "clavicle_l", "clavicle_r"))
    if neck_info:
        # Blend the seam flare up the (already shortened) neck but never into the chin/jaw.
        chin_stop_z = float(neck_info["chin_stop_z"])
    else:
        chin_stop_z = min(tgt_crown_z - 0.175, max(placed_neck_z + 0.04, fit_seam_mean_z + 0.085))
    seam_info = _stitch_head_seam_to_body(
        head_main,
        fit_body_mesh,
        body_seam_indices,
        head_seam_indices,
        chin_stop_z=chin_stop_z,
        max_rings=15,
    )

    h_post = _mesh_world_verts(head_main)
    sk_count = max(len(head_main.data.shape_keys.key_blocks) - 1, 0) if head_main.data.shape_keys else 0
    return {
        "skipped": False,
        "mode": "body_only_seam_stitch" if body_only else "head_envelope_rbf_seam_stitch",
        "anchor": "body_seam_loop" if body_only else "target_crown",
        "scale_factor": round(scale_factor, 4),
        "eye_uniform_scales": eye_scales,
        "shape_keys_preserved": sk_count,
        "skull_h_m": round(float(h_post[:, 2].max() - placed_neck_z), 3),
        "head_z_range": [round(float(h_post[:, 2].min()), 3), round(float(h_post[:, 2].max()), 3)],
        "fit_seam_mean_z": round(fit_seam_mean_z, 4),
        "neck": neck_info,
        **seam_info,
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
    """Fit DNA Body (+ seam-stitched DNA Head) onto target mesh proportions, placed left of MHC."""
    if target_mesh is None or target_mesh.type != "MESH":
        raise ValueError("Select a target Custom Mesh object first.")

    src_body_mesh, src_body_arm, src_head_arm = _find_source_mhc(context, exclude_obj=target_mesh)
    if src_body_mesh is None:
        raise RuntimeError("No source DNA Body mesh found in scene. Import Head/Body DNA first.")

    src_head_children = [c for c in src_head_arm.children if c.type == "MESH"] if src_head_arm is not None else []
    src_head_main = max(src_head_children, key=lambda o: len(o.data.vertices)) if src_head_children else None
    body_seam_idx, head_seam_idx = (
        _extract_seam_pair_indices(src_body_mesh, src_head_main)
        if src_head_main is not None
        else (np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64))
    )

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

    off_np = np.array([origin_offset.x, origin_offset.y, origin_offset.z], dtype=np.float64)
    tgt_pts_norm = (_mesh_world_verts(target_mesh) - off_np) * scale_to_mhc
    jaw_z = float(tgt_lms_norm["neck_base"].z)  # narrowest slice: directly under the jaw
    has_head = _target_has_head(tgt_pts_norm, jaw_z)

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

    # Slice-centroid landmarks (shoulders, hips, knees, ankles) inherit the target's mass distribution:
    # big glutes or calves push their centroid several cm backwards although the joint never moved,
    # which lands the whole crotch on the pelvis' medial axis where "nearest wall" becomes a coin flip.
    # Re-map their depth through an affine fitted on the two reliable trunk pairs (front-most chest
    # point, mid-crotch pelvis). Arm landmarks keep their measured depth: it encodes the real
    # A-pose -> target pose change. The surface fit refines the rest.
    if "chest" in pair_keys and "pelvis" in pair_keys:
        ic, ip = pair_keys.index("chest"), pair_keys.index("pelvis")
        src_dy = src_pts[ip, 1] - src_pts[ic, 1]
        if abs(src_dy) > 0.02:
            a_y = (dst_pts[ip, 1] - dst_pts[ic, 1]) / src_dy
            b_y = dst_pts[ic, 1] - a_y * src_pts[ic, 1]
            for k in ("shoulder_l", "shoulder_r", "hip_l", "hip_r", "knee_l", "knee_r", "ankle_l", "ankle_r"):
                if k in pair_keys:
                    i = pair_keys.index(k)
                    dst_pts[i, 1] = a_y * src_pts[i, 1] + b_y

    # The headless DNA body's "neck_base" is the centre of its shoulder seam loop (the head mesh owns
    # the neck), so pair it with the target's neck *base* where the neck leaves the traps - never with
    # the jaw-level landmark, which would drag the shoulder loop up around the chin. The loop is not
    # flat (its neck-base part sits above its centre), so remove that offset to land the loop *top*.
    neck_base_z = jaw_z
    if has_head:
        shoulder_z = float(tgt_lms_norm["shoulder_l"].z) if "shoulder_l" in tgt_lms_norm else jaw_z - 0.1 * mhc_total_h
        neck_base_z = _target_neck_base_z(tgt_pts_norm, shoulder_z, jaw_z)
    if "neck_base" in pair_keys:
        i = pair_keys.index("neck_base")
        loop_top_off = 0.0
        if len(body_seam_idx):
            sb = _mesh_world_verts(src_body_mesh)[body_seam_idx]
            loop_top_off = max(float(sb[:, 2].max() - src_lms["neck_base"].z), 0.0)
        dst_pts[i] = (dst_pts[i][0], dst_pts[i][1], neck_base_z - loop_top_off)
    rbf = _BiharmonicRBF3D(src_pts, dst_pts, reg=2e-4)

    base_name = target_mesh.name
    coll = _create_fitted_collection(context, base_name)
    created_objs: list[bpy.types.Object] = []

    # 1. Duplicate & warp DNA Body (RBF + bone-weight-masked surface fit onto the watertight target proxy)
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

    surf_stats: dict[str, Any] = {
        "mean_before_m": 0.0, "p95_before_m": 0.0, "mean_after_m": 0.0, "p95_after_m": 0.0,
        "p99_after_m": 0.0, "max_after_m": 0.0, "hand_shift_m": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "proxy_faces": 0, "used_proxy": False,
    }
    if surface_fit > 0.0:
        # Solidify the target (clothes / double layers / internal shells -> one outer surface) and drop
        # everything above the jaw line so the DNA shoulder seam can never be attracted onto the head.
        local_voxel = _PROXY_VOXEL_FRACTION * tgt_total_h / max(max(abs(float(s)) for s in target_mesh.scale), 1e-6)
        body_bvh, n_faces, used_proxy = _build_target_bvh_canonical(
            target_mesh,
            origin_offset,
            scale_to_mhc=scale_to_mhc,
            z_clip_max=jaw_z if has_head else None,
            coll=coll,
            voxel_size=local_voxel,
        )
        surf_stats = _surface_volume_fit(
            fit_body_main,
            body_bvh,
            arm_obj=fit_body_arm,
            seam_indices=body_seam_idx,
            strength=float(surface_fit),
            smooth_passes=int(smooth_passes),
        )
        surf_stats["proxy_faces"] = int(n_faces)
        surf_stats["used_proxy"] = bool(used_proxy)
        # Hand/finger bones follow the hands that were re-attached to the fitted wrist rings.
        for side_idx, side in enumerate(("l", "r")):
            _translate_bones_by(context, fit_body_arm, _HAND_VG_TOKENS, side, np.array(surf_stats["hand_shift_m"][side_idx]))

    context.view_layer.update()

    # 2. Fit & seam-stitch DNA Head (both body_only=True and body_only=False)
    head_info: dict[str, Any] = {}
    fit_head_arm = None
    fit_head_meshes: list[bpy.types.Object] = []
    if src_head_arm is not None:
        fit_head_arm, fit_head_meshes = _duplicate_hierarchy(src_head_arm, src_head_children, coll, f"{base_name}_FitHead")
        head_info = _fit_dna_head_non_destructive(
            context,
            fit_body_arm,
            fit_body_main,
            fit_head_arm,
            fit_head_meshes,
            tgt_pts_norm,
            tgt_lms_norm,
            body_seam_idx,
            head_seam_idx,
            body_only=body_only,
            fit_neck=has_head,
        )
        if fit_head_arm is not None:
            created_objs.append(fit_head_arm)
        created_objs.extend(fit_head_meshes)

    shift = _place_collection_left_of(context, created_objs, src_all_objs, gap=gap)
    final_bbox = _collection_bbox(created_objs)

    # Remember how canonical (centred, DNA-height) space maps into the scene for later evaluation/export.
    coll["rl_fit_target"] = base_name
    coll["rl_fit_shift"] = [float(v) for v in shift]
    coll["rl_fit_scale_to_mhc"] = float(scale_to_mhc)
    coll["rl_fit_origin_offset"] = [float(origin_offset.x), float(origin_offset.y), float(origin_offset.z)]
    coll["rl_fit_body_only"] = bool(body_only)

    return {
        "collection": coll.name,
        "scale_to_mhc": round(scale_to_mhc, 4),
        "mhc_height_m": round(mhc_total_h, 4),
        "fitted_height_m": round(final_bbox[5] - final_bbox[4], 4),
        "fitted_body_mesh": fit_body_main.name,
        "fitted_body_verts": len(fit_body_main.data.vertices),
        "fitted_head_meshes": len(fit_head_meshes),
        "landmark_pairs": len(pair_keys),
        "target_has_head": bool(has_head),
        "neck_base_z": round(neck_base_z, 4),
        "rbf_max_landmark_err_m": round(lm_err_m, 6),
        "surface_fit": surf_stats,
        "head_fit": head_info,
        "shift_xyz": tuple(round(v, 4) for v in shift),
    }