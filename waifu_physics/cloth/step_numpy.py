"""Float32 reference for one cloth substep: the same operations, in the same order, as step.c.

Constraints of one colour share no free particle, so each colour is applied as one vectorised batch. Dot products
are written out ((x*x + y*y) + z*z) because a matrix product may round differently from the C loop.
"""
import numpy as np

NAME = "numpy"
F32 = np.float32
ZERO, ONE = F32(0), F32(1)


def _dot(u, w):
    return (u[:, 0]*w[:, 0] + u[:, 1]*w[:, 1]) + u[:, 2]*w[:, 2]


def _hold_lengths(s, g, name, k):
    """Pull each pair toward its rest length, sharing the correction by inverse mass."""
    if k == 0:
        return
    rest_name = {"edges": "edge_length", "bending": "bending_length"}[name]
    pairs, rest = getattr(s, name), getattr(s, rest_name)
    for first, last in s._batches[name][g]:
        a, b = pairs[first:last].T
        wa, wb = s.inv_mass[a], s.inv_mass[b]
        wsum = wa + wb
        e = s.p[a] - s.p[b]
        len2 = _dot(e, e)
        coincident = len2 < F32(1e-4)
        length = np.where(coincident, ZERO, np.sqrt(len2))
        with np.errstate(divide="ignore", invalid="ignore"):
            unit = e / length[:, None]
        unit[coincident] = [1, 0, 0]
        moving = wsum > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(moving, (k*(length - rest[first:last])) / np.where(moving, wsum, ONE), ZERO)
        s.p[a] -= (wa*lam)[:, None]*unit
        s.p[b] += (wb*lam)[:, None]*unit


def _hold_areas(s, g, k):
    """Area springs: vertex a against the point at t along edge c->b, boosted by 2 / (1 + max(t, 1-t))."""
    if k == 0:
        return
    for first, last in s._batches["area"][g]:
        a, b, d = s.area[first:last].T
        t = s.area_bary[first:last]
        u = ONE - t
        wa = s.inv_mass[a]
        wq = s.inv_mass[b]*t + s.inv_mass[d]*u
        wsum = wa + wq
        e = s.p[a] - (s.p[b]*t[:, None] + s.p[d]*u[:, None])
        length = np.sqrt(_dot(e, e))
        valid = (length > F32(1e-8)) & (wsum > 0)
        safe_length = np.where(valid, length, ONE)
        unit = e / safe_length[:, None]
        lam = (k*(length - s.area_length[first:last])) / np.where(valid, wsum, ONE)
        push = (F32(2) / (ONE + np.maximum(t, u))) * lam
        push[~valid] = 0
        s.p[a] -= (push*wa)[:, None]*unit
        s.p[b] += ((push*s.inv_mass[b])*t)[:, None]*unit
        s.p[d] += ((push*s.inv_mass[d])*u)[:, None]*unit


def _shape_distance(shape, q):
    """Signed distance from points (in the shape's frame) to the shape, and the outward normals there."""
    kind = int(shape[0])
    outward = np.zeros_like(q)
    if kind in (0, 2, 3):
        half = shape[15]
        along = np.zeros(len(q), np.float32) if kind == 0 else np.minimum(np.maximum(q[:, 2], -half), half)
        if kind == 3:
            radius = (shape[14] + (shape[13] - shape[14]) * ((along + half) / (F32(2)*half)) if half > F32(1e-8)
                      else np.full(len(q), max(shape[13], shape[14]), np.float32))
        else:
            radius = np.full(len(q), shape[13], np.float32)
        off = q.copy()
        off[:, 2] = q[:, 2] - along
        length = np.sqrt(_dot(off, off))
        far = length > F32(1e-8)
        outward[far] = off[far] / length[far, None]
        outward[~far, 0] = 1
        return length - radius, outward
    if kind == 4:
        beyond = np.abs(q) - shape[16:19]
        clipped = np.maximum(beyond, ZERO)
        face = np.argmax(beyond, axis=1)
        rows = np.arange(len(q))
        deepest = beyond[rows, face]
        length = np.sqrt(_dot(clipped, clipped))
        far = length > F32(1e-8)
        signed = np.where(q < 0, -clipped, clipped)
        outward[far] = signed[far] / length[far, None]
        inside = rows[~far]
        outward[inside, face[inside]] = np.where(q[inside, face[inside]] < 0, -1, 1)
        return length + np.minimum(deepest, ZERO), outward
    outward[:, 2] = 1
    return q[:, 2].copy(), outward


def _collide(s, g):
    start, end = s.starts[g:g+2]
    ids = np.arange(start, end)[s.inv_mass[start:end] > 0]
    thickness, friction = s.params[g, 6], s.params[g, 7]
    for shape in s.shapes[s.shape_starts[g]:s.shape_starts[g+1]]:
        rot = shape[4:13].reshape(3, 3)
        rel = s.p[ids] - shape[1:4]
        q = (rel[:, 0:1]*rot[0] + rel[:, 1:2]*rot[1]) + rel[:, 2:3]*rot[2]
        distance, outward = _shape_distance(shape, q)
        depth = thickness - distance
        hit = depth > 0
        rows, depth, outward = ids[hit], depth[hit], outward[hit]
        normal = (outward[:, 0:1]*rot[:, 0] + outward[:, 1:2]*rot[:, 1]) + outward[:, 2:3]*rot[:, 2]
        s.p[rows] += depth[:, None]*normal
        if friction > F32(1e-4):
            # Remove the sliding part of the step relative to the collider's surface, up to friction x depth.
            arm = s.p[rows] - shape[1:4]
            spin = shape[22:25]
            surface = np.empty_like(arm)
            surface[:, 0] = shape[19] + (spin[1]*arm[:, 2] - spin[2]*arm[:, 1])
            surface[:, 1] = shape[20] + (spin[2]*arm[:, 0] - spin[0]*arm[:, 2])
            surface[:, 2] = shape[21] + (spin[0]*arm[:, 1] - spin[1]*arm[:, 0])
            slip = (s.p[rows] - s.x[rows]) - surface*s.step_dt
            across = _dot(slip, normal)
            tangent = slip - normal*across[:, None]
            slide = np.sqrt(_dot(tangent, tangent))
            sliding = slide > F32(1e-8)
            keep = np.minimum((friction*depth[sliding]) / slide[sliding], ONE)
            s.p[rows[sliding]] -= keep[:, None]*tangent[sliding]


def simulate_once(s):
    h = s.step_dt
    free = s.inv_mass > 0
    # Forces change velocity, then the prediction starts from it; kinematic particles sit on their targets.
    s.v[free] += s.acceleration[free]*h
    s.v[free] += s.local_dv[free]
    s.p[:] = s.target
    for g in range(s.ng):
        start, end = s.starts[g:g+2]
        ids = np.arange(start, end)[free[start:end]]
        s.p[ids] = s.x[ids] + s.v[ids]*s.params[g, 0]
        # Tethers act once per substep, only ever pulling a particle back toward its anchor.
        for first, last in s._batches["tethers"][g]:
            anchor, loose = s.tethers[first:last].T
            e = s.p[anchor] - s.p[loose]
            length = np.sqrt(_dot(e, e))
            excess = length - s.tether_length[first:last]*s.params[g, 5]
            pulling = (excess > 0) & (length > F32(1e-8))
            pull = (s.params[g, 4]*excess[pulling]) / length[pulling]
            s.p[loose[pulling]] += e[pulling]*pull[:, None]
        for _ in range(int(s.iterations[g])):
            _hold_lengths(s, g, "edges", s.params[g, 1])
            _hold_lengths(s, g, "bending", s.params[g, 2])
            _hold_areas(s, g, s.params[g, 3])
            # Stay within the max distance of the animated position,
            e = s.p[ids] - s.target[ids]
            length = np.sqrt(_dot(e, e))
            far = length > s.max_distance[ids]
            shrink = s.max_distance[ids][far] / length[far]
            s.p[ids[far]] = s.target[ids[far]] + e[far]*shrink[:, None]
            # drift back toward it, and damp motion relative to the animation's.
            pos = s.p[ids]
            pos -= s.anim_stiff[ids, None]*(pos - s.target[ids])
            pos -= s.anim_damp[ids, None]*((pos - s.x[ids]) - s.anim_vel[ids]*h)
            s.p[ids] = pos
            _collide(s, g)
    s.v[:] = (s.p - s.x)/h
    s.x[:] = s.p
