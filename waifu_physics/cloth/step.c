/* Waifu Cloth: one float32 position-based dynamics substep for every cloth in the scene.
 *
 * Written from the published methods (position based dynamics, Mueller et al. 2007; long range attachments, Kim
 * et al. 2012; position based Coulomb friction, Macklin et al. 2014) and the behaviour docs/cloth-reference.md
 * records from measuring Unreal's cloth. step_numpy.py is the reference: it performs the same float32 operations in
 * the same order, so the two agree to the bit. Build without fast math or FMA contraction. */
#include <math.h>
#include <stdint.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

/* The layout native.py binds: counts, the substep, then one pointer per array. */
typedef struct {
    int n, ng;
    float dt;
    float *x, *p, *v, *target, *anim_vel, *inv_mass, *max_distance;
    float *anim_stiff, *anim_damp, *acceleration, *local_dv;
    int32_t *starts, *iterations;
    float *params;
    int32_t *edges;
    float *edge_length;
    int32_t *edge_starts, *bending;
    float *bending_length;
    int32_t *bending_starts, *area;
    float *area_length, *area_bary;
    int32_t *area_starts, *tethers;
    float *tether_length;
    int32_t *tether_starts;
    float *shapes;
    int32_t *shape_starts;
} ClothState;

/* params per cloth: predictor interval, edge, bending, area and tether stiffness, tether scale, thickness, friction */
enum { P_INTERVAL, P_EDGE, P_BEND, P_AREA, P_TETHER, P_TETHER_SCALE, P_THICKNESS, P_FRICTION, P_COUNT };
/* shapes: kind, centre[3], rotation[9] (row-major, local to world), radius, radius1, half length, half extent[3],
 * velocity[3], angular velocity[3] */
enum { S_KIND, S_CENTRE, S_ROTATION = 4, S_RADIUS = 13, S_RADIUS1, S_HALF, S_EXTENT, S_VELOCITY = 19, S_SPIN = 22, S_COUNT = 25 };

static float dot3(const float *u, const float *w) { return (u[0]*w[0] + u[1]*w[1]) + u[2]*w[2]; }
static float lesser(float u, float w) { return u < w ? u : w; }
static float greater(float u, float w) { return u > w ? u : w; }

/* Pull each pair toward its rest length, sharing the correction by inverse mass. */
static void hold_lengths(ClothState *s, const int32_t *pairs, const float *rest, int first, int last, float k)
{
    int c, j;
    if (k == 0.f) return;
    for (c = first; c < last; ++c) {
        const int a = pairs[2*c], b = pairs[2*c + 1];
        const float wa = s->inv_mass[a], wb = s->inv_mass[b], wsum = wa + wb;
        float e[3], unit[3], len2, len, lambda;
        if (wsum <= 0.f) continue;
        for (j = 0; j < 3; ++j) e[j] = s->p[3*a + j] - s->p[3*b + j];
        len2 = dot3(e, e);
        if (len2 < 1e-4f) {                      /* coincident: push apart along +x */
            len = 0.f; unit[0] = 1.f; unit[1] = 0.f; unit[2] = 0.f;
        } else {
            len = sqrtf(len2);
            for (j = 0; j < 3; ++j) unit[j] = e[j] / len;
        }
        lambda = (k * (len - rest[c])) / wsum;
        for (j = 0; j < 3; ++j) {
            s->p[3*a + j] -= (wa * lambda) * unit[j];
            s->p[3*b + j] += (wb * lambda) * unit[j];
        }
    }
}

/* Area springs: vertex a against the point at t along edge c->b, with the correction boosted by 2 / (1 + max(t, 1-t)). */
static void hold_areas(ClothState *s, int first, int last, float k)
{
    int c, j;
    if (k == 0.f) return;
    for (c = first; c < last; ++c) {
        const int a = s->area[3*c], b = s->area[3*c + 1], d = s->area[3*c + 2];
        const float t = s->area_bary[c], u = 1.f - t;
        const float wa = s->inv_mass[a], wq = s->inv_mass[b]*t + s->inv_mass[d]*u, wsum = wa + wq;
        float e[3], unit[3], len, lambda, boost, push;
        for (j = 0; j < 3; ++j) e[j] = s->p[3*a + j] - (s->p[3*b + j]*t + s->p[3*d + j]*u);
        len = sqrtf(dot3(e, e));
        if (len <= 1e-8f || wsum <= 0.f) continue;
        for (j = 0; j < 3; ++j) unit[j] = e[j] / len;
        lambda = (k * (len - s->area_length[c])) / wsum;
        boost = 2.f / (1.f + greater(t, u));
        push = boost * lambda;
        for (j = 0; j < 3; ++j) {
            s->p[3*a + j] -= (push * wa) * unit[j];
            s->p[3*b + j] += ((push * s->inv_mass[b]) * t) * unit[j];
            s->p[3*d + j] += ((push * s->inv_mass[d]) * u) * unit[j];
        }
    }
}

/* Signed distance from a point (in the shape's frame) to the shape, and the outward normal there. */
static float shape_distance(const float *shape, const float *q, float *outward)
{
    const int kind = (int)shape[S_KIND];
    int j;
    outward[0] = outward[1] = outward[2] = 0.f;
    if (kind == 0 || kind == 2 || kind == 3) {   /* sphere, capsule, tapered capsule: distance to a segment on z */
        const float half = shape[S_HALF];
        float along = 0.f, radius = shape[S_RADIUS], off[3], len;
        if (kind != 0) along = lesser(greater(q[2], -half), half);
        if (kind == 3) radius = half > 1e-8f
            ? shape[S_RADIUS1] + (shape[S_RADIUS] - shape[S_RADIUS1]) * ((along + half) / (2.f*half))
            : greater(shape[S_RADIUS], shape[S_RADIUS1]);
        off[0] = q[0]; off[1] = q[1]; off[2] = q[2] - along;
        len = sqrtf(dot3(off, off));
        if (len > 1e-8f) for (j = 0; j < 3; ++j) outward[j] = off[j] / len;
        else outward[0] = 1.f;
        return len - radius;
    }
    if (kind == 4) {                             /* box */
        float beyond[3], clipped[3], len, deepest;
        int face = 0;
        for (j = 0; j < 3; ++j) {
            beyond[j] = fabsf(q[j]) - shape[S_EXTENT + j];
            clipped[j] = greater(beyond[j], 0.f);
        }
        for (j = 1; j < 3; ++j) if (beyond[j] > beyond[face]) face = j;
        deepest = beyond[face];
        len = sqrtf(dot3(clipped, clipped));
        if (len > 1e-8f) for (j = 0; j < 3; ++j) outward[j] = (q[j] < 0.f ? -clipped[j] : clipped[j]) / len;
        else outward[face] = q[face] < 0.f ? -1.f : 1.f;
        return len + lesser(deepest, 0.f);
    }
    outward[2] = 1.f;                            /* plane: its local +z side is outside */
    return q[2];
}

static void collide(ClothState *s, int g)
{
    const float thickness = s->params[P_COUNT*g + P_THICKNESS], friction = s->params[P_COUNT*g + P_FRICTION];
    int k, i, j;
    for (k = s->shape_starts[g]; k < s->shape_starts[g + 1]; ++k) {
        const float *shape = s->shapes + S_COUNT*k, *rot = shape + S_ROTATION;
        for (i = s->starts[g]; i < s->starts[g + 1]; ++i) {
            float rel[3], q[3], outward[3], normal[3], depth;
            if (s->inv_mass[i] == 0.f) continue;
            for (j = 0; j < 3; ++j) rel[j] = s->p[3*i + j] - shape[S_CENTRE + j];
            for (j = 0; j < 3; ++j) q[j] = (rel[0]*rot[j] + rel[1]*rot[3 + j]) + rel[2]*rot[6 + j];
            depth = thickness - shape_distance(shape, q, outward);
            if (depth <= 0.f) continue;
            for (j = 0; j < 3; ++j) normal[j] = (outward[0]*rot[3*j] + outward[1]*rot[3*j + 1]) + outward[2]*rot[3*j + 2];
            for (j = 0; j < 3; ++j) s->p[3*i + j] += depth * normal[j];
            if (friction > 1e-4f) {
                /* Remove the sliding part of the step relative to the collider's surface, up to friction x depth. */
                const float *spin = shape + S_SPIN;
                float arm[3], surface[3], slip[3], tangent[3], across, slide;
                for (j = 0; j < 3; ++j) arm[j] = s->p[3*i + j] - shape[S_CENTRE + j];
                surface[0] = shape[S_VELOCITY] + (spin[1]*arm[2] - spin[2]*arm[1]);
                surface[1] = shape[S_VELOCITY + 1] + (spin[2]*arm[0] - spin[0]*arm[2]);
                surface[2] = shape[S_VELOCITY + 2] + (spin[0]*arm[1] - spin[1]*arm[0]);
                for (j = 0; j < 3; ++j) slip[j] = (s->p[3*i + j] - s->x[3*i + j]) - surface[j]*s->dt;
                across = dot3(slip, normal);
                for (j = 0; j < 3; ++j) tangent[j] = slip[j] - normal[j]*across;
                slide = sqrtf(dot3(tangent, tangent));
                if (slide > 1e-8f) {
                    const float keep = lesser((friction * depth) / slide, 1.f);
                    for (j = 0; j < 3; ++j) s->p[3*i + j] -= keep * tangent[j];
                }
            }
        }
    }
}

API int waifu_cloth_version(void) { return 2; }

API void waifu_cloth_step(ClothState *s)
{
    const float h = s->dt;
    int g, i, j, c, pass;
    /* Forces change velocity, then the prediction starts from it; kinematic particles sit on their targets. */
    for (i = 0; i < s->n; ++i) for (j = 0; j < 3; ++j) {
        const int at = 3*i + j;
        if (s->inv_mass[i] > 0.f) {
            s->v[at] += s->acceleration[at] * h;
            s->v[at] += s->local_dv[at];
        }
        s->p[at] = s->target[at];
    }
    for (g = 0; g < s->ng; ++g) {
        const float *param = s->params + P_COUNT*g;
        for (i = s->starts[g]; i < s->starts[g + 1]; ++i)
            if (s->inv_mass[i] > 0.f) for (j = 0; j < 3; ++j) s->p[3*i + j] = s->x[3*i + j] + s->v[3*i + j]*param[P_INTERVAL];
        /* Tethers act once per substep, only ever pulling a particle back toward its anchor. */
        for (c = s->tether_starts[g]; c < s->tether_starts[g + 1]; ++c) {
            const int anchor = s->tethers[2*c], free = s->tethers[2*c + 1];
            float e[3], len, excess;
            for (j = 0; j < 3; ++j) e[j] = s->p[3*anchor + j] - s->p[3*free + j];
            len = sqrtf(dot3(e, e));
            excess = len - s->tether_length[c]*param[P_TETHER_SCALE];
            if (excess > 0.f && len > 1e-8f) {
                const float pull = (param[P_TETHER] * excess) / len;
                for (j = 0; j < 3; ++j) s->p[3*free + j] += e[j]*pull;
            }
        }
        for (pass = 0; pass < s->iterations[g]; ++pass) {
            hold_lengths(s, s->edges, s->edge_length, s->edge_starts[g], s->edge_starts[g + 1], param[P_EDGE]);
            hold_lengths(s, s->bending, s->bending_length, s->bending_starts[g], s->bending_starts[g + 1], param[P_BEND]);
            hold_areas(s, s->area_starts[g], s->area_starts[g + 1], param[P_AREA]);
            for (i = s->starts[g]; i < s->starts[g + 1]; ++i) {
                float *pos = s->p + 3*i;
                const float *goal = s->target + 3*i;
                float e[3], len;
                if (s->inv_mass[i] == 0.f) continue;
                /* Stay within the max distance of the animated position, */
                for (j = 0; j < 3; ++j) e[j] = pos[j] - goal[j];
                len = sqrtf(dot3(e, e));
                if (len > s->max_distance[i]) {
                    const float shrink = s->max_distance[i] / len;
                    for (j = 0; j < 3; ++j) pos[j] = goal[j] + e[j]*shrink;
                }
                /* drift back toward it, and damp motion relative to the animation's. */
                for (j = 0; j < 3; ++j) {
                    pos[j] -= s->anim_stiff[i] * (pos[j] - goal[j]);
                    pos[j] -= s->anim_damp[i] * ((pos[j] - s->x[3*i + j]) - s->anim_vel[3*i + j]*h);
                }
            }
            collide(s, g);
        }
    }
    for (i = 0; i < 3*s->n; ++i) {
        s->v[i] = (s->p[i] - s->x[i]) / h;
        s->x[i] = s->p[i];
    }
}
