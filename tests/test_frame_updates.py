"""Updates inside a frame: the cloth reads the evaluated scene in the frame handler, which hands the frame change's
updates to the depsgraph handler there. Playing live, the actions in them aren't printed (a print reads every key), and
a change to the keys still takes effect."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import check, finish, fresh_import

import bpy
from mathutils import Vector

addon = fresh_import()
addon.register()
from waifu_physics.runtime import cache, live

scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
scene.frame_start, scene.frame_end = 1, 60
scene.frame_set(1)

# a chain hanging from a keyed anchor
data = bpy.data.armatures.new("rig")
rig = bpy.data.objects.new("rig", data)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
anchor = data.edit_bones.new("anchor")
anchor.head, anchor.tail = (0, 0, 1.9), (0, 0, 2.0)
parent, head = anchor, Vector((0, 0, 2.0))
for i in range(3):
    bone = data.edit_bones.new(f"c{i}")
    bone.head, bone.tail = head, head + Vector((0.2, 0, 0))
    bone.parent = parent
    parent, head = bone, bone.tail.copy()
bpy.ops.object.mode_set(mode="OBJECT")
rig.waifu_physics.groups.add().roots.add().name = "c0"
pb = rig.pose.bones["anchor"]
pb.rotation_mode = "XYZ"
for frame in range(1, 61, 5):
    pb.rotation_euler = (0.0, 0.0, 0.3 * ((frame // 5) % 2))
    pb.keyframe_insert("rotation_euler", frame=frame)

# a cloth, whose read in the frame handler hands the frame's updates to the depsgraph handler
mesh = bpy.data.meshes.new("Flag")
mesh.from_pydata([(x * 0.1, y * 0.1, 1) for y in range(3) for x in range(3)], [],
                 [(y * 3 + x, y * 3 + x + 1, (y + 1) * 3 + x + 1, (y + 1) * 3 + x) for y in range(2) for x in range(2)])
flag = bpy.data.objects.new("Flag", mesh)
scene.collection.objects.link(flag)
flag.waifu_cloth.enabled = True
bpy.context.view_layer.update()

printed = []
original_print = cache.action_print


def counted_print(rt, action):
    printed.append(action.name)
    return original_print(rt, action)


cache.action_print = counted_print
in_frame_updates = []
original_relevant = cache.relevant_update


def watched(rt, depsgraph, in_frame=False):
    if in_frame and depsgraph.id_type_updated("ACTION"):
        in_frame_updates.append(scene.frame_current)
    return original_relevant(rt, depsgraph, in_frame)


cache.relevant_update = watched
scene.waifu_physics.simulate = True
rt = live.runtime(scene)
check("the scene simulates the chain and the cloth", rt.cloth is not None and len(rt.rigs) == 1)
scene.frame_set(1)
printed.clear()
for frame in range(2, 21):
    scene.frame_set(frame)
check("the cloth's read hands the frame's action updates to the handler inside the frame",
      len(in_frame_updates) >= 15, in_frame_updates)
check("playing live, the action isn't printed in the frame", not printed, printed)

# the same frames with the prints in the frame (as before): the instrument sees them
cache.relevant_update = lambda rt, depsgraph, in_frame=False: original_relevant(rt, depsgraph, False)
scene.frame_set(1)
printed.clear()
for frame in range(2, 21):
    scene.frame_set(frame)
check("... where printing in the frame would print it each frame", len(printed) >= 15, len(printed))
cache.relevant_update = watched

# a key on a chain bone, inserted by a script just before the next frame, still takes the curve over
scene.frame_set(20)
rig.pose.bones["c1"].keyframe_insert("rotation_quaternion", frame=1)
scene.frame_set(21)
scene.frame_set(22)
bag = rig.animation_data.action.layers[0].strips[0].channelbag(rig.animation_data.action_slot)
chain_curves = [c for c in bag.fcurves if c.data_path.startswith('pose.bones["c1"]')]
check("a chain bone keyed by a script just before a frame has its curves taken over",
      chain_curves and all(c.mute for c in chain_curves), [c.mute for c in chain_curves])

cache.action_print = original_print
cache.relevant_update = original_relevant
scene.waifu_physics.simulate = False
finish()
