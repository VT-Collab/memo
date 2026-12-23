"""Our own programs for the task tests, written with the released skill API only.

They show that a scene can be solved and that the test in memo_sim.py notices
it. They are not part of MEMO and are never shown to the language model.
"""
import math


def _pick(env, name, yaw=0.0, depth=0.0, lift=0.35, back=0.0):
    x, y, z = env.pos(name)
    x -= back
    env.open_gripper()
    env.top_grasp(yaw)
    env.move_to_position([x, y, z + 0.15])
    env.move_to_position([x, y, z + depth])
    env.close_gripper()
    env.move_to_position([x, y, z + lift])


def _yaw(env, name):
    """Yaw of an object in [-90, 90) degrees: the gripper then closes along its y axis."""
    quat = env.p.getBasePositionAndOrientation(env.bodies[name])[1]
    return (env.p.getEulerFromQuaternion(quat)[2] + math.pi / 2) % math.pi - math.pi / 2


def pick_left(env):
    _pick(env, "meatcan", _yaw(env, "meatcan"))


def close_bottle(env):
    _pick(env, "cap")
    x, y, _ = env.pos("bottle")
    top = env.box("bottle")[1][2]
    env.move_to_position([x, y, top + 0.12])
    env.move_to_position([x, y, top + 0.01])
    env.open_gripper()


def pour_can(env):
    _pick(env, "can", _yaw(env, "can"))
    x, y, _ = env.pos("bowl")
    env.move_to_position([x, y, 0.35])
    env.side_align_horizontal(0.0)
    env.move_to_position([x, y, 0.35])


def empty_cabinet(env):
    ref = next(o["ref"] for o in env.objects if o["type"] == "cabinet")
    x, y, z = ref.get_state()["handle_position"]
    env.open_gripper()
    env.move_to_position([x - 0.15, y, z + 0.1])
    env.side_align_vertical(0.0)
    env.move_to_position([x - 0.12, y, z])
    env.move_to_position([x, y, z])
    env.close_gripper()
    env.move_to_position([x - 0.17, y, z])
    env.open_gripper()
    env.move_to_position([x - 0.27, y, z])
    env.move_to_position([x - 0.27, y, z + 0.25])
    # Close along y: the wide side of the hand would hit the front of the cabinet.
    for name, spot, back in (("cube", -0.3, 0.0), ("banana", 0.3, 0.01), ("peach", -0.4, 0.015)):
        env.move_to_position([0.5, 0.0, 0.45])
        yaw = _yaw(env, name)
        if name == "cube":
            yaw = (yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        _pick(env, name, yaw if abs(yaw) < 0.8 else 0.0, back=back)
        env.move_to_position([0.45, spot, 0.35])
        env.move_to_position([0.45, spot, 0.08])
        env.open_gripper()
        env.move_to_position([0.45, spot, 0.35])


PROGRAMS = {
    "pick the left can": pick_left,
    "close the bottle": close_bottle,
    "pour the can": pour_can,
    "empty the cabinet": empty_cabinet,
}
