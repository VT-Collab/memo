"""Headless access to the unmodified MEMO environment, and the task tests.

The tests read the simulator state only. They were fixed before any language
model run. The paper does not define success in simulation.
"""
import math
import random
import types

import pybullet as p

p.GUI = p.DIRECT  # PandaEnv asks for a window; there is no display here

import src.env.env as env_module  # noqa: E402
from src.utils import get_total_aabb  # noqa: E402

# PandaEnv sleeps 1/240 s per step for the viewer. The physics step is unchanged.
env_module.time = types.SimpleNamespace(sleep=lambda _seconds: None)


class SimEnv(env_module.PandaEnv):
    """PandaEnv plus a record of events needed by the pour and bottle tests."""

    def __init__(self, scene, seed):
        random.seed(seed)
        self.tilt_ok = False
        self.cap_ok = False
        self.bodies = {}
        super().__init__(scene_config=scene)
        self.bodies = {o["type"]: o["id"] for o in self.objects}
        self.start = {n: self.pos(n) for n in self.bodies}
        self.start_up = {n: self.up(n) for n in self.bodies}
        self.joint0 = {n: self.joint(n) for n in self.bodies}

    def close(self):
        self.p.disconnect(self.physicsClient)

    def pos(self, name):
        """Centre of the bounding box (URDF origins can be off-centre)."""
        low, high = get_total_aabb(self, self.bodies[name])
        return [(a + b) / 2 for a, b in zip(low, high)]

    def up(self, name):
        quat = self.p.getBasePositionAndOrientation(self.bodies[name])[1]
        return self.p.getMatrixFromQuaternion(quat)[6:9]

    def joint(self, name):
        body = self.bodies[name]
        return self.p.getJointState(body, 0)[0] if self.p.getNumJoints(body) else 0.0

    def box(self, name):
        return get_total_aabb(self, self.bodies[name])

    def touching(self, one, two):
        return self.p.getContactPoints(self.bodies[one], self.bodies[two])

    def held(self, name):
        return bool(self.p.getContactPoints(self.panda.panda, self.bodies[name]))

    def step(self):
        super().step()
        if "can" in self.bodies and "bowl" in self.bodies:
            # tilt of the can relative to its start, above and near the bowl
            dot = sum(a * b for a, b in zip(self.up("can"), self.start_up["can"]))
            can, bowl = self.pos("can"), self.pos("bowl")
            if (
                dot < math.cos(math.radians(60))
                and math.dist(can[:2], bowl[:2]) < 0.10
                and can[2] > self.box("bowl")[1][2]
            ):
                self.tilt_ok = True
        if "cap" in self.bodies and "bottle" in self.bodies:
            top = self.box("bottle")[1][2]
            if any(c[5][2] > top - 0.02 for c in self.touching("cap", "bottle")):
                self.cap_ok = True


def inside(env, name, container):
    low, high = env.box(container)
    return all(low[i] <= v <= high[i] for i, v in enumerate(env.pos(name)))


def over(env, name, container, margin=0.0):
    low, high = env.box(container)
    point = env.pos(name)
    return all(low[i] - margin <= point[i] <= high[i] + margin for i in (0, 1))


def pick_left(env):
    return env.pos("meatcan")[2] - env.start["meatcan"][2] > 0.05 and env.held("meatcan")


def banana_on_plate(env):
    return over(env, "banana", "plate") and bool(env.touching("banana", "plate"))


def cube_away(env):
    return inside(env, "cube", "cabinet")


def fridge_open(env):
    return max(abs(env.joint(n) - env.joint0[n]) for n in ("fridge", "freezer")) > 0.5


def cabinet_empty(env):
    names = ("cube", "banana", "peach")
    return all(not inside(env, n, "cabinet") and env.pos(n)[2] > -0.05 for n in names)


TASKS = {
    # training tasks (Table I)
    "pick the left can": ("user_study/pick_the_left_can.yml", pick_left),
    "put the banana on the plate": ("user_study/put_the_banana_on_the_plate.yml", banana_on_plate),
    "put the cube away": ("user_study/put_the_cube_away.yml", cube_away),
    "open fridge": ("user_study/open_fridge.yml", fridge_open),
    # held-out tasks whose scene file is in the repository (3 of 5)
    "empty the cabinet": ("user_study/empty_the_cabinet.yml", cabinet_empty),
    "close the bottle": ("user_study/close_the_bottle.yml", lambda env: env.cap_ok),
    "pour the can": ("user_study/pour_the_can.yml", lambda env: env.tilt_ok),
}
HELD_OUT = ("empty the cabinet", "close the bottle", "pour the can")
