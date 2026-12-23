"""Offline checks of the released MEMO code. No language model, no network."""
import glob
import math
import os
import pathlib
import pickle
import random
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from memo_sim import HELD_OUT, TASKS, SimEnv
from reference_programs import PROGRAMS
from src.llm.rag import DoubleSimRAG
from src.utils import convert_from_simple_to_ds_rag, generate_objects_table

SEEDS = (0, 1, 2)
MEMO = pathlib.Path(__file__).resolve().parent.parent


def check_scenes():
    good = 0
    files = sorted(glob.glob("config/scene/user_study/*.yml"))
    for path in files:
        names = [o["name"] for o in yaml.safe_load(pathlib.Path(path).read_text())["objects"]]
        env = SimEnv(os.path.relpath(path, "config/scene"), 0)
        try:
            table = generate_objects_table(env)
        except TypeError as error:
            print(f"[C1] {pathlib.Path(path).stem}: FAIL, generate_objects_table raises TypeError: {error}")
            env.close()
            continue
        missing = [n for n in names if f"| {n} |" not in table]
        fallen = [n for n in names if env.pos(n)[2] < -0.1 and n != "trashcan"]
        env.close()
        good += not missing
        print(f"[C1] {pathlib.Path(path).stem}: {len(names)} objects, missing {missing}, below table {fallen}")
    print(f"[C1] scenes loaded: {good}/{len(files)}")
    return good == len(files) == 25


def check_motion():
    env = SimEnv("user_study/turn_on_the_faucet.yml", 0)
    env.p.removeBody(env.bodies["faucet"])
    env.top_grasp(0.0)
    rng = random.Random(0)
    reached, errors = 0, []
    for _ in range(20):
        goal = [rng.uniform(0.35, 0.65), rng.uniform(-0.3, 0.3), rng.uniform(0.15, 0.45)]
        before = env.get_state()["ee-euler"]
        env.move_to_position(goal)
        state = env.get_state()
        error = math.dist(goal, state["ee-position"])
        turn = math.dist(before, state["ee-euler"])
        errors.append(error)
        reached += error <= 0.005 and turn <= 0.03
    env.close()
    print(f"[C2] targets reached: {reached}/20, largest position error {1000 * max(errors):.1f} mm")
    return reached >= 18


def check_tasks():
    passed = True
    for task, (scene, test) in TASKS.items():
        idle = 0
        for seed in SEEDS:
            env = SimEnv(scene, seed)
            for _ in range(480):
                env.step()
            idle += bool(test(env))
            env.close()
        passed &= idle == 0
        line = f"[C3] {task}: do nothing {idle}/3"
        if task in PROGRAMS:
            wins = 0
            for seed in SEEDS:
                env = SimEnv(scene, seed)
                PROGRAMS[task](env)
                wins += bool(test(env))
                env.close()
            passed &= wins >= 2
            line += f", our reference program {wins}/3"
        print(line + (" (held-out)" if task in HELD_OUT else ""))
    return passed


def report_cabinet():
    """Information: does the cabinet test notice an emptied drawer? Objects are moved by hand."""
    scene, test = TASKS["empty the cabinet"]
    env = SimEnv(scene, 0)
    PROGRAMS["empty the cabinet"](env)
    drawer = env.joint("cabinet")
    for number, name in enumerate(("cube", "banana", "peach")):
        env.p.resetBasePositionAndOrientation(env.bodies[name], [0.45, 0.2 * number - 0.2, 0.05], [0, 0, 0, 1])
    for _ in range(240):
        env.step()
    print(f"[info] cabinet: drawer at {drawer:.2f} m after our program; test after moving the objects by hand: {bool(test(env))}")
    env.close()


def cosine(one, two):
    return float(np.dot(one, two) / (np.linalg.norm(one) * np.linalg.norm(two)))


def check_retrieval(folder):
    path = os.path.join(folder, "book.pkl")
    book = DoubleSimRAG(filename=None)
    entries = {
        "PICK(soupcan) table soupcan meatcan": "lower before closing",
        "OPEN(cabinet) table cube cabinet": "pull straight back",
        "TEMPLATE OPEN(cabinet)": "def open_cabinet(handle_pos): ...",
        "GENERAL table cube cabinet": "stay clear of the table",
    }
    for key, value in entries.items():
        book.add(key, value)
    query = "OPEN(fridge) table bowl fridge"
    got = {r["key"]: r["score"] for r in book.query(query, top_k=-1, min_score=-1)}
    encode = book.model.encode
    parts = {
        "PICK(soupcan) table soupcan meatcan": ("PICK", "soupcan table soupcan meatcan"),
        "OPEN(cabinet) table cube cabinet": ("OPEN", "cabinet table cube cabinet"),
        "TEMPLATE OPEN(cabinet)": ("OPEN", "cabinet"),
        "GENERAL table cube cabinet": ("GENERAL table cube cabinet", "none"),
    }
    worst = 0.0
    for key, (act, obj) in parts.items():
        ours = 0.75 * cosine(encode("OPEN"), encode(act))
        ours += 0.25 * cosine(encode("fridge table bowl fridge"), encode(obj))
        worst = max(worst, abs(ours - got[key]))
        print(f"[C4] r({query!r}, {key!r}) = {got[key]:.3f}")
    book.save_to_file(path)
    again = DoubleSimRAG(filename=None)
    again.load_from_file(path)
    same = again.metadata == book.metadata and len(again.vectors) == len(entries)
    print(f"[C4] largest difference from the paper's formula {worst:.1e}, save/load equal: {same}")
    return worst < 1e-5 and same


def report_general(_folder):
    """Information: does a GENERAL entry reach the other scenes?"""
    keys = []
    for path in sorted(glob.glob("config/scene/user_study/*.yml")):
        names = [o["name"] for o in yaml.safe_load(pathlib.Path(path).read_text())["objects"]]
        keys.append(" ".join(["GENERAL", "table", *names]))
    book = DoubleSimRAG(filename=None)
    for number, key in enumerate(keys):  # three pairs of scenes have the same objects, so count by scene
        book.add(key, str(number))
    hits = sum(
        len([r for r in book.query(key, top_k=-1) if r["value"] != str(number)]) for number, key in enumerate(keys)
    )
    pairs = len(keys) * (len(keys) - 1)
    print(f"[info] GENERAL entry of one scene retrieved in another scene (score >= 0.8): {hits}/{pairs} pairs")


PRUNE_STUB = '''
import json, runpy, src.llm.llm as m
def query(self, messages, skillbook_content=None):
    text = messages[-1]["content"]
    print("[stub] template given:", "def " in text.split("Optional Code Template")[1])
    items = [l[2:] for l in text.splitlines() if l.startswith("- ")]
    return "None", json.dumps({"feedbacks": items[:1]})
m.LLM.query = query
runpy.run_path("pruning.py", run_name="__main__")
'''


def check_pruning(folder):
    work = os.path.join(folder, "prune")
    os.makedirs(os.path.join(work, "data"))
    shutil.copytree(MEMO / "config", os.path.join(work, "config"))
    shutil.copy(MEMO / "pruning.py", work)
    book = DoubleSimRAG(filename=None)
    for key, value in (
        ("OPEN(cabinet) table cube cabinet", "pull back"),
        ("OPEN(cabinet) table cube cabinet", "pull straight back"),
        ("TEMPLATE OPEN(cabinet)", "def open_cabinet(handle_pos): pass"),
        ("PLACE(cube, cabinet) table cube cabinet", "go higher"),
        ("PLACE(cube, cabinet) table cube cabinet", "release later"),
        ("TEMPLATE PLACE(cube, cabinet)", "def place_cube(target_pos): pass"),
    ):
        book.add(key, value)
    book.save_to_file(os.path.join(work, "data", "skillbook.pkl"))
    stub = os.path.join(work, "stub.py")
    pathlib.Path(stub).write_text(PRUNE_STUB)
    done = subprocess.run([sys.executable, stub], cwd=work, capture_output=True, text=True, check=False)
    if done.returncode:
        print(done.stderr[-800:])
        return False
    for line in done.stdout.splitlines():
        if "Processing key" in line or "[stub]" in line or "new skillbook" in line:
            print("[C5]", line.replace("\x1b[34m", "").replace("\x1b[0m", ""))
    result = glob.glob(os.path.join(work, "data", "skillbook_pruned_*.pkl"))[0]
    with open(result, "rb") as handle:
        kept = pickle.load(handle)["metadata"]
    templates = sum("TEMPLATE" in e["key"] for e in kept)
    pruned = DoubleSimRAG(filename=None)
    pruned.load_from_file(result)
    try:
        pruned.query("OPEN(cabinet) table cube cabinet")
        print("[info] pruned skillbook used directly by DoubleSimRAG: works")
    except (KeyError, ValueError) as error:
        print(f"[info] pruned skillbook used directly by DoubleSimRAG: {error!r}")
    fixed = os.path.join(work, "data", "converted.pkl")
    convert_from_simple_to_ds_rag(result, fixed)
    pruned.load_from_file(fixed)
    found = pruned.query("OPEN(cabinet) table cube cabinet")
    print(f"[info] after utils.convert_from_simple_to_ds_rag: {len(found)} hit")
    print(f"[C5] entries 6 -> {len(kept)}, templates kept {templates}/2")
    return templates == 2 and len(kept) <= 6


def report_scope():
    """Information: can generated code define and call a function, as templates do?"""
    env = SimEnv("user_study/pick_the_left_can.yml", 0)
    programs = {
        "function that uses self": "def lift():\n    self.open_gripper()\nlift()",
        "function that uses math": "def half_turn():\n    return math.pi\nhalf_turn()",
        "function that gets self as argument": "def lift(robot):\n    robot.open_gripper()\nlift(self)",
    }
    for label, code in programs.items():
        try:
            env.run_code(code)
            print(f"[info] run_code, {label}: works")
        except NameError as error:
            print(f"[info] run_code, {label}: NameError: {error}")
    env.close()


def main():
    os.chdir(MEMO)
    with tempfile.TemporaryDirectory() as folder:
        results = {
            "C1 scenes": check_scenes(),
            "C2 motion": check_motion(),
            "C3 task tests": check_tasks(),
            "C4 retrieval": check_retrieval(folder),
            "C5 pruning": check_pruning(folder),
        }
        report_general(folder)
        report_cabinet()
        report_scope()
    for name, value in results.items():
        print(f"[demo] {name}: {'pass' if value else 'FAIL'}")
    print("[demo] These checks need no language model. They do not test the paper's success rates.")
    print(f"[demo] RESULT: {'PASS' if all(results.values()) else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
