"""Test the optional patches in docker/patches on a copy of the code, before and after.

The code in the image is not changed. No language model, no network.
Usage: python docker/check_patches.py
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
PATCHES = ("objects.patch", "run_code.patch", "pruning.patch")
SCENE = "user_study/pick_the_left_can.yml"
PLAIN = {
    "pick": "x, y, z = 0.5, -0.2, 0.09\nself.open_gripper()\nself.top_grasp(0)\n"
            "for h in (0.15, 0.0):\n    self.move_to_position([x, y, z + h])\nself.close_gripper()\n"
            "self.move_to_position([x, y, 0.35])\nprint('done', x)",
    "names of env.py": "self.move_to_position([0.5, 0.1, 0.3])\nprint(round(math.sin(1), 3), np.arange(3), p.DIRECT, os.sep)\n"
                       "time.sleep(0)\nself.spin_gripper(0.4)",
    "function with arguments": "def go(robot, z):\n    robot.move_to_position([0.5, 0.0, z])\ngo(self, 0.3)\ngo(self, 0.2)",
    "raises": "self.move_to_position([0.5, 0.0, 0.3])\nraise ValueError('stop')",
}
SHARED = {
    "function uses self": "def go():\n    self.move_to_position([0.5, 0.0, 0.3])\ngo()\nprint('ok')",
    "function uses math": "def turn():\n    return math.pi\nprint(turn())",
    "function uses np": "def zero():\n    return np.zeros(2)\nprint(zero())",
    "comprehension uses variable": "x = 0.5\nprint([x + d for d in (0.1, 0.2)])",
}
# key -> is a template expected for it after the patch?
KEYS = {
    "OPEN(cabinet) table cube cabinet": True,
    "PLACE(cube, cabinet) table cube cabinet": True,
    "GRASP(cabinet handle) table cube cabinet": True,
    "GENERAL table cube cabinet": False,
}


def run_program(code, scene=SCENE, seed=0):
    """Printed text or error, then joint positions and object poses."""
    from memo_sim import SimEnv
    env = SimEnv(scene, seed)
    try:
        text = env.run_code(code)
    except Exception as error:  # the test programs may raise anything
        text = f"{type(error).__name__}: {error}"
    state = [env.get_state()["joint-position"], [env.p.getBasePositionAndOrientation(b) for b in env.bodies.values()]]
    env.close()
    return [text, repr(state)]


def probe_tables():
    from memo_sim import SimEnv
    from src.utils import generate_objects_table
    tables = {}
    for path in sorted(pathlib.Path("config/scene/user_study").glob("*.yml")):
        env = SimEnv(f"user_study/{path.name}", 0)
        try:
            tables[path.stem] = generate_objects_table(env)
        except TypeError as error:
            tables[path.stem] = f"TypeError: {error}"
        env.close()
    return tables


def probe_pruning(simple=False):
    """Run pruning.py with a scripted model; returns templates seen and what DoubleSimRAG reads."""
    import runpy
    import src.llm.llm as llm_module
    from src.llm.rag import DoubleSimRAG, SimpleRAG
    from src.utils import convert_from_simple_to_ds_rag
    book = (SimpleRAG if simple else DoubleSimRAG)(filename=None)
    for key in KEYS:
        book.add(key, "go higher")
        book.add(key, "go much higher")
        if KEYS[key]:
            book.add("TEMPLATE " + key.split(" table")[0], "def skill(): pass  # " + key)
    os.makedirs("data", exist_ok=True)
    book.save_to_file("data/skillbook.pkl")
    given = []

    def query(_self, messages, skillbook_content=None):
        del skillbook_content
        given.append("def skill" in messages[-1]["content"])
        return "None", json.dumps({"feedbacks": ["go higher"]})

    llm_module.LLM.query = query
    for old in pathlib.Path("data").glob("skillbook_pruned_*.pkl"):
        old.unlink()
    runpy.run_path("pruning.py", run_name="__main__")
    result = str(next(pathlib.Path("data").glob("skillbook_pruned_*.pkl")))
    convert_from_simple_to_ds_rag(result, "data/converted.pkl")
    answers = []
    for name in (result, "data/converted.pkl"):
        pruned = DoubleSimRAG(filename=None)
        pruned.load_from_file(name)
        try:
            hits = [pruned.query(key, top_k=-1, min_score=0.5) for key in KEYS]
            answers.append([[(h["key"], h["value"], h["branch"], round(h["score"], 5)) for h in one] for one in hits])
        except (KeyError, ValueError) as error:
            answers.append(repr(error))
    return {"template": dict(zip(KEYS, given)), "direct": answers[0], "converted": answers[1]}


def probe(output):
    data = {
        "tables": probe_tables(),
        "plain": {name: run_program(code) for name, code in PLAIN.items()},
        "shared": {name: run_program(code)[0] for name, code in SHARED.items()},
        "pruning": probe_pruning(),
        "pruning_simple": probe_pruning(simple=True),
    }
    pathlib.Path(output).write_text(json.dumps(data))


def make_tree(folder, patched):
    tree = pathlib.Path(folder) / ("patched" if patched else "released")
    shutil.copytree(ROOT, tree, ignore=shutil.ignore_patterns("logs", "videos", "data", "docs", ".git"))
    for name in PATCHES if patched else ():
        subprocess.run(["patch", "-p1", "-i", str(ROOT / "docker/patches" / name)], cwd=tree, check=True)
    return tree


def main():
    found = {}
    with tempfile.TemporaryDirectory() as folder:
        for patched in (False, True):
            tree = make_tree(folder, patched)
            output = tree / "probe.json"
            env = dict(os.environ, PYTHONPATH=f"{tree}:{tree / 'docker'}")
            subprocess.run([sys.executable, str(tree / "docker/check_patches.py"), "probe", str(output)],
                           cwd=tree, env=env, check=True, stdout=subprocess.DEVNULL)
            found[patched] = json.loads(output.read_text())
    old, new = found[False], found[True]
    others = [n for n in old["tables"] if n != "make_toast"]
    same = sum(old["tables"][n] == new["tables"][n] for n in others)
    print("[1] make_toast before:", old["tables"]["make_toast"])
    rows = [line for line in new["tables"]["make_toast"].splitlines() if line.startswith("| toaster")]
    print("[1] make_toast after:", rows)
    print(f"[1] other tables unchanged: {same}/{len(others)}")
    good = [len(rows) == 1 and same == len(others) == 24]
    for name, before in old["plain"].items():
        print(f"[2] plain program, {name}: same result {before == new['plain'][name]} ({before[0].strip()!r})")
    for name, before in old["shared"].items():
        print(f"[2] {name}: {before.strip()!r} -> {new['shared'][name].strip()!r}")
    good.append(old["plain"] == new["plain"] and not any("Error" in text for text in new["shared"].values()))
    for name in ("pruning", "pruning_simple"):
        for label, tree in (("before", old), ("after", new)):
            direct = tree[name]["direct"]
            print(f"[3] {name} {label}: template given {tree[name]['template']}")
            print(f"[3] {name} {label}: read directly {direct if isinstance(direct, str) else 'works'}, "
                  f"equal to converted file {direct == tree[name]['converted']}")
    after = new["pruning"]
    good.append(after["template"] == KEYS and not isinstance(after["direct"], str)
                and after["direct"] == after["converted"])
    for name, value in zip(PATCHES, good):
        print(f"[patches] {name}: {'pass' if value else 'FAIL'}")
    return 0 if all(good) else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["probe"]:
        probe(sys.argv[2])
    else:
        sys.exit(main())
