"""MEMO's own main.py and pruning.py in closed loop with a local stand-in model.

This is NOT the paper's setup: a small open-weight model replaces Gemini, and
fixed sentences chosen by a rule replace the corrections of 20 people.
Usage: closed_loop.py collect|prune|evaluate   (folders: $MEMO_OUT)
"""
import contextlib
import glob
import json
import os
import pathlib
import re
import runpy
import shutil
import sys
import time

import ollama

import main as memo
import src.llm
import src.llm.llm as llm_module
from memo_sim import HELD_OUT, TASKS, SimEnv, over
from src.llm.rag import DoubleSimRAG
from src.utils import convert_from_simple_to_ds_rag

MODEL = os.environ.get("MEMO_MODEL", "qwen3:8b")
OUT = pathlib.Path(os.environ.get("MEMO_OUT", "/out"))
SEEDS = [int(s) for s in os.environ.get("MEMO_SEEDS", "0 1").split()]
MAX_SUBTASKS = 8
MAX_CORRECTIONS = 3
TRAINING = ("pick the left can", "put the banana on the plate", "put the cube away", "open fridge")

# Stand-in corrections. Written before the first model run, never changed.
FEEDBACK = {
    "PICK": (
        "You did not pick it up. Turn the gripper to a top grasp, open it, go above the object first, then go "
        "down until the fingers are around the middle of the object, close the gripper, and only then lift it.",
        "Close the gripper across the narrow side of the object. The object must be less than 8 cm wide in that "
        "direction, so turn the gripper to match the yaw of the object.",
        "Go lower before you close the gripper, and lift the object at least 20 cm straight up afterwards.",
    ),
    "PLACE": (
        "It did not end where it should. Lift the object high first, move above the centre of the target, then go "
        "down and open the gripper just above the target.",
        "Do not push the target with the object. Stay well above it while you move sideways and only go down when "
        "you are over its centre.",
        "Open the gripper to let go of the object, then move straight up before you do anything else.",
    ),
    "OPEN": (
        "It did not open. Align the gripper from the side to fit the handle, open it, move in front of the handle, "
        "move forward until the handle is between the fingers, close the gripper, and pull back towards the robot.",
        "Use a vertical side alignment for a horizontal handle and a horizontal side alignment for a vertical "
        "handle. Approach straight from the front.",
        "Keep the gripper closed on the handle while you pull, pull further than you think, and for a hinged door "
        "follow the arc of the door.",
    ),
}
VERBS = {"PICK": "PICK", "GRASP": "PICK", "GRAB": "PICK", "LIFT": "PICK", "PICK_UP": "PICK",
         "PLACE": "PLACE", "PUT": "PLACE", "MOVE": "PLACE", "DROP": "PLACE", "OPEN": "OPEN"}


class EpisodeEnd(Exception):
    """Stops an episode at one of our limits."""


class LoopEnv(SimEnv):
    """Adds the start state of each subtask and removes Markdown fences."""

    mark = None

    def get_checkpoint(self):
        self.mark = {n: (self.pos(n), self.joint(n)) for n in self.bodies}
        return super().get_checkpoint()

    def run_code(self, code):
        code = re.sub(r"^\s*```(?:python)?\s*$", "", code, flags=re.MULTILINE)
        return super().run_code(code)


def limited_chat(**kwargs):
    """The released call, plus an output limit and a fixed sampling seed."""
    kwargs["options"] = dict(kwargs.get("options") or {}, num_predict=8192, seed=0)
    return ollama.Client(timeout=400).chat(**kwargs)


llm_module.chat = limited_chat


def subtask_failed(env, subtask):
    """Rule that replaces the person: (failed, kind of correction)."""
    match = re.match(r"\s*(\w+)\(([^)]*)\)", subtask)
    if not match:
        return False, None
    kind = VERBS.get(match.group(1).upper())
    names = [n for n in (a.strip().lower().replace(" handle", "") for a in match.group(2).split(",")) if n in env.bodies]
    if kind is None or not names:
        return False, None
    start, joint = env.mark[names[0]]
    if kind == "PICK":
        return not (env.pos(names[0])[2] - start[2] > 0.04 and env.held(names[0])), kind
    if kind == "OPEN":
        return abs(env.joint(names[0]) - joint) < 0.05, kind
    if len(names) < 2:
        return False, None
    return not (over(env, names[0], names[1], 0.03) and not env.held(names[0])), kind


def episode(task, seed, book, learn, log_path):
    """One run of main.main() with the released loop; returns a result record."""
    scene, test = TASKS[task]
    env = LoopEnv(scene, seed)
    seen = {"subtasks": [], "corrections": 0, "last": "", "queries": 0}
    query, identify, consolidate = memo.get_model_output, memo.identify_next_subtask, memo.consolidate_success

    def count_query(*args, **kwargs):
        seen["queries"] += 1
        reasoning, content = query(*args, **kwargs)
        if not content.strip():  # the output limit was spent on reasoning; temperature 0 would repeat it
            raise EpisodeEnd("empty answer")
        return reasoning, content

    def watch_subtask(*args, **kwargs):
        if len(seen["subtasks"]) >= MAX_SUBTASKS:
            raise EpisodeEnd("subtask limit")
        seen["last"] = identify(*args, **kwargs)
        seen["subtasks"].append(seen["last"])
        return seen["last"]

    def judge(seconds=5):
        del seconds
        if not learn:
            return
        failed, kind = subtask_failed(env, seen["last"])
        if failed:
            if seen["corrections"] >= MAX_CORRECTIONS:
                raise EpisodeEnd("correction limit")
            seen["kind"] = kind
            raise KeyboardInterrupt  # what Ctrl+C does in the released program

    def popup(subtask):
        del subtask
        text = FEEDBACK[seen["kind"]][seen["corrections"]]
        seen["corrections"] += 1
        print(f"[stand-in correction] {text}")
        return text

    memo.TASK, memo.MODEL, memo.VIDEO_PATH = task, MODEL, None
    memo.PandaEnv = lambda scene_config: env
    memo.RAG = lambda filename: book
    memo.get_model_output, memo.identify_next_subtask = count_query, watch_subtask
    memo.wait_for_user_approval, memo.get_feedback_via_popup = judge, popup
    if not learn:
        memo.consolidate_success = lambda *args, **kwargs: None
    began, end = time.time(), "DONE()"
    with open(log_path, "w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        try:
            memo.main()
        except EpisodeEnd as limit:
            end = str(limit)
        except Exception as error:  # generated code can raise anything; the released program stops here
            end = f"{type(error).__name__}: {error}"[:160]
        finally:
            memo.get_model_output, memo.identify_next_subtask, memo.consolidate_success = query, identify, consolidate
    for _ in range(240):
        env.step()
    record = {"task": task, "seed": seed, "success": bool(test(env)), "end": end,
              "corrections": seen["corrections"], "queries": seen["queries"],
              "subtasks": [s[:60] for s in seen["subtasks"]], "seconds": round(time.time() - began)}
    env.close()
    return record


def report(name, record):
    line = json.dumps(record)
    print(f"[{name}] {line}", flush=True)
    with open(OUT / f"{name}.jsonl", "a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def collect():
    book = DoubleSimRAG(filename=None)
    for task in TRAINING:
        for seed in (100,):
            report("collect", episode(task, seed, book, True, OUT / f"collect_{task.replace(' ', '_')}_{seed}.log"))
            book.save_to_file(str(OUT / "skillbook.pkl"))
    for entry in book.metadata:
        print(f"[skillbook] {entry['key']}: {entry['value'][:160]!r}")


def prune():
    shutil.copy(OUT / "skillbook.pkl", "data/skillbook.pkl")
    original = src.llm.LLM
    src.llm.LLM = lambda key, url, conf, _model: original(key, url, conf, MODEL)
    runpy.run_path("pruning.py", run_name="__main__")
    newest = sorted(glob.glob("data/skillbook_pruned_*.pkl"))[-1]
    convert_from_simple_to_ds_rag(newest, str(OUT / "skillbook_pruned.pkl"))


def evaluate():
    books = {"none": DoubleSimRAG(filename=None), "MEMO-C": DoubleSimRAG(filename=None),
             "MEMO": DoubleSimRAG(filename=None)}
    books["MEMO-C"].load_from_file(str(OUT / "skillbook.pkl"))
    books["MEMO"].load_from_file(str(OUT / "skillbook_pruned.pkl"))
    wins = {arm: [] for arm in books}
    for seed in SEEDS:
        for task in HELD_OUT:
            for arm, book in books.items():
                record = episode(task, seed, book, False, OUT / f"eval_{arm}_{task.replace(' ', '_')}_{seed}.log")
                report("evaluate", {"arm": arm, **record})
                wins[arm].append(record["success"])
    rate = {arm: 100 * sum(w) / len(w) for arm, w in wins.items()}
    for arm, value in rate.items():
        print(f"[llm] {arm}: {sum(wins[arm])}/{len(wins[arm])} held-out runs solved ({value:.0f}%), stand-in {MODEL}")
    good = rate["MEMO"] - rate["none"] >= 20 and rate["MEMO"] >= rate["MEMO-C"]
    print("[llm] paper, same 3 tasks, Gemini: none 23%, MEMO-C 33%, MEMO 73%")
    print(f"[llm] C6 paper's ordering with the stand-in: {'pass' if good else 'FAIL'}")


if __name__ == "__main__":
    {"collect": collect, "prune": prune, "evaluate": evaluate}[sys.argv[1]]()
