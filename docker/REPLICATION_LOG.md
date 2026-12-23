---
venue: IROS
year: 2026
repo: VT-Collab__memo
url: https://github.com/VT-Collab/memo
commit: d98cc8d
paper: "From Local Corrections to Generalized Skills: Improving Neuro-Symbolic Policies with MEMO"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/check_offline.py, docker/memo_sim.py, docker/reference_programs.py, docker/closed_loop.py, docker/run_llm.sh, docker/fetch_ycb.py, docker/requirements.txt, docker/patches/, docker/check_patches.py
base_image: "python:3.10-slim-bookworm (optional target llm: + Ollama binary from ollama/ollama:0.13.5)"
gpu_required: optional
data: "25 scene files bundled; 21 YCB meshes downloaded in the build from VT-Collab/ycb_urdfs; no corrections or skillbook released; stand-in model qwen3:8b (5.2 GB) for the optional part"
demo: "simulator, skill functions, task tests, retrieval and pruning checked without a language model; optional closed loop with a local stand-in model"
run_command: docker build --target demo -t osrr/vt-collab__memo:demo . && docker run --rm --network none osrr/vt-collab__memo:demo
result: partial
result_detail: "Paper's success rates (MEMO 78% vs 28%) not testable: paid Gemini API, human corrections not released. Offline demo prints FAIL: 24/25 scenes load (make_toast crashes), motion 18/20, retrieval formula and pruning pass, our own program for one of three held-out tasks fails. Closed loop with stand-in qwen3:8b and stand-in corrections: 0/16 held-out runs solved in every arm, so no evidence for or against the claim"
fixes: "no dependency list -> pinned packages; YCB meshes missing -> fetched from the lab's ycb_urdfs repository; PyBullet window and real-time sleeps -> DIRECT mode without sleeps; placeholder TASK, SCENE and MODEL constants set from a driver; Gemini -> local Ollama model through the released qwen branch; keyboard and pop-up corrections -> fixed texts triggered by a rule"
image_size: 2.5 GB (6.1 GB with the optional model server, model not included)
build_minutes: 5
work_minutes: 115
date: "2026-12-23"
---

## Summary

MEMO lets a language model write robot code for a Franka Panda, stores human corrections and templates of working code in a
"skillbook", and retrieves and condenses them for new tasks. The paper reports 78% zero-shot success on five held-out simulation
tasks, against 28% without a skillbook. **These success rates could not be tested.** They need the paid Gemini API, the 224
corrections given by 20 people (not released, open issue 1), and a definition of success, which the paper does not give. Two of the five held-out scenes
are not in the repository either.

What was tested: the released simulator, skill functions, retrieval and pruning code, without a language model; and the released
loop with a small local model (`qwen3:8b`) **as a stand-in for Gemini**, with corrections that we wrote **as stand-ins for the
human ones**. Retrieval matches the paper's
formula and pruning runs, but one released scene crashes and we found four faults in the released code (below). With the stand-in
model no held-out run was solved in any arm (0 of 16), so this says nothing about MEMO itself. The result is `partial`.

## Repository

- `main.py` (loop), `pruning.py` (clustering), `src/env/env.py` (PyBullet scene and skill API), `src/llm/rag.py` (retrieval),
  `src/llm/llm.py` (Gemini, GPT, or Ollama for model names with `qwen`), 25 scene files, 2 prompt files.
- One branch, no dependency list, no licence file. One issue (open): a request to publish the correction dataset.
- Missing: the skillbook, the corrections, the YCB meshes (`src/objects/ycb_objects/`), the scenes for "place the apple on the
  table" and "put the food in the oven", any success test, and the baselines DROC-V and pi0.5.

## What the paper claims

Read from the authors' PDF (`docs/static/resources/memo.pdf`), page images and extracted text.

| Claim | Source | Tested here? |
| --- | --- | --- |
| Held-out simulation average: MEMO 78, MEMO-C 42, DROC-V 40, TrajGen (no skillbook) 28% | Fig. 5 | no (stand-in only, 3 of 5 tasks, no DROC-V) |
| Empty the cabinet: MEMO 20, others 0% | Fig. 5 | stand-in only |
| Close the bottle: MEMO 100, MEMO-C 60, DROC-V 40, TrajGen 20% | Fig. 5 | stand-in only |
| Pour the can: MEMO 100, MEMO-C 40, DROC-V 90, TrajGen 50% | Fig. 5 | stand-in only |
| Oven: 80 / 40 / 20 / 0%; apple: 90 / 80 / 50 / 70% (same order) | Fig. 5 | no, scenes not released |
| 224 corrections from 20 people | Table I | no, not released |
| Real robot: MEMO 88% (1.52 corrections), MEMO-C 84% (2.2), DROC-V 60% (2.76), pi0.5 12% | Table II | no, hardware |

Points in the paper that do not agree with each other: the text of Sec. V-B gives TrajGen 40% and DROC-V 28%, Fig. 5 the reverse;
Fig. 4 ends near 65% for MEMO at 12 hours, Fig. 5 gives 78% for the same 12 hours; the five MEMO-C bars average 44%, not 42%;
Sec. V-D compares 1.52 corrections with "2.76 for MEMO-C", which is the DROC-V value in Table II. The text says five trials per
task, but Fig. 5 has values such as 50, 70 and 90%, which five trials cannot give.

## Steps

### Pass criterion (written 2026-12-23 04:30, before the first build or run)

Offline demo, no language model (all must hold):
- C1 all 25 released scenes load with every object of the file in the objects table;
- C2 skill functions: 20 random reachable targets (x 0.35-0.65, y +-0.3, z 0.15-0.45, top grasp), at least 18 reached within the
  code's own thresholds (5 mm, 0.03 rad);
- C3 task tests: a do-nothing run gives 0 successes on the 7 tasks used; a program we write with the released skill API passes each
  of the 3 held-out tasks and "pick the left can" for at least 2 of 3 seeds;
- C4 retrieval: scores of DoubleSimRAG equal the paper's r(q,v) to 1e-5; save/load keeps all entries;
- C5 pruning.py with a scripted model: templates kept, no more entries than before.
Closed loop with a local stand-in model (reported apart, never enough for success):
- C6 held-out success over the 3 available held-out tasks, equal seeds: MEMO - no skillbook >= +20 points AND MEMO >= MEMO-C
  (paper, same 3 tasks, Fig. 5: MEMO 73, MEMO-C 33, no skillbook 23).

Fixed 2026-12-23 04:54, after one plumbing run and before the counted model runs: model qwen3:8b, collection on 4 training tasks with
seed 100, evaluation seeds 0 and 1 for 3 held-out tasks and 3 arms (18 runs), at most 8 subtasks per run.
Stop rule added 2026-12-23 05:00, before the first evaluation run: stop at 06:10 for the time box and report every finished run; C6 is
then judged on the seeds that all three arms completed.
Changed 2026-12-23 05:13, first evaluation run stopped unfinished (no result seen for any arm): a run now ends as failed when the model
returns an empty answer, because the first run spent 90 s per query on them. Evaluation restarted from run 1 for all arms.

### What was done

1. Read the paper, code, issue and branch list. Wrote the criterion above.
2. Image: Python 3.10, PyBullet 3.2.7, CPU PyTorch, `all-MiniLM-L6-v2` (the encoder named in the code and paper). The first two
   builds failed because the PyTorch package index alone has no `flit_core`; it is now an extra index. Host network for the build.
3. The scenes load YCB models from a folder that is not in the repository. The lab's own
   [ycb_urdfs](https://github.com/VT-Collab/ycb_urdfs) (commit 3d70b8e) has all 21 with the same names and folder, `ycb_assets`.
   We assume that these are the meshes the authors used.
4. `PandaEnv` is used unmodified, with PyBullet in DIRECT mode and without the 1/240 s sleep per step. The physics step is the same.
5. Task tests on the simulator state (`docker/memo_sim.py`), because the paper gives none: left can lifted 5 cm and touched by
   the gripper; cap in contact with the top 2 cm of the bottle; can tilted 60 degrees above and within 10 cm of the bowl; all
   three objects outside the cabinet's bounding box.
6. The first offline run stopped at `make_toast` with a traceback. The check now reports it and goes on; C1 stays failed.
7. Our reference programs are test tools, not part of MEMO, and were edited after their first run: the gripper yaw for the left
   can (1/3, then 3/3) and the grasps in the drawer (0/3 before and after). The task tests and the criterion were not changed.
8. Closed loop with `qwen3:8b`, container with `--network none`, on the GPU. The released code sends model names with `qwen` to
   Ollama, so this path is upstream's. We added an output limit of 8192 tokens, a 16384-token context, a fixed seed, and removal of
   Markdown fences. As in the released program, an exception in generated code ends the run.
9. Skillbook with stand-ins: a rule (object lifted, placed or joint moved) replaced the person, and nine sentences
   written before the runs replaced the corrections. Four training runs gave 3 corrections and 5 entries (4 texts, 1 template);
   the authors had 224. `pruning.py` kept 5 of 5 entries and shortened the texts, so MEMO and MEMO-C differ very little here.
   Nothing was added to the skillbook during evaluation.

Runs used 2 CPU cores. Two offline runs gave identical results.

## Result

Offline demo (final image, both runs equal):

```
[C1] make_toast: FAIL, generate_objects_table raises TypeError: 'NoneType' object is not subscriptable
[C1] scenes loaded: 24/25
[C2] targets reached: 18/20, largest position error 5.0 mm
[C3] pick the left can: do nothing 0/3, our reference program 3/3
[C3] empty the cabinet: do nothing 0/3, our reference program 0/3 (held-out)
[C3] close the bottle: do nothing 0/3, our reference program 3/3 (held-out)
[C3] pour the can: do nothing 0/3, our reference program 3/3 (held-out)
[C4] largest difference from the paper's formula 4.7e-08, save/load equal: True
[C5] entries 6 -> 4, templates kept 2/2
[info] pruned skillbook used directly by DoubleSimRAG: KeyError('branch')
[info] GENERAL entry of one scene retrieved in another scene (score >= 0.8): 24/600 pairs
[info] run_code, function that uses self: NameError: name 'self' is not defined
[demo] C1 scenes: FAIL
[demo] C2 motion: pass
[demo] C3 task tests: FAIL
[demo] C4 retrieval: pass
[demo] C5 pruning: pass
[demo] RESULT: FAIL
```

C1 fails because of the released code. C3 fails because of our own program: it opens the drawer, but the fingers hit
the neighbouring objects or the hand hits the cabinet. The test itself notices an emptied drawer (objects moved by hand: True).
This was also the hardest task in the paper (20% for MEMO, 0% for the others).

Closed loop, **stand-in model and stand-in corrections, not comparable with the paper**:

| Held-out task | Paper, Gemini: none / MEMO-C / MEMO | Stand-in, solved runs: none | MEMO-C | MEMO |
| --- | --- | --- | --- | --- |
| Empty the cabinet | 0 / 0 / 20% | 0/2 | 0/2 | 0/2 |
| Close the bottle | 20 / 60 / 100% | 0/2 | 0/2 | 0/2 |
| Pour the can | 50 / 40 / 100% | 0/2 | 0/1 | 0/1 |

C6 fails: 0 against 0 on seed 0, the only seed that all arms completed before the time limit. Two of the 18 planned runs were not
finished. The model is at the floor, so the comparison between arms has no meaning: 13 of 16 runs ended with an empty answer (the output limit that we set was spent on
reasoning), 2 at the subtask limit, 1 on a syntax error in the generated code. Of the training runs, only "open fridge" reached
its goal, and all four stopped on an exception in the generated code.

One observation made after the runs (one run per arm, no evidence): in "pour the can", seed 0, the model with
either skillbook opened the gripper, went down to the can and carried it to the bowl. Without a skillbook it closed the gripper 12 cm
above the can.

### Faults in the released code

- `make_toast.yml` cannot be used: `RoboCasaObject.get_state` (`src/objects/objects.py:66`) reads link 1 of any object that has a
  joint, and the toaster has only one joint (link 0). The first prompt of `main.py` needs this table.
- `PandaEnv.run_code` executes code inside a method without a shared namespace. A function defined in the generated code cannot
  see `self` or `math` (`NameError`), although the templates that MEMO stores are such functions. Passing `self` as an argument works.
- `pruning.py` writes entries without the `branch` field that `DoubleSimRAG.query` reads (`KeyError`). The helper
  `convert_from_simple_to_ds_rag` in `src/utils.py` repairs the file, but no document mentions it.
- `pruning.py` looks for the template under `key.split(" ")[0]`. For actions with two arguments, such as `PLACE(cube, cabinet)`,
  this gives `PLACE(cube,` and no template is found. The paper conditions the clustering on that template.

Difference from the paper: Sec. IV-A stores general advice under one shared global key. The code adds the object list of the scene to
the key, so with the released threshold of 0.8 a general entry reaches another scene in only 24 of 600 ordered
scene pairs. (Corrected 2026-12-23: the first count, 18, left out the three pairs of scenes with the same object list.)

Did the authors use this exact version for the paper? Not known.

### Optional patches (added 2026-12-23, after the replication)

`docker/patches/` has three small patches. The image does not apply them, and no result above uses them. The pass rules and limits
were written before the first run. `docker/check_patches.py` applies them to a copy and compares it with the released code.

| Patch | Result | Limit |
| --- | --- | --- |
| `objects.patch`: read link 1 only when an object has two or more joints | `make_toast` gives an object table; the tables of the other 24 scenes are unchanged | the toaster gets no handle row; the toast task itself was not tried |
| `run_code.patch`: one namespace for `exec` | functions see `self` and `math`; comprehensions see top-level variables; 4 plain test programs and 15 program histories recorded in the stand-in runs end in the same state as before | programs that stopped with `NameError` now go on, so results with a model can change; no model was run with it |
| `pruning.patch`: template looked up by the whole call; entries keep their fields | the template is found for one argument, two arguments and a name with a space (`GRASP(cabinet handle)`); `DoubleSimRAG` reads the file, with the same answers as after the converter | a skillbook in the older `SimpleRAG` format still needs the converter |

With all three applied, the offline demo loads 25/25 scenes and C2 to C5 do not change. It still ends with FAIL, because of our own
cabinet program.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/VT-Collab__memo.git
cd VT-Collab__memo
docker build --target demo -t osrr/vt-collab__memo:demo .      # add --network=host if names do not resolve
docker run --rm --network none osrr/vt-collab__memo:demo   # about 1 min on 2 CPU cores, exit code 1

# optional: test the patches (this file is in the pull request branch, not in the branch cloned above)
docker run --rm --network none osrr/vt-collab__memo:demo python docker/check_patches.py

# optional: closed loop with the stand-in model (GPU, 7.5 GB of memory, 1 to 2 h)
docker build --target llm -t osrr/vt-collab__memo:llm .
mkdir -p models out && chmod 777 out
docker run --rm -d --name memo_pull -v "$PWD/models:/root/.ollama" ollama/ollama:0.13.5
docker exec memo_pull ollama pull qwen3:8b && docker stop memo_pull
docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v "$PWD/models:/models:ro" -v "$PWD/out:/out" osrr/vt-collab__memo:llm
```

## Limitations / notes

- Not tested: every success rate of the paper with its own model, the human corrections, DROC-V, pi0.5, the oven and apple tasks,
  and the real robot.
- The stand-in evaluation is too small and too weak to support or contradict the paper.
- Our task tests may be stricter or looser than the authors' judgement.
- The evaluation was restarted once, before any run had finished, to end a run at the first empty answer. The rule is the same for all arms.
- The generated code is executed as Python. Run it only in a container without network, as done here.
- The CPU path exists for the offline demo. The stand-in model was run on the GPU only.

## Reviewer note (2026-12-23)

- Result `partial` confirmed, as a borderline case: **no number of the paper was reproduced**. What was verified is part of the released software: 24 of 25 scenes, the motion functions, the retrieval formula and the pruning step. The released loop also ran from end to end with a stand-in model.
- The 16 finished model runs were counted again from the raw results: none 0/6, MEMO-C 0/5, MEMO 0/5; 13 ended on an empty answer, 2 at the subtask limit, 1 on a syntax error. The empty answers come from an output limit that we set, so these runs say nothing about MEMO.
- The two offline runs are equal except for the names of temporary folders.
- Confirmed in the source: `get_state` reads link 1 of every object with a joint (`objects.py:66`); `run_code` calls `exec` inside a method without a namespace (both `NameError`s were reproduced in a small separate test); `pruning.py:107` cuts the key at the first space, so an action with two arguments does not match its template.
- C3 failed because of our own test program, not because of the released code. C1 failed because of the released code.
