"""Fetch the YCB meshes that the MEMO scenes need but the repository lacks.

src/objects/objects.py loads them from src/objects/ycb_objects/ycb_assets. The
files (same names and layout) are in https://github.com/VT-Collab/ycb_urdfs.
Usage: python fetch_ycb.py <scene folder> <destination folder>
"""
import pathlib
import re
import sys
import time

import requests
import yaml

COMMIT = "3d70b8e37d104dfd687c6e671594aae96a55989f"
BASE = f"https://raw.githubusercontent.com/VT-Collab/ycb_urdfs/{COMMIT}/ycb_assets/"


def fetch(rel, dest):
    target = dest / rel
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(8):
        try:
            reply = requests.get(BASE + rel, timeout=60)
            reply.raise_for_status()
            target.write_bytes(reply.content)
            return
        except requests.RequestException as error:
            print(f"retry {attempt + 1} for {rel}: {error}", flush=True)
            time.sleep(3)
    raise SystemExit(f"could not download {rel}")


def main():
    scenes, dest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    names = set()
    for scene in sorted(scenes.glob("*.yml")):
        for spec in yaml.safe_load(scene.read_text())["objects"]:
            if spec.get("loader") == "ycb":
                names.add(spec["urdf"])
    for name in sorted(names):
        fetch(f"{name}.urdf", dest)
        text = (dest / f"{name}.urdf").read_text()
        for mesh in sorted(set(re.findall(r'filename="([^"]+)"', text))):
            fetch(mesh, dest)
        folder = f"{name}/google_16k/"
        fetch(folder + "textured.mtl", dest)
        fetch(folder + "texture_map.png", dest)
        print("fetched", name, flush=True)


if __name__ == "__main__":
    main()
