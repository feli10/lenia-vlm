"""Open the world viewer on this computer (ours, 2027-01-01). Needs nothing but Python.

  python3 scripts/world_viewer.py --add ~/Downloads/viewer.zip      # unpack world files made by world_pack.py into runs/viewer, then open the viewer
  python3 scripts/world_viewer.py                                   # open it again
  python3 scripts/world_viewer.py --only-build                      # just put the folder together, for putting it on a website

The folder is a complete website (page, engine, world files): copied to GitHub Pages as it is, it works the same. Every start puts the newest page from web/worlds into it."""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import shutil
import socketserver
import sys
import threading
import webbrowser
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = [*(ROOT / "web" / "worlds" / f for f in ("index.html", "engine-mace.js", "mace-worker.js", "mace-tools.js")), ROOT / "web" / "mace-live" / "sim.js", ROOT / "web" / "mace-live" / "gpu.js"]


def dumps(x) -> str:
    return json.dumps(x, separators=(",", ":"))


def site(out: Path) -> dict:
    """The page and the engines next to the world files, and the list of what is there."""
    for f in PARTS:
        shutil.copyfile(f, out / f.name)
    E = [json.loads(f.read_text()) for f in sorted((out / "data").glob("*/world.json"))]
    have = {e["id"] for e in E}
    C = [json.loads(f.read_text()) for f in sorted((out / "data").glob("compare-*.json"))]
    index = {"experiments": [{"id": e["id"], "name": e["name"], "kept": len(e["kept"])} for e in sorted(E, key=lambda e: (e["order"], e["id"]))],
             "compares": [{"id": c["id"], "name": c["name"], "of": c["of"]} for c in C if set(c["of"]) <= have]}
    (out / "data" / "index.json").write_text(dumps(index))
    return index


class Quiet(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")                        # a new version is seen at once
        super().end_headers()

    def log_message(self, *a):
        pass


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--add", type=Path, action="append", default=[], help="a zip made by world_pack.py")
    ap.add_argument("--dir", type=Path, default=ROOT / "runs" / "viewer")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--only-build", action="store_true")
    a = ap.parse_args()
    a.dir.mkdir(parents=True, exist_ok=True)
    for z in a.add:
        print(f"unpacking {z} ...", flush=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(a.dir)
    if not list(a.dir.glob("data/*/world.json")):
        sys.exit(f"There are no world files in {a.dir} yet: add a zip made by world_pack.py with --add")
    x = site(a.dir)
    print("In the viewer: " + ", ".join(f"{e['name']} ({e['kept']} worlds)" for e in x["experiments"]))
    if a.only_build:
        return
    for port in range(a.port, a.port + 20):
        try:
            s = Server(("127.0.0.1", port), functools.partial(Quiet, directory=str(a.dir)))
            break
        except OSError:
            continue
    else:
        sys.exit("No free port found.")
    url = f"http://localhost:{port}/"
    print(f"The viewer is open at {url}\nLeave this window open while you use it. Press Control-C to stop.", flush=True)
    threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
