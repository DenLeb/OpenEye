# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""python -m openeye_dse {run,status,export,clean} <campaign.yaml>   (run from dse/ or with dse/ on PYTHONPATH)"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

from . import db, orchestrator


def _dir(args):
    name = yaml.safe_load(Path(args.campaign).read_text())["name"]
    out = args.out or orchestrator.load_site(args.boards)["site"]["out_dir"]
    return Path(out) / name


def main(argv=None):
    ap = argparse.ArgumentParser(prog="openeye_dse")
    ap.add_argument("command", choices=["run", "status", "export", "clean"])
    ap.add_argument("campaign")
    ap.add_argument("--out", help="output root (default: site.out_dir of boards.local.yaml)")
    ap.add_argument("--boards", help="board file (default dse/boards.local.yaml)")
    ap.add_argument("--only", nargs="*", help="run only on these boards")
    ap.add_argument("--redo", nargs="*", default=[], choices=["streams", "sims", "builds", "board"],
                    help="run these stages again although they have a final status")
    ap.add_argument("--dry", action="store_true", help="list the configurations only")
    ap.add_argument("--projects", action="store_true", help="clean: delete the Vivado projects of the builds")
    a = ap.parse_args(argv)
    if a.command == "run":
        r = orchestrator.Runner(a.campaign, a.out, a.boards, a.redo, a.only, a.dry)
        try:
            r.run()
        except KeyboardInterrupt:
            return 130
        return 0
    d = _dir(a)
    if not (d / "dse.sqlite").exists():
        print(f"no database in {d}", file=sys.stderr)
        return 1
    store = db.Store(d / "dse.sqlite")
    if a.command == "status":
        orchestrator.status(store)
    elif a.command == "export":
        store.export_csv(d / "results.csv")
        print(d / "results.csv")
    elif a.command == "clean" and a.projects:
        for p in (d / "builds").glob("*/p"):
            shutil.rmtree(p, ignore_errors=True)
            print("removed", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
