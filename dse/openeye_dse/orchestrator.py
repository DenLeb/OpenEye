# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Runs a campaign: streams and simulation gate, builds and board runs in parallel pools, resumable.

Order per configuration:
  streams (per net) -> gate isolated -> chained -> board_tb          (pool limits.sims)
  builds (per board and clock), started once one net of the config is mapped  (pool limits.builds)
  board job (per build: all nets of the config that passed the gate) (one worker per board)
Everything with a final status in the database is skipped; --redo forces a stage again.
"""
import json
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import yaml

from . import DSE, board, build, db, params, proc, sim, spec, streams


def load_site(path=None):
    path = Path(path or DSE / "boards.local.yaml")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: copy dse/boards.example.yaml and fill in the cables")
    return yaml.safe_load(path.read_text())


class Runner:
    def __init__(self, campaign_path, out=None, boards_path=None, redo=(), only_boards=None, dry=False):
        self.site_all = load_site(boards_path)
        self.site = self.site_all["site"]
        self.boards_cfg = self.site_all["boards"]
        ip = params.ip_parameters(Path(self.site["ip_repo"]) / "open_eye_mt_1.0")
        self.c = spec.load(campaign_path, ip)
        self.boards = [b for b in self.c.boards if not only_boards or b in only_boards]
        for b in self.boards:
            if b not in self.boards_cfg:
                raise KeyError(f"board {b} not in boards.local.yaml")
        self.dir = Path(out or self.site["out_dir"]) / self.c.name
        self.dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(campaign_path, self.dir / "campaign.yaml")
        self.store = db.Store(self.dir / "dse.sqlite")
        self.redo = set(redo)
        self.dry = dry
        self.log_lock = threading.Lock()
        self.unsafe = set()

    # ---------------------------------------------------------------- helpers
    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        with self.log_lock:
            print(line, flush=True)
            with open(self.dir / "dse.log", "a") as f:
                f.write(line + "\n")

    def _done(self, table, rid, stage):
        return stage not in self.redo and self.store.done(table, rid)

    def configs(self):
        out = []
        for cfg in self.c.configs:
            self.store.add_config(cfg)
            if cfg.problems:
                self.log(f"config {cfg.id} skipped: {'; '.join(cfg.problems)}")
            else:
                out.append(cfg)
        return out

    # ---------------------------------------------------------------- stages
    def stream_task(self, cfg, net):
        """Streams and gate of one (config, net). Returns True if it may go to the boards."""
        sid = f"{cfg.id}_{net.name}"
        sdir = self.dir / "streams" / sid
        penv = params.env(cfg.params)
        if not self._done("streams", sid, "streams"):
            self.log(f"streams {sid}")
            r = streams.generate(sdir, penv, net, self.c.seed)
            self.store.put("streams", id=sid, config_id=cfg.id, net=net.name, net_env_json=json.dumps(net.env),
                           seed=self.c.seed, **{k: v for k, v in r.items() if k in
                                                ("status", "blob_path", "blob_sha256", "n_transfers", "bytes",
                                                 "out_bytes", "seconds", "message")})
            self.log(f"streams {sid}: {r['status']} {r.get('message', '')}")
        st = self.store.get("streams", sid)
        if st["status"] != "ok":
            return False
        layers = json.loads((sdir / "layers.json").read_text())["layers"]
        timeout = int(self.c.limits["sim_timeout_min"]) * 60
        for kind in sim.KINDS:
            if not self.c.sim.get(kind, True):
                continue
            rid = f"{sid}_{kind}"
            if not self._done("sims", rid, "sims"):
                self.log(f"sim {rid}")
                r = sim.run(sdir, penv, net, self.c.seed, kind, timeout, layers)
                self.store.put("sims", id=rid, stream_id=sid, kind=kind, **r)
                self.log(f"sim {rid}: {r['status']} {r.get('message', '')[:200]}")
            if self.store.get("sims", rid)["status"] != "pass":
                return False
        return True

    def build_task(self, cfg, b, mhz):
        bid = f"{cfg.id}_{b}_{mhz}"
        if not self._done("builds", bid, "builds"):
            self.log(f"build {bid} started")
            self.store.put("builds", id=bid, config_id=cfg.id, board=b, mhz_req=mhz, status="running")
            r = build.run(self.site, b, self.boards_cfg[b], self.dir / "builds" / bid, cfg.params, mhz,
                          jobs=int(self.c.limits.get("build_jobs", 8)), keep_project=self.c.keep_projects)
            self.store.put("builds", id=bid, **r)
            self.log(f"build {bid}: {r['status']} WNS {r.get('wns')} LUT {r.get('lut')} {r.get('message', '')}")
        return self.store.get("builds", bid)

    def board_task(self, b, build_row, runs):
        """runs: [(run_id, stream_id, blob)]"""
        if b in self.unsafe:
            return
        job_dir = self.dir / "board" / build_row["id"]
        self.log(f"board {b}: {build_row['id']} with {', '.join(r[1] for r in runs)}")
        try:
            rows = board.run_job(self.site, b, self.boards_cfg[b], build_row, [(rid, blob) for rid, _, blob in runs],
                                 self.c.bench, job_dir)
        except board.BoardUnsafe as e:
            self.unsafe.add(b)
            self.log(f"!!! board {b} looks unsafe, no more runs on it. Check it by hand.\n{e}")
            for rid, sid, _ in runs:
                self.store.put("board_runs", id=rid, build_id=build_row["id"], stream_id=sid, board=b,
                               ts=time.time(), status="board_unsafe", message=str(e)[:500])
            return
        for rid, sid, _ in runs:
            row = rows[rid]
            self.store.put("board_runs", id=rid, build_id=build_row["id"], stream_id=sid, **row)
            self.log(f"board {rid}: {row['status']} t_avg {row.get('t_inf_us_avg')} us "
                     f"P {row.get('p_idle_mw')}/{row.get('p_busy_mw')} mW {row.get('message', '')}")

    # ---------------------------------------------------------------- main loop
    def run(self):
        cfgs = self.configs()
        nets = self.c.nets
        self.log(f"campaign {self.c.name}: {len(cfgs)} configs x {len(nets)} nets, boards {self.boards}, "
                 f"MHz {self.c.mhz} -> {self.dir}")
        if self.dry:
            for cfg in cfgs:
                varying = {k: cfg.params[k] for k in self.c.raw.get("grid", {})}
                self.log(f"  {cfg.id} {varying}")
            return
        sims = ThreadPoolExecutor(int(self.c.limits["sims"]), thread_name_prefix="sim")
        builds = ThreadPoolExecutor(int(self.c.limits["builds"]), thread_name_prefix="build")
        boards = {b: ThreadPoolExecutor(1, thread_name_prefix=b) for b in self.boards}
        fut = {}
        gate = {cfg.id: {} for cfg in cfgs}           # net -> passed
        built = {}                                    # build id -> row
        build_started, board_started = set(), set()
        by_id = {cfg.id: cfg for cfg in cfgs}

        def start_builds(cfg):
            if cfg.id in build_started:
                return
            build_started.add(cfg.id)
            for b in self.boards:
                for mhz in self.c.mhz:
                    fut[builds.submit(self.build_task, cfg, b, mhz)] = ("build", cfg.id, b, mhz)

        def try_board(cid):
            if len(gate[cid]) < len(nets):
                return
            ok_nets = [n for n in nets if gate[cid].get(n.name)]
            for bid, row in built.items():
                if row["config_id"] != cid or bid in board_started:
                    continue
                if row["status"] != "ok" and not (row["status"] == "timing_failed" and self.c.test_timing_failed):
                    continue
                if not row.get("bit_path") or not row.get("pl0_ref_ctrl"):
                    continue
                runs = []
                for n in ok_nets:
                    sid = f"{cid}_{n.name}"
                    rid = f"{bid}_{n.name}"
                    if not self._done("board_runs", rid, "board"):
                        runs.append((rid, sid, self.store.get("streams", sid)["blob_path"]))
                board_started.add(bid)
                if runs:
                    fut[boards[row["board"]].submit(self.board_task, row["board"], row, runs)] = ("board", bid)

        for cfg in cfgs:
            for net in nets:
                fut[sims.submit(self.stream_task, cfg, net)] = ("stream", cfg.id, net.name)
        try:
            while fut:
                done, _ = wait(list(fut), return_when=FIRST_COMPLETED)
                for f in done:
                    what = fut.pop(f)
                    try:
                        res = f.result()
                    except Exception:
                        self.log(f"{what} raised:\n{traceback.format_exc()}")
                        res = None
                    if what[0] == "stream":
                        cid, net = what[1], what[2]
                        gate[cid][net] = bool(res)
                        st = self.store.get("streams", f"{cid}_{net}")
                        if st and st["status"] == "ok":
                            start_builds(by_id[cid])
                        try_board(cid)
                    elif what[0] == "build":
                        if res:
                            built[res["id"]] = res
                            try_board(res["config_id"])
        except KeyboardInterrupt:
            self.log("interrupted: stopping running processes (finished results are kept)")
            proc.kill_all()
            for ex in [sims, builds, *boards.values()]:
                ex.shutdown(wait=False, cancel_futures=True)
            raise
        for ex in [sims, builds, *boards.values()]:
            ex.shutdown()
        self.store.export_csv(self.dir / "results.csv")
        self.log(f"done, results in {self.dir / 'results.csv'}")
        if self.unsafe:
            self.log(f"!!! unsafe boards: {sorted(self.unsafe)}")


def status(store, out=sys.stdout):
    for table in ("streams", "sims", "builds", "board_runs"):
        counts = {}
        for r in store.rows(table):
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        out.write(f"{table:11s} " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + "\n")
    for r in store.rows("board_runs"):
        out.write(f"  {r['id']:40s} {r['status']:10s} t_avg {r['t_inf_us_avg'] or 0:9.1f} us  "
                  f"P idle/busy {r['p_idle_mw'] or 0}/{r['p_busy_mw'] or 0} mW\n")
    for r in store.rows("builds", "status NOT IN ('ok')"):
        out.write(f"  build {r['id']:30s} {r['status']:13s} {r['message'] or ''}\n")
