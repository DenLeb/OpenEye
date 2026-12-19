# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""SQLite store of a campaign: configs, streams, sims, builds, board runs; CSV export.

Every row has a status; rows with a final status are skipped when a campaign is resumed.
Ids are readable and stable: stream <cfg>_<net>, sim <cfg>_<net>_<kind>, build <cfg>_<board>_<mhz>,
board run <cfg>_<board>_<mhz>_<net>.
"""
import csv
import json
import sqlite3
import threading
import time

SCHEMA = {
    "configs": ["id TEXT PRIMARY KEY", "params_json TEXT", "problems TEXT", "created REAL"],
    "streams": ["id TEXT PRIMARY KEY", "config_id TEXT", "net TEXT", "net_env_json TEXT", "seed INTEGER",
                "status TEXT", "blob_path TEXT", "blob_sha256 TEXT", "n_transfers INTEGER", "bytes INTEGER",
                "out_bytes INTEGER", "seconds REAL", "message TEXT"],
    "sims": ["id TEXT PRIMARY KEY", "stream_id TEXT", "kind TEXT", "status TEXT", "seconds REAL",
             "log_path TEXT", "message TEXT"],
    "builds": ["id TEXT PRIMARY KEY", "config_id TEXT", "board TEXT", "mhz_req INTEGER", "mhz_actual REAL",
               "status TEXT", "wns REAL", "tns REAL", "whs REAL", "lut INTEGER", "ff INTEGER", "bram REAL",
               "uram INTEGER", "dsp INTEGER", "lut_pct REAL", "ff_pct REAL", "bram_pct REAL", "uram_pct REAL",
               "dsp_pct REAL", "bit_path TEXT", "bit_sha256 TEXT", "pl0_ref_ctrl TEXT", "seconds REAL",
               "log_path TEXT", "flags TEXT", "message TEXT"],
    "board_runs": ["id TEXT PRIMARY KEY", "build_id TEXT", "stream_id TEXT", "board TEXT", "ts REAL",
                   "status TEXT", "runs INTEGER", "errors INTEGER", "t_inf_us_min REAL", "t_inf_us_avg REAL",
                   "t_inf_us_max REAL", "loop_inferences INTEGER", "loop_seconds REAL", "p_idle_mw REAL",
                   "p_busy_mw REAL", "n_samples INTEGER", "e_inf_uj REAL", "e_inf_total_uj REAL",
                   "axi_timeouts INTEGER", "stage INTEGER", "dir TEXT", "message TEXT"],
}

FINAL = {
    "streams": {"ok", "mapping_failed", "error"},
    "sims": {"pass", "fail", "timeout", "error"},
    "builds": {"ok", "timing_failed", "avoid_failed", "does_not_fit", "error"},
    "board_runs": {"ok", "wrong", "timeout", "axi_error", "error", "board_unsafe"},
}


class Store:
    def __init__(self, path):
        self.path = str(path)
        self.lock = threading.Lock()
        self.con = sqlite3.connect(self.path, check_same_thread=False, timeout=60)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        for table, cols in SCHEMA.items():
            self.con.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(cols)})")
            have = {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")}
            for col in cols:  # schema grows: add new columns to old databases
                if col.split()[0] not in have:
                    self.con.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
        self.con.commit()

    def put(self, table, **row):
        """Insert or update the row with this id (columns not given keep their value)."""
        cols = [c.split()[0] for c in SCHEMA[table]]
        unknown = set(row) - set(cols)
        if unknown:
            raise KeyError(f"{table}: unknown columns {unknown}")
        with self.lock:
            old = self.con.execute(f"SELECT * FROM {table} WHERE id=?", (row["id"],)).fetchone()
            if old:
                sets = ", ".join(f"{k}=?" for k in row if k != "id")
                if sets:
                    self.con.execute(f"UPDATE {table} SET {sets} WHERE id=?",
                                     [row[k] for k in row if k != "id"] + [row["id"]])
            else:
                self.con.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                                 list(row.values()))
            self.con.commit()

    def get(self, table, rid):
        with self.lock:
            r = self.con.execute(f"SELECT * FROM {table} WHERE id=?", (rid,)).fetchone()
        return dict(r) if r else None

    def rows(self, table, where="1", args=()):
        with self.lock:
            return [dict(r) for r in self.con.execute(f"SELECT * FROM {table} WHERE {where}", args)]

    def done(self, table, rid):
        """True if the row exists with a final status."""
        r = self.get(table, rid)
        return bool(r) and r["status"] in FINAL[table]

    def add_config(self, cfg):
        if not self.get("configs", cfg.id):
            self.put("configs", id=cfg.id, params_json=json.dumps(cfg.params, sort_keys=True),
                     problems=json.dumps(cfg.problems), created=time.time())

    def export_csv(self, path, varying=None):
        """One row per board run, plus builds without board runs and streams/sims without builds.

        varying: parameter names shown as own columns (default: all that differ between configs)."""
        configs = {r["id"]: json.loads(r["params_json"]) for r in self.rows("configs")}
        if varying is None:
            keys = set().union(*configs.values()) if configs else set()
            varying = sorted(k for k in keys if len({c.get(k) for c in configs.values()}) > 1)
        sims = {}
        for s in self.rows("sims"):
            sims.setdefault(s["stream_id"], {})[s["kind"]] = s["status"]
        streams = {s["id"]: s for s in self.rows("streams")}
        builds = {b["id"]: b for b in self.rows("builds")}
        runs = self.rows("board_runs")
        out = []

        def line(cfg, net=None, build=None, run=None):
            row = {"config": cfg}
            row.update({k: configs.get(cfg, {}).get(k) for k in varying})
            st = streams.get(f"{cfg}_{net}") if net else None
            row.update({"net": net, "stream_status": st and st["status"]})
            for kind in ("isolated", "chained", "board_tb"):
                row[f"sim_{kind}"] = sims.get(f"{cfg}_{net}", {}).get(kind) if net else None
            for k in ("board", "mhz_req", "mhz_actual", "status", "wns", "tns", "whs", "lut", "ff", "bram",
                      "uram", "dsp", "lut_pct", "ff_pct", "bram_pct", "uram_pct", "dsp_pct", "seconds"):
                row[f"build_{k}"] = build and build[k]
            for k in ("status", "runs", "errors", "t_inf_us_min", "t_inf_us_avg", "t_inf_us_max",
                      "loop_inferences", "p_idle_mw", "p_busy_mw", "n_samples", "e_inf_uj", "e_inf_total_uj",
                      "axi_timeouts", "stage", "dir"):
                row[f"run_{k}"] = run and run[k]
            out.append(row)

        used_builds, used_streams = set(), set()
        for r in runs:
            b = builds.get(r["build_id"])
            st = streams.get(r["stream_id"])
            if not b or not st:
                continue
            line(b["config_id"], st["net"], b, r)
            used_builds.add(b["id"])
            used_streams.add(st["id"])
        for b in builds.values():
            if b["id"] not in used_builds:
                line(b["config_id"], None, b)
        for st in streams.values():
            if st["id"] not in used_streams:
                line(st["config_id"], st["net"])
        if not out:
            out.append({"config": None})
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
        return len(out)
