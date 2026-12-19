import csv
import json

import pytest

from openeye_dse import DSE, db, params, spec

IP_DIR = "/home/lebold/work/ip_repo/open_eye_mt_1.0"


@pytest.fixture(scope="module")
def defaults():
    return params.ip_parameters(IP_DIR)


def test_ip_parameters(defaults):
    assert defaults["CLUSTER_ROWS"] >= 1
    assert "QUANT_AMOUNT" in defaults and "PSUM_DELAY_STAGES" in defaults
    assert len(defaults) > 30


def test_complete_and_unknown(defaults):
    p = params.complete(defaults, {"CLUSTER_ROWS": 1}, {"PARALLEL_MACS": 2})
    assert p["CLUSTER_ROWS"] == 1 and p["PARALLEL_MACS"] == 2 and set(p) == set(defaults)
    with pytest.raises(KeyError):
        params.complete(defaults, {"NO_SUCH": 1})


def test_rules(defaults):
    ok = params.complete(defaults, {"CLUSTER_ROWS": 1, "CLUSTER_COLUMNS": 1, "PSUM_ROTATION": 0})
    assert params.violations(ok) == []
    bad = params.complete(defaults, {"CLUSTER_COLUMNS": 4, "DMA_BITWIDTH": 128, "CLUSTER_ROWS": 1,
                                     "PSUM_ROTATION": 1})
    assert len(params.violations(bad)) == 3


def test_campaign_expand(defaults):
    c = spec.load(DSE / "campaigns" / "mnist_smoke.yaml", defaults)
    assert len(c.configs) == 4
    assert len({cfg.id for cfg in c.configs}) == 4
    again = spec.load(DSE / "campaigns" / "mnist_smoke.yaml", defaults)
    assert [x.id for x in again.configs] == [x.id for x in c.configs]
    assert [n.name for n in c.nets] == ["mnist", "conv16"]
    assert c.mhz == [100, 200] and c.limits["builds"] == 12


def test_duplicates_removed(defaults):
    cfgs = spec.expand({"CLUSTER_ROWS": 1}, {"CLUSTER_ROWS": [1, 1]}, [{"CLUSTER_ROWS": 1}], defaults)
    assert len(cfgs) == 1


def test_db_roundtrip_and_csv(tmp_path, defaults):
    s = db.Store(tmp_path / "x.sqlite")
    cfg = spec.expand({"CLUSTER_ROWS": 1, "PSUM_ROTATION": 0}, {"PARALLEL_MACS": [1, 2]}, [], defaults)
    for c in cfg:
        s.add_config(c)
    a = cfg[0].id
    s.put("streams", id=f"{a}_mnist", config_id=a, net="mnist", status="ok")
    s.put("sims", id=f"{a}_mnist_isolated", stream_id=f"{a}_mnist", kind="isolated", status="pass")
    s.put("builds", id=f"{a}_kv260_100", config_id=a, board="kv260", mhz_req=100, status="running")
    assert not s.done("builds", f"{a}_kv260_100")
    s.put("builds", id=f"{a}_kv260_100", status="ok", wns=0.5)
    assert s.done("builds", f"{a}_kv260_100") and s.get("builds", f"{a}_kv260_100")["board"] == "kv260"
    s.put("board_runs", id=f"{a}_kv260_100_mnist", build_id=f"{a}_kv260_100", stream_id=f"{a}_mnist",
          board="kv260", status="ok", t_inf_us_avg=1640.0)
    n = s.export_csv(tmp_path / "r.csv")
    rows = list(csv.DictReader(open(tmp_path / "r.csv")))
    assert n == len(rows) == 1
    assert rows[0]["PARALLEL_MACS"] in ("1", "2") and rows[0]["run_t_inf_us_avg"] == "1640.0"
    assert rows[0]["sim_isolated"] == "pass"
    with pytest.raises(KeyError):
        s.put("builds", id="x", nope=1)
