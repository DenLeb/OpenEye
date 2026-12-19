# This file is part of the OpenEye project.
# SPDX-License-Identifier: SHL-2.1
"""Create and build the DSE benchmark app per Vitis platform.

    vitis -s dse/bench_app/create_bench_app.py <workspace> <platform> [<platform> ...]
    e.g. vitis -s dse/bench_app/create_bench_app.py /home/lebold/work/vitis_openeye zcu104 kv260 te0865_avoid

Creates app_dse_<platform> on plat_<platform>, links the sources of dse/bench_app and writes
oe_board.h (OE_BOARD_ZCU104 / OE_BOARD_KV260 / OE_BOARD_TE0865) for the power sensors.
"""
import os
import sys

import vitis

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = ["dse_bench.c", "oe_power.c", "oe_power.h", "oe_blob.h", "oe_result.h", "oe_safety.h",
           "platform.c", "platform.h", "platform_config.h"]
DOMAIN = "standalone_psu_cortexa53_0"

ws, platforms = sys.argv[1], sys.argv[2:]
client = vitis.create_client()
client.set_workspace(ws)
for plat in platforms:
    board = "TE0865" if plat.startswith("te0865") else plat.upper()
    name = f"app_dse_{plat}"
    try:
        app = client.get_component(name=name)
    except Exception:
        app = client.create_app_component(
            name=name, platform=f"{ws}/plat_{plat}/export/plat_{plat}/plat_{plat}.xpfm",
            domain=DOMAIN, template="empty_application")
    dst = os.path.join(ws, name, "src")
    for f in SOURCES:
        p = os.path.join(dst, f)
        if os.path.lexists(p):
            os.remove(p)
        os.symlink(os.path.join(HERE, f), p)
    with open(os.path.join(dst, "oe_board.h"), "w") as f:
        f.write(f"// written by create_bench_app.py\n#define OE_BOARD_{board} 1\n")
    app.build()
vitis.dispose()
