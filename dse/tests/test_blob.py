import re
import struct
from pathlib import Path

import pytest

from openeye_dse import streams

BOARD_STREAMS = Path("/home/lebold/work/vitis_openeye/streams/mnist")


def _demo(tmp_path):
    demo = tmp_path / "demo"
    for name, files in {"a": {"": [1, 2, 3]}, "b": {"": [2**64 - 1], "_1": [5, 6]}}.items():
        d = demo / f"layer_{name}"
        d.mkdir(parents=True)
        for suffix, words in files.items():
            (d / f"dma_stream_input{suffix}.txt").write_text("\n".join(map(str, words)) + "\n")
    (demo / "layer_c").mkdir()
    (demo / "layer_c" / "dma_stream_input.txt").write_text("7\n8\n")
    (demo.parent / "board_ref.txt").write_text(format(9, "064b") + "\n" + "-" * 8 + format(2**63, "064b")[8:] + "\n")
    return demo


def test_roundtrip(tmp_path):
    blob, info = streams.build_blob(_demo(tmp_path), ["a", "b", "c"])
    assert len(blob) % 64 == 0
    transfers, outs, ref, mask = streams.read_blob(blob)
    words = [list(struct.unpack(f"<{len(t) // 8}Q", t)) for t in transfers]
    assert words == [[1, 2, 3], [2**64 - 1], [5, 6], [7, 8]]
    assert outs == [0, 0, 0, 16]
    assert struct.unpack("<2Q", ref) == (9, 0)  # undefined top byte reads as 0
    assert mask == bytes([0xFF] * 8 + [0xFF] * 7 + [0])
    assert info == {"n_transfers": 4, "bytes": 8 * 8, "out_bytes": 16}
    for i in range(4):
        off = struct.unpack_from("<Q", blob, 64 + 32 * i)[0]
        assert off % 64 == 0


def test_tiled_last_layer_rejected(tmp_path):
    demo = _demo(tmp_path)
    with pytest.raises(ValueError):
        streams.build_blob(demo, ["a", "b"])


def _c_bytes(text, name):
    body = re.search(name + r"\[\d+\] = \{(.*?)\};", text, re.S).group(1)
    return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-f]{2})", body))


@pytest.mark.skipif(not BOARD_STREAMS.exists(), reason="board streams not on this machine")
def test_same_bytes_as_board_headers(tmp_path):
    import shutil
    layers = ["conv2d", "conv2d_1", "conv2d_2", "dense"]
    demo = tmp_path / "demo"
    shutil.copytree(BOARD_STREAMS / "demo", demo)
    shutil.copy(demo / "layer_dense" / "dma_stream_ref.txt", demo.parent / "board_ref.txt")
    blob, _ = streams.build_blob(demo, layers)
    transfers, outs, ref, mask = streams.read_blob(blob)
    assert mask == b"\xff" * len(ref)
    assert b"".join(transfers) == _c_bytes((BOARD_STREAMS / "dma_stream.h").read_text(), "dma_input_stream")
    assert ref == _c_bytes((BOARD_STREAMS / "dma_stream_out.h").read_text(), "dma_output_reference")
    assert outs[-1] == len(ref)
