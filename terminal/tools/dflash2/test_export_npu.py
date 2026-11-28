"""Pack decoding and atomic publication tests that run without an NPU or weights."""
import struct

import numpy as np
import pytest

import export_npu


def sample_pack(tmp_path):
    geometry = dict(hidden=2560, heads=32, kv_heads=8, head_dim=128, layers=5, inter=7680,
                    block=8, window=2048, conv_group=16, conv_kernel=2, taps="5,15,25,35,45")
    fields = [f"cfg {k} {v}" for k, v in geometry.items()]
    fields.append("t sample q4_0 1 32 0 18")
    index = ("\n".join(fields) + "\n").encode("ascii")
    path = tmp_path / "sample.pack"
    quant = np.arange(16, dtype="u1") | ((15 - np.arange(16, dtype="u1")) << 4)
    path.write_bytes(struct.pack("<4sII", b"DF2P", 1, len(index)) + index + struct.pack("<e", -0.5) + quant.tobytes())
    return path


def test_ir_signed_nibbles_recover_df2p_weights(tmp_path):
    pack = export_npu.Pack(sample_pack(tmp_path))
    shape, packed, scales = pack.q4_blocks("sample")
    assert shape == (1, 1, 32)
    signed = np.stack([packed & 15, packed >> 4], axis=-1).reshape(shape).astype(np.int8)
    signed[signed >= 8] -= 16
    actual = (signed * scales).reshape(1, 32)
    np.testing.assert_array_equal(actual, pack.weight("sample"))
    np.testing.assert_array_equal(actual[0], -0.5 * np.r_[np.arange(-8, 8), np.arange(7, -9, -1)])


def test_failed_export_leaves_no_partial_model(tmp_path, monkeypatch):
    def fail(pack, path, stage, precision, layout, capacity):
        (stage / "context.bin").write_bytes(b"incomplete")
        raise ValueError("bad weights")
    monkeypatch.setattr(export_npu, "write_graphs", fail)
    pack = sample_pack(tmp_path)
    target = tmp_path / "graphs"
    with pytest.raises(ValueError, match="bad weights"):
        export_npu.export(pack, target)
    assert list(tmp_path.iterdir()) == [pack]
    target.mkdir()
    (target / "manifest.json").write_text("existing")
    with pytest.raises(FileExistsError):
        export_npu.export(pack, target)
    assert (target / "manifest.json").read_text() == "existing"


def test_q2_groups_and_packed_order(tmp_path):
    groups = np.tile(np.array([-3, -1, 1, 3], "f4"), 8).reshape(1, 32)
    codes, scales = export_npu.fit_q2_groups(np.vstack([groups, groups * 0, groups * 8]))
    np.testing.assert_array_equal((2 * codes.astype("f4") - 3) * scales, np.vstack([groups, groups * 0, groups * 8]))
    pack = export_npu.Pack(sample_pack(tmp_path))
    shape, data, scales = pack.q2_blocks("sample")
    assert shape == (1, 32) and data.nbytes == 8 and scales.nbytes == 2
    decoded = (data[..., None] >> np.array([0, 2, 4, 6], "u1")) & 3
    expected, original_scale = export_npu.fit_q2_groups(pack.weight("sample").astype("f4"))
    np.testing.assert_array_equal(decoded.reshape(shape), expected)
    np.testing.assert_array_equal(scales.reshape(1, 1), original_scale.astype("f2"))


@pytest.mark.parametrize(("layout", "capacity"), [("fused", 7), ("fused", 2065), ("split", 512)])
def test_reject_invalid_capacity(tmp_path, layout, capacity):
    with pytest.raises(ValueError, match="capacity"):
        export_npu.export(sample_pack(tmp_path), tmp_path / "graphs", layout=layout, capacity=capacity)
