"""Export a Flash-Next DF2P pack to fixed-shape IR for the Intel NPU driver.

Requires NumPy. The selector and target head stay in Strata.
"""
import argparse
import hashlib
import json
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class Pack:
    def __init__(self, path):
        self.path = path
        self.tensors = {}
        self.cfg = {}
        with path.open("rb") as f:
            magic, version, size = struct.unpack("<4sII", f.read(12))
            if magic != b"DF2P" or version != 1 or size > 1024 * 1024:
                raise ValueError("expected a DF2P v1 pack")
            self.base = f.tell() + size
            for line in f.read(size).decode("ascii").splitlines():
                fields = line.split()
                if fields[:1] == ["cfg"]:
                    self.cfg[fields[1]] = fields[2]
                if fields[:1] == ["t"]:
                    name, dtype = fields[1:3]
                    self.tensors[name] = (dtype, *map(int, fields[3:]))
        expected = dict(hidden="2560", heads="32", kv_heads="8", head_dim="128",
                        layers="5", inter="7680", block="8", window="2048",
                        conv_group="16", conv_kernel="2", taps="5,15,25,35,45")
        if any(self.cfg.get(k) != v for k, v in expected.items()):
            raise ValueError("unsupported DFlash2 geometry")

    def weight(self, name):
        dtype, rows, cols, offset, size = self.tensors[name]
        raw = np.memmap(self.path, mode="r", dtype="u1", offset=self.base + offset, shape=(size,))
        if dtype == "f32":
            return raw.view("<f4").reshape(rows, cols).astype("<f2")
        width = {"q4_0": 18, "q8_0": 34}[dtype]
        blocks = raw.reshape(-1, width)
        scale = blocks[:, :2].copy().view("<f2")
        q = blocks[:, 2:]
        if dtype == "q4_0":
            q = np.concatenate((q & 15, q >> 4), axis=1).astype("i1") - 8
        else:
            q = q.view("i1")
        return (q * scale).reshape(rows, cols)


@dataclass
class Value:
    layer: int
    port: int
    shape: tuple
    dtype: str


class IR:
    def __init__(self, path, weights):
        self.path = path
        self.weights = weights
        self.net = ET.Element("net", name=path.name, version="11")
        self.layers = ET.SubElement(self.net, "layers")
        self.edges = ET.SubElement(self.net, "edges")

    def port(self, parent, index, shape, dtype):
        port = ET.SubElement(parent, "port", id=str(index),
                             precision={"f16": "FP16", "f32": "FP32", "i64": "I64"}[dtype])
        for dim in shape:
            ET.SubElement(port, "dim").text = str(dim)
        return port

    def op(self, kind, args, shape, attrs=None, dtype="f16", name=None, version="opset1"):
        idx = len(self.layers)
        layer = ET.SubElement(self.layers, "layer", id=str(idx), type=kind, version=version,
                              name=name or f"{kind}_{idx}")
        if attrs:
            ET.SubElement(layer, "data", {k: str(v) for k, v in attrs.items()})
        if args:
            ports = ET.SubElement(layer, "input")
            for i, v in enumerate(args):
                self.port(ports, i, v.shape, v.dtype)
                ET.SubElement(self.edges, "edge", {"from-layer": str(v.layer), "from-port": str(v.port),
                                                   "to-layer": str(idx), "to-port": str(i)})
        if kind != "Result":
            port = self.port(ET.SubElement(layer, "output"), len(args), shape, dtype)
            if name:
                port.set("names", name)
        return Value(idx, len(args), tuple(shape), dtype)

    def param(self, name, shape, dtype="f16"):
        return self.op("Parameter", [], shape, {"shape": ",".join(map(str, shape)), "element_type": dtype},
                       dtype=dtype, name=name)

    def const(self, values, dtype="f16"):
        data = np.asarray(values, dtype={"i64": "<i8", "f16": "<f2", "f32": "<f4"}[dtype])
        offset = self.weights.tell()
        self.weights.write(data.tobytes())
        return self.op("Const", [], data.shape, {"element_type": dtype, "shape": ",".join(map(str, data.shape)),
                       "offset": offset, "size": data.nbytes}, dtype=dtype)

    def view(self, x, *shape):
        if np.prod(x.shape) != np.prod(shape):
            raise ValueError((x.shape, shape))
        return self.op("Reshape", [x, self.const(shape, "i64")], shape, {"special_zero": "false"}, dtype=x.dtype)

    def transpose(self, x, order):
        return self.op("Transpose", [x, self.const(order, "i64")], [x.shape[i] for i in order], dtype=x.dtype)

    def gather(self, x, indices, axis):
        shape = list(x.shape)
        shape[axis] = len(indices)
        return self.op("Gather", [x, self.const(indices, "i64"), self.const(axis, "i64")], shape, dtype=x.dtype)

    def concat(self, a, b, axis):
        shape = list(a.shape)
        shape[axis] += b.shape[axis]
        return self.op("Concat", [a, b], shape, {"axis": axis}, dtype=a.dtype)

    def binary(self, kind, a, b):
        return self.op(kind, [a, b], np.broadcast_shapes(a.shape, b.shape), dtype=a.dtype)

    def mm(self, a, b, transpose=False):
        if a.shape[-1] != b.shape[-1 if transpose else -2]:
            raise ValueError((a.shape, b.shape))
        batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        shape = (*batch, a.shape[-2], b.shape[-2 if transpose else -1])
        return self.op("MatMul", [a, b], shape, {"transpose_a": "false", "transpose_b": str(transpose).lower()})

    def cast(self, x, dtype, name=None):
        return self.op("Convert", [x], x.shape, {"destination_type": dtype}, dtype=dtype, name=name)

    def result(self, x, name):
        self.op("Result", [x], x.shape, dtype=x.dtype, name=name)
        ET.ElementTree(self.net).write(self.path.with_suffix(".xml"), encoding="utf-8", xml_declaration=True)


class Backbone:
    def __init__(self, ir, pack):
        self.g = ir
        self.pack = pack
        self.cos = ir.param("cosine", (8, 1, 128))
        self.sin = ir.param("sine", (8, 1, 128))

    def linear(self, x, name, divisor=1):
        w = self.pack.weight(name + ".weight")
        if divisor != 1:
            w = w / np.float16(divisor)
        return self.g.mm(x, self.g.const(w), transpose=True)

    def norm(self, x, name, scale=1):
        g = self.g
        # The driver can lower FP32 arithmetic to FP16. Scale by the row maximum
        # before squaring, keeping the RMS denominator and its epsilon equivalent.
        axes = g.const([-1], "i64")
        shape = (*x.shape[:-1], 1)
        attrs = {"keep_dims": "true"}
        peak = g.op("ReduceMax", [g.op("Abs", [x], x.shape), axes], shape, attrs)
        floor = g.const(float(self.pack.cfg["eps"]) ** 0.5 / scale)
        peak = g.binary("Maximum", peak, floor)
        unit = g.binary("Divide", x, peak)
        eps = g.binary("Divide", floor, peak)
        mean = g.op("ReduceMean", [g.binary("Multiply", unit, unit), axes], shape, attrs)
        var = g.binary("Add", mean, g.binary("Multiply", eps, eps))
        rms = g.binary("Divide", unit, g.op("Sqrt", [var], shape))
        return g.binary("Multiply", rms, g.const(self.pack.weight(name + ".weight").reshape(-1)))

    def rope(self, x):
        g = self.g
        first = g.gather(x, np.arange(64), 2)
        last = g.gather(x, np.arange(64, 128), 2)
        rot = g.concat(g.op("Negative", [last], last.shape), first, 2)
        return g.binary("Add", g.binary("Multiply", x, self.cos), g.binary("Multiply", rot, self.sin))

    def context(self):
        g = self.g
        taps = g.param("taps", (8, 12800), "f32")
        h = self.norm(self.linear(g.cast(taps, "f16"), "fc"), "hidden_norm")
        planes = []
        for layer in range(5):
            p = f"layers.{layer}.self_attn."
            k = g.view(self.linear(h, p + "k_proj"), 8, 8, 128)
            planes += [g.view(self.rope(self.norm(k, p + "k_norm")), 1, 8, 1024),
                       g.view(self.linear(h, p + "v_proj"), 1, 8, 1024)]
        y = planes[0]
        for plane in planes[1:]:
            y = g.concat(y, plane, 0)
        g.result(y, "committed_kv")

    def convolution(self, x, dyn, base, phase):
        g = self.g
        prev = g.concat(g.const(np.zeros((1, 2560))), g.gather(x, np.arange(7), 0), 0)
        terms = []
        for offset, vals in enumerate((x, prev)):
            coeff = g.view(g.gather(dyn, [2 * phase + offset], 1), 8, 160, 1)
            coeff = g.binary("Add", coeff, g.const(base[2 * phase + offset].reshape(1, 160, 16)))
            terms.append(g.binary("Multiply", coeff, g.view(vals, 8, 160, 16)))
        return g.view(g.binary("Add", *terms), 8, 2560)

    def block(self, layer):
        g = self.g
        p = f"layers.{layer}."
        x = g.cast(g.param("hidden", (8, 2560), "f32"), "f16")
        # The trained dynamic convolutions can grow residuals above 1e6. Carry
        # the residual in units of 256, folding that exact factor into the two
        # residual branches. Only the first graph consumes unscaled embeddings.
        if layer == 0:
            x = g.binary("Multiply", x, g.const(1 / 256))
        mask = g.param("mask", (1, 1, 8, 2072))
        rings = [g.param(s, (2064, 8, 128)) for s in ("keys", "values")]
        def prepare(x, name):
            dyn = g.view(self.linear(x, p + name + ".kernel_projection"), 8, 4, 160)
            base = self.pack.weight(p + name + ".base_kernel")
            return self.convolution(x, dyn, base, 0), dyn, base
        a, dyn, base = prepare(self.norm(x, p + "input_layernorm", 256), "attention_conv")
        att = p + "self_attn."
        q = self.rope(self.norm(g.view(self.linear(a, att + "q_proj"), 8, 32, 128), att + "q_norm"))
        k = self.rope(self.norm(g.view(self.linear(a, att + "k_proj"), 8, 8, 128), att + "k_norm"))
        v = g.view(self.linear(a, att + "v_proj"), 8, 8, 128)
        q = g.transpose(g.view(q, 8, 8, 4, 128), (1, 2, 0, 3))
        def grouped(ring, block):
            rows = g.transpose(g.concat(ring, block, 0), (1, 0, 2))
            return g.view(rows, 8, 1, 2072, 128)
        scores = g.mm(q, grouped(rings[0], k), transpose=True)
        scores = g.binary("Add", g.binary("Multiply", scores, g.const(128 ** -0.5)), mask)
        probs = g.op("Softmax", [scores], scores.shape, {"axis": 3})
        ao = g.view(g.transpose(g.mm(probs, grouped(rings[1], v)), (2, 0, 1, 3)), 8, 4096)
        x = g.binary("Add", x, self.convolution(self.linear(ao, att + "o_proj", 256), dyn, base, 1))
        m, dyn, base = prepare(self.norm(x, p + "post_attention_layernorm", 256), "mlp_conv")
        gate = self.linear(m, p + "mlp.gate_proj")
        silu = g.binary("Multiply", gate, g.op("Sigmoid", [gate], gate.shape))
        m = self.linear(g.binary("Multiply", silu, self.linear(m, p + "mlp.up_proj", 16)), p + "mlp.down_proj", 16)
        x = g.binary("Add", x, self.convolution(m, dyn, base, 1))
        if layer == 4:
            x = self.norm(x, "norm", 256)
        g.result(g.cast(x, "f32", "next_hidden"), "output")


def export(pack_path, directory):
    pack = Pack(pack_path)
    directory.mkdir(parents=True, exist_ok=True)
    for index in range(-1, 5):
        path = directory / ("context" if index < 0 else f"layer{index}")
        with path.with_suffix(".bin").open("wb") as weights:
            graph = Backbone(IR(path, weights), pack)
            graph.context() if index < 0 else graph.block(index)
    with pack_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (directory / "manifest.json").write_text(json.dumps(dict(format=1, pack_sha256=digest,
        ring=2064, layers=5, block=8, rope_theta=float(pack.cfg["rope_theta"])), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    export(args.pack, args.directory)

