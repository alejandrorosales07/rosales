"""Read-only PyTorch execution of the pinned ForkNet+ WLNet HDF5 graphs.

No Wolfram expressions, pickle, or downloaded source code are executed. Only
supported graph operations and typed arrays are accepted. Numerical equivalence
with an original Wolfram runtime has not been established by this adapter.
"""

from dataclasses import dataclass
from pathlib import Path
import base64, hashlib, struct, zlib
import numpy as np


@dataclass(frozen=True)
class Sym:
    name: str


@dataclass(frozen=True)
class Expr:
    head: str
    args: tuple


class Reader:
    def __init__(self, b):
        if not isinstance(b, bytes) or b[:4] != b"!boR" or len(b) > 4000000:
            raise ValueError("Unsupported graph metadata")
        self.b = b
        self.p = 4
        self.nodes = 0

    def take(self, n):
        if n < 0 or self.p + n > len(self.b):
            raise ValueError("Truncated graph metadata")
        b = self.b[self.p : self.p + n]
        self.p += n
        return b

    def integer(self, signed=False):
        return struct.unpack("<i" if signed else "<I", self.take(4))[0]

    def read(self, depth=0):
        self.nodes += 1
        if depth > 80 or self.nodes > 200000:
            raise ValueError("Excessive metadata complexity")
        t = self.take(1)
        if t in [b"s", b"S"]:
            n = self.integer()
            if n > 1000000:
                raise ValueError("Excessive metadata string")
            s = self.take(n).decode("utf-8")
            return Sym(s) if t == b"s" else s
        if t == b"i":
            return self.integer(True)
        if t == b"r":
            v = struct.unpack("<d", self.take(8))[0]
            if not np.isfinite(v):
                raise ValueError("Nonfinite metadata")
            return v
        if t != b"f":
            raise ValueError("Unsupported metadata token")
        n = self.integer()
        if n > 20000:
            raise ValueError("Excessive metadata arity")
        h = self.read(depth + 1)
        if not isinstance(h, Sym):
            raise ValueError("Invalid metadata head")
        args = tuple(self.read(depth + 1) for _ in range(n))
        if h.name == "List":
            return list(args)
        if h.name == "Association":
            out = {}
            for a in args:
                if not isinstance(a, Expr) or a.head != "Rule" or len(a.args) != 2:
                    raise ValueError("Invalid association")
                k, v = a.args
                if type(k) not in [int, str] or k in out:
                    raise ValueError("Invalid association key")
                out[k] = v
            return out
        return Expr(h.name, args)

    def complete(self):
        a = self.read()
        if self.p != len(self.b):
            raise ValueError("Trailing metadata")
        return a


def decode_metadata(value):
    if not isinstance(value, bytes) or value[:2] != b"1:" or len(value) > 4000000:
        raise ValueError("Invalid compressed metadata")
    raw = base64.b64decode(value[2:], validate=True)
    d = zlib.decompressobj()
    out = d.decompress(raw, 4000001)
    if len(out) > 4000000 or d.unconsumed_tail or not d.eof or d.unused_data:
        raise ValueError("Invalid compressed metadata stream")
    return Reader(out).complete()


def read_checkpoint(path, sha256):
    import h5py

    with Path(path).open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    if h != sha256:
        raise ValueError("ForkNet+ model hash mismatch: " + Path(path).name)
    with h5py.File(path, "r") as f:
        if (
            set(f) != set(["Arrays", "Metadata", "Network", "Unstable", "Version"])
            or f["Version"][()] != b"13.0.3"
            or int(f["Unstable"][()])
        ):
            raise ValueError("Unexpected WLNet container")
        graph = decode_metadata(f["Network"][()])
        arrays = {int(k): f["Arrays"][k][()] for k in f["Arrays"]}
    if set(arrays) != set(range(1, 465)) or any(
        a.dtype != np.float32 or a.size > 2000000 or not np.isfinite(a).all()
        for a in arrays.values()
    ):
        raise ValueError("Invalid model arrays")
    return graph, arrays


def make_model(graph, arrays):
    import torch
    from torch import nn
    from torch.nn import functional as F

    used = []
    counts = {}

    def shape(x, s):
        if (
            not isinstance(s, Expr)
            or s.head != "TensorT"
            or tuple(x.shape[1:]) != tuple(s.args[0])
        ):
            raise ValueError("Tensor shape differs from serialized model")

    class Leaf(nn.Module):
        def __init__(self, s):
            super().__init__()
            self.s = s
            self.typ = s["Type"]
            self.p = s.get("Parameters", {})
            self.a = nn.ParameterDict()
            p = self.p
            t = self.typ
            if t not in [
                "Convolution",
                "Deconvolution",
                "BatchNormalization",
                "Pooling",
                "Elementwise",
                "Catenate",
            ]:
                raise ValueError("Unsupported operation " + str(t))
            counts[t] = counts.get(t, 0) + 1
            for k, r in s.get("Arrays", {}).items():
                if (
                    not isinstance(r, Expr)
                    or r.head != "ExportedArray"
                    or len(r.args) != 1
                    or r.args[0] not in arrays
                ):
                    raise ValueError("Invalid parameter reference")
                used.append(r.args[0])
                self.a[k] = nn.Parameter(
                    torch.from_numpy(arrays[r.args[0]].copy()), requires_grad=False
                )
            if t in ["Convolution", "Deconvolution", "Pooling"]:
                if (
                    p["Dimensionality"] != 2
                    or p["Interleaving"] != Sym("False")
                    or any(
                        len(v) != 2 or v[0] != v[1] or v[0] < 0
                        for v in p["PaddingSize"]
                    )
                ):
                    raise ValueError("Unsupported spatial convention")
            if t in ["Convolution", "Deconvolution"]:
                cin, cout = p["$InputChannels"], p["OutputChannels"]
                k = tuple(p["KernelSize"])
                want = (cout, cin, *k) if t == "Convolution" else (cin, cout, *k)
                if (
                    p["ChannelGroups"] != 1
                    or p["Dilation"] != [1, 1]
                    or tuple(self.a["Weights"].shape) != want
                    or tuple(self.a["Biases"].shape) != (cout,)
                ):
                    raise ValueError("Convolution parameter mismatch")
            if t == "BatchNormalization":
                if (
                    set(self.a)
                    != set(["Scaling", "Biases", "MovingMean", "MovingVariance"])
                    or p["Epsilon"] != 0.001
                    or any(tuple(a.shape) != (p["$Channels"],) for a in self.a.values())
                    or torch.any(self.a["MovingVariance"] < 0)
                ):
                    raise ValueError("Normalization parameter mismatch")
            if t == "Pooling" and p["Function"] != Sym("Max"):
                raise ValueError("Unsupported pooling")
            if t == "Elementwise":
                f = p["Function"]
                if (
                    not isinstance(f, Expr)
                    or f.head != "ValidatedParameter"
                    or len(f.args) != 1
                    or f.args[0] not in [Sym("Ramp"), Sym("LogisticSigmoid")]
                ):
                    raise ValueError("Unsupported elementwise operation")
            if t == "Catenate" and p["Level"] != 1:
                raise ValueError("Unsupported catenate axis")

        def forward(self, inputs):
            if set(inputs) != set(self.s["Inputs"]):
                raise ValueError("Wrong input ports")
            for k, v in inputs.items():
                shape(v, self.s["Inputs"][k])
            x = next(iter(inputs.values()))
            p = self.p
            a = self.a
            t = self.typ
            if t == "Convolution":
                y = F.conv2d(
                    x,
                    a["Weights"],
                    a["Biases"],
                    stride=p["Stride"],
                    padding=[v[0] for v in p["PaddingSize"]],
                )
            elif t == "Deconvolution":
                y = F.conv_transpose2d(
                    x,
                    a["Weights"],
                    a["Biases"],
                    stride=p["Stride"],
                    padding=[v[0] for v in p["PaddingSize"]],
                )
            elif t == "BatchNormalization":
                y = F.batch_norm(
                    x,
                    a["MovingMean"],
                    a["MovingVariance"],
                    a["Scaling"],
                    a["Biases"],
                    training=False,
                    eps=p["Epsilon"],
                )
            elif t == "Pooling":
                y = F.max_pool2d(
                    x,
                    p["KernelSize"],
                    stride=p["Stride"],
                    padding=[v[0] for v in p["PaddingSize"]],
                )
            elif t == "Elementwise":
                y = (
                    F.relu(x)
                    if p["Function"].args[0] == Sym("Ramp")
                    else torch.sigmoid(x)
                )
            else:
                y = torch.cat([inputs[k] for k in self.s["Inputs"]], dim=1)
            shape(y, self.s["Outputs"]["Output"])
            return {"Output": y}

    class Graph(nn.Module):
        def __init__(self, s):
            super().__init__()
            self.s = s
            if s["Type"] not in ["Graph", "Chain"]:
                raise ValueError("Unsupported graph container")
            self.blocks = nn.ModuleDict(
                {str(k): compile(v) for k, v in s["Nodes"].items()}
            )
            self.links = {}
            for e in s["Edges"]:
                if (
                    not isinstance(e, Expr)
                    or e.head != "Rule"
                    or len(e.args) != 2
                    or not all(
                        isinstance(v, Expr) and v.head == "NetPath" for v in e.args
                    )
                ):
                    raise ValueError("Invalid graph edge")
                dst, src = (v.args for v in e.args)
                if dst in self.links:
                    raise ValueError("Repeated graph destination")
                self.links[dst] = src
            pending = list(s["Nodes"])
            available = {("Inputs", k) for k in s["Inputs"]}
            order = []
            while pending:
                progress = False
                for k in pending[:]:
                    n = s["Nodes"][k]
                    refs = [self.links[("Nodes", k, "Inputs", p)] for p in n["Inputs"]]
                    if all(r in available for r in refs):
                        order.append(k)
                        available.update(
                            ("Nodes", k, "Outputs", p) for p in n["Outputs"]
                        )
                        pending.remove(k)
                        progress = True
                if not progress:
                    raise ValueError("Cyclic or disconnected graph")
            if any(
                self.links.get(("Outputs", p)) not in available for p in s["Outputs"]
            ):
                raise ValueError("Unconnected model output")
            self.order = order
            self.references = {}
            for src in self.links.values():
                self.references[src] = self.references.get(src, 0) + 1

        def forward(self, inputs):
            values = {("Inputs", k): v for k, v in inputs.items()}
            remaining = self.references.copy()
            for k in self.order:
                sources = {
                    p: self.links[("Nodes", k, "Inputs", p)]
                    for p in self.s["Nodes"][k]["Inputs"]
                }
                outputs = self.blocks[str(k)](
                    {p: values[r] for p, r in sources.items()}
                )
                for r in sources.values():
                    remaining[r] -= 1
                    if not remaining[r]:
                        del values[r]
                for p, v in outputs.items():
                    values[("Nodes", k, "Outputs", p)] = v
            return {p: values[self.links[("Outputs", p)]] for p in self.s["Outputs"]}

    def compile(s):
        return Graph(s) if "Nodes" in s else Leaf(s)

    model = compile(graph).eval()
    if sorted(used) != sorted(arrays):
        raise ValueError("Parameter arrays repeated, unused or missing")
    model.audit = dict(
        parameter_arrays=len(used),
        parameters=sum(p.numel() for p in model.parameters()),
        operations=counts,
        original_Wolfram_runtime_equivalence_verified=False,
    )
    return model
