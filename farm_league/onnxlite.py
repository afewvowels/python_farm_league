"""Minimal ONNX protobuf reader: graph nodes, initializers, inputs/outputs, with numpy only (no onnx package).
load(path) -> (nodes, initializers {name: array}, input names, output names). From the website repo
(nextjs_keithbsmithcom/games-src/chameleon/onnxlite.py) via python_soccer_league."""
import struct, numpy as np

def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7f) << s; s += 7
        if c < 0x80: return r, i

def fields(b):
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, t = key >> 3, key & 7
        if t == 0: v, i = _varint(b, i)
        elif t == 1: v = b[i:i+8]; i += 8
        elif t == 5: v = b[i:i+4]; i += 4
        elif t == 2:
            n, i = _varint(b, i); v = b[i:i+n]; i += n
        else: raise ValueError(t)
        yield f, t, v

DT = {1: np.float32, 6: np.int32, 7: np.int64, 11: np.float64}

def tensor(b):
    dims, dt, name, raw, fl, il = [], 1, "", None, [], []
    for f, t, v in fields(b):
        if f == 1:
            if t == 2:
                j = 0
                while j < len(v): x, j = _varint(v, j); dims.append(x)
            else: dims.append(v)
        elif f == 2: dt = v
        elif f == 8: name = v.decode()
        elif f == 9: raw = v
        elif f == 4: fl.append(v) if t != 2 else fl.extend(struct.unpack(f"<{len(v)//4}f", v))
        elif f == 7:
            if t == 2:
                j = 0
                while j < len(v): x, j = _varint(v, j); il.append(x)
            else: il.append(v)
    if raw is not None: a = np.frombuffer(raw, dtype=DT[dt])
    elif fl: a = np.array([x if isinstance(x, float) else struct.unpack("<f", x)[0] for x in fl], np.float32)
    else: a = np.array(il, np.int64)
    return name, a.reshape(dims) if dims else a

def attr(b):
    out = {}
    for f, t, v in fields(b):
        if f == 1: out["name"] = v.decode()
        elif f == 2: out["f"] = struct.unpack("<f", v)[0]
        elif f == 3: out["i"] = v
        elif f == 4: out["s"] = v
        elif f == 5: out["t"] = tensor(v)
        elif f == 8: out.setdefault("ints", []).append(v)
    return out

def node(b):
    n = {"in": [], "out": [], "attrs": {}}
    for f, t, v in fields(b):
        if f == 1: n["in"].append(v.decode())
        elif f == 2: n["out"].append(v.decode())
        elif f == 3: n["name"] = v.decode()
        elif f == 4: n["op"] = v.decode()
        elif f == 5:
            a = attr(v); n["attrs"][a.get("name")] = a
    return n

def vinfo(b):
    for f, t, v in fields(b):
        if f == 1: return v.decode()

def load(path):
    b = open(path, "rb").read()
    g = next(v for f, t, v in fields(b) if f == 7)
    nodes, inits, ins, outs = [], {}, [], []
    for f, t, v in fields(g):
        if f == 1: nodes.append(node(v))
        elif f == 5:
            k, a = tensor(v); inits[k] = a
        elif f == 11: ins.append(vinfo(v))
        elif f == 12: outs.append(vinfo(v))
    return nodes, inits, ins, outs
