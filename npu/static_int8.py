"""Does BGE-small survive fixed INT8 activation scales?

Simulates the integer arithmetic an NPU kernel would run and compares document
vectors and SciFact ranking with FP32 and with the dynamic INT8 export breadmill
uses. Queries always come from that export, as they would in production.
"""

import glob
import json
import math
import os
import pathlib
import random
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from tokenizers import Tokenizer

DEV = pathlib.Path(os.environ.get("NPU_DEV", pathlib.Path.home() / ".cache/breadsearch-npu-dev"))
BGE = next((pathlib.Path.home() / ".cache/breadsearch/bge-small-en-v1.5").iterdir())
PREFIX = "Represent this sentence for searching relevant passages: "
L, H, HEADS = 12, 384, 12
torch.set_num_threads(8)
torch.set_grad_enabled(False)

graph = onnx.load(DEV / "bge-fp32.onnx").graph
raw = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
W = {}
for n in graph.node:
    if n.op_type == "MatMul" and n.input[1] in raw:
        W[n.name.strip("/").replace("/MatMul", "").replace("encoder/layer.", "").replace("/", ".")] = torch.tensor(raw[n.input[1]])
P = {k: torch.tensor(v) for k, v in raw.items() if "bias" in k or "LayerNorm" in k or "embeddings" in k}
NAMES = ["attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "intermediate.dense", "output.dense"]


class Model:
    """mode: fp32 | in8 (INT8 operands, float results) | all8 (results requantized to INT8 as well)"""

    def __init__(self, mode, scales=None):
        self.mode, self.scales, self.seen = mode, scales, {}
        self.w = {}
        for k, w in W.items():
            if mode == "fp32":
                self.w[k] = w
            else:
                s = w.abs().amax(0).clamp(min=1e-9) / 127
                self.w[k] = (w / s).round().clamp(-127, 127) * s

    def q(self, name, x, unsigned=False):
        if self.mode == "fp32":
            if self.scales is None:
                self.seen.setdefault(name, []).append(x.abs().flatten()[:: max(1, x.numel() // 20000)].numpy().copy())
                self.seen.setdefault(name + "#max", []).append(float(x.abs().max()))
            return x
        s = self.scales[name] / (255 if unsigned else 127)
        return (x / s).round().clamp(0 if unsigned else -128, 255 if unsigned else 127) * s

    def out(self, name, x):
        return self.q(name, x) if self.mode != "in8" else x

    def ln(self, x, p):
        return torch.nn.functional.layer_norm(x, (H,), P[p + ".weight"], P[p + ".bias"], 1e-12)

    def __call__(self, ids):
        n = len(ids)
        x = P["embeddings.word_embeddings.weight"][ids] + P["embeddings.position_embeddings.weight"][:n] + P["embeddings.token_type_embeddings.weight"][0]
        x = self.ln(x, "embeddings.LayerNorm")
        for i in range(L):
            b = f"encoder.layer.{i}."
            lin = lambda name, v: v @ self.w[f"{i}.{name}"] + P[b + name + ".bias"]
            xi = self.q(f"{i}.x", x)
            q, k, v = (self.q(f"{i}.{c}", lin(m, xi)).view(n, HEADS, -1).transpose(0, 1) for c, m in zip("qkv", NAMES))
            a = self.q(f"{i}.prob", torch.softmax(q @ k.transpose(1, 2) / math.sqrt(H // HEADS), -1), True)
            c = self.q(f"{i}.ctx", (a @ v).transpose(0, 1).reshape(n, H))
            x = self.ln(self.out(f"{i}.attn_out", lin("attention.output.dense", c)) + x, b + "attention.output.LayerNorm")
            f = self.out(f"{i}.ffn_mid", lin("intermediate.dense", self.q(f"{i}.y", x)))
            f = self.q(f"{i}.gelu", torch.nn.functional.gelu(f))
            x = self.ln(self.out(f"{i}.ffn_out", lin("output.dense", f)) + x, b + "output.LayerNorm")
        e = x[0]
        return (e / e.norm()).numpy()


tok = Tokenizer.from_file(str(BGE / "tokenizer.json"))
ids_of = lambda s, cap=510: [101] + tok.encode(s, add_special_tokens=False).ids[:cap] + [102]


def ort_model(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 8
    s = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])

    def run(ids):
        a = np.array([ids], dtype=np.int64)
        e = s.run(None, {"input_ids": a, "attention_mask": np.ones_like(a), "token_type_ids": np.zeros_like(a)})[0][0, 0]
        return e / np.linalg.norm(e)

    return run


rng = random.Random(0)
sf = DEV / "scifact"
docs = {d["_id"]: d["title"] + " " + d["text"] for d in map(json.loads, open(sf / "corpus.jsonl"))}
qrel = {}
for line in open(sf / "qrels/test.tsv").read().splitlines()[1:]:
    q, d, s = line.split("\t")
    if int(s) > 0:
        qrel.setdefault(q, set()).add(d)
queries = {q["_id"]: q["text"] for q in map(json.loads, open(sf / "queries.jsonl")) if q["_id"] in qrel}
need = sorted(set().union(*qrel.values()))
rest = [d for d in sorted(docs) if d not in set(need)]
rng.shuffle(rest)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
pool = need + rest[: max(0, N - len(need))]
# calibration text shares nothing with the evaluation pool: other abstracts plus public Markdown and prose
calib = [ids_of(docs[d]) for d in rest[-60:]]
for f in sorted(glob.glob(str(pathlib.Path.home() / "Projects/Tools/FastFlowLM/**/*.md"), recursive=True))[:60]:
    t = tok.encode(open(f, errors="replace").read()[:20000], add_special_tokens=False).ids
    if len(t) > 100:
        calib.append([101] + t[:448] + [102])

dyn, ofp = ort_model(BGE / "onnx/model_int8.onnx"), ort_model(DEV / "bge-fp32.onnx")
fp = Model("fp32")
worst = min(float(fp(c) @ ofp(c)) for c in calib[:8])
print("own FP32 forward vs ONNX FP32, worst cosine:", round(worst, 6), "| calibration texts:", len(calib), flush=True)
fp = Model("fp32")
for c in calib:
    fp(c)


def scales(pct):
    return {k: (max(fp.seen[k + "#max"]) if pct == 100 else float(np.percentile(np.concatenate(v), pct))) for k, v in fp.seen.items() if not k.endswith("#max")}


off = Model("fp32", scales={})
sets = {"fp32": lambda i: off(i), "dynamic int8 (now)": dyn}
for pct in (100, 99.99, 99.9):
    sc = scales(pct)
    for k in sc:
        if k.endswith("prob"):
            sc[k] = 1.0
    sets[f"static in8  p{pct}"] = Model("in8", sc)
    sets[f"static all8 p{pct}"] = Model("all8", sc)
Q = np.stack([dyn(ids_of(PREFIX + t)) for t in queries.values()])
qk = list(queries)
E = {}
print(f"{len(pool)} docs, {len(qk)} queries (all queries encoded by the current CPU model)")
print(f"{'document encoder':24}{'cos vs fp32':>12}{'cos vs now':>12}{'worst':>8}{'nDCG@10':>9}{'R@10':>7}{'top10 kept':>11}")
ref = None
for name in ["fp32", "dynamic int8 (now)"] + [k for k in sets if k.startswith("static")]:
    E[name] = np.stack([sets[name](ids_of(docs[d])) for d in pool])
base = E["dynamic int8 (now)"]
top = lambda e: np.argsort(-(Q @ e.T), 1)[:, :10]
T0 = top(base)
for name, e in E.items():
    t = top(e)
    nd = rc = 0
    for i, q in enumerate(qk):
        rel = [pool[j] in qrel[q] for j in t[i]]
        nd += sum(r / math.log2(j + 2) for j, r in enumerate(rel)) / sum(1 / math.log2(j + 2) for j in range(min(10, len(qrel[q]))))
        rc += sum(rel) / len(qrel[q])
    cn = (e * base).sum(1)
    print(f"{name:24}{(e * E['fp32']).sum(1).mean():12.4f}{cn.mean():12.4f}{cn.min():8.3f}{nd / len(qk):9.4f}{rc / len(qk):7.3f}{np.mean([len(set(a) & set(b)) / 10 for a, b in zip(t, T0)]):11.3f}", flush=True)
