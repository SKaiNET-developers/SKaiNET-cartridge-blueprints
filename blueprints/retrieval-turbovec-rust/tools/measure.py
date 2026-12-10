#!/usr/bin/env python3
"""The `measure` step: drives a materialized pack through the Runtime ABI only.

    python3 tools/measure.py <pack_dir> <corpus.f32> [--label "<machine>"]
Loads the runtime the manifest lists, checks the pack opens, then reports
  - latency of one ctg_infer call with ONE query (p50 / p95 over 2000 calls after 200 warm-up calls),
  - recall@k of the returned ids against exact cosine search over the corpus (200 random queries).
Prints the `measurements` object for the materialization profile.
"""
import argparse
import ctypes as C
import datetime
import hashlib
import json
import time
from pathlib import Path

import numpy as np


class Report(C.Structure):
    _fields_ = [("size", C.c_size_t), ("ok", C.c_int32), ("detail", C.c_char_p)]


class Buffer(C.Structure):
    _fields_ = [("size", C.c_size_t), ("data", C.c_void_p), ("len", C.c_size_t)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--label", default="x86_64 Linux workstation")
    ap.add_argument("--dataset", help="what the corpus is, for quality.dataset (default: the sample corpus)")
    a = ap.parse_args()

    manifest = json.loads((a.pack_dir / "manifest.json").read_text())
    for art in manifest["artifacts"]:  # the pack is what the manifest says it is
        digest = "sha256:" + hashlib.sha256((a.pack_dir / art["path"]).read_bytes()).hexdigest()
        assert digest == art["digest"], f"{art['path']}: digest differs from the manifest"
    runtime = next(x["path"] for x in manifest["artifacts"] if x["role"] == "runtime")
    desc = json.loads((a.pack_dir / "descriptor.json").read_text())
    dim, k = desc["attributes"]["embedding_dimensions"], desc["attributes"]["top_k"]

    lib = C.CDLL(str(a.pack_dir / runtime))
    lib.ctg_descriptor_json.restype = C.c_char_p
    lib.ctg_last_error.restype = C.c_char_p
    lib.ctg_last_error.argtypes = [C.c_void_p]
    lib.ctg_preflight.argtypes = [C.c_char_p, C.POINTER(Report)]
    lib.ctg_open.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_void_p)]
    lib.ctg_session_begin.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]
    lib.ctg_infer.argtypes = [C.c_void_p, C.POINTER(Buffer), C.POINTER(C.c_void_p)]
    lib.ctg_result_get_payload.argtypes = [C.c_void_p, C.POINTER(Buffer)]
    lib.ctg_result_release.argtypes = [C.c_void_p]
    lib.ctg_result_release.restype = None
    lib.ctg_session_end.argtypes = [C.c_void_p]
    lib.ctg_close.argtypes = [C.c_void_p]

    assert lib.ctg_descriptor_json() == (a.pack_dir / "descriptor.json").read_bytes(), \
        "embedded descriptor differs from the pack's descriptor.json"
    pack = str(a.pack_dir).encode()
    report = Report(C.sizeof(Report), -1, None)
    assert lib.ctg_preflight(pack, C.byref(report)) == 0, report.detail
    cart, session = C.c_void_p(), C.c_void_p()
    assert lib.ctg_open(pack, None, C.byref(cart)) == 0, lib.ctg_last_error(None)
    assert lib.ctg_session_begin(cart, None, C.byref(session)) == 0

    def infer(queries):
        raw = queries.astype("<f4").tobytes()
        buf = Buffer(C.sizeof(Buffer), C.cast(C.c_char_p(raw), C.c_void_p), len(raw))
        res = C.c_void_p()
        t0 = time.perf_counter()
        status = lib.ctg_infer(session, C.byref(buf), C.byref(res))
        dt = time.perf_counter() - t0
        assert status == 0, lib.ctg_last_error(session)
        view = Buffer(C.sizeof(Buffer), None, 0)
        lib.ctg_result_get_payload(res, C.byref(view))
        rec = np.frombuffer(C.string_at(view.data, view.len), dtype=np.dtype([("id", "<u8"), ("score", "<f4")]))
        lib.ctg_result_release(res)
        return rec.reshape(len(queries), -1)["id"], dt

    corpus = np.fromfile(a.corpus, dtype="<f4").reshape(-1, dim)
    rng = np.random.default_rng(11)
    queries = rng.standard_normal((200, dim)).astype("<f4")

    ids, _ = infer(queries)
    unit = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
    exact = np.argsort(-(queries @ unit.T), axis=1)[:, :k]
    recall = float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ids.tolist(), exact.tolist())]))

    for i in range(200):
        infer(queries[i % 200: i % 200 + 1])
    lat = np.array([infer(queries[i % 200: i % 200 + 1])[1] for i in range(2000)]) * 1e3

    lib.ctg_session_end(session)
    lib.ctg_close(cart)

    today = datetime.date.today().isoformat()
    where = f"{a.label}, on-device run through ctypes, {today}"
    print(json.dumps({
        "performance": {
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 4),
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 4),
            "latency_scope": f"one ctg_infer call with one {dim}-d query against {len(corpus)} vectors, call to return",
            "measured_on": where,
            "methodology": "blueprints/retrieval-turbovec-rust/tools/measure.py",
        },
        "quality": {
            "metric": f"recall_at_{k}",
            "value": round(recall, 4),
            "dataset": (f"{a.dataset}, {len(corpus)} x {dim}, 200 synthetic Gaussian queries" if a.dataset else
                        f"synthetic Gaussian, {len(corpus)} x {dim}, 200 queries (tools/make_sample_corpus.py)"),
            "dataset_digest": "sha256:" + hashlib.sha256(a.corpus.read_bytes()).hexdigest(),
            "harness": "tools/measure.py: ids from ctg_infer vs exact cosine search",
            "measured_on": where,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
