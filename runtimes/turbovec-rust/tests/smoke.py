#!/usr/bin/env python3
"""dlopen smoke test: assemble a pack_dir, drive it through the C ABI only.

Run after `cargo build --release`:
    python3 tests/smoke.py
The host side here knows nothing about turbovec: it reads the descriptor from
the library and moves bytes.
"""
import ctypes as C
import json
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CRATE = Path(__file__).resolve().parent.parent
LIB = CRATE / "target/release/libturbovec_cartridge.so"
BUILD_INDEX = CRATE / "target/release/build_index"

CTG_OK, CTG_E_INVALID_ARG, CTG_E_UNSUPPORTED = 0, -1, -2
CTG_E_PREFLIGHT, CTG_E_LOAD, CTG_E_CANCELLED, CTG_E_STATE = -3, -4, -6, -7


class Report(C.Structure):
    _fields_ = [("size", C.c_size_t), ("ok", C.c_int32), ("detail", C.c_char_p)]


class Buffer(C.Structure):
    _fields_ = [("size", C.c_size_t), ("data", C.c_void_p), ("len", C.c_size_t)]


def load():
    lib = C.CDLL(str(LIB))
    lib.ctg_abi_version.restype = C.c_uint32
    lib.ctg_descriptor_json.restype = C.c_char_p
    lib.ctg_last_error.restype = C.c_char_p
    lib.ctg_last_error.argtypes = [C.c_void_p]
    lib.ctg_preflight.argtypes = [C.c_char_p, C.POINTER(Report)]
    lib.ctg_open.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_void_p)]
    lib.ctg_close.argtypes = [C.c_void_p]
    lib.ctg_session_begin.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]
    lib.ctg_session_end.argtypes = [C.c_void_p]
    lib.ctg_infer.argtypes = [C.c_void_p, C.POINTER(Buffer), C.POINTER(C.c_void_p)]
    lib.ctg_result_get_kind.argtypes = [C.c_void_p]
    lib.ctg_result_get_payload.argtypes = [C.c_void_p, C.POINTER(Buffer)]
    lib.ctg_result_release.argtypes = [C.c_void_p]
    lib.ctg_result_release.restype = None
    lib.ctg_cancel.argtypes = [C.c_void_p]
    lib.ctg_push.argtypes = [C.c_void_p, C.c_void_p]
    return lib


def infer(lib, session, queries):
    """Returns (status, ids[nq,k], scores[nq,k])."""
    raw = queries.astype("<f4").tobytes()
    buf = Buffer(C.sizeof(Buffer), C.cast(C.c_char_p(raw), C.c_void_p), len(raw))
    res = C.c_void_p()
    status = lib.ctg_infer(session, C.byref(buf), C.byref(res))
    if status != CTG_OK:
        return status, None, None
    assert lib.ctg_result_get_kind(res) == 2, "batch result must be FINAL"
    view = Buffer(C.sizeof(Buffer), None, 0)
    assert lib.ctg_result_get_payload(res, C.byref(view)) == CTG_OK
    payload = C.string_at(view.data, view.len)
    lib.ctg_result_release(res)
    rec = np.frombuffer(payload, dtype=np.dtype([("id", "<u8"), ("score", "<f4")]))
    rec = rec.reshape(len(queries), -1)
    return status, rec["id"], rec["score"]


def main():
    lib = load()
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))
        print(("ok   " if cond else "FAIL ") + name)

    check("abi version is 0.1", lib.ctg_abi_version() == 1)
    descriptor_bytes = lib.ctg_descriptor_json()
    desc = json.loads(descriptor_bytes)
    dim = desc["attributes"]["embedding_dimensions"]
    k = desc["attributes"]["top_k"]
    bits = desc["attributes"]["bit_width"]

    rng = np.random.default_rng(7)
    n = 5000
    corpus = rng.standard_normal((n, dim)).astype("<f4")

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pack = tmp / "pack"
        (pack / "artifacts/other").mkdir(parents=True)
        (pack / "artifacts/runtime").mkdir(parents=True)

        report = Report(C.sizeof(Report), -1, None)
        status = lib.ctg_preflight(str(pack).encode(), C.byref(report))
        check("preflight fails on an empty pack", status == CTG_E_PREFLIGHT and report.ok == 0 and report.detail)

        # materialize: descriptor, runtime, index built by the quantize step
        (pack / "descriptor.json").write_bytes(descriptor_bytes)
        shutil.copy(LIB, pack / "artifacts/runtime" / LIB.name)
        (tmp / "corpus.f32").write_bytes(corpus.tobytes())
        subprocess.run(
            [str(BUILD_INDEX), str(tmp / "corpus.f32"), str(dim), str(bits),
             str(pack / desc["attributes"]["index_artifact"])],
            check=True,
        )

        report = Report(C.sizeof(Report), -1, None)
        check("preflight passes on the full pack",
              lib.ctg_preflight(str(pack).encode(), C.byref(report)) == CTG_OK and report.ok == 1)

        cart = C.c_void_p()
        check("open of a missing pack is a load error",
              lib.ctg_open(str(tmp / "nope").encode(), None, C.byref(cart)) == CTG_E_LOAD
              and lib.ctg_last_error(None))
        check("open succeeds", lib.ctg_open(str(pack).encode(), None, C.byref(cart)) == CTG_OK)

        session = C.c_void_p()
        check("session begins", lib.ctg_session_begin(cart, None, C.byref(session)) == CTG_OK)
        check("close refuses while a session is open", lib.ctg_close(cart) == CTG_E_STATE)
        check("streaming call is unsupported", lib.ctg_push(session, None) == CTG_E_UNSUPPORTED)

        # 1. noisy copies of stored vectors must come back as their own id
        nq = 200
        src = rng.choice(n, nq, replace=False)
        queries = corpus[src] + 0.05 * rng.standard_normal((nq, dim)).astype("<f4")
        status, ids, scores = infer(lib, session, queries)
        check("infer returns nq x top_k records", status == CTG_OK and ids.shape == (nq, k))
        top1 = float((ids[:, 0] == src).mean())
        check(f"top-1 is the source vector ({top1:.3f} >= 0.99)", top1 >= 0.99)
        check("scores are sorted descending", bool((np.diff(scores, axis=1) <= 0).all()))

        # 2. agreement with exact float search on unrelated queries
        free = rng.standard_normal((nq, dim)).astype("<f4")
        _, ids2, _ = infer(lib, session, free)
        unit = corpus / np.linalg.norm(corpus, axis=1, keepdims=True)
        exact = np.argsort(-(free @ unit.T), axis=1)[:, :k]
        recall = np.mean([len(set(a) & set(b)) / k for a, b in zip(ids2.tolist(), exact.tolist())])
        check(f"recall@{k} vs exact cosine search ({recall:.3f} >= 0.5)", recall >= 0.5)

        # 3. contract edges
        bad = Buffer(C.sizeof(Buffer), C.cast(C.c_char_p(b"\0" * 7), C.c_void_p), 7)
        res = C.c_void_p()
        check("ragged input is rejected with a per-session message",
              lib.ctg_infer(session, C.byref(bad), C.byref(res)) == CTG_E_INVALID_ARG
              and b"multiple" in lib.ctg_last_error(session))
        check("cancel is accepted", lib.ctg_cancel(session) == CTG_OK)
        status, _, _ = infer(lib, session, queries[:1])
        check("a cancelled session only reports cancelled", status == CTG_E_CANCELLED)
        check("session ends", lib.ctg_session_end(session) == CTG_OK)
        check("close succeeds", lib.ctg_close(cart) == CTG_OK)

        size = sum(f.stat().st_size for f in pack.rglob("*") if f.is_file())
        index_size = (pack / desc["attributes"]["index_artifact"]).stat().st_size
        print(f"\npack: {size/1e6:.2f} MB total, index {index_size/1e6:.2f} MB "
              f"for {n} x {dim} ({n*dim*4/1e6:.2f} MB as float32), runtime {LIB.stat().st_size/1e6:.2f} MB")

    failed = [name for name, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
