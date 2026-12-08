#!/usr/bin/env python3
"""One golden query set for every runtime that serves the turbovec index pack.

    python3 tools/golden.py write <pack_dir> <golden.json>    record the answers of a reference pack
    python3 tools/golden.py check <pack_dir> <golden.json>    hold any pack to them

The pack is driven through the Cartridge Runtime ABI only (ctypes), so the script does not know which language the
runtime is written in. `check` passes when
  - every artifact has the digest its manifest lists, and the index file is the one the golden set was recorded on,
  - the runtime embeds the pack's descriptor and walks the lifecycle with the expected status codes,
  - every query returns the golden ids in the golden order, with scores within 1e-5 * max(1, |score|),
  - one call with all queries and one call per query give the same bytes.
Queries are Gaussian, regenerated from the seed in the golden file; their digest is checked.
"""
import ctypes as C
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OK, INVALID_ARG, UNSUPPORTED, PREFLIGHT, LOAD, CANCELLED, STATE = 0, -1, -2, -3, -4, -6, -7
RECORD = np.dtype([("id", "<u8"), ("score", "<f4")])
SEED, QUERIES = 23, 64


class Report(C.Structure):
    _fields_ = [("size", C.c_size_t), ("ok", C.c_int32), ("detail", C.c_char_p)]


class Buffer(C.Structure):
    _fields_ = [("size", C.c_size_t), ("data", C.c_void_p), ("len", C.c_size_t)]


def sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


class Pack:
    def __init__(self, pack_dir):
        self.dir = Path(pack_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        self.descriptor = json.loads((self.dir / "descriptor.json").read_text())
        self.dim = self.descriptor["io"]["input"]["shape"][1]
        self.k = self.descriptor["attributes"]["top_k"]
        self.index_path = self.dir / self.descriptor["attributes"]["index_artifact"]
        runtime = next(a["path"] for a in self.manifest["artifacts"] if a["role"] == "runtime")
        lib = self.lib = C.CDLL(str(self.dir / runtime))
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
        lib.ctg_push.argtypes = [C.c_void_p, C.c_void_p]
        lib.ctg_cancel.argtypes = [C.c_void_p]
        lib.ctg_result_get_kind.argtypes = [C.c_void_p]
        lib.ctg_result_get_payload.argtypes = [C.c_void_p, C.POINTER(Buffer)]
        lib.ctg_result_release.argtypes = [C.c_void_p]
        lib.ctg_result_release.restype = None

    def infer_raw(self, session, raw):
        """-> (status, payload bytes or None)"""
        buf = Buffer(C.sizeof(Buffer), C.cast(C.c_char_p(raw), C.c_void_p), len(raw))
        res = C.c_void_p()
        status = self.lib.ctg_infer(session, C.byref(buf), C.byref(res))
        if status != OK:
            return status, None
        assert self.lib.ctg_result_get_kind(res) == 2, "a batch result must be FINAL"
        view = Buffer(C.sizeof(Buffer), None, 0)
        assert self.lib.ctg_result_get_payload(res, C.byref(view)) == OK
        payload = C.string_at(view.data, view.len)
        self.lib.ctg_result_release(res)
        return status, payload


def queries_for(dim):
    q = np.random.default_rng(SEED).standard_normal((QUERIES, dim)).astype("<f4")
    return q, sha256(q.tobytes())


def write(pack_dir, out):
    p = Pack(pack_dir)
    queries, digest = queries_for(p.dim)
    cart, session = C.c_void_p(), C.c_void_p()
    assert p.lib.ctg_open(str(p.dir).encode(), None, C.byref(cart)) == OK, p.lib.ctg_last_error(None)
    assert p.lib.ctg_session_begin(cart, None, C.byref(session)) == OK
    status, payload = p.infer_raw(session, queries.tobytes())
    assert status == OK, p.lib.ctg_last_error(session)
    p.lib.ctg_session_end(session)
    p.lib.ctg_close(cart)
    rec = np.frombuffer(payload, dtype=RECORD).reshape(QUERIES, p.k)
    golden = {
        "comment": "Golden query set for the turbovec index pack. Written by tools/golden.py write; do not edit.",
        "recorded_from": {"cartridge": p.manifest["id"], "version": p.manifest["version"]},
        "index_digest": sha256(p.index_path.read_bytes()),
        "dim": p.dim,
        "top_k": p.k,
        "queries": {"generator": "numpy default_rng(seed).standard_normal((count, dim)) as <f4",
                    "seed": SEED, "count": QUERIES, "digest": digest},
        "ids": rec["id"].tolist(),
        "score_bits": [[f"{b:08x}" for b in row] for row in rec["score"].view("<u4").tolist()],
    }
    Path(out).write_text(json.dumps(golden, indent=1) + "\n")
    print(f"wrote {out}: {QUERIES} queries x top {p.k}, recorded from {p.manifest['id']}")


def check(pack_dir, golden_file):
    p = Pack(pack_dir)
    g = json.loads(Path(golden_file).read_text())
    lib, results = p.lib, []

    def expect(name, cond):
        results.append(bool(cond))
        print(("ok   " if cond else "FAIL ") + name)

    print(f"pack {p.manifest['id']}@{p.manifest['version']}, golden recorded from {g['recorded_from']['cartridge']}")
    expect("every artifact has its manifest digest",
           all(sha256((p.dir / a["path"]).read_bytes()) == a["digest"] for a in p.manifest["artifacts"]))
    expect("the index file is the one the golden set was recorded on",
           sha256(p.index_path.read_bytes()) == g["index_digest"])
    expect("descriptor shape matches the golden set", (p.dim, p.k) == (g["dim"], g["top_k"]))
    queries, digest = queries_for(g["dim"])
    expect("queries regenerate to the recorded digest", digest == g["queries"]["digest"])

    expect("abi version is 0.1", lib.ctg_abi_version() == 1)
    expect("embedded descriptor is the pack's descriptor.json",
           lib.ctg_descriptor_json() == (p.dir / "descriptor.json").read_bytes())
    pack = str(p.dir).encode()
    report = Report(C.sizeof(Report), -1, None)
    expect("preflight passes", lib.ctg_preflight(pack, C.byref(report)) == OK and report.ok == 1)
    report = Report(C.sizeof(Report), -1, None)
    expect("preflight of a directory that is not a pack fails with a detail",
           lib.ctg_preflight(str(p.dir / "artifacts").encode(), C.byref(report)) == PREFLIGHT
           and report.ok == 0 and bool(report.detail))
    cart, session = C.c_void_p(), C.c_void_p()
    expect("open of a missing pack is a load error with a message",
           lib.ctg_open(str(p.dir / "nope").encode(), None, C.byref(cart)) == LOAD and bool(lib.ctg_last_error(None)))
    expect("open succeeds", lib.ctg_open(pack, None, C.byref(cart)) == OK)
    expect("session begins", lib.ctg_session_begin(cart, None, C.byref(session)) == OK)
    expect("close refuses while a session is open", lib.ctg_close(cart) == STATE)
    expect("a streaming call is unsupported", lib.ctg_push(session, None) == UNSUPPORTED)

    status, payload = p.infer_raw(session, queries.tobytes())
    expect("infer returns count x top_k records", status == OK and len(payload) == QUERIES * g["top_k"] * RECORD.itemsize)
    if payload:
        rec = np.frombuffer(payload, dtype=RECORD).reshape(QUERIES, g["top_k"])
        want_ids = np.array(g["ids"], dtype="<u8")
        want = np.array([[int(b, 16) for b in row] for row in g["score_bits"]], dtype="<u4").view("<f4")
        expect("ids equal the golden ids, in order", np.array_equal(rec["id"], want_ids))
        delta = np.abs(rec["score"].astype(np.float64) - want)
        expect("scores within 1e-5 * max(1, |score|) of the golden scores",
               bool((delta <= 1e-5 * np.maximum(1.0, np.abs(want))).all()))
        same = int((rec["score"].view("<u4") == want.view("<u4")).sum())
        print(f"     scores: {same}/{want.size} bit-identical, largest difference {delta.max():.3g}")
        single = b"".join(p.infer_raw(session, queries[i:i + 1].tobytes())[1] for i in range(QUERIES))
        expect("one call per query gives the same bytes as one call with all queries", single == payload)

    status, _ = p.infer_raw(session, b"\0" * 7)
    expect("ragged input is rejected with a per-session message",
           status == INVALID_ARG and b"multiple" in (lib.ctg_last_error(session) or b""))
    expect("cancel is accepted", lib.ctg_cancel(session) == OK)
    expect("a cancelled session only reports cancelled", p.infer_raw(session, queries[:1].tobytes())[0] == CANCELLED)
    expect("session ends", lib.ctg_session_end(session) == OK)
    expect("close succeeds", lib.ctg_close(cart) == OK)

    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("write", "check"):
        sys.exit(__doc__)
    sys.exit(write(sys.argv[2], sys.argv[3]) if sys.argv[1] == "write" else check(sys.argv[2], sys.argv[3]))
