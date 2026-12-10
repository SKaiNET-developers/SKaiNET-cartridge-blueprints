#!/usr/bin/env python3
"""One golden query set for every runtime that serves the turbovec index pack.

    python3 tools/golden.py write   <pack_dir> <golden.json>    record the answers of a reference pack
    python3 tools/golden.py check   <pack_dir> <golden.json>    hold a pack built from the sample corpus to them
    python3 tools/golden.py conform <pack_dir>                  the ABI checks alone, for a pack of any corpus

The pack is driven through the Cartridge Runtime ABI only (ctypes), so the script does not know which language the
runtime is written in. `conform` passes when
  - every artifact has the digest its manifest lists,
  - the runtime library exports the 16 ABI functions and no other symbol,
  - the runtime embeds the pack's descriptor and walks the lifecycle with the expected status codes,
  - one call with all queries and one call per query give the same bytes.
`check` adds
  - the index file is the one the golden set was recorded on,
  - every query returns the golden ids in the golden order, with scores within 1e-5 * max(1, |score|).
Queries are Gaussian, regenerated from a fixed seed; `check` compares their digest with the golden file's.

The golden answers are those of the engine's classic scan. The Rust engine picks another kernel on CPUs with
AVX-512 VNNI and VBMI (an integer dot product over a different code layout), and its scores then differ from the
classic scan's. `check` therefore sets TURBOVEC_NO_VECTOR_MAJOR=1, the engine's own switch, before it loads the
runtime, and afterwards reports, without failing, how far the answers on this CPU's default kernel are from the
golden ones. The Kotlin runtime has one kernel and ignores the variable.

This is not the host's integrity check: it does not look at the signature. `./gradlew verifyCartridge` does.
"""
import ctypes as C
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

OK, INVALID_ARG, UNSUPPORTED, PREFLIGHT, LOAD, CANCELLED, STATE = 0, -1, -2, -3, -4, -6, -7
RECORD = np.dtype([("id", "<u8"), ("score", "<f4")])
SEED, QUERIES = 23, 64
ABI = {"ctg_abi_version", "ctg_descriptor_json", "ctg_preflight", "ctg_open", "ctg_close", "ctg_session_begin",
       "ctg_session_end", "ctg_infer", "ctg_push", "ctg_pull", "ctg_flush", "ctg_cancel", "ctg_result_get_kind",
       "ctg_result_get_payload", "ctg_result_release", "ctg_last_error"}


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
        self.dim = self.descriptor["attributes"]["embedding_dimensions"]
        self.k = self.descriptor["attributes"]["top_k"]
        self.index_path = self.dir / self.descriptor["attributes"]["index_artifact"]
        runtime = next(a["path"] for a in self.manifest["artifacts"] if a["role"] == "runtime")
        self.runtime_path = self.dir / runtime
        lib = self.lib = C.CDLL(str(self.runtime_path))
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

    def exported(self):
        """The dynamic symbols the runtime library defines (nm from binutils)."""
        out = subprocess.run(["nm", "-D", "--defined-only", str(self.runtime_path)], check=True, capture_output=True, text=True)
        return {line.split()[-1].split("@")[0] for line in out.stdout.splitlines() if line.strip()}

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


CLASSIC_KERNEL = "TURBOVEC_NO_VECTOR_MAJOR"


def drift(pack_dir, golden_file):
    """Run in a process of its own, with the runtime's default kernel: how far from the golden answers?"""
    p = Pack(pack_dir)
    g = json.loads(Path(golden_file).read_text())
    queries, _ = queries_for(p.dim)
    cart, session = C.c_void_p(), C.c_void_p()
    assert p.lib.ctg_open(str(p.dir).encode(), None, C.byref(cart)) == OK
    assert p.lib.ctg_session_begin(cart, None, C.byref(session)) == OK
    _, payload = p.infer_raw(session, queries.tobytes())
    p.lib.ctg_session_end(session)
    p.lib.ctg_close(cart)
    rec = np.frombuffer(payload, dtype=RECORD).reshape(QUERIES, p.k)
    want = np.array([[int(b, 16) for b in row] for row in g["score_bits"]], dtype="<u4").view("<f4")
    same_set = sum(len(set(a) & set(b)) for a, b in zip(rec["id"].tolist(), g["ids"]))
    same_place = int((rec["id"] == np.array(g["ids"], dtype="<u8")).sum())
    flags = ""
    try:
        flags = next(l for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("flags"))
    except (OSError, StopIteration):
        pass
    has = [f for f in ("avx2", "avx512bw", "avx512vbmi", "avx512_vnni") if f" {f}" in flags]
    print(f"     default kernel on this CPU ({', '.join(has) or 'no AVX2'}): {same_set}/{want.size} golden ids returned, "
          f"{same_place} in the golden position, largest score difference "
          f"{np.abs(rec['score'].astype(np.float64) - want).max():.3g}")
    return 0


def check(pack_dir, golden_file=None):
    """With a golden file: the full check. Without: the ABI checks, which hold for a pack of any corpus."""
    forced = golden_file is not None and CLASSIC_KERNEL not in os.environ
    if forced:
        os.environ[CLASSIC_KERNEL] = "1"   # read once per process by the Rust engine, when it loads the index
    p = Pack(pack_dir)
    g = json.loads(Path(golden_file).read_text()) if golden_file else None
    lib, results = p.lib, []

    def expect(name, cond):
        results.append(bool(cond))
        print(("ok   " if cond else "FAIL ") + name)

    print(f"pack {p.manifest['id']}@{p.manifest['version']}"
          + (f", golden recorded from {g['recorded_from']['cartridge']}" if g else ", ABI checks only"))
    expect("every artifact has its manifest digest",
           all(sha256((p.dir / a["path"]).read_bytes()) == a["digest"] for a in p.manifest["artifacts"]))
    exported = p.exported()
    expect("the runtime exports the 16 ABI functions and no other symbol", exported == ABI)
    if exported != ABI:
        print(f"     missing: {sorted(ABI - exported)}, extra: {sorted(exported - ABI)[:8]} ({len(exported - ABI)} in all)")
    queries, digest = queries_for(p.dim)
    if g:
        expect("the index file is the one the golden set was recorded on",
               sha256(p.index_path.read_bytes()) == g["index_digest"])
        expect("descriptor shape matches the golden set", (p.dim, p.k) == (g["dim"], g["top_k"]))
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
    expect("infer returns count x top_k records", status == OK and len(payload) == QUERIES * p.k * RECORD.itemsize)
    if payload and g:
        rec = np.frombuffer(payload, dtype=RECORD).reshape(QUERIES, g["top_k"])
        want_ids = np.array(g["ids"], dtype="<u8")
        want = np.array([[int(b, 16) for b in row] for row in g["score_bits"]], dtype="<u4").view("<f4")
        expect("ids equal the golden ids, in order", np.array_equal(rec["id"], want_ids))
        delta = np.abs(rec["score"].astype(np.float64) - want)
        expect("scores within 1e-5 * max(1, |score|) of the golden scores",
               bool((delta <= 1e-5 * np.maximum(1.0, np.abs(want))).all()))
        same = int((rec["score"].view("<u4") == want.view("<u4")).sum())
        print(f"     scores: {same}/{want.size} bit-identical, largest difference {delta.max():.3g}")
    if payload:
        single = b"".join(p.infer_raw(session, queries[i:i + 1].tobytes())[1] for i in range(QUERIES))
        expect("one call per query gives the same bytes as one call with all queries", single == payload)

    status, _ = p.infer_raw(session, b"\0" * 7)
    expect("ragged input is rejected with a per-session message",
           status == INVALID_ARG and b"multiple" in (lib.ctg_last_error(session) or b""))
    expect("cancel is accepted", lib.ctg_cancel(session) == OK)
    expect("a cancelled session only reports cancelled", p.infer_raw(session, queries[:1].tobytes())[0] == CANCELLED)
    expect("session ends", lib.ctg_session_end(session) == OK)
    expect("close succeeds", lib.ctg_close(cart) == OK)

    if forced:   # informative: what a host on this CPU gets without the switch
        env = {k: v for k, v in os.environ.items() if k != CLASSIC_KERNEL}
        sys.stdout.flush()
        subprocess.run([sys.executable, __file__, "drift", str(pack_dir), str(golden_file)], env=env, check=False)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if (mode, len(sys.argv)) not in (("write", 4), ("check", 4), ("conform", 3), ("drift", 4)):
        sys.exit(__doc__)
    run = {"write": write, "drift": drift}.get(mode, check)
    sys.exit(run(*sys.argv[2:]))
