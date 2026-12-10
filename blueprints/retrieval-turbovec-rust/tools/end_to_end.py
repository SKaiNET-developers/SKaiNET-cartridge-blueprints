#!/usr/bin/env python3
"""Both turbovec recipes from nothing to a verified, measured, signed pack, in the order a builder follows.

    python3 blueprints/retrieval-turbovec-rust/tools/end_to_end.py [rust] [skainet] [--label "<machine>"]
    python3 blueprints/retrieval-turbovec-rust/tools/end_to_end.py rust --corpus <vectors.f32> --corpus-license <SPDX> [--dim N] [--top-k N]

  1. the sample corpus (tools/make_sample_corpus.py), whose digest the example profiles pin
  2. a throwaway Ed25519 key pair (openssl), unless --key and --pub name one
  3. a bootstrap pack: materializeCartridge with `performance` marked as not measured
  4. tools/measure.py on that pack, through the Runtime ABI: latency and recall on this machine
  5. the final pack: materializeCartridge with those measurements
  6. checkCartridge: verifyCartridge (digests, no unlisted file, signature by the trusted key) and the golden
     query set, through the Runtime ABI

With --corpus the pack is built from your vectors (row-major little-endian float32) instead of the sample corpus:
step 1 is skipped, and step 6 runs verifyCartridge and abiConformance, because the golden query set belongs to the
sample corpus. --dim and --top-k change the pack's vector size and the number of neighbours it returns per query.

Needs what the recipes need: JDK, cargo at the pinned version (rust), python3 with numpy, openssl, nm.
The profiles it writes go to blueprints/<id>/build/profiles/e2e.cpu-x86-64.json; nothing tracked is changed.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS = Path(__file__).resolve().parent
CORPUS = ROOT / "blueprints/retrieval-turbovec-rust/build/sample/corpus.f32"
TARGET = "cpu-x86-64"
PROFILE = f"build/profiles/e2e.{TARGET}.json"   # relative to each blueprint module


def run(*cmd, capture=False):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True, text=True, capture_output=capture).stdout


def machine():
    model = ""
    try:
        model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                     if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    return ", ".join(x for x in (model, f"{platform.machine()} {platform.system()}") if x)


def write_profile(blueprint, keyid, measurements, corpus, corpus_license=None, dim=None, top_k=None):
    module = ROOT / "blueprints" / blueprint
    profile = json.loads((module / f"profiles/example.{TARGET}.json").read_text())
    out = module / PROFILE
    out.parent.mkdir(parents=True, exist_ok=True)
    profile["inputs"]["corpus"]["path"] = os.path.relpath(corpus, out.parent)
    profile["inputs"]["corpus"]["digest"] = "sha256:" + hashlib.sha256(corpus.read_bytes()).hexdigest()
    if corpus_license:
        profile["inputs"]["corpus"]["license"] = corpus_license
    if dim or top_k:
        # Both numbers are descriptor attributes, which a profile may set; the runtimes read them from there.
        # descriptor_overrides replaces a top-level field whole, so this is the blueprint's `attributes` with them changed.
        attributes = json.loads((module / "blueprint.json").read_text())["descriptor_template"]["attributes"]
        if dim:
            attributes["embedding_dimensions"] = dim
        if top_k:
            attributes["top_k"] = top_k
        profile["descriptor_overrides"] = {"attributes": attributes}
    profile["signing"] = {"keyid": keyid, "signer": "end_to_end.py (not a publisher key)"}
    profile["measurements"] = measurements
    out.write_text(json.dumps(profile, indent=2) + "\n")


def gradle(task, blueprints, *props):
    run("./gradlew", "--console=plain", *[f":blueprints:{b}:{task}" for b in blueprints], f"-Pprofile={PROFILE}", *props)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runtimes", nargs="*", choices=["rust", "skainet", []], help="default: both")
    ap.add_argument("--label", default=machine(), help="what `measured_on` names (default: this machine's CPU model)")
    ap.add_argument("--key", type=Path, help="Ed25519 private key, PKCS#8 PEM (default: a throwaway key)")
    ap.add_argument("--pub", type=Path, help="its public key PEM")
    ap.add_argument("--keyid", default="e2e-throwaway")
    ap.add_argument("--corpus", type=Path, help="your vectors, row-major little-endian float32 (default: the sample corpus)")
    ap.add_argument("--corpus-license", help="SPDX expression for --corpus; the pack's effective licence includes it")
    ap.add_argument("--dim", type=int, help="vector size (default: the blueprint's, 256)")
    ap.add_argument("--top-k", type=int, help="neighbours per query (default: the blueprint's, 10)")
    a = ap.parse_args()
    blueprints = [f"retrieval-turbovec-{r}" for r in (a.runtimes or ["rust", "skainet"])]
    if bool(a.key) != bool(a.pub):
        sys.exit("--key and --pub go together")

    if a.corpus and not a.corpus_license:
        sys.exit("--corpus needs --corpus-license: the licence your vectors are under")
    if a.corpus_license and not a.corpus:
        sys.exit("--corpus-license goes with --corpus")
    corpus = a.corpus.resolve() if a.corpus else CORPUS
    if not a.corpus:
        run(sys.executable, TOOLS / "make_sample_corpus.py", CORPUS)
    profile = dict(corpus=corpus, corpus_license=a.corpus_license, dim=a.dim, top_k=a.top_k)

    key, pub = a.key, a.pub
    if not key:
        work = ROOT / "build/turbovec-e2e"
        work.mkdir(parents=True, exist_ok=True)
        key, pub = work / "key.pem", work / "key.pub"
        run("openssl", "genpkey", "-algorithm", "ed25519", "-out", key)
        run("openssl", "pkey", "-in", key, "-pubout", "-out", pub)
    signing = f"-PsigningKeyFile={key.resolve()}"

    for b in blueprints:
        write_profile(b, a.keyid, {"performance": {
            "measured_on": "not measured: bootstrap pass, used only to build the pack that tools/measure.py then measures"}},
            **profile)
    gradle("materializeCartridge", blueprints, signing)

    measured = {}
    for b in blueprints:
        pack = ROOT / "blueprints" / b / "build/cartridge" / f"{b}-{TARGET}"
        dataset = ["--dataset", f"{corpus.name}, the pack's own corpus"] if a.corpus else []
        measured[b] = json.loads(run(sys.executable, TOOLS / "measure.py", pack, corpus, "--label", a.label, *dataset, capture=True))
        write_profile(b, a.keyid, measured[b], **profile)
    trusted = f"-PtrustedKeys={a.keyid}={pub.resolve()}"
    if a.corpus:   # the golden query set is the sample corpus's
        run("./gradlew", "--console=plain", *[f":blueprints:{b}:{t}" for b in blueprints for t in ("verifyCartridge", "abiConformance")],
            f"-Pprofile={PROFILE}", signing, trusted)
    else:
        gradle("checkCartridge", blueprints, signing, trusted)

    print("\nend to end: ok")
    for b in blueprints:
        p, q = measured[b]["performance"], measured[b]["quality"]
        print(f"  {b}-{TARGET}: p50 {p['latency_p50_ms']} ms, p95 {p['latency_p95_ms']} ms, {q['metric']} {q['value']}"
              f"  ->  blueprints/{b}/build/cartridge/{b}-{TARGET}")
    print(f"  measured on: {a.label}")


if __name__ == "__main__":
    main()
