#!/usr/bin/env python3
"""Both turbovec recipes from nothing to a verified, measured, signed pack, in the order a builder follows.

    python3 blueprints/retrieval-turbovec-rust/tools/end_to_end.py [rust] [skainet] [--label "<machine>"]

  1. the sample corpus (tools/make_sample_corpus.py), whose digest the example profiles pin
  2. a throwaway Ed25519 key pair (openssl), unless --key and --pub name one
  3. a bootstrap pack: materializeCartridge with `performance` marked as not measured
  4. tools/measure.py on that pack, through the Runtime ABI: latency and recall on this machine
  5. the final pack: materializeCartridge with those measurements
  6. checkCartridge: verifyCartridge (digests, no unlisted file, signature by the trusted key) and the golden
     query set, through the Runtime ABI

Needs what the recipes need: JDK, cargo at the pinned version (rust), python3 with numpy, openssl, nm.
The profiles it writes go to blueprints/<id>/build/profiles/e2e.cpu-x86-64.json; nothing tracked is changed.
"""
import argparse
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


def write_profile(blueprint, keyid, measurements):
    module = ROOT / "blueprints" / blueprint
    profile = json.loads((module / f"profiles/example.{TARGET}.json").read_text())
    out = module / PROFILE
    out.parent.mkdir(parents=True, exist_ok=True)
    profile["inputs"]["corpus"]["path"] = os.path.relpath(CORPUS, out.parent)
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
    a = ap.parse_args()
    blueprints = [f"retrieval-turbovec-{r}" for r in (a.runtimes or ["rust", "skainet"])]
    if bool(a.key) != bool(a.pub):
        sys.exit("--key and --pub go together")

    run(sys.executable, TOOLS / "make_sample_corpus.py", CORPUS)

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
            "measured_on": "not measured: bootstrap pass, used only to build the pack that tools/measure.py then measures"}})
    gradle("materializeCartridge", blueprints, signing)

    measured = {}
    for b in blueprints:
        pack = ROOT / "blueprints" / b / "build/cartridge" / f"{b}-{TARGET}"
        measured[b] = json.loads(run(sys.executable, TOOLS / "measure.py", pack, CORPUS, "--label", a.label, capture=True))
        write_profile(b, a.keyid, measured[b])
    gradle("checkCartridge", blueprints, signing, f"-PtrustedKeys={a.keyid}={pub.resolve()}")

    print("\nend to end: ok")
    for b in blueprints:
        p, q = measured[b]["performance"], measured[b]["quality"]
        print(f"  {b}-{TARGET}: p50 {p['latency_p50_ms']} ms, p95 {p['latency_p95_ms']} ms, {q['metric']} {q['value']}"
              f"  ->  blueprints/{b}/build/cartridge/{b}-{TARGET}")
    print(f"  measured on: {a.label}")


if __name__ == "__main__":
    main()
