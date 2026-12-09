#!/usr/bin/env python3
"""Writes the synthetic sample corpus the example profile points at.

    python3 tools/make_sample_corpus.py [out.f32] [n] [dim]
Random Gaussian rows, seed 7. Random data is the hardest case for recall.
"""
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "build/sample/corpus.f32")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
dim = int(sys.argv[3]) if len(sys.argv) > 3 else 256
out.parent.mkdir(parents=True, exist_ok=True)
out.write_bytes(np.random.default_rng(7).standard_normal((n, dim)).astype("<f4").tobytes())
print(f"wrote {out} ({n} x {dim})")
