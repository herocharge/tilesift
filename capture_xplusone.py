#!/usr/bin/env python3
"""Capture a small, verified TPU executable for offline format analysis.

Run this on a TPU VM with JAX. It does not modify an executable or issue any
custom TPU instruction. The output is the baseline needed before attempting
to patch a specific instruction in a later, isolated experiment.
"""

import hashlib
import argparse
import importlib.metadata
import json
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import serialize_executable


@jax.jit
def probe(x):
    return x + 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("tpu_executable_capture_0.0.50"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    x = jnp.arange(128, dtype=jnp.float32)
    compiled = probe.lower(x).compile()
    expected = np.asarray(compiled(x))

    serialized, in_tree, out_tree = serialize_executable.serialize(compiled)
    (out / "executable.pkl").write_bytes(serialized)
    with (out / "trees.pkl").open("wb") as stream:
        pickle.dump((in_tree, out_tree), stream, protocol=pickle.HIGHEST_PROTOCOL)

    # Confirm the *unmodified* artifact can be loaded and executed. Keep the
    # capture if this experimental API cannot round-trip on this TPU runtime.
    try:
        reloaded = serialize_executable.deserialize_and_load(
            serialized, in_tree, out_tree
        )
        np.testing.assert_array_equal(np.asarray(reloaded(x)), expected)
        roundtrip_status = "passed"
    except Exception as exc:
        roundtrip_status = f"failed: {type(exc).__name__}: {exc}"

    try:
        libtpu_version = importlib.metadata.version("libtpu")
    except importlib.metadata.PackageNotFoundError:
        libtpu_version = "unknown"
    metadata = {
        "jax_version": jax.__version__,
        "libtpu_version": libtpu_version,
        "devices": [str(device) for device in jax.devices()],
        "kernel": "f32[128] -> f32[128], y = x + 1",
        "serialized_bytes": len(serialized),
        "serialized_sha256": hashlib.sha256(serialized).hexdigest(),
        "baseline_roundtrip": roundtrip_status,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
