#!/usr/bin/env python3
"""Prepare a bounded, one-field Viperfish VALU0 experiment from x+1.

Each artifact changes the opcode of the live vadd at section 1, bundle 0x96.
All other program bits stay fixed apart from the Riegeli integrity hashes.
The output is data for run_vf_alu_scan_on_tpu.py; preparation never runs a TPU.
"""

import hashlib
import argparse
import json
import pickletools
from pathlib import Path

from riegeli_highwayhash import highwayhash64, verify_chunk


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT.parent / "tpu_executable_capture_0.0.50"
DEFAULT_OUTPUT = ROOT.parent / "vf_alu0_scan_0.0.50"
SOURCE_CODE_SHA = "ffcb38499f75c9bc888c76bef3dbd2d1ab240a06eebaba23e7e4ec22436f7fb1"
CHUNK_START, CHUNK_END = 0x155, 0x8856
CODE_START, CODE_END = 0x216, 0x8816
BUNDLE_INDEX, BUNDLE_SIZE = 0x100 + 0x96, 64
OPCODE_BIT, OPCODE_WIDTH = 299, 7
PREDICATE_BIT, PREDICATE_WIDTH = 306, 4
BASE_OPCODE, BASE_PREDICATE = 12, 14
# Start with the known-good opcode and a small neighborhood. The runner has
# its own per-invocation case limit; the other artifacts enable later batches.
FIRST_VALUES = [12, 11, 13, 10, 14, 9, 15, 127]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_payload(wrapper):
    found = [(arg, pos) for op, arg, pos in pickletools.genops(wrapper)
             if op.name == "BINBYTES"]
    if len(found) != 1:
        raise ValueError("expected exactly one BINBYTES payload")
    raw, opcode_pos = found[0]
    start = opcode_pos + 5
    if wrapper[start:start + len(raw)] != raw:
        raise ValueError("unexpected pickle payload location")
    return start, raw


def checked_chunk(raw):
    result = verify_chunk(raw, CHUNK_START)
    if result["end"] != CHUNK_END or not result["header_valid"] or not result["data_valid"]:
        raise ValueError(f"Riegeli record failed validation: {result}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                        help="directory containing the exact captured x+1 executable and trees")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="directory for generated cases and manifest")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    wrapper = (source / "executable.pkl").read_bytes()
    source_pickle_sha = sha256(wrapper)
    payload_pos, raw = read_payload(wrapper)
    checked_chunk(raw)
    if sha256(raw[CODE_START:CODE_END]) != SOURCE_CODE_SHA:
        raise ValueError("baseline code SHA-256 differs from matched LLO capture")
    bundle_start = CODE_START + BUNDLE_INDEX * BUNDLE_SIZE
    before = raw[bundle_start:bundle_start + BUNDLE_SIZE]
    number = int.from_bytes(before, "little")
    if len(before) != BUNDLE_SIZE or before[-1] != 0x55:
        raise ValueError("unexpected Viperfish bundle form")
    if (number >> OPCODE_BIT) & 127 != BASE_OPCODE:
        raise ValueError("target VALU0 opcode is not the observed vadd.f32=12")
    if (number >> PREDICATE_BIT) & 15 != BASE_PREDICATE:
        raise ValueError("target VALU0 predicate is not always=true=14")
    other_slots = [(number >> (306 - slot * 34)) & 15 for slot in (1, 2, 3)]
    if other_slots != [15, 15, 15]:
        raise ValueError("another VALU slot is unexpectedly active")

    output.mkdir(parents=True, exist_ok=True)
    artifacts = output / "artifacts"
    artifacts.mkdir(exist_ok=True)
    (output / "trees.pkl").write_bytes((source / "trees.pkl").read_bytes())
    mask = ((1 << OPCODE_WIDTH) - 1) << OPCODE_BIT
    allowed_hash_bytes = set(range(CHUNK_START, CHUNK_START + 8))
    allowed_hash_bytes.update(range(CHUNK_START + 16, CHUNK_START + 24))
    ordered = FIRST_VALUES + [value for value in range(128) if value not in FIRST_VALUES]
    cases = []
    for opcode in ordered:
        candidate = ((number & ~mask) | (opcode << OPCODE_BIT)).to_bytes(BUNDLE_SIZE, "little")
        changed_bits = [bit for bit in range(512)
                        if (before[bit // 8] ^ candidate[bit // 8]) & (1 << (bit % 8))]
        if any(not OPCODE_BIT <= bit < OPCODE_BIT + OPCODE_WIDTH for bit in changed_bits):
            raise ValueError("mutation exceeded opcode field")
        if ((int.from_bytes(candidate, "little") >> PREDICATE_BIT) & 15) != BASE_PREDICATE:
            raise ValueError("mutation changed the predicate")
        modified = bytearray(raw)
        modified[bundle_start:bundle_start + BUNDLE_SIZE] = candidate
        modified[CHUNK_START + 16:CHUNK_START + 24] = highwayhash64(
            modified[CHUNK_START + 40:CHUNK_END]).to_bytes(8, "little")
        modified[CHUNK_START:CHUNK_START + 8] = highwayhash64(
            modified[CHUNK_START + 8:CHUNK_START + 40]).to_bytes(8, "little")
        checked_chunk(modified)
        changed_payload_bytes = {i for i, (a, b) in enumerate(zip(raw, modified)) if a != b}
        allowed = allowed_hash_bytes | set(range(bundle_start, bundle_start + BUNDLE_SIZE))
        if changed_payload_bytes - allowed:
            raise ValueError("unexpected payload changes")
        patched = wrapper[:payload_pos] + modified + wrapper[payload_pos + len(raw):]
        if len(patched) != len(wrapper) or read_payload(patched)[1] != bytes(modified):
            raise ValueError("patched wrapper did not roundtrip")
        filename = f"op_{opcode:02x}.pkl"
        (artifacts / filename).write_bytes(patched)
        cases.append({
            "opcode": opcode,
            "case_id": f"op_{opcode:02x}",
            "artifact": f"artifacts/{filename}",
            "pickle_sha256": sha256(patched),
            "code_sha256": sha256(modified[CODE_START:CODE_END]),
            "bundle_hex": candidate.hex(),
            "changed_bundle_bits": changed_bits,
            "changed_pickle_byte_offsets": sorted(payload_pos + i for i in changed_payload_bytes),
        })
    manifest = {
        "format_version": 1,
        "experiment": "Viperfish TensorCore VALU0 opcode sweep in the live x+1 vadd bundle",
        "scope": "one 7-bit VALU0 opcode field; all other instruction fields fixed",
        "libtpu_on_device": "0.0.50",
        "local_decoder_version": "0.0.51",
        "baseline_pickle_sha256": source_pickle_sha,
        "baseline_code_sha256": SOURCE_CODE_SHA,
        "baseline_artifact": "artifacts/op_0c.pkl",
        "trees_sha256": sha256((output / "trees.pkl").read_bytes()),
        "bundle_index": BUNDLE_INDEX,
        "bundle_label": "1:0x96",
        "baseline_assembly": "s11 = sshll.u32 s10, $0x4; v1 = vadd.8x128.f32 $1, v0",
        "baseline_bundle_hex": before.hex(),
        "opcode_bit": OPCODE_BIT,
        "opcode_width": OPCODE_WIDTH,
        "baseline_opcode": BASE_OPCODE,
        "predicate_bit": PREDICATE_BIT,
        "baseline_predicate": BASE_PREDICATE,
        "candidate_order": ordered,
        "cases": cases,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"directory": str(output), "cases": len(cases),
                      "baseline_opcode": BASE_OPCODE, "first_values": FIRST_VALUES}))


if __name__ == "__main__":
    main()
