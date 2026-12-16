#!/usr/bin/env python3
"""Prepare seed-linked VXC field variants without loading or running a TPU.

The field masks below are decoder dispatch signatures, not all pure opcodes.
Every edit is confined to one verified compiler-generated bundle and its
Riegeli checksums. See OTHER_SLOT_SCAN.md for limits of interpretation.
"""

import argparse
from collections import Counter
import hashlib
import json
import pickletools
import re
import shutil
import tempfile
from pathlib import Path

from reanalyze_bundle_campaign import extract_results
from riegeli_highwayhash import highwayhash64, verify_chunk


BUNDLE_SIZE = 64
SEEDS = {
    "add1": "ffcb38499f75c9bc888c76bef3dbd2d1ab240a06eebaba23e7e4ec22436f7fb1",
    "four_way_alu": "56b901a6231f6a36370568c8b6a544b321d310c18946a6409054789cdabfa0e1",
    "matmul_int8": "5d237bb56189f4f257cb5e25156dcd028c212df30c379cfa3893254f0574f4b8",
}


def bit_range(start, width):
    return tuple(range(start, start + width))


FIELDS = (
    # Decoder address, bit mask, seed, image-local bundle, expected assembly.
    ("valu1", 0x173cd860, bit_range(265, 7), "four_way_alu", 0x1a2, ".8x128.", 4),
    ("valu2", 0x173cff60, bit_range(231, 7), "four_way_alu", 0x1a2, ".8x128.", 4),
    ("valu3", 0x173d2a30, bit_range(197, 7), "four_way_alu", 0x1a2, ".8x128.", 4),
    ("vload0", 0x173ec440, (123, 124, 125, 138, 139), "matmul_int8", 0x1b6, "vld.", 3),
    ("vload1", 0x173ecf60, (98, 99, 100, 113, 114), "matmul_int8", 0x1b6, "vld.", 3),
    ("vload2", 0x173ed9c0, (72, 73, 74, 87, 88, 89), "matmul_int8", 0x1b6, "vld.", 3),
    ("vextended0", 0x173d55c0, (51, 52, 53, 54, 57, 58, 59, 60, 61, 62, 63),
     "matmul_int8", 0x1b5, "vmatpush.", 2),
    ("vextended1", 0x173e2040, (31, 32, 33, 34, 37, 38, 39, 40, 41, 42, 43),
     "matmul_int8", 0x1b5, "vmatpush.", 2),
    ("vresult0", 0x173ef7e0, bit_range(22, 2), "matmul_int8", 0x1c0, "vpop.", 2),
    ("vresult1", 0x173efda0, bit_range(8, 2), "matmul_int8", 0x1c0, "vpop.", 2),
    ("vstore", 0x173f0590, bit_range(163, 7), "add1", 0x197, "vst.", 1),
    ("dma_imem", 0x173c2f20, bit_range(493, 6), "add1", 0x5e, "dma.simple [hbm", 1),
    ("dma_trace", 0x173c2f20, bit_range(493, 6), "add1", 0x128, "dma.simple.trace", 1),
    ("scalar_alu0", 0x173c4720, bit_range(488, 11), "four_way_alu", 0x1a2, "simm.", 1),
    ("scalar_alu1", 0x173c7320, bit_range(461, 11), "four_way_alu", 0x1a2, "sshll.", 1),
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_payload(wrapper):
    matches = [(arg, pos) for op, arg, pos in pickletools.genops(wrapper)
               if op.name == "BINBYTES"]
    if len(matches) != 1:
        raise ValueError(f"expected one BINBYTES payload, found {len(matches)}")
    raw, pos = matches[0]
    payload_start = pos + 5
    if wrapper[payload_start:payload_start + len(raw)] != raw:
        raise ValueError("BINBYTES payload offset mismatch")
    return payload_start, raw


def extract(bundle, bits):
    number = int.from_bytes(bundle, "little")
    return sum(((number >> bit) & 1) << index for index, bit in enumerate(bits))


def replace(bundle, bits, value):
    number = int.from_bytes(bundle, "little")
    for index, bit in enumerate(bits):
        number = (number & ~(1 << bit)) | (((value >> index) & 1) << bit)
    return number.to_bytes(BUNDLE_SIZE, "little")


def checked_chunk(raw, start, end):
    result = verify_chunk(raw, start)
    if result["end"] != end or not result["header_valid"] or not result["data_valid"]:
        raise ValueError(f"Riegeli chunk failed validation at {start}: {result}")


def locate_chunk(raw, image_start, target_end):
    matches = []
    for start in range(max(0, image_start - 512), image_start):
        try:
            result = verify_chunk(raw, start)
        except ValueError:
            continue
        if result["header_valid"] and result["data_valid"] and result["end"] >= target_end:
            matches.append((start, result["end"]))
    if len(matches) != 1:
        raise ValueError(f"expected one enclosing Riegeli chunk, found {len(matches)}")
    return matches[0]


def assembly_line(results, case, bundle_index):
    section, address = divmod(bundle_index, 256)
    label = f"{section}:0x{address:x}"
    dirs = list((results / "dumps").glob(f"*_case_{case}"))
    lines = set()
    for directory in dirs:
        for path in directory.rglob("*TLP-86-assembly.txt"):
            for line in path.read_text(errors="replace").splitlines():
                if re.match(rf"^{re.escape(label)}\s*:", line):
                    lines.add(line.strip())
    if len(lines) != 1:
        raise ValueError(f"expected one final assembly line for {case} {label}, found {len(lines)}")
    return lines.pop()


def ordered_values(baseline, width):
    near = [baseline ^ (1 << bit) for bit in range(width)]
    if width <= 7:
        return near + [v for v in range(1 << width) if v != baseline and v not in near]
    return near


def load_seed(results, case, bundle_index):
    seed_dir = results / "seeds" / case
    wrapper = (seed_dir / "executable.pkl").read_bytes()
    payload_start, raw = read_payload(wrapper)
    summary = json.loads((results / "summary.json").read_text())
    images = summary["cases"][case]["code_slots"]["images"]
    image = images[0]
    image_start = image["payload_offset"]
    image_end = image_start + image["bundle_count"] * BUNDLE_SIZE
    if not 0 <= bundle_index < image["bundle_count"]:
        raise ValueError(f"{case} target bundle is outside first image")
    if sha256(raw[image_start:image_end]) != image["sha256"] or image["sha256"] != SEEDS[case]:
        raise ValueError(f"{case} code image differs from the verified compiler seed")
    target = image_start + bundle_index * BUNDLE_SIZE
    chunk_start, chunk_end = locate_chunk(raw, image_start, target + BUNDLE_SIZE)
    checked_chunk(raw, chunk_start, chunk_end)
    return {"wrapper": wrapper, "raw": raw, "payload_start": payload_start,
            "image_start": image_start, "image_end": image_end,
            "target": target, "chunk_start": chunk_start, "chunk_end": chunk_end,
            "seed_dir": seed_dir}


def corpus_signatures(results, summary, bits):
    """Count raw field patterns in verified code images, including idle slots."""
    counts = Counter()
    for case, row in summary["cases"].items():
        wrapper = (results / "seeds" / case / "executable.pkl").read_bytes()
        _, raw = read_payload(wrapper)
        for image in row["code_slots"]["images"]:
            start = image["payload_offset"]
            end = start + image["bundle_count"] * BUNDLE_SIZE
            if sha256(raw[start:end]) != image["sha256"]:
                raise ValueError(f"{case} corpus code image SHA-256 mismatch")
            for offset in range(start, end, BUNDLE_SIZE):
                counts[extract(raw[offset:offset + BUNDLE_SIZE], bits)] += 1
    return dict(sorted(counts.items()))


def prepare(results, output, *, report=True):
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    artifacts = output / "artifacts"
    artifacts.mkdir()
    baseline_root = output / "baselines"
    baseline_root.mkdir()
    source_cache = {}
    summary = json.loads((results / "summary.json").read_text())
    for _, _, _, case, index, _, _ in FIELDS:
        source_cache.setdefault((case, index), load_seed(results, case, index))
    for case in SEEDS:
        source = results / "seeds" / case
        target = baseline_root / case
        target.mkdir()
        for path in source.iterdir():
            if path.name in ("executable.pkl", "trees.pkl", "result.json") or re.fullmatch(r"output_\d+\.npy", path.name):
                shutil.copyfile(path, target / path.name)
    entries = []
    cases = []
    for field_id, decoder, bits, case, index, token, count in FIELDS:
        state = source_cache[(case, index)]
        baseline = state["raw"][state["target"]:state["target"] + BUNDLE_SIZE]
        if len(baseline) != BUNDLE_SIZE or baseline[-1] != 0x55:
            raise ValueError(f"{field_id} target is not a 64-byte VXC bundle")
        line = assembly_line(results, case, index)
        if line.count(token) < count:
            raise ValueError(f"{field_id} seed assembly does not contain {count} {token}: {line}")
        baseline_value = extract(baseline, bits)
        allowed_hash_bytes = (set(range(state["chunk_start"], state["chunk_start"] + 8)) |
                              set(range(state["chunk_start"] + 16, state["chunk_start"] + 24)))
        entries.append({"field_id": field_id, "decoder_address_libtpu_0_0_51": hex(decoder),
                        "bit_positions": bits, "bit_width": len(bits), "seed": case,
                        "bundle_index": index, "bundle_label": line.split(":", 2)[0] + ":" + line.split(":", 2)[1],
                        "assembly": line, "baseline_value": baseline_value,
                        "baseline_bundle_hex": baseline.hex(),
                        "raw_corpus_value_counts": corpus_signatures(results, summary, bits),
                        "baseline_wrapper_sha256": sha256(state["wrapper"]),
                        "baseline_code_sha256": SEEDS[case],
                        "image_start": state["image_start"], "image_end": state["image_end"],
                        "target": state["target"], "chunk_start": state["chunk_start"],
                        "chunk_end": state["chunk_end"],
                        "values_generated": len(ordered_values(baseline_value, len(bits)))})
        for value in ordered_values(baseline_value, len(bits)):
            candidate = replace(baseline, bits, value)
            changed_bits = [bit for bit in range(512)
                            if (baseline[bit // 8] ^ candidate[bit // 8]) & (1 << (bit % 8))]
            if not changed_bits or not set(changed_bits).issubset(bits):
                raise ValueError(f"{field_id} mutation escaped dispatch mask")
            modified = bytearray(state["raw"])
            target = state["target"]
            modified[target:target + BUNDLE_SIZE] = candidate
            start, end = state["chunk_start"], state["chunk_end"]
            modified[start + 16:start + 24] = highwayhash64(modified[start + 40:end]).to_bytes(8, "little")
            modified[start:start + 8] = highwayhash64(modified[start + 8:start + 40]).to_bytes(8, "little")
            checked_chunk(modified, start, end)
            changed_offsets = {i for i, (a, b) in enumerate(zip(state["raw"], modified)) if a != b}
            if changed_offsets - (allowed_hash_bytes | set(range(target, target + BUNDLE_SIZE))):
                raise ValueError(f"{field_id} mutation changed unexpected payload bytes")
            payload_start = state["payload_start"]
            wrapper = (state["wrapper"][:payload_start] + bytes(modified) +
                       state["wrapper"][payload_start + len(modified):])
            if len(wrapper) != len(state["wrapper"]) or read_payload(wrapper)[1] != bytes(modified):
                raise ValueError(f"{field_id} wrapper failed roundtrip")
            case_id = f"{field_id}_{value:0{max(2, (len(bits) + 3)//4)}x}"
            path = artifacts / f"{case_id}.pkl"
            path.write_bytes(wrapper)
            cases.append({"case_id": case_id, "field_id": field_id, "seed": case,
                          "value": value, "artifact": f"artifacts/{path.name}",
                          "wrapper_sha256": sha256(wrapper),
                          "bundle_hex": candidate.hex(), "changed_bits": changed_bits,
                          "changed_payload_offsets": sorted(changed_offsets),
                          "code_sha256": sha256(modified[state["image_start"]:state["image_end"]])})
    manifest = {"format_version": 1, "experiment": "VXC other-slot decoder signature survey",
                "scope": "one field edit per verified compiler bundle; no VXC immediate/vector-scalar opcode sweep",
                "local_decoder_version": "0.0.51", "device_seed_libtpu_version": "0.0.50",
                "source_summary_sha256": sha256((results / "summary.json").read_bytes()),
                "seed_code_sha256": SEEDS,
                "baseline_file_sha256": {str(path.relative_to(output)): sha256(path.read_bytes())
                                         for path in baseline_root.rglob("*") if path.is_file()},
                "fields": entries,
                "candidate_order": [case["case_id"] for case in cases], "cases": cases}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if report:
        print(json.dumps({"output": str(output), "fields": len(entries),
                          "candidates": len(cases),
                          "per_field": {entry["field_id"]: entry["values_generated"] for entry in entries}}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--results", type=Path,
                        help="existing 22-kernel campaign results directory")
    source.add_argument("--archive", type=Path,
                        help="existing bundle-campaign diagnostics.tgz containing results/")
    parser.add_argument("--output", type=Path, required=True,
                        help="new or empty directory for generated artifacts")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.archive:
        archive = args.archive.resolve()
        if not archive.is_file():
            parser.error(f"archive does not exist: {archive}")
        with tempfile.TemporaryDirectory(prefix="tilesift_campaign_source_") as directory:
            extracted = Path(directory)
            extract_results(archive, extracted)
            prepare(extracted / "results", output)
    else:
        results = args.results.resolve()
        if not (results / "summary.json").is_file():
            nested = results / "results"
            if (nested / "summary.json").is_file():
                results = nested
            else:
                parser.error(f"no campaign summary.json at {results}; pass the actual results directory "
                             "or use --archive /path/to/diagnostics-5.tgz")
        prepare(results, output)


if __name__ == "__main__":
    main()
