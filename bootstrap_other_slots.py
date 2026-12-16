#!/usr/bin/env python3
"""Capture the three TPU seeds needed by the other-slot scan, then prepare it.

This command works on a fresh TPU VM with only the TileSift source checkout.
It reuses the bundle-campaign child worker, compiler dump, and canary, and
keeps captured executables and generated variants outside the Git checkout.
"""

import argparse
import importlib.metadata
import json
import os
import platform
import tempfile
from pathlib import Path

from prepare_other_slots import SEEDS, prepare
from run_bundle_campaign import (ROOT, archive_reports, read_journal, run_one,
                                 sha256, utc_now, write_reports)
from run_other_slots_on_tpu import check_artifacts, load_manifest


SEED_CASES = ("add1", "four_way_alu", "matmul_int8")


def completed_seed(rows, results, case_id):
    for row in reversed(rows):
        if (row.get("kind") != "attempt" or row.get("role") != "case" or
                row.get("case_id") != case_id or row.get("outcome") != "passed"):
            continue
        seed = results / "seeds" / case_id
        dump = results / "dumps" / row["attempt_id"]
        if ((seed / "executable.pkl").is_file() and (seed / "trees.pkl").is_file()
                and list(seed.glob("output_*.npy"))
                and list(dump.rglob("*TLP-86-assembly.txt"))):
            return True
    return False


def save_capture_state(results, journal, stop_reason=None):
    summary = write_reports(results, read_journal(journal), stop_reason)
    archive_reports(results)
    return summary


def capture_seeds(results, timeout):
    results.mkdir(parents=True, exist_ok=True)
    info_path = results / "run_info.json"
    if not info_path.exists():
        info = {"experiment": "TileSift other-slot seed capture",
                "started_utc": utc_now(), "host": platform.platform(),
                "python": platform.python_version(), "seed_cases": SEED_CASES,
                "timeout_seconds": timeout,
                "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in
                                  ("run_bundle_campaign.py", "bundle_campaign_kernels.py")}}
        info_path.write_text(json.dumps(info, indent=2) + "\n")
    else:
        info = json.loads(info_path.read_text())
        if info.get("seed_cases") != list(SEED_CASES):
            raise ValueError("existing capture directory belongs to a different seed roster")
    journal = results / "journal.jsonl"
    for case_id in SEED_CASES:
        if not completed_seed(read_journal(journal), results, case_id):
            row = run_one(case_id, "case", results, timeout, journal)
            save_capture_state(results, journal)
            if row["outcome"] != "passed":
                raise RuntimeError(f"seed {case_id} ended as {row['outcome']}; "
                                   f"see {results / 'diagnostics.tgz'}")
            images = (row.get("code_slots") or {}).get("images", [])
            if not images or images[0]["sha256"] != SEEDS[case_id]:
                found = images[0]["sha256"] if images else "no VXC image"
                raise RuntimeError(f"seed {case_id} emitted code SHA-256 {found}, "
                                   f"expected {SEEDS[case_id]}; see {results / 'diagnostics.tgz'}")
        canary = run_one("canary", "canary", results, timeout, journal)
        save_capture_state(results, journal)
        if canary["outcome"] != "passed":
            raise RuntimeError(f"canary failed after {case_id}; see {results / 'diagnostics.tgz'}")
    if not all(completed_seed(read_journal(journal), results, case) for case in SEED_CASES):
        raise RuntimeError("one or more captured seed files or assembly dumps are missing")
    return results


def prepare_atomically(results, scan):
    scan.parent.mkdir(parents=True, exist_ok=True)
    if scan.exists():
        if not (scan / "manifest.json").is_file():
            raise ValueError(f"scan directory exists but has no manifest: {scan}")
        manifest, fields, cases, _ = load_manifest(scan)
        validation = check_artifacts(scan, manifest, fields, cases)
        print(json.dumps({"scan": str(scan), "status": "already_prepared",
                          "validation": validation}))
        return validation
    with tempfile.TemporaryDirectory(prefix=f".{scan.name}.building_", dir=scan.parent) as directory:
        temporary = Path(directory) / "scan"
        prepare(results, temporary, report=False)
        manifest, fields, cases, _ = load_manifest(temporary)
        validation = check_artifacts(temporary, manifest, fields, cases)
        os.replace(temporary, scan)
        print(json.dumps({"scan": str(scan), "status": "prepared",
                          "validation": validation}))
        return validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=ROOT.parent / "tilesift_other_slot_seed_capture")
    parser.add_argument("--scan-dir", type=Path,
                        default=ROOT.parent / "tilesift_other_slot_scan")
    parser.add_argument("--timeout", type=int, default=300,
                        help="seconds per seed or canary process; default 300")
    args = parser.parse_args()
    if not 30 <= args.timeout <= 3600:
        parser.error("--timeout must be 30..3600 seconds")
    results = args.results_dir.resolve()
    scan = args.scan_dir.resolve()
    if results == scan or results in scan.parents or scan in results.parents:
        parser.error("capture and scan directories must be separate")
    try:
        jax_version = importlib.metadata.version("jax")
        libtpu_version = importlib.metadata.version("libtpu")
    except importlib.metadata.PackageNotFoundError as exc:
        parser.error(f"missing TPU runtime package: {exc.name}")
    if jax_version != "0.11.2" or libtpu_version != "0.0.50":
        parser.error(f"this seed capture requires JAX 0.11.2 and libtpu 0.0.50; "
                     f"found JAX {jax_version} and libtpu {libtpu_version}")
    capture_seeds(results, args.timeout)
    prepare_atomically(results, scan)
    print(json.dumps({"capture": str(results), "scan": str(scan),
                      "next": f"python3 run_other_slots_on_tpu.py --scan-dir {scan} "
                              f"--output-dir {scan.parent / 'tilesift_other_slot_results'} "
                              "--timeout 300 --continue-after-timeout"}))


if __name__ == "__main__":
    main()
