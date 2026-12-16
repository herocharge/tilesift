#!/usr/bin/env python3
"""Rebuild a TileSift coverage report from a diagnostics archive without JAX."""

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath

from run_bundle_campaign import (assembly_inventory, code_slot_inventory,
                                 read_journal, render_html, summarize, utc_now)


def extract_results(archive_path, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    copied = 0
    total_bytes = 0
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or ".." in name.parts or not name.parts
                    or name.parts[0] != "results" or not member.isfile()):
                continue
            if member.size > 20_000_000 or total_bytes + member.size > 200_000_000:
                raise ValueError("archive result files exceed reanalysis size limits")
            target = output.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
            copied += 1
            total_bytes += member.size
    return copied


def reanalyze(archive_path, output):
    count = extract_results(archive_path, output)
    results = output / "results"
    old_summary = results / "summary.json"
    if not old_summary.is_file():
        raise ValueError("archive contains no results/summary.json")
    old_summary.rename(results / "archived_summary.json")
    old_index = results / "index.html"
    if old_index.is_file():
        old_index.rename(results / "archived_index.html")
    previous = json.loads((results / "archived_summary.json").read_text())
    rows = read_journal(results / "journal.jsonl")
    latest = {row["case_id"]: row["attempt_id"] for row in rows
              if row.get("kind") == "attempt" and row.get("role") == "case"}
    for row in rows:
        if row.get("kind") != "attempt" or row.get("role") != "case":
            continue
        old_inventory = row.get("assembly") or {}
        inventory = assembly_inventory(results / "dumps" / row["attempt_id"])
        if old_inventory.get("dump_file_count", 0) > inventory["dump_file_count"]:
            inventory["original_dump_file_count"] = old_inventory["dump_file_count"]
        row["assembly"] = inventory
        if latest[row["case_id"]] == row["attempt_id"]:
            row["code_slots"] = code_slot_inventory(
                results / "seeds" / row["case_id"] / "executable.pkl")
    report = summarize(rows, previous.get("stopped_reason"))
    report["reanalysis"] = {"utc": utc_now(),
                             "source_archive": str(archive_path),
                             "source_archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                             "extracted_result_files": count,
                             "original_report": "archived_summary.json"}
    (results / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (results / "index.html").write_text(render_html(report))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="new empty directory for extracted results and revised report")
    args = parser.parse_args()
    report = reanalyze(args.archive.resolve(), args.output.resolve())
    print(json.dumps({"cases": report["completed_cases"],
                      "unobserved_families": report["unobserved_families"],
                      "report": str(args.output.resolve() / "results" / "index.html")},
                     indent=2))


if __name__ == "__main__":
    main()
