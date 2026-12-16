#!/usr/bin/env python3
"""Run the prepared VXC other-slot campaign with resumable diagnostics."""

import argparse
import datetime as dt
import fcntl
import hashlib
import html
import importlib.metadata
import json
import math
import os
import pickle
import platform
import re
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

from bundle_campaign_kernels import build_case
from prepare_other_slots import BUNDLE_SIZE, extract, read_payload, replace, sha256, checked_chunk


EVENT_PREFIX = "OTHER_SLOT_EVENT "
ROOT = Path(__file__).resolve().parent


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def emit(kind, **fields):
    print(EVENT_PREFIX + json.dumps({"kind": kind, "utc": utc_now(),
                                    "monotonic_ns": time.monotonic_ns(), **fields},
                                   sort_keys=True), flush=True)


def phase_start(case_id, name):
    emit("phase_start", case_id=case_id, phase=name)


def phase_done(case_id, name):
    emit("phase_done", case_id=case_id, phase=name)


def load_manifest(scan):
    raw = (scan / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if manifest.get("format_version") != 1:
        raise ValueError("unexpected other-slot manifest version")
    fields = {field["field_id"]: field for field in manifest["fields"]}
    cases = {case["case_id"]: case for case in manifest["cases"]}
    if len(fields) != 15 or len(cases) != len(manifest["cases"]):
        raise ValueError("missing or duplicate field/case entries")
    if set(manifest["candidate_order"]) != set(cases) or len(manifest["candidate_order"]) != len(cases):
        raise ValueError("candidate order does not cover unique cases")
    return manifest, fields, cases, sha256(raw)


def check_artifacts(scan, manifest, fields, cases):
    baseline_cache = {}
    for relative, expected_sha in manifest["baseline_file_sha256"].items():
        path = scan / relative
        if path.parent.parent != scan / "baselines" or sha256(path.read_bytes()) != expected_sha:
            raise ValueError(f"baseline file mismatch: {relative}")
    for seed, expected_code_sha in manifest["seed_code_sha256"].items():
        seed_dir = scan / "baselines" / seed
        wrapper = (seed_dir / "executable.pkl").read_bytes()
        _, payload = read_payload(wrapper)
        if not (seed_dir / "trees.pkl").is_file() or not list(seed_dir.glob("output_*.npy")):
            raise ValueError(f"{seed} baseline lacks trees or output arrays")
        field = next(f for f in fields.values() if f["seed"] == seed)
        if sha256(payload[field["image_start"]:field["image_end"]]) != expected_code_sha:
            raise ValueError(f"{seed} baseline code SHA-256 mismatch")
        baseline_cache[seed] = (wrapper, payload)
    for field in fields.values():
        bits = field["bit_positions"]
        if len(bits) != field["bit_width"] or len(set(bits)) != len(bits) or any(not 0 <= b < 512 for b in bits):
            raise ValueError(f"{field['field_id']} bit positions are invalid")
        wrapper, raw = baseline_cache[field["seed"]]
        if sha256(wrapper) != field["baseline_wrapper_sha256"]:
            raise ValueError(f"{field['field_id']} baseline wrapper SHA-256 mismatch")
        target = field["target"]
        original = raw[target:target + BUNDLE_SIZE]
        if original.hex() != field["baseline_bundle_hex"] or extract(original, bits) != field["baseline_value"]:
            raise ValueError(f"{field['field_id']} baseline bundle mismatch")
        checked_chunk(raw, field["chunk_start"], field["chunk_end"])
    for case in cases.values():
        field = fields[case["field_id"]]
        path = scan / case["artifact"]
        if path.parent != scan / "artifacts" or not re.fullmatch(r"[a-z0-9_]+\.pkl", path.name):
            raise ValueError(f"{case['case_id']} artifact path is invalid")
        wrapper = path.read_bytes()
        if sha256(wrapper) != case["wrapper_sha256"]:
            raise ValueError(f"{case['case_id']} wrapper SHA-256 mismatch")
        _, raw = read_payload(wrapper)
        checked_chunk(raw, field["chunk_start"], field["chunk_end"])
        original_raw = baseline_cache[field["seed"]][1]
        original_wrapper = baseline_cache[field["seed"]][0]
        payload_start = read_payload(original_wrapper)[0]
        if (wrapper[:payload_start] != original_wrapper[:payload_start] or
                wrapper[payload_start + len(raw):] != original_wrapper[payload_start + len(raw):]):
            raise ValueError(f"{case['case_id']} changed bytes outside BINBYTES payload")
        target = field["target"]
        bundle = raw[target:target + BUNDLE_SIZE]
        if (bundle.hex() != case["bundle_hex"] or
                bundle != replace(original_raw[target:target + BUNDLE_SIZE],
                                  field["bit_positions"], case["value"])):
            raise ValueError(f"{case['case_id']} candidate bundle mismatch")
        if sha256(raw[field["image_start"]:field["image_end"]]) != case["code_sha256"]:
            raise ValueError(f"{case['case_id']} code SHA-256 mismatch")
        changed = {i for i, (a, b) in enumerate(zip(original_raw, raw)) if a != b}
        if sorted(changed) != case["changed_payload_offsets"]:
            raise ValueError(f"{case['case_id']} unexpected payload changes")
        mask_offsets = {bit // 8 + target for bit in field["bit_positions"]}
        hashes = (set(range(field["chunk_start"], field["chunk_start"] + 8)) |
                  set(range(field["chunk_start"] + 16, field["chunk_start"] + 24)))
        if changed - (mask_offsets | hashes):
            raise ValueError(f"{case['case_id']} edit exceeds field and checksums")
    return {"status": "passed", "fields": len(fields), "artifacts": len(cases)}


def output_sample(array):
    def clean(value):
        item = value.item() if hasattr(value, "item") else value
        if isinstance(item, float) and not math.isfinite(item):
            return str(item)
        return item
    flat = array.reshape(-1)
    return {"first_four": [clean(v) for v in flat[:4]],
            "last_four": [clean(v) for v in flat[-4:]]}


def child(scan, output, case_id, attempt_id, role):
    manifest, fields, cases, _ = load_manifest(scan)
    if role == "candidate":
        if case_id not in cases:
            raise ValueError(f"unknown candidate {case_id}")
        seed = cases[case_id]["seed"]
        wrapper_path = scan / cases[case_id]["artifact"]
    elif role in ("canary", "seed"):
        seed = case_id
        wrapper_path = scan / "baselines" / seed / "executable.pkl"
    else:
        raise ValueError(f"unknown child role {role}")
    phase = "read_artifact"
    try:
        phase_start(case_id, phase)
        wrapper = wrapper_path.read_bytes()
        if role == "candidate" and sha256(wrapper) != cases[case_id]["wrapper_sha256"]:
            raise ValueError("candidate wrapper SHA-256 changed")
        phase_done(case_id, phase)

        phase = "jax_init"
        phase_start(case_id, phase)
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental import serialize_executable
        devices = jax.devices()
        if not any(getattr(device, "platform", None) == "tpu" for device in devices):
            raise RuntimeError("JAX sees no TPU")
        libtpu_version = importlib.metadata.version("libtpu")
        if jax.__version__ != "0.11.2" or libtpu_version != manifest["device_seed_libtpu_version"]:
            raise RuntimeError(f"seed runtime is JAX 0.11.2 / libtpu {manifest['device_seed_libtpu_version']}; "
                               f"found JAX {jax.__version__} / libtpu {libtpu_version}")
        _, args, reference, tolerance = build_case(seed, jax, jnp, np)
        emit("metadata", case_id=case_id, seed=seed, role=role,
             jax_version=jax.__version__, libtpu_version=libtpu_version,
             devices=[str(device) for device in devices], python=platform.python_version())
        phase_done(case_id, phase)

        phase = "load_trees"
        phase_start(case_id, phase)
        with (scan / "baselines" / seed / "trees.pkl").open("rb") as stream:
            in_tree, out_tree = pickle.load(stream)
        phase_done(case_id, phase)

        phase = "deserialize_and_load"
        phase_start(case_id, phase)
        executable = serialize_executable.deserialize_and_load(wrapper, in_tree, out_tree)
        phase_done(case_id, phase)

        phase = "execute_call"
        phase_start(case_id, phase)
        actual = executable(*(jax.device_put(np.asarray(arg)) for arg in args))
        phase_done(case_id, phase)

        phase = "readback"
        phase_start(case_id, phase)
        output_dir = output / "outputs" / attempt_id
        output_dir.mkdir(parents=True, exist_ok=False)
        leaves = jax.tree_util.tree_leaves(actual)
        baseline = scan / "baselines" / seed
        descriptions = []
        all_equal = True
        for index, leaf in enumerate(leaves):
            array = np.asarray(leaf)
            expected = np.load(baseline / f"output_{index}.npy", allow_pickle=False)
            matches = (array.dtype == expected.dtype and array.shape == expected.shape and
                       np.array_equal(array, expected, equal_nan=True))
            all_equal &= matches
            file = output_dir / f"output_{index}.npy"
            np.save(file, array, allow_pickle=False)
            raw = array.tobytes()
            desc = {"index": index, "file": str(file.relative_to(output)),
                    "dtype": str(array.dtype), "shape": list(array.shape),
                    "raw_sha256": sha256(raw), "matches_baseline": bool(matches),
                    **output_sample(array)}
            if (array.shape == expected.shape and np.issubdtype(array.dtype, np.number)
                    and np.issubdtype(expected.dtype, np.number)):
                difference = np.abs(array.astype(np.float64) - expected.astype(np.float64))
                finite = difference[np.isfinite(difference)]
                desc["max_finite_abs_difference"] = float(np.max(finite)) if finite.size else None
                desc["different_element_count"] = int(np.count_nonzero(~np.isclose(
                    array, expected, rtol=0, atol=0, equal_nan=True)))
            descriptions.append(desc)
        if len(list(baseline.glob("output_*.npy"))) != len(leaves):
            all_equal = False
        reference_check = "not_supplied"
        if role != "candidate" and reference is not None:
            wants = jax.tree_util.tree_leaves(reference)
            try:
                if len(wants) != len(leaves):
                    raise AssertionError("reference leaf count mismatch")
                for got, want in zip(leaves, wants):
                    np.testing.assert_allclose(np.asarray(got), np.asarray(want),
                                               rtol=tolerance, atol=tolerance)
                reference_check = "passed"
            except AssertionError as exc:
                reference_check = "mismatch:" + str(exc)[:500]
        phase_done(case_id, phase)
        outcome = "baseline_output" if all_equal else "different_output"
        if role != "candidate" and (not all_equal or reference_check.startswith("mismatch:")):
            outcome = "baseline_failed"
        emit("result", case_id=case_id, seed=seed, role=role, outcome=outcome,
             reference_check=reference_check, outputs=descriptions)
    except Exception as exc:
        emit("error", case_id=case_id, seed=seed, role=role, phase=phase,
             error_type=type(exc).__name__, error_message=str(exc))
        traceback.print_exc()
        raise SystemExit(1)


def append_journal(path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_journal(path):
    if not path.exists():
        return []
    rows = []
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"malformed journal line {line_number}") from exc
    return rows


def log_events(path):
    events = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(EVENT_PREFIX):
            try:
                events.append(json.loads(line[len(EVENT_PREFIX):]))
            except json.JSONDecodeError:
                pass
    return events


def recover_orphan_attempts(output, journal):
    """Keep completed child evidence if the parent stopped before journaling it."""
    rows = read_journal(journal)
    starts = [row for row in rows if row.get("kind") == "start"]
    recorded = {row["attempt_id"] for row in rows if row.get("kind") == "attempt"}
    recovered = 0
    for start in starts:
        attempt_id = start["attempt_id"]
        if attempt_id in recorded:
            continue
        stdout = output / "logs" / f"{attempt_id}.stdout.txt"
        stderr = output / "logs" / f"{attempt_id}.stderr.txt"
        if not stdout.is_file() or not stderr.is_file():
            continue
        events = log_events(stdout)
        result = next((e for e in reversed(events) if e.get("kind") == "result"), None)
        error = next((e for e in reversed(events) if e.get("kind") == "error"), None)
        terminal = result if result is not None else error
        if terminal is None or terminal.get("case_id") != start["case_id"]:
            continue
        if result is not None:
            try:
                import numpy as np
                for desc in result["outputs"]:
                    path = output / desc["file"]
                    if path.parent != output / "outputs" / attempt_id:
                        raise ValueError("output path escaped attempt directory")
                    array = np.load(path, allow_pickle=False)
                    if sha256(array.tobytes()) != desc["raw_sha256"]:
                        raise ValueError("output SHA-256 mismatch")
            except (KeyError, OSError, ValueError):
                continue
        last_phase = next((e.get("phase") for e in reversed(events)
                           if e.get("kind") == "phase_start"), None)
        row = {"kind": "attempt", "utc": terminal.get("utc", utc_now()),
               "attempt_id": attempt_id, "role": start["role"],
               "case_id": start["case_id"], "outcome": result["outcome"] if result else "error",
               "return_code": None, "timed_out": False, "interrupted": False,
               "timeout_seconds": None, "elapsed_seconds": None,
               "last_phase": last_phase, "result": result, "error": error,
               "stdout_log": str(stdout.relative_to(output)),
               "stderr_log": str(stderr.relative_to(output)),
               "stdout_sha256": sha256(stdout.read_bytes()),
               "stderr_sha256": sha256(stderr.read_bytes()),
               "stdout_tail": stdout.read_text(errors="replace")[-4000:],
               "stderr_tail": stderr.read_text(errors="replace")[-4000:],
               "recovered_from_logs": True}
        append_journal(journal, row)
        recorded.add(attempt_id)
        recovered += 1
    return recovered


def run_one(scan, output, journal, role, case_id, timeout):
    attempt_id = f"{time.time_ns()}_{role}_{case_id}"
    logs = output / "logs"
    logs.mkdir(exist_ok=True)
    stdout_path = logs / f"{attempt_id}.stdout.txt"
    stderr_path = logs / f"{attempt_id}.stderr.txt"
    append_journal(journal, {"kind": "start", "utc": utc_now(), "attempt_id": attempt_id,
                             "role": role, "case_id": case_id})
    started = time.monotonic()
    timed_out = False
    interrupted = False
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                    "--child", case_id, "--child-role", role,
                                    "--attempt-id", attempt_id, "--scan-dir", str(scan),
                                    "--output-dir", str(output)], cwd=ROOT,
                                   stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            return_code = process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            interrupted = isinstance(exc, KeyboardInterrupt)
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return_code = process.wait(timeout=15)
    events = log_events(stdout_path)
    last_phase = next((e.get("phase") for e in reversed(events)
                       if e.get("kind") == "phase_start"), None)
    result = next((e for e in reversed(events) if e.get("kind") == "result"), None)
    error = next((e for e in reversed(events) if e.get("kind") == "error"), None)
    if timed_out:
        outcome = "timeout"
    elif interrupted:
        outcome = "interrupted"
    elif result is not None and return_code == 0:
        outcome = result["outcome"]
    elif error is not None:
        outcome = "error"
    else:
        outcome = "process_exit"
    row = {"kind": "attempt", "utc": utc_now(), "attempt_id": attempt_id,
           "role": role, "case_id": case_id, "outcome": outcome,
           "return_code": return_code, "timed_out": timed_out, "interrupted": interrupted,
           "timeout_seconds": timeout, "elapsed_seconds": round(time.monotonic() - started, 3),
           "last_phase": last_phase, "result": result, "error": error,
           "stdout_log": str(stdout_path.relative_to(output)),
           "stderr_log": str(stderr_path.relative_to(output)),
           "stdout_sha256": sha256(stdout_path.read_bytes()),
           "stderr_sha256": sha256(stderr_path.read_bytes()),
           "stdout_tail": stdout_path.read_text(errors="replace")[-4000:],
           "stderr_tail": stderr_path.read_text(errors="replace")[-4000:]}
    append_journal(journal, row)
    print(json.dumps({k: row[k] for k in ("role", "case_id", "outcome", "last_phase",
                                      "elapsed_seconds")}), flush=True)
    return row


def summarize(manifest, rows):
    attempts = [row for row in rows if row.get("kind") == "attempt"]
    latest = {row["case_id"]: row for row in attempts if row["role"] == "candidate"}
    counts = {}
    by_field = {}
    case_lookup = {case["case_id"]: case for case in manifest["cases"]}
    for case_id, row in latest.items():
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
        field = case_lookup[case_id]["field_id"]
        by_field.setdefault(field, {})[str(case_lookup[case_id]["value"])] = row
    starts = {row["attempt_id"]: row for row in rows if row.get("kind") == "start"}
    completed = {row["attempt_id"] for row in attempts}
    return {"updated_utc": utc_now(), "experiment": manifest["experiment"],
            "completed_candidates": len(latest), "total_candidates": len(manifest["cases"]),
            "outcome_counts": counts, "by_field": by_field,
            "canaries": [row for row in attempts if row["role"] == "canary"],
            "seed_preflights": [row for row in attempts if row["role"] == "seed"],
            "recovered_attempts": [row["attempt_id"] for row in attempts
                                   if row.get("recovered_from_logs")],
            "incomplete_starts": [row for aid, row in starts.items() if aid not in completed]}


def render_html(manifest, summary):
    colors = {"untried": "#c8d0d7", "baseline_output": "#45a675",
              "different_output": "#517ddd", "error": "#e7a845", "timeout": "#db6767",
              "process_exit": "#ab7acc", "interrupted": "#7c8990", "baseline_failed": "#d94b4b"}
    sections = []
    cases = {case["case_id"]: case for case in manifest["cases"]}
    for field in manifest["fields"]:
        field_id = field["field_id"]
        values = summary["by_field"].get(field_id, {})
        emitted = {int(value) for value in field.get("raw_corpus_value_counts", {})}
        cells = []
        for case_id in manifest["candidate_order"]:
            case = cases[case_id]
            if case["field_id"] != field_id:
                continue
            value = case["value"]
            row = values.get(str(value))
            state = row["outcome"] if row else "untried"
            detail = f"{field_id} 0x{value:x}: {state}"
            if row:
                detail += f"; phase={row.get('last_phase')}; elapsed={row.get('elapsed_seconds')}s"
                if row.get("error"):
                    detail += f"; {row['error'].get('error_type')}: {row['error'].get('error_message')}"
            border = "2px solid #233b57" if value in emitted else "2px dashed #d75d36"
            cells.append(f'<span class="tile" style="background:{colors.get(state, "#888")};border:{border}" '
                         f'title="{html.escape(detail, quote=True)}">{value:0{max(2, (field["bit_width"]+3)//4)}x}'
                         f'<small>{html.escape(state)}</small></span>')
        sections.append(f'<section><h2>{html.escape(field_id)}</h2><p>Seed: {html.escape(field["seed"])}; '
                        f'bundle {html.escape(field["bundle_label"])}; baseline signature '
                        f'0x{field["baseline_value"]:x}; {len(cells)} variants.</p>'
                        f'<div class="grid">{"".join(cells)}</div></section>')
    legend = " ".join(f'<span><i style="background:{color}"></i>{html.escape(name)}</span>'
                      for name, color in colors.items())
    return ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
            "<meta http-equiv=\"refresh\" content=\"30\"><title>TileSift other-slot campaign</title>"
            "<style>body{font:15px system-ui;margin:2rem;max-width:1200px;color:#172632}"
            ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(58px,1fr));gap:5px}"
            ".tile{border-radius:5px;padding:6px 3px;text-align:center;font:600 13px monospace}"
            ".tile small{display:block;font:10px system-ui;overflow:hidden;white-space:nowrap}"
            ".legend{display:flex;flex-wrap:wrap;gap:12px;margin:1rem 0}"
            ".legend span{display:flex;align-items:center;gap:4px}.legend i{width:13px;height:13px;display:inline-block}"
            "section{margin:2rem 0}section p{margin:.3rem 0 .8rem}</style>"
            "<h1>TileSift other-slot campaign</h1>"
            "<p>Each tile changes one decoder signature in one compiler-generated bundle."
            " A matching output does not establish a no-op; errors and timeouts do not establish an invalid encoding."
            " Solid borders mark byte patterns emitted somewhere in the corpus, including idle slots;"
            " dashed borders mark patterns absent from those code images."
            " This page refreshes every 30 seconds.</p>"
            f"<p>{summary['completed_candidates']} / {summary['total_candidates']} candidates completed."
            f" Last update: {html.escape(summary['updated_utc'])}.</p>"
            f'<div class="legend">{legend}</div>{"".join(sections)}'
            "<p>See summary.json, journal.jsonl, outputs, and logs for exact observations.</p></html>")


def write_reports(output, manifest, journal):
    summary = summarize(manifest, read_journal(journal))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "index.html").write_text(render_html(manifest, summary))
    return summary


def archive_reports(scan, output, summary):
    target = output / "diagnostics.tgz"
    temporary = output / "diagnostics.tgz.tmp"
    attempted = {row["case_id"] for field in summary["by_field"].values() for row in field.values()}
    attempted.update(row["case_id"] for row in summary["incomplete_starts"]
                     if row.get("role") == "candidate")
    with tarfile.open(temporary, "w:gz") as archive:
        for path in (scan / "manifest.json", output / "run_info.json", output / "journal.jsonl",
                     output / "summary.json", output / "index.html"):
            if path.exists():
                arc = Path("scan") / path.relative_to(scan) if path.is_relative_to(scan) else Path("results") / path.relative_to(output)
                archive.add(path, arcname=arc)
        for subdir in ("logs", "outputs"):
            directory = output / subdir
            if directory.exists():
                for path in directory.rglob("*"):
                    if path.is_file():
                        archive.add(path, arcname=Path("results") / path.relative_to(output))
        for case_id in attempted:
            path = scan / "artifacts" / f"{case_id}.pkl"
            if path.exists():
                archive.add(path, arcname=Path("scan") / path.relative_to(scan))
        for seed_dir in (scan / "baselines").iterdir():
            if seed_dir.is_dir():
                for path in seed_dir.iterdir():
                    if path.is_file():
                        archive.add(path, arcname=Path("scan") / path.relative_to(scan))
    os.replace(temporary, target)


def parent(args):
    scan = args.scan_dir.resolve()
    output = args.output_dir.resolve()
    manifest, fields, cases, manifest_sha = load_manifest(scan)
    validation = check_artifacts(scan, manifest, fields, cases)
    if args.validate_only:
        print(json.dumps({"manifest_sha256": manifest_sha, **validation}))
        return
    output.mkdir(parents=True, exist_ok=True)
    info_path = output / "run_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        if info["manifest_sha256"] != manifest_sha:
            raise ValueError("output directory belongs to a different manifest")
    else:
        info = {"started_utc": utc_now(), "manifest_sha256": manifest_sha,
                "host": platform.platform(), "python": platform.python_version(),
                "validation": validation, "timeout_seconds": args.timeout,
                "continue_after_timeout": args.continue_after_timeout}
        info_path.write_text(json.dumps(info, indent=2) + "\n")
    journal = output / "journal.jsonl"
    recovered = recover_orphan_attempts(output, journal)
    if recovered:
        print(json.dumps({"recovered_attempts_from_logs": recovered}), flush=True)
    rows = read_journal(journal)
    done = {row["case_id"] for row in rows
            if row.get("kind") == "attempt" and row.get("role") == "candidate"}
    selected_fields = set(args.fields.split(",")) if args.fields else set(fields)
    unknown = selected_fields - set(fields)
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    pending = [cases[case_id] for case_id in manifest["candidate_order"]
               if case_id not in done and cases[case_id]["field_id"] in selected_fields]
    if args.max_cases is not None:
        pending = pending[:args.max_cases]
    stop_reason = None
    try:
        canary = run_one(scan, output, journal, "canary", "add1", args.timeout)
        write_reports(output, manifest, journal)
        if canary["outcome"] != "baseline_output":
            stop_reason = "initial_canary_failed"
        else:
            for seed in sorted({case["seed"] for case in pending}):
                preflight = run_one(scan, output, journal, "seed", seed, args.timeout)
                write_reports(output, manifest, journal)
                if preflight["outcome"] != "baseline_output":
                    stop_reason = f"seed_preflight_failed_{seed}"
                    break
        if stop_reason is None:
            for index, case in enumerate(pending, 1):
                candidate = run_one(scan, output, journal, "candidate", case["case_id"], args.timeout)
                summary = write_reports(output, manifest, journal)
                canary = run_one(scan, output, journal, "canary", "add1", args.timeout)
                summary = write_reports(output, manifest, journal)
                if index % 10 == 0 or candidate["outcome"] not in ("baseline_output", "different_output"):
                    archive_reports(scan, output, summary)
                if canary["outcome"] != "baseline_output":
                    stop_reason = f"canary_failed_after_{case['case_id']}"
                    break
                if candidate["outcome"] == "interrupted":
                    stop_reason = f"interrupted_after_{case['case_id']}"
                    break
                if candidate["outcome"] in ("timeout", "process_exit") and not args.continue_after_timeout:
                    stop_reason = f"stopped_after_{candidate['outcome']}_{case['case_id']}"
                    break
    except KeyboardInterrupt:
        stop_reason = "interrupted_by_user"
    finally:
        summary = write_reports(output, manifest, journal)
        summary["stop_reason"] = stop_reason
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        archive_reports(scan, output, summary)
    print(json.dumps({"completed_candidates": summary["completed_candidates"],
                      "total_candidates": summary["total_candidates"],
                      "stop_reason": stop_reason, "diagnostics": str(output / "diagnostics.tgz"),
                      "visualization": str(output / "index.html")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-cases", type=int,
                        help="optional limit; default runs every pending candidate")
    parser.add_argument("--fields", help="optional comma-separated field IDs")
    parser.add_argument("--timeout", type=int, default=300,
                        help="seconds per child process, default 300")
    parser.add_argument("--continue-after-timeout", action="store_true",
                        help="continue after timeout/process exit if the following canary passes")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--child-role", choices=("candidate", "canary", "seed"), help=argparse.SUPPRESS)
    parser.add_argument("--attempt-id", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = args.scan_dir.resolve().parent / "other_slot_results"
    if not 5 <= args.timeout <= 3600 or (args.max_cases is not None and args.max_cases < 1):
        parser.error("timeout must be 5..3600 and max-cases must be positive")
    if args.child:
        if not args.child_role or not args.attempt_id:
            parser.error("child role and attempt ID are required")
        child(args.scan_dir.resolve(), args.output_dir.resolve(), args.child,
              args.attempt_id, args.child_role)
    else:
        if args.validate_only:
            parent(args)
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            with (args.output_dir / ".run.lock").open("a+") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise RuntimeError("another TileSift other-slot run is using this output directory") from exc
                parent(args)


if __name__ == "__main__":
    main()
