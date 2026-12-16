#!/usr/bin/env python3
"""Run a bounded Viperfish VALU0 scan and preserve evidence after each case.

Default: eight candidates, each in a fresh process, with a known-good canary
between candidates. Select a range with --opcodes. Resume by rerunning.
The report archive contains the manifest, journal, logs, and unusual images.
"""

import argparse
import base64
import datetime as dt
import hashlib
import html
import importlib.metadata
import json
import math
import os
import pickle
import pickletools
import platform
import re
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

from riegeli_highwayhash import verify_chunk


ROOT = Path(__file__).resolve().parent
SCAN = ROOT / "vf_alu0_scan_0.0.50"
MANIFEST = SCAN / "manifest.json"
EVENT_PREFIX = "VF_SCAN_EVENT "
CHUNK_START = 0x155
CODE_START, CODE_END = 0x216, 0x8816
BUNDLE_SIZE = 64
# Opcode dispatch names recovered from the local libtpu 0.0.51 decoder.
# Device observations use libtpu 0.0.50; names are annotations, not proof of
# complete semantics in the fixed x+1 program.
KNOWN_OPCODE_NAMES = {
    0x00: "vector_floor",
    0x01: "unpack_bf16_sublanes_0_3",
    0x02: "no decoder match for fixed encoding",
    0x03: "vector_integer_add",
    0x04: "vector_integer_subtract",
    0x05: "vector_integer_multiply",
    0x06: "vector_bitwise_and",
    0x07: "vector_bitwise_or",
    0x08: "vector_bitwise_xor",
    0x09: "vector_logical_shift_left",
    0x0a: "vector_logical_shift_right",
    0x0b: "vector_arithmetic_shift_right",
    0x0c: "vector_float_add",
    0x0d: "vector_float_subtract",
    0x0e: "vector_float_multiply",
    0x0f: "vector_float_max",
    0x10: "vector_float_min",
    0x11: "vector_relux",
    0x12: "vector_clamp",
    0x13: "vector_convert_f32_to_bf8_stochastic",
    0x14: "vector_convert_f32_to_bf16_stochastic",
    0x15: "vector_convert_f32_to_hf16_stochastic",
    0x16: "vector_move",
    0x17: "sublane_rotate",
    0x18: "sublane_permute",
    0x19: "vector_convert_f32_to_if8_stochastic",
    0x1a: "no decoder match for fixed encoding",
    0x1b: "pack_bf16_interleaved",
    0x1c: "pack_16_bit_bitfield_interleaved",
    0x1d: "pack_bf16_compressed",
    0x1e: "pack_16_bit_bitfield_compressed",
    0x1f: "pack_8_bit_bitfield_compressed",
    0x20: "pack_4_bit_bitfield_compressed",
    0x21: "pack_2_bit_bitfield_compressed",
    0x22: "pack_1_bit_bitfield_compressed",
    0x23: "no decoder match for fixed encoding",
    0x24: "no decoder match for fixed encoding",
    0x38: "pack_8_bit_bitfield_interleaved",
    0x39: "pack_4_bit_bitfield_interleaved",
}
KNOWN_OPCODE_NAMES.update({value: "no decoder match for fixed encoding"
                           for value in range(0x3a, 0x4a)})
KNOWN_OPCODE_NAMES.update({0x60 + index: f"vector_select_vmsk{index}"
                           for index in range(16)})
KNOWN_OPCODE_NAMES.update({0x70 + index: f"vector_select_not_vmsk{index}"
                           for index in range(16)})


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def emit(kind, **fields):
    print(EVENT_PREFIX + json.dumps({"kind": kind, "utc": utc_now(),
                                    "monotonic_ns": time.monotonic_ns(), **fields},
                                    sort_keys=True), flush=True)


def read_payload(wrapper):
    found = [(arg, pos) for op, arg, pos in pickletools.genops(wrapper)
             if op.name == "BINBYTES"]
    if len(found) != 1:
        raise ValueError("expected one BINBYTES payload")
    raw, opcode_pos = found[0]
    if wrapper[opcode_pos + 5:opcode_pos + 5 + len(raw)] != raw:
        raise ValueError("pickle payload offset mismatch")
    return raw


def load_manifest():
    data = MANIFEST.read_bytes()
    manifest = json.loads(data)
    if manifest.get("format_version") not in (1, 2) or manifest.get("opcode_bit") != 299:
        raise ValueError("unexpected scan manifest format")
    if len(manifest["cases"]) != 128 or len({c["opcode"] for c in manifest["cases"]}) != 128:
        raise ValueError("expected 128 unique opcode artifacts")
    if sorted(manifest["candidate_order"]) != list(range(128)):
        raise ValueError("candidate order is not a 7-bit census")
    if any(case["case_id"] != f"op_{case['opcode']:02x}" for case in manifest["cases"]):
        raise ValueError("case IDs differ from opcode values")
    return manifest, sha256(data)


def parse_opcode_selection(spec):
    if not spec:
        return None
    selected = set()
    for part in spec.split(","):
        part = part.strip().lower()
        pieces = part.split("-", 1)
        try:
            first = int(pieces[0], 0)
            last = int(pieces[1], 0) if len(pieces) == 2 else first
        except ValueError as exc:
            raise ValueError(f"invalid opcode selection: {part!r}") from exc
        if not 0 <= first <= last <= 127:
            raise ValueError(f"opcode selection outside 0..127: {part!r}")
        selected.update(range(first, last + 1))
    if not selected:
        raise ValueError("opcode selection is empty")
    return selected


def check_artifacts(manifest):
    trees = (SCAN / "trees.pkl").read_bytes()
    if sha256(trees) != manifest["trees_sha256"]:
        raise ValueError("trees.pkl SHA-256 mismatch")
    baseline_bundle = bytes.fromhex(manifest["baseline_bundle_hex"])
    if len(baseline_bundle) != BUNDLE_SIZE:
        raise ValueError("baseline bundle size mismatch")
    mask = ((1 << manifest["opcode_width"]) - 1) << manifest["opcode_bit"]
    baseline_case = next(case for case in manifest["cases"] if case["opcode"] == 12)
    if baseline_case["pickle_sha256"] != manifest["baseline_pickle_sha256"]:
        raise ValueError("baseline artifact and manifest disagree")
    chunk_start = manifest.get("chunk_start", CHUNK_START)
    chunk_end = manifest.get("chunk_end", 0x8856)
    code_start = manifest.get("code_start", CODE_START)
    code_end = manifest.get("code_end", CODE_END)
    if not (0 <= chunk_start < code_start < code_end <= chunk_end):
        raise ValueError("manifest has invalid image offsets")
    target = code_start + manifest["bundle_index"] * BUNDLE_SIZE
    for case in manifest["cases"]:
        path = SCAN / case["artifact"]
        if path.parent != SCAN / "artifacts":
            raise ValueError("artifact path escapes the scan directory")
        wrapper = path.read_bytes()
        if sha256(wrapper) != case["pickle_sha256"]:
            raise ValueError(f"{case['case_id']} wrapper SHA-256 mismatch")
        raw = read_payload(wrapper)
        check = verify_chunk(raw, chunk_start)
        if check["end"] != chunk_end or not check["header_valid"] or not check["data_valid"]:
            raise ValueError(f"{case['case_id']} Riegeli checksum mismatch")
        if sha256(raw[code_start:code_end]) != case["code_sha256"]:
            raise ValueError(f"{case['case_id']} code SHA-256 mismatch")
        bundle = raw[target:target + BUNDLE_SIZE]
        if bundle.hex() != case["bundle_hex"]:
            raise ValueError(f"{case['case_id']} bundle differs from manifest")
        before = int.from_bytes(baseline_bundle, "little")
        after = int.from_bytes(bundle, "little")
        if (before & ~mask) != (after & ~mask):
            raise ValueError(f"{case['case_id']} non-opcode bundle bits changed")
        if ((after & mask) >> manifest["opcode_bit"]) != case["opcode"]:
            raise ValueError(f"{case['case_id']} opcode field mismatch")
    return {"status": "passed", "artifacts": len(manifest["cases"]),
            "trees_sha256": manifest["trees_sha256"]}


def child(case_id):
    manifest, _ = load_manifest()
    lookup = {case["case_id"]: case for case in manifest["cases"]}
    if case_id not in lookup:
        raise ValueError("unknown case ID")
    case = lookup[case_id]
    phase = "read_artifact"
    try:
        emit("phase_start", case_id=case_id, phase=phase)
        wrapper = (SCAN / case["artifact"]).read_bytes()
        if sha256(wrapper) != case["pickle_sha256"]:
            raise ValueError("artifact SHA-256 mismatch")
        emit("phase_done", case_id=case_id, phase=phase)

        phase = "jax_import_and_device_init"
        emit("phase_start", case_id=case_id, phase=phase)
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental import serialize_executable
        devices = jax.devices()
        if not any(getattr(d, "platform", None) == "tpu" for d in devices):
            raise RuntimeError("No TPU device is visible to JAX")
        x = jnp.arange(128, dtype=jnp.float32)
        metadata = {
            "jax_version": jax.__version__,
            "libtpu_version": importlib.metadata.version("libtpu"),
            "devices": [{"name": str(d), "kind": getattr(d, "device_kind", None),
                         "platform": getattr(d, "platform", None)} for d in devices],
            "python_version": platform.python_version(),
        }
        emit("device_metadata", case_id=case_id, **metadata)
        emit("phase_done", case_id=case_id, phase=phase)

        phase = "load_trees"
        emit("phase_start", case_id=case_id, phase=phase)
        with (SCAN / "trees.pkl").open("rb") as stream:
            in_tree, out_tree = pickle.load(stream)
        emit("phase_done", case_id=case_id, phase=phase)

        phase = "deserialize_and_load"
        emit("phase_start", case_id=case_id, phase=phase)
        loaded = serialize_executable.deserialize_and_load(wrapper, in_tree, out_tree)
        emit("phase_done", case_id=case_id, phase=phase)

        phase = "execute_call"
        emit("phase_start", case_id=case_id, phase=phase)
        output = loaded(x)
        emit("phase_done", case_id=case_id, phase=phase)

        phase = "readback"
        emit("phase_start", case_id=case_id, phase=phase)
        actual = np.asarray(output)
        expected = np.arange(128, dtype=np.float32) + 1.0
        raw = actual.tobytes()
        matches = actual.shape == expected.shape and np.array_equal(actual, expected)

        def sample(value):
            item = value.item() if hasattr(value, "item") else value
            if isinstance(item, complex):
                return {"real": sample(item.real), "imag": sample(item.imag)}
            if isinstance(item, float) and not math.isfinite(item):
                return str(item)
            return item

        details = {
            "case_id": case_id,
            "opcode": case["opcode"],
            "outcome": "x_plus_one" if matches else "different_output",
            "output_shape": list(actual.shape),
            "output_dtype": str(actual.dtype),
            "output_sha256": sha256(raw),
            "output_base64": base64.b64encode(raw).decode("ascii"),
            "first_eight": [sample(v) for v in actual.reshape(-1)[:8]],
            "last_eight": [sample(v) for v in actual.reshape(-1)[-8:]],
            "nonfinite_count": int(np.count_nonzero(~np.isfinite(actual)))
            if np.issubdtype(actual.dtype, np.number) else None,
        }
        if actual.shape == expected.shape and np.issubdtype(actual.dtype, np.number):
            details["matches_x"] = bool(np.array_equal(actual, expected - 1))
            details["matches_x_plus_two"] = bool(np.array_equal(actual, expected + 1))
            error = float(np.max(np.abs(actual - expected)))
            details["max_abs_error_vs_x_plus_one"] = error if math.isfinite(error) else None
        emit("phase_done", case_id=case_id, phase=phase)
        emit("result", **details)
    except Exception as exc:
        emit("error", case_id=case_id, phase=phase,
             error_type=type(exc).__name__, error_message=str(exc))
        traceback.print_exc()
        raise SystemExit(1)


def append_journal(path, event):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_journal(path):
    if not path.exists():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"journal line {line_no} is malformed: {exc}") from exc
    return rows


def decode_log_events(path):
    events = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(EVENT_PREFIX):
            try:
                events.append(json.loads(line[len(EVENT_PREFIX):]))
            except json.JSONDecodeError:
                pass
    return events


def recover_orphan_attempts(output_dir, journal):
    """Reconcile completed child logs whose attempt row is missing.

    A child result/error event is evidence of its last reached phase, but it
    cannot recover the parent's exit code or full elapsed time. Preserve that
    uncertainty in the reconstructed journal row.
    """
    rows = read_journal(journal)
    recorded = {row["attempt_id"] for row in rows if row.get("kind") == "attempt"}
    logs = output_dir / "logs"
    if not logs.exists():
        return 0
    recovered = 0
    for stdout_path in sorted(logs.glob("*.stdout.txt")):
        attempt_id = stdout_path.name.removesuffix(".stdout.txt")
        match = re.fullmatch(r"[0-9]+_(candidate|canary)_op_([0-9a-f]{2})", attempt_id)
        if not match or attempt_id in recorded:
            continue
        role, opcode_hex = match.groups()
        opcode = int(opcode_hex, 16)
        if opcode > 127:
            continue
        stderr_path = logs / f"{attempt_id}.stderr.txt"
        if not stderr_path.is_file():
            continue
        events = decode_log_events(stdout_path)
        result_event = next((e for e in reversed(events) if e.get("kind") == "result"), None)
        error_event = next((e for e in reversed(events) if e.get("kind") == "error"), None)
        if result_event is None and error_event is None:
            continue
        if result_event is not None:
            try:
                output_bytes = base64.b64decode(result_event["output_base64"], validate=True)
                output_valid = sha256(output_bytes) == result_event["output_sha256"]
            except (KeyError, ValueError):
                output_valid = False
            if not output_valid or not any(e.get("kind") == "phase_done" and
                                           e.get("phase") == "readback" for e in events):
                continue
        terminal = result_event if result_event is not None else error_event
        if terminal.get("case_id") != f"op_{opcode:02x}":
            continue
        outcome = result_event.get("outcome") if result_event is not None else "error"
        if outcome not in ("x_plus_one", "different_output", "error"):
            continue
        last_phase = next((e.get("phase") for e in reversed(events)
                           if e.get("kind") == "phase_start"), None)
        row = {
            "kind": "attempt", "utc": terminal.get("utc", utc_now()),
            "attempt_id": attempt_id, "role": role, "case_id": f"op_{opcode:02x}",
            "opcode": opcode, "outcome": outcome,
            "return_code": None, "timed_out": False, "interrupted": False,
            "timeout_seconds": None, "elapsed_seconds": None,
            "last_phase": last_phase, "result": result_event, "error": error_event,
            "stdout_log": str(stdout_path.relative_to(output_dir)),
            "stderr_log": str(stderr_path.relative_to(output_dir)),
            "stdout_sha256": sha256(stdout_path.read_bytes()),
            "stderr_sha256": sha256(stderr_path.read_bytes()),
            "stdout_tail": stdout_path.read_text(errors="replace")[-4000:],
            "stderr_tail": stderr_path.read_text(errors="replace")[-4000:],
            "recovered_from_logs": True,
        }
        append_journal(journal, row)
        recorded.add(attempt_id)
        recovered += 1
    return recovered


def run_one(case, kind, output_dir, timeout_seconds, journal):
    case_id = case["case_id"]
    attempt_id = f"{int(time.time_ns())}_{kind}_{case_id}"
    logs = output_dir / "logs"
    logs.mkdir(exist_ok=True)
    stdout_path = logs / f"{attempt_id}.stdout.txt"
    stderr_path = logs / f"{attempt_id}.stderr.txt"
    append_journal(journal, {"kind": "start", "utc": utc_now(), "attempt_id": attempt_id,
                             "case_id": case_id, "opcode": case["opcode"], "role": kind})
    started = time.monotonic()
    timed_out = False
    interrupted = False
    return_code = None
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                 "--child", case_id, "--scan-dir", str(SCAN)], cwd=ROOT,
                                stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            return_code = proc.wait(timeout=timeout_seconds)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            interrupted = isinstance(exc, KeyboardInterrupt)
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                return_code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                return_code = proc.wait(timeout=10)
    events = decode_log_events(stdout_path)
    last_phase = next((e["phase"] for e in reversed(events)
                       if e.get("kind") == "phase_start"), None)
    result_event = next((e for e in reversed(events) if e.get("kind") == "result"), None)
    error_event = next((e for e in reversed(events) if e.get("kind") == "error"), None)
    if timed_out:
        outcome = "timeout"
    elif interrupted:
        outcome = "interrupted"
    elif result_event is not None and return_code == 0:
        outcome = result_event["outcome"]
    elif error_event is not None:
        outcome = "error"
    else:
        outcome = "process_exit"
    row = {
        "kind": "attempt", "utc": utc_now(), "attempt_id": attempt_id,
        "role": kind, "case_id": case_id, "opcode": case["opcode"],
        "outcome": outcome, "return_code": return_code,
        "timed_out": timed_out, "interrupted": interrupted,
        "timeout_seconds": timeout_seconds,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "last_phase": last_phase, "result": result_event, "error": error_event,
        "stdout_log": str(stdout_path.relative_to(output_dir)),
        "stderr_log": str(stderr_path.relative_to(output_dir)),
        "stdout_sha256": sha256(stdout_path.read_bytes()),
        "stderr_sha256": sha256(stderr_path.read_bytes()),
        "stdout_tail": stdout_path.read_text(errors="replace")[-4000:],
        "stderr_tail": stderr_path.read_text(errors="replace")[-4000:],
    }
    append_journal(journal, row)
    print(json.dumps({k: row[k] for k in ("role", "case_id", "opcode", "outcome",
                                          "last_phase", "elapsed_seconds")}), flush=True)
    return row


def summarize(manifest, journal_rows):
    attempts = sorted((row for row in journal_rows if row.get("kind") == "attempt"),
                      key=lambda row: int(row["attempt_id"].split("_", 1)[0]))
    cases = {row["opcode"]: row for row in attempts if row["role"] == "candidate"}
    counts = {}
    for row in cases.values():
        counts[row["outcome"]] = counts.get(row["outcome"], 0) + 1
    return {"experiment": manifest["experiment"], "updated_utc": utc_now(),
            "completed_candidates": len(cases), "total_candidates": 128,
            "outcome_counts": counts, "cases": {str(k): v for k, v in sorted(cases.items())},
            "canary_attempts": [row for row in attempts if row["role"] == "canary"],
            "recovered_attempts": [row["attempt_id"] for row in attempts
                                   if row.get("recovered_from_logs")],
            "incomplete_starts": [row for row in journal_rows if row.get("kind") == "start"
                                  and not any(a["attempt_id"] == row["attempt_id"] for a in attempts)]}


def render_html(summary):
    colors = {"untested": "#ced4da", "x_plus_one": "#49ae7b",
              "different_output": "#557de8", "error": "#e7a845",
              "timeout": "#e26666", "process_exit": "#a974ce", "interrupted": "#808080"}
    cells = []
    for opcode in range(128):
        row = summary["cases"].get(str(opcode))
        outcome = row["outcome"] if row else "untested"
        name = KNOWN_OPCODE_NAMES.get(opcode)
        title = f"0x{opcode:02x}: {name or 'decoder name unrecorded'}; {outcome}"
        if row:
            title += f"; phase={row.get('last_phase')}; elapsed={row.get('elapsed_seconds')}s"
            if row.get("error"):
                title += f"; {row['error'].get('error_type')}: {row['error'].get('error_message')}"
        border = "2px dashed #263849" if name == "no decoder match for fixed encoding" else "2px solid transparent"
        cells.append(f'<div class="tile" title="{html.escape(title, quote=True)}" '
                     f'style="background:{colors.get(outcome, "#808080")};border:{border}">'
                     f'{opcode:02x}<small>{html.escape(outcome)}</small></div>')
    legend = " ".join(f'<span><i style="background:{color}"></i>{html.escape(name)}</span>'
                      for name, color in colors.items())
    table_rows = []
    for opcode, row in sorted(((int(k), v) for k, v in summary["cases"].items())):
        result = row.get("result") or {}
        error = row.get("error") or {}
        sample = json.dumps(result.get("first_eight", []))
        issue = f"{error.get('error_type', '')}: {error.get('error_message', '')}" if error else ""
        stdout = html.escape(row["stdout_log"], quote=True)
        stderr = html.escape(row["stderr_log"], quote=True)
        phase = str(row.get("last_phase")) + (" (recovered log)" if row.get("recovered_from_logs") else "")
        table_rows.append(
            f"<tr><td>0x{opcode:02x}</td><td>{html.escape(KNOWN_OPCODE_NAMES.get(opcode, '—'))}</td>"
            f"<td>{html.escape(row['outcome'])}</td>"
            f"<td>{html.escape(phase)}</td>"
            f"<td>{html.escape(sample)}</td><td>{html.escape(issue)}</td>"
            f'<td><a href="{stdout}">stdout</a> · <a href="{stderr}">stderr</a></td></tr>')
    return ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
            "<title>Viperfish VALU0 opcode scan</title><style>"
            "body{font:16px system-ui;margin:2rem;max-width:1100px;color:#16222b}"
            ".grid{display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:6px}"
            ".tile{border-radius:5px;padding:8px 3px;text-align:center;font:600 15px monospace}"
            ".tile small{display:block;font:10px system-ui;overflow:hidden;white-space:nowrap}"
            ".legend{display:flex;flex-wrap:wrap;gap:12px;margin:1.5rem 0}"
            ".legend span{display:flex;align-items:center;gap:4px}.legend i{width:13px;height:13px;display:inline-block}"
            "table{border-collapse:collapse;width:100%;margin-top:2rem}th,td{border-bottom:1px solid #ddd;padding:7px;text-align:left;vertical-align:top}"
            "td:nth-child(5){font:12px monospace;max-width:330px;overflow-wrap:anywhere}"
            "</style><h1>Viperfish VALU0 opcode scan</h1>"
            "<p>Each tile is one 7-bit opcode value in the active vector ALU slot of the x+1 program."
            " It is not a complete instruction or a whole-ISA map. Colors describe observations, not validity."
            " Hover over a tile for its decoder name when known; names are from local libtpu 0.0.51.</p>"
            "<p>A dashed border means the local decoder has no match for the full fixed encoding;"
            " it does not identify an undocumented hardware operation.</p>"
            f"<p>{summary['completed_candidates']} of 128 candidates completed.</p>"
            f"<p>{len(summary.get('recovered_attempts', []))} attempt records recovered from complete child logs.</p>"
            f'<div class="legend">{legend}</div><div class="grid">{"".join(cells)}</div>'
            "<h2>Observed candidates</h2><table><thead><tr><th>Opcode</th><th>Decoder name</th><th>Outcome</th>"
            "<th>Last phase</th><th>First 8 values</th><th>Error</th><th>Logs</th></tr></thead>"
            f'<tbody>{"".join(table_rows)}</tbody></table>'
            "<p>See summary.json and journal.jsonl for exact results and full logs.</p></html>")


def write_reports(output_dir, manifest, journal_rows):
    summary = summarize(manifest, journal_rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output_dir / "index.html").write_text(render_html(summary))
    return summary


def archive_reports(output_dir, summary):
    temporary = output_dir / "diagnostics.tgz.tmp"
    destination = output_dir / "diagnostics.tgz"
    with tarfile.open(temporary, "w:gz") as archive:
        for path in (MANIFEST, SCAN / "trees.pkl", output_dir / "run_info.json",
                     output_dir / "journal.jsonl", output_dir / "summary.json",
                     output_dir / "index.html"):
            if path.exists():
                arcname = (Path("scan") / path.relative_to(SCAN)) if path.is_relative_to(SCAN) else (Path("results") / path.relative_to(output_dir))
                archive.add(path, arcname=arcname)
        logs = output_dir / "logs"
        if logs.exists():
            for path in sorted(logs.iterdir()):
                if path.is_file():
                    archive.add(path, arcname=Path("results") / path.relative_to(output_dir))
        attempted = {int(k) for k in summary["cases"]}
        attempted.add(12)
        if logs.exists():
            for path in logs.glob("*_candidate_op_*.stdout.txt"):
                match = re.fullmatch(r"[0-9]+_candidate_op_([0-9a-f]{2})\.stdout\.txt",
                                     path.name)
                if match and int(match.group(1), 16) < 128:
                    attempted.add(int(match.group(1), 16))
        for opcode in sorted(attempted):
            path = SCAN / "artifacts" / f"op_{opcode:02x}.pkl"
            archive.add(path, arcname=Path("scan") / path.relative_to(SCAN))
    os.replace(temporary, destination)


def parent(args):
    manifest, manifest_sha = load_manifest()
    validated = check_artifacts(manifest)
    if args.validate_only:
        print(json.dumps({"manifest_sha256": manifest_sha, **validated}))
        return
    selected = parse_opcode_selection(args.opcodes)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else SCAN.parent / "vf_alu0_scan_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_info_path = output_dir / "run_info.json"
    if run_info_path.exists():
        run_info = json.loads(run_info_path.read_text())
        if run_info["manifest_sha256"] != manifest_sha:
            raise ValueError("existing results belong to a different manifest")
    else:
        run_info = {"manifest_sha256": manifest_sha, "started_utc": utc_now(),
                    "host": platform.platform(), "python": platform.python_version(),
                    "artifact_validation": validated,
                    "selected_opcodes": sorted(selected) if selected is not None else None,
                    "continue_after_timeout": args.continue_after_timeout}
        run_info_path.write_text(json.dumps(run_info, indent=2) + "\n")
    journal = output_dir / "journal.jsonl"
    recovered = recover_orphan_attempts(output_dir, journal)
    if recovered:
        print(json.dumps({"recovered_attempts_from_logs": recovered}), flush=True)
    journal_rows = read_journal(journal)
    already_done = {row["opcode"] for row in journal_rows
                    if row.get("kind") == "attempt" and row.get("role") == "candidate"}
    ordered = {case["opcode"]: case for case in manifest["cases"]}
    pending = [ordered[opcode] for opcode in manifest["candidate_order"]
               if opcode not in already_done and (selected is None or opcode in selected)][:args.max_cases]
    if not pending:
        summary = write_reports(output_dir, manifest, journal_rows)
        archive_reports(output_dir, summary)
        print("No pending candidates in this batch.")
        return
    canary = ordered[12]
    stop_reason = None
    try:
        first = run_one(canary, "canary", output_dir, args.timeout, journal)
        journal_rows = read_journal(journal)
        summary = write_reports(output_dir, manifest, journal_rows)
        archive_reports(output_dir, summary)
        if first["outcome"] != "x_plus_one":
            stop_reason = "initial_canary_failed"
        else:
            for case in pending:
                row = run_one(case, "candidate", output_dir, args.timeout, journal)
                journal_rows = read_journal(journal)
                summary = write_reports(output_dir, manifest, journal_rows)
                archive_reports(output_dir, summary)
                recovery = run_one(canary, "canary", output_dir, args.timeout, journal)
                journal_rows = read_journal(journal)
                summary = write_reports(output_dir, manifest, journal_rows)
                archive_reports(output_dir, summary)
                if recovery["outcome"] != "x_plus_one":
                    stop_reason = f"canary_failed_after_{case['case_id']}"
                    break
                if (row["outcome"] == "interrupted" or
                        (row["outcome"] in ("timeout", "process_exit")
                         and not args.continue_after_timeout)):
                    stop_reason = f"stopped_after_{row['outcome']}_{case['case_id']}"
                    break
    except KeyboardInterrupt:
        stop_reason = "interrupted_by_user"
    finally:
        journal_rows = read_journal(journal)
        summary = write_reports(output_dir, manifest, journal_rows)
        summary["stop_reason"] = stop_reason
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        archive_reports(output_dir, summary)
    print(json.dumps({"completed_candidates": summary["completed_candidates"],
                      "stop_reason": stop_reason,
                      "diagnostics": str(output_dir / "diagnostics.tgz"),
                      "visualization": str(output_dir / "index.html")}))


def main():
    global SCAN, MANIFEST
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", metavar="CASE_ID", help=argparse.SUPPRESS)
    parser.add_argument("--scan-dir", type=Path,
                        help="directory containing the prepared manifest and artifacts")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--max-cases", type=int, default=8,
                        help="maximum new candidates this invocation (default: 8)")
    parser.add_argument("--opcodes", type=str,
                        help="comma-separated opcode values or inclusive ranges, e.g. 0x4a-0x5f")
    parser.add_argument("--timeout", type=int, default=45,
                        help="seconds allowed for each child process (default: 45)")
    parser.add_argument("--continue-after-timeout", action="store_true",
                        help="continue to the next value if a timed-out or exited candidate has a passing canary")
    parser.add_argument("--output-dir", type=str)
    args = parser.parse_args()
    if args.scan_dir:
        SCAN = args.scan_dir.resolve()
    elif not SCAN.exists() and (ROOT.parent / "vf_alu0_scan_0.0.50").exists():
        SCAN = ROOT.parent / "vf_alu0_scan_0.0.50"
    MANIFEST = SCAN / "manifest.json"
    if args.child:
        child(args.child)
    else:
        if not 1 <= args.max_cases <= 128 or not 5 <= args.timeout <= 3600:
            parser.error("max-cases must be 1..128 and timeout must be 5..3600 seconds")
        try:
            parse_opcode_selection(args.opcodes)
        except ValueError as exc:
            parser.error(str(exc))
        parent(args)


if __name__ == "__main__":
    main()
