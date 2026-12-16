#!/usr/bin/env python3
"""Run one compiler-generated TPU bundle-family campaign, with diagnostics.

The parent does not import JAX. Each kernel compiles and executes in a fresh
child with its own libtpu assembly dump. A verified x+1 executable is run as
a canary after each case. The campaign is resumable and has no batch limit.
"""

import argparse
import datetime as dt
import hashlib
import html
import importlib.metadata
import json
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
from collections import Counter
from pathlib import Path

from bundle_campaign_kernels import CASES, build_case, case_by_id


ROOT = Path(__file__).resolve().parent
EVENT_PREFIX = "BUNDLE_CAMPAIGN_EVENT "
ASSEMBLY_RE = re.compile(r"^[0-9]+:0x[0-9a-f]+\s+:\s+\{(.*)\}")
SLOT_FAMILIES = (
    "immediates", "scalar_alu", "scalar_memory", "sequencer", "predicate",
    "vector_alu", "vector_mask", "vector_load", "vector_store", "vector_scalar_sync",
    "dma", "vector_extended", "vector_result", "vector_other",
)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def emit(kind, **fields):
    print(EVENT_PREFIX + json.dumps({"kind": kind, "utc": utc_now(),
                                     "monotonic_ns": time.monotonic_ns(), **fields},
                                    sort_keys=True), flush=True)


def phase_start(case_id, name):
    emit("phase_start", case_id=case_id, phase=name)


def phase_done(case_id, name):
    emit("phase_done", case_id=case_id, phase=name)


def output_leaves(value, jax, np, seed_dir, prefix):
    leaves = jax.tree_util.tree_leaves(value)
    summaries = []
    for index, leaf in enumerate(leaves):
        array = np.asarray(leaf)
        filename = f"{prefix}_{index}.npy"
        np.save(seed_dir / filename, array, allow_pickle=False)
        raw = array.tobytes()
        flat = array.reshape(-1)
        summaries.append({"file": filename, "dtype": str(array.dtype),
                          "shape": list(array.shape), "raw_sha256": sha256(raw),
                          "first_four": [str(x) for x in flat[:4]],
                          "last_four": [str(x) for x in flat[-4:]]})
    return summaries


def reference_check(actual, reference, jax, np, tolerance):
    if reference is None:
        return "not_supplied"
    got = jax.tree_util.tree_leaves(actual)
    want = jax.tree_util.tree_leaves(reference)
    if len(got) != len(want):
        return f"leaf_count_mismatch:{len(got)}!={len(want)}"
    try:
        for a, b in zip(got, want):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b),
                                       rtol=tolerance, atol=tolerance)
    except AssertionError as exc:
        return "mismatch:" + str(exc)[:600]
    return "passed"


def child_kernel(case_id, results_dir):
    case = case_by_id(case_id)
    if case is None:
        raise ValueError(f"unknown case: {case_id}")
    seed_dir = results_dir / "seeds" / case_id
    if seed_dir.exists():
        history = results_dir / "seeds" / "history"
        history.mkdir(parents=True, exist_ok=True)
        seed_dir.rename(history / f"{case_id}_{time.time_ns()}")
    seed_dir.mkdir(parents=True, exist_ok=True)
    phase = "jax_init"
    try:
        phase_start(case_id, phase)
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental import serialize_executable
        jax.config.update("jax_enable_compilation_cache", False)
        devices = jax.devices()
        if not any(d.platform == "tpu" for d in devices):
            raise RuntimeError("JAX does not see a TPU")
        fn, args, reference, tolerance = build_case(case_id, jax, jnp, np)
        args = tuple(np.asarray(a) for a in args)
        metadata = {"jax_version": jax.__version__,
                    "libtpu_version": importlib.metadata.version("libtpu"),
                    "devices": [{"name": str(d), "kind": getattr(d, "device_kind", None)}
                                for d in devices], "python_version": platform.python_version()}
        emit("device_metadata", case_id=case_id, **metadata)
        phase_done(case_id, phase)

        phase = "compile"
        phase_start(case_id, phase)
        specs = [jax.ShapeDtypeStruct(a.shape, a.dtype) for a in args]
        compiled = jax.jit(fn).lower(*specs).compile()
        phase_done(case_id, phase)

        phase = "execute"
        phase_start(case_id, phase)
        device_args = [jax.device_put(a) for a in args]
        actual = compiled(*device_args)
        actual_summary = output_leaves(actual, jax, np, seed_dir, "output")
        phase_done(case_id, phase)

        phase = "serialize"
        phase_start(case_id, phase)
        serialized, in_tree, out_tree = serialize_executable.serialize(compiled)
        (seed_dir / "executable.pkl").write_bytes(serialized)
        with (seed_dir / "trees.pkl").open("wb") as stream:
            pickle.dump((in_tree, out_tree), stream, protocol=pickle.HIGHEST_PROTOCOL)
        phase_done(case_id, phase)

        phase = "roundtrip"
        phase_start(case_id, phase)
        reloaded = serialize_executable.deserialize_and_load(serialized, in_tree, out_tree)
        again = reloaded(*device_args)
        again_summary = output_leaves(again, jax, np, seed_dir, "roundtrip")
        roundtrip_matches = [(x["dtype"], x["shape"], x["raw_sha256"])
                             for x in actual_summary] == [(x["dtype"], x["shape"], x["raw_sha256"])
                                                  for x in again_summary]
        phase_done(case_id, phase)

        reference_status = reference_check(actual, reference, jax, np, tolerance)
        status = ("roundtrip_mismatch" if not roundtrip_matches else
                  "reference_mismatch" if reference_status not in ("passed", "not_supplied") else
                  "passed")
        result = {"case_id": case_id, "status": status,
                  "purpose": case.purpose, "expected_families": case.expected_families,
                  "metadata": metadata, "reference_status": reference_status,
                  "roundtrip_matches": roundtrip_matches,
                  "serialized_bytes": len(serialized), "serialized_sha256": sha256(serialized),
                  "output": actual_summary, "roundtrip_output": again_summary}
        (seed_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        emit("result", case_id=case_id, status=result["status"],
             reference_status=reference_status, roundtrip_matches=roundtrip_matches,
             serialized_sha256=result["serialized_sha256"])
    except Exception as exc:
        emit("error", case_id=case_id, phase=phase,
             error_type=type(exc).__name__, error_message=str(exc))
        traceback.print_exc()
        raise SystemExit(1)


def child_canary(results_dir):
    case_id = "canary"
    phase = "jax_init"
    try:
        phase_start(case_id, phase)
        import jax
        import jax.numpy as jnp
        import numpy as np
        from jax.experimental import serialize_executable
        devices = jax.devices()
        if not any(d.platform == "tpu" for d in devices):
            raise RuntimeError("JAX does not see a TPU")
        x = jax.device_put(np.arange(128, dtype=np.float32))
        phase_done(case_id, phase)

        phase = "load_and_execute"
        phase_start(case_id, phase)
        seed = results_dir / "seeds" / "add1"
        serialized = (seed / "executable.pkl").read_bytes()
        with (seed / "trees.pkl").open("rb") as stream:
            in_tree, out_tree = pickle.load(stream)
        loaded = serialize_executable.deserialize_and_load(serialized, in_tree, out_tree)
        actual = np.asarray(loaded(x))
        expected = np.arange(128, dtype=np.float32) + 1
        if not np.array_equal(actual, expected):
            raise ValueError("x+1 canary output differs from expected")
        phase_done(case_id, phase)
        emit("result", case_id=case_id, status="passed",
             output_sha256=sha256(actual.tobytes()))
    except Exception as exc:
        emit("error", case_id=case_id, phase=phase,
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
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"malformed journal line {number}") from exc
    return rows


def log_events(path):
    out = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith(EVENT_PREFIX):
            try:
                out.append(json.loads(line[len(EVENT_PREFIX):]))
            except json.JSONDecodeError:
                pass
    return out


def classify_mnemonic(mnemonic):
    if mnemonic == "simm": return "immediates"
    if mnemonic in ("sld", "sst"): return "scalar_memory"
    if mnemonic in ("sbr", "scall", "shalt", "spop"): return "sequencer"
    if mnemonic.startswith("s") and mnemonic not in ("sld", "sst"): return "scalar_alu"
    if mnemonic.startswith("p"): return "predicate"
    if mnemonic == "vld": return "vector_load"
    if mnemonic == "vst": return "vector_store"
    if mnemonic == "dma": return "dma"
    if mnemonic.startswith(("vmatres", "vpop")): return "vector_result"
    if mnemonic.startswith(("vmat", "vlatch", "vtranspose", "vxpose",
                            "vperm", "vsetperm", "vbcast")):
        return "vector_extended"
    if mnemonic.startswith(("vsync", "vwait", "vsetiar", "vsettm",
                            "vsetrngseed", "vpush")):
        return "vector_scalar_sync"
    if mnemonic in ("vtrace", "vnop", "vdelay", "vrng"):
        return "vector_other"
    if mnemonic.startswith("v"): return "vector_alu"
    return None


def assembly_inventory(dump_dir):
    candidates = []
    counts = Counter()
    families = Counter()
    result_sources = Counter()
    matrix_mnemonics = Counter()
    max_vector_ops = 0
    max_parallel = Counter()
    dump_file_count = sum(1 for p in dump_dir.rglob("*") if p.is_file()) if dump_dir.exists() else 0
    for path in sorted(dump_dir.rglob("*assembly.txt")) if dump_dir.exists() else []:
        if not path.is_file() or path.stat().st_size > 20_000_000:
            continue
        bundle_lines = 0
        with path.open(errors="replace") as stream:
            for line in stream:
                match = ASSEMBLY_RE.match(line)
                if not match:
                    continue
                bundle_lines += 1
                vector_ops = 0
                bundle_families = Counter()
                for item in match.group(1).split(";"):
                    destination = item.split("=", 1)[0].strip()
                    rhs = item.split("=", 1)[-1].strip()
                    token = re.match(r"([a-z][a-z0-9_.]*)", rhs)
                    if not token:
                        continue
                    mnemonic = token.group(1).split(".", 1)[0]
                    counts[mnemonic] += 1
                    if mnemonic.startswith(("vmat", "vlatch")):
                        matrix_mnemonics[mnemonic] += 1
                    if mnemonic == "vpop":
                        source = re.search(r"\((erf|mrf[0-9]+|trf[0-9]+)\)", rhs)
                        result_sources[source.group(1) if source else "unknown"] += 1
                    family = ("vector_mask" if re.fullmatch(r"vm[0-9]+", destination)
                              else "vector_extended" if re.fullmatch(r"\(trf[0-9]+\)", destination)
                              else classify_mnemonic(mnemonic))
                    if family:
                        families[family] += 1
                        bundle_families[family] += 1
                        if family == "vector_alu": vector_ops += 1
                max_vector_ops = max(max_vector_ops, vector_ops)
                for family, count in bundle_families.items():
                    max_parallel[family] = max(max_parallel[family], count)
        candidates.append({"path": str(path), "bytes": path.stat().st_size,
                           "sha256": sha256(path.read_bytes()), "bundle_lines": bundle_lines})
    return {"dump_file_count": dump_file_count,
            "assembly_files": candidates, "mnemonic_counts": dict(counts),
            "family_counts": dict(families),
            "result_source_counts": dict(result_sources),
            "matrix_mnemonic_counts": dict(matrix_mnemonics),
            "max_parallel_family_ops": dict(max_parallel),
            "max_vector_ops_in_bundle": max_vector_ops}


def code_slot_inventory(wrapper_path):
    """Find compiler-emitted 64-byte images and count observed VALU slot use.

    The format check is based on the captured libtpu 0.0.50 executable. If a
    new executable uses a different layout, report that explicitly.
    """
    if not wrapper_path.is_file():
        return {"status": "missing_executable"}
    wrapper = wrapper_path.read_bytes()
    payloads = [arg for op, arg, _ in pickletools.genops(wrapper)
                if op.name == "BINBYTES"]
    if len(payloads) != 1:
        return {"status": "unexpected_pickle_payloads", "count": len(payloads)}
    payload = payloads[0]
    runs = []
    position = 0
    while position + 64 <= len(payload):
        if payload[position + 63] != 0x55:
            position += 1
            continue
        end = position
        while end + 64 <= len(payload) and payload[end + 63] == 0x55:
            end += 64
        runs.append((position, end))
        position = end
    # The captured executable can split a long image into Riegeli chunks with
    # a 24-byte record boundary. Keep a short final chunk only when it follows
    # a validated long run at exactly that boundary.
    starts = {start: end for start, end in runs}
    anchor = next(((start, end) for start, end in runs if end - start >= 32 * 64), None)
    chain = []
    if anchor:
        chain.append(anchor)
        while chain[-1][1] + 24 in starts:
            start = chain[-1][1] + 24
            chain.append((start, starts[start]))
    images = []
    for start, end in chain:
        counts = [Counter() for _ in range(4)]
        for offset in range(start, end, 64):
            bits = int.from_bytes(payload[offset:offset + 64], "little")
            for slot in range(4):
                predicate = (bits >> (306 - 34 * slot)) & 15
                if predicate != 15:
                    opcode = (bits >> (299 - 34 * slot)) & 127
                    counts[slot][opcode] += 1
        images.append({"payload_offset": start, "bundle_count": (end - start) // 64,
                       "sha256": sha256(payload[start:end]),
                       "valu_slot_active_bundles": [sum(c.values()) for c in counts],
                       "valu_slot_opcode_counts": [dict(sorted(c.items())) for c in counts]})
    return {"status": "matched" if images else "no_known_64_byte_image",
            "format_basis": "libtpu 0.0.50: 64-byte bundles, terminal byte 0x55, 24-byte chunk gaps, VALU predicate 15 means inactive",
            "images": images}


def run_one(case_id, role, results_dir, timeout, journal):
    attempt_id = f"{time.time_ns()}_{role}_{case_id}"
    logs = results_dir / "logs"; logs.mkdir(exist_ok=True)
    stdout_path = logs / f"{attempt_id}.stdout.txt"
    stderr_path = logs / f"{attempt_id}.stderr.txt"
    dump_dir = results_dir / "dumps" / attempt_id
    if role == "case": dump_dir.mkdir(parents=True, exist_ok=True)
    append_journal(journal, {"kind": "start", "attempt_id": attempt_id,
                             "case_id": case_id, "role": role, "utc": utc_now()})
    env = os.environ.copy()
    env["JAX_ENABLE_COMPILATION_CACHE"] = "false"
    prior = re.sub(r"(?:^|\s)--xla_jf_dump_to=\S+", "", env.get("LIBTPU_INIT_ARGS", "")).strip()
    env["LIBTPU_INIT_ARGS"] = (f"{prior} --xla_jf_dump_to={dump_dir}" if role == "case" else prior).strip()
    started = time.monotonic()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                                 "--child", case_id, "--results-dir", str(results_dir)],
                                cwd=ROOT, env=env, stdout=stdout, stderr=stderr,
                                start_new_session=True)
        timed_out = False
        try:
            return_code = proc.wait(timeout=timeout)
        except KeyboardInterrupt:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(timeout=15)
            raise
        except subprocess.TimeoutExpired:
            timed_out = True
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            try:
                return_code = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                return_code = None
    events = log_events(stdout_path)
    terminal = next((e for e in reversed(events) if e.get("kind") in ("result", "error")), None)
    last_phase = next((e.get("phase") for e in reversed(events)
                       if e.get("kind") == "phase_start"), None)
    if timed_out: outcome = "timeout"
    elif return_code == 0 and terminal and terminal["kind"] == "result": outcome = terminal["status"]
    elif terminal and terminal["kind"] == "error": outcome = "error"
    else: outcome = "process_exit"
    inventory = assembly_inventory(dump_dir) if role == "case" else None
    code_inventory = (code_slot_inventory(results_dir / "seeds" / case_id / "executable.pkl")
                      if role == "case" and outcome in ("passed", "reference_mismatch", "roundtrip_mismatch")
                      else None)
    row = {"kind": "attempt", "attempt_id": attempt_id, "case_id": case_id,
           "role": role, "utc": utc_now(), "outcome": outcome,
           "elapsed_seconds": round(time.monotonic() - started, 3),
           "timeout_seconds": timeout, "timed_out": timed_out,
           "return_code": return_code, "last_phase": last_phase,
           "terminal_event": terminal, "assembly": inventory,
           "code_slots": code_inventory,
           "stdout_log": str(stdout_path.relative_to(results_dir)),
           "stderr_log": str(stderr_path.relative_to(results_dir)),
           "stdout_sha256": sha256(stdout_path.read_bytes()),
           "stderr_sha256": sha256(stderr_path.read_bytes()),
           "stdout_tail": stdout_path.read_text(errors="replace")[-2000:],
           "stderr_tail": stderr_path.read_text(errors="replace")[-2000:]}
    append_journal(journal, row)
    print(json.dumps({k: row[k] for k in ("case_id", "role", "outcome", "last_phase", "elapsed_seconds")}), flush=True)
    return row


def recover_orphan_logs(results_dir, journal):
    rows = read_journal(journal)
    recorded = {r["attempt_id"] for r in rows if r.get("kind") == "attempt"}
    logs = results_dir / "logs"
    if not logs.exists(): return 0
    count = 0
    for stdout_path in sorted(logs.glob("*.stdout.txt")):
        aid = stdout_path.name.removesuffix(".stdout.txt")
        match = re.fullmatch(r"[0-9]+_(case|canary)_([a-z0-9_]+)", aid)
        if not match or aid in recorded: continue
        role, case_id = match.groups()
        if role == "case" and case_by_id(case_id) is None: continue
        stderr_path = logs / f"{aid}.stderr.txt"
        if not stderr_path.is_file(): continue
        events = log_events(stdout_path)
        terminal = next((e for e in reversed(events) if e.get("kind") in ("result", "error")), None)
        if terminal is None or terminal.get("case_id") != case_id: continue
        outcome = terminal.get("status") if terminal["kind"] == "result" else "error"
        if outcome not in ("passed", "reference_mismatch", "roundtrip_mismatch", "error"): continue
        last_phase = next((e.get("phase") for e in reversed(events)
                           if e.get("kind") == "phase_start"), None)
        dump_dir = results_dir / "dumps" / aid
        row = {"kind": "attempt", "attempt_id": aid, "case_id": case_id,
               "role": role, "utc": terminal.get("utc", utc_now()),
               "outcome": outcome, "elapsed_seconds": None,
               "timeout_seconds": None, "timed_out": False, "return_code": None,
               "last_phase": last_phase, "terminal_event": terminal,
               "assembly": assembly_inventory(dump_dir) if role == "case" else None,
               "code_slots": (code_slot_inventory(results_dir / "seeds" / case_id / "executable.pkl")
                              if role == "case" and outcome != "error" else None),
               "stdout_log": str(stdout_path.relative_to(results_dir)),
               "stderr_log": str(stderr_path.relative_to(results_dir)),
               "stdout_sha256": sha256(stdout_path.read_bytes()),
               "stderr_sha256": sha256(stderr_path.read_bytes()),
               "stdout_tail": stdout_path.read_text(errors="replace")[-2000:],
               "stderr_tail": stderr_path.read_text(errors="replace")[-2000:],
               "recovered_from_logs": True}
        append_journal(journal, row); recorded.add(aid); count += 1
    return count


def summarize(rows, stopped_reason):
    attempts = sorted((r for r in rows if r.get("kind") == "attempt"),
                      key=lambda r: int(r["attempt_id"].split("_", 1)[0]))
    cases = {r["case_id"]: r for r in attempts if r["role"] == "case"}
    canaries = [r for r in attempts if r["role"] == "canary"]
    coverage = Counter()
    result_sources = Counter()
    matrix_mnemonics = Counter()
    max_parallel = Counter()
    valu_slots = [0, 0, 0, 0]
    for row in cases.values():
        if row.get("assembly"):
            coverage.update(row["assembly"]["family_counts"])
            result_sources.update(row["assembly"].get("result_source_counts", {}))
            matrix_mnemonics.update(row["assembly"].get("matrix_mnemonic_counts", {}))
            for family, count in row["assembly"].get("max_parallel_family_ops", {}).items():
                max_parallel[family] = max(max_parallel[family], count)
        for image in (row.get("code_slots") or {}).get("images", []):
            for slot, count in enumerate(image["valu_slot_active_bundles"]):
                valu_slots[slot] += count
    return {"updated_utc": utc_now(), "completed_cases": len(cases),
            "total_cases": len(CASES), "cases": cases, "canaries": canaries,
            "outcome_counts": dict(Counter(r["outcome"] for r in cases.values())),
            "family_counts": dict(coverage),
            "result_source_counts": dict(result_sources),
            "matrix_mnemonic_counts": dict(matrix_mnemonics),
            "max_parallel_family_ops": dict(max_parallel),
            "valu_slot_active_bundles": valu_slots,
            "unobserved_families": [f for f in SLOT_FAMILIES if coverage[f] == 0],
            "recovered_attempts": [r["attempt_id"] for r in attempts if r.get("recovered_from_logs")],
            "incomplete_starts": [r for r in rows if r.get("kind") == "start"
                                  and not any(a["attempt_id"] == r["attempt_id"] for a in attempts)],
            "stopped_reason": stopped_reason}


def render_html(summary):
    colors = {"passed": "#50b486", "roundtrip_mismatch": "#e7aa47",
              "reference_mismatch": "#e7aa47", "error": "#e28d5f",
              "timeout": "#e05b68", "process_exit": "#a582d2",
              "untested": "#d6dce2"}
    family_rows = "".join(f"<tr><td>{html.escape(f)}</td><td>{summary['family_counts'].get(f, 0)}</td>"
                          f"<td>{summary['max_parallel_family_ops'].get(f, 0)}</td></tr>"
                          for f in SLOT_FAMILIES)
    slot_rows = "".join(f"<tr><td>VALU{slot}</td><td>{count}</td></tr>"
                        for slot, count in enumerate(summary["valu_slot_active_bundles"]))
    source_rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{count}</td></tr>"
                          for name, count in sorted(summary["result_source_counts"].items()))
    matrix_rows = "".join(f"<tr><td>{html.escape(name)}</td><td>{count}</td></tr>"
                          for name, count in sorted(summary["matrix_mnemonic_counts"].items()))
    reanalysis = ("<p>Reclassified from the saved diagnostics archive; the original report"
                  " is preserved as <code>archived_summary.json</code>.</p>"
                  if summary.get("reanalysis") else "")
    case_rows = []
    for case in CASES:
        row = summary["cases"].get(case.case_id)
        outcome = row["outcome"] if row else "untested"
        color = colors[outcome]
        logs = (f'<a href="{html.escape(row["stdout_log"])}">stdout</a> · '
                f'<a href="{html.escape(row["stderr_log"])}">stderr</a>') if row else ""
        asm = row.get("assembly") if row else None
        asm_count = len(asm["assembly_files"]) if asm else 0
        case_rows.append(f'<tr><td>{html.escape(case.case_id)}</td>'
                         f'<td style="background:{color}">{html.escape(outcome)}</td>'
                         f'<td>{html.escape(case.purpose)}</td><td>{asm_count}</td><td>{logs}</td></tr>')
    return ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
            "<title>TPU bundle-family campaign</title><style>"
            "body{font:16px system-ui;color:#152230;max-width:1100px;margin:2rem auto;padding:0 1rem}"
            "table{border-collapse:collapse;width:100%;margin:1rem 0 2rem}"
            "th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left;vertical-align:top}"
            "code{background:#eef2f5;padding:2px 4px}</style>"
            "<h1>TPU bundle-family campaign</h1>"
            "<p>Each row is an ordinary compiler-generated JAX kernel. Assembly counts are"
            " observed mnemonic evidence, including any runtime loader code; they do not"
            " prove every physical slot instance or every encoding was exercised.</p>"
            f"{reanalysis}"
            f"<p>{summary['completed_cases']} of {summary['total_cases']} kernels completed; "
            f"{len(summary['canaries'])} canaries recorded. "
            f"Stop reason: {html.escape(str(summary['stopped_reason']))}.</p>"
            "<h2>Observed bundle families</h2><p>Maximum parallel is the largest number"
            " of operations from one classified family in a single bundle in this corpus.</p>"
            "<table><tr><th>Family</th><th>Assembly occurrences</th>"
            "<th>Maximum parallel</th></tr>"
            f"{family_rows}</table><h2>Observed vector ALU slots</h2>"
            "<p>Counts come from compiler-emitted 64-byte images when their layout matches the"
            " captured libtpu 0.0.50 format.</p>"
            f"<table><tr><th>Slot</th><th>Active bundles</th></tr>{slot_rows}</table>"
            "<h2>Vector result sources</h2><p>The same result slot reads EUP,"
            " cross-lane, and MXU queues; the source is taken from each vpop operand.</p>"
            f"<table><tr><th>Source</th><th>Pops</th></tr>{source_rows}</table>"
            "<h2>Matrix control operations</h2>"
            f"<table><tr><th>Mnemonic</th><th>Occurrences</th></tr>{matrix_rows}</table>"
            "<h2>Kernel corpus</h2><table><tr><th>Kernel</th><th>Status</th>"
            f"<th>Purpose</th><th>Assembly files</th><th>Logs</th></tr>{''.join(case_rows)}</table>"
            "<p>See summary.json, journal.jsonl, and diagnostics.tgz for exact output hashes,"
            " serialized executables, final assembly, and failure phases.</p></html>")


def write_reports(results_dir, rows, stopped_reason):
    summary = summarize(rows, stopped_reason)
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (results_dir / "index.html").write_text(render_html(summary))
    return summary


def archive_reports(results_dir):
    temporary = results_dir / "diagnostics.tgz.tmp"
    destination = results_dir / "diagnostics.tgz"
    with tarfile.open(temporary, "w:gz") as archive:
        for name in ("run_bundle_campaign.py", "bundle_campaign_kernels.py",
                     "reanalyze_bundle_campaign.py", "BUNDLE_CAMPAIGN.md"):
            path = ROOT / name
            if path.is_file(): archive.add(path, arcname=f"source/{name}", recursive=False)
        for name in ("run_info.json", "journal.jsonl", "summary.json", "index.html"):
            path = results_dir / name
            if path.is_file(): archive.add(path, arcname=f"results/{name}", recursive=False)
        for folder in ("logs", "seeds"):
            base = results_dir / folder
            if not base.exists(): continue
            for path in sorted(base.rglob("*")):
                if path.is_file() and path.stat().st_size <= 20_000_000:
                    archive.add(path, arcname=f"results/{path.relative_to(results_dir)}", recursive=False)
        dumps = results_dir / "dumps"
        if dumps.exists():
            for path in sorted(dumps.rglob("*assembly*.txt")):
                if path.is_file() and path.stat().st_size <= 20_000_000:
                    archive.add(path, arcname=f"results/{path.relative_to(results_dir)}", recursive=False)
    os.replace(temporary, destination)


def parent(args):
    results = args.results_dir.resolve()
    results.mkdir(parents=True, exist_ok=True)
    info_path = results / "run_info.json"
    roster = [{"case_id": c.case_id, "purpose": c.purpose,
               "expected_families": c.expected_families} for c in CASES]
    if info_path.exists():
        info = json.loads(info_path.read_text())
        identity = lambda items: [(item["case_id"], item["purpose"]) for item in items]
        if identity(info["case_roster"]) != identity(roster):
            raise ValueError("existing results use a different case roster")
    else:
        info = {"started_utc": utc_now(), "host": platform.platform(),
                "python": platform.python_version(), "case_roster": roster,
                "per_child_timeout_seconds": args.timeout,
                "dump_flag": "--xla_jf_dump_to",
                "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in
                                  ("run_bundle_campaign.py", "bundle_campaign_kernels.py")}}
        info_path.write_text(json.dumps(info, indent=2) + "\n")
    journal = results / "journal.jsonl"
    recovered = recover_orphan_logs(results, journal)
    if recovered: print(json.dumps({"recovered_attempts_from_logs": recovered}), flush=True)
    rows = read_journal(journal)
    done = {r["case_id"] for r in rows if r.get("kind") == "attempt"
            and r["role"] == "case" and r["outcome"] == "passed"}
    stopped = None
    try:
        if "add1" not in done:
            baseline = run_one("add1", "case", results, args.timeout, journal)
            rows = read_journal(journal); done.add("add1")
            write_reports(results, rows, None); archive_reports(results)
            if baseline["outcome"] != "passed": stopped = "baseline_failed"
        if stopped is None and len(done) < len(CASES):
            canary = run_one("canary", "canary", results, args.timeout, journal)
            rows = read_journal(journal); write_reports(results, rows, None); archive_reports(results)
            if canary["outcome"] != "passed": stopped = "initial_canary_failed"
        if stopped is None:
            for case in CASES:
                if case.case_id in done: continue
                row = run_one(case.case_id, "case", results, args.timeout, journal)
                rows = read_journal(journal); write_reports(results, rows, None); archive_reports(results)
                canary = run_one("canary", "canary", results, args.timeout, journal)
                rows = read_journal(journal); write_reports(results, rows, None); archive_reports(results)
                if canary["outcome"] != "passed":
                    stopped = f"canary_failed_after_{case.case_id}"
                    break
        if stopped is None:
            latest = summarize(read_journal(journal), None)
            stopped = ("campaign_finished" if latest["outcome_counts"].get("passed", 0) == len(CASES)
                       else "campaign_finished_with_case_failures")
    except KeyboardInterrupt:
        stopped = "interrupted_by_user"
    finally:
        rows = read_journal(journal)
        summary = write_reports(results, rows, stopped)
        archive_reports(results)
    print(json.dumps({"completed_cases": summary["completed_cases"],
                      "total_cases": summary["total_cases"], "stopped_reason": stopped,
                      "diagnostics": str(results / "diagnostics.tgz"),
                      "visualization": str(results / "index.html")}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "bundle_campaign_results")
    parser.add_argument("--timeout", type=int, default=300,
                        help="seconds per fresh process; default 300 (five minutes)")
    parser.add_argument("--list", action="store_true", help="list corpus without importing JAX")
    args = parser.parse_args()
    if not 30 <= args.timeout <= 3600: parser.error("--timeout must be 30..3600 seconds")
    if args.list:
        print(json.dumps([{"case_id": c.case_id, "purpose": c.purpose,
                           "expected_families": c.expected_families} for c in CASES], indent=2))
    elif args.child:
        if args.child == "canary": child_canary(args.results_dir.resolve())
        else: child_kernel(args.child, args.results_dir.resolve())
    else:
        parent(args)


if __name__ == "__main__":
    main()
