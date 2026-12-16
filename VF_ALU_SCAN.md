# Bounded Viperfish VALU0 opcode scan

This experiment changes one field of a captured, working TPU v5-family
program. The exact x+1 LLO assembly labels bundle `1:0x96` as:

```text
{s11 = sshll.u32 s10, $0x4; v1 = vadd.8x128.f32 $1, v0}
```

The final assembly capture and the earlier editable executable have identical
code SHA-256 `ffcb38499f75c9bc888c76bef3dbd2d1ab240a06eebaba23e7e4ec22436f7fb1`.
In the 64-byte bundle, VALU0's seven-bit opcode occupies bits 299–305 and
equals 12. Its predicate is 14 (always true) at bits 306–309. The other three
VALU slots have predicate 15 (never), and the live vadd's destination and
source selectors are `v1`, `v0`, and a built-in float-one Y selector. These
values agree with the [public Viperfish VALU slot analysis](https://gh.evko.io/crucible-notes/libtpu/isa/slot-vpu.html)
and the local code bytes from libtpu 0.0.50.

`prepare_vf_alu_scan.py` emits all 128 possible values for that field, one
executable per value. It asserts that no other bundle bits change, recomputes
both Riegeli hashes, reparses every pickle, and verifies the record. The
manifest stores each executable's SHA-256, code SHA-256, complete 64-byte
bundle, changed bit positions, and changed wrapper byte offsets. Opcode 12
is identical to the original image and serves as a canary.

## Run on the TPU VM

Unpack `vf_alu0_scan_0.0.50.tgz` and run:

```sh
python3 run_vf_alu_scan_on_tpu.py --validate-only
python3 run_vf_alu_scan_on_tpu.py
```

The default invocation runs at most **eight new candidates**. Each runs in a
fresh process with a 45-second limit, followed by a known-good x+1 canary.
The runner stops after a timeout, abnormal process exit, or failed canary.
Run the same command again to resume with the next untested values. The
`--max-cases` and `--timeout` options control each invocation.

The results directory is `vf_alu0_scan_results/`. Open its `index.html` to
see the 128 opcode tiles and an observation table; the page is rewritten
after each trial. Each tile is **one VALU0 opcode value in this one bundle**.
Green means the output remained x+1, blue means another output, orange means
an exception, red means timeout, and gray means untested. A color alone does
not establish that an instruction is valid or invalid.

The runner also writes `journal.jsonl`, `summary.json`, full stdout/stderr
logs, and `diagnostics.tgz`. The archive is refreshed after every trial and
contains the manifest, output and error details, device/version metadata,
and every attempted executable image. If a run behaves unexpectedly, send
`vf_alu0_scan_results/diagnostics.tgz`; it includes enough to reproduce the
exact candidate and identify the last completed phase. The output event
contains all 128 result values as base64-encoded bytes plus a SHA-256.

## How to interpret a result

The runtime stages are `jax_import_and_device_init`, `load_trees`,
`deserialize_and_load`, `execute_call`, and `readback`. A failure during
`deserialize_and_load` can come from executable parsing, loading, or device
initialization. A timeout can also have more than one cause. The canary after
each case records whether the same TPU remains able to run the original x+1
program. Candidate opcode 12 should return x+1; if its canary fails, the
runner stops before interpreting other values.

Many valid VALU0 operations need different operands or state. These artifacts
keep vadd's operands fixed, so this scan measures behavior in **this specific
context**. The scan does not cover scalar, DMA, matrix, other VALU slots,
SparseCore, or any firmware CPU. Follow-up seed programs can extend the
corpus after the first outcomes are reviewed.

The generator ran locally and validated all 128 artifacts. The runner's
validation and failure-report path ran locally without a TPU. The first three
device batches and their decoder comparison are recorded in
[VF_ALU_SCAN_RESULTS.md](VF_ALU_SCAN_RESULTS.md).
