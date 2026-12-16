# TileSift

TileSift is a source-only workbench for mapping TPU TensorCore instruction
bundles. Its main campaign compiles 22 ordinary JAX kernels, runs them on a
TPU, and records the final assembly, serialized executables, slot coverage,
outputs, and timing. See [BUNDLE_CAMPAIGN.md](BUNDLE_CAMPAIGN.md) for the
coverage limits and full run guide.

From a checkout on a TPU host with JAX and libtpu installed:

```sh
python3 run_bundle_campaign.py --timeout 300
```

The older, bounded VALU0 opcode experiment is also included. It starts from a
working JAX x+1 executable, changes the live VALU0 opcode at bundle `1:0x96`,
and records how each value behaves on the user's TPU. Its field map, runner,
and interpretation are in [VF_ALU_SCAN.md](VF_ALU_SCAN.md).
[OTHER_SLOTS.md](OTHER_SLOTS.md) records the next field-mapping work and the
first verified result-slot selectors. [GAP_SCAN.md](GAP_SCAN.md) retains the
optional VALU0 follow-up protocol.
[OTHER_SLOT_SCAN.md](OTHER_SLOT_SCAN.md) gives the 14-signature, 809-candidate
campaign across the other instruction families. Its bootstrap command
captures the three required seeds on a fresh TPU VM.

The generated scan data and TPU results are deliberately outside Git. The
repository contains source code only. The known reference program was built
with JAX 0.11.2 and libtpu 0.0.50; the generator requires its exact machine
code SHA-256 and verifies the instruction field before writing any variant.

The first four TPU runs reached 75 opcode values. [VF_ALU_SCAN_RESULTS.md](VF_ALU_SCAN_RESULTS.md)
records their observations, the decoder names, and the limits of
what this one program can establish.

Generated executables, dumps, result directories, and diagnostics archives
are ignored by Git and should stay on the TPU host.

## Prepare

On a TPU VM with JAX and libtpu, capture the x+1 program:

```sh
python3 capture_xplusone.py --output tpu_executable_capture_0.0.50
```

The capture records `executable.pkl` and `trees.pkl`. Prepare the candidate
images on the VM or transfer those two files to another machine and run:

```sh
python3 prepare_vf_alu_scan.py \
  --source tpu_executable_capture_0.0.50 \
  --output vf_alu0_scan_0.0.50
```

Preparation uses only the Python standard library and the included
`riegeli_highwayhash.py`. It verifies every generated executable and writes
all 128 candidate images plus `manifest.json`.

## Run

On the TPU VM:

```sh
python3 run_vf_alu_scan_on_tpu.py --scan-dir vf_alu0_scan_0.0.50 --validate-only
python3 run_vf_alu_scan_on_tpu.py --scan-dir vf_alu0_scan_0.0.50
```

The default runs eight new values, with a separate process and a known-good
canary after each. Run it again to resume. Results appear in
`vf_alu0_scan_results/`: open `index.html` for the live map, or share
`diagnostics.tgz` to analyze an unexpected observation. The archive is
refreshed after every trial and includes the manifest, exact attempted
images, stdout/stderr, output bytes, software versions, and the last phase
reached. `--max-cases` and `--timeout` set each invocation's limits.
On resume, the runner reconciles completed child logs that lack a journal
attempt row. Recovered rows retain unknown exit code and full elapsed time.

## Scope

Each tile shows an **observed outcome for one VALU0 opcode value with the
original vadd operands**. Valid instructions with different operand needs
may fail in this context. This tool does not characterize the complete TPU
ISA. New instruction families should be added as separate seed programs with
their own observable outputs and field checks.

