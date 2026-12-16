# TileSift compiler generated bundle campaign

This is one run over 22 ordinary JAX kernels. The corpus varies vector ALU
operations and operand counts, vector memory access, scalar control flow,
DMA driven transfers, matrix multiplication, and convolution. It records the
final libtpu assembly and the serialized executable for every successful
case. It does not edit executable bytes or probe undocumented encodings.

## Run on the TPU

From a TileSift checkout on the TPU host, run:

```bash
python3 run_bundle_campaign.py --results-dir ./bundle_campaign_results --timeout 300
```

The timeout is **300 seconds per fresh process**, including compilation,
execution, serialization, and the assembly dump. The same limit applies to
each canary. `--timeout` accepts 30 to 3600 seconds. The campaign has no
batch cap: one command attempts the entire roster. Normal cases should finish
well before the timeout; a stalled case is killed after the limit.

Each case runs in a fresh process. After the baseline and after each further
case, a fresh process loads the verified `x + 1` executable and checks its
output. A failed or timed out case is recorded and the campaign continues if
the canary passes. A failed canary stops the campaign. Running the same command
again in the same results directory retries failed cases and keeps the prior
attempts in `journal.jsonl`.

The parent process needs no JAX import. Each child requires a TPU visible to
JAX, `libtpu`, and NumPy. This was prepared for the user's JAX 0.11.2 and
libtpu 0.0.50 environment. The corpus can be listed without a TPU:

```bash
python3 run_bundle_campaign.py --list
```

## Read and share results

- `bundle_campaign_results/index.html` shows progress, outcomes, assembly
  family counts, and active VALU0–VALU3 bundle counts. It updates after every
  case and canary.
- `bundle_campaign_results/summary.json` contains exact outcomes and counts.
- `bundle_campaign_results/journal.jsonl` contains each attempt's phase,
  duration, timeout, exit status, and logs.
- `bundle_campaign_results/diagnostics.tgz` is rebuilt after every attempt.
  It contains the source, logs, serialized seeds, output arrays and hashes,
  final and pre overlay assembly, and reports. Keep this archive local; it is
  ignored by Git. Share it privately only when you want help analyzing a run.

Family counts are from assembly files that the compiler emitted, including
runtime loader code. They show that a family appeared in the program, not
that a specific instruction was reached at runtime. Active VALU slot counts
are decoded from 64 byte images only when they match the known libtpu 0.0.50
bundle layout. A family that does not appear remains explicitly unobserved.
This corpus does not enumerate every valid configuration of each slot.
`vector_result` includes EUP, cross-lane, and matrix result pops; the report
separates their `erf`, `trf`, and `mrf` operand sources. `vector_mask` is
classified from writes to `vm` registers.

To rebuild the family classification and visualization from a saved archive
without running a TPU or importing JAX:

```bash
python3 reanalyze_bundle_campaign.py \
  --archive /path/to/diagnostics.tgz \
  --output ../tilesift_reanalysis
```

Open `../tilesift_reanalysis/results/index.html`. The original report is
preserved as `archived_summary.json` beside the revised report.
