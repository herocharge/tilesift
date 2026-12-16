# TileSift other-slot campaign

This campaign tests bit patterns in the VXC 64-byte bundles emitted by JAX
0.11.2 and libtpu 0.0.50. On a fresh TPU VM, `bootstrap_other_slots.py`
compiles just the three required JAX seeds, captures their final assembly,
and prepares the variants. No earlier campaign files are needed.

The generator uses three compiler programs with a live target bundle:

| Seed | Target bundle | Fields |
| --- | --- | --- |
| `four_way_alu` | `1:0xa2` | vector ALU 1–3; scalar ALU 0–1 |
| `matmul_int8` | `1:0xb5`, `1:0xb6`, `1:0xc0` | vector extended 0–1, vector load 0–2, vector result 0–1 |
| `add1` | `1:0x97`, `0:0x5e`, `1:0x28` | vector store; HBM→IMEM DMA; trace DMA |

These are 15 seed contexts for 14 decoder signatures beyond VALU0. The local libtpu 0.0.51 VXC
decoder supplies the bit masks; the captured 0.0.50 executable and assembly
verify the seed and target bundle. A signature can contain mode or operand
configuration bits, so it is not necessarily an opcode number. DMA and scalar
ALU 0 overlap in bundle bits because the decoder views share an instruction
region; they are not independent physical slots. The immediate and
vector-scalar decoders expose data/synchronization fields rather than a
separate opcode selector in this survey.

For fields of at most seven bits, the generator emits every value except the
known-good baseline. For the four 11-bit signatures (scalar ALU 0–1 and
vector extended 0–1), it emits the 11 values one bit away from the baseline.
That gives **809 candidates**. It is a bounded survey across all instruction
families represented by these seeds, not an exhaustive ISA census.

## On the TPU VM

From a fresh TileSift checkout on a TPU VM with JAX 0.11.2 and libtpu 0.0.50:

```sh
git pull
python3 bootstrap_other_slots.py --timeout 300
python3 run_other_slots_on_tpu.py \
  --scan-dir ../tilesift_other_slot_scan \
  --validate-only
python3 run_other_slots_on_tpu.py \
  --scan-dir ../tilesift_other_slot_scan \
  --output-dir ../tilesift_other_slot_results \
  --timeout 300 \
  --continue-after-timeout
```

Bootstrap stores the three captured seeds and dumps in
`../tilesift_other_slot_seed_capture`, then generates and validates the 809
variants in `../tilesift_other_slot_scan`. It is resumable: rerun the same
bootstrap command if capture is interrupted. If a seed or canary fails, it
stops and leaves `../tilesift_other_slot_seed_capture/diagnostics.tgz` for
diagnosis. Only run the second command after bootstrap reports 809 validated
artifacts.

If prior campaign files are available, `prepare_other_slots.py` also accepts
`--results /path/to/campaign/results` or
`--archive /path/to/diagnostics-5.tgz` with `--output` set to a new scan
directory. The archive path must exist on the TPU VM. Generated data stays
outside Git.

The default runs every remaining candidate. Restart the last command to
resume. `--fields valu1,vload0` or `--max-cases N` can narrow a run. The
runner starts with a known-good `add1` canary and baseline preflights for the
three seeds. Every candidate runs in a fresh process, followed by another
canary. It continues after a candidate error or timeout only while canaries
pass. A failed canary stops the campaign. `--timeout` applies separately to
each process; 300 seconds accommodates TPU startup but means a campaign with
many genuine stalls can run for many hours.

Open `../tilesift_other_slot_results/index.html` while the run proceeds. It
refreshes every 30 seconds. A tile color is the **observed outcome**; a solid
border means the raw bit pattern appeared somewhere in the compiler corpus,
including idle slots, and a dashed border means it was absent. The border
does not establish whether the pattern is a valid instruction. On the fresh
bootstrap path, that corpus contains three seed programs; the optional old
campaign path can include all 22.

The output directory retains `journal.jsonl`, `summary.json`, each process's
stdout/stderr, saved output arrays, and `diagnostics.tgz`. The archive is
refreshed every ten candidates, after an unusual outcome, and at shutdown.
It contains attempted executable images and should stay outside Git. If a
run stops unexpectedly, share the output directory or archive; incomplete
starts and recovered child logs are recorded.

## Interpreting results

The patcher changes only one declared bit field and its enclosing Riegeli
integrity hashes. It verifies the code hash, assembly line, target bundle,
field mask, wrapper, and checksum before writing each variant; the runner
rechecks all artifacts before execution. It saves exact output bytes and
compares them with the compiler-generated baseline.

`different_output` shows the changed bits affected this program. A matching
output may mean that the changed instruction was masked or irrelevant. An
error or timeout may reflect a missing producer, unsuitable operands, or
runtime rejection. For example, changing a matrix-result pop to the
decoder's CCRF-result form does not create a CCRF producer. None of these
outcomes alone proves a new hardware instruction.

The source executables require JAX 0.11.2 and libtpu 0.0.50 on the TPU host.
The bit masks were recovered from the local libtpu 0.0.51 host decoder, so
device behavior remains an independent observation.
