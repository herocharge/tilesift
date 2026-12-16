# VALU0 scan observations: TPU v5 lite, libtpu 0.0.50

## First batch (`diagnostics.tgz`)

The first invocation completed eight candidates on one TPU v5 lite device.
All eight reached readback and exited normally. The known-good x+1 executable
ran before the batch and after each candidate: nine successful canaries.
There were no timeouts, process failures, exceptions, or incomplete starts.
The uploaded `diagnostics.tgz` includes all attempted images, full result
vectors, stdout/stderr, and the journal. The eight images have been checked
against the manifest SHA-256 values, code SHA-256 values, and Riegeli record
hashes. Every returned vector's bytes match its recorded SHA-256.

The input vector is `x = [0, 1, ..., 127]`. Only the seven opcode bits of the
live VALU0 instruction were changed; its operand selectors and the rest of
the program stayed fixed.

| Opcode | Name in the local libtpu 0.0.51 decoder | Full-vector observation |
|---|---|---|
| `0x09` | `vector_logical_shift_left` | 128 zeros |
| `0x0a` | `vector_logical_shift_right` | 128 zeros |
| `0x0b` | `vector_arithmetic_shift_right` | 128 zeros |
| `0x0c` | `vector_float_add` | `x + 1` |
| `0x0d` | `vector_float_subtract` | `1 - x` |
| `0x0e` | `vector_float_multiply` | `x` |
| `0x0f` | `vector_float_max` | `max(x, 1)` |
| `0x7f` | `vector_select_not_vmsk15` | 128 ones |

The decoder names come from the opcode dispatch in
`TensorCoreVectorAlu0Decoder::Decode` in a *local 0.0.51* libtpu ELF. The
device used 0.0.50. Results for `0x0c` through `0x0f` independently agree
with the mapped operations. `0x7f` is already named by that decoder; its
all-ones output does **not** establish a new instruction. The three shift
results and the select result depend on the retained operand and mask state,
so this batch alone does not characterize their complete behavior.

The experiment validates the method for this one VALU0 field: changing a
single opcode value changes the TPU result while the surrounding program
and canaries continue to work. It does not yet identify an undocumented
opcode or map the whole ISA. A successful result can also arise from an
operation whose semantics need different inputs to distinguish it.

## Second batch (`diagnostics-2.tgz`)

The resumed run reached 16 completed candidates overall. Across both runs,
18 of 18 canaries returned `x + 1`; there were no timeouts or incomplete
starts. The second archive contains the same manifest as the first. Its 16
attempted images match the manifest hashes, code hashes, Riegeli record
hashes, and expected single-field edits. All 33 returned result vectors and
all 68 logs match their recorded hashes.

| Opcode | Name in local libtpu 0.0.51 decoder | Observation |
|---|---|---|
| `0x00` | `vector_floor` | `x` for this integer-valued input |
| `0x01` | `unpack_bf16_sublanes_0_3` | 128 zeros with this input/layout |
| `0x02` | No matching operation for this complete encoding | TPU execution error at readback; next canary passed |
| `0x03` | `vector_integer_add` | raw bits `bits(1.0) + bits(x)` modulo 2³² |
| `0x04` | `vector_integer_subtract` | raw bits `bits(1.0) - bits(x)` modulo 2³² |
| `0x05` | `vector_integer_multiply` | 128 zeros for these bit patterns |
| `0x06` | `vector_bitwise_and` | raw bits `bits(1.0) & bits(x)` |
| `0x07` | `vector_bitwise_or` | raw bits `bits(1.0) | bits(x)` |

The raw 32-bit outputs for `0x03` through `0x07` match the corresponding
integer or bitwise expressions for **all 128 elements**. The test still reads
the destination as float32: e.g. integer-add result `0x7f800000` appears as
`inf`, and some bit patterns appear as `nan`. These values are expected under
bit reinterpretation; they are not by themselves signs of arithmetic failure.

For `0x02`, JAX reported `RuntimeUnexpectedCoreHalt` / `UserFatal` while
reading the result. The report names `TensorCoreSequencer:1:0xa3`, but it does
not identify the precise cause or prove that `0x02` is an undocumented
instruction. The local 0.0.51 decoder has no matching operation for this
complete encoded instruction. Its direct x+1 canary then succeeded, as did
the remaining candidates and canaries. This is one observed failure of this
particular encoding on libtpu 0.0.50.

## Third batch (`diagnostics-3.tgz`)

The third run reached 24 completed candidates overall, with 27 of 27
successful canaries. The earlier `0x02` execution error remains the only
error; this batch had no errors, timeouts, or incomplete starts. The 24
attempted images match the manifest hashes, code hashes, Riegeli record
hashes, and expected single-field edits. All 50 returned vectors and 102
logs match their recorded hashes.

| Opcode | Name in local libtpu 0.0.51 decoder | Observation |
|---|---|---|
| `0x08` | `vector_bitwise_xor` | 128/128 raw words equal `bits(1.0) ^ bits(x)` |
| `0x10` | `vector_float_min` | `min(x, 1)` |
| `0x11` | `vector_relux` | same output as `0x10` for this input |
| `0x12` | `vector_clamp` | same output as `0x10` for this input |
| `0x13` | `vector_convert_f32_to_bf8_stochastic` | low byte contains BF8-like values; high 24 bits are all ones |
| `0x14` | `vector_convert_f32_to_bf16_stochastic` | low 16 bits match BF16 for 128/128 inputs; high 16 bits are all ones |
| `0x15` | `vector_convert_f32_to_hf16_stochastic` | low 16 bits match IEEE half for 128/128 inputs; high 16 bits are all ones |
| `0x16` | `vector_move` | 128 copies of `1.0` |

The three conversion results display as `nan` when the program reads each
whole 32-bit word as float32, because their observed high bits are ones.
The low bits reveal the narrower values. For `0x13`, the low byte equals the
top byte of an exact float16 representation for 24 inputs and is one greater
for the other 104; that is consistent with the decoder's stochastic BF8
rounding name, but one run does not establish its probability distribution.
The equal results of `0x10` through `0x12` do not make those operations
equivalent: this input and the retained operand selectors do not distinguish
their full semantics.

## Fourth run (`diagnostics-4.tgz`)

The original archive's summary counted 74 candidates and 77 successful
canaries, stopping after `0x49` timed out. Its logs also contain three
terminal events absent from the journal: an x+1 canary, a `0x23` execution
error, and another x+1 canary. The log for `0x24` has a recorded attempt but
its start row is absent. The archive omitted the `0x23` executable because
artifact collection depended on the journal. The cause of the missing journal
lines is not established by the archive.

Reconciliation of complete child logs gives **75 attempted opcode values**,
**79 successful canaries**, 54 different outputs, 19 execution errors, and
one timeout. The original archive's 74 included images, 132 result vectors,
and 302 referenced logs passed integrity checks. The reconciled archive adds
the locally prepared `0x23` image and the three complete log-derived attempt
rows; it contains 75 images, 134 checked result vectors, and 308 checked
logs. Each recovered row marks the exit code and full elapsed time unknown.

| Opcodes | Observed behavior | Decoder / interpretation |
|---|---|---|
| `0x17–0x18` | Both return `x` | Sublane rotate and permute; this seed does not distinguish their effect |
| `0x19` | Narrow values in low byte, high 24 bits ones | Stochastic float32→IF8 conversion |
| `0x1a` | Execution error | No decoder match for this complete encoding in local 0.0.51 |
| `0x1b–0x22` | Distinct packing patterns | BF16 and bitfield pack families |
| `0x23–0x24` | Execution errors | No decoder match for these complete encodings in local 0.0.51 |
| `0x25–0x37` | All-zero output | No visible destination value in this seed; validity is unresolved |
| `0x38–0x39` | Distinct packed bit patterns | Interleaved 8-bit and 4-bit pack families |
| `0x3a–0x48` | 15 execution errors at the same reported sequencer tag/PC | No decoder match for these fixed encodings in local 0.0.51 |
| `0x49` | Timed out during readback at 45 seconds | No decoder match for this fixed encoding in local 0.0.51 |

The child for `0x49` reached `execute_call` and began `readback`, then the
runner killed it after the timeout. The **next x+1 canary passed**. The
execution errors also arose at readback and reported
`TensorCoreSequencer:1:0xa3`; that report does not identify a specific
instruction as their cause. These outcomes show that the fixed x+1 operand
context is a poor semantic probe for much of this range. They do not prove
that the error-producing values are undocumented instructions.

The local 0.0.51 decoder maps `0x60–0x6f` to 16 mask-select variants and
`0x70–0x7f` to their 16 inverted variants. Only `0x7f` has been tested in
this seed. The intervening `0x4a–0x5f` values remain untested.

The updated runner recovers complete orphan child logs before resuming, so
`0x23` is not silently retried and the archive includes any candidate image
named by a log. Replace the TPU VM's runner with this version before another
scan. A resumed broad scan would begin at `0x4a`.

## Next experiment

The 45-second process timeout during readback and long run of errors warrant
reviewing the remaining fixed encodings before another broad run. For further ISA coverage,
use a known-good seed for VALU3's special operations or for the matrix
extended/result slots; those cannot be characterized by this VALU0 x+1 seed.

To resume the existing scan after updating the runner, use:

```sh
python3 run_vf_alu_scan_on_tpu.py
```

The runner again checks a canary after each candidate and stops after a
timeout or failed canary. Preserve the refreshed
`vf_alu0_scan_results/diagnostics.tgz` if it stops.
