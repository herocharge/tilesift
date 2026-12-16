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

## Next invocation

Run the same scanner command again in the same extracted scan directory:

```sh
python3 run_vf_alu_scan_on_tpu.py
```

It resumes from the journal and tests `0x17` through `0x1e`, eight new
values, with a canary after each. Send the refreshed
`vf_alu0_scan_results/diagnostics.tgz` afterward. If the runner stops after
an abnormal case, preserve that archive before changing anything.
