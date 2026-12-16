# First VALU0 batch: TPU v5 lite, libtpu 0.0.50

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

## Next invocation

Run the same scanner command again in the same extracted scan directory:

```sh
python3 run_vf_alu_scan_on_tpu.py
```

It resumes from the journal and tests `0x00` through `0x07`, eight new
values, with a canary after each. Send the refreshed
`vf_alu0_scan_results/diagnostics.tgz` afterward. If the runner stops after
an abnormal case, preserve that archive before changing anything.
