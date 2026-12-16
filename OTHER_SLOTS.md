# Beyond VALU0

The VALU0 sweep covers one 7-bit selector in one `x + 1` instruction. The
next work is the other physical fields in the Viperfish 64-byte bundle. The
older 41-byte Jellyfish field map does not apply to these executables.

## What the current evidence gives us

The local libtpu 0.0.51 VXC ISA namespace contains decoders for these
instruction views:

| Family | Decoder fields |
| --- | --- |
| Vector ALU | 0, 1, 2, 3 |
| Vector load | 0, 1, 2 |
| Vector extended | 0, 1 |
| Vector result | 0, 1 |
| Scalar ALU | 0, 1 |
| Other | DMA, immediates, vector scalar, vector store |

This is an inventory of decoder entry points, not a count of independent
physical slots: DMA and scalar ALU 0 inspect overlapping bundle bits. The
fields do not necessarily accept the same operations. Sequencing, scalar
memory, and predicates may be subfields of these decoders or handled
elsewhere; they need their own bit-level accounting.

The 22-kernel campaign supplies working contexts for vector ALU, loads,
extended operations, result pops, stores, scalar control, and DMA. Its
assembly classifications are mnemonic categories, not yet a verified map
of every physical field.

### First verified non-VALU fields: vector result 0 and 1

The `TensorCoreVectorResult0Decoder::Decode` in libtpu 0.0.51 reads bundle
bits 22–23 (mask `0x00c00000` in the first 32-bit little-endian word).
`TensorCoreVectorResult1Decoder::Decode` reads bits 8–9 (mask `0x0300` in
the first 16-bit little-endian word). The decoder recognizes all four values
in each field:

| Selector | Decoder path | Observed campaign assembly |
| --- | --- | --- |
| 0 | PopEupResult | `vpop (erf)` in the captured assembly; the same selector bits occur when the field is inactive |
| 1 | PopMxuResult | `vpop (mrfN)` |
| 2 | TransposeResult | `vpop (trfN)` |
| 3 | PopCcrfResult | No matching `vpop` observed in the 22 kernels |

For the assembly lines whose addresses fit the first serialized code image,
the selectors matched 539 lines containing result operations: 259 single matrix pops, 141
single transpose pops, 123 paired matrix pops, 12 paired transpose pops,
and 4 ERF pops. There were zero mismatches. A further 621 `vpop` lines in
larger programs were outside that first image and were **excluded** from
this check; concatenating separate code images as if they were one program
would mislabel them. This is a host-decoder mapping, not proof that value 3
can execute in the TPU context used by the campaign.

The result fields show why an absent compiler value is not automatically an
unknown instruction: selector 3 has a named decoder branch. To test it
meaningfully, the program must also produce the corresponding CCRF result.
Changing only a matrix-result pop would break its producer/consumer pairing.

## What an all-slot experiment requires

1. Derive each VXC field's bit range, selector meanings, and operand fields
   from the matching encoder/decoder in **this** 64-byte format. Verify the
   result against real assembly and serialized bundles. The VALU0 offsets
   cannot simply be shifted to another slot.
2. Select a compiler-generated seed where each field is live, with a
   measurable output. For queue consumers such as result pops, include the
   matching producer. For memory and DMA, keep addresses and transfer sizes
   in a valid region. For control fields, preserve a terminating path.
3. Make the patcher locate an exact code image and its enclosing integrity
   record in each seed. Some campaign executables contain multiple code
   images/Riegeli chunks, so the single-image `x + 1` patcher is insufficient.
4. Record the original and changed bundle, field mask, seed and code hashes,
   output bytes, timing, error phase, and a known-good canary for each run.
   Separate host validation failures from device execution observations.

No additional TPU capture is needed to begin field mapping: the existing
executables, assembly dumps, and local libtpu contain the initial evidence.
The next useful scan target is a field with a complete seed context and
verified bit map, not another range of VALU0 values.

The runnable bounded survey across the other decoder signatures is described
in [OTHER_SLOT_SCAN.md](OTHER_SLOT_SCAN.md).
