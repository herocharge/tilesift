# TileSift: first missing-encoding test

The compiler-generated campaign exercised valid programs. It did not try an
unseen opcode. The earlier VALU0 scan tested 75 values and stopped at `0x49`.
The 22 values `0x4a–0x5f` were absent from that scan and from VALU0 in the
22 compiler-generated programs. This run tests those values in the known
`x + 1` VALU0 instruction context.

From the TileSift checkout on the same TPU VM that ran the bundle campaign:

```bash
git pull
python3 prepare_vf_alu_scan.py \
  --source ./bundle_campaign_results/seeds/add1 \
  --output ../tilesift_alu0_gap_scan
python3 run_vf_alu_scan_on_tpu.py \
  --scan-dir ../tilesift_alu0_gap_scan \
  --opcodes 0x4a-0x5f \
  --max-cases 128 \
  --timeout 300 \
  --continue-after-timeout \
  --output-dir ../tilesift_alu0_gap_results
```

Preparation locates the exact 536-bundle x+1 image by its verified code hash,
checks its enclosing Riegeli record, and produces single-field variants.
The runner validates all artifacts before executing anything. Each selected
opcode runs in a fresh process, followed by a known-good x+1 canary. The run
continues after a candidate timeout or process exit only if the canary passes;
a failed canary stops it. The timeout is five minutes per process, so a run in
which every candidate stalls could take over 110 minutes. Rerun the same
command to resume an interrupted campaign.

Results and the live map are in `../tilesift_alu0_gap_results/index.html`.
The diagnostic archive is `../tilesift_alu0_gap_results/diagnostics.tgz`.
Keep it off GitHub; it contains executable images and logs.

A response different from x+1 is evidence that the changed bits affected
execution. An error or timeout does not prove the value is invalid, and a
matching output does not prove it is a no-op. The retained x+1 operands and
output type do not suit every possible instruction. This tests one opcode
field in one seed context, not the full TPU ISA or all slot configurations.
