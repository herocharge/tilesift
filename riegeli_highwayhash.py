#!/usr/bin/env python3
"""Minimal portable HighwayHash64 for Riegeli chunk integrity.

Implementation of the public HighwayHash64 algorithm, specialized to the
fixed Riegeli key. See google/highwayhash (Apache-2.0) and Riegeli's records
file specification. This does not compute XLA executable fingerprints.
"""

MASK = (1 << 64) - 1
KEY = (
    0x2F696C6567656952,
    0x0A7364726F636572,
    0x2F696C6567656952,
    0x0A7364726F636572,
)
INIT0 = (0xDBE6D5D5FE4CCE2F, 0xA4093822299F31D0,
         0x13198A2E03707344, 0x243F6A8885A308D3)
INIT1 = (0x3BD39E10CB0EF593, 0xC0ACF169B5F18A8C,
         0xBE5466CF34E90C6C, 0x452821E638D01377)


def zipper0(a, b):
    return ((((b & 0xFF000000) | (a & 0xFF00000000)) >> 24) |
            (((b & 0xFF0000000000) | (a & 0xFF000000000000)) >> 16) |
            (b & 0xFF0000) | ((b & 0xFF00) << 32) |
            ((a & 0xFF00000000000000) >> 8) | (b << 56)) & MASK


def zipper1(a, b):
    return ((((a & 0xFF000000) | (b & 0xFF00000000)) >> 24) |
            (a & 0xFF0000) | ((a & 0xFF0000000000) >> 16) |
            ((a & 0xFF00) << 24) | ((b & 0xFF000000000000) >> 8) |
            ((a & 0xFF) << 48) | (b & 0xFF00000000000000)) & MASK


class HighwayHash64:
    def __init__(self, key=KEY):
        self.mul0 = list(INIT0)
        self.mul1 = list(INIT1)
        self.v0 = [INIT0[i] ^ key[i] for i in range(4)]
        self.v1 = [INIT1[i] ^ (((key[i] >> 32) | (key[i] << 32)) & MASK)
                   for i in range(4)]

    def update(self, lanes):
        v0, v1, mul0, mul1 = self.v0, self.v1, self.mul0, self.mul1
        for i in range(4):
            v1[i] = (v1[i] + mul0[i] + lanes[i]) & MASK
            mul0[i] ^= ((v1[i] & 0xFFFFFFFF) * (v0[i] >> 32)) & MASK
            v0[i] = (v0[i] + mul1[i]) & MASK
            mul1[i] ^= ((v0[i] & 0xFFFFFFFF) * (v1[i] >> 32)) & MASK
        v0[0] = (v0[0] + zipper0(v1[1], v1[0])) & MASK
        v0[1] = (v0[1] + zipper1(v1[1], v1[0])) & MASK
        v0[2] = (v0[2] + zipper0(v1[3], v1[2])) & MASK
        v0[3] = (v0[3] + zipper1(v1[3], v1[2])) & MASK
        v1[0] = (v1[0] + zipper0(v0[1], v0[0])) & MASK
        v1[1] = (v1[1] + zipper1(v0[1], v0[0])) & MASK
        v1[2] = (v1[2] + zipper0(v0[3], v0[2])) & MASK
        v1[3] = (v1[3] + zipper1(v0[3], v0[2])) & MASK

    def remainder(self, tail):
        n = len(tail)
        if not 0 < n < 32:
            raise ValueError("remainder length must be 1..31")
        increment = (n << 32) + n
        self.v0 = [(x + increment) & MASK for x in self.v0]
        self.v1 = [(((x & 0xFFFFFFFF) << n | (x & 0xFFFFFFFF) >> (32 - n)) & 0xFFFFFFFF) |
                   (((((x >> 32) << n) | ((x >> 32) >> (32 - n))) & 0xFFFFFFFF) << 32)
                   for x in self.v1]
        packet = bytearray(32)
        whole = n & ~3
        extra = n & 3
        packet[:whole] = tail[:whole]
        if n & 16:
            packet[28:32] = tail[whole + extra - 4:whole + extra]
        elif extra:
            packet[16] = tail[whole]
            packet[17] = tail[whole + (extra >> 1)]
            packet[18] = tail[whole + extra - 1]
        self.update(tuple(int.from_bytes(packet[i:i + 8], "little")
                          for i in (0, 8, 16, 24)))

    def finalize(self):
        for _ in range(4):
            self.update([((self.v0[i] >> 32) | (self.v0[i] << 32)) & MASK
                         for i in (2, 3, 0, 1)])
        return (self.v0[0] + self.v1[0] + self.mul0[0] + self.mul1[0]) & MASK


def highwayhash64(data):
    state = HighwayHash64()
    full = len(data) & ~31
    for start in range(0, full, 32):
        state.update(tuple(int.from_bytes(data[start + i:start + i + 8], "little")
                           for i in (0, 8, 16, 24)))
    if full != len(data):
        state.remainder(data[full:])
    return state.finalize()


def verify_chunk(raw, start):
    size = int.from_bytes(raw[start + 8:start + 16], "little")
    end = start + 40 + size
    if end > len(raw):
        raise ValueError("chunk exceeds data")
    want_header = int.from_bytes(raw[start:start + 8], "little")
    want_data = int.from_bytes(raw[start + 16:start + 24], "little")
    got_header = highwayhash64(raw[start + 8:start + 40])
    got_data = highwayhash64(raw[start + 40:end])
    return {"end": end, "header_valid": got_header == want_header,
            "data_valid": got_data == want_data,
            "header_hash": f"{got_header:016x}", "data_hash": f"{got_data:016x}"}
