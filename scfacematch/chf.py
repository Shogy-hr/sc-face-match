"""Read and patch the DNA section of Star Citizen .chf character files.

Format notes come from the MIT-licensed StarBreaker project
(https://github.com/diogotr7/StarBreaker, crates/starbreaker-chf).

A .chf is always 4096 bytes:
    [u16 magic=0x4242][u16 flags][u32 crc32c(bytes[16:])][u32 comp_size][u32 decomp_size]
    zstd payload ... zero padding ... (optional 8-byte marker)

Decompressed payload starts with:
    u32 female_version (=2), u32 male_version (7|8), 16B body guid, 16B voice guid,
    u64 dna_size, dna bytes ...

DNA bytes:
    u32 hash("dna matrix 1.0"), u32 gender_hash, u32 variant_hash, u32 0,
    u16 part_count, u16 blends_per_part (4), u16 unknown, u16 max_head_id,
    then part_count*4 (u16 value, u16 head_id) entries, interleaved:
    entry i -> part i % part_count, blend slot i // part_count.

We only ever rewrite the blend table, which has a fixed size, so the rest of
the file (hair, skin, eyes, materials, loadout) is preserved byte for byte.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import zstandard

CHF_SIZE = 4096
MAGIC = 0x4242
MODDED_MARKER = b"diogotr7"
DNA_OFFSET = 4 + 4 + 16 + 16  # u64 size prefix sits here

FACE_PARTS = [
    "EyebrowLeft", "EyebrowRight", "EyeLeft", "EyeRight", "Nose",
    "EarLeft", "EarRight", "CheekLeft", "CheekRight", "Mouth",
    "Jaw", "Crown", "Neck",
]


# ── CRC-32C (Castagnoli), pure Python ───────────────────────────────────────
def _make_table():
    poly = 0x82F63B78
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ poly if c & 1 else c >> 1
        table.append(c)
    return table


_CRC_TABLE = _make_table()


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    t = _CRC_TABLE
    for b in data:
        crc = t[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


DNA_MAGIC = crc32c(b"dna matrix 1.0")


class ChfError(Exception):
    pass


@dataclass
class Dna:
    gender_hash: int
    variant_hash: int
    part_count: int
    blends_per_part: int
    header_unknown: int
    max_head_id: int
    # parts[part_name] = [(value, head_id)] * 4
    parts: dict[str, list[tuple[int, int]]] = field(default_factory=dict)

    @property
    def part_names(self) -> list[str]:
        return FACE_PARTS[: self.part_count]

    def weights(self, part: str) -> dict[int, float]:
        """Normalised head weights for one face part."""
        out: dict[int, float] = {}
        for value, head in self.parts[part]:
            if value:
                out[head] = out.get(head, 0.0) + value / 65535.0
        s = sum(out.values())
        return {h: w / s for h, w in out.items()} if s else out


# Material slots are crc32(lowercase(port) + "_skinitemport") (StarBreaker).
SLOT_EYES = 0xA047885E
SLOT_EYEBROW = 0x078AC8BD
SLOT_BEARD = 0x9B274D93
SLOT_HAIR = 0x6C836947
SLOT_HEAD = 0xA98BEB34
EYE_COLOR = 0x442A34AC          # colour param on the eye material


@dataclass
class ColorParam:
    slot: int        # material slot hash
    sub: int         # sub-material index
    name: int        # param name hash
    offset: int      # byte offset of the RGBA value in the payload
    rgba: tuple


@dataclass
class ChfFile:
    flags: bytes
    payload: bytearray
    dna: Dna

    # ── reading ────────────────────────────────────────────────────────────
    @classmethod
    def from_bytes(cls, raw: bytes) -> "ChfFile":
        if len(raw) != CHF_SIZE:
            raise ChfError(f"expected {CHF_SIZE} bytes, got {len(raw)}")
        magic, = struct.unpack_from("<H", raw, 0)
        if magic != MAGIC:
            raise ChfError(f"bad magic {magic:#06x}")
        flags = raw[2:4]
        crc, comp_size, _decomp = struct.unpack_from("<III", raw, 4)
        if crc32c(raw[16:]) != crc:
            raise ChfError("CRC mismatch - file is corrupt")
        payload = bytearray(
            zstandard.ZstdDecompressor().decompress(
                raw[16:16 + comp_size], max_output_size=1 << 20)
        )
        return cls(flags, payload, _parse_dna(payload))

    @classmethod
    def load(cls, path: str | Path) -> "ChfFile":
        return cls.from_bytes(Path(path).read_bytes())

    # ── writing ────────────────────────────────────────────────────────────
    def set_part(self, part: str, blends: list[tuple[int, int]]):
        if part not in self.dna.part_names:
            return  # template has no such part (e.g. Neck on v7 files)
        if len(blends) != 4:
            raise ValueError("need exactly 4 (value, head_id) blends")
        self.dna.parts[part] = [(int(v), int(h)) for v, h in blends]

    # ── material colours (edited in place; size never changes) ─────────────
    def colors(self) -> list[ColorParam]:
        try:
            return _parse_colors(bytes(self.payload))
        except (struct.error, ChfError):
            return []

    def get_color(self, slot: int, name: int):
        for c in self.colors():
            if c.slot == slot and c.name == name:
                return c.rgba
        return None

    def set_color(self, slot: int, name: int, rgb) -> bool:
        """Set an existing colour parameter. False if the template has none."""
        done = False
        for c in self.colors():
            if c.slot == slot and c.name == name:
                r, g, b = (int(max(0, min(255, round(v)))) for v in rgb[:3])
                self.payload[c.offset:c.offset + 4] = bytes([r, g, b, c.rgba[3]])
                done = True
        return done

    def to_bytes(self) -> bytes:
        _write_dna(self.payload, self.dna)
        comp = zstandard.ZstdCompressor(level=1).compress(bytes(self.payload))
        if 16 + len(comp) > CHF_SIZE - len(MODDED_MARKER):
            raise ChfError("compressed character too large for a .chf")
        out = bytearray(CHF_SIZE)
        struct.pack_into("<H", out, 0, MAGIC)
        out[2:4] = self.flags
        struct.pack_into("<II", out, 8, len(comp), len(self.payload))
        out[16:16 + len(comp)] = comp
        out[-len(MODDED_MARKER):] = MODDED_MARKER
        struct.pack_into("<I", out, 4, crc32c(bytes(out[16:])))
        return bytes(out)

    def save(self, path: str | Path):
        Path(path).write_bytes(self.to_bytes())


def _parse_dna(payload: bytes) -> Dna:
    female, male = struct.unpack_from("<II", payload, 0)
    if female != 2 or male not in (7, 8):
        raise ChfError(f"unsupported chf version {female}/{male}")
    dna_size, = struct.unpack_from("<Q", payload, DNA_OFFSET)
    o = DNA_OFFSET + 8
    magic, gender, variant, zero = struct.unpack_from("<IIII", payload, o)
    if magic != DNA_MAGIC:
        raise ChfError("DNA block not found")
    pc, bpp, unk, maxh = struct.unpack_from("<HHHH", payload, o + 16)
    if bpp != 4 or pc > len(FACE_PARTS):
        raise ChfError(f"unexpected DNA layout parts={pc} blends={bpp}")
    if dna_size != 24 + pc * 4 * 4:
        raise ChfError("DNA size does not match its header")
    names = FACE_PARTS[:pc]
    parts = {n: [(0, 0)] * 4 for n in names}
    p = o + 24
    for i in range(pc * 4):
        value, head = struct.unpack_from("<HH", payload, p + i * 4)
        slots = list(parts[names[i % pc]])
        slots[i // pc] = (value, head)
        parts[names[i % pc]] = slots
    return Dna(gender, variant, pc, bpp, unk, maxh, parts)


def _parse_colors(p: bytes) -> list[ColorParam]:
    """Walk loadout + materials (layout from StarBreaker's chf crate)."""
    dna_size, = struct.unpack_from("<Q", p, DNA_OFFSET)
    o = DNA_OFFSET + 8 + dna_size + 8          # + total_itemport_count

    def port(o):
        child_count, = struct.unpack_from("<I", p, o + 20)
        o += 28
        for _ in range(child_count):
            o = port(o)
        return o

    o = port(o)
    if struct.unpack_from("<I", p, o)[0] != 5:
        raise ChfError("unexpected material marker")
    o += 4
    out = []
    while len(p) - o >= 4 and struct.unpack_from("<I", p, o)[0] != 0:
        slot, = struct.unpack_from("<I", p, o)
        o += 4 + 16 + 4 + 16
        n, = struct.unpack_from("<I", p, o)
        o += 4
        if struct.unpack_from("<I", p, o)[0] != 5:
            raise ChfError("unexpected sub-material marker")
        o += 4
        for i in range(n):
            o += 4
            tc, = struct.unpack_from("<I", p, o)
            o += 4 + tc * 21
            pc, = struct.unpack_from("<Q", p, o)
            o += 8 + pc * 12
            cc, = struct.unpack_from("<Q", p, o)
            o += 8
            for _ in range(cc):
                name, = struct.unpack_from("<I", p, o)
                out.append(ColorParam(slot, i, name, o + 4, tuple(p[o + 4:o + 8])))
                o += 12
            if i < n - 1:
                o += 4
            elif len(p) - o >= 4 and struct.unpack_from("<I", p, o)[0] == 5:
                o += 4
    return out


def _write_dna(payload: bytearray, dna: Dna):
    o = DNA_OFFSET + 8
    used = max((h for bl in dna.parts.values() for v, h in bl), default=0)
    dna.max_head_id = max(dna.max_head_id, used)
    struct.pack_into("<H", payload, o + 22, dna.max_head_id)
    names = dna.part_names
    p = o + 24
    for i in range(dna.part_count * 4):
        value, head = dna.parts[names[i % dna.part_count]][i // dna.part_count]
        struct.pack_into("<HH", payload, p + i * 4, value, head)


def quantize(weights: dict[int, float]) -> list[tuple[int, int]]:
    """{head_id: weight} (<=4 heads) -> 4 (value, head_id) slots summing to 65535."""
    items = sorted(((h, w) for h, w in weights.items() if w > 0),
                   key=lambda x: -x[1])[:4]
    if not items:
        raise ValueError("no weights")
    total = sum(w for _, w in items)
    vals = [int(round(w / total * 65535)) for _, w in items]
    vals[0] += 65535 - sum(vals)
    slots = [(v, h) for v, (h, _) in zip(vals, items)]
    while len(slots) < 4:
        slots.append((0, items[0][0]))
    return slots
