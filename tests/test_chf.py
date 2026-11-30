import pytest
from scfacematch.chf import ChfFile, ChfError, quantize, crc32c
from synth import make_chf


def test_crc32c_known_vector():
    assert crc32c(b"123456789") == 0xE3069283


@pytest.mark.parametrize("parts,ver", [(13, 8), (12, 7)])
def test_roundtrip_and_patch(parts, ver):
    raw = make_chf(part_count=parts, male_version=ver)
    c = ChfFile.from_bytes(raw)
    assert c.dna.part_count == parts
    assert c.dna.weights("Nose") == {3: 1.0}
    before = bytes(c.payload)
    c.set_part("Nose", quantize({5: 0.7, 9: 0.3}))
    c.set_part("Neck", quantize({7: 1.0}))  # ignored on v7 (12 parts)
    out = c.to_bytes()
    assert len(out) == 4096
    d = ChfFile.from_bytes(out)
    w = d.dna.weights("Nose")
    assert abs(w[5] - 0.7) < 1e-4 and abs(w[9] - 0.3) < 1e-4
    assert d.dna.weights("Jaw") == {3: 1.0}
    # nothing outside the DNA blend table changed
    after = bytes(d.payload)
    assert len(after) == len(before)
    diff = [i for i in range(len(before)) if before[i] != after[i]]
    dna_start = 48 + 24
    assert all(dna_start - 2 <= i < dna_start + parts * 16 for i in diff)
    assert after.endswith(b"REST-OF-CHARACTER" * 20)
    assert d.flags == c.flags


def test_corrupt_detected():
    raw = bytearray(make_chf())
    raw[100] ^= 0xFF
    with pytest.raises(ChfError):
        ChfFile.from_bytes(bytes(raw))


def test_quantize():
    q = quantize({1: 0.5, 2: 0.25, 3: 0.15, 4: 0.07, 5: 0.03})
    assert len(q) == 4 and sum(v for v, _ in q) == 65535
    assert [h for _, h in q] == [1, 2, 3, 4]
    q = quantize({8: 1.0})
    assert q[0] == (65535, 8) and all(v == 0 for v, _ in q[1:])
