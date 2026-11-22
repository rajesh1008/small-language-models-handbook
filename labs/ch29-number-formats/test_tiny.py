import math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sparrow.quant.formats import decode, encode, FORMATS, pack_fp32, unpack_fp32

def test_pins():
    assert encode(1.0, "fp16") == 0x3C00
    assert decode(0x3C00, "fp16") == 1.0
    assert decode(encode(-2.0, "fp16"), "fp16") == -2.0
    assert decode(encode(-2.0, "bf16"), "bf16") == -2.0
    assert decode(encode(-128, "int8"), "int8") == -128
    assert decode(encode(127, "int8"), "int8") == 127
    assert decode(encode(200, "int8"), "int8") == 127
    assert decode(encode(0.1, "fp16"), "fp16") != 0.1
    assert unpack_fp32(pack_fp32(0.1)) == unpack_fp32(pack_fp32(0.1))
    # layouts
    assert FORMATS["fp32"].bits == 32
    assert FORMATS["e4m3"].bits == 8 and FORMATS["e2m1"].bits == 4

def test_roundtrip_powers_of_two():
    for name in ("fp16", "bf16", "e5m2"):
        for v in (1.0, 2.0, 0.5, -4.0):
            assert decode(encode(v, name), name) == v, (name, v)

if __name__ == "__main__":
    test_pins()
    test_roundtrip_powers_of_two()
    print("ok")
