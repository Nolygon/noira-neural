# Writes a model again with all weights as 32-bit numbers, to see how far the math with few bits is from the exact one. It needs `pip install gguf`.
#
#   python3 tests/as_f32.py MODEL.gguf F32.gguf
import struct
import sys

import numpy
from gguf import GGUFReader, quants

source, target = sys.argv[1:3]
tables = GGUFReader(source).tensors
# The facts stay as they are, and the list of tables comes after them.
with open(source, "rb") as f:
    head = f.read(min(t.field.offset for t in tables))
with open(target, "wb") as f:
    at = 0
    for t in tables:
        name, sizes = t.name.encode(), t.shape.tolist()
        head += struct.pack("<Q", len(name)) + name + struct.pack(f"<I{len(sizes)}QIQ", len(sizes), *sizes, 0, at)
        at += (t.n_elements * 4 + 31) // 32 * 32
    f.write(head + bytes(-len(head) % 32))
    for t in tables:
        data = quants.dequantize(numpy.array(t.data), t.tensor_type).astype("<f4").tobytes()
        f.write(data + bytes(-len(data) % 32))
