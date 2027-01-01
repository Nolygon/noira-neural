# Makes the tiny models that `tests.na` uses, one for each format of weights. Their weights are random, so they only say nonsense, but
# llama.cpp has to say the same nonsense. CONTRIBUTING.md says how to use this.
import random
import struct
import sys

WIDTH, INNER, HEADS, SHARED, LAYERS = 64, 96, 4, 2, 2
# For layers that keep a state.
STATE, PARTS = 16, 4


def text(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def fact(name, kind, value):
    if kind == "text":
        return text(name) + struct.pack("<I", 8) + text(value)
    if kind == "texts":
        return text(name) + struct.pack("<IIQ", 9, 8, len(value)) + b"".join(map(text, value))
    if kind == "ints":
        return text(name) + struct.pack("<IIQ", 9, 5, len(value)) + struct.pack(f"<{len(value)}i", *value)
    code, letter = {"int": (4, "I"), "number": (6, "f"), "bool": (7, "?")}[kind]
    return text(name) + struct.pack("<I" + letter, code, value)


def pack(kind, row):
    if kind == "f32":
        return struct.pack(f"<{len(row)}f", *row)
    if kind == "f16":
        return struct.pack(f"<{len(row)}e", *row)
    out = b""
    for at in range(0, len(row), 32):
        block = row[at:at + 32]
        most = max(block, key=abs)
        if kind == "q8_0":
            scale = abs(most) / 127
            out += struct.pack("<e32b", scale, *(max(-127, min(127, round(x / scale))) for x in block))
        else:
            scale = most / -8
            n = [max(0, min(15, int(x / scale + 8.5))) for x in block]
            out += struct.pack("<e16B", scale, *(n[i] | n[i + 16] << 4 for i in range(16)))
    return out


def model(path, arch, cut, kind, tied):
    hybrid = arch == "granitehybrid"
    rnd = random.Random(arch + kind)
    signs, more = [], 256
    for b in range(256):
        if b < 33 or 126 < b < 161 or b == 173:
            signs.append(chr(more))
            more += 1
        else:
            signs.append(chr(b))
    merges = ["Ġ t", "Ġt h", "Ġth e", "a n", "Ġ c", "Ġc a", "Ġca t", "l l", "Ä ĩ", "h Ãł"]
    tokens = signs + [m.replace(" ", "") for m in merges]
    kinds = [1] * len(tokens) + [3] * 3
    tokens += ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    layers = 3 if hybrid else LAYERS
    facts = [
        fact("general.architecture", "text", arch), fact("general.name", "text", f"tiny {arch} {kind}"),
        fact(arch + ".block_count", "int", layers), fact(arch + ".context_length", "int", 256),
        fact(arch + ".embedding_length", "int", WIDTH), fact(arch + ".feed_forward_length", "int", INNER),
        fact(arch + ".attention.head_count", "int", HEADS), fact(arch + ".attention.head_count_kv", *(("ints", [0, SHARED, 0]) if hybrid else ("int", SHARED))),
        fact(arch + ".rope.freq_base", "number", 10000.0), fact(arch + ".attention.layer_norm_rms_epsilon", "number", 1e-5),
        fact("tokenizer.ggml.model", "text", "gpt2"), fact("tokenizer.ggml.pre", "text", cut),
        fact("tokenizer.ggml.tokens", "texts", tokens), fact("tokenizer.ggml.token_type", "ints", kinds),
        fact("tokenizer.ggml.merges", "texts", merges), fact("tokenizer.ggml.eos_token_id", "int", len(tokens) - 1),
        fact("tokenizer.ggml.add_bos_token", "bool", False),
        fact("tokenizer.chat_template", "text", "<|im_start|>"),
    ]
    if hybrid:
        facts += [fact(f"{arch}.{n}", "number", x) for n, x in [
            ("attention.scale", 0.1), ("embedding_scale", 12.0), ("residual_scale", 0.246), ("logit_scale", 3.0)]]
        facts += [fact(f"{arch}.ssm.{n}", "int", x) for n, x in [
            ("conv_kernel", 4), ("state_size", STATE), ("group_count", 1), ("inner_size", 2 * WIDTH), ("time_step_rank", PARTS)]]
        facts.append(fact(arch + ".rope.scaling.finetuned", "bool", False))
    each = WIDTH // HEADS * SHARED
    tables = [("token_embd.weight", WIDTH, len(tokens), kind), ("output_norm.weight", WIDTH, 0, "f32")]
    if not tied:
        tables.append(("output.weight", WIDTH, len(tokens), kind))
    for i in range(layers):
        if hybrid and i != 1:
            mixed = 2 * WIDTH + 2 * STATE
            look = [("ssm_in", WIDTH, 2 * WIDTH + mixed + PARTS, kind), ("ssm_conv1d", 4, mixed, "f32"),
                    ("ssm_norm", 2 * WIDTH, 0, "f32"), ("ssm_out", 2 * WIDTH, WIDTH, kind)]
            tables += [(f"blk.{i}.{n}", a, b, "f32") for n, a, b in [
                ("ssm_a", 1, PARTS), ("ssm_d", 1, PARTS), ("ssm_dt.bias", PARTS, 0), ("ssm_conv1d.bias", mixed, 0)]]
        else:
            look = [("attn_q", WIDTH, WIDTH, kind), ("attn_k", WIDTH, each, kind), ("attn_v", WIDTH, each, kind),
                    ("attn_output", WIDTH, WIDTH, kind)]
        tables += [(f"blk.{i}.{n}.weight", a, b, k) for n, a, b, k in [("attn_norm", WIDTH, 0, "f32")] + look + [
            ("ffn_norm", WIDTH, 0, "f32"), ("ffn_gate", WIDTH, INNER, kind),
            ("ffn_up", WIDTH, INNER, kind), ("ffn_down", INNER, WIDTH, kind)]]
        if arch == "qwen2":
            tables += [(f"blk.{i}.attn_{n}.bias", a, 0, "f32") for n, a in [("q", WIDTH), ("k", each), ("v", each)]]
    head, data = b"", b""
    for name, columns, rows, how in tables:
        data += bytes(-len(data) % 32)
        sizes = [columns, rows] if rows else [columns]
        head += text(name) + struct.pack(f"<I{len(sizes)}QIQ", len(sizes), *sizes, {"f32": 0, "f16": 1, "q4_0": 2, "q8_0": 8}[how], len(data))
        # A state has to fade, so what says how fast is below 0.
        middle, wide = (1.0, 0.2) if "norm" in name else (-1.0, 0.2) if "ssm_a" in name else (0.0, 0.2)
        for _ in range(max(rows, 1)):
            data += pack(how, [rnd.gauss(middle, wide) for _ in range(columns)])
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tables), len(facts)) + b"".join(facts) + head
    with open(path, "wb") as f:
        f.write(out + bytes(-len(out) % 32) + data)


model(sys.argv[1] + "/f32.gguf", "llama", "smollm", "f32", True)
model(sys.argv[1] + "/f16.gguf", "qwen2", "qwen2", "f16", True)
model(sys.argv[1] + "/q8_0.gguf", "qwen2", "qwen2", "q8_0", False)
model(sys.argv[1] + "/q4_0.gguf", "llama", "smollm", "q4_0", False)
model(sys.argv[1] + "/hybrid.gguf", "granitehybrid", "dbrx", "f32", True)
model(sys.argv[1] + "/hybrid-q8_0.gguf", "granitehybrid", "dbrx", "q8_0", True)
