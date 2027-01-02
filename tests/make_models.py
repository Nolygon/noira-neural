# Makes the tiny models that `tests.na` uses, one for each format of weights. Their weights are random, so they only say nonsense, but
# llama.cpp has to say the same nonsense. CONTRIBUTING.md says how to use this.
import collections
import math
import random
import struct
import sys

HEADS, SHARED, LAYERS = 4, 2, 2
# For layers that keep a state.
STATE, PARTS = 16, 4
# For gpt-oss, whose heads are wider than their part of a word.
EXPERTS, ASKED, EACH, WINDOW = 6, 3, 32, 12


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
    if kind == "bools":
        return text(name) + struct.pack("<IIQ", 9, 7, len(value)) + struct.pack(f"<{len(value)}?", *value)
    code, letter = {"int": (4, "I"), "number": (6, "f"), "bool": (7, "?")}[kind]
    return text(name) + struct.pack("<I" + letter, code, value)


# What the 16 values of four bits stand for.
MXFP4 = [s * x for s in (1, -1) for x in (0, 0.5, 1, 1.5, 2, 3, 4, 6)]


def half(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def pack_q4_K(x):
    parts = [x[i:i + 32] for i in range(0, 256, 32)]
    lows = [max(0, -min(p)) for p in parts]
    sizes = [(max(p) + low) / 15 for p, low in zip(parts, lows)]
    step, low_step = half(max(sizes) / 63), half(max(lows) / 63)
    a, b = [min(63, round(s / step)) for s in sizes], [min(63, round(low / low_step)) for low in lows]
    n = [max(0, min(15, round((v + low_step * b[i]) / (step * max(a[i], 1))))) for i, p in enumerate(parts) for v in p]
    head = [a[i] | a[i + 4] >> 4 << 6 for i in range(4)] + [b[i] | b[i + 4] >> 4 << 6 for i in range(4)]
    head += [a[i + 4] & 15 | (b[i + 4] & 15) << 4 for i in range(4)]
    return struct.pack("<ee140B", step, low_step, *head, *(n[q + i] | n[q + 32 + i] << 4 for q in range(0, 256, 64) for i in range(32)))


def pack_q6_K(x):
    sizes = [max(map(abs, x[i:i + 16])) / 31 for i in range(0, 256, 16)]
    step = half(max(sizes) / 127)
    # Some sizes are below 0, as in real files.
    sizes = [max(1, min(127, round(s / step))) * (-1) ** i for i, s in enumerate(sizes)]
    n = [max(-32, min(31, round(v / (step * sizes[i // 16])))) + 32 for i, v in enumerate(x)]
    low = [n[q + i] & 15 | (n[q + 64 + i] & 15) << 4 for q in (0, 128) for i in range(64)]
    high = [sum((n[q + k * 32 + i] >> 4) << 2 * k for k in range(4)) for q in (0, 128) for i in range(32)]
    return struct.pack("<192B16be", *low, *high, *sizes, step)


def pack(kind, row):
    if kind == "f32":
        return struct.pack(f"<{len(row)}f", *row)
    if kind == "f16":
        return struct.pack(f"<{len(row)}e", *row)
    out = b""
    if kind in ("q4_K", "q6_K"):
        return b"".join((pack_q4_K if kind == "q4_K" else pack_q6_K)(row[at:at + 256]) for at in range(0, len(row), 256))
    for at in range(0, len(row), 32):
        block = row[at:at + 32]
        most = max(block, key=abs)
        if kind == "q8_0":
            scale = abs(most) / 127
            out += struct.pack("<e32b", scale, *(max(-127, min(127, round(x / scale))) for x in block))
        elif kind == "mxfp4":
            # The largest number is 6 times the scale.
            power = math.ceil(math.log2(abs(most) / 6)) + 127
            n = [min(range(16), key=lambda k: abs(MXFP4[k] * 2.0 ** (power - 127) - x)) for x in block]
            out += struct.pack("<17B", power, *(n[i] | n[i + 16] << 4 for i in range(16)))
        elif kind == "q5_0":
            scale = most / -16
            n = [max(0, min(31, int(x / scale + 16.5))) for x in block]
            fifth = sum((x >> 4) << i for i, x in enumerate(n))
            out += struct.pack("<eI16B", scale, fifth, *(n[i] & 15 | (n[i + 16] & 15) << 4 for i in range(16)))
        else:
            scale = most / -8
            n = [max(0, min(15, int(x / scale + 8.5))) for x in block]
            out += struct.pack("<e16B", scale, *(n[i] | n[i + 16] << 4 for i in range(16)))
    return out


# Joins the neighbours that a text has most often, so that other cuts between its words would give other tokens.
def merges_of(parts, count):
    out = []
    while len(out) < count:
        pairs = collections.Counter(zip(parts, parts[1:]))
        a, b = max(pairs, key=lambda p: (pairs[p], p))
        out.append(a + " " + b)
        joined = []
        for part in parts:
            if joined and joined[-1] == a and part == b:
                joined[-1] = a + b
            else:
                joined.append(part)
        parts = joined
    return out


# Gemma 4 writes a space as this sign, has a token for each byte that no other one has, and cuts a text only where its lines end.
SPACE = "\u2581"


def gemma_tokens():
    with open(sys.argv[1] + "/long.txt", encoding="utf8") as f:
        letters = list(f.read().replace(" ", SPACE).replace("\n", ""))
    signs = [("<pad>", 3), ("<eos>", 3), ("<bos>", 3), ("<unk>", 3), ("<mask>", 3)] + [(f"<0x{b:02X}>", 6) for b in range(256)]
    signs += [("\n" * n, 1) for n in range(1, 4)] + [("<b>", 4), ("</b>", 4), ("</b></b>", 4)]
    # It can name a pair twice, and then the first place counts.
    merges = merges_of(letters, 200) + [SPACE + " " + SPACE, SPACE * 2 + " " + SPACE * 2]
    names = sorted({x for x in letters + list("abcdefghijklmnopqrstuvwxyz" + SPACE) + [chr(x) for x in range(33, 127)]})
    names += [n for n in dict.fromkeys(m.replace(" ", "") for m in merges) if n not in names]
    signs += [(n, 1) for n in names]
    signs += [("<|turn>", 3), ("<turn|>", 3), ("<|think|>", 3)]
    signs += [(n, 4) for n in ("<|channel>", "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", '<|"|>')]
    return [n for n, _ in signs], [k for _, k in signs], merges


# The text part of Gemma 4. Its heads are twice as wide and share one key in the layers that look at all words, and those have no table for values.
def gemma(path, kind):
    arch = "gemma4"
    width, inner = (256, 256) if kind == "q4_K" else (64, 96)
    rnd = random.Random(arch + kind)
    tokens, kinds, merges = gemma_tokens()
    narrow = [True, False, True]
    shared = [SHARED if n else 1 for n in narrow]
    each = [width // HEADS if n else width // HEADS * 2 for n in narrow]
    facts = [fact("general.architecture", "text", arch), fact("general.name", "text", f"tiny {arch} {kind}")]
    facts += [fact(f"{arch}.{n}", "int", x) for n, x in [
        ("block_count", len(narrow)), ("context_length", 1024), ("embedding_length", width), ("feed_forward_length", inner),
        ("embedding_length_per_layer_input", 0), ("attention.head_count", HEADS), ("attention.key_length", each[1]),
        ("attention.value_length", each[1]), ("attention.key_length_swa", each[0]), ("attention.value_length_swa", each[0]),
        ("rope.dimension_count", each[1]), ("rope.dimension_count_swa", each[0]), ("attention.sliding_window", WINDOW), ("attention.shared_kv_layers", 0)]]
    facts += [fact(f"{arch}.{n}", "number", x) for n, x in [
        ("rope.freq_base", 1e6), ("rope.freq_base_swa", 10000.0), ("attention.layer_norm_rms_epsilon", 1e-6), ("final_logit_softcapping", 30.0)]]
    facts += [fact(arch + ".attention.head_count_kv", "ints", shared), fact(arch + ".attention.sliding_window_pattern", "bools", narrow)]
    facts += [fact("tokenizer.ggml.model", "text", "gemma4"), fact("tokenizer.ggml.tokens", "texts", tokens), fact("tokenizer.ggml.token_type", "ints", kinds),
        fact("tokenizer.ggml.merges", "texts", merges), fact("tokenizer.ggml.bos_token_id", "int", 2), fact("tokenizer.ggml.eos_token_id", "int", 1),
        fact("tokenizer.ggml.add_bos_token", "bool", True), fact("tokenizer.ggml.add_space_prefix", "bool", False),
        fact("tokenizer.chat_template", "text", "<|turn>")]
    tables = [("token_embd.weight", width, len(tokens), kind), ("output_norm.weight", width, 0, "f32"), ("rope_freqs.weight", each[1] // 2, 0, "f32")]
    for i, size in enumerate(each):
        tables += [(f"blk.{i}.{n}.weight", width, 0, "f32") for n in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")]
        tables += [(f"blk.{i}.{n}.weight", size, 0, "f32") for n in ("attn_q_norm", "attn_k_norm")]
        tables += [(f"blk.{i}.{n}.weight", a, b, kind) for n, a, b in [
            ("attn_q", width, HEADS * size), ("attn_k", width, shared[i] * size), ("attn_v", width, shared[i] * size), ("attn_output", HEADS * size, width),
            ("ffn_gate", width, inner), ("ffn_up", width, inner), ("ffn_down", inner, width)] if narrow[i] or n != "attn_v"]
        tables.append((f"blk.{i}.layer_output_scale.weight", 1, 0, "f32"))
    write(path, rnd, tables, facts, "q4_K")


def model(path, arch, cut, kind, tied):
    hybrid = arch == "granitehybrid"
    oss = arch == "gpt-oss"
    # Weights with 256 together need a wider model, and files with them mix formats.
    WIDTH, INNER = (256, 512) if kind == "q4_K" else (64, 96)
    rnd = random.Random(arch + kind)
    signs, more = [], 256
    for b in range(256):
        if b < 33 or 126 < b < 161 or b == 173:
            signs.append(chr(more))
            more += 1
        else:
            signs.append(chr(b))
    merges = ["Ġ t", "Ġt h", "Ġth e", "a n", "Ġ c", "Ġc a", "Ġca t", "l l", "Ä ĩ", "h Ãł"]
    if oss:
        with open(sys.argv[1] + "/long.txt", "rb") as f:
            merges = merges_of([signs[b] for b in f.read()], 300)
    tokens = signs + [m.replace(" ", "") for m in merges]
    special = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    if oss:
        special = ["<|startoftext|>", "<|endoftext|>", "<|constrain|>", "<|channel|>", "<|start|>", "<|end|>", "<|message|>", "<|call|>", "<|return|>"]
    kinds = [1] * len(tokens) + [3] * len(special)
    tokens += special
    layers = 3 if hybrid else LAYERS
    facts = [
        fact("general.architecture", "text", arch), fact("general.name", "text", f"tiny {arch} {kind}"),
        fact(arch + ".block_count", "int", layers), fact(arch + ".context_length", "int", 1024 if oss else 256),
        fact(arch + ".embedding_length", "int", WIDTH), fact(arch + ".feed_forward_length", "int", INNER),
        fact(arch + ".attention.head_count", "int", HEADS), fact(arch + ".attention.head_count_kv", *(("ints", [0, SHARED, 0]) if hybrid else ("int", SHARED))),
        fact(arch + ".rope.freq_base", "number", 150000.0 if oss else 10000.0), fact(arch + ".attention.layer_norm_rms_epsilon", "number", 1e-5),
        fact("tokenizer.ggml.model", "text", "gpt2"), fact("tokenizer.ggml.pre", "text", cut),
        fact("tokenizer.ggml.tokens", "texts", tokens), fact("tokenizer.ggml.token_type", "ints", kinds),
        fact("tokenizer.ggml.merges", "texts", merges), fact("tokenizer.ggml.eos_token_id", "int", len(tokens) - 1),
        fact("tokenizer.ggml.add_bos_token", "bool", False),
        fact("tokenizer.chat_template", "text", "<|start|><|channel|>" if oss else "<|im_start|>"),
    ]
    if oss:
        facts += [fact(f"{arch}.{n}", "int", x) for n, x in [
            ("attention.key_length", EACH), ("attention.value_length", EACH), ("attention.sliding_window", WINDOW), ("expert_count", EXPERTS),
            ("expert_used_count", ASKED), ("expert_feed_forward_length", INNER), ("rope.scaling.original_context_length", 64)]]
        facts += [fact(f"{arch}.rope.scaling.{n}", "number", x) for n, x in [("factor", 32.0), ("yarn_beta_fast", 32.0), ("yarn_beta_slow", 1.0)]]
        facts.append(fact(arch + ".rope.scaling.type", "text", "yarn"))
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
        if oss:
            wide, less = HEADS * EACH, SHARED * EACH
            # As in the real file, only the experts have 4 bits.
            other = "q8_0" if kind == "mxfp4" else kind
            tables += [(f"blk.{i}.{n}.weight", a, b, k) for n, a, b, k in [
                ("attn_norm", WIDTH, 0, "f32"), ("attn_q", WIDTH, wide, other), ("attn_k", WIDTH, less, other), ("attn_v", WIDTH, less, other),
                ("attn_output", wide, WIDTH, other), ("attn_sinks", HEADS, 0, "f32"), ("post_attention_norm", WIDTH, 0, "f32"),
                ("ffn_gate_inp", WIDTH, EXPERTS, "f32"), ("ffn_gate_exps", WIDTH, (INNER, EXPERTS), kind),
                ("ffn_up_exps", WIDTH, (INNER, EXPERTS), kind), ("ffn_down_exps", INNER, (WIDTH, EXPERTS), kind)]]
            tables += [(f"blk.{i}.{n}.bias", a, b, "f32") for n, a, b in [
                ("attn_q", wide, 0), ("attn_k", less, 0), ("attn_v", less, 0), ("attn_output", WIDTH, 0), ("ffn_gate_inp", EXPERTS, 0),
                ("ffn_gate_exps", INNER, EXPERTS), ("ffn_up_exps", INNER, EXPERTS), ("ffn_down_exps", WIDTH, EXPERTS)]]
            continue
        tables += [(f"blk.{i}.{n}.weight", a, b, k) for n, a, b, k in [("attn_norm", WIDTH, 0, "f32")] + look + [
            ("ffn_norm", WIDTH, 0, "f32"), ("ffn_gate", WIDTH, INNER, kind),
            ("ffn_up", WIDTH, INNER, kind), ("ffn_down", INNER, WIDTH, kind)]]
        if arch == "qwen2":
            tables += [(f"blk.{i}.attn_{n}.bias", a, 0, "f32") for n, a in [("q", WIDTH), ("k", each), ("v", each)]]
    write(path, rnd, tables, facts)


def write(path, rnd, tables, facts, queries="q5_0"):
    head, data = b"", b""
    for name, columns, rows, how in tables:
        if how == "q4_K" and any(n in name for n in ("attn_v", "ffn_down", "output.w")):
            how = "q6_K"
        if how == "q4_K" and "attn_q" in name:
            how = queries
        if how == "mxfp4" and "exps" not in name:
            how = "q8_0"
        data += bytes(-len(data) % 32)
        sizes = [columns, *rows] if isinstance(rows, tuple) else [columns, rows] if rows else [columns]
        rows = math.prod(sizes[1:])
        head += text(name) + struct.pack(f"<I{len(sizes)}QIQ", len(sizes), *sizes, {"f32": 0, "f16": 1, "q4_0": 2, "q5_0": 6, "q8_0": 8, "q4_K": 12, "q6_K": 14, "mxfp4": 39}[how], len(data))
        # A state has to fade, so what says how fast is below 0.
        middle, wide = (1.0, 0.2) if "norm" in name or "scale" in name else (-1.0, 0.2) if "ssm_a" in name else (0.0, 0.2)
        if name == "rope_freqs.weight":
            # Only the first quarter turns.
            data += pack(how, [1.0 if k < columns // 4 else 1e30 for k in range(columns)])
            continue
        for _ in range(rows):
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
model(sys.argv[1] + "/q4_k_m.gguf", "llama", "smollm", "q4_K", False)
model(sys.argv[1] + "/experts.gguf", "gpt-oss", "gpt-4o", "f16", False)
model(sys.argv[1] + "/experts-mxfp4.gguf", "gpt-oss", "gpt-4o", "mxfp4", False)
gemma(sys.argv[1] + "/gemma.gguf", "f16")
gemma(sys.argv[1] + "/gemma-q8_0.gguf", "q8_0")
gemma(sys.argv[1] + "/gemma-q4_k_m.gguf", "q4_K")
