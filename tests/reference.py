# Does what `reference.cpp` does, with a finished build of llama.cpp instead of a compiler: its folder with `llama.dll` or `libllama.so` comes first.
#
#   python tests/reference.py FOLDER MODEL.gguf THREADS COUNT [exact] < TEXT
#
# llama.cpp keeps what it remembers in 16 bits and takes a shortcut when words look at each other. With `exact` it does neither.
# The two records below are those of build 13880. Another build can have other fields, and then `llama.h` says which.
import ctypes as c
import os
import sys
import time


class ModelParams(c.Structure):
    _fields_ = [(n, c.c_void_p) for n in ("devices", "overrides")] + [
        (n, c.c_int32) for n in ("gpu_layers", "split", "load", "lazy", "main_gpu")] + [
        (n, c.c_void_p) for n in ("tensor_split", "progress", "progress_data", "kv")] + [
        (n, c.c_bool) for n in ("vocab_only", "check", "extra_bufts", "no_host", "no_alloc", "mtp")]


class ContextParams(c.Structure):
    _fields_ = [(n, c.c_uint32) for n in ("ctx", "batch", "ubatch", "seq_max", "rs_seq", "outputs", "outputs_seq")] + [
        (n, c.c_int32) for n in ("threads", "threads_batch", "type", "rope", "pooling", "attention", "flash")] + [
        (n, c.c_float) for n in ("base", "scale", "ext", "attn", "fast", "slow")] + [("orig", c.c_uint32)] + [
        (n, c.c_void_p) for n in ("eval", "eval_data")] + [(n, c.c_int32) for n in ("type_k", "type_v", "type_act")] + [
        ("moe_cache", c.c_size_t), ("moe_share", c.c_float), ("moe_host", c.c_size_t), ("kv_dir", c.c_void_p),
        ("abort", c.c_void_p), ("abort_data", c.c_void_p)] + [
        (n, c.c_bool) for n in ("embeddings", "offload", "no_perf", "op_offload", "swa_full", "unified")] + [
        ("samplers", c.c_void_p), ("n_samplers", c.c_size_t), ("other", c.c_void_p)]


class Batch(c.Structure):
    _fields_ = [("count", c.c_int32)] + [(n, c.c_void_p) for n in ("token", "embd", "pos", "n_seq", "seq", "logits")]


def load(folder):
    folder = os.path.abspath(folder)
    windows = os.name == "nt"
    if windows:
        os.add_dll_directory(folder)
    ggml = c.CDLL(os.path.join(folder, "ggml.dll" if windows else "libggml.so"))
    ggml.ggml_backend_load_all_from_path(folder.encode())
    l = c.CDLL(os.path.join(folder, "llama.dll" if windows else "libllama.so"))
    l.llama_model_default_params.restype = ModelParams
    l.llama_context_default_params.restype = ContextParams
    l.llama_model_load_from_file.argtypes = [c.c_char_p, ModelParams]
    l.llama_init_from_model.argtypes = [c.c_void_p, ContextParams]
    l.llama_decode.argtypes = [c.c_void_p, Batch]
    l.llama_batch_get_one.restype = Batch
    l.llama_get_logits_ith.argtypes = [c.c_void_p, c.c_int32]
    l.llama_get_logits_ith.restype = c.POINTER(c.c_float)
    l.llama_model_get_vocab.argtypes = l.llama_vocab_n_tokens.argtypes = [c.c_void_p]
    for f in (l.llama_model_load_from_file, l.llama_init_from_model, l.llama_model_get_vocab):
        f.restype = c.c_void_p
    l.llama_tokenize.argtypes = [c.c_void_p, c.c_char_p, c.c_int32, c.c_void_p, c.c_int32, c.c_bool, c.c_bool]
    l.quiet = c.CFUNCTYPE(None, c.c_int, c.c_char_p, c.c_void_p)(lambda *_: None)
    l.llama_log_set(l.quiet, None)
    l.llama_backend_init()
    return l


def open_model(l, path, vocab_only=False):
    params = l.llama_model_default_params()
    params.vocab_only = vocab_only
    # As the file has them, and not in an order of its own.
    params.extra_bufts = False
    model = l.llama_model_load_from_file(path.encode(), params)
    if not model:
        sys.exit(f"llama.cpp can't open {path}")
    return model


def tokens_of(l, model, data, special=False):
    room = (c.c_int32 * (len(data) + 8))()
    count = l.llama_tokenize(l.llama_model_get_vocab(model), data, len(data), room, len(room), True, special)
    return list(room[:count])


def decode(l, context, tokens):
    block = (c.c_int32 * len(tokens))(*tokens)
    if l.llama_decode(context, l.llama_batch_get_one(block, len(tokens))):
        sys.exit("llama.cpp can't go on")


def main():
    folder, path, threads, count = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    l = load(folder)
    model = open_model(l, path)
    tokens = tokens_of(l, model, sys.stdin.buffer.read())
    print(*tokens, end=" \n")
    if count == 0 or not tokens:
        return
    params = l.llama_context_default_params()
    params.ctx = params.batch = params.ubatch = 2048
    params.threads = params.threads_batch = threads
    if sys.argv[5:] == ["exact"]:
        params.type_k = params.type_v = params.flash = 0
    context = l.llama_init_from_model(model, params)
    words = l.llama_vocab_n_tokens(l.llama_model_get_vocab(model))
    start = time.perf_counter()
    decode(l, context, tokens)
    scores = now = l.llama_get_logits_ith(context, -1)[:words]
    read = time.perf_counter()
    for i in range(count):
        best = now.index(max(now))
        print(best, end=" ")
        if i + 1 < count:
            decode(l, context, [best])
            now = l.llama_get_logits_ith(context, -1)[:words]
    wrote = time.perf_counter()
    print()
    for s in scores:
        print(f"{s:.6g}")
    print(f"read {len(tokens) / (read - start):.1f} a second, wrote {(count - 1) / (wrote - read):.1f} a second")


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="\n")
    main()
