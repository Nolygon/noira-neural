# Working on noira-neural

```sh
noira test tests.na                       # whole models, against llama.cpp
noira test libraries/neural/formats.na    # weights
noira test libraries/neural/curves.na     # powers and logarithms
noira build main.na --out build/noira-neural
```

## How it fits together

- `neural.na` has what programs use, and the records `Model` and `Talk`.
- `gguf.na` opens a file, reads what is in it and trusts nothing there. The weights stay in the file.
- `tokens.na` turns text into tokens and back. `letters.txt` says which characters are letters, and which are numbers.
- `layers.na` is the model itself. It never asks for the format of weights or for the device.
- `formats.na` has the formats of weights, and `cpu.na` all the math for the processor. `eights.na` has that for the formats in Q4_K_M files, and `states.na` for layers that keep a state, as Mamba 2 does.
- `pick.na` picks the next token, and `guess.na` guesses some that could follow, so that the layers can work on them together.

**A new format** needs a name in `Format`, its sizes and `unpack` in `formats.na`, and a branch in `dot_rows` in `cpu.na`. **A new device** gets files with the functions of `cpu.na`, `eights.na` and `states.na`. Neither changes `layers.na`.

## Comparing with llama.cpp

The tiny models in `tests` have random weights, and the `.txt` files say what llama.cpp makes of them. To make both again, build llama.cpp without shared libraries (`-DBUILD_SHARED_LIBS=OFF`), then `tests/reference.cpp` with its `include` and `ggml/include` folders and its libraries `llama`, `ggml`, `ggml-cpu` and `ggml-base`:

```sh
python3 tests/make_models.py tests
./reference tests/q8_0.gguf 1 20 < tests/text.txt | sed '$d' > tests/q8_0.txt
./reference tests/q8_0.gguf 1 1 < tests/one.txt | sed '$d' > tests/q8_0-one.txt
```

The answers for `q4_k_m.gguf` come from the same model with 32-bit numbers, which `tests/as_f32.py` makes.

`compare.na` does the same with any model and text:

```sh
noira build compare.na --out build/compare
./reference MODEL.gguf 1 40 < TEXT.txt > REFERENCE.txt
build/compare MODEL.gguf TEXT.txt REFERENCE.txt
```

Without `REFERENCE.txt`, it says how much the text surprises the model: the mean of `-ln` of the share that each next token got. Less is better, and `./reference MODEL.gguf 4 surprise < TEXT.txt` says the same for llama.cpp.

## Measuring

`tests/bench.py` measures speed, memory and surprise next to llama.cpp, on Linux. With `--other`, an older build of the program takes part too:

```sh
python3 tests/bench.py build/noira-neural build/compare ./reference MODEL.gguf --other OLDER
```

The fast loops in `cpu.na` depend on how they are written. After a change there, `noira check main.na --speed neural` must not list any function whose name begins with `row_`, `four_` or `three_`.

## Commits

Commits are named `vX.Y.Z: What changed`, and each one raises the version in `neural.na`.
