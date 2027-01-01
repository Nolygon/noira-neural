# noira-neural

Runs language models on your own computer. It is a library for [Noira](https://github.com/Nolygon/Noira), with a small program to try it. The program is one file of about 170 KB and needs nothing else.

**Status:** the first version. It works, and it is checked against llama.cpp, and it is about as fast as llama.cpp, except for reading with 16-bit models and with small models on several cores. Names can still change.

## Try it

Build the program with Noira 0.3.202 or later. It has no release yet and is still on the branch [claude/project-thread-505m5k](https://github.com/Nolygon/Noira/tree/claude/project-thread-505m5k), so [build it yourself](https://github.com/Nolygon/Noira#readme) from there:

```sh
noira build main.na --out build/noira-neural
```

Then get a model, such as [Qwen2.5 0.5B with 8 bits](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf) (676 MB), and ask it something:

```
$ build/noira-neural chat qwen2.5-0.5b-instruct-q8_0.gguf "Thủ đô của Việt Nam là gì?"
Thủ đô của Việt Nam là Hà Nội.
```

Without a question, it asks for one after the other and remembers the conversation. `build/noira-neural --help` lists the rest.

## Use it in a program

Put `libraries/neural` next to your program:

```
use neural

fn main()
  let model = try neural.open_model("model.gguf")
  let talk = neural.new_talk(model, 2048)
  try neural.ask(model, talk, "What is the capital of Vietnam?")
  while neural.next_piece(model, talk)
    write(talk.piece)
    flush()
  print("")
```

`talk.heat = 0.7` makes answers differ, and `talk.seed` chooses which one you get. The comments in [neural.na](libraries/neural/neural.na) describe every function.

## What works

| | |
|---|---|
| Files | GGUF, version 2 and 3. The weights stay in the file, and the system only loads what is used |
| Models | The kinds `llama` and `qwen2`. Tried with Qwen2.5 0.5B and SmolLM2 135M |
| Weights | 32 and 16 bits, and 8 and 4 bits as `Q8_0` and `Q4_0` |
| Tokens | The ways of Qwen 2 and SmolLM. Other models with these kinds, such as Llama 3, cut text differently and are refused for now |
| Devices | The processor, with all its cores on Windows and Linux for x64, and one core elsewhere |

A file that it can't use gets a message that says why.

Next come faster 16-bit models, then graphics cards through Vulkan, more kinds of models, and weights with 3 bits and fewer.

## Is it right?

- **Tokens** are the same as those of llama.cpp for 217,000 tokens of documents, mixed languages, emoji and random characters.
- **Scores:** for one token with 8-bit or 4-bit weights, the tiny models in `tests` get the scores of llama.cpp to within 0.001%. Over longer texts, rounding makes the two drift apart. With 8 and 4 bits, that was 1 to 5% for Qwen2.5. Both are about equally far from what the 16-bit model says, and with 16 bits they are within 0.1% of each other.
- **Answers** that always take the best token can therefore take another turn than those of llama.cpp when two words are about equally good.
- **The same everywhere:** Noira rounds the same way on every system and processor, so the same model, text and seed are meant to give the same answer. A test compares the bits.

## How fast is it?

Tokens in a second, on a cloud computer with a Xeon at 2.3 GHz. Each pair has noira-neural first, then llama.cpp, which was built for AVX2, as most PCs have it. On processors with more than that, such as AVX-512 or AMX, it can be faster than here.

| Model | Writing, 1 core | Writing, 4 cores | Reading, 1 core | Reading, 4 cores | Memory in MB |
|---|---|---|---|---|---|
| SmolLM2 135M, 8 bits | 61 / 53 | 163 / 157 | 300 / 294 | 857 / 1,082 | 246 / 216 |
| Qwen2.5 0.5B, 8 bits | 20 / 17 | 62 / 40 | 104 / 101 | 302 / 209 to 385 | 612 / 740 |
| Qwen2.5 0.5B, 4 bits | 22 / 24 | 73 / 53 | 129 / 103 | 419 / 384 | 440 / 697 |
| Qwen2.5 0.5B, 16 bits | 13 / 14 | 42 / 40 | 62 / 99 | 221 / 371 | 1,057 / 1,302 |

Other programs on the same computer change these numbers, most of all with 4 cores. Where one tool varied a lot between runs, both ends are there.

The question has about 280 tokens, and 32 are written. The memory includes the part of the file that was used, and room for 2,048 tokens. The quality is the same: over the text of the test, both are equally surprised by the next token, to within 0.2%. [CONTRIBUTING.md](CONTRIBUTING.md#measuring) says how to measure it.

These numbers are without guesses. By default, the program also guesses the next tokens from what was said before, and checks several of them together. The answer stays exactly the same. With Qwen2.5 on 4 cores, repeating a text with corrections went about twice as fast. Other answers gain less, or nothing when little repeats. llama.cpp can guess as well, but that isn't compared here.

## License

[Apache 2.0](LICENSE). [NOTICES.txt](libraries/neural/NOTICES.txt) has the license of the list of letters, which comes from Unicode. Models have licenses of their own.
