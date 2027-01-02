# noira-neural

Runs language models on your own computer. It is a library for [Noira](https://github.com/Nolygon/Noira), with a small program to try it. The program is one file of about 550 KB and needs nothing else.

**Status:** the first version. It works and is checked against llama.cpp. With `Q8_0` and `Q4_0` it is faster than llama.cpp built for AVX2. With `Q4_K_M` it reads questions a little faster and writes about a tenth more slowly. With 16 bits it reads questions much more slowly. Names can still change.

## Try it

Build the program with Noira 0.3.232 or later. It has no release yet, so [build it yourself](https://github.com/Nolygon/Noira#readme) from `main`:

```sh
noira build main.na --out build/noira-neural
```

Then get a model, such as [Qwen2.5 0.5B with 8 bits](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf) (676 MB), and ask it something:

```
$ build/noira-neural chat qwen2.5-0.5b-instruct-q8_0.gguf "Thủ đô của Việt Nam là gì?"
Thủ đô của Việt Nam là Hà Nội.
```

Without a question, it asks for one after the other and remembers the conversation. `build/noira-neural --help` lists the rest.

## Serve it to other programs

```sh
build/noira-neural serve qwen2.5-0.5b-instruct-q8_0.gguf --port 8080
```

Programs that speak OpenAI's API can then use `http://127.0.0.1:8080/v1`, on this computer only:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

It has `GET /health`, `GET /v1/models` and `POST /v1/chat/completions` with `messages` (texts), `temperature`, `top_p`, `seed`, `max_tokens`, `max_completion_tokens`, `reasoning_effort` (low, medium or high, for gpt-oss and Gemma 4), `response_format`, `stream` and `stream_options.include_usage`. Tools, images, `stop` and the like get a 400 that says so. `--room` and `--card` work as above.

- With `response_format` of the type `json_object` or `json_schema`, the answer is always JSON that can be read, and with a schema it fits that. Only when `finish_reason` is `length` did the answer run out of tokens, and then its JSON isn't whole. A model that thinks may not even have begun it.
- A schema can use `type`, also a list of types, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `enum` and `const` without objects or lists in them, and `anyOf`. It has an object or a list at the top, up to 20 levels, 5,000 parts and 1,000 fixed values. Anything else that would change which answers are right, such as `$ref`, `pattern` or `minimum`, gets a 400. The properties come in the order of the schema, `strict` makes no difference, and `additionalProperties` is allowed unless the schema says `false`.
- It answers one conversation at a time, and up to 16 more wait. While it reads a long conversation, nothing else is answered, not even `/health`.
- Web pages can't use it, not even those from this computer: a request with an `http` or `https` origin, or with a `Host` other than `localhost`, `127.0.0.1` or `[::1]`, gets a 403. There is no key, so other programs and users of this computer can use it.
- It works on Windows and Linux. The HTTP server in `libraries/infernoir` and the JSON reader in `libraries/json` are copies from Infernoir v0.0.15. The copy of the server was changed to listen on 127.0.0.1 only, and to know the name of status 403.

## Use it in a program

Put `libraries/neural`, `libraries/lem` and `libraries/json` next to your program, in its folder `libraries`:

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

`talk.heat = 0.7` makes answers differ, and `talk.seed` chooses which one you get. `neural.ask_turns` answers a whole conversation with its system text, questions and earlier answers.

gpt-oss thinks before it answers. `next_piece` only gives the answer, so the first piece can take a while. `talk.effort` is "low", "medium" or "high", and `talk.most` also counts the thoughts. Gemma 4 works the same, but doesn't think at all with "low".

To get JSON, set a form before the question. An empty schema stands for any JSON object:

```
  talk.form = try neural.json_form("pets", "", "{\"type\":\"array\",\"items\":{\"type\":\"string\"}}")
```

`talk.form.done` says whether the JSON is whole. Guesses and helpers work as before.

The comments in [neural.na](libraries/neural/neural.na) describe every function.

## What works

| | |
|---|---|
| Files | GGUF, version 2 and 3. The weights stay in the file, and the system only loads what is used |
| Models | The kinds `llama`, `qwen2`, `granitehybrid`, which mixes Mamba 2 with attention, `gpt-oss`, whose layers have several experts, and `gemma4` for texts, in the sizes 12B and 31B. Gemma 4 E2B, E4B and 26B-A4B are refused for now. Tried with Qwen2.5 0.5B and 1.5B, SmolLM2 135M, [Granite 4.0 H 350M](https://huggingface.co/ibm-granite/granite-4.0-h-350m-GGUF) and [gpt-oss 20B](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF), which needs about 12 GB of free memory, or of a graphics card with `--card`, and Gemma 4 12B in Q4_K_M, which needs about 9 GB |
| Weights | 32 and 16 bits, 8 bits as `Q8_0`, 4 bits as `Q4_0`, files with `Q4_K_M` in their name, which mix `Q4_K`, `Q6_K` and sometimes `Q5_0`, and `MXFP4`, in which gpt-oss comes |
| Tokens | The ways of Qwen 2, SmolLM, Granite 4, GPT-4o and Gemma 4. Models that cut text in another way, such as Llama 3, are refused for now |
| Devices | The processor, with all its cores on Windows and Linux for x64, and one core elsewhere. With `--card`, a graphics card through Vulkan, except for models that keep a state. Weights in Q4_K, Q6_K, Q8_0 and MXFP4 stay as small there as in the file, and others take 32 bits each. Before anything goes there, it checks whether the card has enough memory, and otherwise says how long a conversation would fit. gpt-oss 20B with `--room 32768` takes about 13 GB there |

A file that it can't use gets a message that says why.

Next come faster 16-bit models, more formats that stay small on graphics cards, more kinds of models, and weights with 3 bits and fewer.

## Is it right?

- **Tokens** are the same as those of llama.cpp for 217,000 tokens of documents, mixed languages, emoji and random characters.
- **Scores:** for one token with 8-bit or 4-bit weights, the tiny models in `tests` get the scores of llama.cpp to within 0.001%. Over longer texts, rounding makes the two drift apart. With 8 and 4 bits, that was 1 to 5% for Qwen2.5. Both are about equally far from what the 16-bit model says, and with 16 bits they are within 0.1% of each other.
- **Answers** that always take the best token can therefore take another turn than those of llama.cpp when two words are about equally good.
- **The same everywhere:** Noira rounds the same way on every system and processor, so the same model, text and seed are meant to give the same answer. A test compares the bits.

## How fast is it?

Tokens in a second, on a cloud computer with a Xeon at 2.3 GHz. Each pair has noira-neural first, then llama.cpp, which was built for AVX2, as most PCs have it. On processors with more than that, such as AVX-512 or AMX, it can be faster than here.

| Model | Writing, 1 core | Writing, 4 cores | Reading, 1 core | Reading, 4 cores | Memory in MB |
|---|---|---|---|---|---|
| SmolLM2 135M, 8 bits | 86 / 57 | 227 / 187 | 380 / 313 | 1,186 / 1,134 | 244 / 216 |
| Qwen2.5 0.5B, 8 bits | 27 / 17 | 77 / 45 | 125 / 98 | 414 / 378 | 613 / 739 |
| Qwen2.5 0.5B, 4 bits | 31 / 24 | 96 / 54 | 177 / 104 | 565 / 387 | 441 / 696 |
| Qwen2.5 0.5B, 16 bits | 13 / 14 | 44 / 38 | 63 / 95 | 231 / 368 | 1,059 / 1,302 |
| Granite 4.0 H 350M, 8 bits | 32 / 24 | 90 / 64 | 150 / 120 | 536 / 454 | 423 / 441 |
| Qwen2.5 1.5B, Q4_K_M | 8.5 / 9.5 | 26 / 30 | 38 / 37 | 144 / 140 | 1,121 / 1,789 |

Other programs on the same computer change these numbers by up to a tenth, most of all with 4 cores.

The question has about 280 tokens, and 32 are written. For Granite it has 225, because it has nothing to add to the whole text, and for Q4_K_M 140. The memory includes the part of the file that was used, and room for 2,048 tokens. The quality is the same: over the text of the test, both are equally surprised by the next token, to within 0.5%. [CONTRIBUTING.md](CONTRIBUTING.md#measuring) says how to measure it.

These numbers are without guesses. By default, the program also guesses the next tokens from what was said before, and checks several of them together. It measures itself how often such guesses are right and what checking them takes, and stops where it doesn't pay. The answer stays exactly the same. A model that keeps a state, such as Granite 4.0 H, can't take back a wrong guess, so it gets none. With Qwen2.5 0.5B on 4 cores, repeating a text with corrections went 1.65 times as fast, code about 6% faster, and a story 2% slower. llama.cpp can guess as well, but that isn't compared here.

On a graphics card, llama.cpp is still much faster, above all at reading. Tokens in a second on a GeForce RTX 4070 Ti SUPER in a PC with Windows, noira-neural first, then llama.cpp b13880 with Vulkan:

| Model | Reading 280 | Reading 10,000 | Writing |
|---|---|---|---|
| Qwen2.5 1.5B, Q4_K_M | 3,048 / 15,014 | 2,560 / 18,010 | 152 / 420 |
| Gemma 4 12B, Q4_K_M | 479 / 2,691 | 504 / 3,491 | 38 / 75 |
| gpt-oss 20B, MXFP4 | 1,431 / 4,668 | 1,198 / 6,599 | 109 / 190 |

Both wrote 64 tokens: noira-neural after a text of 560, and llama.cpp in `llama-bench` from an empty conversation. After 10,000 tokens, noira-neural writes 98, 35 and 80. llama.cpp's numbers for gpt-oss changed a lot between runs: it wrote 64 to 190, and the table has its best ones. It uses the matrix units of the card, which shaders in Noira can't reach yet.

With `--helper SMALL.gguf`, a smaller model with the same tokens guesses too, which also keeps the answer. Qwen2.5 0.5B helped Qwen2.5 1.5B to write code about 15 to 20% faster, and a story about 10% slower. It is meant for larger models, which weren't tried yet.

### And PyTorch?

PyTorch 2.16 ran Qwen2.5 0.5B as 32-bit numbers on the same computer, held to AVX2:

| | Writing, 1 core | Writing, 4 cores | Reading, 1 core | Reading, 4 cores |
|---|---|---|---|---|
| noira-neural, 4 bits | 29 | 91 | 186 | 596 |
| noira-neural, 8 bits | 25 | 75 | 133 | 445 |
| PyTorch, 32 bits | 8 | 24 | 137 | 515 |

So PyTorch still reads faster than 8 bits with 4 cores. Without that limit, it uses AVX-512 and more here, and reads much faster still. Its own way to 8 bits reads faster too, but made the model much worse: the surprise over the test's text went from 3.2 to 5.0.

## License

[Apache 2.0](LICENSE). [NOTICES.txt](libraries/neural/NOTICES.txt) has the license of the list of letters, which comes from Unicode. Models have licenses of their own.
