// Asks llama.cpp the same as `noira-neural`, to compare the two. CONTRIBUTING.md says how to build it.
//
//   reference MODEL.gguf THREADS COUNT < TEXT
//
// The first line is the tokens of the text. The second is the COUNT tokens that llama.cpp goes on with when it always takes the best one.
// Then comes a line for each token that the model knows, with its score after the text. The last line says how long it took.
//
//   reference MODEL.gguf THREADS surprise < TEXT
//
// says how much the text surprises the model: the mean of -ln(share) that it gave each token before it saw it. Less is better.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    std::string text{std::istreambuf_iterator<char>(std::cin), {}};
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model * model = llama_model_load_from_file(argv[1], llama_model_default_params());
    if (!model) return 1;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(text.size() + 8);
    tokens.resize(llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false));
    const bool surprise = std::string(argv[3]) == "surprise";
    const int count = surprise ? 1 : std::stoi(argv[3]);
    if (!surprise) {
        for (auto t : tokens) printf("%d ", t);
        printf("\n");
    }
    if (count == 0 || tokens.empty()) return 0;
    llama_context_params params = llama_context_default_params();
    params.n_ctx = 2048;
    params.n_batch = params.n_ubatch = 2048;
    params.n_threads = params.n_threads_batch = std::stoi(argv[2]);
    llama_context * context = llama_init_from_model(model, params);
    const int words = llama_vocab_n_tokens(vocab);
    if (surprise) {
        double sum = 0;
        for (size_t i = 0; i + 1 < tokens.size(); i++) {
            if (llama_decode(context, llama_batch_get_one(&tokens[i], 1))) return 1;
            const float * s = llama_get_logits_ith(context, -1);
            const double most = *std::max_element(s, s + words);
            double all = 0;
            for (int t = 0; t < words; t++) all += std::exp(s[t] - most);
            sum += std::log(all) + most - s[tokens[i + 1]];
        }
        printf("surprise %.4f\n", sum / (tokens.size() - 1));
        return 0;
    }
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double start = now();
    if (llama_decode(context, llama_batch_get_one(tokens.data(), tokens.size()))) return 1;
    std::vector<float> scores(llama_get_logits_ith(context, -1), llama_get_logits_ith(context, -1) + words);
    const double read = now();
    for (int i = 0; i < count; i++) {
        const float * now_scores = llama_get_logits_ith(context, -1);
        llama_token best = 0;
        for (int t = 1; t < words; t++) if (now_scores[t] > now_scores[best]) best = t;
        printf("%d ", best);
        if (i + 1 < count && llama_decode(context, llama_batch_get_one(&best, 1))) return 1;
    }
    const double wrote = now();
    printf("\n");
    for (float s : scores) printf("%.6g\n", s);
    printf("read %.1f a second, wrote %.1f a second\n", tokens.size() / (read - start), (count - 1) / (wrote - read));
}
