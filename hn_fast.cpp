// hn_fast.cpp -- heart-nano (sanoTTS) with supercharged CPU/GPU pipeline (2026-11-25).
// Upgrades over 2026-11-17:
//   - FastFrontend: calls espeak_SetVoiceByName("en-us") ONCE at startup instead of every punctuation chunk!
//   - NEON front-end (duration + acoustic token stages) with packed weights & fused SiLU/residual.
//   - Mega-fused Cortex-A72 8x12 NEON decoder + L1-resident ConvNeXt + fused paired head -> exp/sincos -> radix-8x8x8 4-frame NEON iFFT.
//   - Fused GPU post-processing (cf -> exp/sincos -> radix-8x8x8 4-frame NEON iFFT).
//   - Direct NEON 4-frame-gather OLA + DC filter (no folded/env buffers).
//   - Fused persistent-pool NEON finish_audio + direct int16 WAV output (no float<->int16 round-trips).
//   - O(1) static symbol table for word timestamps.
#include "engine/community_models/sanotts/frontend.h"
#include "engine/community_models/sanotts/runtime.h"
#include "engine/framework/audio/fft.h"
#include "engine/framework/audio/istft_graph.h"
#include "engine/framework/audio/wav_writer.h"
#include "gguf.h"
#include "ggml.h"
#include "host_copy.h"
#include "noise_copy.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <malloc.h>
#include <map>
#include <memory>
#include <poll.h>
#include <sstream>
#include <string_view>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>

extern "C" {
int hn_cpu_decode(const float ** w, const float * x, int T, int a, int b, int threads, float * spec);
int hn_cpu_decode_complex(const float ** w, const float * x, int T, int threads, float * spec);
int hn_cpu2_decode(const float ** w, const float * x, int T, int threads, float * out, int cplx);
int hn_cpu2_decode_framed(const float ** w, const float * x, int T, int threads, float * framed_out);
int hn_cpu2_complex_from_cf(const float * cf, int T, int Tp, int threads, float * out);
int hn_cpu2_cf_to_framed(const float * cf, int T, int Tp, int threads, float * framed_out);
void hn_cpu2_set_engine(int mode, int mask);
void hn_cpu2_copy(float * dst, const float * src, size_t n, int threads);
void hn_front_init(const float ** dur_w, const float ** aco_w);
void hn_front_run(int is_acoustic, const int32_t * tok, const float * feats, int n, int threads, float * out);
void hn_ola_dc(const float * framed, int T, int threads, float * out);
void hn_float_to_pcm16(const float * src, size_t n, int16_t * dst, int threads);
void hn_finish_audio(const float * merged, size_t n_samp, int16_t * pcm_out,
                     float target_gain, int gate_on, double gate_db,
                     int lift_on, double cons_db, double hf_hz, double hf_share, int threads);
}

using namespace engine::models::sanotts;

// ============================================================================
// FastFrontend: bit-identical to SanoTtsFrontend::encode, but selects the
// eSpeak voice ONCE at startup instead of re-loading it on every clause!
// ============================================================================
namespace fast_fe {

constexpr int kEspeakPhonemesIpaTie = 0x02 | (0x01 << 7) | (0x0361 << 8);
constexpr std::string_view kTieDefault = "͡";
constexpr std::string_view kTieMisaki = "^";
constexpr std::string_view kSyllabic = "̩";
constexpr std::string_view kPunctuationMarks = "!'(),-.:;?\"";

static constexpr std::array<const char *, 59> kSymbols = {
    " ", "!", "\"", "(", ")", ",", ".", ":", ";",
    "?", "A", "I", "O", "T", "W", "Y", "b",
    "d", "f", "h", "i", "j", "k", "l", "m",
    "n", "p", "s", "t", "u", "v", "w", "z",
    "æ", "ð", "ŋ", "ɐ", "ɑ",
    "ɔ", "ə", "ɛ", "ɜ", "ɡ",
    "ɪ", "ɹ", "ʃ", "ʊ", "ʌ",
    "ʒ", "ʤ", "ʧ", "ˈ", "ˌ",
    "θ", "ᵊ", "ᵻ", "—", "“",
    "”",
};

static inline const char * symbol_for_id_fast(int32_t id) {
    if (id >= 3 && id < 62) return kSymbols[id - 3];
    return "";
}

static const std::unordered_map<std::string, int32_t> & vocabulary() {
    static const std::unordered_map<std::string, int32_t> table = [] {
        std::unordered_map<std::string, int32_t> out;
        int32_t id = 3;
        for (const char * s : kSymbols) out.emplace(s, id++);
        return out;
    }();
    return table;
}

static void replace_all(std::string & value, std::string_view from, std::string_view to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = value.find(from, pos)) != std::string::npos) {
        value.replace(pos, from.size(), to);
        pos += to.size();
    }
}

static std::string apply_e2m(std::string ps) {
    static const std::array<std::pair<const char *, const char *>, 20> kE2M = {{
        {"ʔˌn̩", "ʔn"}, {"ʔn̩", "ʔn"},
        {"a^ɪ", "I"}, {"a^ʊ", "W"}, {"d^ʒ", "ʤ"},
        {"e^ɪ", "A"}, {"t^ʃ", "ʧ"}, {"ɔ^ɪ", "Y"},
        {"ə^l", "ᵊl"},
        {"ʲo", "jo"}, {"ʲə", "jə"}, {"e", "A"}, {"ʲ", ""},
        {"ɚ", "əɹ"}, {"r", "ɹ"}, {"x", "k"}, {"ç", "k"},
        {"ɐ", "ə"}, {"ɬ", "l"}, {"̃", ""},
    }};
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    ps.erase(ps.begin(), std::find_if(ps.begin(), ps.end(), not_space));
    ps.erase(std::find_if(ps.rbegin(), ps.rend(), not_space).base(), ps.end());
    for (const auto & [from, to] : kE2M) replace_all(ps, from, to);
    size_t at = 0;
    while ((at = ps.find(kSyllabic, at)) != std::string::npos) {
        size_t start = at;
        while (start > 0 && (static_cast<unsigned char>(ps[start - 1]) & 0xC0U) == 0x80U) --start;
        if (start == at || std::isspace(static_cast<unsigned char>(ps[start])) != 0) {
            ps.erase(at, kSyllabic.size()); continue;
        }
        ps.erase(at, kSyllabic.size());
        ps.insert(start, "ᵊ");
        at = start + std::strlen("ᵊ");
    }
    replace_all(ps, "o^ʊ", "O");
    replace_all(ps, "ɜːɹ", "ɜɹ");
    replace_all(ps, "ɜː", "ɜɹ");
    replace_all(ps, "ɪə", "iə");
    replace_all(ps, "ː", "");
    replace_all(ps, "o", "ɔ");
    replace_all(ps, "ɾ", "T");
    replace_all(ps, "ʔ", "t");
    replace_all(ps, "^", "");
    return ps;
}

static bool is_punct(char ch) { return kPunctuationMarks.find(ch) != std::string_view::npos; }
static bool is_space(char ch) { return std::isspace(static_cast<unsigned char>(ch)) != 0; }

struct MarkIndex { std::string mark; char position = 'I'; };

static std::pair<std::vector<std::string>, std::vector<MarkIndex>> preserve_punctuation(const std::string & line) {
    std::vector<std::pair<size_t, size_t>> runs;
    size_t i = 0;
    while (i < line.size()) {
        if (!is_space(line[i]) && !is_punct(line[i])) { ++i; continue; }
        size_t end = i; bool has_mark = false;
        while (end < line.size() && (is_space(line[end]) || is_punct(line[end]))) {
            has_mark = has_mark || is_punct(line[end]); ++end;
        }
        if (has_mark) runs.emplace_back(i, end);
        i = end;
    }
    if (runs.empty()) return {{line}, {}};
    if (runs.size() == 1 && runs[0].first == 0 && runs[0].second == line.size()) return {{}, {{line, 'A'}}};
    std::vector<MarkIndex> marks; marks.reserve(runs.size());
    for (size_t idx = 0; idx < runs.size(); ++idx) {
        char pos = 'I';
        if (idx == 0 && runs[idx].first == 0) pos = 'B';
        else if (idx + 1 == runs.size() && runs[idx].second == line.size()) pos = 'E';
        marks.push_back({line.substr(runs[idx].first, runs[idx].second - runs[idx].first), pos});
    }
    std::vector<std::string> chunks;
    std::string rest = line;
    for (const auto & mark : marks) {
        const size_t at = rest.find(mark.mark);
        if (at == std::string::npos) { chunks.push_back(rest); rest.clear(); continue; }
        chunks.push_back(rest.substr(0, at));
        rest.erase(0, at + mark.mark.size());
    }
    chunks.push_back(rest);
    chunks.erase(std::remove_if(chunks.begin(), chunks.end(), [](const std::string & s) { return s.empty(); }), chunks.end());
    return {std::move(chunks), std::move(marks)};
}

static std::string restore_punctuation(std::vector<std::string> chunk_phonemes, std::vector<MarkIndex> marks) {
    std::deque<std::string> text(chunk_phonemes.begin(), chunk_phonemes.end());
    std::deque<MarkIndex> pending(marks.begin(), marks.end());
    std::vector<std::string> out;
    size_t pos = 0;
    while (!text.empty() || !pending.empty()) {
        if (pending.empty()) {
            for (auto & line : text) {
                if (line.empty() || line.back() != ' ') line.push_back(' ');
                out.push_back(std::move(line));
            }
            text.clear();
        } else if (text.empty()) {
            std::string joined;
            for (const auto & mark : pending) joined += mark.mark;
            out.push_back(std::move(joined));
            pending.clear();
        } else if (pos == 0) {
            const auto cur = pending.front(); pending.pop_front();
            if (!text.front().empty() && text.front().back() == ' ') text.front().pop_back();
            const bool ends_sep = !cur.mark.empty() && cur.mark.back() == ' ';
            if (cur.position == 'B') text.front() = cur.mark + text.front();
            else if (cur.position == 'E') { out.push_back(text.front() + cur.mark + (ends_sep ? "" : " ")); text.pop_front(); ++pos; }
            else if (cur.position == 'A') { out.push_back(cur.mark + (ends_sep ? "" : " ")); ++pos; }
            else {
                if (text.size() == 1) text.front() += cur.mark;
                else { auto first = std::move(text.front()); text.pop_front(); text.front() = first + cur.mark + text.front(); }
            }
        } else {
            auto & line = text.front();
            if (line.empty() || line.back() != ' ') line.push_back(' ');
            out.push_back(std::move(line)); text.pop_front(); ++pos;
        }
    }
    std::string res; for (const auto & l : out) res += l;
    return res;
}

static std::string postprocess_espeak_line(std::string line) {
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    line.erase(line.begin(), std::find_if(line.begin(), line.end(), not_space));
    line.erase(std::find_if(line.rbegin(), line.rend(), not_space).base(), line.end());
    std::replace(line.begin(), line.end(), '\n', ' ');
    replace_all(line, "  ", " ");
    std::string squeezed; squeezed.reserve(line.size());
    for (char ch : line) { if (ch == '_' && !squeezed.empty() && squeezed.back() == '_') continue; squeezed.push_back(ch); }
    line = std::move(squeezed);
    replace_all(line, "_ ", " ");
    if (line.find('(') != std::string::npos) {
        std::string unflagged; size_t at = 0;
        while (at < line.size()) {
            if (line[at] == '(') { size_t close = line.find(')', at + 1); if (close != std::string::npos) { at = close + 1; continue; } }
            unflagged.push_back(line[at++]);
        }
        line = std::move(unflagged);
    }
    if (line.empty()) return line;
    std::string out; size_t start = 0;
    while (start <= line.size()) {
        size_t end = line.find(' ', start);
        if (end == std::string::npos) end = line.size();
        std::string word = line.substr(start, end - start);
        word.erase(std::remove(word.begin(), word.end(), '_'), word.end());
        out += word; out.push_back(' ');
        if (end == line.size()) break;
        start = end + 1;
    }
    return out;
}

static std::string rewrite_ties_per_word(const std::string & line_in) {
    std::string line = line_in;
    const auto not_space = [](unsigned char ch) { return std::isspace(ch) == 0; };
    line.erase(line.begin(), std::find_if(line.begin(), line.end(), not_space));
    line.erase(std::find_if(line.rbegin(), line.rend(), not_space).base(), line.end());
    std::replace(line.begin(), line.end(), '\n', ' ');
    replace_all(line, "  ", " ");
    if (line.empty()) return line;
    std::string out; size_t start = 0;
    while (start <= line.size()) {
        size_t end = line.find(' ', start);
        if (end == std::string::npos) end = line.size();
        std::string word = line.substr(start, end - start);
        replace_all(word, kTieDefault, kTieMisaki);
        out += word; out.push_back(' ');
        if (end == line.size()) break;
        start = end + 1;
    }
    return out;
}

struct FastFrontend {
    void * handle = nullptr;
    int (*init_fn)(int, int, const char *, int) = nullptr;
    int (*voice_fn)(const char *) = nullptr;
    const char * (*phon_fn)(const void **, int, int) = nullptr;
    int (*term_fn)() = nullptr;
    int64_t max_tokens = 207;
    bool ok = false;

    bool init(const std::string & lib, const std::string & data, int64_t mt = 207) {
        max_tokens = mt;
        handle = dlopen(lib.c_str(), RTLD_NOW);
        if (!handle) return false;
        init_fn  = (decltype(init_fn))dlsym(handle, "espeak_Initialize");
        voice_fn = (decltype(voice_fn))dlsym(handle, "espeak_SetVoiceByName");
        phon_fn  = (decltype(phon_fn))dlsym(handle, "espeak_TextToPhonemes");
        term_fn  = (decltype(term_fn))dlsym(handle, "espeak_Terminate");
        if (!init_fn || !voice_fn || !phon_fn || !term_fn) return false;
        std::string parent = data;
        while (parent.size() > 1 && parent.back() == '/') parent.pop_back();
        size_t sl = parent.rfind('/');
        parent = (sl != std::string::npos) ? parent.substr(0, sl) : "";
        if (init_fn(2, 0, parent.empty() ? nullptr : parent.c_str(), 0x8000) <= 0) return false;
        if (voice_fn("en-us") != 0) return false;
        ok = true;
        return true;
    }

    ~FastFrontend() {
        if (ok && term_fn) term_fn();
        if (handle) dlclose(handle);
    }

    std::string phonemize_raw(const std::string & text) const {
        std::string out;
        const void * cursor = text.c_str();
        while (cursor && *static_cast<const char *>(cursor)) {
            const void * prev = cursor;
            const char * clause = phon_fn(&cursor, 1, kEspeakPhonemesIpaTie);
            if (!clause) break;
            if (!out.empty()) out += " ";
            out += clause;
            if (cursor == prev) throw std::runtime_error("eSpeak-ng did not advance cursor");
        }
        return out;
    }

    SanoTtsEncoded encode(const std::string & text) const {
        auto [chunks, marks] = preserve_punctuation(text);
        std::vector<std::string> chunk_phonemes;
        chunk_phonemes.reserve(chunks.size());
        for (const auto & ch : chunks) chunk_phonemes.push_back(postprocess_espeak_line(phonemize_raw(ch)));
        const std::string restored = restore_punctuation(std::move(chunk_phonemes), std::move(marks));
        std::string ipa = apply_e2m(rewrite_ties_per_word(restored));

        const auto & vocab = vocabulary();
        SanoTtsEncoded out;
        out.token_ids.reserve(ipa.size() + 2);
        out.token_ids.push_back(1);
        for (size_t i = 0; i < ipa.size();) {
            size_t len = 1;
            const auto lead = static_cast<unsigned char>(ipa[i]);
            if ((lead & 0xF8U) == 0xF0U) len = 4;
            else if ((lead & 0xF0U) == 0xE0U) len = 3;
            else if ((lead & 0xE0U) == 0xC0U) len = 2;
            len = std::min(len, ipa.size() - i);
            const auto found = vocab.find(ipa.substr(i, len));
            if (found != vocab.end()) out.token_ids.push_back(found->second);
            else out.dropped.append(ipa, i, len);
            i += len;
        }
        if (out.token_ids.size() == 1)
            throw std::runtime_error("sanoTTS phonemization produced no symbols in the packaged vocabulary");
        out.token_ids.push_back(2);
        if (static_cast<int64_t>(out.token_ids.size()) > max_tokens)
            throw SanoTtsTooLongError("sanoTTS phoneme sequence too long");
        return out;
    }
};

}  // namespace fast_fe

struct Tensor { std::vector<float> v; std::vector<int64_t> shape; };
static std::map<std::string, Tensor> W;

static void load(const std::string & path) {
    ggml_context * ctx = nullptr;
    gguf_init_params params{false, &ctx};
    gguf_context * g = gguf_init_from_file(path.c_str(), params);
    if (!g) throw std::runtime_error("cannot read " + path);
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const char * name = gguf_get_tensor_name(g, i);
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (t->type != GGML_TYPE_F32) throw std::runtime_error(std::string("not f32: ") + name);
        Tensor out;
        out.v.assign((float *)t->data, (float *)t->data + ggml_nelements(t));
        for (int d = ggml_n_dims(t) - 1; d >= 0; --d) out.shape.push_back(t->ne[d]);
        W[name] = std::move(out);
    }
    gguf_free(g);
    ggml_free(ctx);
}

static const float * w(const std::string & n) {
    auto it = W.find(n);
    if (it == W.end()) throw std::runtime_error("missing tensor " + n);
    return it->second.v.data();
}

static void init_neon_front() {
    std::vector<const float *> dw, aw;
    dw.push_back(w("duration.embedding.weight"));
    dw.push_back(w("duration.input_proj.weight"));
    dw.push_back(w("duration.input_proj.bias"));
    for (int i = 0; i < 3; i++) {
        std::string q = "duration.blocks." + std::to_string(i);
        for (auto s : {".net.0.weight", ".net.0.bias", ".net.2.weight", ".net.2.bias", ".scale"}) dw.push_back(w(q + s));
    }
    dw.push_back(w("duration.output.weight"));
    dw.push_back(w("duration.output.bias"));

    aw.push_back(w("acoustic.embedding.weight"));
    aw.push_back(w("acoustic.token_input_proj.weight"));
    aw.push_back(w("acoustic.token_input_proj.bias"));
    for (int i = 0; i < 3; i++) {
        std::string q = "acoustic.token_blocks." + std::to_string(i);
        for (auto s : {".net.0.weight", ".net.0.bias", ".net.2.weight", ".net.2.bias", ".scale"}) aw.push_back(w(q + s));
    }
    hn_front_init(dw.data(), aw.data());
}

static void merged_embed() {
    const float * E = w("decoder.embed.weight");
    const float * Wo = w("acoustic.output.weight");
    const float * bo = w("acoustic.output.bias");
    const float * N = w("decoder.noise_adapter.weight");
    Tensor f; f.shape = {62, 36, 7}; f.v.assign(62 * 36 * 7, 0.0f);
    for (int o = 0; o < 62; o++)
        for (int k = 0; k < 7; k++) {
            for (int c = 0; c < 31; c++) {
                double s = 0;
                for (int m = 0; m < 100; m++) s += (double)E[(o * 100 + m) * 7 + k] * Wo[m * 31 + c];
                f.v[(o * 36 + c) * 7 + k] = (float)s;
            }
            double s = 0;
            for (int m = 0; m < 100; m++) s += (double)E[(o * 100 + m) * 7 + k] * bo[m];
            f.v[(o * 36 + 31) * 7 + k] = (float)s;
            for (int c = 0; c < 4; c++) f.v[(o * 36 + 32 + c) * 7 + k] = N[(o * 4 + c) * 7 + k];
        }
    Tensor b; b.shape = {62}; b.v.resize(62);
    for (int o = 0; o < 62; o++) b.v[o] = (float)((double)w("decoder.embed.bias")[o] + w("decoder.noise_adapter.bias")[o]);
    W["fused.embed.weight"] = std::move(f);
    W["fused.embed.bias"] = std::move(b);
}

static std::vector<const float *> decoder_order() {
    std::vector<std::string> n = {"acoustic.frame_input_proj.weight", "acoustic.frame_input_proj.bias"};
    for (int i = 0; i < 3; i++) {
        std::string q = "acoustic.frame_blocks." + std::to_string(i);
        for (auto s : {".net.0.weight", ".net.0.bias", ".net.2.weight", ".net.2.bias", ".scale"}) n.push_back(q + s);
    }
    for (auto s : {"fused.embed.weight", "fused.embed.bias", "decoder.norm.weight", "decoder.norm.bias"}) n.push_back(s);
    for (int i = 0; i < 4; i++) {
        std::string q = "decoder.blocks." + std::to_string(i);
        for (auto s : {".dwconv.weight", ".dwconv.bias", ".norm.weight", ".norm.bias", ".pwconv1.weight", ".pwconv1.bias",
                       ".pwconv2.weight", ".pwconv2.bias", ".gamma"}) n.push_back(q + s);
    }
    for (auto s : {"decoder.final_norm.weight", "decoder.final_norm.bias", "decoder.head.weight", "decoder.head.bias"}) n.push_back(s);
    std::vector<const float *> p;
    for (auto & s : n) p.push_back(w(s));
    return p;
}

static bool gpu_decode(const char * path, const std::vector<float> & x, int64_t T, std::vector<float> & spec,
                       bool cf, uint32_t * Tp_out) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return false;
    sockaddr_un addr{}; addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, path, sizeof addr.sun_path - 1);
    auto send_all = [&](const void * p, size_t n) {
        const char * c = (const char *)p;
        while (n) { ssize_t k = send(fd, c, n, MSG_NOSIGNAL); if (k <= 0) return false; c += k; n -= (size_t)k; }
        return true; };
    auto recv_all = [&](void * p, size_t n) {
        char * c = (char *)p;
        while (n) { ssize_t k = recv(fd, c, n, 0); if (k <= 0) return false; c += k; n -= (size_t)k; }
        return true; };
    uint32_t t = (uint32_t)T | (cf ? 0x80000000u : 0u), back = 0;
    const uint32_t Tp = cf ? (uint32_t)((T + 7) / 8 * 8) : (uint32_t)T;
    if (cf) spec.resize((size_t)Tp * 1026);
    bool ok = connect(fd, (sockaddr *)&addr, sizeof addr) == 0 && send_all(&t, 4)
              && send_all(x.data(), (size_t)34 * T * 4) && send_all(x.data() + 35 * T, (size_t)4 * T * 4)
              && recv_all(&back, 4) && back == Tp && recv_all(spec.data(), (size_t)Tp * 1026 * 4);
    *Tp_out = Tp;
    close(fd);
    if (!ok) fprintf(stderr, "hn-fast: GPU decoder unavailable at %s, using the CPU\n", path);
    return ok;
}

struct GpuDirect {
    bool ok = false, istft = false; int fuse = 0, max_t = 0, nw = 0, nops = 0;
    std::vector<uint32_t> ops, ops_twin; int twin = -1;
    int (*run)(const uint32_t *, int, int, double *) = nullptr;
    int (*submit)(const uint32_t *, int, int) = nullptr; int (*wait)(double *) = nullptr;
    float * (*map)(int) = nullptr;
};
static GpuDirect gd;

static void gpu_direct_init(const std::string & plan) {
    std::ifstream f(plan, std::ios::binary);
    auto rd = [&](void * p, size_t n) { f.read((char *)p, (std::streamsize)n); return (bool)f; };
    int32_t magic = 0, nb = 0;
    if (!rd(&magic, 4) || magic != 0x504E4748 || !rd(&nb, 4) || nb < 10 || nb > 16) { fprintf(stderr, "hn-fast: bad GPU plan %s\n", plan.c_str()); return; }
    std::vector<int32_t> chans(nb); int32_t max_t = 0, fuse = 0, nw_f = 0;
    if (!rd(chans.data(), 4 * nb) || !rd(&max_t, 4) || !rd(&fuse, 4) || !rd(&nw_f, 4)) return;
    std::vector<float> pack(nw_f); int32_t shape[2];
    if (!rd(pack.data(), 4 * (size_t)nw_f) || !rd(shape, 8)) return;
    gd.ops.resize((size_t)shape[0] * shape[1]);
    if (!rd(gd.ops.data(), 4 * gd.ops.size())) return;
    const std::string dir = plan.substr(0, plan.rfind('/'));
    const std::string vk = std::getenv("HNFAST_VK_DIR") ? std::getenv("HNFAST_VK_DIR")
                           : std::string(std::getenv("HOME") ? std::getenv("HOME") : "") + "/opt/pios-vulkan";
    if (access((vk + "/lib/libvulkan.so.1").c_str(), R_OK) == 0) {
        setenv("VK_ICD_FILENAMES", (vk + "/icd/broadcom_icd.json").c_str(), 0);
        setenv("XDG_RUNTIME_DIR", "/tmp", 0);
        for (auto l : {"libwayland-client.so.0", "libxshmfence.so.1", "libvulkan.so.1"}) dlopen((vk + "/lib/" + l).c_str(), RTLD_NOW | RTLD_GLOBAL);
    } else {
        setenv("XDG_RUNTIME_DIR", "/tmp", 0);
        dlopen("libvulkan.so.1", RTLD_NOW | RTLD_GLOBAL);
    }
    void * h = dlopen((dir + "/libhngpu.so").c_str(), RTLD_NOW);
    if (!h) { fprintf(stderr, "hn-fast: %s\n", dlerror()); return; }
    auto init = (int (*)(const char *, int, const int *, int, const float *, int))dlsym(h, "hn_init");
    gd.run = (int (*)(const uint32_t *, int, int, double *))dlsym(h, "hn_run");
    gd.map = (float * (*)(int))dlsym(h, "hn_map");
    gd.submit = (int (*)(const uint32_t *, int, int))dlsym(h, "hn_submit"); gd.wait = (int (*)(double *))dlsym(h, "hn_wait");
    const char * p2 = std::getenv("HNFAST_PIPE2");
    const bool twin = !(p2 && std::string(p2) != "2") && nb < 16;
    if (twin) chans.push_back(chans[9]);
    const int nbuf = twin ? nb + 1 : nb;
    if (!init || !gd.run || !gd.map || init((dir + "/shaders").c_str(), nbuf, chans.data(), max_t, pack.data(), nw_f) != 0) {
        fprintf(stderr, "hn-fast: GPU setup failed, using the other paths\n"); return;
    }
    gd.nops = shape[0]; gd.nw = shape[1]; gd.max_t = max_t; gd.fuse = fuse; gd.ok = true;
    if (twin) {
        gd.twin = nb; gd.ops_twin = gd.ops;
        for (int i = 0; i < gd.nops; ++i) for (int k = 1; k <= 2; ++k) if (gd.ops_twin[(size_t)i * gd.nw + k] == 9) gd.ops_twin[(size_t)i * gd.nw + k] = (uint32_t)nb;
    }
    gd.istft = nb >= 12 && gd.ops[(size_t)(gd.nops - 1) * gd.nw] == 5;
    if (gd.istft && !(std::getenv("HNFAST_GPU_ISTFT") && std::string(std::getenv("HNFAST_GPU_ISTFT")) == "1")) { gd.istft = false; gd.nops -= 2; }
}

static const float * gpu_direct(const std::vector<float> & x, int64_t T, uint32_t * Tp_out) {
    if (!gd.ok || T > gd.max_t) return nullptr;
    const int64_t Tp = (T + 7) / 8 * 8;
    auto put = [&](float * dst, const float * src) { std::memcpy(dst, src, 4 * (size_t)T); std::fill(dst + T, dst + Tp, 0.0f); };
    float * x34 = gd.map(0), * nz = gd.map(1), * fb = gd.map(2);
    for (int r = 0; r < 34; ++r) put(x34 + r * Tp, x.data() + r * T);
    for (int r = 0; r < 4; ++r) put(nz + r * Tp, x.data() + (35 + r) * T);
    if (gd.fuse) for (int r = 0; r < 5; ++r) put(fb + (31 + r) * Tp, x.data() + (34 + r) * T);
    double ms = 0;
    if (gd.run(gd.ops.data(), gd.nops, (int)T, &ms) != 0) { fprintf(stderr, "hn-fast: GPU run failed\n"); return nullptr; }
    *Tp_out = (uint32_t)Tp;
    if (gd.istft) return gd.map(11);
    static std::vector<float> host;
    static const bool inplace = std::getenv("HNFAST_GPU_INPLACE") && std::string(std::getenv("HNFAST_GPU_INPLACE")) == "1";
    if (inplace) return gd.map(9);
    host.resize((size_t)1026 * Tp);
    hn_cpu2_copy(host.data(), gd.map(9), host.size(), 3);
    return host.data();
}

struct Finish { bool on = false; float gain = 3.0f; bool gate = false, lift = false; double gate_db = -40, cons_db = 6, hf_hz = 3500, share = 0.30; };
static Finish parse_finish(const std::string & spec) {
    Finish f; if (spec.empty()) return f;
    std::vector<std::string> v; std::stringstream ss(spec); std::string t;
    while (std::getline(ss, t, ',')) v.push_back(t);
    if (v.size() != 5) throw std::runtime_error("bad finish spec " + spec);
    f.on = true; f.gain = (float)std::stod(v[0]);
    if (v[1] != "none") { f.gate = true; f.gate_db = std::stod(v[1]); }
    if (v[2] != "none") { f.lift = true; f.cons_db = std::stod(v[2]); }
    f.hf_hz = std::stod(v[3]); f.share = std::stod(v[4]);
    return f;
}

static void write_wav16_direct(const std::string & path, const std::vector<float> & audio, const Finish & fin, int threads) {
    const uint32_t data = (uint32_t)(audio.size() * 2), riff = 4 + (8 + 16) + (8 + data), fmt = 16, rate = 24000, brate = 48000;
    const uint16_t pcm = 1, ch = 1, align = 2, bits = 16;
    static std::vector<char> b;
    b.resize(44 + (size_t)data);
    char * p = b.data();
    auto put = [&](const void * v, size_t k) { std::memcpy(p, v, k); p += k; };
    put("RIFF", 4); put(&riff, 4); put("WAVE", 4); put("fmt ", 4); put(&fmt, 4); put(&pcm, 2); put(&ch, 2); put(&rate, 4);
    put(&brate, 4); put(&align, 2); put(&bits, 2); put("data", 4); put(&data, 4);
    int16_t * dst = reinterpret_cast<int16_t *>(b.data() + 44);
    if (fin.on) {
        if (audio.empty()) throw std::runtime_error("heart produced no audio");
        hn_finish_audio(audio.data(), audio.size(), dst, fin.gain,
                        fin.gate ? 1 : 0, fin.gate_db,
                        fin.lift ? 1 : 0, fin.cons_db, fin.hf_hz, fin.share, threads);
    } else {
        hn_float_to_pcm16(audio.data(), audio.size(), dst, threads);
    }
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("could not open WAV output: " + path);
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    if (std::fclose(f) != 0 || !ok) throw std::runtime_error("failed to write WAV output: " + path);
}

struct Word { int64_t start, end; std::string word; };
static std::map<std::string, double> timing;

static std::vector<float> synth(const std::vector<int32_t> & tok, uint64_t seed, int threads, std::vector<int64_t> & d) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const int64_t n = (int64_t)tok.size(), max_tokens = 207, max_frames = 80;
    auto dur_feats = hn::duration_features(n, max_tokens);
    std::vector<float> logd((size_t)n);
    hn_front_run(0, tok.data(), dur_feats.data(), (int)n, threads, logd.data());
    int64_t T = 0;
    d = hn::round_durations(logd, 1.0, max_frames, max_tokens * max_frames, T);
    if (T < 2) throw std::runtime_error("too few frames");
    auto tok_feats = hn::token_features(n, d);
    std::vector<float> ctx((size_t)31 * n);
    hn_front_run(1, tok.data(), tok_feats.data(), (int)n, threads, ctx.data());
    auto expanded = hn::expand_context(ctx, d, 31, n, T);
    auto ff = hn::frame_features(n, d, T);
    auto noise = hn::seeded_noise(seed, 4, T);
    std::vector<float> x((size_t)40 * T, 0.0f);
    std::copy(expanded.begin(), expanded.end(), x.begin());
    std::copy(ff.begin(), ff.end(), x.begin() + 31 * T);
    std::fill_n(x.begin() + 34 * T, T, 1.0f);
    std::copy(noise.begin(), noise.end(), x.begin() + 35 * T);
    timing["front"] += ms(t0);

    t0 = clk::now();
    static auto order = decoder_order();
    static std::vector<float> spec, framed, gcf;
    const char * gpu_sock = std::getenv("HNFAST_GPU_SOCK");
    const char * cf_env = std::getenv("HNFAST_GPU_CF");
    const bool cf = !(cf_env && std::string(cf_env) == "0");
    uint32_t Tp = 0;
    bool logmag = false, gpu_cplx = false;
    const float * gcf_ptr = gd.ok ? gpu_direct(x, T, &Tp) : nullptr;
    if (gcf_ptr && gd.istft) {
        timing["decoder"] += ms(t0);
        t0 = clk::now();
        std::vector<float> s(gcf_ptr, gcf_ptr + (size_t)(T - 1) * 256);
        float x1 = 0, y1 = 0;
        for (float & v : s) { float y = v - x1 + 0.9973F * y1; x1 = v; y1 = y; v = y; }
        timing["istft"] += ms(t0);
        return s;
    }
    if (gcf_ptr) gpu_cplx = true;
    else if (gpu_sock && *gpu_sock) {
        if (cf) gpu_cplx = gpu_decode(gpu_sock, x, T, gcf, true, &Tp);
        else { spec.resize((size_t)T * 1026); logmag = gpu_decode(gpu_sock, x, T, spec, false, &Tp); }
    }
    if (!logmag && std::getenv("HNFAST_ISTFT") && std::string(std::getenv("HNFAST_ISTFT")) == "audiocpp") {
        spec.resize((size_t)T * 1026);
        hn_cpu_decode(order.data(), x.data(), (int)T, 0, (int)T, threads, spec.data());
        logmag = true;
    }
    if (logmag) {
        timing["decoder"] += ms(t0);
        t0 = clk::now();
        for (int64_t f = 0; f < T; ++f) {
            spec[f * 1026] = -std::numeric_limits<float>::infinity();
            spec[f * 1026 + 512] = -std::numeric_limits<float>::infinity();
        }
        engine::audio::HostLogMagnitudePhaseISTFTConfig ic;
        ic.frames = T; ic.n_fft = 1024; ic.hop_length = 256; ic.out_dim = 1026; ic.threads = (size_t)threads;
        std::vector<float> win(1024);
        for (int i = 0; i < 1024; ++i) win[i] = (float)(0.5 - 0.5 * std::cos(2.0 * hn::kPi * i / 1024.0));
        auto r = engine::audio::HostLogMagnitudePhaseISTFT(ic).compute(spec, win);
        std::vector<float> s(r.audio.begin() + 128, r.audio.end() - 128);
        float x1 = 0, y1 = 0;
        for (float & v : s) { float y = v - x1 + 0.9973F * y1; x1 = v; y1 = y; v = y; }
        timing["istft"] += ms(t0);
        return s;
    }

    // Fast path: fused decoder + NEON 8x8x8 1024-pt iFFT -> framed, then direct NEON OLA + DC filter!
    framed.resize((size_t)T * 1024);
    if (gpu_cplx) {
        hn_cpu2_cf_to_framed(gcf_ptr ? gcf_ptr : gcf.data(), (int)T, (int)Tp, threads, framed.data());
    } else if (std::getenv("HNFAST_SPLIT") && std::string(std::getenv("HNFAST_SPLIT")) == "pieces") {
        spec.resize((size_t)T * 1026);
        hn_cpu_decode_complex(order.data(), x.data(), (int)T, threads, spec.data());
        engine::audio::real_fft_inverse({(size_t)T, 1024}, {(std::ptrdiff_t)(513 * sizeof(std::complex<float>)), (std::ptrdiff_t)sizeof(std::complex<float>)},
                                        {(std::ptrdiff_t)(1024 * sizeof(float)), (std::ptrdiff_t)sizeof(float)}, 1,
                                        reinterpret_cast<const std::complex<float> *>(spec.data()), framed.data(), 1.0f / 1024.0f, (size_t)threads);
    } else {
        hn_cpu2_decode_framed(order.data(), x.data(), (int)T, threads, framed.data());
    }
    timing["decoder"] += ms(t0);
    t0 = clk::now();
    std::vector<float> s((size_t)(T - 1) * 256);
    hn_ola_dc(framed.data(), (int)T, threads, s.data());
    timing["istft"] += ms(t0);
    return s;
}

struct Front { std::vector<int32_t> tok; std::vector<float> x; std::vector<int64_t> d; int64_t T = 0; uint64_t seed = 0; };
struct Piece { std::vector<int32_t> tok; uint64_t seed = 0; size_t zeros_before = 0; };
using Timings = std::map<std::string, double>;

static bool pipe_ok() {
    const char * p = std::getenv("HNFAST_PIPE");
    const char * cf = std::getenv("HNFAST_GPU_CF");
    const char * ip = std::getenv("HNFAST_GPU_INPLACE");
    return gd.ok && !gd.istft && gd.submit && gd.wait && !(p && std::string(p) == "0") && !(cf && std::string(cf) == "0")
        && !(ip && std::string(ip) == "1");
}

static Front synth_front(const std::vector<int32_t> & tok, uint64_t seed, int threads) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    Front f; f.tok = tok; f.seed = seed;
    const int64_t n = (int64_t)tok.size(), max_tokens = 207, max_frames = 80;
    auto dur_feats = hn::duration_features(n, max_tokens);
    std::vector<float> logd((size_t)n);
    hn_front_run(0, tok.data(), dur_feats.data(), (int)n, threads, logd.data());
    f.d = hn::round_durations(logd, 1.0, max_frames, max_tokens * max_frames, f.T);
    if (f.T < 2) throw std::runtime_error("too few frames");
    const int64_t T = f.T;
    auto tok_feats = hn::token_features(n, f.d);
    std::vector<float> ctx((size_t)31 * n);
    hn_front_run(1, tok.data(), tok_feats.data(), (int)n, threads, ctx.data());
    auto expanded = hn::expand_context(ctx, f.d, 31, n, T);
    auto ff = hn::frame_features(n, f.d, T);
    auto noise = hn::seeded_noise(seed, 4, T);
    f.x.assign((size_t)40 * T, 0.0f);
    std::copy(expanded.begin(), expanded.end(), f.x.begin());
    std::copy(ff.begin(), ff.end(), f.x.begin() + 31 * T);
    std::fill_n(f.x.begin() + 34 * T, T, 1.0f);
    std::copy(noise.begin(), noise.end(), f.x.begin() + 35 * T);
    timing["front"] += ms(t0);
    return f;
}

static int64_t gpu_submit_chunk(const std::vector<float> & x, int64_t T, bool alt = false) {
    const int64_t Tp = (T + 7) / 8 * 8;
    auto put = [&](float * dst, const float * src) { std::memcpy(dst, src, 4 * (size_t)T); std::fill(dst + T, dst + Tp, 0.0f); };
    float * x34 = gd.map(0), * nz = gd.map(1), * fb = gd.map(2);
    for (int r = 0; r < 34; ++r) put(x34 + r * Tp, x.data() + r * T);
    for (int r = 0; r < 4; ++r) put(nz + r * Tp, x.data() + (35 + r) * T);
    if (gd.fuse) for (int r = 0; r < 5; ++r) put(fb + (31 + r) * Tp, x.data() + (34 + r) * T);
    if (gd.submit((alt ? gd.ops_twin : gd.ops).data(), gd.nops, (int)T) != 0) throw std::runtime_error("GPU submit failed");
    return Tp;
}

static std::vector<float> gpu_collect(int64_t T, int64_t Tp, Timings & t) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    if (gd.wait(nullptr) != 0) throw std::runtime_error("GPU wait failed");
    std::vector<float> host((size_t)1026 * Tp);
    hn_cpu2_copy(host.data(), gd.map(9), host.size(), 3);
    t["decoder"] += std::chrono::duration<double, std::milli>(clk::now() - t0).count();
    (void)T;
    return host;
}

static std::vector<float> synth_post(const float * host, int64_t T, int64_t Tp, int threads, Timings & t, bool from_gpu = false) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    static std::vector<float> framed, local;
    auto t0 = clk::now();
    if (from_gpu) { local.resize((size_t)1026 * Tp); hn_cpu2_copy(local.data(), host, local.size(), threads); host = local.data(); }
    framed.resize((size_t)T * 1024);
    hn_cpu2_cf_to_framed(host, (int)T, (int)Tp, threads, framed.data());
    t["decoder"] += ms(t0);
    t0 = clk::now();
    std::vector<float> s((size_t)(T - 1) * 256);
    hn_ola_dc(framed.data(), (int)T, threads, s.data());
    t["istft"] += ms(t0);
    return s;
}

template <typename Fe>
static void gather_pieces(Fe & frontend, const std::string & chunk, int depth, std::vector<Piece> & out, size_t & pending) {
    SanoTtsEncoded enc;
    try {
        auto t_e = std::chrono::steady_clock::now();
        enc = frontend.encode(chunk);
        timing["phonemes"] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e).count();
    } catch (const SanoTtsTooLongError &) {
        const size_t mid = chunk.size() / 2; size_t split = std::string::npos;
        for (size_t off = 0; off < chunk.size(); ++off) {
            if (mid + off < chunk.size() && chunk[mid + off] == ' ') { split = mid + off; break; }
            if (off <= mid && chunk[mid - off] == ' ') { split = mid - off; break; }
        }
        if (depth >= 8 || split == std::string::npos) throw;
        std::string left = chunk.substr(0, split), right = chunk.substr(split + 1);
        gather_pieces(frontend, left, depth + 1, out, pending);
        pending += (size_t)std::llround(SanoTtsFrontend::boundary_pause_seconds(left) * 24000.0);
        gather_pieces(frontend, right, depth + 1, out, pending);
        return;
    }
    Piece p; p.tok = enc.token_ids; p.seed = sanotts_text_seed(chunk); p.zeros_before = pending; pending = 0;
    out.push_back(std::move(p));
}

static void synth_pipelined(const std::vector<Piece> & pieces, int threads, std::vector<std::vector<float>> & audio, std::vector<std::vector<int64_t>> & dur) {
    const size_t n = pieces.size();
    audio.assign(n, {}); dur.assign(n, {});
    std::future<std::pair<std::vector<float>, Timings>> post;
    size_t post_idx = 0;
    bool queued = false; int64_t queued_T = 0, queued_Tp = 0; size_t queued_idx = 0;
    auto join_post = [&]() {
        if (!post.valid()) return;
        auto r = post.get();
        audio[post_idx] = std::move(r.first);
        for (auto & kv : r.second) timing[kv.first] += kv.second;
    };
    for (size_t i = 0; i < n; ++i) {
        Front f = synth_front(pieces[i].tok, pieces[i].seed, threads);
        dur[i] = f.d;
        if (queued) {
            std::vector<float> host = gpu_collect(queued_T, queued_Tp, timing);
            join_post();
            post_idx = queued_idx;
            post = std::async(std::launch::async, [host = std::move(host), queued_T, queued_Tp, threads]() {
                Timings t2; auto a = synth_post(host.data(), queued_T, queued_Tp, threads, t2, false);
                return std::make_pair(std::move(a), std::move(t2));
            });
            queued = false;
        }
        queued_Tp = gpu_submit_chunk(f.x, f.T); queued_T = f.T; queued_idx = i; queued = true;
    }
    if (queued) {
        std::vector<float> host = gpu_collect(queued_T, queued_Tp, timing);
        join_post();
        post_idx = queued_idx;
        Timings t2; audio[post_idx] = synth_post(host.data(), queued_T, queued_Tp, threads, t2, false);
        for (auto & kv : t2) timing[kv.first] += kv.second;
    }
    join_post();
}

static void synth_pipelined2(const std::vector<Piece> & pieces, int threads, std::vector<std::vector<float>> & audio, std::vector<std::vector<int64_t>> & dur, bool twin) {
    const size_t n = pieces.size();
    audio.assign(n, {}); dur.assign(n, {});
    if (n == 0) return;
    std::future<std::pair<std::vector<float>, Timings>> post;
    size_t post_idx = 0;
    auto join_post = [&]() {
        if (!post.valid()) return;
        auto r = post.get();
        audio[post_idx] = std::move(r.first);
        for (auto & kv : r.second) timing[kv.first] += kv.second;
    };
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    int64_t qT = 0, qTp = 0; bool queued = false; size_t qi = 0;
    for (size_t i = 0; i <= n; ++i) {
        Front f;
        if (i < n) { f = synth_front(pieces[i].tok, pieces[i].seed, 1); dur[i] = f.d; }
        if (!queued) { qTp = gpu_submit_chunk(f.x, f.T, twin && (i & 1)); qT = f.T; qi = i; queued = true; continue; }
        auto t0 = clk::now();
        if (gd.wait(nullptr) != 0) throw std::runtime_error("GPU wait failed");
        const float * spec = gd.map(twin && (qi & 1) ? gd.twin : 9);
        std::shared_ptr<std::vector<float>> host;
        if (!twin) { host = std::make_shared<std::vector<float>>((size_t)1026 * qTp); hn_cpu2_copy(host->data(), spec, host->size(), 3); spec = host->data(); }
        timing["decoder"] += ms(t0);
        const int64_t pT = qT, pTp = qTp; const size_t pidx = qi;
        if (i < n) {
            if (twin) join_post();
            qTp = gpu_submit_chunk(f.x, f.T, twin && (i & 1)); qT = f.T; qi = i;
        } else queued = false;
        join_post();
        post_idx = pidx;
        if (i < n)
            post = std::async(std::launch::async, [spec, host, pT, pTp, threads]() {
                Timings t2; auto a = synth_post(spec, pT, pTp, threads, t2, !host);
                return std::make_pair(std::move(a), std::move(t2));
            });
        else { Timings t2; audio[pidx] = synth_post(spec, pT, pTp, threads, t2, !host); for (auto & kv : t2) timing[kv.first] += kv.second; }
    }
    join_post();
}

static void words_for(std::vector<Word> & out, const std::vector<int32_t> & tok, const std::vector<int64_t> & d,
                      int64_t offset, int64_t chunk_samples) {
    static const std::string punct[] = {"!", "\"", "(", ")", ",", ".", ":", ";", "?", "—", "“", "”"};
    auto to_sample = [&](int64_t f) { return offset + std::clamp<int64_t>(f * 256 - 128, 0, chunk_samples); };
    std::string word; int64_t ws = 0, we = 0, frame = 0;
    auto flush = [&] { if (!word.empty()) { out.push_back({to_sample(ws), to_sample(we), word}); word.clear(); } };
    for (size_t i = 0; i < std::min(tok.size(), d.size()); ++i) {
        int64_t start = frame; frame += d[i];
        const char * sym = fast_fe::symbol_for_id_fast(tok[i]);
        if (!*sym || (sym[0] == ' ' && sym[1] == '\0')) { flush(); continue; }
        std::string s(sym);
        if (std::find(std::begin(punct), std::end(punct), s) != std::end(punct)) continue;
        if (word.empty()) ws = start;
        word += s; we = frame;
    }
    flush();
}

static std::string jq(const std::string & s) {
    std::string o = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
    }
    return o + "\"";
}

int main(int argc, char ** argv) {
    std::string model, lib, data, text, out, words_out;
    int threads = 3; bool show = false;
    bool engine_given = false;
    std::string serve, finish_arg, engine = std::getenv("HNFAST_ENGINE") ? std::getenv("HNFAST_ENGINE") : "neon";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--text") text = next();
        else if (a == "--out") out = next();
        else if (a == "--words-out") words_out = next();
        else if (a == "--threads") threads = std::stoi(next());
        else if (a == "--timing") show = true;
        else if (a == "--serve") serve = next();
        else if (a == "--finish") finish_arg = next();
        else if (a == "--gpu-plan") setenv("HNFAST_GPU_PLAN", next().c_str(), 1);
        else if (a == "--engine") { engine = next(); engine_given = true; }
        else if (a == "--session-option") {
            std::string kv = next();
            if (kv.rfind("sanotts.espeak_library_path=", 0) == 0) lib = kv.substr(28);
            else if (kv.rfind("sanotts.espeak_data_path=", 0) == 0) data = kv.substr(25);
        } else if (a == "--task" || a == "--family" || a == "--backend") next();
        else { std::cerr << "hn-fast: unknown option " << a << "\n"; return 2; }
    }
    if (model.empty() || lib.empty() || data.empty() || (serve.empty() && (text.empty() || out.empty()))) {
        std::cerr << "usage: hn-fast --model DIR --session-option sanotts.espeak_library_path=.. "
                     "--session-option sanotts.espeak_data_path=.. --text T --out W [--words-out J] [--threads N]\n";
        return 2;
    }
    if (engine == "auto") engine = std::getenv("HNFAST_GPU_PLAN") && *std::getenv("HNFAST_GPU_PLAN") ? "gpu" : "cpu-neon";
    if (engine == "gpu") {
        if (!(std::getenv("HNFAST_GPU_PLAN") && *std::getenv("HNFAST_GPU_PLAN"))) { std::cerr << "hn-fast: --engine gpu needs --gpu-plan, using cpu-neon\n"; engine = "cpu-neon"; }
    }
    if (engine_given && (engine == "cpu-neon" || engine == "neon")) unsetenv("HNFAST_GPU_PLAN");
    if (engine == "cpu-dotprod" || engine == "dotprod") hn_cpu2_set_engine(1, -1);
    else if (engine == "cpu-dotprod16" || engine == "dotprod16") hn_cpu2_set_engine(2, -1);
    else if (engine == "cpu-fp16" || engine == "fp16") hn_cpu2_set_engine(3, -1);
    else if (engine == "cpu-fp16-pw" || engine == "fp16-pw") hn_cpu2_set_engine(4, -1);
    else if (engine == "cpu-dotprod-fp16" || engine == "dotprod-fp16") hn_cpu2_set_engine(5, -1);
    else if (engine != "cpu-neon" && engine != "neon" && engine != "gpu") { std::cerr << "hn-fast: unknown --engine " << engine << " (auto | gpu | cpu-neon)\n"; return 2; }

    auto t_all = std::chrono::steady_clock::now();
    mallopt(M_MMAP_THRESHOLD, 64 << 20);
    mallopt(M_TRIM_THRESHOLD, 128 << 20);
    mallopt(M_TOP_PAD, 64 << 20);
    auto t_l = std::chrono::steady_clock::now();
    load(model + "/heart-nano-f32.gguf");
    merged_embed();
    init_neon_front();
    timing["load"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l).count();
    t_l = std::chrono::steady_clock::now();
    const bool use_old_fe = std::getenv("HNFAST_OLD_FRONTEND") && std::string(std::getenv("HNFAST_OLD_FRONTEND")) == "1";
    fast_fe::FastFrontend fast_frontend;
    std::unique_ptr<SanoTtsFrontend> fallback_frontend;
    if (!use_old_fe && fast_frontend.init(lib, data, 207)) {
        // fast_frontend active
    } else {
        fallback_frontend = std::make_unique<SanoTtsFrontend>(lib, data, 207);
    }
    timing["espeak"] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_l).count();

    auto encode_chunk = [&](const std::string & chunk) -> SanoTtsEncoded {
        return fallback_frontend ? fallback_frontend->encode(chunk) : fast_frontend.encode(chunk);
    };

    auto speak = [&](const std::string & text, const std::string & out, const std::string & words_out, const Finish & fin) {
        std::vector<float> merged;
        std::vector<Word> words;
        std::function<void(const std::string &, int)> render = [&](const std::string & chunk, int depth) {
            SanoTtsEncoded enc;
            try {
                auto t_e = std::chrono::steady_clock::now();
                enc = encode_chunk(chunk);
                timing["phonemes"] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_e).count();
            } catch (const SanoTtsTooLongError &) {
                const size_t mid = chunk.size() / 2; size_t split = std::string::npos;
                for (size_t off = 0; off < chunk.size(); ++off) {
                    if (mid + off < chunk.size() && chunk[mid + off] == ' ') { split = mid + off; break; }
                    if (off <= mid && chunk[mid - off] == ' ') { split = mid - off; break; }
                }
                if (depth >= 8 || split == std::string::npos) throw;
                std::string left = chunk.substr(0, split), right = chunk.substr(split + 1);
                render(left, depth + 1);
                merged.insert(merged.end(), (size_t)std::llround(SanoTtsFrontend::boundary_pause_seconds(left) * 24000.0), 0.0f);
                render(right, depth + 1);
                return;
            }
            std::vector<int64_t> d;
            auto audio = synth(enc.token_ids, sanotts_text_seed(chunk), threads, d);
            words_for(words, enc.token_ids, d, (int64_t)merged.size(), (int64_t)audio.size());
            merged.insert(merged.end(), audio.begin(), audio.end());
        };
        auto chunks = SanoTtsFrontend::split_text(text, 280);
        if (pipe_ok()) {
            std::vector<Piece> pieces; size_t pending = 0;
            for (size_t i = 0; i < chunks.size(); ++i) {
                if (i) pending += (size_t)std::llround(std::max(0.0, SanoTtsFrontend::boundary_pause_seconds(chunks[i - 1])) * 24000.0);
                if (fallback_frontend) gather_pieces(*fallback_frontend, chunks[i], 0, pieces, pending);
                else gather_pieces(fast_frontend, chunks[i], 0, pieces, pending);
            }
            std::vector<std::vector<float>> audio; std::vector<std::vector<int64_t>> dur;
            if (pieces.size() == 1) {
                audio.assign(1, {}); dur.assign(1, {});
                audio[0] = synth(pieces[0].tok, pieces[0].seed, threads, dur[0]);
            } else {
                static const char * p2 = std::getenv("HNFAST_PIPE2");
                const int mode = p2 ? std::atoi(p2) : 2;
                if (mode == 0) synth_pipelined(pieces, threads, audio, dur);
                else synth_pipelined2(pieces, threads, audio, dur, mode == 2 && gd.twin >= 0);
            }
            for (size_t i = 0; i < pieces.size(); ++i) {
                merged.insert(merged.end(), pieces[i].zeros_before, 0.0f);
                words_for(words, pieces[i].tok, dur[i], (int64_t)merged.size(), (int64_t)audio[i].size());
                merged.insert(merged.end(), audio[i].begin(), audio[i].end());
            }
        } else {
            for (size_t i = 0; i < chunks.size(); ++i) {
                if (i) {
                    double sec = SanoTtsFrontend::boundary_pause_seconds(chunks[i - 1]);
                    if (sec > 0) merged.insert(merged.end(), (size_t)std::llround(sec * 24000.0), 0.0f);
                }
                render(chunks[i], 0);
            }
        }
        auto t_f = std::chrono::steady_clock::now();
        write_wav16_direct(out, merged, fin, threads);
        timing["finish"] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_f).count();
        if (!words_out.empty()) {
            std::string js = "[";
            js.reserve(words.size() * 64 + 4);
            for (size_t i = 0; i < words.size(); ++i) {
                if (i) js += ',';
                js += "{\"start_sample\":" + std::to_string(words[i].start) + ",\"end_sample\":" + std::to_string(words[i].end)
                    + ",\"word\":" + jq(words[i].word) + ",\"confidence\":1}";
            }
            js += "]\n";
            FILE * jf = std::fopen(words_out.c_str(), "wb");
            if (jf) { std::fwrite(js.data(), 1, js.size(), jf); std::fclose(jf); }
        }
        if (show) {
            double all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_all).count();
            fprintf(stderr, "model load %.1f ms, espeak setup %.1f ms, phonemes %.1f ms, front %.1f ms, decoder+fft %.1f ms, ola+dc %.1f ms, finish+wav %.1f ms, all (incl. load) %.1f ms, %.2f s audio\n",
                    timing["load"], timing["espeak"], timing["phonemes"], timing["front"], timing["decoder"], timing["istft"], timing["finish"], all, merged.size() / 24000.0);
        }
    };

    if (const char * plan = std::getenv("HNFAST_GPU_PLAN"); plan && *plan) gpu_direct_init(plan);
    if (serve.empty()) {
        speak(text, out, words_out, parse_finish(finish_arg));
        return 0;
    }
    const std::string tmp = serve + ".tmp";
    ::unlink(tmp.c_str());
    int srv = ::socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{}; addr.sun_family = AF_UNIX;
    std::snprintf(addr.sun_path, sizeof addr.sun_path, "%s", tmp.c_str());
    if (srv < 0 || ::bind(srv, (sockaddr *)&addr, sizeof addr) != 0 || ::listen(srv, 4) != 0
        || std::rename(tmp.c_str(), serve.c_str()) != 0) {
        std::perror("hn-fast --serve"); return 1;
    }
    const char * idle_env = std::getenv("HNFAST_IDLE");
    const int idle_ms = (int)(1000.0 * (idle_env ? std::atof(idle_env) : 1800.0));
    for (;;) {
        pollfd pf{srv, POLLIN, 0};
        if (::poll(&pf, 1, idle_ms) == 0) break;
        int c = ::accept(srv, nullptr, nullptr);
        if (c < 0) continue;
        std::string req; char buf[65536]; ssize_t n;
        while ((n = ::read(c, buf, sizeof buf)) > 0) req.append(buf, (size_t)n);
        std::string reply = "ok\n";
        if (!req.empty()) try {
            size_t z1 = req.find('\0'), z2 = z1 == std::string::npos ? z1 : req.find('\0', z1 + 1);
            if (z2 == std::string::npos) throw std::runtime_error("bad request");
            t_all = std::chrono::steady_clock::now();
            timing.clear();
            size_t z3 = req.find('\0', z2 + 1);
            std::string words = req.substr(z2 + 1, z3 == std::string::npos ? std::string::npos : z3 - z2 - 1);
            Finish fin = parse_finish(z3 == std::string::npos ? "" : req.substr(z3 + 1));
            speak(req.substr(0, z1), req.substr(z1 + 1, z2 - z1 - 1), words, fin);
            if (fin.on) reply = "ok finished\n";
        } catch (const std::exception & e) { reply = std::string("error: ") + e.what() + "\n"; }
        if (!req.empty() && ::send(c, reply.data(), reply.size(), MSG_NOSIGNAL) < 0) {}
        ::close(c);
    }
    ::unlink(serve.c_str());
    return 0;
}
