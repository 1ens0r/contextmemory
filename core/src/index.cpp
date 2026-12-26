// ContextMemory core - index implementations (tokenizer, BM25, vectors).

#include "cmcore/index.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <unordered_set>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(CMCORE_NO_AVX)
#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>
#define CMCORE_RUNTIME_AVX2 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define CMCORE_STATIC_AVX2 1
#endif
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(CMCORE_NO_NEON)
#include <arm_neon.h>
#define CMCORE_NEON 1
#endif

namespace cmcore {

namespace {

// Small English stopword list. Kept conservative: LongMemEval questions and
// extracted facts share functional words ("user", "preference") whose IDF is
// negligible, so aggressive removal is unnecessary.
const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> words = {
        "the", "a", "an", "and", "or", "but", "if", "then", "of", "at", "by",
        "for", "with", "from", "to", "in", "on", "is", "are", "was", "were",
        "be", "been", "being", "it", "its", "this", "that", "these", "those",
        "i", "you", "he", "she", "we", "they", "me", "him", "her", "us",
        "them", "my", "your", "his", "their", "our", "not", "no", "do",
        "does", "did", "have", "has", "had", "as", "so", "too", "will",
        "would", "can", "could", "should", "about", "into", "over", "there",
        "what", "which", "who", "when", "where", "how", "why",
        "user", "agent", "system", "assistant", "question", "answer",
        "please", "does", "the", "this", "that",
    };
    return words;
}

}  // namespace

bool is_stopword(std::string_view token) {
    return stopwords().find(std::string(token)) != stopwords().end();
}

std::vector<std::string> tokenize(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    cur.reserve(32);
    for (char ch : text) {
        if (std::isalnum(static_cast<unsigned char>(ch))) {
            cur.push_back(static_cast<char>(std::tolower(
                static_cast<unsigned char>(ch))));
        } else {
            if (cur.size() > 1 && !is_stopword(cur)) {
                out.push_back(cur);
            }
            cur.clear();
        }
    }
    if (cur.size() > 1 && !is_stopword(cur)) {
        out.push_back(cur);
    }
    return out;
}

namespace {

inline bool is_vowel(char c) {
    return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u' || c == 'y';
}

inline bool has_vowel(std::string_view s) {
    for (char c : s) {
        if (is_vowel(c)) return true;
    }
    return false;
}

inline bool is_double_consonant(std::string_view s) {
    if (s.size() < 2) return false;
    const char a = s[s.size() - 2];
    const char b = s[s.size() - 1];
    if (a != b) return false;
    return a == 'b' || a == 'd' || a == 'f' || a == 'g' || a == 'm' ||
           a == 'n' || a == 'p' || a == 'r' || a == 't';
}

}  // namespace

std::string stem_token(std::string_view token) {
    if (token.size() < 4) return std::string(token);
    for (char c : token) {
        if (!std::isalpha(static_cast<unsigned char>(c))) {
            return std::string(token);
        }
    }
    std::string s(token);

    // Step 1: plurals (-ies, -es, -s)
    if (s.size() >= 5 && s.ends_with("ies")) {
        s.resize(s.size() - 3);
        s.push_back('i');
    } else if (s.size() >= 5 && s.ends_with("sses")) {
        s.resize(s.size() - 2);
    } else if (s.size() >= 5 &&
               (s.ends_with("ches") || s.ends_with("shes") ||
                s.ends_with("xes") || s.ends_with("zes"))) {
        s.resize(s.size() - 2);
    } else if (s.size() >= 4 && s.back() == 's' &&
               !s.ends_with("ss") && !s.ends_with("us") && !s.ends_with("is")) {
        s.pop_back();
    }

    // Step 2: tense & derivational suffixes (-ing, -ed, -ly)
    if (s.size() >= 6 && s.ends_with("ing")) {
        std::string_view base(s.data(), s.size() - 3);
        if (base.size() >= 3 && has_vowel(base)) {
            s.resize(base.size());
            if (is_double_consonant(s)) s.pop_back();
        }
    } else if (s.size() >= 5 && s.ends_with("ed")) {
        std::string_view base(s.data(), s.size() - 2);
        if (base.size() >= 3 && has_vowel(base)) {
            s.resize(base.size());
            if (is_double_consonant(s)) s.pop_back();
        }
    }

    if (s.size() >= 6 && s.ends_with("ly")) {
        s.resize(s.size() - 2);
    }

    // Step 3: normalize trailing -y (after consonant) -> -i, and silent -e
    if (s.size() >= 5 && s.back() == 'y' && !is_vowel(s[s.size() - 2])) {
        s.back() = 'i';
    } else if (s.size() >= 4 && s.back() == 'e') {
        std::string_view base(s.data(), s.size() - 1);
        if (base.size() >= 3 && has_vowel(base)) {
            s.pop_back();
        }
    }

    return s;
}

std::vector<std::string> tokenize_bm25(std::string_view text) {
    auto base = tokenize(text);
    std::vector<std::string> out;
    out.reserve(base.size() * 2);
    for (auto& tok : base) {
        std::string stem = stem_token(tok);
        out.push_back(tok);
        // Always emit the prefixed stem token so base forms ("prefer",
        // "album", "bake") match inflected forms ("prefers", "albums",
        // "baking") while exact matches earn BOTH exact + stem IDF.
        if (stem.size() >= 3) {
            std::string marked;
            marked.reserve(stem.size() + 1);
            marked.push_back('\x01');
            marked.append(stem);
            out.push_back(std::move(marked));
        }
    }
    return out;
}

// --- Bm25Index -------------------------------------------------------------

void Bm25Index::add(uint64_t fact_id, std::span<const std::string> tokens) {
    remove(fact_id);
    std::unordered_map<std::string, uint32_t> tf;
    for (const auto& tok : tokens) {
        tf[tok]++;
    }
    uint32_t len = 0;
    std::vector<std::string> terms;
    terms.reserve(tf.size());
    for (const auto& [term, count] : tf) {
        postings_[term].emplace_back(fact_id, count);
        terms.push_back(term);
        len += count;
    }
    doc_terms_[fact_id] = std::move(terms);
    doc_len_[fact_id] = len;
    total_tokens_ += len;
}

void Bm25Index::remove(uint64_t fact_id) {
    auto it = doc_len_.find(fact_id);
    if (it == doc_len_.end()) return;
    auto tit = doc_terms_.find(fact_id);
    if (tit != doc_terms_.end()) {
        for (const auto& term : tit->second) {
            auto pit = postings_.find(term);
            if (pit == postings_.end()) continue;
            auto& vec = pit->second;
            vec.erase(
                std::remove_if(
                    vec.begin(), vec.end(),
                    [fact_id](const auto& p) { return p.first == fact_id; }),
                vec.end());
            if (vec.empty()) postings_.erase(pit);
        }
        doc_terms_.erase(tit);
    }
    total_tokens_ -= it->second;
    doc_len_.erase(it);
}

void Bm25Index::update(uint64_t fact_id, std::span<const std::string> tokens) {
    add(fact_id, tokens);
}

std::vector<std::pair<uint64_t, float>> Bm25Index::score(
    std::span<const std::string> query_tokens,
    std::span<const uint64_t> candidates,
    size_t top_k) const {
    const size_t n = doc_len_.size();
    if (n == 0 || query_tokens.empty() || top_k == 0) return {};
    const double avg_dl = static_cast<double>(total_tokens_) / n;

    // Candidate filter: empty means all indexed docs.
    std::unordered_set<uint64_t> cand_set;
    const bool filter_cands = !candidates.empty();
    if (filter_cands) {
        cand_set.reserve(candidates.size() * 2);
        for (uint64_t fid : candidates) {
            if (doc_len_.find(fid) != doc_len_.end()) cand_set.insert(fid);
        }
        if (cand_set.empty()) return {};
    }

    // O(sum of query term posting lengths): only accumulate matching docs.
    std::unordered_map<uint64_t, float> scores;
    for (const auto& term : query_tokens) {
        auto pit = postings_.find(term);
        if (pit == postings_.end()) continue;
        const auto& postings = pit->second;
        const double df = static_cast<double>(postings.size());
        const double idf =
            std::log(1.0 + (static_cast<double>(n) - df + 0.5) / (df + 0.5));
        if (idf <= 0.0) continue;
        for (const auto& [fid, tf] : postings) {
            if (filter_cands && cand_set.find(fid) == cand_set.end()) continue;
            auto lit = doc_len_.find(fid);
            if (lit == doc_len_.end()) continue;
            const double dl = static_cast<double>(lit->second);
            scores[fid] += static_cast<float>(
                idf * (tf * (k1 + 1.0)) /
                (tf + k1 * (1.0 - b + b * dl / avg_dl)));
        }
    }
    if (scores.empty()) return {};

    std::vector<std::pair<uint64_t, float>> out(scores.begin(), scores.end());
    if (out.size() > top_k) {
        std::nth_element(out.begin(), out.begin() + top_k, out.end(),
                          [](const auto& a, const auto& b) {
                              if (a.second != b.second)
                                  return a.second > b.second;
                              return a.first < b.first;
                          });
        out.resize(top_k);
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });
    return out;
}

// --- VectorIndex (Symmetric Per-Vector Int8 SQ8 + Multi-Arch SIMD) ---------

inline int32_t dot_i8_scalar(const int8_t* a, const int8_t* b, size_t n) {
    int32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
}

#if defined(CMCORE_RUNTIME_AVX2)
// Quantized values are strictly clamped to [-127, 127], so _mm256_sign_epi8(va, va)
// yields |va| in [0, 127] without ever overflowing INT8_MIN (-128).
// 4x unrolled accumulators saturate both 256-bit SIMD pipes on Zen 3/4 & Intel.
__attribute__((target("avx2")))
static int32_t dot_i8_avx2(const int8_t* a, const int8_t* b, size_t n) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 128 <= n; i += 128) {
        const __m256i va0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb0 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i));
        const __m256i va1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i + 32));
        const __m256i vb1 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i + 32));
        const __m256i va2 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i + 64));
        const __m256i vb2 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i + 64));
        const __m256i va3 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i + 96));
        const __m256i vb3 = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i + 96));
        acc0 = _mm256_add_epi32(
            acc0, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(_mm256_sign_epi8(va0, va0),
                                           _mm256_sign_epi8(vb0, va0)),
                      ones));
        acc1 = _mm256_add_epi32(
            acc1, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(_mm256_sign_epi8(va1, va1),
                                           _mm256_sign_epi8(vb1, va1)),
                      ones));
        acc2 = _mm256_add_epi32(
            acc2, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(_mm256_sign_epi8(va2, va2),
                                           _mm256_sign_epi8(vb2, va2)),
                      ones));
        acc3 = _mm256_add_epi32(
            acc3, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(_mm256_sign_epi8(va3, va3),
                                           _mm256_sign_epi8(vb3, va3)),
                      ones));
    }
    __m256i acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1),
                                   _mm256_add_epi32(acc2, acc3));
    for (; i + 32 <= n; i += 32) {
        const __m256i va = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i));
        const __m256i abs_a = _mm256_sign_epi8(va, va);
        const __m256i signed_b = _mm256_sign_epi8(vb, va);
        const __m256i prod16 = _mm256_maddubs_epi16(abs_a, signed_b);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
    }
    alignas(32) int32_t tmp[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), acc);
    int32_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] +
                  tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
}

inline int32_t dot_i8(const int8_t* a, const int8_t* b, size_t n) {
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    return has_avx2 ? dot_i8_avx2(a, b, n) : dot_i8_scalar(a, b, n);
}

const char* VectorIndex::simd_backend() {
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    return has_avx2 ? "avx2-sq8" : "scalar-sq8";
}
#elif defined(CMCORE_STATIC_AVX2)
static int32_t dot_i8_avx2(const int8_t* a, const int8_t* b, size_t n) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i va = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(b + i));
        const __m256i abs_a = _mm256_sign_epi8(va, va);
        const __m256i signed_b = _mm256_sign_epi8(vb, va);
        const __m256i prod16 = _mm256_maddubs_epi16(abs_a, signed_b);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones));
    }
    alignas(32) int32_t tmp[8];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), acc);
    int32_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] +
                  tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
}

inline int32_t dot_i8(const int8_t* a, const int8_t* b, size_t n) {
    return dot_i8_avx2(a, b, n);
}

const char* VectorIndex::simd_backend() { return "avx2-sq8"; }
#elif defined(CMCORE_NEON)
inline int32_t dot_i8(const int8_t* a, const int8_t* b, size_t n) {
    int32x4_t acc = vdupq_n_s32(0);
    size_t i = 0;
#if defined(__ARM_FEATURE_DOTPROD)
    for (; i + 16 <= n; i += 16) {
        acc = vdotq_s32(acc, vld1q_s8(a + i), vld1q_s8(b + i));
    }
#else
    for (; i + 16 <= n; i += 16) {
        const int8x16_t va = vld1q_s8(a + i);
        const int8x16_t vb = vld1q_s8(b + i);
        const int16x8_t lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        const int16x8_t hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        acc = vpadalq_s16(acc, lo);
        acc = vpadalq_s16(acc, hi);
    }
#endif
    int32_t sum = vaddvq_s32(acc);
    for (; i < n; ++i) {
        sum += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return sum;
}

const char* VectorIndex::simd_backend() {
#if defined(__ARM_FEATURE_DOTPROD)
    return "neon-dotprod-sq8";
#else
    return "neon-sq8";
#endif
}
#else
inline int32_t dot_i8(const int8_t* a, const int8_t* b, size_t n) {
    return dot_i8_scalar(a, b, n);
}

const char* VectorIndex::simd_backend() { return "scalar-sq8"; }
#endif

bool VectorIndex::has(uint64_t fact_id) const {
    return index_of_.count(fact_id) != 0;
}

namespace {

struct QuantizedVec {
    float scale = 0.0f;
    std::vector<int8_t> q;
};

QuantizedVec quantize_vec(std::span<const float> vec) {
    QuantizedVec out;
    const size_t n = vec.size();
    out.q.assign(n, 0);
    if (n == 0) return out;

    double norm_sq = 0.0;
    for (float x : vec) norm_sq += static_cast<double>(x) * x;
    if (norm_sq <= 0.0) return out;
    const double inv_norm = 1.0 / std::sqrt(norm_sq);

    double max_abs = 0.0;
    for (float x : vec) {
        const double ax = std::fabs(static_cast<double>(x) * inv_norm);
        if (ax > max_abs) max_abs = ax;
    }
    if (max_abs <= 0.0) return out;

    const double scale = max_abs / 127.0;
    const double inv_scale = inv_norm / scale;
    out.scale = static_cast<float>(scale);
    for (size_t i = 0; i < n; ++i) {
        const long v = std::lround(static_cast<double>(vec[i]) * inv_scale);
        out.q[i] = static_cast<int8_t>(std::clamp(v, -127L, 127L));
    }
    return out;
}

}  // namespace

void VectorIndex::add(uint64_t fact_id, std::span<const float> vec) {
    if (index_of_.count(fact_id)) remove(fact_id);
    if (vec.empty()) return;  // nothing to index
    if (dim_ == 0) {
        dim_ = vec.size();
    } else if (vec.size() != dim_) {
        // Dimension lock: a mismatched vector would corrupt every later
        // dot_i8 (heap OOB read of dim_ bytes from a short vector).
        return;
    }
    auto qv = quantize_vec(vec);
    index_of_[fact_id] = static_cast<uint32_t>(ids_.size());
    ids_.push_back(fact_id);
    scales_.push_back(qv.scale);
    qflat_.insert(qflat_.end(), qv.q.begin(), qv.q.end());
}

void VectorIndex::add_quantized(uint64_t fact_id, float scale,
                                std::span<const int8_t> qvec) {
    if (index_of_.count(fact_id)) remove(fact_id);
    if (qvec.empty()) return;
    if (dim_ == 0) {
        dim_ = qvec.size();
    } else if (qvec.size() != dim_) {
        return;
    }
    index_of_[fact_id] = static_cast<uint32_t>(ids_.size());
    ids_.push_back(fact_id);
    scales_.push_back(scale);
    const size_t old_sz = qflat_.size();
    qflat_.resize(old_sz + dim_);
    for (size_t i = 0; i < dim_; ++i) {
        const int v = static_cast<int>(qvec[i]);
        qflat_[old_sz + i] = static_cast<int8_t>(std::clamp(v, -127, 127));
    }
}

void VectorIndex::remove(uint64_t fact_id) {
    auto it = index_of_.find(fact_id);
    if (it == index_of_.end()) return;
    const uint32_t idx = it->second;
    const uint32_t last_idx = static_cast<uint32_t>(ids_.size() - 1);
    if (idx != last_idx && dim_ > 0) {
        const uint64_t last_id = ids_[last_idx];
        ids_[idx] = last_id;
        scales_[idx] = scales_[last_idx];
        std::memcpy(qflat_.data() + static_cast<size_t>(idx) * dim_,
                    qflat_.data() + static_cast<size_t>(last_idx) * dim_,
                    dim_ * sizeof(int8_t));
        index_of_[last_id] = idx;
    }
    ids_.pop_back();
    scales_.pop_back();
    if (dim_ > 0) qflat_.resize(ids_.size() * dim_);
    index_of_.erase(it);
}

std::vector<float> VectorIndex::dequantize(uint64_t fact_id) const {
    auto it = index_of_.find(fact_id);
    if (it == index_of_.end() || dim_ == 0) return {};
    const size_t idx = static_cast<size_t>(it->second);
    const float sc = scales_[idx];
    const int8_t* row = qflat_.data() + idx * dim_;
    std::vector<float> out(dim_);
    for (size_t i = 0; i < dim_; ++i) {
        out[i] = static_cast<float>(row[i]) * sc;
    }
    return out;
}

size_t VectorIndex::memory_bytes() const {
    // Contiguous payload + id/scale arrays + approximate hash map bucket cost.
    return qflat_.size() * sizeof(int8_t) +
           scales_.size() * sizeof(float) +
           ids_.size() * sizeof(uint64_t) +
           index_of_.size() * 24;
}

float VectorIndex::similarity(uint64_t fact_id,
                              std::span<const float> query) const {
    auto it = index_of_.find(fact_id);
    if (it == index_of_.end() || dim_ == 0 || query.size() != dim_) return 0.0f;
    const auto qv = quantize_vec(query);
    if (qv.scale <= 0.0f) return 0.0f;
    const size_t idx = static_cast<size_t>(it->second);
    const int8_t* v = qflat_.data() + idx * dim_;
    return static_cast<float>(dot_i8(v, qv.q.data(), dim_)) *
           scales_[idx] * qv.scale;
}

namespace {

inline bool heap_worse(const std::pair<uint64_t, float>& a,
                       const std::pair<uint64_t, float>& b) {
    // Min-heap comparator: root is the worst item currently kept (lowest score,
    // or largest id on tie) so deterministic ordering matches full sort.
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
}

inline void push_top_k(std::vector<std::pair<uint64_t, float>>& heap,
                       size_t k, uint64_t id, float score) {
    if (heap.size() < k) {
        heap.emplace_back(id, score);
        if (heap.size() == k) {
            std::make_heap(heap.begin(), heap.end(), heap_worse);
        }
        return;
    }
    const auto& worst = heap.front();
    if (score > worst.second ||
        (score == worst.second && id < worst.first)) {
        std::pop_heap(heap.begin(), heap.end(), heap_worse);
        heap.back() = {id, score};
        std::push_heap(heap.begin(), heap.end(), heap_worse);
    }
}

inline void finalize_top_k(std::vector<std::pair<uint64_t, float>>& out) {
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });
}

}  // namespace

std::vector<std::pair<uint64_t, float>> VectorIndex::top_k(
    std::span<const float> query,
    std::span<const uint64_t> candidates,
    size_t top_k) const {
    std::vector<std::pair<uint64_t, float>> out;
    if (dim_ == 0 || query.size() != dim_ || ids_.empty() || top_k == 0) {
        return out;
    }
    const auto qv = quantize_vec(query);
    if (qv.scale <= 0.0f) return out;
    const int8_t* qptr = qv.q.data();
    const float qscale = qv.scale;
    const size_t n = ids_.size();
    const size_t k = std::min(top_k, n);
    out.reserve(k);

    if (candidates.empty()) {
        // Pure branchless sequential streaming scan over contiguous SQ8 buffer.
        const int8_t* base = qflat_.data();
        const float* scs = scales_.data();
        const uint64_t* idp = ids_.data();
        for (size_t i = 0; i < n; ++i) {
#if defined(__GNUC__) || defined(__clang__)
            if (i + 4 < n) {
                __builtin_prefetch(base + (i + 4) * dim_, 0, 0);
            }
#endif
            const float sim =
                static_cast<float>(dot_i8(base + i * dim_, qptr, dim_)) *
                (scs[i] * qscale);
            push_top_k(out, k, idp[i], sim);
        }
    } else if (candidates.size() * 2 >= n) {
        // Majority of store eligible: build compact L1/L2 flat byte mask
        // instead of allocating a 50K-node unordered_set.
        std::vector<uint8_t> allow(n, 0);
        for (uint64_t fid : candidates) {
            auto it = index_of_.find(fid);
            if (it != index_of_.end()) allow[it->second] = 1;
        }
        const int8_t* base = qflat_.data();
        const float* scs = scales_.data();
        const uint64_t* idp = ids_.data();
        for (size_t i = 0; i < n; ++i) {
            if (!allow[i]) continue;
#if defined(__GNUC__) || defined(__clang__)
            if (i + 4 < n) {
                __builtin_prefetch(base + (i + 4) * dim_, 0, 0);
            }
#endif
            const float sim =
                static_cast<float>(dot_i8(base + i * dim_, qptr, dim_)) *
                (scs[i] * qscale);
            push_top_k(out, k, idp[i], sim);
        }
    } else {
        const int8_t* base = qflat_.data();
        const float* scs = scales_.data();
        for (uint64_t fid : candidates) {
            auto it = index_of_.find(fid);
            if (it == index_of_.end()) continue;
            const size_t idx = static_cast<size_t>(it->second);
            const float sim =
                static_cast<float>(dot_i8(base + idx * dim_, qptr, dim_)) *
                (scs[idx] * qscale);
            push_top_k(out, k, fid, sim);
        }
    }

    finalize_top_k(out);
    return out;
}

std::vector<std::pair<uint64_t, float>> VectorIndex::top_k_excluding(
    std::span<const float> query,
    const std::unordered_set<uint64_t>& excluded,
    size_t top_k) const {
    if (excluded.empty()) {
        return this->top_k(query, {}, top_k);
    }
    std::vector<std::pair<uint64_t, float>> out;
    if (dim_ == 0 || query.size() != dim_ || ids_.empty() || top_k == 0) {
        return out;
    }
    const auto qv = quantize_vec(query);
    if (qv.scale <= 0.0f) return out;
    const int8_t* qptr = qv.q.data();
    const float qscale = qv.scale;
    const size_t n = ids_.size();
    const size_t k = std::min(top_k, n);
    out.reserve(k);

    // Mark only excluded slots in O(|excluded|) - zero hash lookups in loop!
    std::vector<uint8_t> skip(n, 0);
    for (uint64_t eid : excluded) {
        auto it = index_of_.find(eid);
        if (it != index_of_.end()) skip[it->second] = 1;
    }
    const int8_t* base = qflat_.data();
    const float* scs = scales_.data();
    const uint64_t* idp = ids_.data();
    for (size_t i = 0; i < n; ++i) {
        if (skip[i]) continue;
#if defined(__GNUC__) || defined(__clang__)
        if (i + 4 < n) {
            __builtin_prefetch(base + (i + 4) * dim_, 0, 0);
        }
#endif
        const float sim =
            static_cast<float>(dot_i8(base + i * dim_, qptr, dim_)) *
            (scs[i] * qscale);
        push_top_k(out, k, idp[i], sim);
    }
    finalize_top_k(out);
    return out;
}

}  // namespace cmcore