// ContextMemory core - lexical and vector indexes.
//
// All indexes are in-process and dependency-free: BM25 over a hand-rolled
// inverted index with a small stopword list, and a dense vector index using
// brute-force cosine similarity with an AVX2 fast path. At single-user scale
// (thousands of facts) brute-force is microseconds; HNSW is a measured
// follow-up, not a default.

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cmcore {

// Lowercases and splits on non-alphanumeric boundaries, dropping stopwords
// and single characters.
std::vector<std::string> tokenize(std::string_view text);

// Deterministic morphological stemmer + dual-token BM25 tokenizer (emits exact
// token + prefixed stem token so exact matches outrank inflectional variants
// while "serviced"/"services", "work"/"works", "baking"/"bake" still match).
std::string stem_token(std::string_view token);
std::vector<std::string> tokenize_bm25(std::string_view text);

bool is_stopword(std::string_view token);

// Okapi BM25 index. add/remove/update maintain postings and document
// statistics; score() ranks a candidate set against a query.
class Bm25Index {
public:
    static constexpr double k1 = 1.5;
    static constexpr double b = 0.75;

    void add(uint64_t fact_id, std::span<const std::string> tokens);
    void remove(uint64_t fact_id);
    void update(uint64_t fact_id, std::span<const std::string> tokens);

    // Score candidate facts (empty candidate set = all indexed facts).
    // Returns (fact_id, score) pairs, highest score first, at most top_k.
    std::vector<std::pair<uint64_t, float>> score(
        std::span<const std::string> query_tokens,
        std::span<const uint64_t> candidates,
        size_t top_k) const;

    size_t size() const { return doc_len_.size(); }

private:
    std::unordered_map<std::string, std::vector<std::pair<uint64_t, uint32_t>>>
        postings_;  // term -> (fact_id, term freq)
    std::unordered_map<uint64_t, std::vector<std::string>>
        doc_terms_;  // fact_id -> unique terms (O(doc_terms) remove)
    std::unordered_map<uint64_t, uint32_t> doc_len_;
    uint64_t total_tokens_ = 0;
};

// Contiguous cache-friendly dense vector index with symmetric per-vector Int8
// scalar quantization (SQ8, 4x less RAM/flash than float32) and multi-arch
// SIMD dispatch (x86_64 runtime AVX2, ARM64 NEON / DotProd, scalar fallback).
class VectorIndex {
public:
    // Returns true if the fact already has an embedding (dimension lock).
    bool has(uint64_t fact_id) const;
    size_t dim() const { return dim_; }

    // Quantize & store a float32 vector (normalized internally to unit norm).
    void add(uint64_t fact_id, std::span<const float> vec);
    // Insert a pre-quantized SQ8 vector (used when loading SQ8 journals).
    void add_quantized(uint64_t fact_id, float scale,
                       std::span<const int8_t> qvec);
    void remove(uint64_t fact_id);

    // Approximate cosine similarity of an embedded fact against a float query.
    // Returns 0.0 if the fact has no embedding.
    float similarity(uint64_t fact_id, std::span<const float> query) const;

    // Top-k facts by cosine similarity among candidates (empty = all indexed).
    std::vector<std::pair<uint64_t, float>> top_k(
        std::span<const float> query,
        std::span<const uint64_t> candidates,
        size_t top_k) const;

    // Top-k facts by cosine similarity excluding a small set of inactive IDs
    // (avoids per-query hash-set allocation on 50K+ active-majority stores).
    std::vector<std::pair<uint64_t, float>> top_k_excluding(
        std::span<const float> query,
        const std::unordered_set<uint64_t>& excluded,
        size_t top_k) const;

    size_t size() const { return ids_.size(); }

    // Persistence & introspection.
    const std::vector<uint64_t>& ids() const { return ids_; }
    std::pair<float, std::span<const int8_t>> quantized_of(
        uint64_t fact_id) const {
        auto it = index_of_.find(fact_id);
        if (it == index_of_.end() || dim_ == 0) return {0.0f, {}};
        const size_t idx = static_cast<size_t>(it->second);
        return {scales_[idx],
                std::span<const int8_t>(qflat_.data() + idx * dim_, dim_)};
    }
    std::vector<float> dequantize(uint64_t fact_id) const;
    size_t memory_bytes() const;
    static const char* simd_backend();

private:
    size_t dim_ = 0;
    std::vector<uint64_t> ids_;
    std::vector<int8_t> qflat_;  // contiguous [ids_.size() * dim_] SQ8 in [-127, 127]
    std::vector<float> scales_;  // per-vector dequantization scale (max_abs / 127)
    std::unordered_map<uint64_t, uint32_t> index_of_;
};

}  // namespace cmcore