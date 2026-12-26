// ContextMemory core — ETMC store implementation.
//
// Capture -> reconcile -> project -> compile -> search -> pack.
// Reconcile is deterministic first: exact dedup, subject/predicate versioning
// with bi-temporal validity, projection maintenance. The read path is LLM-free
// and bounded: cheap intent routing compiles a QueryPlan, channels run over a
// narrowed candidate region, RRF fuses, and a token-budget packer selects the
// minimum sufficient evidence. Persistence is an append-only binary journal.

#include "cmcore/store.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <regex>
#include <unordered_set>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace cmcore {

namespace {

// --- binary helpers --------------------------------------------------------

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

constexpr u32 kJournalMagic = 0x434D4A4F;  // "CMJO"
constexpr u8 kRecEpisode = 0x01;
constexpr u8 kRecCell = 0x02;
constexpr u8 kRecProjection = 0x03;
constexpr u8 kRecEdge = 0x04;
constexpr u8 kRecEntity = 0x05;
constexpr u8 kRecEmbedding = 0x06;
constexpr u8 kRecSpan = 0x07;
constexpr u8 kRecSpanEmbedding = 0x08;
constexpr u8 kRecEmbeddingSQ8 = 0x09;
constexpr u8 kRecSpanEmbeddingSQ8 = 0x0A;

class Crc32 {
public:
    static u32 of(const void* data, size_t len) {
        struct Table {
            u32 v[256];
        };
        static const Table table = [] {
            Table t;
            for (u32 i = 0; i < 256; ++i) {
                u32 c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
                }
                t.v[i] = c;
            }
            return t;
        }();
        const auto* p = static_cast<const u8*>(data);
        u32 crc = 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            crc = table.v[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
        }
        return crc ^ 0xFFFFFFFFu;
    }
};

void put_u64(std::string& s, u64 v) {
    s.append(reinterpret_cast<const char*>(&v), 8);
}
void put_u32(std::string& s, u32 v) {
    s.append(reinterpret_cast<const char*>(&v), 4);
}
void put_u8(std::string& s, u8 v) { s.push_back(static_cast<char>(v)); }
void put_f32(std::string& s, float v) {
    s.append(reinterpret_cast<const char*>(&v), 4);
}
void put_str(std::string& s, const std::string& str) {
    put_u32(s, static_cast<u32>(str.size()));
    s.append(str);
}

struct Reader {
    const u8* p;
    const u8* end;
    bool need(size_t n) const { return p + n <= end; }
    bool u8_(u8& out) {
        if (!need(1)) return false;
        out = *p++;
        return true;
    }
    bool u32_(u32& out) {
        if (!need(4)) return false;
        std::memcpy(&out, p, 4);
        p += 4;
        return true;
    }
    bool u64_(u64& out) {
        if (!need(8)) return false;
        std::memcpy(&out, p, 8);
        p += 8;
        return true;
    }
    bool f32_(float& out) {
        if (!need(4)) return false;
        std::memcpy(&out, p, 4);
        p += 4;
        return true;
    }
    bool str_(std::string& out) {
        u32 len;
        if (!u32_(len) || !need(len)) return false;
        out.assign(reinterpret_cast<const char*>(p), len);
        p += len;
        return true;
    }
    bool str_vec_(std::vector<std::string>& out) {
        u32 n;
        if (!u32_(n)) return false;
        out.clear();
        out.reserve(n);
        for (u32 i = 0; i < n; ++i) {
            std::string s;
            if (!str_(s)) return false;
            out.push_back(std::move(s));
        }
        return true;
    }
};

// FNV-1a 64-bit.
u64 fnv1a(const std::string& s) {
    u64 h = 14695981039346656037ull;
    for (char c : s) {
        h ^= static_cast<u8>(c);
        h *= 1099511628211ull;
    }
    return h;
}

Timestamp now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch())
        .count();
}

std::string lower(const std::string& s) {
    std::string out = s;
    for (auto& c : out)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string normalize_key_token(const std::string& raw) {
    std::string s = lower(trim(raw));
    std::string out;
    out.reserve(s.size());
    bool prev_us = false;
    for (char ch : s) {
        if (ch == ' ' || ch == '-' || ch == '_' || ch == '/') {
            if (!out.empty() && !prev_us) {
                out.push_back('_');
                prev_us = true;
            }
        } else {
            out.push_back(ch);
            prev_us = false;
        }
    }
    if (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

std::string canonical_subject(const std::string& raw) {
    std::string s = normalize_key_token(raw);
    if (s == "the_user" || s == "i" || s == "me" || s == "myself" ||
        s == "speaker" || s == "user") {
        return "user";
    }
    return s;
}

std::string canonical_predicate(const std::string& raw) {
    static const std::unordered_map<std::string, std::string> kAliases = {
        // location
        {"location", "location"}, {"city", "location"},
        {"residence", "location"}, {"lives_in", "location"},
        {"live_in", "location"}, {"home", "location"},
        {"hometown", "location"}, {"address", "location"},
        {"current_city", "location"}, {"current_location", "location"},
        {"living_in", "location"}, {"moved_to", "location"},
        // employer
        {"employer", "employer"}, {"company", "employer"},
        {"workplace", "employer"}, {"works_at", "employer"},
        {"organization", "employer"}, {"org", "employer"},
        {"work", "employer"}, {"current_employer", "employer"},
        {"current_company", "employer"},
        // job_title
        {"job_title", "job_title"}, {"title", "job_title"},
        {"role", "job_title"}, {"position", "job_title"},
        {"occupation", "job_title"}, {"profession", "job_title"},
        {"job_role", "job_title"}, {"current_role", "job_title"},
        {"current_title", "job_title"}, {"job", "job_title"},
        // name
        {"name", "name"}, {"full_name", "name"},
        {"first_name", "name"}, {"user_name", "name"},
        // preference
        {"preference", "preference"}, {"favorite", "preference"},
        {"favourite", "preference"}, {"likes", "preference"},
        {"prefers", "preference"}, {"preferred", "preference"},
        // hobby
        {"hobby", "hobby"}, {"hobbies", "hobby"},
        {"interest", "hobby"}, {"interests", "hobby"},
        {"pastime", "hobby"},
        // pet
        {"pet", "pet"}, {"dog", "pet"}, {"cat", "pet"},
        {"pet_name", "pet"}, {"animal", "pet"},
        // plan
        {"plan", "plan"}, {"plans", "plan"}, {"trip", "plan"},
        {"travel", "plan"}, {"upcoming_plan", "plan"},
    };
    std::string key = normalize_key_token(raw);
    auto it = kAliases.find(key);
    return it != kAliases.end() ? it->second : key;
}

// Functional (single-valued) vs accumulative (multi-valued) predicates.
// Generic accumulative buckets like "fact", "preference", "possession", "plan",
// "event", "hobby" hold MANY simultaneously active memories (never overwrite
// each other on reconcile). Functional predicates ("name", "location",
// "employer", "job_title", "personal_best", scoped "service:*", etc.) evolve
// via bi-temporal superseding + SleepGate anti-interference.
bool is_multi_valued_predicate(const std::string& raw) {
    const std::string key = canonical_predicate(raw);
    if (key.empty()) return true;
    // Scoped functional slots like "service:guitar" or "personal_best:5k"
    // or explicit "current_*" evolve in place.
    if (key.starts_with("current_") || key.starts_with("service:") ||
        key.starts_with("personal_best:")) {
        return false;
    }
    static const std::unordered_set<std::string> kMulti = {
        "fact", "event", "experience", "preference", "hobby", "plan",
        "possession", "education", "health", "relationship", "pet",
        "schedule", "skill", "project", "item", "summary", "note", "detail",
        "dialogue", "topic", "memory", "observation", "activity", "food",
        "media", "music", "book", "movie", "purchase", "visit", "trip",
        "travel", "tip", "advice", "task", "errand", "issue", "problem",
        "goal", "achievement", "habit", "routine", "symptom", "medication",
        "allergy", "quote", "context", "assistant_fact", "session_summary",
        "question", "color", "sport", "cooking",
    };
    return kMulti.count(key) != 0;
}

// Compute distinct query-stem coverage [0,1] and adjacent query-bigram match
// ratio [0,1] for deterministic lexical precision reranking.
std::pair<float, float> query_coverage_and_bigrams(
    const std::vector<std::string>& q_stems,
    const std::string& doc_text) {
    if (q_stems.empty()) return {0.0f, 0.0f};
    const auto dtoks = tokenize(doc_text);
    if (dtoks.empty()) return {0.0f, 0.0f};
    std::unordered_set<std::string> dset;
    dset.reserve(dtoks.size() * 2);
    std::vector<std::string> dstems;
    dstems.reserve(dtoks.size());
    for (const auto& dt : dtoks) {
        std::string st = stem_token(dt);
        dset.insert(dt);
        dset.insert(st);
        dstems.push_back(std::move(st));
    }
    size_t covered = 0;
    for (const auto& qs : q_stems) {
        if (dset.count(qs)) ++covered;
    }
    const float cov = static_cast<float>(covered) /
                      static_cast<float>(q_stems.size());
    if (q_stems.size() < 2 || dstems.size() < 2) return {cov, 0.0f};

    size_t bi_hits = 0;
    const size_t n_bi = q_stems.size() - 1;
    for (size_t i = 0; i < n_bi; ++i) {
        const auto& a = q_stems[i];
        const auto& b = q_stems[i + 1];
        if (!dset.count(a) || !dset.count(b)) continue;
        bool is_near = false;
        for (size_t j = 0; j < dstems.size(); ++j) {
            if (dstems[j] == a) {
                const size_t hi = std::min(dstems.size(), j + 4);
                for (size_t k = (j > 2 ? j - 2 : 0); k < hi; ++k) {
                    if (k != j && dstems[k] == b) {
                        is_near = true;
                        break;
                    }
                }
                if (is_near) break;
            }
        }
        if (is_near) ++bi_hits;
    }
    return {cov, static_cast<float>(bi_hits) / static_cast<float>(n_bi)};
}

std::string canonical_proj_key(uint64_t container,
                               const std::string& subject,
                               const std::string& predicate) {
    return std::to_string(container) + '\x1f' + canonical_subject(subject) +
           '\x1f' + canonical_predicate(predicate);
}

SearchResult cell_to_result(const MemoryCell& c, float score = 0.0f,
                            bool proj_hit = false) {
    SearchResult r;
    r.cell_id = c.id;
    r.text = c.text;
    r.subject = c.subject;
    r.predicate = c.predicate;
    r.object = c.object;
    r.score = score;
    r.kind = c.kind;
    r.status = c.status;
    r.confidence = c.confidence;
    r.salience = c.salience;
    r.access_heat = c.access_heat;
    r.observed_at = c.observed_at;
    r.valid_from = c.valid_from;
    r.valid_until = c.valid_until;
    r.root_id = c.root_id;
    r.parent_id = c.parent_id;
    r.source_ref = c.source_ref;
    r.tags = c.tags;
    r.projection_hit = proj_hit;
    return r;
}

// Parse "N days/weeks/months/years ago" (digits, word numbers, "a/an",
// "a couple of", "a few") in lowercase text.
bool parse_ago(const std::string& lq, int64_t& ms_out) {
    static const std::regex re(
        R"(\b(\d+|a\s+couple(?:\s+of)?|a\s+few|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|days|week|weeks|month|months|year|years)\s+ago\b)");
    std::smatch m;
    try {
        if (!std::regex_search(lq, m, re) || m.size() < 3) return false;
        const std::string num = m[1].str();
        int n = 0;
        static const std::unordered_map<std::string, int> kWords = {
            {"a", 1}, {"an", 1}, {"one", 1}, {"two", 2}, {"three", 3},
            {"four", 4}, {"five", 5}, {"six", 6}, {"seven", 7}, {"eight", 8},
            {"nine", 9}, {"ten", 10},
        };
        if (num.find("couple") != std::string::npos) n = 2;
        else if (num.find("few") != std::string::npos) n = 3;
        else {
            auto wit = kWords.find(num);
            if (wit != kWords.end()) n = wit->second;
            else n = std::stoi(num);
        }
        if (n <= 0 || n > 200) return false;
        const std::string unit = m[2].str();
        int64_t unit_ms = 86'400'000LL;
        if (unit.starts_with("week")) unit_ms = 7LL * 86'400'000LL;
        else if (unit.starts_with("month")) unit_ms = 30LL * 86'400'000LL;
        else if (unit.starts_with("year")) unit_ms = 365LL * 86'400'000LL;
        ms_out = static_cast<int64_t>(n) * unit_ms;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// Parse "last / this past <weekday>" relative to at_time (UTC day math:
// 1970-01-01 was Thursday = 4, Sun = 0 .. Sat = 6).
bool parse_last_weekday(const std::string& lq, Timestamp at_time,
                        Timestamp& day_start_out) {
    static const std::pair<const char*, int> kDays[] = {
        {"sunday", 0}, {"monday", 1}, {"tuesday", 2}, {"wednesday", 3},
        {"thursday", 4}, {"friday", 5}, {"saturday", 6},
    };
    constexpr Timestamp kDay = 86'400'000LL;
    const int64_t ref_days = at_time / kDay;
    const int ref_wd = static_cast<int>(((ref_days + 4) % 7 + 7) % 7);
    for (const auto& [name, target_wd] : kDays) {
        if (lq.find(std::string("last ") + name) != std::string::npos ||
            lq.find(std::string("this past ") + name) != std::string::npos ||
            lq.find(std::string("past ") + name) != std::string::npos) {
            int delta = (ref_wd - target_wd + 7) % 7;
            if (delta == 0) delta = 7;
            day_start_out = (ref_days - delta) * kDay;
            return true;
        }
    }
    return false;
}

// Parse bare month mention ("in february", "during march") relative to at_time.
bool parse_recent_month(const std::string& lq, Timestamp at_time,
                        Timestamp& start_out, Timestamp& end_out) {
    static const std::pair<const char*, int> kMonths[] = {
        {"january", 1}, {"february", 2}, {"march", 3}, {"april", 4},
        {"may", 5}, {"june", 6}, {"july", 7}, {"august", 8},
        {"september", 9}, {"october", 10}, {"november", 11}, {"december", 12},
    };
    constexpr Timestamp kDay = 86'400'000LL;
    // Civil year/month from epoch days (Howard Hinnant's algorithm).
    const long long z = (at_time / kDay) + 719468LL;
    const long long era = (z >= 0 ? z : z - 146096LL) / 146097LL;
    const unsigned doe = static_cast<unsigned>(z - era * 146097LL);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int ref_y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    const int ref_m = static_cast<int>(mp + (mp < 10 ? 3 : -9));
    const int civil_y = ref_y + (ref_m <= 2 ? 1 : 0);

    for (const auto& [name, mo] : kMonths) {
        if (lq.find(std::string("in ") + name) != std::string::npos ||
            lq.find(std::string("during ") + name) != std::string::npos ||
            lq.find(std::string("of ") + name) != std::string::npos) {
            int y = civil_y;
            if (mo > ref_m) --y;
            // Compute epoch_ms inline for [y-mo-01, next_month-01).
            auto ymd = [](int yy, int mm, int dd) -> Timestamp {
                yy -= mm <= 2;
                const int er = (yy >= 0 ? yy : yy - 399) / 400;
                const unsigned ye = static_cast<unsigned>(yy - er * 400);
                const unsigned dy =
                    (153u * (mm + (mm > 2 ? -3 : 9)) + 2) / 5 + dd - 1;
                const unsigned de = ye * 365 + ye / 4 - ye / 100 + dy;
                const long long ds =
                    er * 146097LL + static_cast<long long>(de) - 719468LL;
                return static_cast<Timestamp>(ds) * 86'400'000LL;
            };
            start_out = ymd(y, mo, 1);
            end_out = (mo == 12) ? ymd(y + 1, 1, 1) : ymd(y, mo + 1, 1);
            return true;
        }
    }
    return false;
}

void sync_parent_dir(const std::string& path) {
#ifndef _WIN32
    const size_t slash = path.find_last_of('/');
    const std::string dir =
        (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    const int dfd = ::open(dir.c_str(), O_RDONLY);
    if (dfd >= 0) {
        ::fsync(dfd);
        ::close(dfd);
    }
#else
    (void)path;
#endif
}

std::string unique_tmp_path(const std::string& path) {
    static std::atomic<uint64_t> seq{0};
    return path + ".tmp." + std::to_string(now_ms()) + "." +
           std::to_string(++seq);
}

[[maybe_unused]] bool contains_any(const std::string& lower_text,
                  std::initializer_list<const char*> words) {
    for (const char* w : words) {
        if (lower_text.find(w) != std::string::npos) return true;
    }
    return false;
}

// --- serialization ----------------------------------------------------------

std::string serialize_episode(const Episode& e) {
    std::string s;
    put_u64(s, e.id);
    put_u64(s, e.container);
    put_str(s, e.role);
    put_str(s, e.content);
    put_u64(s, static_cast<u64>(e.observed_at));
    put_u64(s, e.session_id);
    put_u64(s, e.content_hash);
    return s;
}

bool deserialize_episode(const u8* data, size_t len, Episode& e) {
    Reader r{data, data + len};
    if (!r.u64_(e.id) || !r.u64_(e.container)) return false;
    if (!r.str_(e.role) || !r.str_(e.content)) return false;
    u64 v;
    if (!r.u64_(v)) return false;
    e.observed_at = static_cast<Timestamp>(v);
    if (!r.u64_(e.session_id) || !r.u64_(e.content_hash)) return false;
    return true;
}

std::string serialize_cell(const MemoryCell& c) {
    std::string s;
    put_u64(s, c.id);
    put_u64(s, c.container);
    put_str(s, c.subject);
    put_str(s, c.predicate);
    put_str(s, c.object);
    put_str(s, c.text);
    put_u8(s, static_cast<u8>(c.kind));
    put_u64(s, c.source_episode);
    put_u32(s, c.source_begin);
    put_u32(s, c.source_end);
    put_u64(s, static_cast<u64>(c.observed_at));
    put_u64(s, static_cast<u64>(c.valid_from));
    put_u64(s, static_cast<u64>(c.valid_until));
    put_u8(s, static_cast<u8>(c.status));
    put_f32(s, c.confidence);
    put_f32(s, c.salience);
    put_u32(s, c.access_heat);
    put_u64(s, c.root_id);
    put_u64(s, c.parent_id);
    {
        put_u32(s, static_cast<u32>(c.tags.size()));
        for (const auto& t : c.tags) put_str(s, t);
    }
    put_str(s, c.source_ref);
    {
        put_u32(s, static_cast<u32>(c.entity_ids.size()));
        for (uint64_t e : c.entity_ids) put_u64(s, e);
    }
    put_u64(s, c.content_hash);
    return s;
}

bool deserialize_cell(const u8* data, size_t len, MemoryCell& c) {
    Reader r{data, data + len};
    if (!r.u64_(c.id) || !r.u64_(c.container)) return false;
    if (!r.str_(c.subject) || !r.str_(c.predicate) || !r.str_(c.object) ||
        !r.str_(c.text))
        return false;
    u8 k;
    if (!r.u8_(k)) return false;
    c.kind = static_cast<CellKind>(k);
    if (!r.u64_(c.source_episode)) return false;
    if (!r.u32_(c.source_begin) || !r.u32_(c.source_end)) return false;
    u64 v;
    if (!r.u64_(v)) return false;
    c.observed_at = static_cast<Timestamp>(v);
    if (!r.u64_(v)) return false;
    c.valid_from = static_cast<Timestamp>(v);
    if (!r.u64_(v)) return false;
    c.valid_until = static_cast<Timestamp>(v);
    if (!r.u8_(k)) return false;
    c.status = static_cast<CellStatus>(k);
    if (!r.f32_(c.confidence) || !r.f32_(c.salience)) return false;
    if (!r.u32_(c.access_heat)) return false;
    if (!r.u64_(c.root_id) || !r.u64_(c.parent_id)) return false;
    if (!r.str_vec_(c.tags)) return false;
    if (!r.str_(c.source_ref)) return false;
    u32 n;
    if (!r.u32_(n)) return false;
    c.entity_ids.clear();
    c.entity_ids.reserve(n);
    for (u32 i = 0; i < n; ++i) {
        u64 eid;
        if (!r.u64_(eid)) return false;
        c.entity_ids.push_back(eid);
    }
    if (!r.u64_(c.content_hash)) return false;
    return true;
}

std::string serialize_projection(const StateProjection& p) {
    std::string s;
    put_u64(s, p.container);
    put_str(s, p.subject);
    put_str(s, p.predicate);
    put_u64(s, p.active_cell);
    put_u64(s, p.root_id);
    put_u64(s, p.version_count);
    put_u64(s, static_cast<u64>(p.updated_at));
    return s;
}

bool deserialize_projection(const u8* data, size_t len, StateProjection& p) {
    Reader r{data, data + len};
    if (!r.u64_(p.container)) return false;
    if (!r.str_(p.subject) || !r.str_(p.predicate)) return false;
    if (!r.u64_(p.active_cell) || !r.u64_(p.root_id) ||
        !r.u64_(p.version_count))
        return false;
    u64 v;
    if (!r.u64_(v)) return false;
    p.updated_at = static_cast<Timestamp>(v);
    return true;
}

std::string serialize_edge(const Edge& e) {
    std::string s;
    put_u64(s, e.id);
    put_u64(s, e.container);
    put_u8(s, static_cast<u8>(e.type));
    put_u64(s, e.from_id);
    put_u64(s, e.to_id);
    put_u64(s, static_cast<u64>(e.created_at));
    put_u8(s, e.deleted ? 1 : 0);
    return s;
}

bool deserialize_edge(const u8* data, size_t len, Edge& e) {
    Reader r{data, data + len};
    if (!r.u64_(e.id) || !r.u64_(e.container)) return false;
    u8 t;
    if (!r.u8_(t)) return false;
    e.type = static_cast<EdgeType>(t);
    if (!r.u64_(e.from_id) || !r.u64_(e.to_id)) return false;
    u64 v;
    if (!r.u64_(v)) return false;
    e.created_at = static_cast<Timestamp>(v);
    u8 flag;
    if (!r.u8_(flag)) return false;
    e.deleted = flag != 0;
    return true;
}

std::string serialize_entity(const Entity& en) {
    std::string s;
    put_u64(s, en.id);
    put_u64(s, en.container);
    put_str(s, en.name);
    put_u64(s, en.fact_ref);
    return s;
}

bool deserialize_entity(const u8* data, size_t len, Entity& en) {
    Reader r{data, data + len};
    if (!r.u64_(en.id) || !r.u64_(en.container)) return false;
    if (!r.str_(en.name)) return false;
    return r.u64_(en.fact_ref);
}

bool deserialize_embedding(const u8* data, size_t len, u64& cell_id,
                           std::vector<float>& vec) {
    Reader r{data, data + len};
    if (!r.u64_(cell_id)) return false;
    u32 n;
    if (!r.u32_(n)) return false;
    vec.clear();
    vec.reserve(n);
    for (u32 i = 0; i < n; ++i) {
        float x;
        if (!r.f32_(x)) return false;
        vec.push_back(x);
    }
    return true;
}

std::string serialize_embedding_sq8(u64 cell_id, float scale,
                                    std::span<const int8_t> qvec) {
    std::string s;
    s.reserve(16 + qvec.size());
    put_u64(s, cell_id);
    put_u32(s, static_cast<u32>(qvec.size()));
    put_f32(s, scale);
    s.append(reinterpret_cast<const char*>(qvec.data()), qvec.size());
    return s;
}

bool deserialize_embedding_sq8(const u8* data, size_t len, u64& cell_id,
                               float& scale, std::vector<int8_t>& qvec) {
    Reader r{data, data + len};
    if (!r.u64_(cell_id)) return false;
    u32 n;
    if (!r.u32_(n)) return false;
    if (!r.f32_(scale)) return false;
    if (!r.need(n)) return false;
    qvec.resize(n);
    if (n > 0) std::memcpy(qvec.data(), r.p, n);
    r.p += n;
    return true;
}

bool is_structured_header_line(const std::string& tline) {
    if (tline.empty() || tline.size() > 120) return false;
    if (tline.front() == '#') return true;
    if (tline.back() == ':') return true;
    if (tline.front() == '|' && tline.back() == '|' &&
        tline.find('|', 1) != std::string::npos) {
        // Skip markdown separator rows like |---|---|
        return tline.find_first_not_of("|-: \t") != std::string::npos;
    }
    return false;
}

std::string serialize_span(const EpisodeSpan& sp) {
    std::string s;
    put_u64(s, sp.id);
    put_u64(s, sp.container);
    put_u64(s, sp.episode_id);
    put_u64(s, sp.session_id);
    put_str(s, sp.role);
    put_str(s, sp.text);
    put_u64(s, static_cast<u64>(sp.observed_at));
    put_u8(s, sp.forgotten ? 1 : 0);
    return s;
}

bool deserialize_span(const u8* data, size_t len, EpisodeSpan& sp) {
    Reader r{data, data + len};
    if (!r.u64_(sp.id) || !r.u64_(sp.container) ||
        !r.u64_(sp.episode_id) || !r.u64_(sp.session_id))
        return false;
    if (!r.str_(sp.role) || !r.str_(sp.text)) return false;
    u64 v;
    if (!r.u64_(v)) return false;
    sp.observed_at = static_cast<Timestamp>(v);
    u8 flag;
    if (!r.u8_(flag)) return false;
    sp.forgotten = flag != 0;
    return true;
}

SpanResult span_to_result(const EpisodeSpan& sp, float score = 0.0f) {
    SpanResult r;
    r.span_id = sp.id;
    r.episode_id = sp.episode_id;
    r.session_id = sp.session_id;
    r.role = sp.role;
    r.text = sp.text;
    r.score = score;
    r.observed_at = sp.observed_at;
    return r;
}

float token_jaccard(const std::unordered_set<std::string>& a,
                    const std::unordered_set<std::string>& b) {
    if (a.empty() || b.empty()) return 0.0f;
    size_t inter = 0;
    const auto& small = (a.size() <= b.size()) ? a : b;
    const auto& big = (a.size() <= b.size()) ? b : a;
    for (const auto& t : small) {
        if (big.count(t)) ++inter;
    }
    const size_t uni = a.size() + b.size() - inter;
    return uni == 0 ? 0.0f : static_cast<float>(inter) / static_cast<float>(uni);
}

bool is_prose_heading_prefix(const std::string& p) {
    static const std::unordered_set<std::string> kHeadings = {
        "instructions", "instruction", "note", "notes", "tip", "tips",
        "step", "steps", "summary", "example", "examples", "ingredients",
        "warning", "important", "option", "options", "method", "methods",
        "phase", "part", "day", "chapter", "section", "title", "topic",
        "overview", "conclusion", "result", "results", "answer", "question",
        "pros", "cons", "benefits", "features", "details", "requirements",
        "materials", "equipment", "directions", "preparation", "recipe",
        "morning", "afternoon", "evening", "night", "monday", "tuesday",
        "wednesday", "thursday", "friday", "saturday", "sunday",
    };
    const std::string lp = lower(p);
    if (kHeadings.count(lp)) return true;
    // Also reject prefixes starting with digits ("1. Step", "Day 1").
    if (!lp.empty() && std::isdigit(static_cast<unsigned char>(lp.front()))) {
        return true;
    }
    return false;
}

std::string detect_turn_role(const std::string& line,
                             const std::string& fallback) {
    const size_t colon = line.find(':');
    if (colon != std::string::npos && colon >= 1 && colon <= 24) {
        bool ok = true;
        for (size_t i = 0; i < colon; ++i) {
            const unsigned char c = static_cast<unsigned char>(line[i]);
            if (!(std::isalnum(c) || c == ' ' || c == '_' || c == '-')) {
                ok = false;
                break;
            }
        }
        if (ok) {
            std::string prefix = trim(line.substr(0, colon));
            if (!prefix.empty() && !is_prose_heading_prefix(prefix)) {
                return prefix;
            }
        }
    }
    return fallback;
}

// --- fusion -----------------------------------------------------------------

// Maximum version-chain hops followed in any parent-chain walk. Corrupt
// journals (or crafted payloads) can contain parent cycles (A<->B); without a
// bound every chain walk becomes an infinite hang. 128 covers any real
// version history by orders of magnitude.
constexpr int kMaxChainDepth = 128;

std::unordered_map<uint64_t, float> rrf_fuse(
    const std::vector<std::vector<std::pair<uint64_t, float>>>& channels) {
    std::unordered_map<uint64_t, float> fused;
    for (const auto& channel : channels) {
        size_t rank = 0;
        for (const auto& [cid, score] : channel) {
            fused[cid] += 1.0f / (60.0f + static_cast<float>(rank));
            ++rank;
        }
    }
    return fused;
}

// --- date helpers -----------------------------------------------------------

Timestamp epoch_ms(int y, int mo, int d) {
    // Days from civil epoch (1970-01-01) — Howard Hinnant's algorithm.
    y -= mo <= 2;
    const int era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153u * (mo + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    const long long days = era * 146097LL + static_cast<long long>(doe) - 719468LL;
    return static_cast<Timestamp>(days) * 86'400'000LL;
}

// Extract an explicit date from lowercase question text. Returns true and sets
// out when a date is found (YYYY/MM/DD, YYYY-MM-DD, "march 5 2024", "in 2023").
bool extract_date(const std::string& lower, Timestamp& out) {
    static const std::regex slash_re(R"((\d{4})[/-](\d{1,2})[/-](\d{1,2}))");
    static const std::regex mdY_re(R"((\d{1,2})[,\s]*(\d{4}))");
    static const std::regex year_re(R"(\b(1[0-9]{3}|20[0-9]{2})\b)");
    static const std::regex bare_year_re(R"(\d{4})");
    std::smatch m;
    // NOTE: std::regex_search return value is load-bearing. A stale smatch
    // from a previous call must never be read (m.size() on no-match is 0).
    try {
        if (std::regex_search(lower, m, slash_re) && m.size() >= 4) {
            int y = std::stoi(m[1]), mo = std::stoi(m[2]), d = std::stoi(m[3]);
            if (mo < 1 || mo > 12 || d < 1 || d > 31) return false;
            out = epoch_ms(y, mo, d);
            return true;
        }
    } catch (const std::exception&) {
        return false;
    }
    // "<month> <day>, <year>" or "<month> <year>" or "<month> <day> <year>"
    // Iterate a fixed ordered month list so "sep" never shadows "september":
    // longest names first, deterministic regardless of hash order.
    static const std::pair<const char*, int> kMonths[] = {
        {"september", 9}, {"january", 1}, {"february", 2}, {"march", 3},
        {"april", 4}, {"august", 8}, {"november", 11}, {"december", 12},
        {"october", 10}, {"sept", 9}, {"jan", 1}, {"feb", 2}, {"mar", 3},
        {"apr", 4}, {"may", 5}, {"jun", 6}, {"jul", 7}, {"aug", 8},
        {"sep", 9}, {"oct", 10}, {"nov", 11}, {"dec", 12}, {"june", 6},
        {"july", 7},
    };
    for (const auto& [name, mo] : kMonths) {
        const size_t pos = lower.find(name);
        if (pos == std::string::npos) continue;
        const std::string rest = lower.substr(pos + std::strlen(name));
        try {
            int day = 0;
            int year = 0;
            if (std::regex_search(rest, m, mdY_re) && m.size() >= 3) {
                day = std::stoi(m[1]);
                year = std::stoi(m[2]);
            } else if (std::regex_search(rest, m, bare_year_re) &&
                       m.size() >= 1) {
                year = std::stoi(m[0]);
            } else {
                continue;  // month word without a year is not a date
            }
            if (year < 1000 || year > 2100) continue;
            if (day == 0) day = 1;
            if (day < 1 || day > 31) continue;
            out = epoch_ms(year, mo, day);
            return true;
        } catch (const std::exception&) {
            continue;
        }
    }
    try {
        if (std::regex_search(lower, m, year_re) && m.size() >= 1) {
            int y = std::stoi(m[0]);
            if (y < 1000 || y > 2100) return false;
            out = epoch_ms(y, 1, 1);
            return true;
        }
    } catch (const std::exception&) {
        return false;
    }
    return false;
}

}  // namespace

// --- Store ------------------------------------------------------------------

Store::Store(std::string container_tag)
    : container_tag_(std::move(container_tag)),
      container_(fnv1a(container_tag_)) {}

uint64_t Store::next_id() { return id_counter_++; }

uint64_t Store::capture_episode(const Episode& ep) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    Episode e = ep;
    if (e.container == 0) e.container = container_;
    if (e.observed_at == 0) e.observed_at = now_ms();
    e.content_hash = e.content_hash ? e.content_hash : fnv1a(e.content);
    e.id = next_id();
    episodes_.push_back(std::move(e));
    chunk_and_index_episode(episodes_.back());
    return episodes_.back().id;
}

void Store::index_span(const EpisodeSpan& sp) {
    if (sp.forgotten || sp.container != container_) return;
    span_bm25_.add(sp.id, tokenize_bm25(sp.text));
}

void Store::chunk_and_index_episode(const Episode& ep) {
    if (ep.content.empty() || ep.container != container_) return;
    constexpr size_t kSoftTurnBreak = 380;
    constexpr size_t kMaxSpanChars = 600;
    constexpr size_t kMaxStructuredSpanChars = 760;
    constexpr size_t kOverlapChars = 64;
    constexpr size_t kMaxSpansPerEpisode = 128;

    std::string cur_role = ep.role.empty() ? "user" : ep.role;
    std::string buf;
    std::string table_header;
    bool in_structured_block = false;
    size_t emitted = 0;

    auto flush_buf = [&](const std::string& role, bool carry_header) {
        std::string cleaned = trim(buf);
        buf.clear();
        if (cleaned.empty() || emitted >= kMaxSpansPerEpisode) return;
        EpisodeSpan sp;
        sp.id = next_id();
        sp.container = ep.container;
        sp.episode_id = ep.id;
        sp.session_id = ep.session_id;
        sp.role = role;
        sp.text = std::move(cleaned);
        sp.observed_at = ep.observed_at;
        span_id_to_index_[sp.id] = spans_.size();
        episode_to_spans_[ep.id].push_back(sp.id);
        spans_.push_back(std::move(sp));
        if (spans_.back().observed_at > max_span_observed_) {
            max_span_observed_ = spans_.back().observed_at;
        }
        index_span(spans_.back());
        ++emitted;
        if (carry_header && !table_header.empty()) {
            buf = table_header;
        }
    };

    size_t pos = 0;
    while (pos < ep.content.size() && emitted < kMaxSpansPerEpisode) {
        size_t nl = ep.content.find('\n', pos);
        std::string line = (nl == std::string::npos)
                               ? ep.content.substr(pos)
                               : ep.content.substr(pos, nl - pos);
        pos = (nl == std::string::npos) ? ep.content.size() : nl + 1;
        std::string tline = trim(line);
        if (tline.empty()) continue;

        std::string detected = detect_turn_role(tline, "");
        const bool is_generic_role =
            lower(detected) == "user" || lower(detected) == "assistant" ||
            lower(detected) == "tool" || lower(detected) == "system";
        // Inside an assistant essay, non-generic "Label: ..." lines are
        // prose subheadings, never a switch to a named dialogue speaker.
        if (!detected.empty() && !is_generic_role &&
            lower(cur_role) == "assistant") {
            detected.clear();
        }
        const bool is_named_speaker_switch =
            !detected.empty() && !is_generic_role &&
            lower(detected) != lower(cur_role);
        const bool is_role_switch =
            !detected.empty() && lower(detected) != lower(cur_role);
        const bool is_new_turn =
            !detected.empty() && (is_generic_role || is_role_switch);
        if (is_new_turn &&
            !buf.empty() &&
            (is_named_speaker_switch ||
             (is_role_switch && buf.size() >= 80) ||
             buf.size() >= kSoftTurnBreak)) {
            flush_buf(cur_role, false);
            table_header.clear();
            in_structured_block = false;
        } else if (is_new_turn) {
            table_header.clear();
            in_structured_block = false;
        }
        if (!detected.empty()) cur_role = detected;

        const bool is_table_row =
            tline.front() == '|' && tline.back() == '|' &&
            tline.find('|', 1) != std::string::npos;
        const bool is_table_or_list =
            tline.front() == '|' || tline.front() == '-' ||
            tline.front() == '*' || tline.find('\t') != std::string::npos;
        if (!is_new_turn && is_structured_header_line(tline)) {
            // For markdown tables, capture only the FIRST header row — do not
            // overwrite it with subsequent data rows.
            if (!is_table_row || !in_structured_block || table_header.empty() ||
                table_header.front() != '|') {
                table_header = tline;
            }
            in_structured_block = true;
        } else if (is_table_or_list) {
            in_structured_block = true;
        }
        const size_t max_chars =
            in_structured_block ? kMaxStructuredSpanChars : kMaxSpanChars;

        if (tline.size() <= max_chars) {
            if (!buf.empty() && buf.size() + 1 + tline.size() > max_chars) {
                const bool carry = in_structured_block && !table_header.empty() &&
                                   buf != table_header;
                flush_buf(cur_role, carry);
            }
            if (!buf.empty()) buf.push_back('\n');
            buf.append(tline);
        } else {
            // Split oversized single line on whitespace + UTF-8 codepoint
            // boundaries with overlap (never bisect multi-byte UTF-8 chars).
            auto is_utf8_cont = [](char ch) -> bool {
                return (static_cast<unsigned char>(ch) & 0xC0u) == 0x80u;
            };
            if (!buf.empty()) flush_buf(cur_role, false);
            size_t off = 0;
            while (off < tline.size() && emitted < kMaxSpansPerEpisode) {
                while (off < tline.size() && is_utf8_cont(tline[off])) ++off;
                if (off >= tline.size()) break;
                size_t take = std::min(max_chars, tline.size() - off);
                if (off + take < tline.size()) {
                    size_t ws = tline.rfind(' ', off + take);
                    if (ws != std::string::npos && ws > off + max_chars / 2) {
                        take = ws - off;
                    } else {
                        while (take > 1 && is_utf8_cont(tline[off + take])) {
                            --take;
                        }
                    }
                }
                std::string piece = tline.substr(off, take);
                if (off > 0 && !cur_role.empty()) {
                    buf = cur_role + ": " + piece;
                } else {
                    buf = std::move(piece);
                }
                flush_buf(cur_role, false);
                if (off + take >= tline.size()) break;
                size_t next_off =
                    off + ((take > kOverlapChars) ? (take - kOverlapChars) : take);
                while (next_off < tline.size() && is_utf8_cont(tline[next_off])) {
                    ++next_off;
                }
                if (next_off <= off) next_off = off + take;
                off = next_off;
            }
        }
    }
    if (!buf.empty() && buf != table_header) flush_buf(cur_role, false);
}

uint64_t Store::ensure_entity(const std::string& name, uint64_t cell_id) {
    const std::string lname = lower(name);
    auto cached = entity_name_to_id_.find(lname);
    uint64_t eid = (cached != entity_name_to_id_.end()) ? cached->second : 0;
    if (eid == 0) {
        Entity en;
        en.id = next_id();
        en.container = container_;
        en.name = name;
        en.fact_ref = cell_id;
        entities_.push_back(std::move(en));
        eid = entities_.back().id;
        entity_name_to_id_[lname] = eid;
        entity_id_to_name_[eid] = name;
    }
    auto& facts = entity_to_cells_[eid];
    if (std::find(facts.begin(), facts.end(), cell_id) == facts.end()) {
        facts.push_back(cell_id);
    }
    return eid;
}

uint64_t Store::resolve_entity(const std::string& name) const {
    auto it = entity_name_to_id_.find(lower(name));
    return it != entity_name_to_id_.end() ? it->second : 0;
}

void Store::index_cell(const MemoryCell& c) {
    std::string combined = c.text;
    if (!c.subject.empty()) combined += " " + c.subject;
    if (!c.predicate.empty()) combined += " " + c.predicate;
    if (!c.object.empty()) combined += " " + c.object;
    auto toks = tokenize_bm25(combined);
    bm25_.add(c.id, toks);
    for (const auto& t : c.tags) {
        // Tags are stored lowercased at reconcile time; lower() here is a
        // cheap guard for cells created via the low-level create_cell path.
        tag_to_cells_[lower(t)].push_back(c.id);
    }
    content_hash_to_cell_[c.text] = c.id;
}

void Store::unindex_cell(uint64_t cell_id) {
    bm25_.remove(cell_id);
    vectors_.remove(cell_id);
    const MemoryCell* c = cell(cell_id);
    if (c) {
        for (const auto& t : c->tags) {
            auto it = tag_to_cells_.find(lower(t));
            if (it != tag_to_cells_.end()) {
                auto& v = it->second;
                std::erase(v, cell_id);
                if (v.empty()) tag_to_cells_.erase(it);
            }
        }
        content_hash_to_cell_.erase(c->text);
    }
}

uint64_t Store::create_cell(const MemoryCell& cell) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    MemoryCell c = cell;
    c.id = next_id();
    c.container = container_;
    if (c.content_hash == 0) c.content_hash = fnv1a(c.text);
    cells_.push_back(std::move(c));
    const auto& stored = cells_.back();
    id_to_index_[stored.id] = cells_.size() - 1;
    if (stored.observed_at > max_cell_observed_) {
        max_cell_observed_ = stored.observed_at;
    }
    if (stored.valid_from > max_cell_valid_from_) {
        max_cell_valid_from_ = stored.valid_from;
    }
    if (stored.valid_until != kNever &&
        stored.valid_until < min_finite_valid_until_) {
        min_finite_valid_until_ = stored.valid_until;
    }
    const auto ku = static_cast<u32>(stored.kind);
    if (ku < 32) cell_kinds_present_ |= (1u << ku);
    if (stored.status != CellStatus::Active &&
        stored.status != CellStatus::Forgotten) {
        inactive_cell_ids_.insert(stored.id);
    }
    index_cell(stored);
    return stored.id;
}

void Store::update_projection(const MemoryCell& c) {
    if (c.subject.empty() || c.predicate.empty()) return;
    uint64_t version_count = 1;
    uint64_t root = c.root_id ? c.root_id : c.id;
    if (c.parent_id) {
        // count ancestors with cycle + depth guard (corrupt journal safety)
        uint64_t cur = c.parent_id;
        std::unordered_set<uint64_t> seen{cur};
        for (int depth = 0; depth < kMaxChainDepth && cur;) {
            ++version_count;
            const MemoryCell* p = cell(cur);
            if (!p || p->parent_id == 0) break;
            cur = p->parent_id;
            if (!seen.insert(cur).second) break;  // cycle
        }
    }
    const std::string key =
        canonical_proj_key(container_, c.subject, c.predicate);
    auto pit = proj_index_.find(key);
    if (pit != proj_index_.end() && pit->second < projections_.size()) {
        StateProjection& p = projections_[pit->second];
        p.active_cell = c.id;
        p.root_id = root;
        p.version_count = version_count;
        p.updated_at = c.observed_at;
        if (pit->second < persisted_projs_) dirty_full_rewrite_ = true;
        return;
    }
    StateProjection p;
    p.container = container_;
    p.subject = canonical_subject(c.subject);
    p.predicate = canonical_predicate(c.predicate);
    p.active_cell = c.id;
    p.root_id = root;
    p.version_count = version_count;
    p.updated_at = c.observed_at;
    proj_index_[key] = projections_.size();
    projections_.push_back(std::move(p));
}

const StateProjection* Store::projection(const std::string& subject,
                                         const std::string& predicate) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    const std::string key = canonical_proj_key(container_, subject, predicate);
    auto it = proj_index_.find(key);
    if (it != proj_index_.end() && it->second < projections_.size()) {
        return &projections_[it->second];
    }
    return nullptr;
}

uint64_t Store::reconcile(const CellInput& in) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (in.text.empty()) return 0;
    const Timestamp observed = in.observed_at ? in.observed_at : now_ms();
    const Timestamp valid = in.valid_from ? in.valid_from : observed;

    // 1. exact dedup — same text already active: no-op.
    auto hit = content_hash_to_cell_.find(in.text);
    if (hit != content_hash_to_cell_.end()) {
        const MemoryCell* existing = cell(hit->second);
        if (existing && existing->status == CellStatus::Active) {
            return existing->id;
        }
    }

    MemoryCell nc;
    nc.text = in.text;
    nc.subject = in.subject;
    nc.predicate = in.predicate;
    nc.object = in.object;
    nc.kind = in.kind;
    nc.observed_at = observed;
    nc.valid_from = valid;
    nc.valid_until = kNever;
    nc.confidence = in.confidence;
    nc.salience = in.salience;
    nc.source_ref = in.source_ref;
    nc.source_begin = in.source_begin;
    nc.source_end = in.source_end;
    nc.content_hash = fnv1a(in.text);
    // Tags were previously attached AFTER indexing, so the tag channel was
    // silently empty (plan.tags never matched). Normalize + attach BEFORE
    // create_cell/index_cell so tag_to_cells_ is actually populated.
    nc.tags.reserve(in.tags.size());
    for (const auto& t : in.tags) {
        if (t.empty()) continue;
        std::string lt = lower(t);
        if (std::find(nc.tags.begin(), nc.tags.end(), lt) == nc.tags.end())
            nc.tags.push_back(std::move(lt));
    }

    bool out_of_order = false;
    uint64_t multi_prev_id = 0;
    const bool explicit_expire = lower(trim(nc.object)) == "none";
    const bool functional_pred =
        !is_multi_valued_predicate(nc.predicate) || explicit_expire;
    if (!nc.subject.empty() && !nc.predicate.empty()) {
        const StateProjection* proj = projection(nc.subject, nc.predicate);
        if (proj && proj->active_cell) {
            const MemoryCell* cur = cell(proj->active_cell);
            if (cur) {
                if (!functional_pred) {
                    // Multi-valued / accumulative predicate: keep prior cell
                    // Active so distinct preferences, facts, purchases, and
                    // plans never erase each other.
                    if (!nc.source_ref.empty() &&
                        nc.source_ref == cur->source_ref) {
                        multi_prev_id = cur->id;
                    }
                } else if (valid >= cur->valid_from) {
                    // Functional versioning: supersede the current cell (O(1)).
                    auto oit = id_to_index_.find(cur->id);
                    if (oit != id_to_index_.end()) {
                        MemoryCell& old = cells_[oit->second];
                        old.valid_until = valid;
                        old.status = CellStatus::Superseded;
                        inactive_cell_ids_.insert(old.id);
                        if (valid < min_finite_valid_until_) {
                            min_finite_valid_until_ = valid;
                        }
                        if (oit->second < persisted_cells_) {
                            dirty_full_rewrite_ = true;
                        }
                        nc.parent_id = old.id;
                        nc.root_id = old.root_id ? old.root_id : old.id;
                    }
                } else {
                    out_of_order = true;  // earlier event: keep both, link
                }
            }
        }
    }

    uint64_t id = create_cell(nc);
    auto cit = id_to_index_.find(id);
    MemoryCell* created = (cit != id_to_index_.end()) ? &cells_[cit->second]
                                                      : nullptr;

    for (const auto& name : in.entities) {
        const uint64_t eid = ensure_entity(name, id);
        if (created && std::find(created->entity_ids.begin(),
                                 created->entity_ids.end(),
                                 eid) == created->entity_ids.end()) {
            created->entity_ids.push_back(eid);
        }
    }

    if (nc.parent_id) {
        add_edge(EdgeType::Updates, nc.parent_id, id, observed);
    } else if (multi_prev_id) {
        add_edge(EdgeType::Extends, multi_prev_id, id, observed);
    } else if (out_of_order) {
        const StateProjection* proj = projection(nc.subject, nc.predicate);
        if (proj && proj->active_cell) {
            add_edge(EdgeType::Related, proj->active_cell, id, observed);
        }
    }
    // Out-of-order (late-arriving older event) must never rewind the
    // projection: current truth stays at the newest valid_from. The older
    // cell remains queryable as history via the Related edge + validity
    // window, but the projection keeps pointing at the newest event.
    if (!nc.subject.empty() && !nc.predicate.empty() && !out_of_order) {
        update_projection(*created);
    }
    return id;
}

void Store::set_access_heat(uint64_t cell_id, uint32_t heat) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    auto it = id_to_index_.find(cell_id);
    if (it != id_to_index_.end()) {
        cells_[it->second].access_heat = heat;
        if (it->second < persisted_cells_) dirty_full_rewrite_ = true;
    }
}

void Store::bump_access(uint64_t cell_id) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    auto it = id_to_index_.find(cell_id);
    if (it != id_to_index_.end()) {
        uint32_t& h = cells_[it->second].access_heat;
        if (h < 0xFFFFFFFEu) {
            ++h;
            if (it->second < persisted_cells_) dirty_full_rewrite_ = true;
        }
    }
}

bool Store::forget(uint64_t cell_id) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    auto it = id_to_index_.find(cell_id);
    if (it == id_to_index_.end()) return false;
    const std::string ctext = cells_[it->second].text;
    const uint64_t src_ep = cells_[it->second].source_episode;
    if (cells_[it->second].status == CellStatus::Forgotten) return false;
    unindex_cell(cell_id);
    cells_[it->second].status = CellStatus::Forgotten;
    inactive_cell_ids_.erase(cell_id);
    dirty_full_rewrite_ = true;

    // Also suppress matching verbatim EpisodeSpans so forgotten facts never
    // leak back through Tier-2 span retrieval.
    const auto ctoks = tokenize(ctext);
    const std::string ltext = lower(trim(ctext));
    for (auto& sp : spans_) {
        if (sp.forgotten || sp.container != container_) continue;
        if (src_ep != 0 && sp.episode_id != src_ep) continue;
        const std::string lsp = lower(sp.text);
        bool match = (!ltext.empty() && lsp.find(ltext) != std::string::npos);
        if (!match && !ctoks.empty()) {
            const auto stoks = tokenize(sp.text);
            std::unordered_set<std::string> sset(stoks.begin(), stoks.end());
            size_t hits = 0;
            for (const auto& ct : ctoks) {
                if (sset.count(ct)) ++hits;
            }
            if (hits == ctoks.size() &&
                (ctoks.size() >= 2 || hits >= 1)) {
                match = true;
            }
        }
        if (match) {
            sp.forgotten = true;
            span_bm25_.remove(sp.id);
            span_vectors_.remove(sp.id);
        }
    }
    return true;
}

void Store::add_edge(EdgeType type, uint64_t from, uint64_t to, Timestamp at) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    Edge e;
    e.id = next_id();
    e.container = container_;
    e.type = type;
    e.from_id = from;
    e.to_id = to;
    e.created_at = at;
    const size_t idx = edges_.size();
    edges_.push_back(std::move(e));
    edge_adj_[from].push_back(idx);
    if (to != from) edge_adj_[to].push_back(idx);
}

void Store::link(EdgeType type, uint64_t from, uint64_t to, Timestamp at) {
    add_edge(type, from, to, at);
}

void Store::add_embedding(uint64_t cell_id, std::span<const float> vec) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    auto it = id_to_index_.find(cell_id);
    if (it == id_to_index_.end()) return;
    if (vectors_.has(cell_id)) dirty_full_rewrite_ = true;
    vectors_.add(cell_id, vec);
}

void Store::add_span_embedding(uint64_t span_id, std::span<const float> vec) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    auto it = span_id_to_index_.find(span_id);
    if (it == span_id_to_index_.end()) return;
    if (spans_[it->second].forgotten) return;
    if (span_vectors_.has(span_id)) dirty_full_rewrite_ = true;
    span_vectors_.add(span_id, vec);
}

std::vector<SpanResult> Store::episode_spans(uint64_t episode_id) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<SpanResult> out;
    auto it = episode_to_spans_.find(episode_id);
    if (it == episode_to_spans_.end()) return out;
    out.reserve(it->second.size());
    for (uint64_t sid : it->second) {
        auto sit = span_id_to_index_.find(sid);
        if (sit != span_id_to_index_.end() && sit->second < spans_.size()) {
            const auto& sp = spans_[sit->second];
            if (!sp.forgotten) out.push_back(span_to_result(sp));
        }
    }
    return out;
}

std::vector<SpanResult> Store::neighbor_spans(uint64_t span_id,
                                              int radius) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<SpanResult> out;
    if (radius <= 0) return out;
    auto sit = span_id_to_index_.find(span_id);
    if (sit == span_id_to_index_.end() || sit->second >= spans_.size()) {
        return out;
    }
    const uint64_t ep_id = spans_[sit->second].episode_id;
    auto eit = episode_to_spans_.find(ep_id);
    if (eit == episode_to_spans_.end()) return out;
    const auto& list = eit->second;
    auto pos_it = std::find(list.begin(), list.end(), span_id);
    if (pos_it == list.end()) return out;
    const ptrdiff_t idx = pos_it - list.begin();
    const ptrdiff_t lo = std::max<ptrdiff_t>(0, idx - radius);
    const ptrdiff_t hi =
        std::min<ptrdiff_t>(static_cast<ptrdiff_t>(list.size()) - 1, idx + radius);
    for (ptrdiff_t i = lo; i <= hi; ++i) {
        if (i == idx) continue;
        auto nit = span_id_to_index_.find(list[static_cast<size_t>(i)]);
        if (nit != span_id_to_index_.end() && nit->second < spans_.size()) {
            const auto& sp = spans_[nit->second];
            if (!sp.forgotten) out.push_back(span_to_result(sp));
        }
    }
    return out;
}

const MemoryCell* Store::cell(uint64_t id) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    auto it = id_to_index_.find(id);
    if (it != id_to_index_.end() && it->second < cells_.size())
        return &cells_[it->second];
    return nullptr;
}

const Episode* Store::episode(uint64_t id) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    for (const auto& e : episodes_) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

std::vector<SearchResult> Store::list_cells(size_t limit,
                                            bool include_inactive) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<SearchResult> out;
    out.reserve(std::min(limit, cells_.size()));
    for (const auto& c : cells_) {
        if (c.container != container_) continue;
        if (!include_inactive && c.status != CellStatus::Active) continue;
        out.push_back(cell_to_result(c));
        if (out.size() >= limit) break;
    }
    return out;
}

std::vector<Edge> Store::list_edges(size_t limit) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<Edge> out;
    out.reserve(std::min(limit, edges_.size()));
    for (const auto& e : edges_) {
        if (e.container != container_ || e.deleted) continue;
        out.push_back(e);
        if (out.size() >= limit) break;
    }
    return out;
}

std::vector<SearchResult> Store::timeline(const std::string& subject,
                                          const std::string& predicate) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<SearchResult> out;
    const StateProjection* proj = projection(subject, predicate);
    std::unordered_set<uint64_t> seen;
    if (proj && proj->active_cell) {
        uint64_t cur = proj->active_cell;
        for (int depth = 0;
             depth < kMaxChainDepth && cur && seen.insert(cur).second;
             ++depth) {
            const MemoryCell* c = cell(cur);
            if (!c) break;
            if (c->status != CellStatus::Forgotten &&
                c->status != CellStatus::Disputed) {
                out.push_back(cell_to_result(*c, 0.0f, cur == proj->active_cell));
            }
            // Include out-of-order Related history cells attached to cur.
            auto ait = edge_adj_.find(cur);
            if (ait != edge_adj_.end()) {
                for (size_t eidx : ait->second) {
                    const Edge& e = edges_[eidx];
                    if (e.deleted || e.container != container_) continue;
                    if (e.type != EdgeType::Related &&
                        e.type != EdgeType::Updates)
                        continue;
                    uint64_t other = (e.from_id == cur) ? e.to_id : e.from_id;
                    if (seen.count(other)) continue;
                    const MemoryCell* oc = cell(other);
                    if (oc &&
                        canonical_subject(oc->subject) ==
                            canonical_subject(subject) &&
                        canonical_predicate(oc->predicate) ==
                            canonical_predicate(predicate) &&
                        oc->status != CellStatus::Forgotten &&
                        oc->status != CellStatus::Disputed) {
                        seen.insert(other);
                        out.push_back(cell_to_result(*oc));
                    }
                }
            }
            if (c->parent_id == 0) break;
            cur = c->parent_id;
        }
    }
    std::sort(out.begin(), out.end(),
              [](const SearchResult& a, const SearchResult& b) {
                  if (a.valid_from != b.valid_from)
                      return a.valid_from > b.valid_from;
                  return a.cell_id > b.cell_id;
              });
    return out;
}

std::vector<std::pair<uint64_t, float>> Store::similar_cells(
    std::span<const float> query_vec, size_t top_k) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (query_vec.empty() || vectors_.dim() != query_vec.size() || top_k == 0) {
        return {};
    }
    std::vector<uint64_t> active_ids;
    active_ids.reserve(cells_.size());
    for (const auto& c : cells_) {
        if (c.container == container_ && c.status == CellStatus::Active) {
            active_ids.push_back(c.id);
        }
    }
    if (active_ids.empty()) return {};
    return vectors_.top_k(query_vec, active_ids, top_k);
}

// --- query compilation ------------------------------------------------------

void Store::resolve_relative_time(QueryPlan& plan, Timestamp at_time) const {
    if (plan.time_mode != TimeMode::Relative &&
        plan.time_mode != TimeMode::Historical)
        return;
    // already resolved to an explicit interval?
    if (plan.time_start != 0) return;
    const std::string lq = lower(plan.text);
    const std::string padded = " " + lq + " ";
    constexpr Timestamp kDay = 86'400'000LL;
    int64_t ago_ms = 0;
    if (parse_ago(lq, ago_ms)) {
        const int64_t margin =
            std::clamp<int64_t>(ago_ms / 4, 2 * kDay, 14 * kDay);
        plan.time_start = at_time - ago_ms - margin;
        plan.time_end = std::min(at_time, at_time - ago_ms + margin);
        return;
    }
    Timestamp wd_start = 0;
    if (parse_last_weekday(lq, at_time, wd_start)) {
        plan.time_start = wd_start - 2 * kDay;
        plan.time_end = std::min(at_time, wd_start + 3 * kDay);
        return;
    }
    if (padded.find(" yesterday ") != std::string::npos ||
        lq.find("yesterday") != std::string::npos) {
        plan.time_start = at_time - 2 * kDay;
        plan.time_end = at_time;
        return;
    }
    if (padded.find(" last week ") != std::string::npos ||
        lq.find("last week") != std::string::npos ||
        lq.find("past week") != std::string::npos ||
        lq.find("last weekend") != std::string::npos) {
        plan.time_start = at_time - 12 * kDay;
        plan.time_end = at_time;
        return;
    }
    if (padded.find(" last month ") != std::string::npos ||
        lq.find("last month") != std::string::npos ||
        lq.find("past month") != std::string::npos) {
        plan.time_start = at_time - 36 * kDay;
        plan.time_end = at_time;
        return;
    }
    if (padded.find(" last year ") != std::string::npos ||
        lq.find("last year") != std::string::npos ||
        lq.find("past year") != std::string::npos) {
        plan.time_start = at_time - 400 * kDay;
        plan.time_end = at_time;
        return;
    }
    // Default historical/relative window: past 90 days.
    plan.time_end = at_time;
    plan.time_start = at_time - 90LL * kDay;
}

std::pair<std::string, std::string> Store::infer_subject_predicate(
    const std::string& question,
    const std::vector<std::string>& entities) const {
    const std::string lq = lower(question);
    // Word-boundary routing: substring search on raw text misfires
    // ("my" in "enemy", "was" in "wash", "old" in "gold", "link" in
    // "blinking"). Single words match on token set; multi-word phrases match
    // on space-padded substring with left boundary.
    std::unordered_set<std::string> toks;
    {
        std::string cur;
        for (char ch : lq) {
            if (std::isalnum(static_cast<unsigned char>(ch))) {
                cur.push_back(ch);
            } else {
                if (!cur.empty()) toks.insert(cur);
                cur.clear();
            }
        }
        if (!cur.empty()) toks.insert(cur);
    }
    const std::string padded = " " + lq + " ";
    auto has_word = [&](const char* w) -> bool {
        std::string s(w);
        if (s.find(' ') != std::string::npos) {
            return padded.find(" " + s) != std::string::npos;
        }
        return toks.count(s) != 0;
    };
    std::string subject;
    if (has_word("i") || has_word("my") || has_word("i'm") ||
        has_word("i've") || has_word("i am") || has_word("me") ||
        has_word("user")) {
        subject = "user";
    }
    // If an explicit entity is present, prefer it as the subject for
    // non-self-directed questions.
    if (subject.empty() && !entities.empty()) subject = entities[0];

    std::string predicate;
    struct Lex {
        const char* pred;
        std::initializer_list<const char*> words;
    };
    static const Lex lex[] = {
        {"job_title", {"job title", "title", "role", "position", "promoted",
                       "occupation", "profession", "professional"}},
        {"employer", {"work", "works", "worked", "employer", "company",
                      "joined", "employ", "office", "boss", "employed",
                      "workplace"}},
        {"location", {"live", "lives", "lived", "living", "city", "address",
                      "moved", "move", "reside", "resides", "hometown",
                      "located", "based", "home"}},
        {"name", {"name", "called", "named"}},
        {"preference", {"prefer", "favorite", "favourite", "like", "love",
                        "want", "likes", "prefers"}},
        {"hobby", {"hobby", "enjoy", "interest"}},
        {"pet", {"pet", "dog", "cat"}},
        {"plan", {"planning", "plan", "trip", "travel", "going"}},
    };
    for (const auto& entry : lex) {
        for (const char* w : entry.words) {
            if (has_word(w)) {
                predicate = entry.pred;
                break;
            }
        }
        if (!predicate.empty()) break;
    }

    // Dynamic functional projection discovery: if a functional projection
    // already exists for `subject` (e.g. "personal_best", "service:guitar")
    // whose predicate stems match the query, prefer it over missing/generic
    // lexicon guesses (100% general, zero benchmark hardcoding).
    const std::string csubj = canonical_subject(subject.empty() ? "user" : subject);
    const auto qtoks = tokenize(lq);
    std::unordered_set<std::string> qstems;
    for (const auto& qt : qtoks) {
        qstems.insert(qt);
        qstems.insert(stem_token(qt));
    }
    std::string dyn_pred;
    size_t dyn_best_hits = 0;
    for (const auto& p : projections_) {
        if (p.container != container_ || p.subject != csubj) continue;
        if (is_multi_valued_predicate(p.predicate)) continue;
        // Split predicate on '_' and ':' into meaningful tokens.
        std::vector<std::string> ptoks;
        std::string cur;
        for (char ch : p.predicate) {
            if (std::isalnum(static_cast<unsigned char>(ch))) {
                cur.push_back(ch);
            } else {
                if (cur.size() >= 2) ptoks.push_back(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 2) ptoks.push_back(cur);
        if (ptoks.empty()) continue;
        size_t hits = 0;
        for (const auto& pt : ptoks) {
            if (qstems.count(pt) || qstems.count(stem_token(pt))) ++hits;
        }
        // Require all predicate tokens to match (e.g. "personal"+"best",
        // or "service"+"guitar") so unrelated slots never misfire.
        if (hits == ptoks.size() && hits > dyn_best_hits) {
            dyn_best_hits = hits;
            dyn_pred = p.predicate;
        }
    }
    if (!dyn_pred.empty() &&
        (predicate.empty() || is_multi_valued_predicate(predicate) ||
         projection(csubj, predicate) == nullptr)) {
        if (subject.empty()) subject = csubj;
        predicate = dyn_pred;
    }

    return {subject, predicate};
}

CompiledQuery Store::compile(const std::string& question,
                             Timestamp at_time) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    const std::string lq = lower(question);
    CompiledQuery cq;
    QueryPlan& plan = cq.plan;
    SearchTrace& trace = cq.trace;
    plan.text = question;
    plan.query_at = at_time ? at_time : now_ms();

    // 1. Time mode (word-boundary: "was" must not fire inside "wash",
    // "old" inside "gold", "then" inside "northern").
    std::unordered_set<std::string> qtok_set;
    {
        std::string cur;
        for (char ch : lq) {
            if (std::isalnum(static_cast<unsigned char>(ch))) {
                cur.push_back(ch);
            } else {
                if (!cur.empty()) qtok_set.insert(cur);
                cur.clear();
            }
        }
        if (!cur.empty()) qtok_set.insert(cur);
    }
    const std::string padded = " " + lq + " ";
    auto has_phrase = [&](const char* w) -> bool {
        return padded.find(std::string(" ") + w) != std::string::npos;
    };
    auto has_tok = [&](const char* w) -> bool {
        std::string s(w);
        if (s.find(' ') != std::string::npos) return has_phrase(w);
        return qtok_set.count(s) != 0;
    };
    auto has_any = [&](std::initializer_list<const char*> words) -> bool {
        for (const char* w : words)
            if (has_tok(w)) return true;
        return false;
    };
    // Check relative time BEFORE "in the past" so "in the past month" routes
    // to Relative rather than Historical (superseded). Simple past tense "was"
    // is NOT unconditionally Historical — it only promotes to Historical below
    // if anchored to a historical/superseded entity on a functional projection.
    Timestamp wd_probe = 0;
    const bool has_relative_cue =
        has_any({"ago", "last week", "last month", "last year",
                 "past week", "past month", "past year", "last weekend",
                 "yesterday", "recent"}) ||
        parse_last_weekday(lq, at_time, wd_probe);
    if (has_any({"now", "currently", "right now", "at the moment", "today",
                 "these days", "lately", "current"})) {
        plan.time_mode = TimeMode::Current;
        plan.time_end = at_time;
    } else if (has_relative_cue) {
        plan.time_mode = TimeMode::Relative;
        plan.time_end = at_time;
    } else if (has_any({"before", "used to", "previously", "prior", "earlier",
                        "then", "formerly", "in the past", "old",
                        "originally", "initially"})) {
        plan.time_mode = TimeMode::Historical;
        plan.time_end = at_time;
    } else {
        Timestamp date = 0;
        Timestamp m_start = 0, m_end = 0;
        if (extract_date(lq, date)) {
            plan.time_mode = TimeMode::Interval;
            plan.time_start = date;
            plan.time_end = date + 86'400'000LL;
        } else if (parse_recent_month(lq, at_time, m_start, m_end)) {
            plan.time_mode = TimeMode::Interval;
            plan.time_start = m_start;
            plan.time_end = std::min(at_time, m_end);
        } else {
            plan.time_mode = TimeMode::None;
            plan.time_end = at_time;
        }
    }
    resolve_relative_time(plan, at_time);
    trace.time_mode = plan.time_mode;

    // 2. Entity seeds via token n-gram lookup (O(tokens), not O(entities)).
    // Multi-word entities ("new york") match on joined bigrams/trigrams.
    // Generic role words carry no identity and must not seed the channel.
    {
        const auto qtoks = tokenize(lq);
        std::unordered_set<std::string> seen;
        auto try_seed = [&](const std::string& key) {
            if (key.size() < 3 || seen.count(key)) return;
            if (key == "user" || key == "agent" || key == "system" ||
                key == "assistant")
                return;
            auto it = entity_name_to_id_.find(key);
            if (it == entity_name_to_id_.end()) return;
            auto nm = entity_id_to_name_.find(it->second);
            seen.insert(key);
            plan.entity_seeds.push_back(
                nm != entity_id_to_name_.end() ? nm->second : key);
        };
        for (size_t i = 0; i < qtoks.size() && plan.entity_seeds.size() < 8;
             ++i) {
            try_seed(qtoks[i]);
            if (i + 1 < qtoks.size()) {
                std::string bi = qtoks[i] + " " + qtoks[i + 1];
                try_seed(bi);
            }
            if (i + 2 < qtoks.size()) {
                std::string tri =
                    qtoks[i] + " " + qtoks[i + 1] + " " + qtoks[i + 2];
                try_seed(tri);
            }
        }
        // Substring fallback for single-token entities embedded in
        // compounds the tokenizer split (rare; bounded: first 64 entities).
        // Skipped at scale — n-gram lookup above covers the hot path.
        if (plan.entity_seeds.empty() && entities_.size() <= 64) {
            for (const auto& e : entities_) {
                if (e.container != container_) continue;
                if (plan.entity_seeds.size() >= 8) break;
                const std::string lname = lower(e.name);
                if (lname.size() < 3) continue;
                if (lname == "user" || lname == "agent" || lname == "system" ||
                    lname == "assistant" || lname == "the" || lname == "a")
                    continue;
                if (lq.find(lname) != std::string::npos) {
                    plan.entity_seeds.push_back(e.name);
                }
            }
        }
    }

    // 3. Relation mode (word-boundary: "link" must not fire in "blinking")
    const bool is_agg = has_any({
        "how many", "total", "count", "all the", "number of", "times did",
        "every time", "list all", "the most", "the least", "highest", "lowest",
        "longest", "shortest", "earliest", "latest", "oldest", "newest",
        "faster", "slower", "compare", "difference between", "more than",
        "combined", "together", "altogether", "order of", "chronological",
    });
    const bool is_rec = has_any({
        "recommend", "recommendations", "suggest", "suggestions", "tips",
        "advice", "resources", "ideas", "what should i", "any good",
        "where can i", "what to", "help me choose",
    });
    if (is_agg ||
        has_any({"between", "both", "related to", "how are", "compared",
                 "connect", "connects", "connection", "link", "links",
                 "how do", "how does", "first", "which came"})) {
        plan.relation_mode = RelationMode::MultiHop;
        plan.expansion_cap = 2;
    } else if (has_any({"why", "because", "caused", "led to", "resulted",
                        "how to", "steps", "process", "reason"})) {
        plan.relation_mode = RelationMode::Causal;
        plan.expansion_cap = 2;
    } else {
        plan.relation_mode = RelationMode::Direct;
    }
    trace.relation_mode = plan.relation_mode;

    // 4. Tags — tokens of the question that match known tags.
    const auto toks = tokenize(question);
    for (const auto& tok : toks) {
        auto it = tag_to_cells_.find(tok);
        if (it != tag_to_cells_.end()) {
            plan.tags.push_back(it->first);
            if (plan.tags.size() >= 4) break;
        }
    }

    // 5. Subject/predicate hint for direct projection hits.
    std::tie(plan.subject_hint, plan.predicate_hint) =
        infer_subject_predicate(question, plan.entity_seeds);
    if (is_rec && plan.predicate_hint.empty()) {
        if (plan.subject_hint.empty()) plan.subject_hint = "user";
    }
    // Smart past-tense entity-anchored Historical promotion:
    // "What was the user's job title at Acme?" -> Acme appears in a superseded
    // version on (user, job_title) => Historical! Whereas "What was my personal
    // best time in the 5K?" has no superseded entity anchor => Current!
    if (plan.time_mode == TimeMode::None &&
        (has_tok("was") || has_tok("were")) &&
        !plan.subject_hint.empty() && !plan.predicate_hint.empty() &&
        !is_multi_valued_predicate(plan.predicate_hint) &&
        !plan.entity_seeds.empty() &&
        (padded.find(" at ") != std::string::npos ||
         padded.find(" for ") != std::string::npos ||
         padded.find(" in ") != std::string::npos ||
         padded.find(" with ") != std::string::npos)) {
        const StateProjection* proj =
            projection(plan.subject_hint, plan.predicate_hint);
        if (proj && proj->version_count > 1 && proj->active_cell) {
            const MemoryCell* active_c = cell(proj->active_cell);
            uint64_t cur = active_c ? active_c->parent_id : 0;
            std::unordered_set<uint64_t> seen;
            bool hits_superseded_entity = false;
            for (int d = 0; d < kMaxChainDepth && cur && seen.insert(cur).second;
                 ++d) {
                const MemoryCell* c = cell(cur);
                if (!c) break;
                const std::string lc = lower(c->text + " " + c->object);
                for (const auto& ent : plan.entity_seeds) {
                    if (lc.find(lower(ent)) != std::string::npos) {
                        hits_superseded_entity = true;
                        break;
                    }
                }
                if (hits_superseded_entity) break;
                cur = c->parent_id;
            }
            if (hits_superseded_entity) {
                plan.time_mode = TimeMode::Historical;
                plan.time_end = at_time;
                trace.time_mode = plan.time_mode;
            }
        }
    }
    // A functional projection-bearing hint with no explicit temporal framing
    // is a "current state" question ("Where does the user live?"), even without
    // the word "now". Multi-valued predicates ("preference", "plan", "hobby")
    // stay TimeMode::None so all active facts compete freely without SleepGate.
    const bool functional_proj =
        !plan.subject_hint.empty() && !plan.predicate_hint.empty() &&
        !is_multi_valued_predicate(plan.predicate_hint) &&
        projection(plan.subject_hint, plan.predicate_hint) != nullptr;
    if (plan.time_mode == TimeMode::None && functional_proj) {
        plan.time_mode = TimeMode::Current;
        plan.time_end = at_time;
        trace.time_mode = plan.time_mode;
    }
    trace.routed_by_projection = functional_proj;

    // 6. Complexity → budget + candidate cap.
    const size_t qlen = question.size();
    const size_t nent = plan.entity_seeds.size();
    const bool multi = plan.relation_mode != RelationMode::Direct;
    if (is_agg) {
        plan.token_budget = 1400;
        plan.candidate_cap = 36;
    } else if (multi || qlen > 160 || nent >= 2) {
        plan.token_budget = 896;
        plan.candidate_cap = 32;
    } else if (is_rec || qlen > 80 || nent == 1) {
        plan.token_budget = 896;
        plan.candidate_cap = 20;
    } else {
        plan.token_budget = 640;
        plan.candidate_cap = 16;
    }

    return cq;
}

// --- read path --------------------------------------------------------------

std::vector<uint64_t> Store::active_candidates(const QueryPlan& plan,
                                               Timestamp at) const {
    std::vector<uint64_t> out;
    out.reserve(cells_.size());
    const Timestamp t0 = plan.time_start;
    const Timestamp t1 = plan.time_end != kNever ? plan.time_end : at;
    const Timestamp vis =
        (plan.query_at != kNever && plan.query_at > 0) ? plan.query_at : at;
    for (const auto& c : cells_) {
        if (c.container != container_) continue;
        // kind_mask guard: crafted journals / FFI can carry kind > 31;
        // a 1u << 32+ shift is UB. Unknown kinds never match.
        const auto kind_u = static_cast<u32>(c.kind);
        if (kind_u >= 32 || !(plan.kind_mask & (1u << kind_u))) continue;
        bool keep = false;
        switch (plan.time_mode) {
            case TimeMode::Current:
            case TimeMode::None:
                keep = c.active_at(t1);
                break;
            case TimeMode::Historical:
                // cells observed by vis whose window existed at some point
                if (c.observed_at <= vis) {
                    if (c.status == CellStatus::Active) {
                        keep = c.valid_from <= vis;
                    } else if (c.status_allows_history()) {
                        keep = c.valid_until <= vis;  // already closed
                    }
                }
                break;
            case TimeMode::Interval:
            case TimeMode::Relative: {
                // Keep all active cells observed by question time `vis` so
                // sessions discussing earlier events ("in mid-February...")
                // stay visible while Channel 6 ranks target-window proximity.
                if (c.observed_at <= vis && c.status != CellStatus::Forgotten &&
                    c.status != CellStatus::Disputed) {
                    keep = c.valid_from <= vis && c.valid_until > t0;
                }
                break;
            }
        }
        if (!keep) continue;
        // Tags are now a soft ranking boost (Channel 5 in search()) rather
        // than a hard filter so a stray tag match in a question never drops
        // relevant untagged memories.
        out.push_back(c.id);
    }
    // project-direct hits: ensure the active chain cells are always present.
    // Cycle + depth guarded.
    if (!plan.subject_hint.empty() && !plan.predicate_hint.empty()) {
        const StateProjection* proj = projection(plan.subject_hint,
                                                 plan.predicate_hint);
        if (proj && proj->active_cell) {
            uint64_t cur = proj->active_cell;
            std::unordered_set<uint64_t> chain_seen;
            for (int depth = 0;
                 depth < kMaxChainDepth && cur && chain_seen.insert(cur).second;
                 ++depth) {
                const MemoryCell* c = cell(cur);
                if (!c) break;
                if (c->status != CellStatus::Forgotten &&
                    c->status != CellStatus::Disputed &&
                    std::find(out.begin(), out.end(), cur) == out.end()) {
                    out.push_back(cur);
                }
                if (c->parent_id == 0) break;
                cur = c->parent_id;
            }
        }
    }
    // candidate_cap == 0 means "no candidates" (used by tests to probe the
    // empty path), not "everything": without this guard a 0 cap resizes to 0
    // and BM25's empty-means-all rule would then score the whole store.
    if (plan.candidate_cap == 0) {
        out.clear();
        return out;
    }
    return out;
}

void Store::add_expanded(const std::vector<SearchResult>& hits,
                         const QueryPlan& plan, Timestamp at,
                         std::vector<SearchResult>& out) const {
    if (plan.expansion_cap == 0) return;
    std::unordered_set<uint64_t> seen;
    for (const auto& h : out) seen.insert(h.cell_id);
    std::vector<uint64_t> frontier;
    for (const auto& h : hits) frontier.push_back(h.cell_id);

    for (uint32_t hop = 0; hop < plan.expansion_cap && !frontier.empty(); ++hop) {
        std::vector<uint64_t> next;
        for (uint64_t cid : frontier) {
            auto ait = edge_adj_.find(cid);
            if (ait == edge_adj_.end()) continue;
            for (size_t eidx : ait->second) {
                const Edge& e = edges_[eidx];
                if (e.container != container_ || e.deleted) continue;
                if (e.type == EdgeType::Related && plan.expansion_cap < 2)
                    continue;
                uint64_t other = (e.from_id == cid) ? e.to_id : e.from_id;
                if (seen.count(other)) continue;
                const MemoryCell* c = cell(other);
                const bool historical_ok =
                    plan.time_mode == TimeMode::Historical &&
                    c && c->status_allows_history();
                if (c && (c->active_at(at) || historical_ok)) {
                    seen.insert(other);
                    out.push_back(cell_to_result(*c));
                    next.push_back(other);
                }
            }
        }
        frontier = std::move(next);
    }
}

std::vector<SearchResult> Store::search(const QueryPlan& plan,
                                        std::span<const float> query_vec) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<SearchResult> results;
    if (plan.candidate_cap == 0 || cells_.empty()) return results;
    const Timestamp at =
        (plan.query_at != kNever && plan.query_at > 0)
            ? plan.query_at
            : (plan.time_end != kNever ? plan.time_end : now_ms());

    // Zero-hash-allocation fast path when every non-forgotten active cell is
    // eligible at `at` (common interactive & 50K-cell edge case).
    const bool all_active_fast =
        (plan.time_mode == TimeMode::Current ||
         plan.time_mode == TimeMode::None) &&
        at >= max_cell_observed_ &&
        at >= max_cell_valid_from_ &&
        at < min_finite_valid_until_ &&
        (cell_kinds_present_ & ~plan.kind_mask) == 0;

    std::vector<uint64_t> candidates;
    if (!all_active_fast) {
        candidates = active_candidates(plan, at);
        if (candidates.empty() && !plan.fallback) return results;
        if (candidates.empty() && plan.fallback) {
            // widen: full container, active at `at`.
            QueryPlan wide = plan;
            wide.tags.clear();
            wide.time_mode = TimeMode::None;
            wide.time_start = 0;
            wide.time_end = kNever;
            candidates = active_candidates(wide, at);
        }
        if (candidates.empty()) return results;
    }

    const size_t chan_k = std::max<size_t>(plan.candidate_cap * 3, 24);

    // Channel 1: lexical BM25 with morphological stemming over ALL candidates.
    std::vector<std::pair<uint64_t, float>> bm25_ranked;
    if (all_active_fast) {
        bm25_ranked = bm25_.score(
            tokenize_bm25(plan.text), {},
            chan_k + std::min<size_t>(inactive_cell_ids_.size(), 64));
        if (!inactive_cell_ids_.empty()) {
            std::erase_if(bm25_ranked, [&](const auto& p) {
                return p.second <= 0.0f ||
                       inactive_cell_ids_.count(p.first) != 0;
            });
            if (bm25_ranked.size() > chan_k) bm25_ranked.resize(chan_k);
        } else {
            std::erase_if(bm25_ranked, [](const auto& p) { return p.second <= 0.0f; });
        }
    } else {
        bm25_ranked = bm25_.score(tokenize_bm25(plan.text), candidates, chan_k);
        std::erase_if(bm25_ranked, [](const auto& p) { return p.second <= 0.0f; });
    }

    // Channel 2: dense vector over ALL valid candidates (4x unrolled AVX2 SQ8).
    std::vector<std::pair<uint64_t, float>> vec_ranked;
    if (!query_vec.empty() && vectors_.dim() == query_vec.size()) {
        if (all_active_fast) {
            vec_ranked = vectors_.top_k_excluding(
                query_vec, inactive_cell_ids_, chan_k);
        } else {
            vec_ranked = vectors_.top_k(query_vec, candidates, chan_k);
        }
        const float min_cos = bm25_ranked.empty() ? 0.0f : 0.05f;
        std::erase_if(vec_ranked,
                      [min_cos](const auto& p) { return p.second <= min_cos; });
    }

    // Channel 3: discriminative entity adjacency (IDF-gated).
    // Rare entities (degree <= 25, e.g. "Acme Corp", "Red Rocks") seed RRF
    // directly; high-degree dialogue-participant hubs (e.g. "Caroline" with
    // 200+ cells) must NOT inject arbitrary cells sorted by cell_id into RRF —
    // they act only as a relevance tiebreak on cells already matched by
    // BM25 / dense / temporal channels.
    std::vector<std::pair<uint64_t, float>> entity_ranked;
    std::unordered_set<uint64_t> hub_entity_cells;
    std::unordered_set<uint64_t> cand_set;
    if (!all_active_fast && (!plan.entity_seeds.empty() || !plan.tags.empty())) {
        cand_set.reserve(candidates.size() * 2);
        cand_set.insert(candidates.begin(), candidates.end());
    }
    auto is_cand = [&](uint64_t cid) -> bool {
        if (all_active_fast) {
            const MemoryCell* mc = cell(cid);
            return mc && mc->status == CellStatus::Active;
        }
        return cand_set.count(cid) != 0;
    };
    if (!plan.entity_seeds.empty()) {
        constexpr size_t kHubDegreeLimit = 25;
        std::unordered_map<uint64_t, float> link_count;
        for (const auto& name : plan.entity_seeds) {
            const uint64_t eid = resolve_entity(name);
            if (eid == 0) continue;
            auto it = entity_to_cells_.find(eid);
            if (it == entity_to_cells_.end()) continue;
            const bool is_hub = it->second.size() > kHubDegreeLimit;
            for (uint64_t cid : it->second) {
                if (!is_cand(cid)) continue;
                if (is_hub) {
                    hub_entity_cells.insert(cid);
                } else {
                    link_count[cid] += 1.0f;
                }
            }
        }
        for (const auto& [cid, c] : link_count) entity_ranked.emplace_back(cid, c);
        std::sort(entity_ranked.begin(), entity_ranked.end(),
                  [](const auto& a, const auto& b) {
                      if (a.second != b.second) return a.second > b.second;
                      return a.first < b.first;  // deterministic tie-break
                  });
        if (entity_ranked.size() > chan_k) entity_ranked.resize(chan_k);
    }

    // Channel 4: state projection chain (direct hit), bi-temporally aware.
    // Only boost functional single-valued projections so multi-valued buckets
    // ("preference", "plan", "hobby") never override lexical/dense relevance.
    std::vector<std::pair<uint64_t, float>> proj_ranked;
    if (!plan.subject_hint.empty() && !plan.predicate_hint.empty() &&
        !is_multi_valued_predicate(plan.predicate_hint)) {
        const StateProjection* proj = projection(plan.subject_hint,
                                                 plan.predicate_hint);
        if (proj && proj->active_cell) {
            // Walk the chain from the active cell back to the root, keeping
            // only members the agent had observed by query time. Forgotten
            // and disputed cells are never evidence, even via projection.
            // Cycle + depth guarded (corrupt-journal safety).
            std::vector<std::pair<uint64_t, float>> chain;
            uint64_t cur = proj->active_cell;
            std::unordered_set<uint64_t> chain_seen;
            for (int depth = 0;
                 depth < kMaxChainDepth && cur && chain_seen.insert(cur).second;
                 ++depth) {
                const MemoryCell* c = cell(cur);
                if (!c) break;
                if (c->observed_at <= at &&
                    c->status != CellStatus::Forgotten &&
                    c->status != CellStatus::Disputed) {
                    chain.emplace_back(c->id, 0.0f);
                }
                if (c->parent_id == 0) break;
                cur = c->parent_id;
            }
            if (plan.time_mode == TimeMode::Current && !chain.empty()) {
                // Pick the newest observed member whose validity window covers
                // `at` (handles point-in-time queries like "Where does the
                // user work?" at an earlier date).
                uint64_t winner = 0;
                for (const auto& [cid, _] : chain) {
                    const MemoryCell* c = cell(cid);
                    if (c && c->valid_from <= at && c->valid_until > at) {
                        winner = cid;
                        break;
                    }
                    (void)_;
                }
                if (winner == 0) winner = chain.front().first;
                chain = {{winner, 0.0f}};
            }
            if (plan.time_mode == TimeMode::Historical) {
                // Include observed history versions; prioritize older versions
                // gently so "before" and "at <old_company>" both surface in
                // the top evidence pack.
                const std::string lq = lower(plan.text);
                const bool has_at_anchor =
                    lq.find(" at ") != std::string::npos ||
                    lq.find(" for ") != std::string::npos ||
                    lq.find(" with ") != std::string::npos;
                float w = 1.4f;
                for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                    float cw = w;
                    if (has_at_anchor && !plan.entity_seeds.empty()) {
                        const MemoryCell* c = cell(it->first);
                        if (c) {
                            const std::string lc = lower(c->text + " " + c->object);
                            for (const auto& ent : plan.entity_seeds) {
                                if (lc.find(lower(ent)) != std::string::npos) {
                                    cw += 0.6f;
                                    break;
                                }
                            }
                        }
                    }
                    proj_ranked.emplace_back(it->first, cw);
                    w -= 0.10f;
                    if (w < 1.0f) w = 1.0f;
                }
                std::sort(proj_ranked.begin(), proj_ranked.end(),
                          [](const auto& a, const auto& b) {
                              if (a.second != b.second) return a.second > b.second;
                              return a.first < b.first;
                          });
            } else {
                float w = (plan.time_mode == TimeMode::Current) ? 2.0f : 1.0f;
                for (auto& [cid, _] : chain) {
                    proj_ranked.emplace_back(cid, w);
                    (void)_;
                }
            }
        }
    }

    // Channel 5: soft tag match boost.
    std::vector<std::pair<uint64_t, float>> tag_ranked;
    if (!plan.tags.empty()) {
        std::unordered_map<uint64_t, float> tag_hits;
        for (const auto& pt : plan.tags) {
            auto tit = tag_to_cells_.find(lower(pt));
            if (tit == tag_to_cells_.end()) continue;
            for (uint64_t cid : tit->second) {
                if (is_cand(cid)) tag_hits[cid] += 1.0f;
            }
        }
        for (const auto& [cid, cnt] : tag_hits) tag_ranked.emplace_back(cid, cnt);
        std::sort(tag_ranked.begin(), tag_ranked.end(),
                  [](const auto& a, const auto& b) {
                      if (a.second != b.second) return a.second > b.second;
                      return a.first < b.first;
                  });
    }

    // Channel 6: Temporal-Proximity Window Index (Relative / Interval queries).
    // Surfaces cells recorded or valid near the resolved calendar target even
    // when lexical terms are paraphrased ("kitchen appliance 10 days ago" <->
    // "got a smoker today" on exact target date).
    std::vector<std::pair<uint64_t, float>> temp_ranked;
    std::unordered_map<uint64_t, float> temp_map;
    if ((plan.time_mode == TimeMode::Relative ||
         plan.time_mode == TimeMode::Interval) &&
        plan.time_start > 0 && plan.time_end != kNever &&
        plan.time_end >= plan.time_start) {
        constexpr Timestamp kDay = 86'400'000LL;
        const Timestamp tmid =
            plan.time_start + (plan.time_end - plan.time_start) / 2;
        const Timestamp half =
            std::max<Timestamp>(kDay, (plan.time_end - plan.time_start) / 2);
        const Timestamp win_lo = plan.time_start - std::min<Timestamp>(half, 7 * kDay);
        const Timestamp win_hi = plan.time_end + std::min<Timestamp>(half, 7 * kDay);
        for (const auto& c : cells_) {
            if (c.container != container_ || c.status != CellStatus::Active)
                continue;
            if (c.observed_at > at) continue;
            // Match on either event time (valid_from) or session time (observed_at).
            const bool in_vf = (c.valid_from >= win_lo && c.valid_from <= win_hi);
            const bool in_ob = (c.observed_at >= win_lo && c.observed_at <= win_hi);
            if (!in_vf && !in_ob) continue;
            const Timestamp best_t =
                (in_vf && (!in_ob || std::llabs(c.valid_from - tmid) <=
                                         std::llabs(c.observed_at - tmid)))
                    ? c.valid_from
                    : c.observed_at;
            // Flat 1.0 inside [time_start, time_end] so range queries ("in the
            // past month", "in February") treat all dates in the window equally,
            // decaying smoothly only outside the interval.
            Timestamp delta_ms = 0;
            if (best_t < plan.time_start) delta_ms = plan.time_start - best_t;
            else if (best_t > plan.time_end) delta_ms = best_t - plan.time_end;
            const double dist =
                static_cast<double>(delta_ms) / static_cast<double>(half);
            float tscore = static_cast<float>(1.0 / (1.0 + dist));
            // Prefer user / named-speaker facts over generic assistant prose.
            if (canonical_subject(c.subject) != "assistant") tscore *= 1.15f;
            temp_ranked.emplace_back(c.id, tscore);
            temp_map[c.id] = tscore;
        }
        std::sort(temp_ranked.begin(), temp_ranked.end(),
                  [](const auto& a, const auto& b) {
                      if (a.second != b.second) return a.second > b.second;
                      return a.first < b.first;
                  });
        // Cap per-session slots in Channel 6 so one session cannot crowd out
        // other matching sessions in the same time window.
        if (temp_ranked.size() > 8) {
            std::vector<std::pair<uint64_t, float>> diverse;
            diverse.reserve(std::min(temp_ranked.size(), chan_k));
            std::unordered_map<std::string, uint32_t> per_src;
            for (const auto& kv : temp_ranked) {
                const MemoryCell* mc = cell(kv.first);
                const std::string src = mc ? mc->source_ref : "";
                if (!src.empty() && ++per_src[src] > 4) continue;
                diverse.push_back(kv);
                if (diverse.size() >= chan_k) break;
            }
            temp_ranked = std::move(diverse);
        }
        (void)tmid;
    }

    std::vector<std::vector<std::pair<uint64_t, float>>> channels;
    channels.push_back(bm25_ranked);
    if (!vec_ranked.empty()) channels.push_back(vec_ranked);
    if (!entity_ranked.empty()) channels.push_back(entity_ranked);
    if (!proj_ranked.empty()) channels.push_back(proj_ranked);
    if (!tag_ranked.empty()) channels.push_back(tag_ranked);
    if (!temp_ranked.empty()) channels.push_back(temp_ranked);

    auto fused = rrf_fuse(channels);

    // Score-aware calibration maps: preserve raw BM25 and dense cosine
    // magnitude so high-precision multi-term & high-cosine matches clearly
    // outrank single-word / weak-cosine noise at 50-session haystack scale.
    std::unordered_map<uint64_t, float> bm25_map;
    bm25_map.reserve(bm25_ranked.size() * 2);
    for (const auto& [cid, s] : bm25_ranked) bm25_map[cid] = s;
    std::unordered_map<uint64_t, float> vec_map;
    vec_map.reserve(vec_ranked.size() * 2);
    for (const auto& [cid, s] : vec_ranked) vec_map[cid] = s;

    // Spreading activation across typed graph edges BEFORE final reranking so
    // multi-hop connected facts receive calibrated positive score mass rather
    // than zero-score tail appends.
    if (plan.expansion_cap > 0 && !fused.empty()) {
        std::vector<std::pair<uint64_t, float>> seeds(fused.begin(), fused.end());
        std::sort(seeds.begin(), seeds.end(),
                  [](const auto& a, const auto& b) {
                      if (a.second != b.second) return a.second > b.second;
                      return a.first < b.first;
                  });
        if (seeds.size() > 12) seeds.resize(12);
        for (uint32_t hop = 0; hop < plan.expansion_cap; ++hop) {
            std::vector<std::pair<uint64_t, float>> next_seeds;
            const float hop_decay = (hop == 0) ? 1.0f : 0.5f;
            for (const auto& [cid, sscore] : seeds) {
                auto ait = edge_adj_.find(cid);
                if (ait == edge_adj_.end()) continue;
                for (size_t eidx : ait->second) {
                    const Edge& e = edges_[eidx];
                    if (e.container != container_ || e.deleted) continue;
                    if (e.type == EdgeType::Updates &&
                        plan.time_mode == TimeMode::Current) {
                        continue;  // never spread activation back into stale facts
                    }
                    uint64_t other = (e.from_id == cid) ? e.to_id : e.from_id;
                    const MemoryCell* oc = cell(other);
                    if (!oc) continue;
                    const bool ok_time =
                        oc->active_at(at) ||
                        (plan.time_mode == TimeMode::Historical &&
                         oc->observed_at <= at && oc->status_allows_history());
                    if (!ok_time) continue;
                    float w = 0.25f;
                    if (e.type == EdgeType::Extends ||
                        e.type == EdgeType::Causal ||
                        e.type == EdgeType::Derives) {
                        w = 0.38f;
                    }
                    const float delta = sscore * w * hop_decay;
                    float& dst = fused[other];
                    if (delta > dst * 0.5f) {
                        dst += delta;
                        next_seeds.emplace_back(other, delta);
                    }
                }
            }
            if (next_seeds.empty()) break;
            seeds = std::move(next_seeds);
        }
    }

    const std::string lq_plan = lower(plan.text);
    const bool wants_pref =
        lq_plan.find("recommend") != std::string::npos ||
        lq_plan.find("suggest") != std::string::npos ||
        lq_plan.find("tips") != std::string::npos ||
        lq_plan.find("advice") != std::string::npos ||
        lq_plan.find("prefer") != std::string::npos ||
        lq_plan.find("favorite") != std::string::npos ||
        lq_plan.find("favourite") != std::string::npos ||
        lq_plan.find("ideas") != std::string::npos ||
        lq_plan.find("resources") != std::string::npos;

    // Precompute query stems for coverage + bigram proximity reranking.
    std::vector<std::string> q_stems;
    {
        const auto qbase = tokenize(plan.text);
        q_stems.reserve(qbase.size());
        for (const auto& qt : qbase) q_stems.push_back(stem_token(qt));
    }

    // Entity-Attributed Grounding: when a direct query targets a single
    // non-user named subject (e.g. "Alice"), demote cells strictly attributed
    // to a different named subject (e.g. "Bob") that do not mention "Alice".
    const bool single_named_subject =
        plan.entity_seeds.size() == 1 &&
        plan.relation_mode == RelationMode::Direct &&
        !plan.subject_hint.empty() &&
        canonical_subject(plan.subject_hint) != "user";
    const std::string target_subj_canon =
        single_named_subject ? canonical_subject(plan.subject_hint) : "";
    const std::string target_subj_lower =
        single_named_subject ? lower(plan.subject_hint) : "";

    // Deterministic score-aware rerank.
    std::vector<std::pair<uint64_t, float>> scored;
    scored.reserve(fused.size());
    for (const auto& [cid, base] : fused) {
        const MemoryCell* c = cell(cid);
        if (!c) continue;
        float score = base;
        // Calibrated dense cosine + normalized BM25 magnitude.
        auto vit = vec_map.find(cid);
        if (vit != vec_map.end() && vit->second > 0.25f) {
            score += (vit->second - 0.25f) * 0.045f;
        }
        auto bit = bm25_map.find(cid);
        if (bit != bm25_map.end() && bit->second > 0.0f) {
            score += (bit->second / (bit->second + 6.0f)) * 0.025f;
        }
        auto tit = temp_map.find(cid);
        if (tit != temp_map.end()) {
            score += tit->second * 0.028f;
        }
        if (!hub_entity_cells.empty() && hub_entity_cells.count(cid)) {
            score += 0.008f;
        }
        // Query-stem coverage + adjacent bigram proximity (top candidates only).
        if (!q_stems.empty()) {
            const auto [cov, bi] = query_coverage_and_bigrams(
                q_stems, c->text + " " + c->object);
            score += cov * 0.020f + bi * 0.012f;
        }
        // projection boost (from channel already, add explicit tiebreak)
        bool is_proj = false;
        for (const auto& [pcid, w] : proj_ranked) {
            if (pcid == cid) {
                is_proj = true;
                score += w * 0.5f;
                break;
            }
        }
        // historical preference: superseded versions ranked by recency of close
        if (plan.time_mode == TimeMode::Historical &&
            c->status_allows_history()) {
            score += 0.4f;
        }
        // current preference: the active cell of the projection wins clearly
        if (plan.time_mode == TimeMode::Current && is_proj) {
            score += 0.8f;
        }
        if (wants_pref) {
            if (c->kind == CellKind::Preference ||
                c->kind == CellKind::Experience) {
                score += 0.018f;
            }
            if (canonical_subject(c->subject) == "user") {
                score += 0.012f;
            }
        }
        // salience + heat as gentle tiebreakers, never truth
        score += c->salience * 0.015f + std::log1p(c->access_heat) * 0.01f;
        if (single_named_subject && !c->subject.empty()) {
            const std::string cs = canonical_subject(c->subject);
            if (cs != "user" && cs != target_subj_canon &&
                lower(c->text).find(target_subj_lower) == std::string::npos) {
                score *= 0.20f;
            }
        }
        scored.emplace_back(cid, score);
    }
    std::sort(scored.begin(), scored.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;  // deterministic, id tie-break
              });

    for (const auto& [cid, score] : scored) {
        const MemoryCell* c = cell(cid);
        if (!c) continue;
        // Forgotten/disputed cells are never evidence, even via projection.
        if (c->status == CellStatus::Forgotten ||
            c->status == CellStatus::Disputed)
            continue;
        // Current mode must never surface a stale version — unless that cell
        // is the projection's truth-at-`at` (the newest member the agent had
        // observed by query time, which may still be a superseded cell when a
        // late-arriving event has not yet been observed).
        bool proj_hit = false;
        for (const auto& [pcid, w] : proj_ranked) {
            if (pcid == cid) {
                proj_hit = true;
                break;
            }
        }
        if (plan.time_mode == TimeMode::Current && !c->active_at(at) &&
            !proj_hit)
            continue;
        SearchResult r;
        r.cell_id = c->id;
        r.text = c->text;
        r.subject = c->subject;
        r.predicate = c->predicate;
        r.object = c->object;
        r.score = score;
        r.kind = c->kind;
        r.status = c->status;
        r.confidence = c->confidence;
        r.salience = c->salience;
        r.access_heat = c->access_heat;
        r.observed_at = c->observed_at;
        r.valid_from = c->valid_from;
        r.valid_until = c->valid_until;
        r.root_id = c->root_id;
        r.parent_id = c->parent_id;
        r.source_ref = c->source_ref;
        r.tags = c->tags;
        r.projection_hit = proj_hit;
        results.push_back(std::move(r));
        if (results.size() >= plan.candidate_cap) break;
    }

    add_expanded(results, plan, at, results);
    if (results.size() > plan.candidate_cap) results.resize(plan.candidate_cap);
    return results;
}

std::vector<SpanResult> Store::search_spans(const QueryPlan& plan,
                                            std::span<const float> query_vec,
                                            size_t top_k) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::vector<SpanResult> out;
    if (top_k == 0 || spans_.empty() || plan.candidate_cap == 0) return out;

    const Timestamp at =
        (plan.query_at != kNever && plan.query_at > 0)
            ? plan.query_at
            : (plan.time_end != kNever ? plan.time_end : now_ms());

    // SleepGate anti-interference guard: when answering a Current functional
    // projection query whose state has evolved (version_count > 1), suppress
    // raw spans recorded strictly before the winning projection cell became
    // valid so old superseded turns never contradict current truth. Never fire
    // on multi-valued buckets ("preference", "plan", "hobby", "fact").
    Timestamp min_observed = 0;
    if (plan.time_mode == TimeMode::Current &&
        !plan.subject_hint.empty() && !plan.predicate_hint.empty() &&
        !is_multi_valued_predicate(plan.predicate_hint)) {
        const StateProjection* proj = projection(plan.subject_hint,
                                                 plan.predicate_hint);
        if (proj && proj->version_count > 1 && proj->active_cell) {
            uint64_t cur = proj->active_cell;
            std::unordered_set<uint64_t> seen;
            for (int d = 0; d < kMaxChainDepth && cur && seen.insert(cur).second;
                 ++d) {
                const MemoryCell* c = cell(cur);
                if (!c) break;
                if (c->observed_at <= at && c->valid_from <= at &&
                    c->valid_until > at) {
                    min_observed = c->observed_at;
                    break;
                }
                cur = c->parent_id;
            }
        }
    }

    const bool filter_named_subj =
        !plan.subject_hint.empty() &&
        canonical_subject(plan.subject_hint) != "user";
    const std::string lsubj = filter_named_subj ? lower(plan.subject_hint) : "";
    const bool all_spans_fast =
        min_observed == 0 && !filter_named_subj && at >= max_span_observed_;

    std::vector<uint64_t> cands;
    if (!all_spans_fast) {
        cands.reserve(spans_.size());
        for (const auto& sp : spans_) {
            if (sp.container != container_ || sp.forgotten) continue;
            if (sp.observed_at > at) continue;
            if (min_observed > 0 && sp.observed_at + 1000 < min_observed)
                continue;
            if (filter_named_subj &&
                lower(sp.role).find(lsubj) == std::string::npos &&
                lower(sp.text).find(lsubj) == std::string::npos) {
                continue;
            }
            cands.push_back(sp.id);
        }
        if (cands.empty()) return out;
    }

    const size_t span_chan_k = std::max<size_t>(top_k * 5, 24);
    auto bm25_hits = span_bm25_.score(
        tokenize_bm25(plan.text),
        all_spans_fast ? std::span<const uint64_t>{} : std::span<const uint64_t>{cands},
        span_chan_k);
    std::erase_if(bm25_hits, [](const auto& p) { return p.second <= 0.0f; });

    std::vector<std::pair<uint64_t, float>> vec_hits;
    if (!query_vec.empty() && span_vectors_.dim() == query_vec.size()) {
        vec_hits = span_vectors_.top_k(
            query_vec,
            all_spans_fast ? std::span<const uint64_t>{} : std::span<const uint64_t>{cands},
            span_chan_k);
        const float min_cos = bm25_hits.empty() ? 0.25f : 0.22f;
        std::erase_if(vec_hits,
                      [min_cos](const auto& p) { return p.second <= min_cos; });
    }

    std::vector<std::pair<uint64_t, float>> temp_span_hits;
    std::unordered_map<uint64_t, float> temp_span_map;
    if ((plan.time_mode == TimeMode::Relative ||
         plan.time_mode == TimeMode::Interval) &&
        plan.time_start > 0 && plan.time_end != kNever &&
        plan.time_end >= plan.time_start) {
        constexpr Timestamp kDay = 86'400'000LL;
        const Timestamp tmid =
            plan.time_start + (plan.time_end - plan.time_start) / 2;
        const Timestamp half =
            std::max<Timestamp>(kDay, (plan.time_end - plan.time_start) / 2);
        const Timestamp win_lo = plan.time_start - std::min<Timestamp>(half, 5 * kDay);
        const Timestamp win_hi = plan.time_end + std::min<Timestamp>(half, 5 * kDay);
        for (const auto& sp : spans_) {
            if (sp.container != container_ || sp.forgotten) continue;
            if (sp.observed_at > at) continue;
            if (sp.observed_at < win_lo || sp.observed_at > win_hi) continue;
            if (filter_named_subj &&
                lower(sp.role).find(lsubj) == std::string::npos &&
                lower(sp.text).find(lsubj) == std::string::npos) {
                continue;
            }
            Timestamp delta_ms = 0;
            if (sp.observed_at < plan.time_start)
                delta_ms = plan.time_start - sp.observed_at;
            else if (sp.observed_at > plan.time_end)
                delta_ms = sp.observed_at - plan.time_end;
            const double dist =
                static_cast<double>(delta_ms) / static_cast<double>(half);
            float tscore = static_cast<float>(1.0 / (1.0 + dist));
            if (lower(sp.role) != "assistant" && lower(sp.role) != "system") {
                tscore *= 1.25f;
            }
            temp_span_hits.emplace_back(sp.id, tscore);
            temp_span_map[sp.id] = tscore;
        }
        (void)tmid;
        std::sort(temp_span_hits.begin(), temp_span_hits.end(),
                  [](const auto& a, const auto& b) {
                      if (a.second != b.second) return a.second > b.second;
                      return a.first < b.first;
                  });
        if (temp_span_hits.size() > span_chan_k) {
            temp_span_hits.resize(span_chan_k);
        }
    }

    std::vector<std::vector<std::pair<uint64_t, float>>> channels;
    if (!bm25_hits.empty()) channels.push_back(bm25_hits);
    if (!vec_hits.empty()) channels.push_back(vec_hits);
    if (!temp_span_hits.empty()) channels.push_back(temp_span_hits);
    if (channels.empty()) return out;

    auto fused = rrf_fuse(channels);

    // Score-aware calibration + query-stem coverage + user-turn prior for
    // preference/personal queries (prevents verbose assistant essays from
    // drowning out concise user statements on 50-session haystacks).
    std::unordered_map<uint64_t, float> bm25_map;
    for (const auto& [sid, sc] : bm25_hits) bm25_map[sid] = sc;
    std::unordered_map<uint64_t, float> vec_map;
    for (const auto& [sid, sc] : vec_hits) vec_map[sid] = sc;
    std::vector<std::string> q_stems;
    std::vector<std::string> non_subj_q_stems;
    std::string subj_stem;
    if (!plan.subject_hint.empty() &&
        canonical_subject(plan.subject_hint) != "user") {
        subj_stem = stem_token(lower(plan.subject_hint));
    }
    {
        const auto qbase = tokenize(plan.text);
        q_stems.reserve(qbase.size());
        for (const auto& qt : qbase) {
            std::string st = stem_token(qt);
            if (!subj_stem.empty() && st != subj_stem) {
                non_subj_q_stems.push_back(st);
            }
            q_stems.push_back(std::move(st));
        }
    }
    const std::string lq = lower(plan.text);
    const bool assistant_directed =
        lq.find("you mentioned") != std::string::npos ||
        lq.find("you said") != std::string::npos ||
        lq.find("did you say") != std::string::npos ||
        lq.find("you suggested") != std::string::npos ||
        lq.find("you recommended") != std::string::npos ||
        lq.find("you gave") != std::string::npos ||
        lq.find("you provided") != std::string::npos ||
        lq.find("you listed") != std::string::npos ||
        lq.find("your suggestion") != std::string::npos ||
        lq.find("your list") != std::string::npos ||
        lq.find("we discussed") != std::string::npos;
    const bool user_directed =
        !assistant_directed &&
        (canonical_subject(plan.subject_hint) == "user" ||
         lq.find("recommend") != std::string::npos ||
         lq.find("suggest") != std::string::npos ||
         lq.find("tips") != std::string::npos ||
         lq.find("advice") != std::string::npos ||
         lq.find("prefer") != std::string::npos ||
         lq.find("my ") != std::string::npos ||
         lq.find(" i ") != std::string::npos);

    const bool has_both_channels = !bm25_hits.empty() && !vec_hits.empty();
    for (auto& [sid, sc] : fused) {
        auto vit = vec_map.find(sid);
        if (vit != vec_map.end() && vit->second > 0.25f) {
            sc += (vit->second - 0.25f) * 0.045f;
        } else if (has_both_channels && !span_vectors_.has(sid)) {
            // Un-embedded verbatim assistant spans participate only in BM25;
            // normalize their RRF base so they aren't penalized 2x against
            // dual-channel spans on assistant-detail queries.
            sc *= 1.65f;
        }
        auto bit = bm25_map.find(sid);
        if (bit != bm25_map.end() && bit->second > 0.0f) {
            sc += (bit->second / (bit->second + 6.0f)) * 0.022f;
        }
        auto tsit = temp_span_map.find(sid);
        if (tsit != temp_span_map.end()) {
            sc += tsit->second * 0.025f;
        }
        auto sit = span_id_to_index_.find(sid);
        if (sit != span_id_to_index_.end() && sit->second < spans_.size()) {
            const auto& sp = spans_[sit->second];
            if (!q_stems.empty()) {
                const auto [cov, bi] =
                    query_coverage_and_bigrams(q_stems, sp.text);
                sc += cov * 0.018f + bi * 0.010f;
            }
            const std::string lr = lower(sp.role);
            if (assistant_directed && lr == "assistant") {
                sc += 0.016f;
            } else if (user_directed && lr != "assistant" && lr != "system") {
                sc += 0.012f;
            }
            // Informational-density guard: tiny phatic dialogue spans (e.g.
            // "Melanie: Hey, Caroline!" or "Caroline: Cool! What did it look
            // like?") get artificially inflated BM25 & dense cosine scores
            // when a query mentions the speaker name. Dampen spans with <= 4
            // non-speaker content tokens, no digits, and zero non-speaker
            // query stem matches so real facts surface cleanly.
            if (!subj_stem.empty() && !non_subj_q_stems.empty() &&
                sp.text.size() < 90) {
                bool has_digit = false;
                for (unsigned char ch : sp.text) {
                    if (ch >= '0' && ch <= '9') {
                        has_digit = true;
                        break;
                    }
                }
                if (!has_digit) {
                    const std::string role_stem = stem_token(lr);
                    const auto body_toks = tokenize(sp.text);
                    size_t info_toks = 0;
                    bool topic_hit = false;
                    for (const auto& bt : body_toks) {
                        const std::string bst = stem_token(bt);
                        if (bst == subj_stem || bst == role_stem) continue;
                        ++info_toks;
                        if (!topic_hit) {
                            for (const auto& qs : non_subj_q_stems) {
                                if (bst == qs) {
                                    topic_hit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!topic_hit && info_toks <= 4) {
                        sc *= 0.25f;
                    }
                }
            }
        }
    }

    std::vector<std::pair<uint64_t, float>> ranked(fused.begin(), fused.end());
    std::sort(ranked.begin(), ranked.end(),
              [](const auto& a, const auto& b) {
                  if (a.second != b.second) return a.second > b.second;
                  return a.first < b.first;
              });
    if (ranked.size() > top_k * 3) ranked.resize(top_k * 3);

    // MMR + session diversity over candidate spans.
    std::vector<std::unordered_set<std::string>> cand_toks;
    std::vector<const EpisodeSpan*> cand_ptrs;
    cand_toks.reserve(ranked.size());
    cand_ptrs.reserve(ranked.size());
    for (const auto& [sid, _] : ranked) {
        auto it = span_id_to_index_.find(sid);
        if (it == span_id_to_index_.end()) {
            cand_ptrs.push_back(nullptr);
            cand_toks.emplace_back();
            continue;
        }
        const EpisodeSpan* sp = &spans_[it->second];
        cand_ptrs.push_back(sp);
        auto t = tokenize(sp->text);
        cand_toks.emplace_back(t.begin(), t.end());
    }

    std::vector<bool> used(ranked.size(), false);
    std::vector<std::unordered_set<std::string>> sel_toks;
    std::unordered_set<uint64_t> sel_episodes;

    while (out.size() < top_k) {
        int best_i = -1;
        float best_mmr = -1e9f;
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (used[i] || !cand_ptrs[i]) continue;
            float max_sim = 0.0f;
            for (const auto& st : sel_toks) {
                max_sim = std::max(max_sim, token_jaccard(cand_toks[i], st));
            }
            if (max_sim >= 0.85f) {
                used[i] = true;  // near-duplicate chunk
                continue;
            }
            const float session_bonus =
                sel_episodes.count(cand_ptrs[i]->episode_id) ? 0.0f : 0.004f;
            const float mmr = (out.empty())
                                  ? ranked[i].second
                                  : (ranked[i].second - 0.012f * max_sim +
                                     session_bonus);
            if (mmr > best_mmr) {
                best_mmr = mmr;
                best_i = static_cast<int>(i);
            }
        }
        if (best_i < 0) break;
        used[best_i] = true;
        out.push_back(span_to_result(*cand_ptrs[best_i], ranked[best_i].second));
        sel_toks.push_back(cand_toks[best_i]);
        sel_episodes.insert(cand_ptrs[best_i]->episode_id);
    }
    return out;
}

EvidencePack Store::pack(const std::vector<SearchResult>& ranked,
                         const QueryPlan& plan) const {
    EvidencePack out;
    out.budget = plan.token_budget;
    if (ranked.empty()) return out;

    const bool need_current = plan.time_mode == TimeMode::Current;
    const bool need_historical = plan.time_mode == TimeMode::Historical;
    const bool need_relation = plan.relation_mode != RelationMode::Direct;
    const bool need_interval = plan.time_mode == TimeMode::Interval ||
                               plan.time_mode == TimeMode::Relative;

    // Pre-tokenize ranked cells for MMR diversity + cross-session spread.
    std::vector<std::unordered_set<std::string>> r_toks;
    r_toks.reserve(ranked.size());
    for (const auto& r : ranked) {
        auto t = tokenize(r.text + " " + r.object);
        r_toks.emplace_back(t.begin(), t.end());
    }

    std::vector<bool> picked(ranked.size(), false);
    std::vector<size_t> selected_indices;
    std::unordered_set<std::string> seen_sources;
    size_t budget_left = plan.token_budget;

    while (out.items.size() < plan.candidate_cap) {
        int best_idx = -1;
        float best_val = -1e9f;
        for (size_t i = 0; i < ranked.size(); ++i) {
            if (picked[i]) continue;
            const auto& r = ranked[i];
            const size_t tok = r.text.size() / 4 + 1 + 8;
            if (tok > budget_left && !out.items.empty()) {
                // Skip oversized item; a smaller high-value cell later in the
                // ranking may still fit under the remaining token budget.
                continue;
            }
            if (out.items.empty()) {
                // Rank #1 always enters first (preserves projection winners).
                best_idx = static_cast<int>(i);
                break;
            }
            float max_sim = 0.0f;
            for (size_t si : selected_indices) {
                max_sim = std::max(max_sim, token_jaccard(r_toks[i], r_toks[si]));
            }
            if (max_sim >= 0.90f && !r.projection_hit) {
                picked[i] = true;
                continue;
            }
            const float src_bonus_w =
                (plan.token_budget >= 1024) ? 0.015f : 0.008f;
            const float new_src_bonus =
                (!r.source_ref.empty() && !seen_sources.count(r.source_ref))
                    ? src_bonus_w
                    : 0.0f;
            const float val = r.score - 0.025f * max_sim + new_src_bonus;
            if (val > best_val) {
                best_val = val;
                best_idx = static_cast<int>(i);
            }
        }
        if (best_idx < 0) break;
        picked[best_idx] = true;
        const auto& r = ranked[best_idx];
        const size_t tok = r.text.size() / 4 + 1 + 8;
        if (budget_left < tok) {
            if (out.items.empty()) {
                EvidenceItem item;
                item.cell = r;
                item.covers_current = r.projection_hit && need_current;
                item.covers_historical =
                    (r.status == CellStatus::Superseded ||
                     r.status == CellStatus::Expired) &&
                    need_historical;
                item.covers_relation = need_relation;
                out.items.push_back(std::move(item));
                out.tokens += tok;
            }
            break;
        }
        EvidenceItem item;
        item.cell = r;
        item.covers_current = r.projection_hit && need_current;
        item.covers_historical =
            (r.status == CellStatus::Superseded ||
             r.status == CellStatus::Expired) &&
            need_historical;
        item.covers_relation = need_relation && out.items.size() < 2;
        out.items.push_back(std::move(item));
        selected_indices.push_back(static_cast<size_t>(best_idx));
        if (!r.source_ref.empty()) seen_sources.insert(r.source_ref);
        budget_left -= tok;
        out.tokens += tok;
        if (budget_left == 0) break;
    }

    bool covered = false;
    if (!out.items.empty()) {
        if (need_current) {
            covered = std::any_of(out.items.begin(), out.items.end(),
                                  [](const auto& i) {
                                      return i.covers_current ||
                                             i.cell.projection_hit;
                                  });
        } else if (need_historical) {
            covered = std::any_of(out.items.begin(), out.items.end(),
                                  [](const auto& i) {
                                      return i.covers_historical;
                                  });
        } else if (need_interval) {
            covered = out.items.front().cell.projection_hit ||
                      out.items.front().cell.score >= 0.015f;
        } else if (need_relation) {
            covered = out.items.size() >= 2;
        } else {
            // Score/overlap-calibrated sufficiency: avoid claiming sufficient
            // evidence for purely incidental single-word noise on multi-word
            // questions.
            const auto& best = out.items.front().cell;
            if (best.projection_hit || best.score >= 0.055f) {
                covered = true;
            } else {
                const auto qtoks = tokenize_bm25(plan.text);
                const auto qbase = tokenize(plan.text);
                if (qbase.empty()) {
                    covered = best.score >= 0.015f;
                } else {
                    const auto btoks = tokenize_bm25(
                        best.text + " " + best.subject + " " +
                        best.predicate + " " + best.object);
                    std::unordered_set<std::string> item_toks(
                        btoks.begin(), btoks.end());
                    size_t overlap = 0;
                    for (const auto& qb : qbase) {
                        std::string st = stem_token(qb);
                        std::string marked = "\x01" + st;
                        if (item_toks.count(qb) ||
                            (st.size() >= 3 && item_toks.count(marked))) {
                            ++overlap;
                        }
                    }
                    (void)qtoks;
                    const size_t need = (qbase.size() >= 3) ? 2 : 1;
                    covered = overlap >= need && best.score >= 0.015f;
                }
            }
        }
    }
    out.sufficient = covered;
    return out;
}

ProfileResult Store::profile(Timestamp at_time, uint32_t top_k) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    const Timestamp at = at_time ? at_time : now_ms();
    ProfileResult out;
    for (const auto& c : cells_) {
        if (c.container != container_ || !c.active_at(at)) continue;
        SearchResult r;
        r.cell_id = c.id;
        r.text = c.text;
        r.subject = c.subject;
        r.predicate = c.predicate;
        r.object = c.object;
        r.kind = c.kind;
        r.status = c.status;
        r.confidence = c.confidence;
        r.salience = c.salience;
        r.access_heat = c.access_heat;
        r.observed_at = c.observed_at;
        r.valid_from = c.valid_from;
        r.valid_until = c.valid_until;
        r.root_id = c.root_id;
        r.parent_id = c.parent_id;
        r.source_ref = c.source_ref;
        r.tags = c.tags;
        if (c.kind == CellKind::World || c.kind == CellKind::Preference) {
            r.score = c.confidence + c.salience;
            out.static_facts.push_back(std::move(r));
        } else {
            // float(observed_at) collapses ordering: 1.7e12 ms >> 2^24, so
            // every recent cell rounds to the same float. Score assigned
            // after the int64-exact observed_at sort below.
            r.score = 0.0f;
            out.dynamic_facts.push_back(std::move(r));
        }
    }
    const auto desc_static = [](const SearchResult& a, const SearchResult& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.cell_id < b.cell_id;
    };
    std::sort(out.static_facts.begin(), out.static_facts.end(), desc_static);
    if (out.static_facts.size() > top_k) out.static_facts.resize(top_k);
    if (out.dynamic_facts.size() > top_k) {
        std::nth_element(
            out.dynamic_facts.begin(),
            out.dynamic_facts.begin() + top_k, out.dynamic_facts.end(),
            [](const SearchResult& a, const SearchResult& b) {
                if (a.observed_at != b.observed_at)
                    return a.observed_at > b.observed_at;
                return a.cell_id < b.cell_id;
            });
        out.dynamic_facts.resize(top_k);
    }
    std::sort(out.dynamic_facts.begin(), out.dynamic_facts.end(),
              [](const SearchResult& a, const SearchResult& b) {
                  if (a.observed_at != b.observed_at)
                      return a.observed_at > b.observed_at;
                  return a.cell_id < b.cell_id;
              });
    // Dynamic scores: rank-based, newest = highest (deterministic).
    for (size_t i = 0; i < out.dynamic_facts.size(); ++i) {
        out.dynamic_facts[i].score =
            static_cast<float>(out.dynamic_facts.size() - i);
    }
    return out;
}

// --- persistence & introspection -------------------------------------------

size_t Store::vector_memory_bytes() const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return vectors_.memory_bytes() + span_vectors_.memory_bytes();
}

size_t Store::memory_bytes() const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    size_t total = vectors_.memory_bytes() + span_vectors_.memory_bytes();
    total += cells_.size() * sizeof(MemoryCell);
    for (const auto& c : cells_) {
        total += c.text.size() + c.subject.size() + c.predicate.size() +
                 c.object.size() + c.source_ref.size();
    }
    total += spans_.size() * sizeof(EpisodeSpan);
    for (const auto& sp : spans_) total += sp.role.size() + sp.text.size();
    total += episodes_.size() * sizeof(Episode);
    for (const auto& ep : episodes_) total += ep.role.size() + ep.content.size();
    total += edges_.size() * sizeof(Edge);
    total += projections_.size() * sizeof(StateProjection);
    total += entities_.size() * sizeof(Entity);
    return total;
}

std::string Store::simd_backend() const {
    return VectorIndex::simd_backend();
}

void Store::mark_persisted_clean() const {
    persisted_episodes_ = episodes_.size();
    persisted_cells_ = cells_.size();
    persisted_projs_ = projections_.size();
    persisted_edges_ = edges_.size();
    persisted_entities_ = entities_.size();
    persisted_spans_ = spans_.size();
    persisted_cell_vecs_ = vectors_.ids().size();
    persisted_span_vecs_ = span_vectors_.ids().size();
    dirty_full_rewrite_ = false;
}

void Store::save(const std::string& path) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    // Atomic durable write: write to unique tmp + OS fsync/_commit + atomic
    // replace (MoveFileExA on Windows, rename on POSIX).
    const std::string tmp = unique_tmp_path(path);
    std::FILE* out = std::fopen(tmp.c_str(), "wb");
    if (!out)
        throw std::runtime_error("cannot open journal for write: " + path);

    bool ok = true;
    const auto emit = [&](u8 rec_type, const std::string& payload) {
        if (!ok) return;
        std::string header;
        put_u32(header, kJournalMagic);
        put_u32(header, static_cast<u32>(payload.size()));
        // CRC covers rec_type + payload: a flipped type byte with an intact
        // payload must fail validation, not deserialize as the wrong record.
        std::string crc_buf;
        crc_buf.push_back(static_cast<char>(rec_type));
        crc_buf.append(payload);
        const u32 crc = Crc32::of(crc_buf.data(), crc_buf.size());
        put_u32(header, crc);
        header.push_back(static_cast<char>(rec_type));
        if (std::fwrite(header.data(), 1, header.size(), out) != header.size() ||
            (!payload.empty() &&
             std::fwrite(payload.data(), 1, payload.size(), out) !=
                 payload.size())) {
            ok = false;
        }
    };

    for (const auto& e : episodes_) emit(kRecEpisode, serialize_episode(e));
    for (const auto& c : cells_) emit(kRecCell, serialize_cell(c));
    for (const auto& p : projections_)
        emit(kRecProjection, serialize_projection(p));
    for (const auto& e : edges_) emit(kRecEdge, serialize_edge(e));
    for (const auto& en : entities_) emit(kRecEntity, serialize_entity(en));
    for (uint64_t cid : vectors_.ids()) {
        auto [sc, qvec] = vectors_.quantized_of(cid);
        if (!qvec.empty()) {
            emit(kRecEmbeddingSQ8, serialize_embedding_sq8(cid, sc, qvec));
        }
    }
    for (const auto& sp : spans_) emit(kRecSpan, serialize_span(sp));
    for (uint64_t sid : span_vectors_.ids()) {
        auto [sc, qvec] = span_vectors_.quantized_of(sid);
        if (!qvec.empty()) {
            emit(kRecSpanEmbeddingSQ8, serialize_embedding_sq8(sid, sc, qvec));
        }
    }

    if (ok && std::fflush(out) != 0) ok = false;
    if (ok) {
#ifdef _WIN32
        if (_commit(_fileno(out)) != 0) ok = false;
#else
        if (::fsync(::fileno(out)) != 0) ok = false;
#endif
    }
    if (std::fclose(out) != 0) ok = false;
    if (!ok) {
        std::remove(tmp.c_str());
        throw std::runtime_error("failed writing journal: " + path);
    }

#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::remove(tmp.c_str());
        throw std::runtime_error("failed committing journal: " + path);
    }
#else
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        throw std::runtime_error("failed committing journal: " + path);
    }
    sync_parent_dir(path);
#endif
    persisted_path_ = path;
    incremental_appends_ = 0;
    mark_persisted_clean();
}

void Store::save_incremental(const std::string& path) const {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    constexpr uint32_t kMaxIncrementalAppends = 64;
    const bool path_changed = (persisted_path_ != path);
    const bool shrunk =
        episodes_.size() < persisted_episodes_ ||
        cells_.size() < persisted_cells_ ||
        projections_.size() < persisted_projs_ ||
        edges_.size() < persisted_edges_ ||
        entities_.size() < persisted_entities_ ||
        spans_.size() < persisted_spans_ ||
        vectors_.ids().size() < persisted_cell_vecs_ ||
        span_vectors_.ids().size() < persisted_span_vecs_;
    if (dirty_full_rewrite_ || path_changed || shrunk ||
        incremental_appends_ >= kMaxIncrementalAppends) {
        save(path);
        return;
    }

    // Nothing new to flush? Verify journal still exists, else full save.
    const bool has_delta =
        episodes_.size() > persisted_episodes_ ||
        cells_.size() > persisted_cells_ ||
        projections_.size() > persisted_projs_ ||
        edges_.size() > persisted_edges_ ||
        entities_.size() > persisted_entities_ ||
        spans_.size() > persisted_spans_ ||
        vectors_.ids().size() > persisted_cell_vecs_ ||
        span_vectors_.ids().size() > persisted_span_vecs_;
    if (!has_delta) {
        std::FILE* chk = std::fopen(path.c_str(), "rb");
        if (!chk) {
            save(path);
            return;
        }
        std::fclose(chk);
        return;
    }

    std::FILE* chk = std::fopen(path.c_str(), "rb");
    if (!chk) {
        save(path);
        return;
    }
    std::fclose(chk);

    std::FILE* out = std::fopen(path.c_str(), "ab");
    if (!out) {
        save(path);
        return;
    }

    bool ok = true;
    const auto emit = [&](u8 rec_type, const std::string& payload) {
        if (!ok) return;
        std::string header;
        put_u32(header, kJournalMagic);
        put_u32(header, static_cast<u32>(payload.size()));
        std::string crc_buf;
        crc_buf.push_back(static_cast<char>(rec_type));
        crc_buf.append(payload);
        const u32 crc = Crc32::of(crc_buf.data(), crc_buf.size());
        put_u32(header, crc);
        header.push_back(static_cast<char>(rec_type));
        if (std::fwrite(header.data(), 1, header.size(), out) != header.size() ||
            (!payload.empty() &&
             std::fwrite(payload.data(), 1, payload.size(), out) !=
                 payload.size())) {
            ok = false;
        }
    };

    for (size_t i = persisted_episodes_; i < episodes_.size(); ++i)
        emit(kRecEpisode, serialize_episode(episodes_[i]));
    for (size_t i = persisted_cells_; i < cells_.size(); ++i)
        emit(kRecCell, serialize_cell(cells_[i]));
    for (size_t i = persisted_projs_; i < projections_.size(); ++i)
        emit(kRecProjection, serialize_projection(projections_[i]));
    for (size_t i = persisted_edges_; i < edges_.size(); ++i)
        emit(kRecEdge, serialize_edge(edges_[i]));
    for (size_t i = persisted_entities_; i < entities_.size(); ++i)
        emit(kRecEntity, serialize_entity(entities_[i]));
    const auto& cids = vectors_.ids();
    for (size_t i = persisted_cell_vecs_; i < cids.size(); ++i) {
        auto [sc, qvec] = vectors_.quantized_of(cids[i]);
        if (!qvec.empty()) {
            emit(kRecEmbeddingSQ8, serialize_embedding_sq8(cids[i], sc, qvec));
        }
    }
    for (size_t i = persisted_spans_; i < spans_.size(); ++i)
        emit(kRecSpan, serialize_span(spans_[i]));
    const auto& sids = span_vectors_.ids();
    for (size_t i = persisted_span_vecs_; i < sids.size(); ++i) {
        auto [sc, qvec] = span_vectors_.quantized_of(sids[i]);
        if (!qvec.empty()) {
            emit(kRecSpanEmbeddingSQ8,
                 serialize_embedding_sq8(sids[i], sc, qvec));
        }
    }

    if (ok && std::fflush(out) != 0) ok = false;
    if (ok) {
#ifdef _WIN32
        if (_commit(_fileno(out)) != 0) ok = false;
#else
        if (::fsync(::fileno(out)) != 0) ok = false;
#endif
    }
    if (std::fclose(out) != 0) ok = false;
    if (!ok) {
        // Fallback to full atomic rewrite if append failed.
        save(path);
        return;
    }
    ++incremental_appends_;
    mark_persisted_clean();
}

void Store::load(const std::string& path) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open journal for read: " + path);
    const std::streamsize size = in.tellg();
    if (size < 0) throw std::runtime_error("cannot stat journal: " + path);
    // 256MB cap: a journal larger than this is either corrupt (garbage len)
    // or far beyond single-user scale; refuse before the huge allocation.
    constexpr std::streamsize kMaxJournal = 256LL * 1024 * 1024;
    if (size > kMaxJournal)
        throw std::runtime_error("journal too large, refusing load: " + path);
    in.seekg(0, std::ios::beg);
    std::vector<u8> buf(static_cast<size_t>(size));
    if (size > 0) {
        in.read(reinterpret_cast<char*>(buf.data()), size);
        if (!in) throw std::runtime_error("failed reading journal: " + path);
    }

    // Parse into temporaries first: a corrupt record must not destroy the
    // live store (old code cleared state, then threw, losing good memory).
    std::vector<MemoryCell> t_cells;
    std::vector<Edge> t_edges;
    std::vector<Entity> t_entities;
    std::vector<Episode> t_episodes;
    std::vector<EpisodeSpan> t_spans;
    std::vector<StateProjection> t_projs;
    std::vector<std::pair<uint64_t, std::vector<float>>> t_embeds;
    std::vector<std::pair<uint64_t, std::vector<float>>> t_span_embeds;
    struct Sq8Rec {
        uint64_t id = 0;
        float scale = 0.0f;
        std::vector<int8_t> qvec;
    };
    std::vector<Sq8Rec> t_embeds_sq8;
    std::vector<Sq8Rec> t_span_embeds_sq8;
    uint64_t t_id_counter = 1;

    size_t pos = 0;
    while (pos + 13 <= buf.size()) {
        const u8* rec = buf.data() + pos;
        u32 magic, len, crc;
        u8 rec_type;
        std::memcpy(&magic, rec, 4);
        std::memcpy(&len, rec + 4, 4);
        std::memcpy(&crc, rec + 8, 4);
        rec_type = rec[12];
        // 16MB per-record cap before trusting len (corrupt length field).
        constexpr u32 kMaxRecord = 16u * 1024 * 1024;
        if (magic != kJournalMagic || len > kMaxRecord ||
            pos + 13 + static_cast<size_t>(len) > buf.size()) {
            throw std::runtime_error("corrupt journal record");
        }
        const u8* payload = rec + 13;
        std::string crc_buf;
        crc_buf.push_back(static_cast<char>(rec_type));
        crc_buf.append(reinterpret_cast<const char*>(payload), len);
        const bool crc_new =
            Crc32::of(crc_buf.data(), crc_buf.size()) == crc;
        // Backward compat: journals written before the CRC-type fix cover
        // payload only. Accept them (migrate on next save); new writes use
        // the type-covered CRC above.
        const bool crc_old =
            !crc_new && Crc32::of(payload, len) == crc;
        if (!crc_new && !crc_old) {
            throw std::runtime_error("journal checksum mismatch");
        }
        if (rec_type == kRecEpisode) {
            Episode e;
            if (!deserialize_episode(payload, len, e))
                throw std::runtime_error("bad episode record");
            if (e.id >= t_id_counter) t_id_counter = e.id + 1;
            t_episodes.push_back(std::move(e));
        } else if (rec_type == kRecCell) {
            MemoryCell c;
            if (!deserialize_cell(payload, len, c))
                throw std::runtime_error("bad cell record");
            // Enum range validation: crafted journals must not inject
            // kind=255 (UB shift) or unknown statuses into the store.
            if (!is_valid_kind(static_cast<uint8_t>(c.kind)) ||
                !is_valid_status(static_cast<uint8_t>(c.status)))
                throw std::runtime_error("bad cell record: invalid enum");
            if (c.id >= t_id_counter) t_id_counter = c.id + 1;
            t_cells.push_back(std::move(c));
        } else if (rec_type == kRecProjection) {
            StateProjection p;
            if (!deserialize_projection(payload, len, p))
                throw std::runtime_error("bad projection record");
            t_projs.push_back(std::move(p));
        } else if (rec_type == kRecEdge) {
            Edge e;
            if (!deserialize_edge(payload, len, e))
                throw std::runtime_error("bad edge record");
            if (!is_valid_edge(static_cast<uint8_t>(e.type)))
                throw std::runtime_error("bad edge record: invalid type");
            if (e.id >= t_id_counter) t_id_counter = e.id + 1;
            t_edges.push_back(std::move(e));
        } else if (rec_type == kRecEntity) {
            Entity en;
            if (!deserialize_entity(payload, len, en))
                throw std::runtime_error("bad entity record");
            if (en.id >= t_id_counter) t_id_counter = en.id + 1;
            t_entities.push_back(std::move(en));
        } else if (rec_type == kRecEmbedding) {
            u64 cell_id;
            std::vector<float> vec;
            if (!deserialize_embedding(payload, len, cell_id, vec))
                throw std::runtime_error("bad embedding record");
            t_embeds.emplace_back(cell_id, std::move(vec));
        } else if (rec_type == kRecSpan) {
            EpisodeSpan sp;
            if (!deserialize_span(payload, len, sp))
                throw std::runtime_error("bad span record");
            if (sp.id >= t_id_counter) t_id_counter = sp.id + 1;
            t_spans.push_back(std::move(sp));
        } else if (rec_type == kRecSpanEmbedding) {
            u64 span_id;
            std::vector<float> vec;
            if (!deserialize_embedding(payload, len, span_id, vec))
                throw std::runtime_error("bad span embedding record");
            t_span_embeds.emplace_back(span_id, std::move(vec));
        } else if (rec_type == kRecEmbeddingSQ8) {
            Sq8Rec rec_q;
            if (!deserialize_embedding_sq8(payload, len, rec_q.id, rec_q.scale,
                                           rec_q.qvec))
                throw std::runtime_error("bad sq8 embedding record");
            t_embeds_sq8.push_back(std::move(rec_q));
        } else if (rec_type == kRecSpanEmbeddingSQ8) {
            Sq8Rec rec_q;
            if (!deserialize_embedding_sq8(payload, len, rec_q.id, rec_q.scale,
                                           rec_q.qvec))
                throw std::runtime_error("bad sq8 span embedding record");
            t_span_embeds_sq8.push_back(std::move(rec_q));
        } else {
            throw std::runtime_error("unknown journal record type");
        }
        pos += 13 + len;
    }
    if (pos != buf.size()) {
        // Trailing 1-12 bytes can never form a record: truncated write.
        throw std::runtime_error("journal has trailing bytes (truncated?)");
    }

    // Commit: swap in the parsed state. Old-format journals (payload-only
    // CRC) load transparently and are re-saved in the new format on the next
    // persist — no user data loss across the upgrade.
    cells_ = std::move(t_cells);
    edges_ = std::move(t_edges);
    entities_ = std::move(t_entities);
    episodes_ = std::move(t_episodes);
    spans_ = std::move(t_spans);
    projections_ = std::move(t_projs);
    entity_to_cells_.clear();
    tag_to_cells_.clear();
    content_hash_to_cell_.clear();
    id_to_index_.clear();
    span_id_to_index_.clear();
    episode_to_spans_.clear();
    entity_name_to_id_.clear();
    entity_id_to_name_.clear();
    proj_index_.clear();
    edge_adj_.clear();
    bm25_ = Bm25Index{};
    vectors_ = VectorIndex{};
    span_bm25_ = Bm25Index{};
    span_vectors_ = VectorIndex{};
    inactive_cell_ids_.clear();
    max_cell_observed_ = 0;
    max_cell_valid_from_ = 0;
    min_finite_valid_until_ = kNever;
    cell_kinds_present_ = 0;
    max_span_observed_ = 0;
    id_counter_ = t_id_counter;

    // Rebuild derived indexes.
    for (size_t i = 0; i < cells_.size(); ++i) {
        const auto& c = cells_[i];
        id_to_index_[c.id] = i;
        if (c.container != container_) continue;
        if (c.observed_at > max_cell_observed_) max_cell_observed_ = c.observed_at;
        if (c.valid_from > max_cell_valid_from_) max_cell_valid_from_ = c.valid_from;
        if (c.valid_until != kNever && c.valid_until < min_finite_valid_until_) {
            min_finite_valid_until_ = c.valid_until;
        }
        const auto ku = static_cast<u32>(c.kind);
        if (ku < 32) cell_kinds_present_ |= (1u << ku);
        if (c.status != CellStatus::Forgotten) {
            index_cell(c);
            if (c.status != CellStatus::Active) {
                inactive_cell_ids_.insert(c.id);
            }
        }
        for (uint64_t eid : c.entity_ids) {
            entity_to_cells_[eid].push_back(c.id);
        }
    }
    if (spans_.empty() && !episodes_.empty()) {
        // Backward-compat migration: older journals lack kRecSpan records;
        // automatically chunk and index stored episodes on load.
        for (const auto& ep : episodes_) {
            chunk_and_index_episode(ep);
        }
    } else {
        for (size_t i = 0; i < spans_.size(); ++i) {
            const auto& sp = spans_[i];
            span_id_to_index_[sp.id] = i;
            episode_to_spans_[sp.episode_id].push_back(sp.id);
            if (sp.observed_at > max_span_observed_) {
                max_span_observed_ = sp.observed_at;
            }
            index_span(sp);
        }
    }
    for (size_t i = 0; i < projections_.size(); ++i) {
        const auto& p = projections_[i];
        if (p.container != container_) continue;
        proj_index_[canonical_proj_key(p.container, p.subject, p.predicate)] = i;
    }
    for (size_t i = 0; i < edges_.size(); ++i) {
        const auto& e = edges_[i];
        if (e.container != container_ || e.deleted) continue;
        edge_adj_[e.from_id].push_back(i);
        if (e.to_id != e.from_id) edge_adj_[e.to_id].push_back(i);
    }
    for (const auto& e : entities_) {
        entity_name_to_id_[lower(e.name)] = e.id;
        entity_id_to_name_[e.id] = e.name;
    }
    for (auto& [cid, vec] : t_embeds) {
        // Embeddings for unknown or forgotten cells are dropped.
        auto it = id_to_index_.find(cid);
        if (it != id_to_index_.end() &&
            cells_[it->second].status != CellStatus::Forgotten) {
            vectors_.add(cid, vec);
        }
    }
    for (auto& [sid, vec] : t_span_embeds) {
        auto it = span_id_to_index_.find(sid);
        if (it != span_id_to_index_.end() && !spans_[it->second].forgotten) {
            span_vectors_.add(sid, vec);
        }
    }
    for (auto& rq : t_embeds_sq8) {
        auto it = id_to_index_.find(rq.id);
        if (it != id_to_index_.end() &&
            cells_[it->second].status != CellStatus::Forgotten) {
            vectors_.add_quantized(rq.id, rq.scale, rq.qvec);
        }
    }
    for (auto& rq : t_span_embeds_sq8) {
        auto it = span_id_to_index_.find(rq.id);
        if (it != span_id_to_index_.end() && !spans_[it->second].forgotten) {
            span_vectors_.add_quantized(rq.id, rq.scale, rq.qvec);
        }
    }
    persisted_path_ = path;
    incremental_appends_ = 0;
    mark_persisted_clean();
}

}  // namespace cmcore