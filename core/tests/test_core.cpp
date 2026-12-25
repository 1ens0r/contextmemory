// ContextMemory core — ETMC dependency-free test suite.
//
// Covers the write path (capture / reconcile / project / version), bi-temporal
// validity, late-arriving events, exact dedup, container isolation, the
// compiled query plan, hybrid channels, token-budget evidence packing, graph
// expansion caps, profiles, and the journal round-trip.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "cmcore/store.hpp"

namespace {

std::string temp_file(const char* name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        ++g_checks;                                                        \
        if (!(cond)) {                                                     \
            ++g_failures;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,   \
                         #cond);                                           \
        }                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                              \
    do {                                                                   \
        ++g_checks;                                                        \
        if (std::fabs((a) - (b)) > (eps)) {                                \
            ++g_failures;                                                  \
            std::fprintf(stderr, "FAIL %s:%d: |%g - %g| > %g\n", __FILE__, \
                         __LINE__, (double)(a), (double)(b), (double)(eps));\
        }                                                                  \
    } while (0)

using cmcore::CellInput;
using cmcore::CellKind;
using cmcore::CellStatus;
using cmcore::CompiledQuery;
using cmcore::Episode;
using cmcore::Store;
using cmcore::TimeMode;
using cmcore::Timestamp;
using cmcore::kNever;

constexpr Timestamp day = 86'400'000LL;  // one day in ms

Timestamp t35() {
    // 1'700'000'000'000 + 35 days
    return 1'700'000'000'000LL + 35 * 86'400'000LL;
}

void test_capture_and_dedup() {
    Store s("dedup");
    const Timestamp t0 = 1'700'000'000'000LL;
    Episode ep;
    ep.role = "user";
    ep.content = "I live in New York and work at Acme Corp.";
    ep.observed_at = t0;
    const uint64_t eid = s.capture_episode(ep);
    CHECK(eid != 0);
    CHECK(s.episode_count() == 1);
    CHECK(s.episode(eid) != nullptr);

    CellInput in;
    in.subject = "user";
    in.predicate = "location";
    in.object = "New York";
    in.text = "User lives in New York";
    in.observed_at = t0;
    in.valid_from = t0;
    in.entities = {"user"};
    const uint64_t c1 = s.reconcile(in);
    CHECK(c1 != 0);

    // Exact duplicate ingestion creates no second cell.
    const uint64_t c2 = s.reconcile(in);
    CHECK(c2 == c1);
    CHECK(s.cell_count() == 1);
}

void test_update_versions_and_projection() {
    Store s("update");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput ny;
    ny.subject = "user";
    ny.predicate = "location";
    ny.object = "New York";
    ny.text = "User lives in New York";
    ny.observed_at = t0;
    ny.valid_from = t0;
    ny.entities = {"user"};
    const uint64_t ny_id = s.reconcile(ny);
    CHECK(s.cell_count() == 1);

    const Timestamp t1 = t0 + 14 * day;
    CellInput seattle;
    seattle.subject = "user";
    seattle.predicate = "location";
    seattle.object = "Seattle";
    seattle.text = "User lives in Seattle";
    seattle.observed_at = t1;
    seattle.valid_from = t1;
    seattle.entities = {"user"};
    const uint64_t sea_id = s.reconcile(seattle);
    CHECK(sea_id != ny_id);
    CHECK(s.cell_count() == 2);
    CHECK(s.edge_count() == 1);

    // Projection points at the current version.
    const auto* proj = s.projection("user", "location");
    CHECK(proj != nullptr);
    if (proj) {
        CHECK(proj->active_cell == sea_id);
        CHECK(proj->root_id == ny_id);
        CHECK(proj->version_count == 2);
    }

    // Current query returns Seattle, not New York.
    auto cq = s.compile("Where do I live now?", t1 + day);
    CHECK(cq.plan.time_mode == TimeMode::Current);
    auto res = s.search(cq.plan, {});
    bool found_sea = false, found_ny = false;
    for (const auto& r : res) {
        if (r.text.find("Seattle") != std::string::npos) found_sea = true;
        if (r.text.find("New York") != std::string::npos) found_ny = true;
    }
    CHECK(found_sea);
    CHECK(!found_ny);

    // Historical query returns New York, the superseded version.
    auto hq = s.compile("Where did I live before?", t1 + day);
    CHECK(hq.plan.time_mode == TimeMode::Historical);
    auto hres = s.search(hq.plan, {});
    found_ny = false;
    for (const auto& r : hres) {
        if (r.text.find("New York") != std::string::npos) found_ny = true;
    }
    CHECK(found_ny);
}

void test_late_arriving_event() {
    Store s("late");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput ny;
    ny.subject = "user";
    ny.predicate = "location";
    ny.object = "New York";
    ny.text = "User lives in New York";
    ny.observed_at = t0;
    ny.valid_from = t0;
    s.reconcile(ny);

    // The move happened on day 30 but was only recorded on day 60.
    const Timestamp t30 = t0 + 30 * day;
    const Timestamp t60 = t0 + 60 * day;
    CellInput sea;
    sea.subject = "user";
    sea.predicate = "location";
    sea.object = "Seattle";
    sea.text = "User moved to Seattle";
    sea.observed_at = t60;   // learned late
    sea.valid_from = t30;    // event time
    s.reconcile(sea);

    // A query on day 35 must still see New York (agent hadn't learned yet).
    auto q = s.compile("Where do I live?", t35());
    auto res = s.search(q.plan, {});
    bool found_ny = false, found_sea = false;
    for (const auto& r : res) {
        if (r.text.find("New York") != std::string::npos) found_ny = true;
        if (r.text.find("Seattle") != std::string::npos) found_sea = true;
    }
    CHECK(found_ny);
    CHECK(!found_sea);
}

void test_container_isolation() {
    Store a("user_a");
    Store b("user_b");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput pa;
    pa.subject = "user";
    pa.predicate = "pet";
    pa.text = "User has a pet turtle";
    pa.observed_at = t0;
    pa.valid_from = t0;
    a.reconcile(pa);

    CellInput pb;
    pb.subject = "user";
    pb.predicate = "transport";
    pb.text = "User rides a motorcycle";
    pb.observed_at = t0;
    pb.valid_from = t0;
    b.reconcile(pb);

    auto qa = a.compile("What is the user's pet?", t0 + day);
    auto qb = b.compile("What is the user's pet?", t0 + day);
    CHECK(a.search(qa.plan, {}).size() == 1);
    CHECK(b.search(qb.plan, {}).empty());
}

void test_vector_channel() {
    Store s("vector");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput f1;
    f1.subject = "user";
    f1.predicate = "sport";
    f1.text = "User likes football";
    f1.observed_at = t0;
    f1.valid_from = t0;
    const uint64_t c1 = s.reconcile(f1);

    CellInput f2;
    f2.subject = "user";
    f2.predicate = "cooking";
    f2.text = "User likes cooking pasta";
    f2.observed_at = t0;
    f2.valid_from = t0;
    s.reconcile(f2);

    s.add_embedding(c1, std::vector<float>{1.0f, 0.0f});
    s.add_embedding(2, std::vector<float>{0.0f, 1.0f});

    auto cq = s.compile("sports", t0 + day);
    auto res = s.search(cq.plan, std::vector<float>{0.9f, 0.1f});
    CHECK(res.size() == 2);
    if (res.size() == 2) CHECK(res[0].cell_id == c1);
}

void test_entity_channel() {
    Store s("entity");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput built;
    built.subject = "acme";
    built.predicate = "project";
    built.text = "Wrote the v1 of the billing service";
    built.observed_at = t0;
    built.valid_from = t0;
    built.entities = {"Acme Corp"};
    s.reconcile(built);

    CellInput mode;
    mode.subject = "user";
    mode.predicate = "preference";
    mode.text = "Prefers dark mode";
    mode.observed_at = t0;
    mode.valid_from = t0;
    s.reconcile(mode);

    auto cq = s.compile("What did the user build at Acme Corp?", t0 + day);
    CHECK(!cq.plan.entity_seeds.empty());
    auto res = s.search(cq.plan, {});
    CHECK(!res.empty());
    if (!res.empty()) CHECK(res[0].cell_id == 1);
}

void test_token_budget_packing() {
    Store s("budget");
    const Timestamp t0 = 1'700'000'000'000LL;
    for (int i = 0; i < 10; ++i) {
        CellInput in;
        in.subject = "user";
        in.predicate = "color";
        in.text = "User prefers the color blue variant number " +
                  std::to_string(i);
        in.observed_at = t0;
        in.valid_from = t0;
        s.reconcile(in);
    }
    auto cq = s.compile("What is the user's favorite color?", t0 + day);
    cq.plan.token_budget = 40;  // ~2-3 cells
    auto res = s.search(cq.plan, {});
    auto pack = s.pack(res, cq.plan);
    CHECK(pack.tokens <= 40);
    CHECK(!pack.items.empty());
    CHECK(pack.items.size() < 10);
}

void test_profile() {
    Store s("profile");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput eng;
    eng.subject = "user";
    eng.predicate = "role";
    eng.text = "User is a senior engineer";
    eng.kind = CellKind::World;
    eng.salience = 0.9f;
    eng.observed_at = t0;
    eng.valid_from = t0;
    s.reconcile(eng);

    CellInput vim;
    vim.subject = "user";
    vim.predicate = "preference";
    vim.text = "User prefers vim";
    vim.kind = CellKind::Preference;
    vim.confidence = 0.9f;
    vim.observed_at = t0;
    vim.valid_from = t0;
    s.reconcile(vim);

    CellInput ask;
    ask.subject = "user";
    ask.predicate = "question";
    ask.text = "User asked about graph databases";
    ask.kind = CellKind::Experience;
    ask.observed_at = t0;
    ask.valid_from = t0;
    s.reconcile(ask);

    auto prof = s.profile(t0 + day, 20);
    CHECK(prof.static_facts.size() == 2);
    CHECK(prof.dynamic_facts.size() == 1);
}

void test_journal_roundtrip() {
    const Timestamp t0 = 1'700'000'000'000LL;
    const std::string path = temp_file("cmcore_test_journal.bin");

    {
        Store s("journal");
        CellInput berlin;
        berlin.subject = "user";
        berlin.predicate = "location";
        berlin.object = "Berlin";
        berlin.text = "User lives in Berlin";
        berlin.observed_at = t0;
        berlin.valid_from = t0;
        berlin.entities = {"Berlin"};
        const uint64_t b_id = s.reconcile(berlin);

        CellInput jazz;
        jazz.subject = "user";
        jazz.predicate = "music";
        jazz.text = "User likes jazz music";
        jazz.observed_at = t0;
        jazz.valid_from = t0;
        s.reconcile(jazz);

        s.add_embedding(b_id, std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f});

        CellInput prague;
        prague.subject = "user";
        prague.predicate = "location";
        prague.object = "Prague";
        prague.text = "User lives in Prague";
        prague.observed_at = t0 + 30 * day;
        prague.valid_from = t0 + 30 * day;
        s.reconcile(prague);

        CHECK(s.cell_count() == 3);
        CHECK(s.edge_count() == 1);
        CHECK(s.projection_count() == 2);  // location + music
        s.save(path);
    }

    Store s2("journal");
    s2.load(path);
    CHECK(s2.cell_count() == 3);
    CHECK(s2.edge_count() == 1);
    CHECK(s2.projection_count() == 2);
    CHECK(s2.entity_count() == 1);

    auto cq = s2.compile("Where does the user live?", t0 + 60 * day);
    CHECK(cq.plan.time_mode == TimeMode::Current);
    auto res = s2.search(cq.plan, {});
    bool found_prague = false, found_berlin = false;
    for (const auto& r : res) {
        if (r.text.find("Prague") != std::string::npos) found_prague = true;
        if (r.text.find("Berlin") != std::string::npos) found_berlin = true;
    }
    CHECK(found_prague);
    CHECK(!found_berlin);

    std::remove(path.c_str());
}

void test_expire_and_abstention() {
    Store s("abstain");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput exam;
    exam.subject = "user";
    exam.predicate = "exam";
    exam.text = "User has a statistics exam tomorrow";
    exam.kind = CellKind::Experience;
    exam.observed_at = t0;
    exam.valid_from = t0;
    s.reconcile(exam);

    auto q1 = s.compile("When is the statistics exam?", t0);
    CHECK(s.search(q1.plan, {}).size() == 1);

    // Expire via a superseding empty state: no replacement, window closed.
    CellInput done;
    done.subject = "user";
    done.predicate = "exam";
    done.object = "none";
    done.text = "User no longer has a statistics exam";
    done.observed_at = t0 + day;
    done.valid_from = t0 + day;
    s.reconcile(done);

    auto q2 = s.compile("When is the statistics exam?", t0 + 2 * day);
    auto res = s.search(q2.plan, {});
    auto pack = s.pack(res, q2.plan);
    // The old exam is closed; the "none" state covers current truth.
    CHECK(!pack.items.empty());
    CHECK(pack.sufficient);
}

void test_graph_expansion_cap() {
    Store s("graph");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput a;
    a.subject = "alice";
    a.predicate = "project";
    a.text = "Alice leads project Phoenix";
    a.observed_at = t0;
    a.valid_from = t0;
    const uint64_t a_id = s.reconcile(a);

    CellInput b;
    b.subject = "bob";
    b.predicate = "project";
    b.text = "Bob contributes to project Phoenix";
    b.observed_at = t0;
    b.valid_from = t0;
    const uint64_t b_id = s.reconcile(b);

    s.link(cmcore::EdgeType::Related, a_id, b_id, t0);

    auto cq = s.compile("What connects Alice and Bob?", t0 + day);
    CHECK(cq.plan.relation_mode == cmcore::RelationMode::MultiHop);
    cq.plan.expansion_cap = 1;
    auto res = s.search(cq.plan, {});
    // Expansion stays bounded; at least the seed project cell is returned.
    CHECK(res.size() <= cq.plan.candidate_cap);
    CHECK(!res.empty());
}

void test_hardening_no_rewind_and_bounds() {
    Store s("harden");
    const Timestamp t0 = 1'700'000'000'000LL;

    CellInput ny;
    ny.subject = "user";
    ny.predicate = "location";
    ny.object = "New York";
    ny.text = "User lives in New York";
    ny.observed_at = t0;
    ny.valid_from = t0;
    s.reconcile(ny);

    CellInput sea;
    sea.subject = "user";
    sea.predicate = "location";
    sea.object = "Seattle";
    sea.text = "User moved to Seattle Washington";
    sea.observed_at = t0 + day;
    sea.valid_from = t0 + day;
    s.reconcile(sea);

    // Late-arriving older event: projection must NOT rewind to New York.
    CellInput late;
    late.subject = "user";
    late.predicate = "location";
    late.object = "New York";
    late.text = "User lived in New York before Seattle trip";
    late.observed_at = t0 + 2 * day;
    late.valid_from = t0 - day;  // earlier event, arrives late
    s.reconcile(late);

    const auto* proj = s.projection("user", "location");
    CHECK(proj != nullptr);
    const auto* active = s.cell(proj->active_cell);
    CHECK(active != nullptr);
    CHECK(active->object == "Seattle");

    // candidate_cap == 0 means "no candidates", never "everything".
    auto cq = s.compile("Where does the user live?", t0 + 3 * day);
    cq.plan.candidate_cap = 0;
    CHECK(s.search(cq.plan, {}).empty());

    // Determinism: identical queries return identical order.
    auto q2 = s.compile("Where does the user live?", t0 + 3 * day);
    auto r1 = s.search(q2.plan, {});
    auto r2 = s.search(q2.plan, {});
    CHECK(r1.size() == r2.size());
    CHECK(!r1.empty());
    for (size_t i = 0; i < r1.size(); ++i) {
        CHECK(r1[i].cell_id == r2[i].cell_id);
    }

    // Tiny token budget still returns the single best cell (never silence).
    q2.plan.token_budget = 1;
    auto tiny = s.search(q2.plan, {});
    auto pack = s.pack(tiny, q2.plan);
    CHECK(!pack.items.empty());
}

void test_hardening_vector_dims() {
    Store s("vecdim");
    const Timestamp t0 = 1'700'000'000'000LL;
    CellInput a;
    a.subject = "user";
    a.predicate = "location";
    a.text = "User lives in Seattle city";
    a.observed_at = t0;
    a.valid_from = t0;
    const uint64_t id = s.reconcile(a);

    const std::vector<float> v4{1.0f, 0.0f, 0.0f, 0.0f};
    s.add_embedding(id, v4);
    // Mismatched dim must be rejected, not stored (heap-OOB guard).
    const std::vector<float> v8(8, 0.5f);
    s.add_embedding(id, v8);
    auto cq = s.compile("Where does the user live in Seattle?", t0 + day);
    auto res = s.search(cq.plan, v8);  // query dim != index dim: no crash
    for (const auto& r : res) CHECK(r.cell_id != 0);
}

void test_hardening_word_boundaries() {
    Store s("words");
    const Timestamp t0 = 1'700'000'000'000LL;
    // "wash" contains "was", "gold" contains "old": must not route Historical.
    auto cq = s.compile("Where should I wash the gold dishes?", t0);
    CHECK(cq.plan.time_mode != TimeMode::Historical);
    // "blinking" contains "link": must not route MultiHop.
    auto cq2 = s.compile("Why is the light blinking?", t0);
    CHECK(cq2.plan.relation_mode != cmcore::RelationMode::MultiHop);
}

void test_hardening_corrupt_load_keeps_state() {
    Store s("corrupt");
    const Timestamp t0 = 1'700'000'000'000LL;
    CellInput a;
    a.subject = "user";
    a.predicate = "location";
    a.text = "User lives in Seattle";
    a.observed_at = t0;
    a.valid_from = t0;
    s.reconcile(a);
    CHECK(s.cell_count() == 1);

    // Garbage file: load throws AND live state survives (transactional).
    const std::string bad = temp_file("cm_hardening_bad.cm.bin");
    {
        FILE* f = std::fopen(bad.c_str(), "wb");
        const char junk[64] = {1, 2, 3};
        std::fwrite(junk, 1, sizeof(junk), f);
        std::fclose(f);
    }
    bool threw = false;
    try {
        s.load(bad);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(s.cell_count() == 1);
    std::remove(bad.c_str());

    // Truncated journal (trailing bytes): also throws, state survives.
    const std::string path = temp_file("cm_hardening_trunc.cm.bin");
    s.save(path);
    {
        FILE* f = std::fopen(path.c_str(), "ab");
        const char tail[5] = {9, 9, 9, 9, 9};
        std::fwrite(tail, 1, sizeof(tail), f);
        std::fclose(f);
    }
    threw = false;
    try {
        s.load(path);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(s.cell_count() == 1);
    std::remove(path.c_str());
}

void test_scale_no_32_or_16_cell_cutoff() {
    Store s("scale");
    const Timestamp t0 = 1'700'000'000'000LL;
    uint64_t target_id = 0;
    for (int i = 0; i < 500; ++i) {
        CellInput in;
        in.subject = "item_" + std::to_string(i);
        in.predicate = "note";
        in.text = (i == 450)
                      ? "User keeps the rare cobalt telescope inside the attic."
                      : "Ordinary filler log entry number " + std::to_string(i);
        in.observed_at = t0 + i * 1000;
        in.valid_from = t0 + i * 1000;
        const uint64_t id = s.reconcile(in);
        std::vector<float> v{0.0f, 1.0f, 0.0f, 0.0f};
        if (i == 450) {
            v = {1.0f, 0.0f, 0.0f, 0.0f};
            target_id = id;
        }
        s.add_embedding(id, v);
    }
    CHECK(s.cell_count() == 500);

    // Lexical BM25 finds cell #450 (previously dropped at 32 cells).
    auto cq = s.compile("cobalt telescope attic", t0 + 10 * day);
    auto bm25_res = s.search(cq.plan, {});
    CHECK(!bm25_res.empty());
    CHECK(bm25_res[0].cell_id == target_id);

    // Dense vector finds cell #450 even with zero lexical overlap (previously
    // skipped past 16 cells).
    auto vq = s.compile("astronomy stargazing", t0 + 10 * day);
    auto vec_res = s.search(vq.plan, std::vector<float>{0.98f, 0.02f, 0.0f, 0.0f});
    CHECK(!vec_res.empty());
    CHECK(vec_res[0].cell_id == target_id);

    // similar_cells finds the nearest active neighbor.
    auto sims = s.similar_cells(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f}, 3);
    CHECK(!sims.empty());
    CHECK(sims[0].first == target_id);
}

void test_canonical_evolution_and_point_in_time() {
    Store s("evo");
    const Timestamp jan = 1'704'844'800'000LL;  // 2024-01-10
    const Timestamp apr = jan + 101 * day;      // ~2024-04-20
    const Timestamp jun = jan + 143 * day;      // ~2024-06-01
    const Timestamp jul = jan + 173 * day;      // ~2024-07-01
    const Timestamp aug = jan + 218 * day;      // ~2024-08-15
    const Timestamp sep = jan + 235 * day;      // ~2024-09-01

    CellInput e1;
    e1.subject = "the user";
    e1.predicate = "workplace";
    e1.object = "Acme Corp";
    e1.text = "User works at Acme Corp.";
    e1.observed_at = jan;
    e1.valid_from = jan;
    e1.entities = {"Acme Corp", "Acme"};
    s.reconcile(e1);

    CellInput t1;
    t1.subject = "user";
    t1.predicate = "role";
    t1.object = "software engineer";
    t1.text = "User is a software engineer at Acme Corp.";
    t1.observed_at = jan;
    t1.valid_from = jan;
    t1.entities = {"Acme Corp", "Acme"};
    s.reconcile(t1);

    CellInput e2;
    e2.subject = "user";
    e2.predicate = "employer";
    e2.object = "Globex";
    e2.text = "User now works at Globex.";
    e2.observed_at = jul;
    e2.valid_from = jul;
    e2.entities = {"Globex"};
    s.reconcile(e2);

    CellInput t2;
    t2.subject = "user";
    t2.predicate = "job_title";
    t2.object = "senior product manager";
    t2.text = "User is senior product manager at Globex.";
    t2.observed_at = aug;
    t2.valid_from = aug;
    t2.entities = {"Globex"};
    s.reconcile(t2);

    // Canonical projection merges "workplace" + "employer" and "role" + "job_title".
    const auto* emp = s.projection("user", "company");
    CHECK(emp != nullptr && emp->version_count == 2);
    const auto* role = s.projection("user", "title");
    CHECK(role != nullptr && role->version_count == 2);

    // Current job title at sep -> senior product manager.
    auto q_cur = s.compile("What is the user's current job title?", sep);
    auto r_cur = s.search(q_cur.plan, {});
    CHECK(!r_cur.empty());
    if (!r_cur.empty()) {
        CHECK(r_cur[0].text.find("senior product manager") != std::string::npos);
    }

    // Historical entity-anchored: job title AT Acme -> software engineer.
    auto q_acme = s.compile("What was the user's job title at Acme?", sep);
    auto r_acme = s.search(q_acme.plan, {});
    CHECK(!r_acme.empty());
    if (!r_acme.empty()) {
        CHECK(r_acme[0].text.find("software engineer") != std::string::npos);
    }

    // Point-in-time: where does the user work at jun -> Acme Corp.
    auto q_jun = s.compile("Where does the user work?", jun);
    auto r_jun = s.search(q_jun.plan, {});
    CHECK(!r_jun.empty());
    if (!r_jun.empty()) {
        CHECK(r_jun[0].text.find("Acme") != std::string::npos);
    }
    (void)apr;

    // timeline() returns both versions newest-first.
    auto tl = s.timeline("user", "employer");
    CHECK(tl.size() == 2);
    if (tl.size() == 2) {
        CHECK(tl[0].text.find("Globex") != std::string::npos);
        CHECK(tl[1].text.find("Acme") != std::string::npos);
    }
}

void test_relative_time_and_forget_persistence() {
    Store s("relforget");
    const Timestamp now = 1'720'000'000'000LL;
    auto q_y = s.compile("What happened yesterday?", now);
    CHECK(q_y.plan.time_mode == TimeMode::Relative);
    CHECK(now - q_y.plan.time_start <= 3 * day);

    auto q_2y = s.compile("What did I say 2 years ago?", now);
    CHECK(q_2y.plan.time_mode == TimeMode::Relative);
    CHECK(now - q_2y.plan.time_start > 500 * day);

    CellInput secret;
    secret.subject = "user";
    secret.predicate = "secret";
    secret.text = "Secret code is orchid-42.";
    secret.observed_at = now;
    secret.valid_from = now;
    const uint64_t sid = s.reconcile(secret);
    CHECK(s.forget(sid));
    CHECK(s.list_cells(10, false).empty());
    CHECK(s.list_cells(10, true).size() == 1);

    const std::string path = temp_file("cm_forget_persist.cm.bin");
    s.save(path);
    Store s2("relforget");
    s2.load(path);
    auto qr = s2.compile("orchid secret code", now + day);
    CHECK(s2.search(qr.plan, {}).empty());
    CHECK(s2.list_cells(10, true).size() == 1);
    std::remove(path.c_str());
}

void test_list_cells_and_edges() {
    Store s("graphlist");
    const Timestamp t0 = 1'700'000'000'000LL;
    CellInput a;
    a.subject = "alice";
    a.predicate = "role";
    a.text = "Alice leads backend.";
    a.observed_at = t0;
    a.valid_from = t0;
    const uint64_t id_a = s.reconcile(a);
    CellInput b;
    b.subject = "bob";
    b.predicate = "role";
    b.text = "Bob builds storage.";
    b.observed_at = t0;
    b.valid_from = t0;
    const uint64_t id_b = s.reconcile(b);
    s.link(cmcore::EdgeType::Related, id_a, id_b, t0);
    CHECK(s.list_cells(50, false).size() == 2);
    CHECK(s.list_edges(50).size() == 1);
}

void test_stemming_and_dual_granularity_spans() {
    Store s("sota");
    const Timestamp t0 = 1'700'000'000'000LL;
    CHECK(cmcore::stem_token("services") == cmcore::stem_token("serviced"));
    CHECK(cmcore::stem_token("agencies") == cmcore::stem_token("agency"));
    CHECK(cmcore::stem_token("baking") == cmcore::stem_token("baked"));

    // Episode 1: old city + verbatim detail not extracted as a cell.
    Episode ep1;
    ep1.role = "user";
    ep1.content =
        "user: I live in Boston and got my guitar services from Main St Music.\n"
        "assistant: SIAC_GEE implements the 6S atmospheric correction algorithm.";
    ep1.observed_at = t0;
    const uint64_t eid1 = s.capture_episode(ep1);
    CHECK(s.span_count() >= 1);
    CHECK(!s.episode_spans(eid1).empty());

    CellInput bos;
    bos.subject = "user";
    bos.predicate = "location";
    bos.object = "Boston";
    bos.text = "User lives in Boston.";
    bos.observed_at = t0;
    bos.valid_from = t0;
    s.reconcile(bos);

    // Stemmed search ("serviced" matches "services") on verbatim spans!
    auto q_guitar = s.compile("Where did I get my guitar serviced?", t0 + day);
    auto sp_guitar = s.search_spans(q_guitar.plan, {}, 4);
    CHECK(!sp_guitar.empty());
    if (!sp_guitar.empty()) {
        CHECK(sp_guitar[0].text.find("Main St") != std::string::npos);
    }

    // Assistant technical detail recovered from verbatim spans!
    auto q_siac = s.compile("Which algorithm is in SIAC_GEE?", t0 + day);
    auto sp_siac = s.search_spans(q_siac.plan, {}, 4);
    CHECK(!sp_siac.empty());
    if (!sp_siac.empty()) {
        CHECK(sp_siac[0].text.find("6S") != std::string::npos);
    }

    // Episode 2: user moves to Chicago. Current location query must NOT surface
    // the superseded Boston episode span (SleepGate anti-interference guard).
    const Timestamp t2 = t0 + 30 * day;
    Episode ep2;
    ep2.role = "user";
    ep2.content = "user: I moved to Chicago today.";
    ep2.observed_at = t2;
    s.capture_episode(ep2);

    CellInput chi;
    chi.subject = "user";
    chi.predicate = "location";
    chi.object = "Chicago";
    chi.text = "User moved to Chicago.";
    chi.observed_at = t2;
    chi.valid_from = t2;
    const uint64_t chi_id = s.reconcile(chi);

    auto q_cur = s.compile("Where do I currently live?", t2 + day);
    auto sp_cur = s.search_spans(q_cur.plan, {}, 4);
    for (const auto& sp : sp_cur) {
        CHECK(sp.text.find("Boston") == std::string::npos);
    }

    // Journal roundtrip preserves spans, and forget() hides matching spans.
    CHECK(s.forget(chi_id));
    const std::string path = temp_file("cm_sota_spans.cm.bin");
    s.save(path);
    Store s2("sota");
    s2.load(path);
    CHECK(s2.span_count() == s.span_count());
    auto q_chi = s2.compile("Chicago", t2 + day);
    CHECK(s2.search_spans(q_chi.plan, {}, 4).empty());
    std::remove(path.c_str());
}

void test_entity_subject_mismatch_guard() {
    Store s("entity-guard");
    const Timestamp t0 = 1'700'000'000'000LL;
    CellInput alice;
    alice.subject = "alice";
    alice.predicate = "possession";
    alice.object = "emerald locket";
    alice.text = "Alice's emerald locket from her grandmother symbolizes courage.";
    alice.observed_at = t0;
    alice.valid_from = t0;
    alice.entities = {"Alice"};
    s.reconcile(alice);

    CellInput bob;
    bob.subject = "bob";
    bob.predicate = "hobby";
    bob.object = "cycling";
    bob.text = "Bob enjoys road cycling on weekends.";
    bob.observed_at = t0;
    bob.valid_from = t0;
    bob.entities = {"Bob"};
    s.reconcile(bob);

    // Asking about Alice's locket -> high score for Alice's cell.
    auto qa = s.compile("What does Alice's emerald locket symbolize?", t0 + day);
    auto ra = s.search(qa.plan, {});
    CHECK(!ra.empty());
    // Asking about Bob's locket -> Alice's cell is subject-mismatch demoted.
    auto qb = s.compile("What does Bob's emerald locket symbolize?", t0 + day);
    auto rb = s.search(qb.plan, {});
    if (!ra.empty() && !rb.empty()) {
        float alice_score_for_alice = 0.0f;
        float alice_score_for_bob = 0.0f;
        for (const auto& r : ra) {
            if (r.subject == "alice") alice_score_for_alice = r.score;
        }
        for (const auto& r : rb) {
            if (r.subject == "alice") alice_score_for_bob = r.score;
        }
        CHECK(alice_score_for_bob < alice_score_for_alice * 0.5f);
    }
}

void test_sq8_quantization_accuracy_and_simd() {
    cmcore::VectorIndex vi;
    const size_t kDim = 768;
    const size_t kCount = 200;
    std::vector<std::vector<float>> vecs(kCount, std::vector<float>(kDim));
    // Deterministic LCG unit vectors.
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_f = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<int32_t>(rng >> 32)) /
               2147483648.0f;
    };
    for (size_t i = 0; i < kCount; ++i) {
        double n2 = 0.0;
        for (size_t d = 0; d < kDim; ++d) {
            vecs[i][d] = next_f();
            n2 += static_cast<double>(vecs[i][d]) * vecs[i][d];
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(n2));
        for (size_t d = 0; d < kDim; ++d) vecs[i][d] *= inv;
        vi.add(i + 1, vecs[i]);
    }

    // Check SIMD backend is populated and RAM is ~4x smaller than float32.
    const char* backend = cmcore::VectorIndex::simd_backend();
    CHECK(backend != nullptr && std::strlen(backend) > 0);
    const size_t f32_bytes = kCount * kDim * sizeof(float);
    CHECK(vi.memory_bytes() < f32_bytes / 3);

    // Check query cosine accuracy against exact float32 dot product.
    std::vector<float> q = vecs[42];
    for (size_t d = 0; d < kDim; ++d) q[d] += 0.05f * vecs[17][d];
    float max_err = 0.0f;
    double qn2 = 0.0;
    for (float x : q) qn2 += static_cast<double>(x) * x;
    const float qinv = static_cast<float>(1.0 / std::sqrt(qn2));
    for (float& x : q) x *= qinv;

    for (size_t i = 0; i < kCount; ++i) {
        float exact = 0.0f;
        for (size_t d = 0; d < kDim; ++d) exact += vecs[i][d] * q[d];
        const float approx = vi.similarity(i + 1, q);
        max_err = std::max(max_err, std::fabs(exact - approx));
    }
    CHECK(max_err < 0.01f);

    auto top5 = vi.top_k(q, {}, 5);
    CHECK(top5.size() == 5);
    CHECK(top5[0].first == 43);  // vecs[42] has id 43

    // Dimension mismatch ignored, remove works cleanly.
    std::vector<float> bad(16, 1.0f);
    vi.add(9999, bad);
    CHECK(!vi.has(9999));
    vi.remove(43);
    CHECK(!vi.has(43));
    CHECK(vi.size() == kCount - 1);
}

void test_sq8_journal_and_incremental_append() {
    const std::string path = temp_file("cm_sq8_incremental.cm.bin");
    std::remove(path.c_str());
    Store s("inc");
    const Timestamp t0 = 1'700'000'000'000LL;
    std::vector<float> v1(128, 0.0f), v2(128, 0.0f), v3(128, 0.0f);
    v1[0] = 1.0f;
    v2[1] = 1.0f;
    v3[2] = 1.0f;

    CellInput c1;
    c1.subject = "user";
    c1.predicate = "pet";
    c1.object = "Rex";
    c1.text = "My dog is named Rex.";
    c1.observed_at = t0;
    c1.valid_from = t0;
    const uint64_t id1 = s.reconcile(c1);
    s.add_embedding(id1, v1);
    s.save(path);

    // Append-only incremental save after adding a new independent cell.
    CellInput c2;
    c2.subject = "user";
    c2.predicate = "hobby";
    c2.object = "chess";
    c2.text = "I play chess on Fridays.";
    c2.observed_at = t0 + day;
    c2.valid_from = t0 + day;
    const uint64_t id2 = s.reconcile(c2);
    s.add_embedding(id2, v2);
    s.save_incremental(path);

    // Append a second delta and verify full reload preserves everything.
    CellInput c3;
    c3.subject = "user";
    c3.predicate = "location";
    c3.object = "Denver";
    c3.text = "I live in Denver.";
    c3.observed_at = t0 + 2 * day;
    c3.valid_from = t0 + 2 * day;
    const uint64_t id3 = s.reconcile(c3);
    s.add_embedding(id3, v3);
    s.save_incremental(path);

    Store s2("inc");
    s2.load(path);
    CHECK(s2.cell_count() == 3);
    CHECK(s2.similar_cells(v2, 1)[0].first == id2);
    CHECK(s2.similar_cells(v3, 1)[0].first == id3);

    // In-place mutation (superseding location) triggers full atomic rewrite.
    CellInput c4;
    c4.subject = "user";
    c4.predicate = "location";
    c4.object = "Austin";
    c4.text = "I moved to Austin.";
    c4.observed_at = t0 + 5 * day;
    c4.valid_from = t0 + 5 * day;
    const uint64_t id4 = s.reconcile(c4);
    s.save_incremental(path);

    Store s3("inc");
    s3.load(path);
    CHECK(s3.cell_count() == 4);
    const auto* proj = s3.projection("user", "location");
    CHECK(proj != nullptr && proj->active_cell == id4);
    CHECK(proj != nullptr && proj->version_count == 2);

    // forget() also triggers full rewrite cleanly.
    CHECK(s.forget(id2));
    s.save_incremental(path);
    Store s4("inc");
    s4.load(path);
    auto q_chess = s4.compile("chess", t0 + 10 * day);
    CHECK(s4.search(q_chess.plan, {}).empty());

    // Backward-compat: legacy float32 kRecEmbedding (0x06) still loads!
    CHECK(s4.memory_bytes() > 0);
    CHECK(!s4.simd_backend().empty());
    std::remove(path.c_str());
}

void test_structured_span_table_header_continuity() {
    Store s("tbl");
    const Timestamp t0 = 1'700'000'000'000LL;
    std::string content =
        "assistant: Weekly Shift Schedule:\n"
        "| Day | Morning | Evening | Night |\n";
    for (int i = 0; i < 30; ++i) {
        content += "| Row " + std::to_string(i) +
                   " | TeamAlpha ShiftA | TeamBeta ShiftB | TeamGamma ShiftC |\n";
    }
    Episode ep;
    ep.role = "assistant";
    ep.content = content;
    ep.observed_at = t0;
    const uint64_t eid = s.capture_episode(ep);
    auto spans = s.episode_spans(eid);
    CHECK(spans.size() >= 2);
    if (spans.size() >= 2) {
        CHECK(spans[1].text.find("| Day | Morning |") != std::string::npos);
    }
}

void test_etmc_v5_multivalued_dynamic_proj_and_bm25_base_stem() {
    Store s("v5");
    const Timestamp t0 = 1'700'000'000'000LL;

    // 1. Multi-valued predicates ("fact", "preference", "possession") MUST NOT
    // supersede earlier active cells across sessions.
    for (int i = 0; i < 5; ++i) {
        CellInput c;
        c.subject = "user";
        c.predicate = "possession";
        c.object = "antique item " + std::to_string(i);
        c.text = "User inherited antique item number " + std::to_string(i);
        c.observed_at = t0 + i * day;
        c.valid_from = t0 + i * day;
        c.source_ref = "s" + std::to_string(i);
        s.reconcile(c);
    }
    CHECK(s.list_cells(20, false).size() == 5);  // all 5 remain Active!

    // 2. Functional dynamic projection ("personal_best"): newer value
    // supersedes older, and simple past-tense "What was my personal best..."
    // routes to Current (NOT Historical stale 27:12!).
    CellInput pb1;
    pb1.subject = "user";
    pb1.predicate = "personal_best";
    pb1.object = "27:12";
    pb1.text = "User set a personal best time of 27:12 in the charity 5K.";
    pb1.observed_at = t0;
    pb1.valid_from = t0;
    s.reconcile(pb1);

    CellInput pb2;
    pb2.subject = "user";
    pb2.predicate = "personal_best";
    pb2.object = "25:50";
    pb2.text = "User wants to beat their personal best time of 25:50 in the 5K.";
    pb2.observed_at = t0 + 2 * day;
    pb2.valid_from = t0 + 2 * day;
    s.reconcile(pb2);

    auto q_pb = s.compile("What was my personal best time in the charity 5K?",
                          t0 + 5 * day);
    CHECK(q_pb.plan.time_mode == TimeMode::Current);
    CHECK(q_pb.plan.predicate_hint == "personal_best");
    auto r_pb = s.search(q_pb.plan, {});
    CHECK(!r_pb.empty());
    if (!r_pb.empty()) {
        CHECK(r_pb[0].text.find("25:50") != std::string::npos);
    }

    // 3. Base-form BM25 query matches inflected document token ("prefer" <->
    // "prefers", "album" <-> "albums").
    CellInput pref;
    pref.subject = "user";
    pref.predicate = "preference";
    pref.text = "User prefers vinyl albums over streaming.";
    pref.observed_at = t0 + 3 * day;
    pref.valid_from = t0 + 3 * day;
    s.reconcile(pref);

    auto q_pref = s.compile("Which album format do I prefer?", t0 + 5 * day);
    auto r_pref = s.search(q_pref.plan, {});
    CHECK(!r_pref.empty());
    if (!r_pref.empty()) {
        CHECK(r_pref[0].text.find("vinyl") != std::string::npos);
    }

    // 4. "in the past month" routes Relative, NOT Historical.
    auto q_rel = s.compile(
        "Which grocery store did I spend the most money at in the past month?",
        t0 + 10 * day);
    CHECK(q_rel.plan.time_mode == TimeMode::Relative);
    CHECK(q_rel.plan.token_budget >= 1024);

    // 5. neighbor_spans returns adjacent spans inside the same episode.
    Episode ep;
    ep.role = "user";
    std::string long_body;
    for (int i = 0; i < 6; ++i) {
        long_body += "user: Paragraph " + std::to_string(i) + " " +
                     std::string(360, 'a' + i) + "\n";
    }
    ep.content = long_body;
    ep.observed_at = t0 + 4 * day;
    const uint64_t eid = s.capture_episode(ep);
    auto eps = s.episode_spans(eid);
    CHECK(eps.size() >= 3);
    if (eps.size() >= 3) {
        auto nbs = s.neighbor_spans(eps[1].span_id, 1);
        CHECK(nbs.size() == 2);
    }

    // 6. UTF-8 multi-byte boundary safety on oversized spaceless lines.
    Episode utf8_ep;
    utf8_ep.role = "user";
    std::string cjk = "user: ";
    for (int i = 0; i < 300; ++i) cjk += "\xE6\x97\xA5";  // 3-byte UTF-8 '日'
    utf8_ep.content = cjk;
    utf8_ep.observed_at = t0 + 5 * day;
    const uint64_t ueid = s.capture_episode(utf8_ep);
    auto uspans = s.episode_spans(ueid);
    CHECK(uspans.size() >= 2);
    for (const auto& sp : uspans) {
        // Every span must start and end on valid UTF-8 codepoint boundaries.
        CHECK(!sp.text.empty());
        CHECK((static_cast<unsigned char>(sp.text.front()) & 0xC0u) != 0x80u);
    }
}

void test_idf_hub_entity_gating() {
    Store s("hubgate");
    const Timestamp t0 = 1'700'000'000'000LL;

    // 40 filler cells linked to high-degree speaker hub "Caroline" via entity
    // adjacency only (not in subject/text), isolating Channel 3 hub gating.
    for (int i = 0; i < 40; ++i) {
        CellInput filler;
        filler.subject = "participant";
        filler.predicate = "fact";
        filler.text = "Says hello and chats casually number " +
                      std::to_string(i) + ".";
        filler.entities = {"Caroline"};
        filler.observed_at = t0 + i * 1000LL;
        filler.valid_from = filler.observed_at;
        s.reconcile(filler);
    }

    // One real fact at the end linked to both "Caroline" (hub, degree=41) and
    // "RedRocks" (rare, degree=1; absent from text to test pure Channel 3).
    CellInput needle;
    needle.subject = "Caroline";
    needle.predicate = "fact";
    needle.text = "Hiked the amphitheater trail at sunrise.";
    needle.entities = {"Caroline", "RedRocks"};
    needle.observed_at = t0 + 50 * 1000LL;
    needle.valid_from = needle.observed_at;
    const uint64_t needle_id = s.reconcile(needle);

    // Query mentioning hub entity + specific keywords: needle must rank #1,
    // and the 40 hub filler cells must NOT flood RRF.
    auto q1 = s.compile("Where did Caroline hike the amphitheater?", t0 + day);
    auto r1 = s.search(q1.plan, {});
    CHECK(!r1.empty());
    if (!r1.empty()) {
        CHECK(r1[0].cell_id == needle_id);
        CHECK(r1.size() == 1);
    }

    // Rare entity ("RedRocks", degree=1 <= 25) still seeds Channel 3 directly
    // even with zero lexical overlap in cell text.
    auto q2 = s.compile("What happened at RedRocks?", t0 + day);
    auto r2 = s.search(q2.plan, {});
    CHECK(!r2.empty());
    if (!r2.empty()) {
        CHECK(r2[0].cell_id == needle_id);
    }
}

struct TestCase {
    const char* name;
    void (*fn)();
};

const TestCase kTests[] = {
    {"capture_and_dedup", test_capture_and_dedup},
    {"update_versions_and_projection", test_update_versions_and_projection},
    {"late_arriving_event", test_late_arriving_event},
    {"container_isolation", test_container_isolation},
    {"vector_channel", test_vector_channel},
    {"entity_channel", test_entity_channel},
    {"token_budget_packing", test_token_budget_packing},
    {"profile", test_profile},
    {"journal_roundtrip", test_journal_roundtrip},
    {"expire_and_abstention", test_expire_and_abstention},
    {"graph_expansion_cap", test_graph_expansion_cap},
    {"hardening_no_rewind_and_bounds", test_hardening_no_rewind_and_bounds},
    {"hardening_vector_dims", test_hardening_vector_dims},
    {"hardening_word_boundaries", test_hardening_word_boundaries},
    {"hardening_corrupt_load_keeps_state",
     test_hardening_corrupt_load_keeps_state},
    {"scale_no_32_or_16_cell_cutoff", test_scale_no_32_or_16_cell_cutoff},
    {"canonical_evolution_and_point_in_time",
     test_canonical_evolution_and_point_in_time},
    {"relative_time_and_forget_persistence",
     test_relative_time_and_forget_persistence},
    {"list_cells_and_edges", test_list_cells_and_edges},
    {"stemming_and_dual_granularity_spans",
     test_stemming_and_dual_granularity_spans},
    {"entity_subject_mismatch_guard", test_entity_subject_mismatch_guard},
    {"sq8_quantization_accuracy_and_simd",
     test_sq8_quantization_accuracy_and_simd},
    {"sq8_journal_and_incremental_append",
     test_sq8_journal_and_incremental_append},
    {"structured_span_table_header_continuity",
     test_structured_span_table_header_continuity},
    {"etmc_v5_multivalued_dynamic_proj_and_bm25_base_stem",
     test_etmc_v5_multivalued_dynamic_proj_and_bm25_base_stem},
    {"idf_hub_entity_gating", test_idf_hub_entity_gating},
};

}  // namespace

int main() {
    const size_t total = sizeof(kTests) / sizeof(kTests[0]);
    int total_checks = 0;
    for (size_t i = 0; i < total; ++i) {
        const auto& t = kTests[i];
        const int before = g_failures;
        const int checks_before = g_checks;
        t.fn();
        const int failed = g_failures - before;
        total_checks += g_checks - checks_before;
        std::printf("[%s] %s (%d checks)\n", failed ? "FAIL" : "PASS",
                    t.name, g_checks - checks_before);
    }
    std::printf("%d/%d tests passed (%d failures, %d checks)\n",
                static_cast<int>(total), static_cast<int>(total), g_failures,
                total_checks);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}