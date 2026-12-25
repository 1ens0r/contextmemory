// ContextMemory core — nanobind Python bindings.
//
// Bound surface: Store with capture (episodes), reconcile (cells), state
// projections, query compilation, deterministic search, token-budget evidence
// packing, profiles, and snapshot persistence. The LLM orchestration never
// touches the core directly; it produces CellInput and consumes SearchResult /
// EvidencePack.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <string>
#include <vector>

#include "cmcore/store.hpp"

namespace nb = nanobind;
using namespace cmcore;

namespace {

nb::dict result_dict(const SearchResult& r) {
    nb::dict d;
    d["cell_id"] = r.cell_id;
    d["text"] = r.text;
    d["subject"] = r.subject;
    d["predicate"] = r.predicate;
    d["object"] = r.object;
    d["score"] = r.score;
    d["kind"] = static_cast<int>(r.kind);
    d["status"] = static_cast<int>(r.status);
    d["confidence"] = r.confidence;
    d["salience"] = r.salience;
    d["access_heat"] = r.access_heat;
    d["observed_at"] = r.observed_at;
    d["valid_from"] = r.valid_from;
    d["valid_until"] = r.valid_until;
    d["root_id"] = r.root_id;
    d["parent_id"] = r.parent_id;
    d["source_ref"] = r.source_ref;
    d["tags"] = r.tags;
    d["projection_hit"] = r.projection_hit;
    return d;
}

nb::list results_list(const std::vector<SearchResult>& results) {
    nb::list out;
    for (const auto& r : results) out.append(result_dict(r));
    return out;
}

nb::dict span_dict(const SpanResult& s) {
    nb::dict d;
    d["span_id"] = s.span_id;
    d["episode_id"] = s.episode_id;
    d["session_id"] = s.session_id;
    d["role"] = s.role;
    d["text"] = s.text;
    d["score"] = s.score;
    d["observed_at"] = s.observed_at;
    return d;
}

nb::list spans_list(const std::vector<SpanResult>& spans) {
    nb::list out;
    for (const auto& s : spans) out.append(span_dict(s));
    return out;
}

SearchResult result_from_dict(const nb::dict& d) {
    SearchResult r;
    r.cell_id = nb::cast<uint64_t>(d["cell_id"]);
    r.text = nb::cast<std::string>(d["text"]);
    r.subject = nb::cast<std::string>(d["subject"]);
    r.predicate = nb::cast<std::string>(d["predicate"]);
    r.object = nb::cast<std::string>(d["object"]);
    r.score = nb::cast<float>(d["score"]);
    int kind = nb::cast<int>(d["kind"]);
    int status = nb::cast<int>(d["status"]);
    if (kind < 0 || kind > 4)
        throw nb::value_error("invalid cell kind (expected 0-4)");
    if (status < 0 || status > 4)
        throw nb::value_error("invalid cell status (expected 0-4)");
    r.kind = static_cast<CellKind>(kind);
    r.status = static_cast<CellStatus>(status);
    r.confidence = nb::cast<float>(d["confidence"]);
    r.salience = nb::cast<float>(d["salience"]);
    r.access_heat = nb::cast<uint32_t>(d["access_heat"]);
    // observed_at is new in the hardened core; old callers (cached dicts)
    // may not carry it — default to 0 rather than KeyError.
    r.observed_at =
        d.contains("observed_at") ? nb::cast<int64_t>(d["observed_at"]) : 0;
    r.valid_from = nb::cast<int64_t>(d["valid_from"]);
    r.valid_until = nb::cast<int64_t>(d["valid_until"]);
    r.root_id = nb::cast<uint64_t>(d["root_id"]);
    r.parent_id = nb::cast<uint64_t>(d["parent_id"]);
    r.source_ref = nb::cast<std::string>(d["source_ref"]);
    r.tags = nb::cast<std::vector<std::string>>(d["tags"]);
    r.projection_hit = nb::cast<bool>(d["projection_hit"]);
    return r;
}

nb::dict compiled_dict(const CompiledQuery& cq) {
    nb::dict d;
    d["time_mode"] = static_cast<int>(cq.plan.time_mode);
    d["time_start"] = cq.plan.time_start;
    d["time_end"] = cq.plan.time_end;
    d["query_at"] = cq.plan.query_at;
    d["entity_seeds"] = cq.plan.entity_seeds;
    d["relation_mode"] = static_cast<int>(cq.plan.relation_mode);
    d["kind_mask"] = cq.plan.kind_mask;
    d["tags"] = cq.plan.tags;
    d["candidate_cap"] = cq.plan.candidate_cap;
    d["expansion_cap"] = cq.plan.expansion_cap;
    d["token_budget"] = cq.plan.token_budget;
    d["fallback"] = cq.plan.fallback;
    d["subject_hint"] = cq.plan.subject_hint;
    d["predicate_hint"] = cq.plan.predicate_hint;
    d["text"] = cq.plan.text;
    nb::dict tr;
    tr["candidates_seen"] = cq.trace.candidates_seen;
    tr["lexical_hits"] = cq.trace.lexical_hits;
    tr["dense_hits"] = cq.trace.dense_hits;
    tr["entity_hits"] = cq.trace.entity_hits;
    tr["projection_hits"] = cq.trace.projection_hits;
    tr["routed_by_projection"] = cq.trace.routed_by_projection;
    tr["used_fallback"] = cq.trace.used_fallback;
    tr["time_mode"] = static_cast<int>(cq.trace.time_mode);
    tr["relation_mode"] = static_cast<int>(cq.trace.relation_mode);
    d["trace"] = tr;
    return d;
}

nb::dict pack_dict(const EvidencePack& p) {
    nb::dict d;
    nb::list items;
    for (const auto& item : p.items) {
        nb::dict id;
        id["cell"] = result_dict(item.cell);
        id["covers_current"] = item.covers_current;
        id["covers_historical"] = item.covers_historical;
        id["covers_relation"] = item.covers_relation;
        items.append(id);
    }
    d["items"] = items;
    d["tokens"] = p.tokens;
    d["budget"] = p.budget;
    d["sufficient"] = p.sufficient;
    d["used_fallback"] = p.used_fallback;
    return d;
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "ContextMemory core engine (C++)";

    nb::class_<Store>(m, "Store")
        .def(nb::init<std::string>(), nb::arg("container_tag") = std::string(),
             "Create a store scoped to a container tag.")

        // --- capture ---
        .def("capture_episode",
             [](Store& s, const std::string& role, const std::string& content,
                int64_t observed_at, uint64_t session_id) {
                 Episode e;
                 e.role = role;
                 e.content = content;
                 e.observed_at = observed_at;
                 e.session_id = session_id;
                 return s.capture_episode(e);
             },
             nb::arg("role"), nb::arg("content"),
             nb::arg("observed_at") = 0, nb::arg("session_id") = 0,
             "Append an immutable episode; returns its id.")

        // --- reconcile ---
        .def("reconcile",
             [](Store& s, const std::string& subject,
                const std::string& predicate, const std::string& object,
                const std::string& text, int kind, int64_t observed_at,
                int64_t valid_from, float confidence, float salience,
                const std::string& source_ref, uint32_t source_begin,
                uint32_t source_end, const std::vector<std::string>& tags,
                const std::vector<std::string>& entities) {
                 if (kind < 0 || kind > 4)
                     throw nb::value_error(
                         "invalid cell kind (expected 0-4)");
                 CellInput in;
                 in.subject = subject;
                 in.predicate = predicate;
                 in.object = object;
                 in.text = text;
                 in.kind = static_cast<CellKind>(kind);
                 in.observed_at = observed_at;
                 in.valid_from = valid_from;
                 in.confidence = confidence;
                 in.salience = salience;
                 in.source_ref = source_ref;
                 in.source_begin = source_begin;
                 in.source_end = source_end;
                 in.tags = tags;
                 in.entities = entities;
                 return s.reconcile(in);
             },
             nb::arg("subject") = std::string(),
             nb::arg("predicate") = std::string(),
             nb::arg("object") = std::string(), nb::arg("text"),
             nb::arg("kind") = 0, nb::arg("observed_at") = 0,
             nb::arg("valid_from") = 0, nb::arg("confidence") = 1.0f,
             nb::arg("salience") = 0.5f,
             nb::arg("source_ref") = std::string(),
             nb::arg("source_begin") = 0u, nb::arg("source_end") = 0u,
             nb::arg("tags") = std::vector<std::string>(),
             nb::arg("entities") = std::vector<std::string>(),
             "Reconcile a cell (dedup / version / project); returns cell id.")

        // --- projections ---
        .def("projection",
             [](const Store& s, const std::string& subject,
                const std::string& predicate) -> nb::object {
                 const StateProjection* p = s.projection(subject, predicate);
                 if (!p) {
                     return nb::cast(nb::none());
                 }
                 nb::dict d;
                 d["subject"] = p->subject;
                 d["predicate"] = p->predicate;
                 d["active_cell"] = p->active_cell;
                 d["root_id"] = p->root_id;
                 d["version_count"] = p->version_count;
                 d["updated_at"] = p->updated_at;
                 return d;
             },
             nb::arg("subject"), nb::arg("predicate"),
             "Current state projection, or None.")
        .def("bump_access", &Store::bump_access, nb::arg("cell_id"))
        .def("forget", &Store::forget, nb::arg("cell_id"),
             "Mark a cell Forgotten (excluded from active retrieval).")
        .def("add_embedding",
             [](Store& s, uint64_t cell_id, const std::vector<float>& vec) {
                 s.add_embedding(cell_id, vec);
             },
             nb::arg("cell_id"), nb::arg("vector"))
        .def("add_span_embedding",
             [](Store& s, uint64_t span_id, const std::vector<float>& vec) {
                 s.add_span_embedding(span_id, vec);
             },
             nb::arg("span_id"), nb::arg("vector"))
        .def("episode_spans",
             [](const Store& s, uint64_t episode_id) {
                 return spans_list(s.episode_spans(episode_id));
             },
             nb::arg("episode_id"),
             "Verbatim EpisodeSpans indexed for an episode.")
        .def("neighbor_spans",
             [](const Store& s, uint64_t span_id, int radius) {
                 return spans_list(s.neighbor_spans(span_id, radius));
             },
             nb::arg("span_id"), nb::arg("radius") = 1,
             "Adjacent EpisodeSpans within +/-radius inside the same episode.")
        .def("get_cell",
             [](const Store& s, uint64_t cell_id) -> nb::object {
                 const MemoryCell* c = s.cell(cell_id);
                 if (!c) return nb::cast(nb::none());
                 SearchResult r;
                 r.cell_id = c->id;
                 r.text = c->text;
                 r.subject = c->subject;
                 r.predicate = c->predicate;
                 r.object = c->object;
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
                 return result_dict(r);
             },
             nb::arg("cell_id"),
             "O(1) lookup of a single MemoryCell by id, or None.")
        .def("search_spans",
             [](const Store& s, const std::string& text, int time_mode,
                int64_t time_start, int64_t time_end, uint32_t candidate_cap,
                const std::string& subject_hint,
                const std::string& predicate_hint,
                const std::vector<float>& query_vec, size_t top_k,
                int64_t query_at) {
                 if (time_mode < 0 || time_mode > 4)
                     throw nb::value_error("invalid time_mode (expected 0-4)");
                 QueryPlan plan;
                 plan.text = text;
                 plan.time_mode = static_cast<TimeMode>(time_mode);
                 plan.time_start = time_start;
                 plan.time_end = time_end;
                 plan.query_at = query_at > 0 ? query_at : kNever;
                 plan.candidate_cap = candidate_cap;
                 plan.subject_hint = subject_hint;
                 plan.predicate_hint = predicate_hint;
                 return spans_list(s.search_spans(plan, query_vec, top_k));
             },
             nb::arg("text"), nb::arg("time_mode") = 4,
             nb::arg("time_start") = 0, nb::arg("time_end") = 0,
             nb::arg("candidate_cap") = 16u,
             nb::arg("subject_hint") = std::string(),
             nb::arg("predicate_hint") = std::string(),
             nb::arg("query_vec") = std::vector<float>(),
             nb::arg("top_k") = size_t{6},
             nb::arg("query_at") = int64_t{0},
             "Dual-granularity Tier-2 search over verbatim EpisodeSpans.")
        .def("link",
             [](Store& s, int edge_type, uint64_t from_id, uint64_t to_id,
                int64_t at) {
                 if (edge_type < 0 || edge_type > 4)
                     throw nb::value_error("invalid edge_type (expected 0-4)");
                 s.link(static_cast<EdgeType>(edge_type), from_id, to_id, at);
             },
             nb::arg("edge_type"), nb::arg("from_id"), nb::arg("to_id"),
             nb::arg("at") = 0,
             "Add a typed edge between two cells.")
        .def("list_cells",
             [](const Store& s, size_t limit, bool include_inactive) {
                 return results_list(s.list_cells(limit, include_inactive));
             },
             nb::arg("limit") = size_t{500},
             nb::arg("include_inactive") = false,
             "List cells in this container.")
        .def("list_edges",
             [](const Store& s, size_t limit) {
                 nb::list out;
                 for (const auto& e : s.list_edges(limit)) {
                     nb::dict d;
                     d["id"] = e.id;
                     d["type"] = static_cast<int>(e.type);
                     d["from_id"] = e.from_id;
                     d["to_id"] = e.to_id;
                     d["created_at"] = e.created_at;
                     out.append(d);
                 }
                 return out;
             },
             nb::arg("limit") = size_t{2000},
             "List active edges in this container.")
        .def("timeline",
             [](const Store& s, const std::string& subject,
                const std::string& predicate) {
                 return results_list(s.timeline(subject, predicate));
             },
             nb::arg("subject"), nb::arg("predicate"),
             "Version history for (subject, predicate), newest first.")
        .def("similar_cells",
             [](const Store& s, const std::vector<float>& vec, size_t top_k) {
                 nb::list out;
                 for (const auto& [cid, sim] : s.similar_cells(vec, top_k)) {
                     nb::dict d;
                     d["cell_id"] = cid;
                     d["similarity"] = sim;
                     out.append(d);
                 }
                 return out;
             },
             nb::arg("vector"), nb::arg("top_k") = size_t{5},
             "Top-k active cells by cosine similarity.")

        // --- query compilation ---
        .def("compile",
             [](const Store& s, const std::string& question, int64_t at_time) {
                 return compiled_dict(s.compile(question, at_time));
             },
             nb::arg("question"), nb::arg("at_time") = 0,
             "Compile a query into a bounded plan + trace.")

        // --- read path ---
        .def("search",
             [](const Store& s, const std::string& text, int64_t at_time,
                int time_mode, int64_t time_start, int64_t time_end,
                const std::vector<std::string>& entity_seeds, int relation_mode,
                uint32_t kind_mask, const std::vector<std::string>& tags,
                uint32_t candidate_cap, uint32_t expansion_cap,
                size_t token_budget, bool fallback,
                const std::string& subject_hint,
                const std::string& predicate_hint,
                const std::vector<float>& query_vec) {
                 if (time_mode < 0 || time_mode > 4)
                     throw nb::value_error("invalid time_mode (expected 0-4)");
                 if (relation_mode < 0 || relation_mode > 3)
                     throw nb::value_error(
                         "invalid relation_mode (expected 0-3)");
                 QueryPlan plan;
                 plan.text = text;
                 plan.time_mode = static_cast<TimeMode>(time_mode);
                 plan.time_start = time_start;
                 plan.time_end = time_end;
                 plan.query_at = at_time > 0 ? at_time : kNever;
                 plan.entity_seeds = entity_seeds;
                 plan.relation_mode = static_cast<RelationMode>(relation_mode);
                 plan.kind_mask = kind_mask;
                 plan.tags = tags;
                 plan.candidate_cap = candidate_cap;
                 plan.expansion_cap = expansion_cap;
                 plan.token_budget = token_budget;
                 plan.fallback = fallback;
                 plan.subject_hint = subject_hint;
                 plan.predicate_hint = predicate_hint;
                 return results_list(s.search(plan, query_vec));
             },
             nb::arg("text"), nb::arg("at_time") = 0,
             nb::arg("time_mode") = 0, nb::arg("time_start") = 0,
             nb::arg("time_end") = 0,
             nb::arg("entity_seeds") = std::vector<std::string>(),
             nb::arg("relation_mode") = 0, nb::arg("kind_mask") = 0xFFFFFFFFu,
             nb::arg("tags") = std::vector<std::string>(),
             nb::arg("candidate_cap") = 32u, nb::arg("expansion_cap") = 1u,
             nb::arg("token_budget") = size_t{512},
             nb::arg("fallback") = true,
             nb::arg("subject_hint") = std::string(),
             nb::arg("predicate_hint") = std::string(),
             nb::arg("query_vec") = std::vector<float>(),
             "Deterministic search over a compiled plan.")
        .def("pack_hits",
             [](const Store& s, const std::vector<nb::dict>& hits,
                int64_t at_time, int time_mode, int64_t time_start,
                int64_t time_end, uint32_t candidate_cap,
                uint32_t expansion_cap, size_t token_budget, int relation_mode,
                const std::string& plan_text) {
                 if (time_mode < 0 || time_mode > 4)
                     throw nb::value_error("invalid time_mode (expected 0-4)");
                 if (relation_mode < 0 || relation_mode > 3)
                     throw nb::value_error(
                         "invalid relation_mode (expected 0-3)");
                 QueryPlan plan;
                 plan.text = plan_text;
                 plan.time_mode = static_cast<TimeMode>(time_mode);
                 plan.time_start = time_start;
                 plan.time_end = time_end;
                 plan.candidate_cap = candidate_cap;
                 plan.expansion_cap = expansion_cap;
                 plan.token_budget = token_budget;
                 plan.relation_mode = static_cast<RelationMode>(relation_mode);
                 std::vector<SearchResult> ranked;
                 ranked.reserve(hits.size());
                 for (const auto& d : hits) ranked.push_back(result_from_dict(d));
                 return pack_dict(s.pack(ranked, plan));
             },
             nb::arg("hits"), nb::arg("at_time") = 0,
             nb::arg("time_mode") = 0, nb::arg("time_start") = 0,
             nb::arg("time_end") = 0, nb::arg("candidate_cap") = 32u,
             nb::arg("expansion_cap") = 1u, nb::arg("token_budget") = size_t{512},
             nb::arg("relation_mode") = 0,
             nb::arg("plan_text") = std::string(),
             "Pack ranked hits into minimum-sufficient evidence.")
        .def("profile",
             [](const Store& s, int64_t at_time, uint32_t top_k) {
                 auto p = s.profile(at_time, top_k);
                 nb::dict out;
                 out["static_facts"] = results_list(p.static_facts);
                 out["dynamic_facts"] = results_list(p.dynamic_facts);
                 return out;
             },
             nb::arg("at_time") = 0, nb::arg("top_k") = 20)

        // --- persistence ---
        .def("save", &Store::save, nb::arg("path"))
        .def("save_incremental", &Store::save_incremental, nb::arg("path"))
        .def("load", &Store::load, nb::arg("path"))

        // --- introspection ---
        .def_prop_ro("cell_count", &Store::cell_count)
        .def_prop_ro("edge_count", &Store::edge_count)
        .def_prop_ro("entity_count", &Store::entity_count)
        .def_prop_ro("episode_count", &Store::episode_count)
        .def_prop_ro("span_count", &Store::span_count)
        .def_prop_ro("projection_count", &Store::projection_count)
        .def_prop_ro("memory_bytes", &Store::memory_bytes)
        .def_prop_ro("vector_memory_bytes", &Store::vector_memory_bytes)
        .def_prop_ro("simd_backend", &Store::simd_backend);
}