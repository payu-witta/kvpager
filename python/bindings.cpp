#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "kvpager/kvpager.h"

namespace py = pybind11;
using namespace kvpager;

namespace {

const char* name(Status s) {
  if (s == Status::Ok) return "ok";
  if (s == Status::OutOfMemory) return "oom";
  if (s == Status::TooLong) return "toolong";
  return "badseq";
}

class Pool {
 public:
  Pool(const Config& cfg, const std::string& arena, int device) {
    if (arena == "null") arena_ = make_null_arena(cfg.pool_bytes);
    else if (arena == "host") arena_ = make_host_arena(cfg.pool_bytes);
    else if (arena == "cuda") arena_ = make_cuda_arena(cfg.pool_bytes, device);
    else throw std::invalid_argument("unknown arena " + arena);
    manager_ = make_manager(cfg, *arena_);
  }

  py::tuple create(uint32_t reserve) {
    SeqId id = 0;
    auto status = manager_->create(reserve, &id);
    return py::make_tuple(name(status), id);
  }

  py::tuple fork(SeqId parent, uint32_t reserve) {
    SeqId id = 0;
    auto status = manager_->fork(parent, reserve, &id);
    return py::make_tuple(name(status), id);
  }

  void kv(bool write, SeqId seq, uint32_t layer, uint32_t first, uint32_t count, uintptr_t k, uintptr_t v) {
    const auto& g = manager_->config().geom;
    auto view = manager_->view(seq);
    if (layer >= g.layers || uint64_t{first} + count > view.tokens) throw std::out_of_range("kv range outside the sequence");
    auto* keys = reinterpret_cast<void*>(k);
    auto* values = reinterpret_cast<void*>(v);
    if (write) arena_->write_kv(g, view, layer, first, count, keys, values);
    else arena_->read_kv(g, view, layer, first, count, keys, values);
  }

  py::dict stats() const {
    py::dict out;
    for_each_stat(manager_->stats(), [&](const char* key, uint64_t x) { out[key] = x; });
    return out;
  }

  Manager& manager() { return *manager_; }
  Arena& arena() { return *arena_; }

 private:
  std::unique_ptr<Arena> arena_;
  std::unique_ptr<Manager> manager_;
};

Policy parse_policy(const std::string& s) {
  for (auto p : {Policy::ContigReserve, Policy::ContigRealloc, Policy::Paged, Policy::PagedPrefix, Policy::PagedCow, Policy::PagedPrefixCow})
    if (to_string(p) == s) return p;
  throw std::invalid_argument("unknown policy " + s);
}

}

PYBIND11_MODULE(kvpager_native, m) {
  py::class_<Pool>(m, "Pool")
      .def(py::init([](uint32_t layers, uint32_t kv_heads, uint32_t head_dim, uint64_t pool_bytes, const std::string& policy, uint32_t block_tokens, uint32_t dtype_bytes, uint32_t max_seq_tokens, bool keep_cached, const std::string& arena, int device) {
             Config c;
             c.geom = {layers, kv_heads, head_dim, dtype_bytes, block_tokens};
             c.policy = parse_policy(policy);
             c.pool_bytes = pool_bytes;
             c.max_seq_tokens = max_seq_tokens;
             c.keep_cached = keep_cached;
             return std::make_unique<Pool>(c, arena, device);
           }),
           py::kw_only(), py::arg("layers"), py::arg("kv_heads"), py::arg("head_dim"), py::arg("pool_bytes"), py::arg("policy") = "kvpager", py::arg("block_tokens") = 16, py::arg("dtype_bytes") = 2, py::arg("max_seq_tokens") = 0, py::arg("keep_cached") = true, py::arg("arena") = "cuda", py::arg("device") = 0)
      .def("create", &Pool::create, py::arg("reserve") = 0)
      .def("fork", &Pool::fork, py::arg("parent"), py::arg("reserve") = 0)
      .def("release", [](Pool& p, SeqId seq) { return name(p.manager().release(seq)); })
      .def("match_prefix", [](Pool& p, SeqId seq, const std::vector<Token>& toks) { return p.manager().match_prefix(seq, toks); })
      .def("append", [](Pool& p, SeqId seq, const std::vector<Token>& toks, bool seal) { return name(p.manager().append(seq, toks, seal)); }, py::arg("seq"), py::arg("toks"), py::arg("seal"))
      .def("seal", [](Pool& p, SeqId seq) { return name(p.manager().seal(seq)); })
      .def("pages", [](Pool& p, SeqId seq) {
        auto v = p.manager().view(seq);
        return std::vector<PageId>(v.pages.begin(), v.pages.end());
      })
      .def("length", [](Pool& p, SeqId seq) { return p.manager().view(seq).tokens; })
      .def("write_kv", [](Pool& p, SeqId seq, uint32_t layer, uint32_t first, uint32_t count, uintptr_t k, uintptr_t v) { p.kv(true, seq, layer, first, count, k, v); })
      .def("read_kv", [](Pool& p, SeqId seq, uint32_t layer, uint32_t first, uint32_t count, uintptr_t k, uintptr_t v) { p.kv(false, seq, layer, first, count, k, v); })
      .def("stats", &Pool::stats)
      .def("sync", [](Pool& p) { p.arena().sync(); })
      .def("data_ptr", [](Pool& p) { return reinterpret_cast<uintptr_t>(p.arena().data()); });
}
