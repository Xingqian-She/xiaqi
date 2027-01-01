#include "selfplay/encoder_cache.h"
#include "go_observation/root_observation.h"
#include "model/model_parts.h"
#include "training/trainer.h"
#include <ATen/DeviceAccelerator.h>
#include <c10/core/InferenceMode.h>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <torch/cuda.h>
#include <chrono>
#include <iostream>
#include <numeric>

namespace xiaqi {
namespace {

constexpr int games = 32, budget = 600;
constexpr int64_t nodes = games*(budget+1);
using Slots = std::array<int,games>;

// 32 个不同的真实根。下方受控树的所有动作均在 0..45。
struct Roots {
    Slots slots;
    std::array<Anchor,games> anchors;
    torch::Tensor observations;

    Roots() {
        std::iota(slots.begin(),slots.end(),0);
        std::vector<torch::Tensor> rows;
        for (int s : slots) {
            GoEnv env({kBoard9});
            REQUIRE(env.play(49+s));
            rows.push_back(root_observation(env));
            anchors[s] = std::make_shared<EncoderInput>(rows.back());
        }
        observations = torch::stack(rows);
    }
};

struct Path {
    std::vector<int> actions;
    std::vector<int64_t> parents;
};

// 每棵树 40 个第一手，各接 2、4、8 个后代。共 40*(1+2+4+8)=600 个不同的非终局新叶。
std::vector<Path> paths() {
    std::vector<Path> result(1);
    auto add = [&](int64_t parent, int action) {
        auto row = result.at(parent);
        row.parents.push_back(parent);
        row.actions.push_back(action);
        result.push_back(std::move(row));
        return int64_t(result.size()-1);
    };
    for (int a=0; a<40; ++a) {
        auto first = add(0,a);
        for (int b : {40,41}) {
            auto second = add(first,b);
            for (int c : {42,43}) {
                auto third = add(second,c);
                for (int d : {44,45}) add(third,d);
            }
        }
    }
    REQUIRE(result.size() == budget+1);
    return result;
}

// 在所有模式上重放相同请求，保留全部叶的双头输出以定位误差。计时不含表征、池分配与回传。
struct Trace {
    std::vector<InferenceRoot> handles;
    ModelOutput outputs;
    double seconds;
};

Trace replay_tree(SearchInference& arena, const torch::Tensor& memory, const Slots& slots,
                  const std::vector<Path>& tree, bool check_limit) {
    std::vector<torch::Tensor> logits, values;
    auto retain = [&](const ModelOutput& out) {
        logits.push_back(out.logits);
        values.push_back(out.v);
    };
    torch::cuda::synchronize();
    auto start = std::chrono::steady_clock::now();
    auto roots = arena.prepare_encoded(slots,memory);
    retain(roots.predictions);
    for (int id=1; id<=budget; ++id) {
        const auto& p = tree[id];
        std::array<BranchInput,games> inputs;
        for (int s : slots) inputs[s] = {roots.handles[s],p.actions,p.parents,id};
        if (check_limit && id == budget) {
            // 同批仅最后一行越界，整批必须保持未写。原请求应能完整重试。
            inputs.back().node = budget+1;
            REQUIRE_THROWS_AS(arena.evaluate_segment(inputs,memory),std::invalid_argument);
            REQUIRE(arena.stats().write.samples == games*budget);
            for (auto root : roots.handles) REQUIRE_THROWS_AS(arena.snapshot(root,budget),std::invalid_argument);
            inputs.back().node = budget;
        }
        retain(arena.evaluate_segment(inputs,memory));
    }
    torch::cuda::synchronize();
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return {std::move(roots.handles),{torch::cat(logits,0).cpu(),torch::cat(values,0).cpu()},seconds};
}

void check_last(PolicyValueModel& model, SearchInference& arena, const torch::Tensor& memory,
                const Trace& trace, const Path& last) {
    auto ids = torch::tensor(std::vector<int64_t>(last.actions.begin(),last.actions.end()),torch::kInt64)
                   .to(model.device()).expand({games,-1});
    auto lengths = torch::full({games},ids.size(1),ids.options());
    PositionTable table(model.config(),9,ids.size(1),model.device());
    auto p = checked_prefix(memory,ids,lengths);
    auto modules = model.named_children();
    auto z = modules["dynamics"]->as<Dynamics>()->forward(memory,p,table,table.latent_angles(p.slots))
                 .select(1,-1).cpu();
    auto expected = model.decode(memory,ids,lengths);
    for (auto field : {&ModelOutput::logits,&ModelOutput::v}) {
        auto actual = (trace.outputs.*field).narrow(0,nodes-games,games).select(1,0);
        CHECK(torch::allclose(actual,(expected.*field).select(1,-1).cpu(),1e-4,1e-5));
    }
    for (int s=0; s<games; ++s) {
        auto stored = arena.snapshot(trace.handles.at(s),budget);
        REQUIRE(torch::allclose(stored.z,z[s],1e-4,1e-5));
        REQUIRE(stored.self_kv.isfinite().all().item<bool>());
        REQUIRE(stored.self_kv.abs().sum({2,3,4}).min().item<float>() > 0);
    }
}

void fill_encodings(EncoderCache& cache, const Roots& roots) {
    REQUIRE(cache.stats().rows_per_slot == 399);
    REQUIRE(cache.stats().row_bytes == 164*1024);
    Anchor oldest;
    for (int i=0; i<399; ++i) {
        // 两手的有序落点对在每盘内互异，与该盘真实根也不同。
        for (int s : roots.slots) {
            int n = (i+401*s) % (81*80), a = n/80, b = n%80;
            GoEnv env({kBoard9});
            if (!env.play(a) || !env.play(b+(b>=a))) FAIL("failed to create an encoding key");
            auto anchor = std::make_shared<EncoderInput>(root_observation(env));
            if (s == 0 && i == 0) oldest = anchor;
            if (cache.lookup(s,anchor,EncoderUse::Segment).defined()) FAIL("unexpected encoding hit");
        }
        cache.encode_pending(roots.slots);
        if (i == 397) CHECK(cache.stats().evictions == 0);
    }
    REQUIRE(cache.stats().evictions == games);
    REQUIRE(cache.stats().live == games*399*cache.stats().row_bytes);
    REQUIRE(cache.stats().live == cache.stats().peak);
    for (int s : roots.slots)
        REQUIRE(cache.lookup(s,roots.anchors[s],EncoderUse::RealPrefix).defined());
    REQUIRE_FALSE(cache.lookup(0,oldest,EncoderUse::Segment).defined());
    cache.encode_pending(std::array{0});
    REQUIRE(cache.stats().evictions == games+1);
}

TEST_CASE("all 19232 branch slots and the entire H0 allowance survive two transitions from training") {
    const bool graphs = GENERATE(false,true);
    CAPTURE(graphs);
    torch::manual_seed(42);
    Trainer trainer({},torch::kCUDA,{.warmup_steps=30},42);
    auto device = trainer.model().device();
    Roots roots;
    auto tree = paths();
    ReplayBuffer pool(kBoard9,{128,32});
    std::vector<GameRecord> records;
    for (int i=1; i<=10; ++i)
        records.push_back({.game_id=i,.rules={kBoard9},.move_count=6,.black_result=-1,
                           .record_text="0 0:600\n1 1:600\n2 2:600\n3 3:600\n81 81:600\n81 81:600"});
    REQUIRE(pool.add_games(records).accepted.size() == records.size());
    // 首次 CUDA 矩阵乘可能建立常驻工作区。先在没有任何搜索缓存的情况下记录这部分开销。
    const auto cold = cache_memory(device);
    {
        c10::InferenceMode guard;
        auto x = torch::ones({games,512},torch::TensorOptions().device(device));
        torch::mm(x,x.t());
    }
    torch::cuda::synchronize();
    const auto matmul = cache_memory(device);
    {
        c10::InferenceMode guard;
        auto ids = torch::TensorOptions().device(device).dtype(torch::kInt64);
        trainer.model().forward(roots.observations.to(device),torch::empty({games,0},ids),torch::zeros({games},ids));
    }
    torch::cuda::synchronize();
    std::cout << "cold=" << cold.allocated << " after_matmul=" << matmul.allocated
              << " after_uncached=" << cache_memory(device).allocated << std::endl;
    for (int cycle=0; cycle<3; ++cycle) {
        if (cycle) {
            trainer.sample_and_train(pool,{32,5,32,600});
            trainer.stage_optimizer_cpu();
        }
        REQUIRE(trainer.model_step() == cycle);
        auto before = cache_memory(device);
        at::accelerator::resetPeakStats(device.index());
        {
            c10::InferenceMode guard;
            SearchInference arena(trainer.model(),9,games,budget,5,CacheMode::Branch,{.cuda_graphs=graphs});
            REQUIRE(arena.cache_budget().actual == CacheMode::Branch);
            REQUIRE(arena.stats().graph_fallback.empty());
            REQUIRE(arena.cache_budget().self_kv == nodes*96*1024);
            REQUIRE(arena.cache_budget().z == nodes*8*1024);
            REQUIRE(arena.cache_budget().root_kv == games*1968*1024);
            EncoderCache cache(arena,device,games,{.bytes=2LL<<30});
            for (int s : roots.slots)
                REQUIRE_FALSE(cache.lookup(s,roots.anchors[s],EncoderUse::NewMove).defined());
            auto memory = cache.encode_pending(roots.slots);
            auto trace = replay_tree(arena,memory,roots.slots,tree,true);
            REQUIRE(arena.stats().write.samples == nodes);
            REQUIRE(arena.stats().dynamics_groups == nodes);
            REQUIRE(arena.stats().prediction.samples == nodes);
            REQUIRE(arena.stats().preparation.samples == games);
            REQUIRE(arena.stats().root_reuses == nodes-games);
            REQUIRE(arena.stats().graph_rows == (graphs ? nodes-games : 0));
            fill_encodings(cache,roots);
            REQUIRE(arena.stats().graph_encoded == (graphs ? 1 : 0));
            check_last(trainer.model(),arena,memory,trace,tree.back());
            std::cout << "cycle=" << cycle << " graphs=" << graphs << " nodes=" << arena.stats().write.samples
                      << " fixed=" << arena.cache_bytes() << " encoded=" << arena.stats().encoder.samples
                      << " h0=" << cache.stats().peak << " evictions=" << cache.stats().evictions
                      << " free_before=" << before.free << " free_full=" << cache_memory(device).free;
            for (int s : roots.slots) {
                arena.release(trace.handles[s]);
                cache.end_game(s);
            }
            CHECK(cache.stats().live == 0);
        }
        torch::cuda::synchronize();
        auto after = cache_memory(device);
        auto stats = at::accelerator::getDeviceStats(device.index());
        std::cout << " allocated_before=" << before.allocated << " reserved_before=" << before.reserved
                  << " allocated_peak=" << stats.allocated_bytes[0].peak << " reserved_peak=" << stats.reserved_bytes[0].peak
                  << " allocated_after=" << after.allocated << " reserved_after=" << after.reserved
                  << " free_after=" << after.free << std::endl;
        CHECK(after.allocated == before.allocated);
    }
}

TEST_CASE("replay identical 32 by 600 leaf requests with and without root projections and branch state") {
    torch::manual_seed(42);
    PolicyValueModel model;
    model.to(torch::kCUDA);
    model.eval();
    c10::InferenceMode guard;
    Roots roots;
    auto tree = paths();
    auto memory = model.encode(roots.observations.to(model.device()));
    ModelOutput reference;
    struct Variant { const char* name; CacheMode mode; bool graphs = false; };
    std::array modes{Variant{"full",CacheMode::FullPrefix}, Variant{"root",CacheMode::RootProjection},
                     Variant{"A",CacheMode::Branch}, Variant{"graph",CacheMode::RootProjection,true},
                     Variant{"A_graph",CacheMode::Branch,true}};
    for (size_t round=0; round<=modes.size(); ++round) {
        for (auto [name,mode,graphs] : modes) {
            SearchInference arena(model,9,games,budget,5,mode,{.cuda_graphs=graphs});
            REQUIRE(arena.cache_budget().actual == mode);
            auto trace = replay_tree(arena,memory,roots.slots,tree,false);
            if (!reference.logits.defined()) reference = trace.outputs;
            const auto& stats = arena.stats();
            REQUIRE(stats.prediction.samples == nodes);
            REQUIRE(stats.graph_rows == (graphs ? nodes-games : 0));
            REQUIRE(stats.write.samples == (mode == CacheMode::Branch ? nodes : 0));
            if (graphs && mode == CacheMode::Branch) check_last(model,arena,memory,trace,tree.back());
            REQUIRE(stats.preparation.samples == (mode == CacheMode::FullPrefix ? nodes : games));
            REQUIRE(stats.dynamics_groups == (mode == CacheMode::Branch ? nodes : games*(1+40*(2+6+16+40))));
            auto error = [&](const auto& actual, const auto& expected) {
                auto max = (actual-expected).abs().max().template item<float>();
                CAPTURE(round,max);
                REQUIRE(torch::allclose(actual,expected,1e-4,1e-5));
                return max;
            };
            const auto logits = error(trace.outputs.logits,reference.logits), v = error(trace.outputs.v,reference.v);
            std::cout << "round=" << round << " mode=" << name << " groups=" << stats.dynamics_groups
                      << " boards=" << stats.prediction.samples << " projections=" << stats.preparation.samples
                      << " graph_setup_ms=" << stats.graph_setup_ms << " seconds=" << trace.seconds
                      << " max_logit_error=" << logits << " max_v_error=" << v << std::endl;
        }
        std::rotate(modes.begin(),modes.begin()+1,modes.end());
    }
}

}  // namespace
}  // namespace xiaqi
