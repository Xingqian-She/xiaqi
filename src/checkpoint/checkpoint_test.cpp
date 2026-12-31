#include "checkpoint/checkpoint.h"
#include "checkpoint/test_directory.h"
#include "model/test_config.h"
#include <catch2/catch_test_macros.hpp>
#include <fstream>
#include <iterator>

namespace xiaqi {
namespace {
AdamWSnapshot initial_record(const PolicyValueModel& model) {
    AdamWSnapshot state;
    state.groups.emplace_back();
    for (const auto& p : model.named_parameters()) state.groups.front().names.push_back(p.key());
    return state;
}

TEST_CASE("weights are independently readable while resume verifies the training section") {
    test_checkpoint::Directory directory;
    auto path = directory.path / "checkpoints" / "state.pt";
    PolicyValueModel model(test_model::small());
    auto saved = write_checkpoint(path,model,0,initial_record(model));
    CHECK_NOTHROW(verify_checkpoint(saved,model.config()));
    auto loaded = read_checkpoint(path,model.config(),torch::kCPU);
    CHECK_THROWS_AS(read_checkpoint(path,model.config(),torch::kCPU,static_cast<LoadMode>(-1)),std::invalid_argument);
    REQUIRE(loaded.info == saved);
    REQUIRE(loaded.optimizer.has_value());
    CHECK(loaded.optimizer->moments.empty());
    auto parameters = loaded.model->named_parameters();
    for (const auto& p : model.named_parameters()) CHECK(torch::equal(p.value(), parameters[p.key()]));
    {
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekg(-1,std::ios::end);
        char byte = static_cast<char>(file.get() ^ 1);
        file.seekp(-1,std::ios::end);
        file.put(byte);
    }
    auto inference = read_checkpoint(path,model.config(),torch::kCPU,LoadMode::Weights);
    CHECK_FALSE(inference.optimizer);
    CHECK_FALSE(inference.model->is_training());
    CHECK_THROWS(verify_checkpoint(saved,model.config()));
    CHECK_THROWS(read_checkpoint(path,model.config(),torch::kCPU));
    auto other = model.config();
    other.depth_rope_base *= 2;
    CHECK_THROWS(read_checkpoint(path,other,torch::kCPU,LoadMode::Weights));
    std::filesystem::resize_file(path, 12);
    CHECK_THROWS(read_checkpoint(path,model.config(),torch::kCPU,LoadMode::Weights));
}

TEST_CASE("each latent model dimension belongs to the identity of full and exported checkpoints") {
    test_checkpoint::Directory directory;
    PolicyValueModel model(test_model::small());
    auto full = write_checkpoint(directory.path/"full.pt",model,0,initial_record(model));
    auto weights = write_weights(directory.path/"weights.pt",model,0,{});
    for (auto field : {&ModelConfig::representation_layers, &ModelConfig::dynamics_layers,
                       &ModelConfig::prediction_layers, &ModelConfig::latent_tokens, &ModelConfig::value_hidden_dim}) {
        auto other = model.config();
        ++(other.*field);
        CHECK_THROWS_AS(read_checkpoint(full.path,other,torch::kCPU),std::runtime_error);
        CHECK_THROWS_AS(read_checkpoint(weights.path,other,torch::kCPU,LoadMode::Weights),std::runtime_error);
    }
}

TEST_CASE("reusing a disk recovery point also checks its weights and version metadata") {
    test_checkpoint::Directory directory;
    auto path = directory.path / "latest.pt";
    PolicyValueModel model(test_model::small());
    auto saved = write_checkpoint(path,model,0,initial_record(model));
    // 模型段紧接在 1024 字节头之后。两种损坏分别发生在相互独立的区域。
    std::streamoff offset = 0;
    SECTION("weight section") { offset = 1024; }
    SECTION("snapshot header") { offset = 48; }
    {
        std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
        file.seekg(offset);
        char changed = static_cast<char>(file.get() ^ 1);
        file.seekp(offset);
        file.put(changed);
    }
    CHECK_THROWS(verify_checkpoint(saved,model.config()));
    CHECK_THROWS(read_checkpoint(path,model.config(),torch::kCPU,LoadMode::Weights));
    CHECK_THROWS(read_optimizer(saved,model));
}

TEST_CASE("exported weights carry model identity but cannot resume") {
    test_checkpoint::Directory directory;
    PolicyValueModel model(test_model::small());
    ModelOrigin origin{"experiment","digest"};
    auto saved = write_weights(directory.path/"weights.pt",model,10,origin);
    REQUIRE(saved.weights_only);
    CHECK_THROWS_AS(write_weights(saved.path,model,11,origin),std::system_error);
    CHECK(std::filesystem::hard_link_count(saved.path) == 1);
    CHECK(std::distance(std::filesystem::directory_iterator(directory.path), std::filesystem::directory_iterator{}) == 1);
    auto loaded = read_checkpoint(saved.path,model.config(),torch::kCPU,LoadMode::Weights);
    REQUIRE(loaded.info == saved);
    CHECK_THROWS(read_checkpoint(saved.path,model.config(),torch::kCPU));
}

TEST_CASE("snapshot validation checks stable parameter identity tensor shape and per-parameter steps") {
    PolicyValueModel model(test_model::small());
    auto snapshot = initial_record(model);
    auto& group = snapshot.groups.front();
    auto name = group.names.front();
    group.names.push_back(name);
    CHECK_THROWS_AS(validate_snapshot(snapshot,model,0),std::invalid_argument);
    group.names.pop_back();
    auto p = model.named_parameters()[name];
    snapshot.moments[name] = {1,torch::zeros_like(p),torch::zeros_like(p),{}};
    CHECK_THROWS_AS(validate_snapshot(snapshot,model,0),std::invalid_argument);
    CHECK_NOTHROW(validate_snapshot(snapshot,model,3));
    snapshot.moments[name].second = torch::ones({1});
    CHECK_THROWS_AS(validate_snapshot(snapshot,model,3),std::invalid_argument);
}
}  // namespace
}  // namespace xiaqi
