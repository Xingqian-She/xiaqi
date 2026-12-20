#include "replay_buffer/replay_buffer.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <set>

namespace xiaqi {
namespace {

// 从 A1 起依次落子，下一位执子方认输。用于构造不同 ID 和长度的完整小棋局。
GameRecord resignation(GameId id, int count, BoardSize size = kBoard9) {
    std::vector<RecordedMove> moves;
    for (int t = 0; t < count; ++t) {
        moves.push_back({t, {{t, 3}, {size.pass(), 1}}});
    }
    return {.game_id = id, .rules = {size}, .move_count = count, .black_result = count % 2 == 0 ? -1 : 1,
            .end_reason = EndReason::Resignation, .record_text = serialize_record_text(size, moves)};
}

void check_tensor(const torch::Tensor& tensor, torch::ScalarType type, std::vector<std::int64_t> shape) {
    CHECK(tensor.is_cpu());
    CHECK(tensor.is_contiguous());
    CHECK(tensor.scalar_type() == type);
    CHECK(tensor.sizes().vec() == shape);
}

TEST_CASE("interleaved pools retain and sample independently of other sizes and submission order") {
    constexpr BoardSize n13{13}, n19{19};
    const std::array specs{ReplayPoolSpec{kBoard9, {8, 4}}, ReplayPoolSpec{n13, {3, 2}}, ReplayPoolSpec{n19, {8, 4}}};
    const std::array games{resignation(1, 4), resignation(2, 2, n13), resignation(3, 2, n19),
                           resignation(4, 2, n13), resignation(5, 4), resignation(6, 0, n19)};
    ReplayPools pools(specs);
    ImportReport report;
    for (const auto& game : games) pools.add_game(game, report);
    REQUIRE(report.accepted == std::vector<GameId>{1, 2, 3, 4, 5, 6});
    const auto& small = pools.at(kBoard9);
    const auto& middle = pools.at(n13);
    const auto& large = pools.at(n19);
    CHECK((middle.retained_games() == std::vector<RetainedGame>{{2, 2}, {4, 2}}));
    CHECK((large.retained_games() == std::vector<RetainedGame>{{3, 2}, {6, 0}}));
    CHECK_FALSE(large.status().ready);
    std::mt19937_64 rng(42), same_rng = rng;
    CHECK_THROWS_AS(large.sample_batch(1, 1, rng), std::logic_error);
    const auto before = small.sample_batch(8, 1, rng, {.augment_symmetries = true});
    const auto newest = resignation(7, 3, n13);
    pools.add_game(newest, report);
    CHECK((middle.retained_games() == std::vector<RetainedGame>{{7, 3}}));
    CHECK(large.status().window_count == 2);
    CHECK_FALSE(large.status().ready);
    const auto after = small.sample_batch(8, 1, same_rng, {.augment_symmetries = true});
    CHECK(std::ranges::equal(after.starts, before.starts));
    CHECK(std::ranges::equal(after.symmetries, before.symmetries));
    const auto batch = middle.sample_batch(3, 1, rng);
    CHECK(batch.board_size == n13);
    check_tensor(batch.policy_target, torch::kFloat32, {3, 2, 170});
    const std::array expected{WindowStart{7, 0}, WindowStart{7, 1}, WindowStart{7, 2}};
    CHECK(std::ranges::is_permutation(batch.starts, expected));

    ReplayPools reversed(specs);
    ImportReport other;
    reversed.add_game(newest, other);
    for (auto it = games.rbegin(); it != games.rend(); ++it) reversed.add_game(*it, other);
    for (const auto& [size, config] : specs) {
        const auto& restored = reversed.at(size);
        CHECK(std::ranges::equal(restored.retained_games(), pools.at(size).retained_games()));
        CHECK(restored.status().ready == pools.at(size).status().ready);
        if (!restored.status().ready) continue;
        std::mt19937_64 a(11), b(11);
        const auto count = restored.status().window_count;
        CHECK(std::ranges::equal(restored.sample_batch(count, 1, a).starts, pools.at(size).sample_batch(count, 1, b).starts));
    }
}

TEST_CASE("a committed ID belongs to one configured pool even after eviction") {
    const BoardSize n13{13}, n19{19};
    const std::array specs{ReplayPoolSpec{kBoard9, {1, 1}}, ReplayPoolSpec{n13, {2, 2}}};
    ReplayPools pools(specs);
    CHECK_THROWS_AS(pools.at(n19), std::invalid_argument);
    ImportReport report;
    pools.add_game(resignation(1, 1, n19), report);
    pools.add_game(resignation(1, 1), report);
    pools.add_game(resignation(2, 1), report);
    pools.add_game(resignation(1, 1), report);
    pools.add_game(resignation(1, 1, n13), report);
    auto broken = resignation(3, 1, n13);
    broken.record_text = "169 169:0";
    pools.add_game(broken, report);
    pools.add_game(resignation(3, 2, n13), report);
    CHECK(report.accepted == std::vector<GameId>{1, 2, 3});
    CHECK(report.duplicates == std::vector<GameId>{1});
    REQUIRE(report.rejected.size() == 3);
    CHECK(report.rejected[0].field == "board_size");
    CHECK(report.rejected[1].field == "board_size");
    CHECK(report.rejected[2].line == 1);
    CHECK((pools.at(kBoard9).retained_games() == std::vector<RetainedGame>{{2, 1}}));
    CHECK((pools.at(n13).retained_games() == std::vector<RetainedGame>{{3, 2}}));
}

TEST_CASE("the 9x9 training pool rejects replayable larger games before registering their IDs") {
    ReplayBuffer pool(kBoard9, {.target_windows = 10, .min_train_windows = 1});
    for (int n : kBoardSides) {
        if (n == kBoard9.side()) continue;
        CAPTURE(n);
        auto record = resignation(n, 1);
        record.rules = {BoardSize{n}};
        REQUIRE(replay_game(record).board_size().side() == n);
        const auto before = pool.status();
        const auto rejected = pool.add_games(std::array{record});
        REQUIRE(rejected.rejected.size() == 1);
        CHECK(rejected.rejected.front().field == "board_size");
        CHECK(rejected.status.window_count == before.window_count);
        CHECK(rejected.status.game_count == before.game_count);
        const auto retry = pool.add_games(std::array{resignation(n, 1)});
        CHECK(retry.accepted == std::vector<GameId>{n});
    }
}

TEST_CASE("each pool checks sizes before deduplication and batches only its own windows") {
    for (int n : kBoardSides) {
        CAPTURE(n);
        const BoardSize size{n};
        ReplayBuffer pool(size, {3, 3});
        const int corner = n*n-1, pass = n*n;
        const std::array moves{RecordedMove{corner, {{corner,3}, {pass,1}}},
                               RecordedMove{pass, {{pass,2}}}, RecordedMove{pass, {}}};
        const GameRecord good{.game_id=1, .rules={size}, .move_count=3, .black_result=1,
                              .record_text=serialize_record_text(size, moves)};
        auto wrong = resignation(1, 1);
        if (n == 9) wrong.rules = {BoardSize{13}};
        auto added = pool.add_games(std::array{wrong, good, wrong, good});
        CHECK(added.accepted == std::vector<GameId>{1});
        CHECK(added.duplicates == std::vector<GameId>{1});
        REQUIRE(added.rejected.size() == 2);
        for (const auto& err : added.rejected) CHECK(err.field == "board_size");
        REQUIRE(added.status.window_count == 3);
        std::mt19937_64 rng(42);
        const auto batch = pool.sample_batch(3, 3, rng, {.augment_symmetries=true});
        CHECK(batch.board_size == size);
        check_tensor(batch.root_observation, torch::kFloat32, {3,18,n,n});
        check_tensor(batch.policy_target, torch::kFloat32, {3,4,pass+1});
        const auto replay = replay_game(good);
        for (int b = 0; b < 3; ++b) {
            const auto t = batch.starts[b].t;
            auto w = make_training_window(replay, t, 3, {.symmetry=batch.symmetries[b]});
            CHECK(torch::equal(batch.root_observation[b], w.root_observation));
            CHECK(torch::equal(batch.actions[b], w.actions));
            CHECK(torch::equal(batch.policy_target[b], w.policy_target));
            CHECK(torch::equal(batch.policy_mask[b], w.policy_mask));
            CHECK(torch::equal(batch.value_target[b], w.value_target));
            CHECK(torch::equal(batch.value_mask[b], w.value_mask));
            CHECK(batch.value_target[b][0].item<float>() == (t % 2 ? -1 : 1));
            CHECK(batch.value_target[b][3-t].item<float>() == -1);
        }
    }
}

TEST_CASE("mixed imports commit per game and rejected IDs can be retried") {
    ReplayBuffer pool(kBoard9, {.target_windows = 10, .min_train_windows = 3});
    auto illegal = resignation(12, 2);
    illegal.record_text = "0\n1 0:1";
    auto malformed = resignation(13, 2);
    malformed.record_text = "40\n81 81:0";
    auto wrong_result = resignation(15, 1);
    wrong_result.black_result = -1;
    const std::array records{resignation(11, 2), illegal, resignation(11, 2), malformed,
                             resignation(14, 0), wrong_result};
    const auto first = pool.add_games(records);
    CHECK(first.accepted == std::vector<GameId>{11, 14});
    CHECK(first.duplicates == std::vector<GameId>{11});
    REQUIRE(first.rejected.size() == 3);
    CHECK(first.rejected[0].game_id == 12);
    CHECK(first.rejected[0].field == "record_text");
    CHECK(first.rejected[0].line == 2);
    CHECK(first.rejected[0].reason.find("candidate 0") != std::string::npos);
    CHECK(first.rejected[1].game_id == 13);
    CHECK(first.rejected[1].line == 2);
    CHECK(first.rejected[2].game_id == 15);
    CHECK(first.rejected[2].field == "black_result");
    CHECK_FALSE(first.rejected[2].line);
    CHECK(first.status.game_count == 2);
    CHECK(first.status.window_count == 2);
    CHECK_FALSE(first.status.ready);
    const auto retry = pool.add_games(std::array{resignation(12, 2), malformed, resignation(13, 1)});
    CHECK(retry.accepted == std::vector<GameId>{12, 13});
    REQUIRE(retry.rejected.size() == 1);
    CHECK(retry.rejected[0].game_id == 13);
    CHECK(retry.status.game_count == 4);
    CHECK(retry.status.window_count == 5);
    CHECK(retry.status.ready);
    CHECK(pool.add_games(std::array{illegal}).duplicates == std::vector<GameId>{12});
    CHECK(pool.add_games({}).status.window_count == 5);
}

TEST_CASE("whole-game retention by ID is independent of submission order and page boundaries") {
    const std::array games{resignation(10, 4), resignation(20, 3), resignation(30, 3)};
    std::array order{0, 1, 2};
    do {
        CAPTURE(order[0], order[1], order[2]);
        ReplayBuffer pool(kBoard9, {.target_windows = 5, .min_train_windows = 1});
        for (int index : order) {
            REQUIRE(pool.add_games(std::span(games).subspan(index, 1)).accepted.size() == 1);
        }
        REQUIRE(pool.status().window_count == 6);
        REQUIRE(pool.status().game_count == 2);
        CHECK(pool.add_games(std::span(games).first(1)).duplicates == std::vector<GameId>{10});
        std::mt19937_64 rng(42);
        const auto batch = pool.sample_batch(6, 0, rng);
        std::set<std::pair<GameId, int>> roots;
        for (auto start : batch.starts) {
            roots.emplace(start.game_id, start.t);
        }
        const std::set<std::pair<GameId, int>> expected{{20, 0}, {20, 1}, {20, 2}, {30, 0}, {30, 1}, {30, 2}};
        CHECK(roots == expected);
        const auto larger = pool.add_games(std::array{resignation(40, 7)});
        CHECK(larger.status.game_count == 1);
        CHECK(larger.status.window_count == 7);
        CHECK(pool.add_games(games).duplicates == std::vector<GameId>{10, 20, 30});
    } while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("sampling every start aligns each tensor row with its game's deterministic window") {
    const std::array records{
        GameRecord{.game_id = 100, .rules = {kBoard9}, .move_count = 4, .black_result = -1,
                   .record_text = "40 40:70 31:30\n41 41:360 22:240\n81 81:90 31:10\n81"},
        resignation(101, 0), resignation(102, 1)};
    ReplayBuffer pool(kBoard9, {.target_windows = 12, .min_train_windows = 5});
    REQUIRE(pool.add_games(records).accepted.size() == 3);
    const auto example = replay_game(records[0]);
    const auto short_game = replay_game(records[2]);
    BatchSamplingOptions options;
    SECTION("fixed budget in original coordinates") {
        REQUIRE_FALSE(options.augment_symmetries);
        REQUIRE(options.min_policy_visits == 1);
    }
    SECTION("mixed budget and independent symmetries") {
        options = {.augment_symmetries = true, .min_policy_visits = 600};
    }
    std::mt19937_64 rng(123), repeat(123);
    const auto batch = pool.sample_batch(5, 3, rng, options);
    const auto same = pool.sample_batch(5, 3, repeat, options);
    CHECK(std::ranges::equal(batch.starts, same.starts));
    CHECK(std::ranges::equal(batch.symmetries, same.symmetries));
    REQUIRE(batch.symmetries.size() == 5);
    const std::set<BoardSymmetry> views(batch.symmetries.begin(), batch.symmetries.end());
    if (options.augment_symmetries) {
        CHECK(views.size() > 1);
    } else {
        CHECK(views.size() == 1);
        CHECK(views.contains(BoardSymmetry::Identity));
    }
    check_tensor(batch.root_observation, torch::kFloat32, {5, 18, 9, 9});
    check_tensor(batch.actions, torch::kInt64, {5, 3});
    check_tensor(batch.action_lengths, torch::kInt64, {5});
    check_tensor(batch.policy_target, torch::kFloat32, {5, 4, 82});
    check_tensor(batch.value_target, torch::kFloat32, {5, 4});
    check_tensor(batch.policy_mask, torch::kBool, {5, 4});
    check_tensor(batch.value_mask, torch::kBool, {5, 4});
    REQUIRE(batch.starts.size() == 5);
    std::set<std::pair<GameId, int>> roots;
    for (int b = 0; b < 5; ++b) {
        const auto [id, t] = batch.starts[b];
        CAPTURE(b, id, t);
        REQUIRE((id == 100 || id == 102));
        REQUIRE(roots.emplace(id, t).second);
        const auto expected = make_training_window(id == 100 ? example : short_game, t, 3,
            {.symmetry = batch.symmetries[b], .min_policy_visits = options.min_policy_visits});
        CHECK(torch::equal(batch.root_observation[b], expected.root_observation));
        CHECK(torch::equal(batch.actions[b], expected.actions));
        CHECK(batch.action_lengths[b].item<int>() == expected.action_length);
        CHECK(torch::equal(batch.policy_target[b], expected.policy_target));
        CHECK(torch::equal(batch.value_target[b], expected.value_target));
        CHECK(torch::equal(batch.policy_mask[b], expected.policy_mask));
        CHECK(torch::equal(batch.value_mask[b], expected.value_mask));
    }
    const std::set<std::pair<GameId, int>> all{{100, 0}, {100, 1}, {100, 2}, {100, 3}, {102, 0}};
    CHECK(roots == all);
}

TEST_CASE("the caller's seed reproduces a subset and batches survive eviction") {
    ReplayBuffer pool(kBoard9, {.target_windows = 5, .min_train_windows = 1});
    REQUIRE(pool.add_games(std::array{resignation(1, 2), resignation(2, 5)}).status.window_count == 5);
    std::mt19937_64 rng(511), repeat(511);
    const auto batch = pool.sample_batch(3, 0, rng);
    const auto same = pool.sample_batch(3, 0, repeat);
    CHECK(std::ranges::equal(batch.starts, same.starts));
    check_tensor(batch.actions, torch::kInt64, {3, 0});
    CHECK(batch.action_lengths.count_nonzero().item<int>() == 0);
    REQUIRE(pool.add_games(std::array{resignation(3, 5)}).status.game_count == 1);
    CHECK(batch.starts[0].game_id == 2);
    CHECK(torch::equal(batch.root_observation, same.root_observation));
    batch.root_observation.zero_();
    CHECK(same.root_observation.count_nonzero().item<int>() > 0);
}

TEST_CASE("short and long games give each individual start the same sampling weight") {
    ReplayBuffer pool(kBoard9, {.target_windows = 4, .min_train_windows = 1});
    REQUIRE(pool.add_games(std::array{resignation(10, 1), resignation(20, 3)}).status.window_count == 4);
    std::mt19937_64 rng(1907);
    std::array<int, 4> counts{};
    for (int draw = 0; draw < 1024; ++draw) {
        const auto batch = pool.sample_batch(1, 0, rng);
        const auto [id, t] = batch.starts.front();
        ++counts.at(id == 10 ? t : 1 + t);
    }
    // 每个起点期望 256 次。先等概率选棋局会让单手棋的起点接近 512 次。
    for (int count : counts) {
        CHECK(count > 180);
        CHECK(count < 335);
    }
}

TEST_CASE("configuration and sampling errors leave the caller's generator untouched") {
    CHECK_THROWS_AS(ReplayBuffer(kBoard9, {0, 1}), std::invalid_argument);
    CHECK_THROWS_AS(ReplayBuffer(kBoard9, {1, 0}), std::invalid_argument);
    CHECK_THROWS_AS(ReplayBuffer(kBoard9, {1, 2}), std::invalid_argument);
    ReplayBuffer pool(kBoard9, {.target_windows = 3, .min_train_windows = 2});
    std::mt19937_64 rng(41);
    const auto initial = rng;
    CHECK_THROWS_AS(pool.sample_batch(1, 0, rng), std::logic_error);
    CHECK_FALSE(pool.add_games(std::array{resignation(1, 0)}).status.ready);
    CHECK(pool.add_games(std::array{resignation(2, 2)}).status.ready);
    CHECK_THROWS_AS(pool.sample_batch(0, 0, rng), std::invalid_argument);
    CHECK_THROWS_AS(pool.sample_batch(3, 0, rng), std::invalid_argument);
    CHECK_THROWS_AS(pool.sample_batch(1, -1, rng), std::invalid_argument);
    CHECK_THROWS_AS(pool.sample_batch(1, 0, rng, {.augment_symmetries = true, .min_policy_visits = -1}),
                    std::invalid_argument);
    CHECK((rng == initial));
}

}  // namespace
}  // namespace xiaqi
