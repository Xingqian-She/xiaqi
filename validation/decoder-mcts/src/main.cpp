#include "search.h"

#include "game_replay/game_replay.h"

#include <algorithm>
#include <iostream>
#include <set>

namespace validation {
namespace {
using engine::field;

Json identity(const CheckpointInfo& info) {
    return {{"experiment_id",info.origin.experiment}, {"config_hash",info.origin.config},
            {"model_version",info.origin.version}, {"game_id",info.origin.progress.game_id},
            {"plan_steps",info.origin.progress.plan_steps}, {"model_step",info.model_step},
            {"snapshot_id",info.snapshot_id}, {"weights_only",info.weights_only}};
}

std::vector<int> key(const std::vector<int>& actions) {
    auto best = actions;
    for (auto symmetry : kBoardSymmetries) {
        auto perm = kBoard9.action_permutation(symmetry);
        auto candidate = actions;
        for (auto& a : candidate) a = perm[a];
        best = std::min(best,candidate);
    }
    return best;
}

Json inspect(const SelfPlayOptions& options, const Json& row, int length) {
    auto record = engine::game_from_row(row);
    if (record.rules.board_size != kBoard9 || record.rules.komi != options.rules.komi ||
        record.rules.max_moves != options.rules.max_moves || record.end_reason == EndReason::Resignation)
        throw std::invalid_argument("unexpected rules or resignation");
    auto game = replay_game(record);
    int slow = 0;
    std::vector<int> prefix;
    for (const auto& move : game.moves()) {
        int64_t total = 0;
        for (auto [a,n] : move.visits) total += n;
        if (total == options.search.slow_budget) ++slow;
        else if (total != options.search.fast_budget) throw std::invalid_argument("unexpected visit budget");
        if (int(prefix.size()) < length) prefix.push_back(move.action);
    }
    return {{"slow",slow}, {"fast",record.move_count-slow}, {"prefix",prefix}, {"key",key(prefix)}};
}

// 距手数上限最多两手时，列举全部动作和合法应手。对手取最差结果，保留所有并列着法。
std::vector<int> solved(const GoEnv& root, const std::vector<int>& legal) {
    std::vector<int> scores;
    for (int a : legal) {
        GoEnv child = root;
        if (!child.play(a)) throw std::logic_error("invalid exact move");
        int value = 1;
        if (auto result = child.result()) value = result->outcome_for(root.to_play());
        else for (int reply : child.legal_actions()) {
            GoEnv end = child;
            if (!end.play(reply)) throw std::logic_error("invalid reply");
            value = std::min(value, end.result().value().outcome_for(root.to_play()));
        }
        scores.push_back(value);
    }
    return scores;
}

Json trace(GoRules rules, const std::vector<int>& actions, int first) {
    GoEnv env(rules);
    auto rows = Json::array();
    for (int a : actions) {
        if (env.move_count() >= first) {
            auto legal = env.legal_actions();
            Json row{{"legal",legal}};
            if (rules.max_moves - env.move_count() <= 2) row["exact"] = solved(env,legal);
            rows.push_back(std::move(row));
        }
        if (!env.play(a)) throw std::invalid_argument("invalid move at " + std::to_string(env.move_count()));
    }
    return {{"rows",rows}, {"result",ending(env)}};
}

class Session {
    engine::Settings settings;
    std::map<int,std::shared_ptr<PolicyValueModel>> models;
public:
    Json handle(const Json& req) {
        auto op = field<std::string>(req,"op");
        if (op == "config") {
            settings = engine::read_settings(req.at("config"));
            models.clear();
            auto& o = settings.selfplay_for(kBoard9);
            auto info = engine::effective_settings(settings).at("by_size").at("9");
            info["resign_enabled"] = o.resignation.enabled;
            info["fast"] = o.search.fast_budget;
            info["slow"] = o.search.slow_budget;
            return info;
        }
        const auto& options = settings.selfplay_for(kBoard9);
        const auto rules = options.rules;
        if (op == "verify") return identity(verify_weights(field<std::string>(req,"path"), settings.model));
        if (op == "load") {
            auto steps = req.at("steps").get<std::vector<int>>();
            if (steps.size() > 2) throw std::invalid_argument("at most two resident models");
            std::erase_if(models, [&](const auto& item){return std::ranges::find(steps,item.first)==steps.end();});
            for (const auto& row : req.at("files")) {
                int step = field<int>(row,"model_step");
                if (models.contains(step)) continue;
                auto ck = read_checkpoint(field<std::string>(row,"path"), settings.model,
                                          settings.device, LoadMode::Weights);
                if (!ck.info.weights_only || identity(ck.info) != row.at("identity"))
                    throw std::invalid_argument("weight identity mismatch");
                ck.model->eval();
                models[step] = std::move(ck.model);
            }
            return steps;
        }
        if (op == "inspect") return inspect(options, req.at("game"), field<int>(req,"length"));
        if (op == "opening") {
            auto actions = req.at("actions").get<std::vector<int>>();
            auto env = replay(rules,actions);
            if (env.result() || env.to_play()!=Player::Black) throw std::invalid_argument("invalid opening");
            return key(actions);
        }
        if (op == "trace") return trace(rules,req.at("actions").get<std::vector<int>>(),field<int>(req,"first"));
        if (op == "diagnose") {
            std::vector<PolicyValueModel*> selected;
            for (int step : req.at("steps").get<std::vector<int>>()) selected.push_back(models.at(step).get());
            return diagnose(settings,req,selected);
        }
        if (op == "decide") {
            std::vector<GoEnv> roots;
            for (const auto& actions : req.at("prefixes"))
                roots.push_back(replay(rules,actions.get<std::vector<int>>()));
            const auto& spec = req.at("method");
            auto rows = decide(*models.at(field<int>(spec,"step")), roots,
                              {field<int>(spec,"budget"),field<int>(spec,"depth"),field<int>(spec,"segment"),
                               req.value("sample",false)});
            for (size_t i = 0; i < roots.size(); ++i) {
                if (!roots[i].play(field<int>(rows[i],"action"))) throw std::logic_error("invalid decision");
                if (roots[i].result()) rows[i]["end"] = ending(roots[i]);
            }
            return rows;
        }
        if (op == "after") {
            auto env = replay(rules,req.at("actions").get<std::vector<int>>());
            return env.result() ? ending(env) : Json(nullptr);
        }
        throw std::invalid_argument("unknown operation");
    }
};
}  // namespace
}  // namespace validation

int main() {
    using namespace validation;
    Session session;
    std::string line;
    while (std::getline(std::cin,line)) {
        try {
            auto result = session.handle(Json::parse(line));
            std::cout << Json{{"result",std::move(result)}}.dump() << std::endl;
        } catch (const std::exception& e) {
            std::cout << Json{{"error",e.what()}}.dump() << std::endl;
        }
    }
}
