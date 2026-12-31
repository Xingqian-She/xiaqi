#include "checkpoint/checkpoint.h"

#include <torch/serialize.h>
#include <zlib.h>
#include <unistd.h>
#include <array>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <random>
#include <set>
#include <span>
#include <sstream>
#include <utility>

namespace xiaqi {
namespace fs = std::filesystem;
namespace {

using Tuple = c10::ivalue::Tuple;
using Bytes = std::vector<char>;
constexpr size_t header_size = 1024;
constexpr const char* format = "XIAQI-7/row-major-cls-pi-grouped-root-0/mt19937_64";
constexpr const char* weights_format = "XIAQI-7/row-major-cls-pi-grouped-root-0/weights";

struct Header {
    CheckpointInfo info;
    ModelConfig config;
    uint64_t weights_size = 0, optimizer_size = 0;
    uint32_t weights_crc = 0, optimizer_crc = 0;
};

std::string new_id() {
    std::random_device random;
    std::ostringstream text;
    for (int i = 0; i < 4; ++i) text << std::hex << std::setw(8) << std::setfill('0') << random();
    return text.str();
}

uint32_t checksum(std::span<const char> bytes) {
    return crc32_z(0, reinterpret_cast<const Bytef*>(bytes.data()), bytes.size());
}

std::string header_checksum(std::string_view fields) {
    std::ostringstream tag;
    tag << std::hex << std::setw(8) << std::setfill('0') << checksum(fields);
    return tag.str();
}

std::string encode_header(const Header& h) {
    auto& c = h.config;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10) << (h.info.weights_only ? weights_format : format) << ' ' << h.info.snapshot_id
        << ' ' << h.info.model_step << ' ' << c.width << ' ' << c.heads << ' ' << c.ffn_width
        << ' ' << c.representation_layers << ' ' << c.dynamics_layers << ' ' << c.prediction_layers
        << ' ' << c.latent_tokens << ' ' << c.value_hidden_dim << ' ' << c.board_rope_base << ' ' << c.depth_rope_base
        << ' ' << c.layer_scale << ' ' << h.weights_size << ' ' << h.weights_crc
        << ' ' << h.optimizer_size << ' ' << h.optimizer_crc;
    const auto& origin = h.info.origin;
    const auto& p = origin.progress;
    out << ' ' << origin.experiment << ' ' << origin.config << ' ' << origin.version
        << ' ' << p.game_id << ' ' << p.plan_steps;
    auto bytes = out.str();
    constexpr auto fields_size = header_size - 8;
    if (bytes.size() >= fields_size) throw std::runtime_error("checkpoint header too large");
    bytes.resize(fields_size, ' ');
    return bytes + header_checksum(bytes);
}

enum class Section { Weights, Optimizer };

class Reader {
public:
    Reader(const fs::path& path, const ModelConfig& expected) : input(path, std::ios::binary) {
        input.exceptions(std::ios::failbit | std::ios::badbit);
        input.seekg(0, std::ios::end);
        auto size = static_cast<uint64_t>(input.tellg());
        input.seekg(0);
        std::string text(header_size, ' ');
        input.read(text.data(), text.size());
        auto tag = text.substr(header_size - 8);
        text.resize(header_size - 8);
        if (tag != header_checksum(text)) throw std::runtime_error("checkpoint header checksum mismatch");
        std::istringstream fields(text);
        fields.imbue(std::locale::classic());
        auto& c = header.config;
        std::string version, extra;
        header.info.path = path;
        auto& origin = header.info.origin;
        auto& p = origin.progress;
        if (!(fields >> version) || (version != format && version != weights_format))
            throw std::runtime_error("incompatible checkpoint format: expected XIAQI-7, got " + version);
        if (!(fields >> header.info.snapshot_id >> header.info.model_step >> c.width >> c.heads
                     >> c.ffn_width >> c.representation_layers >> c.dynamics_layers >> c.prediction_layers
                     >> c.latent_tokens >> c.value_hidden_dim >> c.board_rope_base
                     >> c.depth_rope_base >> c.layer_scale >> header.weights_size >> header.weights_crc
                     >> header.optimizer_size >> header.optimizer_crc
                     >> origin.experiment >> origin.config >> origin.version >> p.game_id >> p.plan_steps)
            || fields >> extra || origin.version.size() != 32 || p.game_id < 0 || p.plan_steps < 0 ||
            p.plan_steps > header.info.model_step || (version == weights_format) != (header.optimizer_size == 0) ||
            header.info.snapshot_id.size() != 32 || header.info.model_step < 0 ||
            c != expected || header.weights_size > size - header_size ||
            header.optimizer_size != size - header_size - header.weights_size) {
            throw std::runtime_error("incompatible checkpoint header, model configuration or file size");
        }
        header.info.weights_only = version == weights_format;
    }

    void require_identity(const CheckpointInfo& expected) const {
        if (header.info != expected) throw std::runtime_error("optimizer recovery point was replaced");
    }

    c10::IValue section(Section which) {
        Bytes data;
        read_section(which, &data);
        return torch::pickle_load(data);
    }

    void read_section(Section which, Bytes* destination) {
        const bool optimizer = which == Section::Optimizer;
        const auto length = optimizer ? header.optimizer_size : header.weights_size;
        input.seekg(header_size + (optimizer ? header.weights_size : 0));
        if (destination) destination->resize(length);
        // 大文件经宿主目录挂载时，每次跨文件系统读取都有固定开销。
        constexpr size_t chunk = 4 << 20;
        Bytes scratch(destination ? 0 : std::min<uint64_t>(chunk, length));
        uint32_t crc = 0;
        for (uint64_t offset = 0; offset < length;) {
            const auto count = std::min<uint64_t>(chunk, length - offset);
            auto* buffer = destination ? destination->data() + offset : scratch.data();
            input.read(buffer, count);
            crc = crc32_z(crc, reinterpret_cast<const Bytef*>(buffer), count);
            offset += count;
        }
        if (crc != (optimizer ? header.optimizer_crc : header.weights_crc))
            throw std::runtime_error("checkpoint section checksum mismatch");
    }

    Header header;
private:
    std::ifstream input;
};

Bytes pack_optimizer(const AdamWSnapshot& snapshot, const std::mt19937_64& sampler) {
    c10::impl::GenericList groups(c10::AnyType::get());
    for (const auto& group : snapshot.groups) {
        const auto& o = group.options;
        std::vector<c10::IValue> fields{o.lr, o.beta1, o.beta2, o.eps, o.weight_decay, o.amsgrad, group.names};
        fields.emplace_back(o.warmup_steps);
        fields.emplace_back(group.actual_lr);
        groups.push_back(Tuple::create(std::move(fields)));
    }
    c10::impl::GenericDict history(c10::StringType::get(), c10::AnyType::get());
    for (const auto& [name, m] : snapshot.moments) {
        history.insert(name, Tuple::create({m.step, m.first, m.second,
                        m.max_second.defined() ? c10::IValue(m.max_second) : c10::IValue()}));
    }
    std::ostringstream state;
    state.imbue(std::locale::classic());
    state << sampler;
    return torch::pickle_save(Tuple::create({groups, history, state.str()}));
}

AdamWSnapshot unpack_optimizer(const c10::IValue& value, std::mt19937_64& sampler) {
    AdamWSnapshot snapshot;
    const auto& parts = value.toTupleRef().elements();
    if (parts.size() != 3) throw std::runtime_error("invalid training section");
    std::istringstream state(parts.at(2).toStringRef());
    state.imbue(std::locale::classic());
    std::string extra;
    if (!(state >> sampler) || state >> extra) throw std::runtime_error("invalid training RNG");
    std::ostringstream canonical;
    canonical.imbue(std::locale::classic());
    canonical << sampler;
    if (canonical.str() != parts.at(2).toStringRef()) throw std::runtime_error("noncanonical RNG state");
    for (const auto& item : parts.at(0).toListRef()) {
        const auto& g = item.toTupleRef().elements();
        if (g.size() != 9) throw std::runtime_error("invalid optimizer group format");
        AdamWGroup group{{g.at(0).toDouble(), g.at(1).toDouble(), g.at(2).toDouble(), g.at(3).toDouble(),
                          g.at(4).toDouble(), g.at(5).toBool()}, {}};
        for (const auto& name : g.at(6).toListRef()) group.names.push_back(name.toStringRef());
        group.options.warmup_steps = g.at(7).toInt();
        group.actual_lr = g.at(8).toDouble();
        snapshot.groups.push_back(std::move(group));
    }
    for (const auto& entry : parts.at(1).toGenericDict()) {
        const auto& m = entry.value().toTupleRef().elements();
        snapshot.moments.emplace(entry.key().toStringRef(), AdamWMoments{m.at(0).toInt(), m.at(1).toTensor(),
            m.at(2).toTensor(), m.at(3).isNone() ? torch::Tensor{} : m.at(3).toTensor()});
    }
    return snapshot;
}

// 临时文件由本次调用独占，异常时只清理这个文件。
class TemporaryFile {
public:
    explicit TemporaryFile(const fs::path& path) {
        auto pattern = path.string() + ".tmp.XXXXXX";
        int fd = ::mkstemp(pattern.data());
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create checkpoint temporary file");
        name = pattern;
        file = ::fdopen(fd, "wb");
        if (!file) {
            auto error = errno;
            ::close(fd);
            ::unlink(pattern.c_str());
            throw std::system_error(error, std::generic_category(), "open checkpoint temporary file");
        }
    }
    ~TemporaryFile() {
        if (file) std::fclose(file);
        if (!name.empty()) ::unlink(name.c_str());
    }
    void write(const char* data, size_t size) {
        if (std::fwrite(data, 1, size, file) != size)
            throw std::system_error(errno, std::generic_category(), "write checkpoint temporary file");
    }
    void rewind_header() {
        if (std::fseek(file,0,SEEK_SET)) throw std::runtime_error("seek checkpoint header failed");
    }
    void commit(const CheckpointInfo& info, const ModelConfig& config) {
        if (std::fflush(file) || ::fsync(::fileno(file)))
            throw std::system_error(errno, std::generic_category(), "flush checkpoint temporary file");
        if (std::fclose(std::exchange(file, nullptr)))
            throw std::system_error(errno, std::generic_category(), "close checkpoint temporary file");
        auto pending = info;
        pending.path = name;
        verify_checkpoint(pending,config);
        if (info.weights_only) {
            // 同目录硬链接原子占用新名字，临时名由析构清理。Windows 共享挂载不支持 RENAME_NOREPLACE。
            fs::create_hard_link(name, info.path);
        } else {
            fs::rename(name, info.path);
            name.clear();
        }
    }
private:
    fs::path name;
    FILE* file = nullptr;
};

}  // namespace

void AdamWSettings::validate() const {
    if (!std::isfinite(lr) || lr <= 0 || !(beta1 >= 0 && beta1 < 1) || !(beta2 >= 0 && beta2 < 1) ||
        !std::isfinite(eps) || eps <= 0 || !std::isfinite(weight_decay) || weight_decay < 0 || warmup_steps < 0)
        throw std::invalid_argument("invalid AdamW options");
}

double AdamWSettings::learning_rate(int64_t t) const {
    if (t < 1) throw std::invalid_argument("update number must be positive");
    return t >= warmup_steps ? lr : lr * (static_cast<double>(t) / warmup_steps);
}

void validate_snapshot(const AdamWSnapshot& snapshot, const PolicyValueModel& model, int64_t model_step) {
    auto parameters = model.named_parameters();
    std::set<std::string> seen;
    for (const auto& group : snapshot.groups) {
        group.options.validate();
        if (group.actual_lr != (model_step > 0 ? group.options.learning_rate(model_step) : group.options.lr))
            throw std::invalid_argument("optimizer learning rate does not match model_step");
        for (const auto& name : group.names) {
            if (!parameters.contains(name) || !seen.insert(name).second)
                throw std::invalid_argument("unknown or duplicate AdamW parameter: " + name);
            auto it = snapshot.moments.find(name);
            if (it == snapshot.moments.end()) continue;
            const auto& m = it->second;
            auto valid = [&](const torch::Tensor& tensor) {
                return tensor.defined() && tensor.is_cpu() && tensor.sizes() == parameters[name].sizes() &&
                       tensor.scalar_type() == torch::kFloat32 && tensor.isfinite().all().item<bool>();
            };
            if (m.step < 1 || m.step > model_step || !valid(m.first) || !valid(m.second) ||
                m.max_second.defined() != group.options.amsgrad || (m.max_second.defined() && !valid(m.max_second))) {
                throw std::invalid_argument("invalid AdamW moments: " + name);
            }
        }
    }
    if (seen.size() != parameters.size() || model_step < 0 || (model_step > 0 && snapshot.moments.empty()))
        throw std::invalid_argument("incomplete AdamW parameter groups or history");
    for (const auto& [name, moments] : snapshot.moments)
        if (!seen.contains(name)) throw std::invalid_argument("unbound AdamW moments: " + name);
}

std::string snapshot_token() { return new_id(); }

static CheckpointInfo write_file(const fs::path& path, const PolicyValueModel& model, int64_t step,
                                 const ModelOrigin& origin, const AdamWSnapshot* optimizer,
                                 const std::mt19937_64* sampler) {
    if (optimizer) validate_snapshot(*optimizer, model, step);
    Header h{{fs::absolute(path), step, new_id(), origin, !optimizer}, model.config()};
    fs::create_directories(h.info.path.parent_path());
    TemporaryFile temp(h.info.path);
    temp.write(std::string(header_size, ' ').data(), header_size);
    // 先释放模型的 CPU 副本及序列化缓冲区，之后再打包两阶矩。
    {
        c10::Dict<std::string, torch::Tensor> named;
        for (const auto& p : model.named_parameters()) {
            auto t = p.value().detach().cpu();
            if (!t.isfinite().all().item<bool>()) throw std::runtime_error("non-finite weight: " + p.key());
            named.insert(p.key(), t);
        }
        auto weights = torch::pickle_save(named);
        h.weights_size = weights.size();
        h.weights_crc = checksum(weights);
        temp.write(weights.data(), weights.size());
    }
    if (optimizer) {
        auto history = pack_optimizer(*optimizer, *sampler);
        h.optimizer_size = history.size();
        h.optimizer_crc = checksum(history);
        temp.write(history.data(), history.size());
    }
    temp.rewind_header();
    auto prefix = encode_header(h);
    temp.write(prefix.data(), prefix.size());
    temp.commit(h.info,model.config());
    return h.info;
}

CheckpointInfo write_checkpoint(const fs::path& path, const PolicyValueModel& model, int64_t step,
                                const AdamWSnapshot& optimizer, const ModelOrigin& origin, const std::mt19937_64& sampler) {
    return write_file(path,model,step,origin,&optimizer,&sampler);
}

CheckpointInfo write_weights(const fs::path& path, const PolicyValueModel& model, int64_t step, const ModelOrigin& origin) {
    return write_file(path,model,step,origin,nullptr,nullptr);
}

LoadedCheckpoint read_checkpoint(const fs::path& path, const ModelConfig& expected, torch::Device device, LoadMode mode) {
    if (mode != LoadMode::Weights && mode != LoadMode::Resume) throw std::invalid_argument("unknown load mode");
    Reader reader(fs::absolute(path), expected);
    if (mode == LoadMode::Resume && reader.header.info.weights_only)
        throw std::runtime_error("training_state_required: weights archive");
    auto model = std::make_shared<PolicyValueModel>(expected);
    {  // 训练段反序列化前释放独立的 FP32 权重副本。
        auto weights = reader.section(Section::Weights).toGenericDict();
        auto params = model->named_parameters();
        if (weights.size() != params.size()) throw std::runtime_error("incomplete model parameter set");
        torch::NoGradGuard guard;
        for (auto& p : params) {
            auto tensor = weights.at(p.key()).toTensor();
            if (tensor.sizes() != p.value().sizes() || tensor.scalar_type() != torch::kFloat32 || !tensor.is_cpu())
                throw std::runtime_error("invalid model parameter: " + p.key());
            if (!tensor.isfinite().all().item<bool>()) throw std::runtime_error("non-finite weights: " + p.key());
            p.value().copy_(tensor);
        }
    }
    std::optional<AdamWSnapshot> optimizer;
    std::mt19937_64 sampler;
    if (mode == LoadMode::Resume) {
        optimizer = unpack_optimizer(reader.section(Section::Optimizer), sampler);
        validate_snapshot(*optimizer, *model, reader.header.info.model_step);
    } else {
        model->eval();
    }
    model->to(device);
    return {reader.header.info, std::move(model), std::move(optimizer), sampler};
}

AdamWSnapshot read_optimizer(const CheckpointInfo& expected, const PolicyValueModel& model) {
    Reader reader(expected.path, model.config());
    reader.require_identity(expected);
    reader.read_section(Section::Weights, nullptr);
    std::mt19937_64 sampler;
    auto snapshot = unpack_optimizer(reader.section(Section::Optimizer), sampler);
    validate_snapshot(snapshot, model, expected.model_step);
    return snapshot;
}

CheckpointInfo verify_weights(const fs::path& path, const ModelConfig& config) {
    Reader reader(path, config);
    if (!reader.header.info.weights_only) throw std::invalid_argument("not a weights archive");
    reader.read_section(Section::Weights, nullptr);
    return reader.header.info;
}

void verify_checkpoint(const CheckpointInfo& expected, const ModelConfig& config) {
    Reader reader(expected.path, config);
    reader.require_identity(expected);
    reader.read_section(Section::Weights, nullptr);
    reader.read_section(Section::Optimizer, nullptr);
}

}  // namespace xiaqi
