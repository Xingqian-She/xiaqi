#pragma once

#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace xiaqi::test_checkpoint {

class Directory {
public:
    Directory() {
        auto pattern = (std::filesystem::temp_directory_path() / "xiaqi-checkpoint-XXXXXX").string();
        if (!::mkdtemp(pattern.data())) throw std::runtime_error("cannot create test directory");
        path = pattern;
    }
    Directory(const Directory&) = delete;
    Directory& operator=(const Directory&) = delete;
    ~Directory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
    std::filesystem::path path;
};

}  // namespace xiaqi::test_checkpoint
