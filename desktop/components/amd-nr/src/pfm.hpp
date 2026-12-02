// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "stage.hpp"
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>

namespace rnr {

using RGB = std::array<float,3>;
static_assert(sizeof(RGB) == 3 * sizeof(float));

class PfmInput {
public:
    explicit PfmInput(const std::filesystem::path& path);
    Extent extent() const noexcept { return extent_; }
    void read(std::span<Pixel> output, std::span<RGB> scratch, float input_limit, bool finite_only=false);
    void seek_row(std::uint32_t first);
private:
    std::ifstream stream_;
    std::streampos data_start_{};
    Extent extent_{};
    float scale_ = 1.0f;
    bool swap_ = false;
    std::size_t remaining_ = 0;
};

class PfmOutput {
public:
    PfmOutput(std::filesystem::path destination, Extent extent);
    ~PfmOutput();
    PfmOutput(const PfmOutput&) = delete;
    PfmOutput& operator=(const PfmOutput&) = delete;
    void write(std::span<const Pixel> pixels, std::span<RGB> scratch);
    void commit();
private:
    std::filesystem::path destination_, temporary_;
    std::FILE* stream_ = nullptr;
    std::size_t remaining_ = 0;
};

}
