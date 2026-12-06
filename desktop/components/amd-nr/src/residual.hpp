// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 3zwr1 (AMDNR), for the source algorithm.
// Modified offline standalone port of AmdPreSr.cpp ResolveShader.
#pragma once
#include "stage.hpp"
#include <cstdint>
#include <span>

namespace rnr {
struct ResolveWork {
    Extent full, low;
    std::uint32_t first_full, full_rows, first_low, low_rows;
    std::size_t output_count() const { return static_cast<std::size_t>(full.width) * full_rows; }
    std::size_t low_count() const { return static_cast<std::size_t>(low.width) * low_rows; }
};
struct ResolveControls { float strength, limit, fade; };

ResolveWork resolve_window(Extent full, Extent low, std::uint32_t first, std::uint32_t rows);
void validate_resolve(std::span<const Pixel> full, std::span<const Pixel> low_base,
                      std::span<const Pixel> low_edited, std::span<Pixel> output,
                      ResolveWork work, ResolveControls controls);
void resolve_cpu(std::span<const Pixel> full, std::span<const Pixel> low_base,
                 std::span<const Pixel> low_edited, std::span<Pixel> output,
                 ResolveWork work, ResolveControls controls);
std::size_t self_test_resolve(Stage& stage);
}
