// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 3zwr1 (AMDNR), for the source algorithm.
// Original shader credits hhkbble for the common-scalar residual floor fit.
// Modified standalone port of TemporalStabilityShader's noninterleaved residual branch.
#pragma once
#include "stage.hpp"
#include <vector>

namespace rnr {
struct TemporalBand {
    Extent frame;
    std::uint32_t first, rows, geometry_first, geometry_rows;
    std::size_t pixels() const { return static_cast<std::size_t>(frame.width)*rows; }
    std::size_t geometry_count() const { return static_cast<std::size_t>(frame.width)*geometry_rows; }
};
struct TemporalControls {
    float alpha,cap,jitter_x,jitter_y;
    bool inverted_depth,reset;
};
constexpr bool needs_history(TemporalControls p) { return !p.reset&&p.alpha>0.0f; }
inline constexpr std::size_t max_history_pixels=16777216;
TemporalBand temporal_window(Extent extent,std::uint32_t first,std::uint32_t rows);
void validate_history(Extent extent,std::span<const Pixel> previous);
void validate_temporal(std::span<const Pixel> edited,std::span<const Pixel> base,
                       std::span<const Pixel> geometry,std::span<Pixel> combined,
                       TemporalBand work,TemporalControls control,Extent history_extent);
void temporal_cpu(std::span<const Pixel> edited,std::span<const Pixel> base,
                  std::span<const Pixel> geometry,std::span<const Pixel> previous,
                  std::span<Pixel> combined,TemporalBand work,TemporalControls control);

std::size_t self_test_temporal(Stage& stage);
}
