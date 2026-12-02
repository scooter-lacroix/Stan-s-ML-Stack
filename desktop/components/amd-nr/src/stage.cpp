// SPDX-License-Identifier: GPL-3.0-or-later
// Algorithm attribution: 3zwr1 (AMDNR), Copyright (c) 2026.
// Modified, independent offline processing port; see provenance.json and AMDNR_NOTICE.txt.
#include "stage.hpp"
#include "residual.hpp"
#include "temporal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rnr {
namespace {
static_assert(std::numeric_limits<float>::is_iec559);

bool finite_rgb(Pixel p) {
    return std::isfinite(p.r) && std::isfinite(p.g) && std::isfinite(p.b);
}

float luminance(Pixel p) {
    return p.r * 0.2126f + p.g * 0.7152f + p.b * 0.0722f;
}

float mix_linear(float a, float b, float w) { return a + (b - a) * w; }

Pixel compose(Pixel denoised, Pixel baseline, Parameters p) {
    if (!finite_rgb(denoised) || !finite_rgb(baseline)) return denoised;
    const float base_y = luminance(baseline);
    const float denoised_y = luminance(denoised);
    const float target_y = mix_linear(base_y, denoised_y, p.detail);
    const float base_gain = target_y / std::max(base_y, 0.00001f);
    const float denoised_gain = target_y / std::max(denoised_y, 0.00001f);
    const auto channel = [&](float base, float den) {
        return std::clamp(mix_linear(base * base_gain, den * denoised_gain, p.colour),
                          -65504.0f, 65504.0f);
    };
    return {channel(baseline.r, denoised.r), channel(baseline.g, denoised.g),
            channel(baseline.b, denoised.b), denoised.a};
}

float transfer(float sample, Operation op) {
    // Preserve invalid inputs for scientific/HDR workflows. PFM natively
    // represents them, and silently inventing replacement pixels loses data.
    if (!std::isfinite(sample)) return sample;
    const float x = std::abs(sample);
    float y;
    switch (op) {
    case Operation::srgb_decode:
        y = x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
        break;
    case Operation::srgb_encode:
        y = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
        break;
    case Operation::gamma_decode:
        y = std::pow(x, 2.2f);
        break;
    case Operation::gamma_encode:
        y = std::pow(x, 1.0f / 2.2f);
        break;
    default:
        throw std::invalid_argument("Unknown signed transfer operation.");
    }
    // Source target texture is RGBA16F. Report upstream's finite input domain
    // for mix but store transfer's computed result as float32 in the PFM port.
    return sample == 0.0f ? 0.0f : std::copysign(y, sample);
}

class CpuStage final : public Stage {
public:
    void run(std::span<const Pixel> source, std::span<const Pixel> baseline,
             std::span<Pixel> output, Parameters p) override {
        if (source.size() != output.size() ||
            (p.operation == Operation::mix && !passthrough(p) && source.size() != baseline.size())) {
            throw std::invalid_argument("Mismatched compute input and output spans.");
        }
        if (passthrough(p)) {
            std::copy(source.begin(), source.end(), output.begin());
        } else if (p.operation == Operation::mix) {
            for (std::size_t i = 0; i < source.size(); ++i) output[i] = compose(source[i], baseline[i], p);
        } else {
            for (std::size_t i = 0; i < source.size(); ++i) {
                const auto [r,g,b,a] = source[i];
                output[i] = {transfer(r,p.operation), transfer(g,p.operation), transfer(b,p.operation), a};
            }
        }
    }
    void resolve(std::span<const Pixel> full,std::span<const Pixel> low_base,
                 std::span<const Pixel> low_edited,std::span<Pixel> output,
                 ResolveWork work,ResolveControls controls) override {
        resolve_cpu(full,low_base,low_edited,output,work,controls);
    }
    void set_temporal_history(Extent frame,std::vector<Pixel> previous) override {
        validate_history(frame,previous);
        history_extent_=previous.empty()?Extent{}:frame;
        history_=std::move(previous);
    }
    void temporal(std::span<const Pixel> edited,std::span<const Pixel> base,
                  std::span<const Pixel> geometry,std::span<Pixel> combined,
                  TemporalBand work,TemporalControls controls) override {
        validate_temporal(edited,base,geometry,combined,work,controls,history_extent_);
        temporal_cpu(edited,base,geometry,history_,combined,work,controls);
    }
    std::uint32_t vendor_id() const noexcept override { return 0; }
private:
    std::vector<Pixel> history_;
    Extent history_extent_{};
};

void near(float actual, float expected) {
    if (std::isnan(expected)) {
        if (std::isnan(actual)) return;
    } else if (actual == expected || (std::isfinite(actual) &&
               std::abs(actual - expected) <= std::max(0.00001f, std::abs(expected) * 0.00003f))) {
        return;
    }
    throw std::runtime_error("Native output disagrees with the independent reference vector.");
}
void near(Pixel actual, Pixel expected) {
    near(actual.r, expected.r);
    near(actual.g, expected.g);
    near(actual.b, expected.b);
    near(actual.a, expected.a);
}
}

std::unique_ptr<Stage> make_stage(Backend backend,std::optional<AdapterIdentity> expected) {
    if (expected && (backend!=Backend::hardware || !expected->valid())) {
        throw std::invalid_argument("A valid expected adapter is allowed only for hardware dispatch.");
    }
    if (backend == Backend::cpu) return std::make_unique<CpuStage>();
#ifdef _WIN32
    return make_direct3d_stage(backend,expected);
#else
    throw std::runtime_error("Direct3D is only available in the Windows build; choose the CPU reference backend.");
#endif
}

std::string_view backend_name(Backend backend) {
    switch (backend) {
    case Backend::cpu: return "cpu";
    case Backend::warp: return "warp";
    case Backend::hardware: return "hardware";
    }
    throw std::invalid_argument("Unknown backend.");
}

std::size_t self_test(Stage& stage) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array baseline{Pixel{1,0,0,0.35f}, Pixel{0,0,0,1}, Pixel{nan,0,0,1},
                              Pixel{65504,0,0,1}, Pixel{1,0,0,0.0f}};
    const std::array denoised{Pixel{0,1,0,0.75f}, Pixel{0,0,0,0.5f}, Pixel{0.2f,0.3f,0.4f,0.25f},
                              Pixel{0,0,0,1}, Pixel{nan,0.2f,0.22f,0.4f}};
    std::array<Pixel, baseline.size()> actual{};
    stage.run(denoised, baseline, actual, {Operation::mix, 0.4f, 0.25f});
    near(actual[0], {1.45921919f,0.14458893f,0,0.75f});
    near(actual[1], denoised[1]);
    near(actual[2], denoised[2]);
    near(actual[3], {29476.8f,0,0,1});
    near(actual[4], denoised[4]);
    stage.run(denoised, {}, actual, {});
    for (std::size_t i=0; i<denoised.size(); ++i) near(actual[i], denoised[i]);

    const std::array sample{Pixel{-0.5f, 0.04045f, 1, 0.5f}, Pixel{0.25f, -0.125f, 0, 1}};
    std::array<Pixel, sample.size()> decoded{}, encoded{}, restored{};
    stage.run(sample, {}, decoded, {Operation::srgb_decode});
    near(decoded[0], {-0.21404114f, 0.003130805f, 1, 0.5f});
    near(decoded[1], {0.05087609f, -0.01434987f, 0, 1});
    stage.run(decoded, {}, restored, {Operation::srgb_encode});
    for (std::size_t i=0; i<sample.size(); ++i) near(restored[i], sample[i]);
    stage.run(sample, {}, encoded, {Operation::gamma_encode});
    near(encoded[0], {-0.72974005f, 0.23269184f, 1, 0.5f});
    stage.run(encoded, {}, restored, {Operation::gamma_decode});
    for (std::size_t i=0; i<sample.size(); ++i) near(restored[i], sample[i]);

    // Odd dispatch and multiple thread groups, with a deterministic CPU
    // oracle in addition to the analytical vectors above.
    constexpr std::size_t n = 257;
    std::vector<Pixel> source(n), base(n), out(n), reference(n);
    for (std::size_t i=0; i<n; ++i) {
        const auto x = static_cast<float>(i);
        source[i] = {x * 0.03f, 1.0f + x * 0.004f, 0.03f, 1};
        base[i] = {0.03f, 0.1f + x * 0.01f, 0.8f, 0.5f};
    }
    const Parameters p{Operation::mix, 0.65f, 0.3f};
    CpuStage().run(source, base, reference, p);
    stage.run(source, base, out, p);
    for (std::size_t i=0; i<n; ++i) near(out[i], reference[i]);
    return n + 17 + self_test_resolve(stage);
}
}
