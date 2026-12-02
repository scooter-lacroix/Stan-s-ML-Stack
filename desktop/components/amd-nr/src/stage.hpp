// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace rnr {

struct Pixel { float r, g, b, a; };
static_assert(sizeof(Pixel) == 4 * sizeof(float));

struct Extent {
    std::uint32_t width, height;
    std::size_t pixels() const noexcept { return static_cast<std::size_t>(width) * height; }
    bool operator==(const Extent&) const = default;
};
struct ResolveWork;
struct ResolveControls;
struct TemporalBand;
struct TemporalControls;

enum class Backend { cpu, warp, hardware };
enum class Operation : std::uint32_t { mix, srgb_decode, srgb_encode, gamma_decode, gamma_encode };

struct Parameters {
    Operation operation = Operation::mix;
    float detail = 1.0f;
    float colour = 1.0f;
};

inline constexpr std::size_t max_batch = 131072;
constexpr bool passthrough(Parameters p) {
    return p.operation == Operation::mix && p.detail == 1.0f && p.colour == 1.0f;
}

class Stage {
public:
    virtual ~Stage() = default;
    virtual void run(std::span<const Pixel> source, std::span<const Pixel> baseline,
                     std::span<Pixel> output, Parameters parameters) = 0;
    virtual void resolve(std::span<const Pixel> full, std::span<const Pixel> low_base,
                         std::span<const Pixel> low_edited, std::span<Pixel> output,
                         ResolveWork work, ResolveControls controls) = 0;
    virtual void set_temporal_history(Extent frame,std::vector<Pixel> previous) = 0;
    virtual void temporal(std::span<const Pixel> edited,std::span<const Pixel> base,
                          std::span<const Pixel> geometry,std::span<Pixel> combined,
                          TemporalBand work,TemporalControls controls) = 0;
    virtual std::uint32_t vendor_id() const noexcept = 0;
};

std::unique_ptr<Stage> make_stage(Backend backend);
#ifdef _WIN32
std::unique_ptr<Stage> make_direct3d_stage(Backend backend);
#endif
std::string_view backend_name(Backend backend);
std::size_t self_test(Stage& stage);

}
