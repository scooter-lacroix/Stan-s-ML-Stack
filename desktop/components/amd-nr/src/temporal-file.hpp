// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "temporal.hpp"
#include <filesystem>

namespace rnr {
struct TemporalPaths {
    std::filesystem::path base,edited,geometry,history,previous_geometry,output;
};
Extent temporal_files(const TemporalPaths& paths,Backend backend,TemporalControls p);
}
