// SPDX-License-Identifier: GPL-3.0-or-later
#include "temporal-file.hpp"
#include "pfm.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace rnr {
namespace {
using Path=std::filesystem::path;
constexpr float half_limit=65504.0f;
constexpr float residual_limit=2.0f*half_limit;
constexpr std::string_view colour_file="colour.pfm";
constexpr std::string_view history_file="history.pfm";

class TemporalOutput {
public:
    explicit TemporalOutput(Path destination) : destination_(std::move(destination)) {
        auto folder=destination_.parent_path();
        if (folder.empty()) folder=".";
        if (destination_.filename().empty() || !std::filesystem::is_directory(folder) ||
            std::filesystem::exists(std::filesystem::symlink_status(destination_))) {
            throw std::runtime_error("Temporal output must be a new directory in an existing parent directory.");
        }
        std::random_device random;
        for (unsigned tries=0;tries<8;++tries) {
            auto candidate=folder/(".rusty-nr-temporal-"+std::to_string(random())+".tmp");
#ifdef _WIN32
            if (CreateDirectoryW(candidate.c_str(),nullptr)) {
#elif defined(__linux__)
            if (mkdir(candidate.c_str(),S_IRWXU)==0) {
#else
            throw std::runtime_error("No native no-replace temporal directory publication on this platform.");
            if (false) {
#endif
                temporary_=std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("Could not create an exclusive temporal output directory.");
    }
    ~TemporalOutput() {
        if (temporary_.empty()) return;
        // Each PfmOutput owns/removes its temporary file; remove only our two known final files.
        std::error_code error;
        std::filesystem::remove(temporary_/colour_file,error);
        std::filesystem::remove(temporary_/history_file,error);
        std::filesystem::remove(temporary_,error);
    }
    TemporalOutput(const TemporalOutput&)=delete;
    TemporalOutput& operator=(const TemporalOutput&)=delete;
    const Path& staging() const { return temporary_; }
    void commit() {
#ifdef _WIN32
        const bool published=MoveFileExW(temporary_.c_str(),destination_.c_str(),MOVEFILE_WRITE_THROUGH)!=0;
#elif defined(__linux__) && defined(SYS_renameat2)
        const bool published=syscall(SYS_renameat2,AT_FDCWD,temporary_.c_str(),
            AT_FDCWD,destination_.c_str(),RENAME_NOREPLACE)==0;
#else
        const bool published=false;
#endif
        if (!published) throw std::runtime_error("Could not publish the temporal result directory without replacing an existing path.");
        temporary_.clear();
    }
private:
    Path destination_,temporary_;
};

void validate_depth(std::span<const Pixel> geometry) {
    for (const auto& p:geometry) {
        if (!std::isnan(p.b) && !(p.b>=0.0f&&p.b<=1.0f)) {
            throw std::runtime_error("Geometry depth (blue channel) must be within [0,1] or NaN.");
        }
    }
}
void require_match(const PfmInput& input,Extent expected) {
    if (input.extent()!=expected) throw std::runtime_error("Temporal inputs must be aligned at identical dimensions.");
}

std::vector<Pixel> load_history(const TemporalPaths& paths,Extent extent,
                                std::span<RGB> scratch,std::span<Pixel> geometry) {
    PfmInput history(paths.history), previous_geometry(paths.previous_geometry);
    require_match(history,extent);
    require_match(previous_geometry,extent);
    std::vector<Pixel> data(extent.pixels());
    for (std::size_t offset=0;offset<data.size();) {
        const auto count=std::min(geometry.size(),data.size()-offset);
        const auto band=std::span(data).subspan(offset,count);
        const auto guide=geometry.first(count);
        history.read(band,scratch,residual_limit);
        previous_geometry.read(guide,scratch,half_limit);
        validate_depth(guide);
        for (std::size_t i=0;i<count;++i) band[i].a=guide[i].b;
        offset+=count;
    }
    return data;
}

void write_results(TemporalOutput& transaction, const TemporalPaths& paths,PfmInput& edited,
                   Stage& stage,Extent extent,TemporalControls p,std::uint32_t rows) {
    const bool active=needs_history(p);
    const auto row_capacity=std::min(extent.height,rows);
    const auto geometry_capacity=active?static_cast<std::size_t>(extent.width)*std::min(extent.height,rows+2):0;
    const auto band_capacity=static_cast<std::size_t>(extent.width)*row_capacity;
    std::vector<RGB> scratch(std::max(band_capacity,geometry_capacity));
    std::vector<Pixel> source(band_capacity), base(active?band_capacity:0), geometry(geometry_capacity), output(2*band_capacity);
    std::unique_ptr<PfmInput> original, current_geometry;
    if (active) {
        original=std::make_unique<PfmInput>(paths.base);
        current_geometry=std::make_unique<PfmInput>(paths.geometry);
        require_match(*original,extent);
        require_match(*current_geometry,extent);
        stage.set_temporal_history(extent,load_history(paths,extent,scratch,geometry));
    }
    PfmOutput colour(transaction.staging()/colour_file,extent), history(transaction.staging()/history_file,extent);
    for (std::uint32_t row=0;row<extent.height;) {
        const auto band=temporal_window(extent,row,std::min(extent.height-row,rows));
        const auto actual=band.pixels();
        const auto input=std::span(source).first(actual);
        const auto result=std::span(output).first(2*actual);
        const auto input_base=std::span(base).first(active?actual:0);
        const auto guides=std::span(geometry).first(active?band.geometry_count():0);
        edited.read(input,scratch,half_limit);
        if (active) {
            original->read(input_base,scratch,half_limit);
            current_geometry->seek_row(band.geometry_first);
            current_geometry->read(guides,scratch,half_limit);
            validate_depth(guides);
        }
        stage.temporal(input,input_base,guides,result,band,p);
        colour.write(result.first(actual),scratch);
        history.write(result.last(actual),scratch);
        row+=band.rows;
    }
    colour.commit();
    history.commit();
}
}

TemporalResult temporal_files(const TemporalPaths& paths,Backend backend,TemporalControls p,
                              std::optional<AdapterIdentity> expected) {
    PfmInput edited(paths.edited);
    const auto extent=edited.extent();
    const auto rows=static_cast<std::uint32_t>(max_batch/extent.width);
    (void)temporal_window(extent,0,std::min(extent.height,rows));
    // Reset or zero weight does not read prior data. Still validate the
    // current frame dimensions so a reset cannot start an unaligned sequence.
    if (!needs_history(p)) {
        require_match(PfmInput(paths.base),extent);
        require_match(PfmInput(paths.geometry),extent);
    }
    auto stage=make_stage(backend,expected);
    const TemporalResult evidence{extent,expected ? stage->adapter_identity() : std::nullopt};
    if (expected && evidence.adapter!=expected) {
        throw StaleAdapter();
    }
    TemporalOutput transaction(paths.output);
    write_results(transaction,paths,edited,*stage,extent,p,rows);
    transaction.commit();
    return evidence;
}
}
