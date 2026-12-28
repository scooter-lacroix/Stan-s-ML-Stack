// SPDX-License-Identifier: GPL-3.0-or-later
#include "pfm.hpp"
#include <bit>
#include <cmath>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#endif

namespace rnr {
namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(std::endian::native == std::endian::little, "Currently supports little-endian hosts.");

std::string header_line(std::istream& stream) {
    for (unsigned i=0; i<16; ++i) {
        std::array<char,257> buffer{};
        if (!stream.getline(buffer.data(),static_cast<std::streamsize>(buffer.size()))) {
            throw std::runtime_error("Truncated or oversized PFM header.");
        }
        std::string value(buffer.data(),static_cast<std::size_t>(stream.gcount()-1));
        if (value.find('\0') != std::string::npos) throw std::runtime_error("Invalid PFM header.");
        if (const auto comment=value.find('#'); comment!=std::string::npos) value.resize(comment);
        const auto last=value.find_last_not_of(" \t\r");
        if (last==std::string::npos) continue;
        value.resize(last+1);
        return value.substr(value.find_first_not_of(" \t"));
    }
    throw std::runtime_error("PFM header has too many empty or comment lines.");
}

template<class... Fields>
void read_fields(const std::string& line, Fields&... output) {
    std::istringstream parser(line);
    parser.imbue(std::locale::classic());
    if (!(parser >> ... >> output)) throw std::runtime_error("Invalid PFM header field.");
    parser >> std::ws;
    if (!parser.eof()) throw std::runtime_error("Unexpected text in PFM header.");
}

float byteswap_float(float v) {
    const auto q=std::bit_cast<std::uint32_t>(v);
    return std::bit_cast<float>(((q & 0xffu)<<24) | ((q & 0xff00u)<<8) |
                                ((q>>8)&0xff00u) | (q>>24));
}

std::FILE* exclusive_file(const std::filesystem::path& path) {
#ifdef _WIN32
    HANDLE handle=CreateFileW(path.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    if (handle==INVALID_HANDLE_VALUE) return nullptr;
    const int fd=_open_osfhandle(reinterpret_cast<std::intptr_t>(handle),_O_BINARY);
    if (fd<0) { CloseHandle(handle); DeleteFileW(path.c_str()); return nullptr; }
    auto* file=_fdopen(fd,"wb");
    if (!file) { _close(fd); DeleteFileW(path.c_str()); }
    return file;
#else
    return std::fopen(path.c_str(),"wbx");
#endif
}

void promote_file(const std::filesystem::path& temporary,const std::filesystem::path& destination) {
#ifdef _WIN32
    if (MoveFileExW(temporary.c_str(),destination.c_str(),MOVEFILE_WRITE_THROUGH)) return;
    throw std::runtime_error("Could not publish the output without overwriting an existing file.");
#else
    std::error_code error;
    // In the same directory. Hard-linking does not replace files, even when
    // a competing writer creates the final path during processing.
    std::filesystem::create_hard_link(temporary,destination,error);
    if (error) throw std::runtime_error("Could not publish the output without overwriting an existing file.");
#endif
}
}

PfmInput::PfmInput(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("PFM input must be a regular file.");
    stream_.open(path,std::ios::binary);
    if (!stream_) throw std::runtime_error("Could not open PFM input.");
    if (header_line(stream_)!="PF") throw std::runtime_error("Expected a three-channel RGB PFM image (PF).");
    long long width=0,height=0;
    read_fields(header_line(stream_),width,height);
    if (width<=0 || height<=0 || width>16384 || height>16384 || width*height>67108864LL) {
        throw std::runtime_error("PFM extent exceeds the supported positive dimensions/pixel budget.");
    }
    extent_={static_cast<std::uint32_t>(width),static_cast<std::uint32_t>(height)};
    read_fields(header_line(stream_),scale_);
    if (!std::isfinite(scale_) || scale_==0.0f) throw std::runtime_error("PFM scale must be finite and nonzero.");
    swap_=scale_>0;
    scale_=std::abs(scale_);
    remaining_=extent_.pixels();
    data_start_=stream_.tellg();
    stream_.seekg(0,std::ios::end);
    if (data_start_<0 || stream_.tellg()-data_start_!=static_cast<std::streamoff>(remaining_ * sizeof(RGB))) {
        throw std::runtime_error("PFM payload does not match its declared dimensions.");
    }
    stream_.seekg(data_start_);
}

void PfmInput::seek_row(std::uint32_t first) {
    if (first>=extent_.height) throw std::logic_error("Invalid PFM seek row.");
    const auto at=static_cast<std::size_t>(first)*extent_.width;
    stream_.seekg(data_start_+static_cast<std::streamoff>(at*sizeof(RGB)));
    if (!stream_) throw std::runtime_error("Could not seek PFM row.");
    remaining_=extent_.pixels()-at;
}

void PfmInput::read(std::span<Pixel> output, std::span<RGB> scratch, float input_limit, bool finite_only) {
    if (output.size()>remaining_ || output.size()>scratch.size()) throw std::logic_error("Invalid PFM read extent.");
    const auto byte_count=static_cast<std::streamsize>(output.size() * sizeof(RGB));
    if (!stream_.read(reinterpret_cast<char*>(scratch.data()),byte_count)) {
        throw std::runtime_error("PFM input ended or changed while reading its payload.");
    }
    const auto sample=[&](float encoded) {
        const float stored=swap_ ? byteswap_float(encoded) : encoded;
        if (!std::isfinite(stored)) {
            if (finite_only) throw std::runtime_error("This stage requires finite source color.");
            return stored;  // Preserve the defined passthrough for the existing stages.
        }
        const double physical=static_cast<double>(stored) * scale_;
        if (std::abs(physical)>input_limit) {
            throw std::runtime_error("PFM sample is outside this stage's documented color domain.");
        }
        return static_cast<float>(physical);
    };
    for (std::size_t i=0; i<output.size(); ++i) {
        const auto& rgb=scratch[i];
        output[i]={sample(rgb[0]),sample(rgb[1]),sample(rgb[2]),1.0f};
    }
    remaining_-=output.size();
}

PfmOutput::PfmOutput(std::filesystem::path destination, Extent extent)
    : destination_(std::move(destination)), remaining_(extent.pixels()) {
    auto folder=destination_.parent_path();
    if (folder.empty()) folder=".";
    if (destination_.filename().empty() || !std::filesystem::is_directory(folder) ||
        std::filesystem::exists(std::filesystem::symlink_status(destination_))) {
        throw std::runtime_error("Output must be a new file in an existing directory.");
    }
    std::random_device random;
    for (unsigned attempt=0; attempt<8; ++attempt) {
        temporary_=folder / (".rusty-nr-" + std::to_string(random()) + ".tmp");
        stream_=exclusive_file(temporary_);
        if (stream_) break;
    }
    if (!stream_) {
        temporary_.clear();  // Never delete a file we did not create.
        throw std::runtime_error("Could not create an exclusive temporary output.");
    }
    if (std::fprintf(stream_,"PF\n%u %u\n-1.0\n", static_cast<unsigned>(extent.width),
                     static_cast<unsigned>(extent.height))<0) {
        std::fclose(stream_);
        stream_=nullptr;
        std::error_code error;
        std::filesystem::remove(temporary_,error);
        throw std::runtime_error("Could not write the PFM header.");
    }
}

PfmOutput::~PfmOutput() {
    if (stream_) std::fclose(stream_);
    if (!temporary_.empty()) {
        std::error_code error;
        std::filesystem::remove(temporary_,error);
    }
}

void PfmOutput::write(std::span<const Pixel> pixels, std::span<RGB> scratch) {
    if (pixels.size()>remaining_ || pixels.size()>scratch.size()) throw std::logic_error("Invalid PFM write extent.");
    for (std::size_t i=0; i<pixels.size(); ++i) scratch[i]={pixels[i].r,pixels[i].g,pixels[i].b};
    if (std::fwrite(scratch.data(),sizeof(RGB),pixels.size(),stream_)!=pixels.size()) {
        throw std::runtime_error("Could not write the complete PFM output.");
    }
    remaining_-=pixels.size();
}

void PfmOutput::commit() {
    if (remaining_!=0 || !stream_) throw std::logic_error("Incomplete PFM output cannot be published.");
    if (std::fclose(std::exchange(stream_,nullptr))!=0) throw std::runtime_error("Could not close the complete PFM output.");
    promote_file(temporary_,destination_);
#ifdef _WIN32
    temporary_.clear();  // Move consumed the temporary path.
#endif
}
}
