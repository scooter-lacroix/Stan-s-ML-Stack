// SPDX-License-Identifier: GPL-3.0-or-later
#include "pfm.hpp"
#include "residual.hpp"
#include "stage.hpp"
#include "temporal-file.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace rnr;
using Path = std::filesystem::path;
using Options = std::map<std::string, Path, std::less<>>;
constexpr std::string_view revision="f1fbfac5846987aae5adbf41a980aea82006a11d";

std::string ascii(const Path& value) {
    const auto text=value.u8string();
    return {text.begin(),text.end()};
}

const Path& require(const Options& options, std::string_view key) {
    const auto found=options.find(key);
    if (found==options.end()) throw std::invalid_argument("A required CLI option is missing.");
    return found->second;
}

Backend parse_backend(const Options& options) {
    const auto value=ascii(require(options,"--backend"));
    if (value=="cpu") return Backend::cpu;
    if (value=="warp") return Backend::warp;
    if (value=="hardware") return Backend::hardware;
    throw std::invalid_argument("Backend must be cpu, warp, or hardware.");
}

AdapterIdentity parse_adapter_identity(std::string_view text) {
    if (text.size()!=24 || !std::all_of(text.begin(),text.end(),[](char c) {
        return (c>='0' && c<='9') || (c>='a' && c<='f');
    })) throw std::invalid_argument("The expected hardware adapter identity is invalid.");
    const auto word=[&](std::size_t start) {
        std::uint32_t number=0;
        const auto first=text.data()+start;
        const auto [end,error]=std::from_chars(first,first+8,number,16);
        if (error!=std::errc{} || end!=first+8) {
            throw std::invalid_argument("The expected hardware adapter identity is invalid.");
        }
        return number;
    };
    const AdapterIdentity result{word(0),word(8),word(16)};
    if (!result.valid()) throw std::invalid_argument("The expected hardware adapter identity is invalid.");
    return result;
}

std::optional<AdapterIdentity> image_adapter(const Options& options,Backend backend,bool dispatch) {
    const auto entry=options.find("--expected-adapter");
    if (entry==options.end()) return std::nullopt;
    if (backend!=Backend::hardware || !dispatch) {
        throw std::invalid_argument("An expected adapter is allowed only for hardware dispatch.");
    }
    return parse_adapter_identity(ascii(entry->second));
}

// The ordinary standalone/WARP JSON contract contains no session identifier.
std::string adapter_receipt(std::optional<AdapterIdentity> actual,bool private_output) {
    if (!private_output) return {};
    if (!actual || !actual->valid()) throw std::runtime_error("No valid hardware adapter proof was returned.");
    static constexpr std::string_view hex="0123456789abcdef";
    std::string result=",\"adapterIdentity\":\"";
    for (const auto word : std::array{actual->vendor,actual->high,actual->low}) {
        for (int shift=28;shift>=0;shift-=4) result+=hex[(word>>shift)&15];
    }
    return result+'"';
}

float control(const Options& options, std::string_view name, float upper=1.0f, float lower=0.0f) {
    const auto value=ascii(require(options,name));
    float parsed=0;
    const auto [end,error]=std::from_chars(value.data(),value.data()+value.size(),parsed);
    if (error!=std::errc{} || end!=value.data()+value.size() || !std::isfinite(parsed) || parsed<lower || parsed>upper) {
        throw std::invalid_argument("Processing controls must be finite and within the documented bounds.");
    }
    return parsed;
}

Operation parse_transfer(const Options& options) {
    const auto value=ascii(require(options,"--curve"));
    if (value=="srgb-decode") return Operation::srgb_decode;
    if (value=="srgb-encode") return Operation::srgb_encode;
    if (value=="gamma22-decode") return Operation::gamma_decode;
    if (value=="gamma22-encode") return Operation::gamma_encode;
    throw std::invalid_argument("Curve must be srgb-decode, srgb-encode, gamma22-decode or gamma22-encode.");
}

void json_string(std::ostream& stream, std::string_view value) {
    static constexpr std::string_view hex="0123456789abcdef";
    stream<<'"';
    for (const unsigned char c : value) {
        if (c=='"' || c=='\\') stream<<'\\'<<static_cast<char>(c);
        else if (c<32) stream<<"\\u00"<<hex[c>>4]<<hex[c&15];
        else stream<<static_cast<char>(c);
    }
    stream<<'"';
}

template<class Char>
Options read_options(int argc, Char** argv, int expected) {
    if (argc!=expected) throw std::invalid_argument("Wrong number of options. See --help.");
    Options result;
    for(int i=2;i<argc;i+=2) {
        const auto flag=ascii(Path(argv[i]));
        if (!flag.starts_with("--") || !result.emplace(flag,Path(argv[i+1])).second) {
            throw std::invalid_argument("Duplicate or invalid CLI option.");
        }
    }
    return result;
}

template<class Char>
Options read_image_options(int argc,Char** argv,int base) {
    const bool with_adapter=argc==base+2;
    auto options=read_options(argc,argv,with_adapter ? base+2 : base);
    if (options.contains("--expected-adapter")!=with_adapter) {
        throw std::invalid_argument("Unexpected image operation option.");
    }
    return options;
}

void process_images(const Options& options, Backend backend, Parameters p) {
    const bool mix=p.operation==Operation::mix;
    const bool dispatch=!passthrough(p);
    const bool active_mix=mix&&dispatch;
    const auto expected=image_adapter(options,backend,dispatch);
    PfmInput source(require(options,mix?"--denoised":"--input"));
    std::unique_ptr<PfmInput> baseline;
    if (mix) {
        baseline=std::make_unique<PfmInput>(require(options,"--base"));
        if (baseline->extent()!=source.extent()) {
            throw std::runtime_error("Baseline and denoised images must have the same dimensions.");
        }
    }
    const auto total=source.extent().pixels();
    std::unique_ptr<Stage> stage;
    if (dispatch) stage=make_stage(backend,expected);
    const auto proof=stage ? adapter_receipt(stage->adapter_identity(),expected.has_value()) : std::string{};
    // Keep processing memory bounded regardless of the frame extent.
    const auto capacity=std::min(max_batch,total);
    std::vector<RGB> scratch(capacity);
    std::vector<Pixel> src(capacity),base(active_mix?capacity:0),out(stage?capacity:0);
    PfmOutput result(require(options,"--output"),source.extent());
    for (std::size_t offset=0; offset<total;) {
        const auto count=std::min(capacity,total-offset);
        const auto source_batch=std::span(src).first(count);
        source.read(source_batch,scratch,mix?65504.0f:1.0f);
        if (stage) {
            const auto original=std::span(base).first(active_mix?count:0);
            if (active_mix) baseline->read(original,scratch,65504.0f);
            const auto result_batch=std::span(out).first(count);
            stage->run(source_batch,original,result_batch,p);
            result.write(result_batch,scratch);
        } else result.write(source_batch,scratch);
        offset+=count;
    }
    result.commit();
    const auto [width,height]=source.extent();
    std::cout<<"{\"schemaVersion\":1,\"status\":\"completed\",\"operation\":\""<<(mix?"mix":"transfer")
             <<"\",\"backend\":\""<<backend_name(backend)<<"\",\"dispatched\":"
             <<(stage?"true":"false")<<",\"width\":"<<width<<",\"height\":"<<height<<",\"pixels\":"<<total<<proof<<"}\n";
}

void process_residual(const Options& options, Backend backend, ResolveControls controls) {
    const auto expected=image_adapter(options,backend,true);
    PfmInput full(require(options,"--base")), lower(require(options,"--low-base")),
             edited(require(options,"--low-edited"));
    if (lower.extent()!=edited.extent()) throw std::runtime_error("Low-resolution PFM inputs must match.");
    const auto extent=full.extent();
    const auto low=lower.extent();
    const auto band=static_cast<std::uint32_t>(max_batch/extent.width);
    // Validate dimensions before creating an output or backend.
    (void)resolve_window(extent,low,0,std::min(extent.height,band));
    auto stage=make_stage(backend,expected);
    const auto proof=adapter_receipt(stage->adapter_identity(),expected.has_value());
    PfmOutput result(require(options,"--output"),extent);
    std::vector<Pixel> source,base_pixels,edited_pixels,output;
    std::vector<RGB> scratch;
    for(std::uint32_t row=0;row<extent.height;) {
        const auto work=resolve_window(extent,low,row,std::min(extent.height-row,band));
        source.resize(work.output_count());
        output.resize(source.size());
        base_pixels.resize(work.low_count());
        edited_pixels.resize(base_pixels.size());
        scratch.resize(std::max(source.size(),base_pixels.size()));
        full.read(source,scratch,65504.0f,true);
        lower.seek_row(work.first_low);
        lower.read(base_pixels,scratch,65504.0f,true);
        edited.seek_row(work.first_low);
        edited.read(edited_pixels,scratch,65504.0f,true);
        stage->resolve(source,base_pixels,edited_pixels,output,work,controls);
        result.write(output,scratch);
        row+=work.full_rows;
    }
    result.commit();
    std::cout<<"{\"schemaVersion\":1,\"status\":\"completed\",\"operation\":\"residual\",\"backend\":\""
             <<backend_name(backend)<<"\",\"dispatched\":true,\"width\":"<<extent.width
             <<",\"height\":"<<extent.height<<",\"pixels\":"<<extent.pixels()<<proof<<"}\n";
}

bool choice(const Options& options,std::string_view name,std::string_view yes,std::string_view no) {
    const auto value=ascii(require(options,name));
    if (value==yes) return true;
    if (value==no) return false;
    throw std::invalid_argument("Invalid choice for "+std::string(name)+".");
}

void process_temporal(const Options& options) {
    const auto backend=parse_backend(options);
    const TemporalControls p{control(options,"--alpha"),control(options,"--cap"),
        control(options,"--jitter-x",4.0f,-4.0f),control(options,"--jitter-y",4.0f,-4.0f),
        choice(options,"--depth","reversed","normal"),choice(options,"--reset","yes","no")};
    const auto history=options.find("--history");
    const auto prior=options.find("--previous-geometry");
    const bool prior_pair=history!=options.end();
    if (prior_pair!=(prior!=options.end()) || (!p.reset && !prior_pair)) {
        throw std::invalid_argument("Carry forward requires both the previous geometry and previous history.");
    }
    const auto expected=image_adapter(options,backend,true);
    const std::size_t count=11u+(prior_pair ? 2u : 0u)+(expected ? 1u : 0u);
    if (options.size()!=count) throw std::invalid_argument("Unexpected temporal operation option.");
    const TemporalPaths paths{require(options,"--base"),require(options,"--edited"),require(options,"--geometry"),
        prior_pair ? history->second : Path{},prior_pair ? prior->second : Path{},require(options,"--output-dir")};
    const auto result=temporal_files(paths,backend,p,expected);
    const auto e=result.extent;
    const auto proof=adapter_receipt(result.adapter,expected.has_value());
    std::cout<<"{\"schemaVersion\":1,\"status\":\"completed\",\"operation\":\"temporal\",\"backend\":\""
             <<backend_name(backend)<<"\",\"dispatched\":true,\"historyEligible\":"
             <<(needs_history(p)?"true":"false")<<",\"width\":"<<e.width
             <<",\"height\":"<<e.height<<",\"pixels\":"<<e.pixels()<<proof<<"}\n";
}

template<class Char>
int entry(int argc, Char** argv) {
    try {
        const auto command=argc>1 ? ascii(Path(argv[1])) : "--help";
        if (command=="--help" && argc<=2) {
            std::cout<<"rusty-amd-nr-stage: standalone, offline AMDNR image stages (not neural inference)\n"
                "  version\n  probe --backend cpu|warp|hardware\n  self-test --backend cpu|warp|hardware\n"
                "  mix --backend BACKEND --base BASE.pfm --denoised DENOISED.pfm --output NEW.pfm --detail [0,1] --colour [0,1]\n"
                "  transfer --backend BACKEND --input INPUT.pfm --output NEW.pfm --curve "
                "srgb-decode|srgb-encode|gamma22-decode|gamma22-encode\n"
                "  residual --backend BACKEND --base FULL.pfm --low-base BASE.pfm --low-edited EDITED.pfm --output NEW.pfm "
                "--strength [0,1] --limit [0,1] --fade [0,0.5]\n"
                "  temporal-self-test --backend cpu|warp|hardware\n"
                "  temporal --backend BACKEND --base BASE.pfm --edited EDITED.pfm --geometry GUIDE.pfm "
                "[--history HISTORY.pfm --previous-geometry PRIOR_GUIDE.pfm] --output-dir NEW_DIR "
                "--alpha [0,1] --cap [0,1] --jitter-x [-4,4] --jitter-y [-4,4] --depth normal|reversed --reset yes|no\n"
                "  Carry forward (--reset no) requires both prior-frame inputs. Reset needs only current-frame inputs.\n";
        } else if ((command=="version" || command=="--version") && argc==2) {
            std::cout<<"{\"schemaVersion\":1,\"component\":\"rusty-amd-nr-stage\",\"version\":\"0.1.0\","
                "\"scope\":\"offline-ported-image-stages-not-inference\",\"upstreamRevision\":\""<<revision<<"\"}\n";
        } else if (command=="probe" || command=="self-test" || command=="temporal-self-test") {
            const bool private_output=command=="self-test" && argc==6;
            const auto opts=read_options(argc,argv,private_output ? 6 : 4);
            const auto backend=parse_backend(opts);
            if (private_output && (backend!=Backend::hardware || ascii(require(opts,"--private-adapter-proof"))!="1")) {
                throw std::invalid_argument("Private adapter proof is only available for the hardware self-test.");
            }
            const auto stage=make_stage(backend);
            std::size_t cases=0;
            if (command=="self-test") cases=self_test(*stage);
            if (command=="temporal-self-test") cases=self_test_temporal(*stage);
            const auto proof=adapter_receipt(stage->adapter_identity(),private_output);
            std::cout<<"{\"schemaVersion\":1,\"operation\":\""<<command<<"\",\"backend\":\""<<backend_name(backend)
                <<"\",\"available\":true,\"vendorId\":"<<stage->vendor_id()<<",\"verifiedSamples\":"<<cases<<proof<<"}\n";
        } else if (command=="mix") {
            const auto opts=read_image_options(argc,argv,14);
            const auto backend=parse_backend(opts);
            const Parameters p{Operation::mix,control(opts,"--detail"),control(opts,"--colour")};
            process_images(opts,backend,p);
        } else if (command=="transfer") {
            const auto opts=read_image_options(argc,argv,10);
            process_images(opts,parse_backend(opts),{parse_transfer(opts)});
        } else if (command=="residual") {
            const auto opts=read_image_options(argc,argv,18);
            const ResolveControls controls{control(opts,"--strength"),control(opts,"--limit"),control(opts,"--fade",0.5f)};
            process_residual(opts,parse_backend(opts),controls);
        } else if (command=="temporal") {
            if (argc<24 || argc>30 || argc%2!=0) throw std::invalid_argument("Wrong number of temporal options.");
            process_temporal(read_options(argc,argv,argc));
        } else {
            throw std::invalid_argument("Unknown command. See --help.");
        }
        return 0;
    } catch (const StaleAdapter& error) {
        std::cerr<<"{\"schemaVersion\":1,\"status\":\"stale-adapter\",\"detail\":";
        json_string(std::cerr,error.what());
        std::cerr<<"}\n";
        return stale_adapter_exit;
    } catch (const std::invalid_argument& error) {
        std::cerr<<"{\"schemaVersion\":1,\"status\":\"invalid-arguments\",\"detail\":";
        json_string(std::cerr,error.what());
        std::cerr<<"}\n";
        return 2;
    } catch (const std::filesystem::filesystem_error&) {
        std::cerr<<"{\"schemaVersion\":1,\"status\":\"failed\",\"detail\":\"Local file operation failed.\"}\n";
        return 1;
    } catch (const std::exception& error) {
        std::cerr<<"{\"schemaVersion\":1,\"status\":\"failed\",\"detail\":";
        json_string(std::cerr,error.what());
        std::cerr<<"}\n";
        return 1;
    }
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) { return entry(argc,argv); }
#else
int main(int argc, char** argv) { return entry(argc,argv); }
#endif
