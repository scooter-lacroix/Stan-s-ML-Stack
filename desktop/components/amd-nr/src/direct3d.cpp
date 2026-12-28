// SPDX-License-Identifier: GPL-3.0-or-later
// Algorithm attribution: 3zwr1 (AMDNR), Copyright (c) 2026.
// New standalone shader and device wrapper; no external surfaces or processes.
#include "stage.hpp"
#include "residual.hpp"
#include "residual-hlsl.hpp"
#include "temporal.hpp"
#include "temporal-hlsl.hpp"
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <algorithm>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>

namespace rnr {
namespace {
using Microsoft::WRL::ComPtr;

constexpr char source_code[] = R"HLSL(
StructuredBuffer<float4> sourcePixels : register(t0);
StructuredBuffer<float4> referencePixels : register(t1);
RWStructuredBuffer<float4> destination : register(u0);
cbuffer Settings : register(b0) {
    uint pixelCount;
    uint operation;
    float detailWeight;
    float colourWeight;
};

float luminance(float3 colour) {
    return dot(colour,float3(0.2126,0.7152,0.0722));
}

float signedTransfer(float v) {
    if (!isfinite(v)) return v;
    float x=abs(v);
    float y;
    if (operation==1)
        y=x<=0.04045 ? x/12.92 : pow((x+0.055)/1.055,2.4);
    else if (operation==2)
        y=x<=0.0031308 ? x*12.92 : 1.055*pow(x,1.0/2.4)-0.055;
    else if (operation==3)
        y=pow(x,2.2);
    else
        y=pow(x,1.0/2.2);
    return sign(v)*y;
}

[numthreads(128,1,1)]
void compute(uint3 thread : SV_DispatchThreadID) {
    uint index=thread.x;
    if(index>=pixelCount) return;
    const float4 source=sourcePixels[index];
    if(operation!=0) {
        destination[index]=float4(signedTransfer(source.x),signedTransfer(source.y),
                                  signedTransfer(source.z),source.w);
        return;
    }
    const float3 original=referencePixels[index].xyz;
    if(!all(isfinite(source.xyz)) || !all(isfinite(original))) {
        destination[index]=source;
        return;
    }
    const float originalY=luminance(original);
    const float sourceY=luminance(source.xyz);
    const float targetY=lerp(originalY,sourceY,detailWeight);
    const float3 preserved=original*(targetY/max(originalY,0.00001));
    const float3 modelColour=source.xyz*(targetY/max(sourceY,0.00001));
    destination[index]=float4(clamp(lerp(preserved,modelColour,colourWeight),-65504.0,65504.0),source.w);
}
)HLSL";

void require(HRESULT value, const char* action) {
    if (FAILED(value)) throw std::runtime_error(std::string(action) + " failed (" +
        std::to_string(static_cast<unsigned long>(value)) + ").");
}

class SystemModule {
public:
    explicit SystemModule(const wchar_t* name) :
        handle_(LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        if (!handle_) throw std::runtime_error("A required Windows Direct3D system module is unavailable.");
    }
    ~SystemModule() { FreeLibrary(handle_); }
    SystemModule(const SystemModule&) = delete;
    SystemModule& operator=(const SystemModule&) = delete;
    template<class T> T entry(const char* name) const {
        const auto address=GetProcAddress(handle_, name);
        if (!address) throw std::runtime_error("A required Windows Direct3D system entry point is unavailable.");
        return std::bit_cast<T>(address);
    }
private:
    HMODULE handle_;
};

AdapterIdentity hardware_identity(IDXGIAdapter1& adapter) {
    DXGI_ADAPTER_DESC1 desc{};
    require(adapter.GetDesc1(&desc),"Reading hardware adapter identity");
    if ((desc.Flags&DXGI_ADAPTER_FLAG_SOFTWARE)!=0) {
        throw std::runtime_error("Requested hardware Direct3D device is software; no fallback was used.");
    }
    const AdapterIdentity result{desc.VendorId,static_cast<std::uint32_t>(desc.AdapterLuid.HighPart),
                                 desc.AdapterLuid.LowPart};
    if (!result.valid()) throw std::runtime_error("Windows did not identify the hardware adapter.");
    return result;
}

AdapterIdentity expected_hardware_identity(IDXGIAdapter1& adapter) {
    try { return hardware_identity(adapter); }
    catch (const std::runtime_error&) { throw StaleAdapter(); }
}

ComPtr<IDXGIAdapter1> exact_adapter(const SystemModule& dxgi,AdapterIdentity expected) {
    const auto create=dxgi.entry<decltype(&CreateDXGIFactory2)>("CreateDXGIFactory2");
    ComPtr<IDXGIFactory4> factory;
    require(create(0,IID_PPV_ARGS(factory.GetAddressOf())),"Opening the Windows graphics adapter list");
    ComPtr<IDXGIAdapter1> adapter;
    const LUID luid{expected.low,std::bit_cast<LONG>(expected.high)};
    if (FAILED(factory->EnumAdapterByLuid(luid,IID_PPV_ARGS(adapter.GetAddressOf()))) || !adapter) {
        throw StaleAdapter();
    }
    if (expected_hardware_identity(*adapter.Get())!=expected) throw StaleAdapter();
    return adapter;
}

struct GpuSettings {
    UINT count;
    UINT operation;
    float detail;
    float colour;
};
static_assert(sizeof(GpuSettings) == 16);
struct GpuResolve {
    UINT width,height,low_width,low_height;
    UINT first_full,first_low,count,padding;
    float strength,cap,fade,unused;
};
static_assert(sizeof(GpuResolve) == 48);
struct GpuTemporal {
    UINT width,height,first,geometry_first;
    UINT count,inverted_depth,reset,padding;
    float alpha,cap,jitter_x,jitter_y;
};
static_assert(sizeof(GpuTemporal) == 48);

class Direct3dStage final : public Stage {
public:
    Direct3dStage(Backend backend,std::optional<AdapterIdentity> expected) : runtime_(L"d3d11.dll") {
        ComPtr<IDXGIAdapter1> selected;
        if (expected) selected=exact_adapter(dxgi_runtime_.emplace(L"dxgi.dll"),*expected);
        const auto type=selected ? D3D_DRIVER_TYPE_UNKNOWN :
            (backend==Backend::warp ? D3D_DRIVER_TYPE_WARP : D3D_DRIVER_TYPE_HARDWARE);
        const D3D_FEATURE_LEVEL wanted=D3D_FEATURE_LEVEL_11_0;
        const auto create=runtime_.entry<decltype(&D3D11CreateDevice)>("D3D11CreateDevice");
        const auto created=create(selected.Get(),type,nullptr,0,&wanted,1,D3D11_SDK_VERSION,
                                  &device_,nullptr,&context_);
        if (expected && FAILED(created)) throw StaleAdapter();
        require(created,"Creating the requested Direct3D 11 device");
        try {
            read_adapter(backend,expected);
        } catch (const std::runtime_error&) {
            if (expected) throw StaleAdapter();
            throw;
        }
        shader_=make_shader(source_code,sizeof(source_code)-1,"rusty-amd-nr-stage");
    }

    std::uint32_t vendor_id() const noexcept override { return vendor_; }
    std::optional<AdapterIdentity> adapter_identity() const noexcept override { return hardware_; }

    void run(std::span<const Pixel> source, std::span<const Pixel> baseline,
             std::span<Pixel> output, Parameters p) override {
        const bool mix = p.operation == Operation::mix;
        if (source.size() != output.size() || source.size() > max_batch ||
            (mix && !passthrough(p) && source.size() != baseline.size())) {
            throw std::invalid_argument("Bad Direct3D batch length.");
        }
        if (source.empty()) return;
        if (passthrough(p)) {
            std::copy(source.begin(), source.end(), output.begin());
            return;
        }
        prepare(source.size(), mix, false);
        const GpuSettings params{static_cast<UINT>(source.size()), static_cast<UINT>(p.operation), p.detail, p.colour};
        set_constants(parameters_,params);
        upload(src_.Get(),source);
        if (mix) upload(base_.Get(),baseline);
        execute(shader_.Get(),parameters_.Get(),mix ? base_view_.Get() : nullptr,nullptr,output);
    }

    void resolve(std::span<const Pixel> full,std::span<const Pixel> low_base,
                 std::span<const Pixel> low_edited,std::span<Pixel> output,
                 ResolveWork work,ResolveControls controls) override {
        validate_resolve(full,low_base,low_edited,output,work,controls);
        if (!residual_shader_) residual_shader_=make_shader(residual_hlsl,sizeof(residual_hlsl)-1,"rusty-amd-nr-residual");
        prepare(std::max(full.size(),low_base.size()),true,true);
        const GpuResolve params{work.full.width,work.full.height,work.low.width,work.low.height,
            work.first_full,work.first_low,static_cast<UINT>(full.size()),0,
            controls.strength,controls.limit,controls.fade,0};
        set_constants(residual_parameters_,params);
        upload(src_.Get(),full);
        upload(base_.Get(),low_base);
        upload(edited_.Get(),low_edited);
        execute(residual_shader_.Get(),residual_parameters_.Get(),base_view_.Get(),edited_view_.Get(),output);
    }

    void set_temporal_history(Extent frame,std::vector<Pixel> previous) override {
        validate_history(frame,previous);
        previous_view_.Reset();
        history_extent_={};
        if (previous.empty()) return;
        D3D11_TEXTURE2D_DESC desc{};
        desc.Width=frame.width;
        desc.Height=frame.height;
        desc.MipLevels=1;
        desc.ArraySize=1;
        desc.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;
        desc.SampleDesc.Count=1;
        desc.Usage=D3D11_USAGE_IMMUTABLE;
        desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        D3D11_SUBRESOURCE_DATA initial{previous.data(),static_cast<UINT>(frame.width*sizeof(Pixel)),0};
        ComPtr<ID3D11Texture2D> uploaded;
        require(device_->CreateTexture2D(&desc,&initial,&uploaded),"Creating the one-frame GPU history");
        require(device_->CreateShaderResourceView(uploaded.Get(),nullptr,&previous_view_),"Binding GPU history");
        history_extent_=frame;
    }

    void temporal(std::span<const Pixel> edited,std::span<const Pixel> base,
                  std::span<const Pixel> geometry,std::span<Pixel> combined,
                  TemporalBand work,TemporalControls controls) override {
        validate_temporal(edited,base,geometry,combined,work,controls,history_extent_);
        if (!temporal_shader_) {
            temporal_shader_=make_shader(temporal_hlsl,sizeof(temporal_hlsl)-1,"rusty-amd-nr-temporal");
        }
        const bool use=needs_history(controls);
        prepare(std::max(combined.size(),geometry.size()),use,use);
        const GpuTemporal params{work.frame.width,work.frame.height,work.first,work.geometry_first,
            static_cast<UINT>(edited.size()),controls.inverted_depth?1u:0u,controls.reset?1u:0u,0,
            controls.alpha,controls.cap,controls.jitter_x,controls.jitter_y};
        set_constants(temporal_parameters_,params);
        upload(src_.Get(),edited);
        if (use) {
            upload(base_.Get(),base);
            upload(edited_.Get(),geometry);
        }
        execute(temporal_shader_.Get(),temporal_parameters_.Get(),use?base_view_.Get():nullptr,
                use?edited_view_.Get():nullptr,combined,use?previous_view_.Get():nullptr,edited.size());
    }

private:
    void read_adapter(Backend backend,std::optional<AdapterIdentity> expected) {
        ComPtr<IDXGIDevice> dxgi;
        ComPtr<IDXGIAdapter> adapter;
        require(device_.As(&dxgi),"Querying DXGI device");
        require(dxgi->GetAdapter(&adapter),"Reading the selected adapter");
        if (backend==Backend::hardware) {
            ComPtr<IDXGIAdapter1> detailed;
            require(adapter.As(&detailed),"Checking hardware adapter type");
            hardware_=hardware_identity(*detailed.Get());
            if (expected && hardware_!=expected) throw StaleAdapter();
            vendor_=hardware_->vendor;
        } else {
            DXGI_ADAPTER_DESC desc{};
            require(adapter->GetDesc(&desc),"Reading the WARP adapter vendor");
            vendor_=desc.VendorId;
        }
    }

    ComPtr<ID3D11ComputeShader> make_shader(const char* source,std::size_t bytes,const char* label) {
        const SystemModule compiler(L"d3dcompiler_47.dll");
        const auto compile=compiler.entry<decltype(&D3DCompile)>("D3DCompile");
        ComPtr<ID3DBlob> compiled, details;
        const auto status=compile(source,bytes,label,nullptr,nullptr,"compute","cs_5_0",
                                  D3DCOMPILE_OPTIMIZATION_LEVEL3|D3DCOMPILE_IEEE_STRICTNESS,
                                  0,&compiled,&details);
        if (FAILED(status)&&details&&details->GetBufferSize()>1) {
            const auto count=std::min<std::size_t>(details->GetBufferSize()-1,1024);
            throw std::runtime_error(std::string(label)+" shader compile failed: "+
                std::string(static_cast<const char*>(details->GetBufferPointer()),count));
        }
        require(status,"Compiling the app-owned stage");
        ComPtr<ID3D11ComputeShader> shader;
        require(device_->CreateComputeShader(compiled->GetBufferPointer(),compiled->GetBufferSize(),nullptr,&shader),
                "Creating the app-owned stage shader");
        return shader;
    }

    template<class T> void set_constants(ComPtr<ID3D11Buffer>& buffer,const T& value) {
        if (!buffer) {
            D3D11_BUFFER_DESC desc{};
            desc.ByteWidth=static_cast<UINT>(sizeof(T));
            desc.Usage=D3D11_USAGE_DEFAULT;
            desc.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
            require(device_->CreateBuffer(&desc,nullptr,&buffer),"Creating GPU parameter storage");
        }
        context_->UpdateSubresource(buffer.Get(),0,nullptr,&value,0,0);
    }

    void upload(ID3D11Buffer* buffer,std::span<const Pixel> chunk) {
        const D3D11_BOX region{0,0,0,static_cast<UINT>(chunk.size_bytes()),1,1};
        context_->UpdateSubresource(buffer,0,&region,chunk.data(),0,0);
    }

    void execute(ID3D11ComputeShader* stage,ID3D11Buffer* parameters,
                 ID3D11ShaderResourceView* second,ID3D11ShaderResourceView* third,std::span<Pixel> output,
                 ID3D11ShaderResourceView* fourth=nullptr,std::size_t work_items=0) {
        ID3D11ShaderResourceView* inputs[]{src_view_.Get(),second,third,fourth};
        ID3D11UnorderedAccessView* outputs[]{output_view_.Get()};
        context_->CSSetShader(stage,nullptr,0);
        context_->CSSetConstantBuffers(0,1,&parameters);
        context_->CSSetShaderResources(0,4,inputs);
        context_->CSSetUnorderedAccessViews(0,1,outputs,nullptr);
        context_->Dispatch((static_cast<UINT>(work_items?work_items:output.size())+127)/128,1,1);
        ID3D11ShaderResourceView* omitted_inputs[4]{};
        ID3D11UnorderedAccessView* omitted_outputs[1]{};
        context_->CSSetShaderResources(0,4,omitted_inputs);
        context_->CSSetUnorderedAccessViews(0,1,omitted_outputs,nullptr);
        const D3D11_BOX region{0,0,0,static_cast<UINT>(output.size_bytes()),1,1};
        context_->CopySubresourceRegion(staging_.Get(),0,0,0,0,result_.Get(),0,&region);
        D3D11_MAPPED_SUBRESOURCE mapped{};
        require(context_->Map(staging_.Get(),0,D3D11_MAP_READ,0,&mapped),"Reading the GPU result");
        std::memcpy(output.data(),mapped.pData,output.size_bytes());
        context_->Unmap(staging_.Get(),0);
    }

    D3D11_BUFFER_DESC buffer_desc(UINT binding) const {
        D3D11_BUFFER_DESC desc{};
        desc.ByteWidth = static_cast<UINT>(capacity_ * sizeof(Pixel));
        desc.Usage = D3D11_USAGE_DEFAULT;
        desc.BindFlags = binding;
        desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        desc.StructureByteStride = static_cast<UINT>(sizeof(Pixel));
        return desc;
    }

    void create_input(ComPtr<ID3D11Buffer>& buffer, ComPtr<ID3D11ShaderResourceView>& view) {
        auto desc = buffer_desc(D3D11_BIND_SHADER_RESOURCE);
        require(device_->CreateBuffer(&desc, nullptr, &buffer), "Creating GPU pixel input");
        D3D11_SHADER_RESOURCE_VIEW_DESC view_desc{};
        view_desc.Format = DXGI_FORMAT_UNKNOWN;
        view_desc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
        view_desc.Buffer.NumElements = static_cast<UINT>(capacity_);
        require(device_->CreateShaderResourceView(buffer.Get(), &view_desc, &view), "Binding GPU pixel input");
    }

    void prepare(std::size_t count, bool mix, bool third) {
        if (count > capacity_) {
            src_.Reset(); base_.Reset(); edited_.Reset(); result_.Reset(); staging_.Reset();
            src_view_.Reset(); base_view_.Reset(); edited_view_.Reset(); output_view_.Reset();
            capacity_ = count;
            create_input(src_, src_view_);
            auto desc = buffer_desc(D3D11_BIND_UNORDERED_ACCESS);
            require(device_->CreateBuffer(&desc, nullptr, &result_), "Creating GPU result storage");
            D3D11_UNORDERED_ACCESS_VIEW_DESC output_desc{};
            output_desc.Format = DXGI_FORMAT_UNKNOWN;
            output_desc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
            output_desc.Buffer.NumElements = static_cast<UINT>(capacity_);
            require(device_->CreateUnorderedAccessView(result_.Get(), &output_desc, &output_view_),
                    "Binding GPU result storage");
            desc.Usage = D3D11_USAGE_STAGING;
            desc.BindFlags = 0;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            desc.MiscFlags = 0;
            desc.StructureByteStride = 0;
            require(device_->CreateBuffer(&desc, nullptr, &staging_), "Creating CPU-readable result storage");
        }
        if (mix && !base_) create_input(base_, base_view_);
        if (third && !edited_) create_input(edited_,edited_view_);
    }

    SystemModule runtime_;
    std::optional<SystemModule> dxgi_runtime_;  // Destroy every D3D object before unloading it.
    ComPtr<ID3D11Device> device_;
    ComPtr<ID3D11DeviceContext> context_;
    ComPtr<ID3D11ComputeShader> shader_, residual_shader_, temporal_shader_;
    ComPtr<ID3D11Buffer> src_, base_, edited_, result_, staging_, parameters_, residual_parameters_, temporal_parameters_;
    ComPtr<ID3D11ShaderResourceView> src_view_, base_view_, edited_view_, previous_view_;
    Extent history_extent_{};
    ComPtr<ID3D11UnorderedAccessView> output_view_;
    std::size_t capacity_ = 0;
    std::uint32_t vendor_ = 0;
    std::optional<AdapterIdentity> hardware_;
};
}

std::unique_ptr<Stage> make_direct3d_stage(Backend backend,std::optional<AdapterIdentity> expected) {
    return std::make_unique<Direct3dStage>(backend,expected);
}
}
