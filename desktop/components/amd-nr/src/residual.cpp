// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 3zwr1 (AMDNR), for the source algorithm.
// Modified offline standalone port of AmdPreSr.cpp ResolveShader.
#include "residual.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rnr {
namespace {
using Colour = std::array<float,3>;
Colour rgb(Pixel p) { return {p.r,p.g,p.b}; }

float low_pos(std::uint32_t p,std::uint32_t low,std::uint32_t full) {
    return (static_cast<float>(p)+0.5f)*static_cast<float>(low)/static_cast<float>(full)-0.5f;
}
int anchor(float value) { return static_cast<int>(std::floor(value)); }
int index_at(int i,std::uint32_t width) { return std::clamp(i,0,static_cast<int>(width)-1); }

struct Cubic {
    int pixel;
    float t;
    std::array<float,4> weights;
};

Cubic taps(float position) {
    const auto a=anchor(position);
    const float t=position-static_cast<float>(a), s=t*t, q=s*t;
    return {a,t,{-0.5f*q+s-0.5f*t,1.5f*q-2.5f*s+1.0f,-1.5f*q+2.0f*s+0.5f*t,0.5f*q-0.5f*s}};
}
float blend(float a,float b,float t) { return a+(b-a)*t; }

Pixel resolve_pixel(Pixel original,const Cubic& x,const Cubic& y,
                    std::span<const Pixel> lower,std::span<const Pixel> edited,ResolveWork work,
                    ResolveControls control,float edge) {
    const auto address=[&](int col,int row) {
        const auto global=static_cast<std::uint32_t>(index_at(row,work.low.height));
        return static_cast<std::size_t>(global-work.first_low)*work.low.width+
            static_cast<std::size_t>(index_at(col,work.low.width));
    };
    const Colour c=rgb(original);
    Colour residual{}, min_edit{1.0e30f,1.0e30f,1.0e30f}, max_edit{-1.0e30f,-1.0e30f,-1.0e30f};
    std::array<Colour,4> footprint{};
    for (std::size_t j=0;j<4;++j) {
        for (std::size_t i=0;i<4;++i) {
            const auto cell=address(x.pixel+static_cast<int>(i)-1,y.pixel+static_cast<int>(j)-1);
            const auto base=rgb(lower[cell]), post=rgb(edited[cell]);
            const float w=x.weights[i]*y.weights[j];
            const bool central=i>=1&&i<=2&&j>=1&&j<=2;
            if (central) footprint[(j-1)*2+(i-1)]=base;
            for (std::size_t k=0;k<3;++k) {
                const float d=post[k]-base[k];
                residual[k]+=d*w;
                if (central) {
                    min_edit[k]=std::min(min_edit[k],d);
                    max_edit[k]=std::max(max_edit[k],d);
                }
            }
        }
    }
    Colour centre{}, direction{};
    float displacement=0.0f;
    for (std::size_t k=0;k<3;++k) {
        centre[k]=0.5f*(max_edit[k]+min_edit[k]);
        const float extent=std::max(0.5f*(max_edit[k]-min_edit[k]),1.0e-6f);
        direction[k]=residual[k]-centre[k];
        displacement=std::max(displacement,std::abs(direction[k]/extent));
    }
    if (std::isfinite(displacement)&&displacement>1.0f) {
        for (std::size_t k=0;k<3;++k) residual[k]=centre[k]+direction[k]/displacement;
    }
    float disagreement=0.0f, peak=0.0f, edit_peak=0.0f;
    for (std::size_t k=0;k<3;++k) {
        const float guide=blend(blend(footprint[0][k],footprint[1][k],x.t),
                                blend(footprint[2][k],footprint[3][k],x.t),y.t);
        const float magnitude=std::max(std::abs(c[k]),std::abs(guide));
        disagreement=std::max(disagreement,std::abs(c[k]-guide)/std::max(magnitude,1.0e-5f));
        peak=std::max(peak,magnitude);
        residual[k]*=control.strength;
        edit_peak=std::max(edit_peak,std::abs(residual[k]));
    }
    const float t=std::clamp((disagreement-0.15f)/0.6f,0.0f,1.0f);
    const float confidence=1.0f-t*t*(3.0f-2.0f*t);
    const float bound=control.limit*peak;
    const float scale=(bound>0.0f&&edit_peak>bound?bound/edit_peak:1.0f)*confidence*edge;
    const auto channel=[&](std::size_t k) { return std::clamp(c[k]+residual[k]*scale,0.0f,65504.0f); };
    return {channel(0),channel(1),channel(2),original.a};
}

struct Column { Cubic weights; float edge; };

float unit_edge(std::uint32_t at,std::uint32_t length) {
    const float u=(static_cast<float>(at)+0.5f)/static_cast<float>(length);
    return std::min(u,1.0f-u);
}

void verify_close(Pixel value,Pixel expected) {
    const auto xx=rgb(value), yy=rgb(expected);
    for (std::size_t i=0;i<3;++i) {
        if (!std::isfinite(xx[i])||std::abs(xx[i]-yy[i])>1.0e-5f) {
            throw std::runtime_error("Spatial resolve disagrees with the independent edge vector.");
        }
    }
    if (value.a!=expected.a) throw std::runtime_error("Spatial resolve did not preserve the original alpha.");
}
}

ResolveWork resolve_window(Extent full,Extent low,std::uint32_t first,std::uint32_t rows) {
    if (!full.width||!full.height||!low.width||!low.height||low.width>full.width||low.height>full.height||
        full.width>16384||full.height>16384||first>=full.height||!rows||rows>full.height-first||
        static_cast<std::size_t>(rows)*full.width>max_batch) {
        throw std::invalid_argument("Invalid residual frame/window; low planes may not exceed the full frame.");
    }
    // Include an extra halo on each side to tolerate CPU/GPU rounding at texel boundaries.
    const auto start=static_cast<std::uint32_t>(index_at(anchor(low_pos(first,low.height,full.height))-2,low.height));
    const auto end=static_cast<std::uint32_t>(index_at(anchor(low_pos(first+rows-1,low.height,full.height))+3,low.height));
    return {full,low,first,rows,start,end-start+1};
}

void validate_resolve(std::span<const Pixel> full,std::span<const Pixel> low_base,
                      std::span<const Pixel> low_edited,std::span<Pixel> output,
                      ResolveWork work,ResolveControls controls) {
    const auto expected=resolve_window(work.full,work.low,work.first_full,work.full_rows);
    const auto in_range=[](float x,float upper) { return x>=0.0f&&x<=upper; };
    if (work.first_low!=expected.first_low||work.low_rows!=expected.low_rows||
        full.size()!=work.output_count()||output.size()!=full.size()||
        low_base.size()!=work.low_count()||low_edited.size()!=low_base.size()||
        !in_range(controls.strength,1.0f)||!in_range(controls.limit,1.0f)||!in_range(controls.fade,0.5f)) {
        throw std::invalid_argument("Invalid residual planes or non-finite/out-of-range control.");
    }
}

void resolve_cpu(std::span<const Pixel> full,std::span<const Pixel> low_base,
                 std::span<const Pixel> low_edited,std::span<Pixel> output,
                 ResolveWork work,ResolveControls controls) {
    validate_resolve(full,low_base,low_edited,output,work,controls);
    const bool fading=controls.fade>0.0f;
    std::vector<Column> columns(work.full.width);
    for (std::uint32_t x=0;x<work.full.width;++x) {
        columns[x]={taps(low_pos(x,work.low.width,work.full.width)),fading?unit_edge(x,work.full.width):0.0f};
    }
    for (std::uint32_t row=0;row<work.full_rows;++row) {
        const auto y=work.first_full+row;
        const auto coeff=taps(low_pos(y,work.low.height,work.full.height));
        const float yedge=fading?unit_edge(y,work.full.height):0.0f;
        for (std::uint32_t x=0;x<work.full.width;++x) {
            const auto at=static_cast<std::size_t>(row)*work.full.width+x;
            const auto& column=columns[x];
            const float edge=fading?std::min(std::min(column.edge,yedge)/controls.fade,1.0f):1.0f;
            output[at]=resolve_pixel(full[at],column.weights,coeff,low_base,low_edited,work,controls,edge);
        }
    }
}

std::size_t self_test_resolve(Stage& stage) {
    // Independent arithmetic: uniform base + [.2,.4,.6], bounded to max .25
    // by a shared factor, retaining colour ratios; border fade = .25.
    const std::array full{Pixel{1,1,1,0.25f},Pixel{1,1,1,0.5f},Pixel{4,4,4,0.75f},Pixel{1,1,1,1}};
    const std::array low{Pixel{1,1,1,1}};
    const std::array edited{Pixel{1.2f,1.4f,1.6f,1}};
    std::array<Pixel,4> output{};
    const auto work=resolve_window({4,1},{1,1},0,1);
    stage.resolve(full,low,edited,output,work,{1,0.25f,0.5f});
    verify_close(output[0],{1.02083333f,1.04166667f,1.0625f,0.25f});
    verify_close(output[1],{1.0625f,1.125f,1.1875f,0.5f});
    verify_close(output[2],{4,4,4,0.75f});  // high-contrast base mismatch suppresses transfer
    verify_close(output[3],{1.02083333f,1.04166667f,1.0625f,1});

    // Nonlinear middle edit from the four-tap polynomial. An all-zero inner
    // interval must stay zero despite the negative outer Catmull–Rom lobe.
    std::array<Pixel,8> source{},result{};
    source.fill({1,1,1,1});
    std::array<Pixel,4> before{},after{};
    before.fill({1,1,1,1});
    after=before;
    after[0]={2,2,2,1};
    stage.resolve(source,before,after,result,resolve_window({8,1},{4,1},0,1),{1,0,0});
    verify_close(result[0],{2,2,2,1});
    verify_close(result[1],{1.796875f,1.796875f,1.796875f,1});
    verify_close(result[2],{1.203125f,1.203125f,1.203125f,1});
    verify_close(result[3],{1,1,1,1});
    return 8;
}
}
