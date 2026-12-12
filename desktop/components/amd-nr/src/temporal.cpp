// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 3zwr1 (AMDNR), for the source algorithm.
// Original shader credits hhkbble for the common-scalar residual floor fit.
// Modified standalone port of TemporalStabilityShader's noninterleaved residual branch.
#include "temporal.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace rnr {
namespace {
using Vec = std::array<float,3>;
Vec rgb(Pixel p) { return {p.r,p.g,p.b}; }
bool finite(Vec v) { return std::isfinite(v[0])&&std::isfinite(v[1])&&std::isfinite(v[2]); }
float max_abs(Vec v) { return std::max({std::abs(v[0]),std::abs(v[1]),std::abs(v[2])}); }
float lerp(float a,float b,float t) { return a+(b-a)*t; }
int index_at(int a,std::uint32_t extent) { return std::clamp(a,0,static_cast<int>(extent)-1); }

Pixel previous_sample(std::span<const Pixel> previous,Extent size,float u,float v) {
    const float x=std::clamp(u-0.5f,0.0f,static_cast<float>(size.width)-1.0f);
    const float y=std::clamp(v-0.5f,0.0f,static_cast<float>(size.height)-1.0f);
    const auto a=static_cast<int>(std::floor(x)), b=static_cast<int>(std::floor(y));
    const auto at=[&](int i,int j) {
        return previous[static_cast<std::size_t>(index_at(j,size.height))*size.width+
                        static_cast<std::size_t>(index_at(i,size.width))];
    };
    const float s=x-static_cast<float>(a), t=y-static_cast<float>(b);
    const auto pixel_lerp=[](Pixel x,Pixel y,float weight) {
        return Pixel{lerp(x.r,y.r,weight),lerp(x.g,y.g,weight),lerp(x.b,y.b,weight),lerp(x.a,y.a,weight)};
    };
    const auto center=at(a,b);
    // Do not read zero-weight texels or multiply a nonfinite component by zero.
    if (s==0.0f&&t==0.0f) return center;
    if (t==0.0f) return pixel_lerp(center,at(a+1,b),s);
    if (s==0.0f) return pixel_lerp(center,at(a,b+1),t);
    return pixel_lerp(pixel_lerp(center,at(a+1,b),s),
                      pixel_lerp(at(a,b+1),at(a+1,b+1),s),t);
}

struct PixelPair { Pixel colour, residual; };
PixelPair resolve_pixel(Pixel current,Pixel prior_clean,std::uint32_t x,std::uint32_t y,
                         std::span<const Pixel> geometry,std::span<const Pixel> previous,
                         TemporalBand work,TemporalControls p) {
    const Vec c=rgb(current);
    if (!needs_history(p)||!finite(c)) return {current,{0,0,0,0}};
    const auto geometry_at=[&](int a,int b) {
        const auto row=static_cast<std::size_t>(index_at(b,work.frame.height))-work.geometry_first;
        return geometry[row*work.frame.width+static_cast<std::size_t>(index_at(a,work.frame.width))];
    };
    const auto own=geometry_at(static_cast<int>(x),static_cast<int>(y));
    auto guide=own;
    for (int row=-1;row<=1;++row) {
        for (int col=-1;col<=1;++col) {
            const auto neighbour=geometry_at(static_cast<int>(x)+col,static_cast<int>(y)+row);
            if (std::isfinite(neighbour.b)&&(p.inverted_depth?neighbour.b>guide.b:neighbour.b<guide.b)) guide=neighbour;
        }
    }
    const auto partial=rgb(prior_clean);
    const Vec base=finite(partial)?partial:c;
    Vec now{};
    for (std::size_t i=0;i<3;++i) now[i]=c[i]-base[i];
    const float insane=static_cast<float>(work.frame.height)*0.5f;
    Vec edit=now;
    if (std::isfinite(guide.r)&&std::isfinite(guide.g)&&std::max(std::abs(guide.r),std::abs(guide.g))<=insane) {
        const auto old=previous_sample(previous,work.frame,
            static_cast<float>(x)+0.5f+guide.r+p.jitter_x,static_cast<float>(y)+0.5f+guide.g+p.jitter_y);
        const auto carried=rgb(old);
        const float threshold=std::max(std::max(own.b,old.a)*0.05f,0.0015f);
        if ((!std::isfinite(old.a)||std::abs(own.b-old.a)<=threshold)&&finite(carried)) {
            Vec difference{};
            for (std::size_t i=0;i<3;++i) difference[i]=carried[i]-now[i];
            const float mag=max_abs(difference);
            const float limit=max_abs(now)+p.cap*0.1f+0.002f;
            const float constrain=mag>limit?limit/mag:1.0f;
            for (std::size_t i=0;i<3;++i) edit[i]=lerp(now[i],now[i]+difference[i]*constrain,p.alpha);
        }
    }
    const float mag=max_abs(edit);
    const float limit=p.cap*std::max(max_abs(base),0.02f);
    if (p.cap>0.0f&&mag>limit) {
        const float scale=limit/mag;
        for (auto& k:edit) k*=scale;
    }
    // Largest common scale that keeps the colour nonnegative (source's fitResidual).
    float fit=1.0f;
    for (std::size_t i=0;i<3;++i) if (edit[i]<-1.0e-6f) fit=std::min(fit,-base[i]/edit[i]);
    fit=std::clamp(fit,0.0f,1.0f);
    for (auto& k:edit) k*=fit;
    return {{base[0]+edit[0],base[1]+edit[1],base[2]+edit[2],current.a},{edit[0],edit[1],edit[2],0}};
}

void near(Pixel actual,Pixel expected) {
    const auto a=rgb(actual), b=rgb(expected);
    for(std::size_t i=0;i<3;++i) {
        if (!std::isfinite(a[i])||std::abs(a[i]-b[i])>1.0e-5f) {
            throw std::runtime_error("Temporal output disagrees with an independent sequence vector.");
        }
    }
    if (actual.a!=expected.a) throw std::runtime_error("Temporal output changed alpha or its history layout.");
}
}

TemporalBand temporal_window(Extent extent,std::uint32_t first,std::uint32_t rows) {
    if (!extent.width||!extent.height||extent.width>16384||extent.height>16384||
        extent.pixels()>max_history_pixels||first>=extent.height||!rows||rows>extent.height-first||
        static_cast<std::size_t>(rows)*extent.width>max_batch) {
        throw std::invalid_argument("Temporal frame/band exceeds the supported history budget.");
    }
    const auto begin=first>0?first-1:first;
    const auto last=std::min(first+rows+1,extent.height);
    return {extent,first,rows,begin,last-begin};
}

void validate_history(Extent extent,std::span<const Pixel> previous) {
    if (!extent.width||!extent.height||extent.width>16384||extent.height>16384||
        extent.pixels()>max_history_pixels||(!previous.empty()&&previous.size()!=extent.pixels())) {
        throw std::invalid_argument("Invalid temporal history plane.");
    }
}

void validate_temporal(std::span<const Pixel> edited,std::span<const Pixel> base,
                       std::span<const Pixel> geometry,std::span<Pixel> combined,
                       TemporalBand work,TemporalControls p,Extent history_extent) {
    const auto expected=temporal_window(work.frame,work.first,work.rows);
    if (work.geometry_first!=expected.geometry_first||work.geometry_rows!=expected.geometry_rows||
        edited.size()!=work.pixels()||combined.size()!=2*edited.size()||
        !(p.alpha>=0.0f&&p.alpha<=1.0f)||!(p.cap>=0.0f&&p.cap<=1.0f)||
        !(std::abs(p.jitter_x)<=4.0f&&std::abs(p.jitter_y)<=4.0f)||
        (needs_history(p)&&(base.size()!=edited.size()||geometry.size()!=work.geometry_count()||
                            history_extent!=work.frame))) {
        throw std::invalid_argument("Invalid temporal planes, history or controls.");
    }
}

void temporal_cpu(std::span<const Pixel> edited,std::span<const Pixel> base,
                  std::span<const Pixel> geometry,std::span<const Pixel> previous,
                  std::span<Pixel> combined,TemporalBand work,TemporalControls control) {
    if (!needs_history(control)) {
        std::copy(edited.begin(),edited.end(),combined.begin());
        std::fill(combined.begin()+static_cast<std::ptrdiff_t>(edited.size()),combined.end(),Pixel{0,0,0,0});
        return;
    }
    for (std::uint32_t y=0;y<work.rows;++y) {
        for (std::uint32_t x=0;x<work.frame.width;++x) {
            const auto index=static_cast<std::size_t>(y)*work.frame.width+x;
            const auto both=resolve_pixel(edited[index],base[index],x,y+work.first,geometry,previous,work,control);
            combined[index]=both.colour;
            combined[edited.size()+index]=both.residual;
        }
    }
}

std::size_t self_test_temporal(Stage& stage) {
    constexpr Extent frame{4,4};
    const auto band=temporal_window(frame,0,4);
    const auto geometry_constant=[](float u,float v,float depth) { std::array<Pixel,16> grid; grid.fill({u,v,depth,1}); return grid; };
    auto geometry=geometry_constant(0,0,0.5f);
    std::array<Pixel,16> base,current;
    base.fill({0.5f,0.5f,0.5f,1});
    current.fill({0.7f,0.7f,0.7f,0.3f});
    std::array<Pixel,32> result{};
    TemporalControls p{0.5f,0,0,0,false,true};
    stage.set_temporal_history(frame,{});
    stage.temporal(current,{}, {},result,band,p);
    near(result[5],current[5]);
    near(result[16+5],{0,0,0,0});
    std::vector<Pixel> previous(16);
    for (std::size_t i=0;i<16;++i) previous[i]={result[16+i].r,result[16+i].g,result[16+i].b,0.5f};
    stage.set_temporal_history(frame,previous);
    p.reset=false;
    stage.temporal(current,base,geometry,result,band,p);
    near(result[5],{0.6f,0.6f,0.6f,0.3f});
    near(result[16+5],{0.1f,0.1f,0.1f,0});
    for (std::size_t i=0;i<16;++i) previous[i]={result[16+i].r,result[16+i].g,result[16+i].b,0.5f};
    stage.set_temporal_history(frame,previous);
    stage.temporal(current,base,geometry,result,band,p);
    near(result[5],{0.65f,0.65f,0.65f,0.3f});
    near(result[16+5],{0.15f,0.15f,0.15f,0});
    geometry[5].b=0.8f;  // Previous surface at 0.5 conflicts with current depth 0.8.
    stage.temporal(current,base,geometry,result,band,p);
    near(result[5],current[5]);
    geometry=geometry_constant(0,0,std::numeric_limits<float>::quiet_NaN());
    stage.temporal(current,base,geometry,result,band,p);
    near(result[5],current[5]);  // Invalid current depth does not invent history trust.
    geometry=geometry_constant(99,0,0.5f);
    stage.temporal(current,base,geometry,result,band,p);
    near(result[5],current[5]);  // Implausible motion cannot import a stale edit.
    geometry=geometry_constant(.5f,0,0.5f);
    previous[5]={0.0f,0.02f,0.04f,0.5f};
    previous[6]={0.04f,0.06f,0.08f,0.5f};
    stage.set_temporal_history(frame,previous);
    stage.temporal(current,base,geometry,result,band,p);
    near(result[5],{0.61f,0.62f,0.63f,0.3f});  // Actual fractional reproject from 5 to 6.
    p.alpha=0.0f;
    stage.temporal(current,{}, {},result,band,p);
    near(result[5],current[5]);
    near(result[16+5],{0,0,0,0});
    return 12;
}
}
