// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 3zwr1 (AMDNR), for the source algorithm.
// Modified offline standalone port of AmdPreSr.cpp ResolveShader.
#pragma once

namespace rnr {
inline constexpr char residual_hlsl[] = R"HLSL(
StructuredBuffer<float4> original : register(t0);
StructuredBuffer<float4> lowGuide : register(t1);
StructuredBuffer<float4> lowEdited : register(t2);
RWStructuredBuffer<float4> result : register(u0);
cbuffer Geometry : register(b0) {
    uint width, height, lowWidth, lowHeight;
    uint firstFull, firstLow, count, padding;
    float strength, cap, fade, spare;
};
uint low_index(int2 position) {
    int2 upper=int2(lowWidth,lowHeight)-1;
    int2 p=clamp(position,int2(0,0),upper);
    return (uint(p.y)-firstLow)*lowWidth+uint(p.x);
}
float4 cubic(float t) {
    float s=t*t, q=s*t;
    return float4(-0.5*q+s-0.5*t,1.5*q-2.5*s+1.0,
                  -1.5*q+2.0*s+0.5*t,0.5*q-0.5*s);
}
float magnitude(float3 x) { return max(abs(x.x),max(abs(x.y),abs(x.z))); }

[numthreads(128,1,1)]
void compute(uint3 thread : SV_DispatchThreadID) {
    uint i=thread.x;
    if(i>=count) return;
    uint2 p=uint2(i%width,i/width+firstFull);
    precise float2 sourcePosition=(float2(p)+0.5)*float2(lowWidth,lowHeight)/float2(width,height)-0.5;
    int2 origin=int2(floor(sourcePosition));
    float2 fraction=frac(sourcePosition);
    float4 xweight=cubic(fraction.x), yweight=cubic(fraction.y);
    float3 lifted=0.0, lower=1.0e30, upper=-1.0e30;
    [unroll] for(int y=0;y<4;y++) {
        [unroll] for(int x=0;x<4;x++) {
            uint at=low_index(origin+int2(x-1,y-1));
            float3 residual=lowEdited[at].rgb-lowGuide[at].rgb;
            lifted+=residual*(xweight[x]*yweight[y]);
            if(x>=1&&x<=2&&y>=1&&y<=2) {
                lower=min(lower,residual);
                upper=max(upper,residual);
            }
        }
    }
    float3 midpoint=0.5*(upper+lower);
    float3 direction=lifted-midpoint;
    float overshoot=magnitude(direction/max(0.5*(upper-lower),1.0e-6));
    if(isfinite(overshoot)&&overshoot>1.0) lifted=midpoint+direction/overshoot;
    float4 high=original[i];
    float3 guide=lerp(
                 lerp(lowGuide[low_index(origin)].rgb,lowGuide[low_index(origin+int2(1,0))].rgb,fraction.x),
                 lerp(lowGuide[low_index(origin+int2(0,1))].rgb,lowGuide[low_index(origin+int2(1,1))].rgb,fraction.x),
                 fraction.y);
    float3 referenceMagnitude=max(abs(high.rgb),abs(guide));
    float mismatch=magnitude((high.rgb-guide)/max(referenceMagnitude,1.0e-5));
    float confidence=1.0-smoothstep(0.15,0.75,mismatch);
    float bound=cap*magnitude(referenceMagnitude);
    lifted*=strength;
    float maximum=magnitude(lifted);
    if(bound>0.0&&maximum>bound) lifted*=bound/maximum;
    lifted*=confidence;
    if(fade>0.0) {
        float2 uv=(float2(p)+0.5)/float2(width,height);
        float2 edge=min(uv,1.0-uv);
        lifted*=saturate(min(edge.x,edge.y)/fade);
    }
    result[i]=float4(clamp(high.rgb+lifted,0.0,65504.0),high.a);
}
)HLSL";
}
