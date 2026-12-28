// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 3zwr1 (AMDNR), for the source algorithm.
// Original shader credits hhkbble for the common-scalar residual floor fit.
// Standalone, noninterleaved residual path with staticRelax=0.
#pragma once

namespace rnr {
inline constexpr char temporal_hlsl[] = R"HLSL(
StructuredBuffer<float4> edited : register(t0);
StructuredBuffer<float4> baseline : register(t1);
StructuredBuffer<float4> geometry : register(t2);
Texture2D<float4> previous : register(t3);
RWStructuredBuffer<float4> outputPixels : register(u0);

cbuffer Settings : register(b0) {
    uint width,height,firstRow,geometryFirst;
    uint count,invertedDepth,reset,pad;
    float alpha,cap,jitterX,jitterY;
};

float4 geometryAt(int2 p) {
    p=clamp(p,int2(0,0),int2(width,height)-1);
    return geometry[(uint(p.y)-geometryFirst)*width+uint(p.x)];
}
float4 historyAt(int2 p) {
    return previous.Load(int3(clamp(p,int2(0,0),int2(width,height)-1),0));
}
float4 sampleHistory(float2 p) {
    p=clamp(p-0.5,float2(0,0),float2(width,height)-1);
    int2 q=int2(floor(p));
    float2 f=p-float2(q);
    float4 center=historyAt(q);
    // Zero-weight samples must not contaminate depth or RGB with NaN.
    [branch] if (f.y==0.0 && f.x==0.0) return center;
    [branch] if (f.y==0.0) return lerp(center,historyAt(q+int2(1,0)),f.x);
    [branch] if (f.x==0.0) return lerp(center,historyAt(q+int2(0,1)),f.y);
    return lerp(lerp(center,historyAt(q+int2(1,0)),f.x),
                lerp(historyAt(q+int2(0,1)),historyAt(q+int2(1,1)),f.x),f.y);
}
float maxAbs(float3 v) { v=abs(v); return max(v.x,max(v.y,v.z)); }
float fit(float3 base, float3 r) {
    float k=1.0;
    [unroll] for (int i=0;i<3;++i) {
        if (r[i]<-1.0e-6) k=min(k,-base[i]/r[i]);
    }
    return saturate(k);
}

[numthreads(128,1,1)]
void compute(uint3 thread : SV_DispatchThreadID) {
    uint i=thread.x;
    if (i>=count) return;
    const float4 cur=edited[i];
    [branch] if (reset!=0 || alpha<=0.0 || !all(isfinite(cur.rgb))) {
        outputPixels[i]=cur;
        outputPixels[count+i]=0.0;
        return;
    }
    const int2 p=int2(i%width,i/width+firstRow);
    const float4 own=geometryAt(p);
    float4 guide=own;
    [unroll] for (int dy=-1;dy<=1;++dy) {
        [unroll] for (int dx=-1;dx<=1;++dx) {
            float4 candidate=geometryAt(p+int2(dx,dy));
            bool closer=invertedDepth!=0 ? candidate.z>guide.z : candidate.z<guide.z;
            if (isfinite(candidate.z) && closer) guide=candidate;
        }
    }
    float3 base=baseline[i].rgb;
    if (!all(isfinite(base))) base=cur.rgb;
    const float3 now=cur.rgb-base;
    float3 corrected=now;
    if (all(isfinite(guide.xy)) && max(abs(guide.x),abs(guide.y))<=float(height)*0.5) {
        const float4 old=sampleHistory(float2(p)+0.5+guide.xy+float2(jitterX,jitterY));
        const float threshold=max(max(own.z,old.w)*0.05,0.0015);
        if ((!isfinite(old.w) || abs(own.z-old.w)<=threshold) && all(isfinite(old.rgb))) {
            const float3 d=old.rgb-now;
            const float dm=maxAbs(d);
            const float limit=maxAbs(now)+cap*0.1+0.002;
            corrected=lerp(now,now+d*(dm>limit ? limit/dm : 1.0),alpha);
        }
    }
    const float mag=maxAbs(corrected);
    const float limit=cap*max(maxAbs(base),0.02);
    if (cap>0.0 && mag>limit) corrected*=limit/mag;
    corrected*=fit(base,corrected);
    outputPixels[i]=float4(base+corrected,cur.a);
    outputPixels[count+i]=float4(corrected,0.0);
}
)HLSL";
}
