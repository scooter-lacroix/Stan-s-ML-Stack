import assert from "node:assert/strict";
import test from "node:test";
import {parseCheckResult} from "../../ui/reports.mjs";
import {benchmarkMetricsMarkup,benchmarkAttemptSummary} from "../../ui/operations-view.mjs";
import {guide,systemBenchmarksConnected} from "../../ui/presentation.mjs";

// Synthetic values only, using the exact nested single-workload wire emitted
// by benchmark_runners::convert_result (outer BenchmarkOutput and inner
// BenchmarkResult), not aggregate suite results or a claimed AMD device test.
const output=(name,metrics,{success=true,errors=[],innerName=name==="gpu-capability"?"gpu-info":name,time=42}={})=>({
  name,success,execution_time_ms:time,errors,
  results:{name:innerName,success,execution_time_ms:time,metrics,errors:[...errors]}
});
const result=(wire,expected=wire.name,extra={})=>parseCheckResult("benchmark",{
  ok:wire.success,exitCode:wire.success?0:1,output:JSON.stringify(wire),...extra
},expected);
const inventory={
  gpu_runtime_stable:true,probe_available:true,probe_gcn_arch:"gfx1100",
  gpus:[{index:2,local_index:0,gpu_model:"<Fixture GPU>",gcn_arch:"gfx1100",vram_gb:24,compute_units:96,
    max_clock_mhz:0,tensor_cores:true,temperature_c:71,power_watts:123}]
};
const memory={hbm_samples_gbps:[125.25,132.5,141.75,130],hbm_peak_gb_s:141.75,
  system_peak_gb_s:222.25,system_samples_gbps:[11,22,33,222.25],hbm_ratio:0.64};
const tensor={fp16_samples_tflops:[1.2,2.3,3.4],fp16_tflops:3.4,bf16_tflops:0,fp32_tflops:1.1,tf32_tflops:0};
const gemm={fp16_samples_gflops:[125,175.25,161],fp16_peak_gflops:175.25};
const project=wire=>{const report=result(wire);assert.ok(report);return report.metrics;};

test("the four exact single-workload CLI nested records preserve only honest source metrics",()=>{
  const gpu=project(output("gpu-capability",inventory));
  assert.deepEqual(gpu,{state:"inventory",probeReported:true,devices:[{index:2,model:"<Fixture GPU>",
    architecture:"gfx1100",memoryGB:24,computeUnits:96}]});
  const shown=benchmarkMetricsMarkup(gpu);
  assert.match(shown,/Reported device inventory/);assert.match(shown,/&lt;Fixture GPU&gt;/);
  assert.match(shown,/24 GB reported memory/);assert.match(shown,/not a performance measurement/);
  assert.doesNotMatch(shown,/<Fixture GPU>|<meter|tensor_cores|temperature|power_watts/);
  const mem=project(output("memory-bandwidth",memory));
  assert.deepEqual(mem,{state:"measured",kind:"memory",peak:141.75,samples:[125.25,132.5,141.75,130]});
  const memMarkup=benchmarkMetricsMarkup(mem);
  assert.match(memMarkup,/64 MiB/);assert.match(memMarkup,/512 MiB/);
  assert.match(memMarkup,/not physical memory or host-link bandwidth/);
  assert.match(memMarkup,/141.75 GB\/s/);assert.doesNotMatch(memMarkup,/222.25|0.64|HBM/);
  assert.equal((memMarkup.match(/<meter aria-hidden="true"/g)??[]).length,4);
  assert.equal((memMarkup.match(/<th scope="row">/g)??[]).length,4);
  const mat=project(output("tensor-core",tensor));
  assert.deepEqual(mat,{state:"measured",kind:"matmul",peak:3.4,samples:[1.2,2.3,3.4],bf16:null,fp32:1.1});
  const matMarkup=benchmarkMetricsMarkup(mat);
  assert.match(matMarkup,/BF16 highest reported rate<\/dt><dd>Not measured/);
  assert.match(matMarkup,/FP32 highest reported rate<\/dt><dd>1.1 TFLOPS/);
  assert.match(matMarkup,/TF32 is not measured/);assert.match(matMarkup,/not a verified tensor-core/);
  assert.equal(project(output("tensor-core",{...tensor,bf16_tflops:2.1})).bf16,2.1);
  const g=project(output("gemm",gemm));
  assert.deepEqual(g,{state:"measured",kind:"gemm",peak:175.25,samples:[125,175.25,161]});
  const gMarkup=benchmarkMetricsMarkup(g);
  assert.match(gMarkup,/1536 × 1536 × 1536/);assert.match(gMarkup,/175.25 GFLOPS/);
  assert.equal((gMarkup.match(/<meter /g)??[]).length,3);
});

test("inventory is not performance readiness and zero placeholders are not readings",()=>{
  const unready=project(output("gpu-capability",{...inventory,gpu_runtime_stable:false},{errors:["Runtime probe failed"]}));
  assert.equal(unready.state,"inventory");assert.equal(unready.probeReported,false);
  assert.match(benchmarkMetricsMarkup(unready),/did not establish readiness/);
  assert.doesNotMatch(benchmarkMetricsMarkup(unready),/<meter|Highest reported rate/);
  const empty=project(output("gpu-capability",{...inventory,gpus:[]}));
  assert.match(benchmarkMetricsMarkup(empty),/No discrete devices were reported/);
  const unreported=project(output("gpu-capability",{...inventory,gpus:[{...inventory.gpus[0],vram_gb:0,compute_units:0}]}));
  assert.equal(unreported.devices[0].memoryGB,null);assert.equal(unreported.devices[0].computeUnits,null);
  assert.match(benchmarkMetricsMarkup(unreported),/Memory not reported/);
  assert.doesNotMatch(benchmarkMetricsMarkup(unreported),/0 GB/);
  for(const [name,values] of [["memory-bandwidth",{hbm_samples_gbps:[],hbm_peak_gb_s:0}],
      ["gemm",{fp16_samples_gflops:[],fp16_peak_gflops:0}],["tensor-core",{...tensor,fp16_samples_tflops:[],fp16_tflops:0}]]) {
    const degraded=output(name,{...values,mode:"degraded",component:name,gpu_runtime_stable:false,reason:"Probe unavailable"},
      {success:false,errors:["Probe unavailable"]});
    assert.deepEqual(project(degraded),{state:"runtimeUnavailable"});
    assert.doesNotMatch(benchmarkMetricsMarkup(project(degraded)),/<meter|Highest reported rate|0 GFLOPS/);
  }
  // Existing helper emits this ordinary nested shape when Torch import or
  // device discovery fails before starting a fixed workload; no invented rate.
  const failed=output("gpu-capability",{},{success:false,errors:["torch.cuda is not available"]});
  assert.deepEqual(project(failed),{state:"failed"});
  assert.match(benchmarkMetricsMarkup(project(failed)),/did not complete/);
});

test("malformed, contradictory, aggregate and stale output never yields apparent measurements",()=>{
  const good=output("gemm",gemm);
  const reject=m=>assert.deepEqual(project(m),{state:"unavailable"});
  for(const [field,v] of [["name","gpu-info"],["execution_time_ms",43],["success",false],["errors",["different"]],
      ["errors",{}],["metrics",[]],["metrics",null]]) {
    const bad=structuredClone(good);bad.results[field]=v;reject(bad);
  }
  for(const samples of [[125,175.25],[125,175.25,161,1],[125,175.25,0],[125,175.25,-1],
      [125,"175.25",161],[125,true,161],[125,null,161],[125,Infinity,161],[125,Number.MAX_SAFE_INTEGER+1,161]]) {
    reject(output("gemm",{...gemm,fp16_samples_gflops:samples}));
  }
  for(const peak of [0,-1,175.24,176,"175.25",true,null]) reject(output("gemm",{...gemm,fp16_peak_gflops:peak}));
  reject(output("gemm",{...gemm,mode:"degraded"}));
  reject(output("gemm",{...gemm,mode:"training"}));
  reject(output("gemm",{...gemm,gpu_runtime_stable:false}));
  reject(output("gemm",gemm,{errors:["unexpected"]}));
  for(const invalid of [null,"0",true,-1]) {
    reject(output("tensor-core",{...tensor,bf16_tflops:invalid}));
    reject(output("tensor-core",{...tensor,fp32_tflops:invalid}));
  }
  reject(output("tensor-core",{...tensor,tf32_tflops:1}));
  reject(output("memory-bandwidth",{...memory,hbm_samples_gbps:[141.75]}));
  for(const invalid of [{...inventory,gpu_runtime_stable:"true"},{...inventory,probe_available:false},
    {...inventory,gpu_runtime_stable:false},{...inventory,gpus:[inventory.gpus[0],{...inventory.gpus[0],local_index:1}]},
    {...inventory,gpus:[inventory.gpus[0],{...inventory.gpus[0],index:3}]},
    ...[[ "vram_gb","24"],["compute_units",-1],["gcn_arch",""],["gpu_model","a\nb"],["local_index","0"]].map(([field,value])=>
      ({...inventory,gpus:[{...inventory.gpus[0],[field]:value}]}))])
    reject(output("gpu-capability",invalid));
  // Legacy/current QA summaries lack nested metrics; do not reinterpret
  // them as device evidence. Existing success/exit contract stays unchanged.
  reject({...good,results:{}});reject({...good,results:{gpu_capability:good.results}});
  assert.deepEqual(project(output("all",gemm)),{state:"unavailable"});
  assert.equal(result(good,"memory-bandwidth"),null);
  for(const extra of [{cancelled:true},{outputTruncated:true},{ok:false},{exitCode:1},{error:{kind:"timeout"}}])
    assert.equal(result(good,"gemm",extra),null);
  assert.doesNotMatch(benchmarkMetricsMarkup({state:"unavailable"}),/<meter|Highest reported rate/);
});

test("native setup final lesson only links to existing optional CLI-backed benchmarks",()=>{
  const state={platform:"linux",sandbox:"native",startup:"ready",nativePythonWorkspaceSupported:true,guide:{step:3},runtime:{available:true}};
  const markup=guide(state);
  assert.equal(systemBenchmarksConnected(state),true);
  assert.match(markup,/id="guide-benchmark-next" class="small-copy">With the connected CLI backend/);
  assert.match(markup,/id="guide-benchmark-unavailable" class="small-copy" hidden/);
  assert.match(markup,/<a href="#checks">open System checks and review the guided four-workload benchmark sequence<\/a>/);
  assert.match(markup,/Opening Checks does not start a workload/);
  assert.doesNotMatch(markup,/data-host-op="benchmark"/);
  for(const unavailable of [{...state,runtime:{available:false}},{...state,probing:true},
      {...state,wslSwitching:true},{...state,runtime:{available:null}},{...state,startup:"loading",platform:"linux",sandbox:"native",
        capabilities:{terminal:false,cargo:false},guide:{step:3},catalog:[],runtime:{available:null,detail:""}}]) {
    assert.equal(systemBenchmarksConnected(unavailable),false);
  }
  const disconnected=guide({...state,runtime:{available:false}});
  assert.match(disconnected,/id="guide-benchmark-next" class="small-copy" hidden/);
  assert.match(disconnected,/id="guide-benchmark-unavailable" class="small-copy">The existing System checks benchmarks require a connected CLI backend/);
});

test("successful receipts cannot carry absent-canonical runtime markers or contradictory probe shapes",()=>{
  // Independently reproduced R1 cases; no marker coercion or acceptance of
  // arbitrary extra readiness evidence from the single-workload producer.
  const refused=wire=>{
    const metrics=project(wire);
    assert.deepEqual(metrics,{state:"unavailable"});
    assert.doesNotMatch(benchmarkMetricsMarkup(metrics),/<meter|Highest reported rate|basic runtime probe passed/);
  };
  for(const [marker,value] of [
      ["gpu_runtime_stable","false"],["gpu_runtime_stable",null],["gpu_runtime_stable",0],
      ["gpu_runtime_stable",true],["probe_available",false],["probe_available",true],
      ["probe_gcn_arch","gfx1100"],["available",true],["gcn_arch","gfx1100"],
      ["mode",null],["component","gemm"],["reason","mismatched"]])
    refused(output("gemm",{...gemm,[marker]:value}));
  for(const [marker,value] of [
      ["mode","degraded"],["mode",null],["component","gpu-info"],["reason","wrong"],
      ["probe_gcn_arch",null],["probe_gcn_arch",[]],["probe_gcn_arch","invalid\nvalue"]])
    refused(output("gpu-capability",{...inventory,[marker]:value}));
  const {probe_gcn_arch,...noArch}=inventory;
  refused(output("gpu-capability",noArch));
  const unavailableProbe=output("gpu-capability",{...noArch,gpu_runtime_stable:false,probe_available:false},
    {errors:["Runtime unavailable"]});
  assert.equal(project(unavailableProbe).state,"inventory");
  assert.equal(project(unavailableProbe).probeReported,false);
  refused(output("gpu-capability",{...inventory,gpu_runtime_stable:false,probe_available:false},
    {errors:["Runtime unavailable"]}));
  // The helper probes default logical device 0, which can be excluded from
  // the filtered inventory. Never equate this arch hint to every listed row.
  const differentProbe=project(output("gpu-capability",{...inventory,probe_gcn_arch:"gfx1030"}));
  assert.equal(differentProbe.state,"inventory");
  assert.equal(differentProbe.devices[0].architecture,"gfx1100");
});

test("guided sequence retains only validated workload outcome summaries",()=>{
  const observe=wire=>benchmarkAttemptSummary({structured:result(wire)});
  assert.equal(observe(output("gpu-capability",inventory)),"Inventory reported · runtime probe reported ready");
  assert.equal(observe(output("gpu-capability",{...inventory,gpu_runtime_stable:false},{errors:["Probe failed"]})),"Inventory reported · runtime probe not confirmed");
  assert.equal(observe(output("memory-bandwidth",memory)),"Highest CLI-reported rate: 141.75 GB/s");
  assert.equal(observe(output("tensor-core",tensor)),"Highest CLI-reported rate: 3.4 TFLOPS");
  assert.equal(observe(output("gemm",gemm)),"Highest CLI-reported rate: 175.25 GFLOPS");
  assert.equal(observe(output("gemm",{...gemm,fp16_samples_gflops:[125,175.25,0]})),"No usable reading from latest attempt");
  assert.equal(observe(output("gemm",{mode:"degraded",component:"gemm",gpu_runtime_stable:false,reason:"Probe unavailable"},{success:false,errors:["Unavailable"]})),"Compute runtime unavailable · no rate");
  assert.equal(observe(output("gemm",{},{success:false,errors:["Failed"]})),"Attempt failed · no rate");
  assert.equal(benchmarkAttemptSummary({error:{kind:"canceled"}}),"Attempt cancelled");
  assert.equal(benchmarkAttemptSummary({error:{kind:"timeout"}}),"Attempt timed out");
  assert.equal(benchmarkAttemptSummary({structured:result(output("gemm",gemm),"memory-bandwidth")}),"No usable reading from latest attempt");
});
