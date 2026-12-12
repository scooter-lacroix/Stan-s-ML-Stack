import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import {layoutSummary,runRenderIsolation,sameLayout} from "./native-render-isolation.mjs";

test("a missing or ineffective paint condition and a different viewport do not qualify",()=>{
  const before={layout:[1600,960,1100,500,[16,32,44,88]],opacity:["1","1"]};
  const muted={...before,opacity:["0","0"]};
  assert.ok(sameLayout(before,before,false));
  assert.ok(sameLayout(before,muted,true));
  assert.equal(sameLayout(before,before,true),false);
  assert.equal(sameLayout(before,null,true),false);
  assert.equal(sameLayout(before,{},true),false);
  assert.equal(sameLayout(before,{...muted,layout:[1600,959,1100,499,[16,32,44,88]]},true),false);
  assert.equal(sameLayout(before,{...muted,opacity:["0","1"]},true),false);
});
test("summarizes observed fence work without hiding invalid readings or calling zeros free",()=>{
  assert.deepEqual(layoutSummary([4,0,1,0]),{count:4,zero:2,p50:0,p95:4,max:4});
  for (const invalid of [[],[NaN],[Infinity],[-1],Array(21).fill(0)]) {
    assert.equal(layoutSummary(invalid),null);
  }
});

function nativeFixture(fail={}) {
  const trials=[];
  let current;
  const catalogSize=22;
  const dimensions=(x,y,width,height)=>({x,y,width,height});
  function mount() {
    const index=trials.length, options=fail[index]??{};
    const location={hash:"#overview"};
    const listeners=new Map(), settings={};
    const original={unrelated:true};
    const originalLocal={unrelated:true};
    const sheet={
      href:"http://tauri.localhost/app.css",disabled:false,cssRules:[original,originalLocal],
      insertRule(css, at) {
        if (css.startsWith("@media")) {
          this.cssRules.splice(at,0,{
            conditionText:"(min-width: 791px)",
            cssRules:[{selectorText:options.wrongRule?".elsewhere":".workbench",
              style:{getPropertyValue:key=>key==="contain"?"size layout":""}}]
          });
        } else {
          this.cssRules.splice(at,0,{opacity:0,cssText:css});
        }
        return at;
      },
      deleteRule(at) {
        assert.ok(!this.cssRules[at].unrelated,"never delete an unrelated rule");
        if (!options.retainedRule) this.cssRules.splice(at,1);
      }
    };
    const inserted=()=>sheet.cssRules.find(rule=>rule.conditionText);
    const title={textContent:"Control room"};
    const field={id:"catalog-search",value:"",getBoundingClientRect:()=>dimensions(12,269,230,40)};
    const node={getBoundingClientRect:()=>dimensions(12,84,1580,420)};
    const shell={getBoundingClientRect:()=>dimensions(0,0,1600,960)};
    const track={parentElement:shell,getBoundingClientRect:()=>dimensions(0,68,
      inserted()&&options.changedTrack?1599:1600,892)};
    const pane={parentElement:track,clientWidth:1600,clientHeight:892,scrollWidth:1600,
      get scrollHeight(){return location.hash==="#components"?1500:930;},
      getBoundingClientRect:()=>dimensions(0,68,1600,892)};
    const view={id:"view",parentElement:options.wrongParent?shell:pane,querySelector:()=>node,
      getBoundingClientRect:()=>dimensions(0,68,1600,892)};
    const scope={
      document:{
        baseURI:"http://tauri.localhost/index.html",
        styleSheets:options.duplicateSheet?[sheet,{...sheet}]:[sheet,{href:"https://not-owned.test/app.css"}],
        getElementById:id=>({"view":view,"catalog-search":field,"catalog-list":node,"page-title":title})[id]??null,
        querySelector:selector=>({
          ".shell":shell,".shell > .workbench":track,".shell > .workbench > .workbench-scroll":pane,
          ".workbench-scroll":pane,"#catalog-list":node,".signal-console":node
        })[selector]??null,
        querySelectorAll:selector=>({length:selector===".workbench"?1
          :field.value==="rocm"?(options.badFilter?3:2):catalogSize}),
        activeElement:view,
      },
      getComputedStyle(element) {
        if (element===shell) return {display:"grid"};
        if (element===pane) return {overflowY:"auto"};
        if (element===track) return {contain:options.alreadyContained||inserted()&&!options.ineffective?"size layout":"none"};
        return {opacity:sheet.cssRules.some(rule=>rule.opacity===0)?"0":"1"};
      },
      matchMedia:query=>({matches:query==="(min-width:791px)"&&!options.compact}),
      innerWidth:options.compact?600:1600,innerHeight:960,AbortController,URL,location,
      performance:{now:()=>1},
      window:{
        addEventListener(name,listener,{signal}){
          listeners.set(name,listener);
          signal.addEventListener("abort",()=>listeners.delete(name),{once:true});
        }
      }
    };
    const ctx=vm.createContext(scope);
    const trial={index,location,listeners,ctx,sheet,original,originalLocal,scope,title,field,options,settings};
    trials.push(trial);
    current=trial;
    return {pid:10+index};
  }
  async function navigate(route,name) {
    current.location.hash="#"+route;
    current.title.textContent=name;
    current.listeners.get("hashchange")?.({isTrusted:!current.options.synthetic});
  }
  return {
    trials,
    adapters:{
      open:async()=>mount(),
      close:async()=>{
        const trial=current;
        trial.closed=true;
        assert.equal(trial.listeners.size,0,"listener scope must be exited on every path");
        assert.equal(trial.sheet.cssRules[0],trial.original);
        assert.equal(trial.sheet.cssRules[1],trial.originalLocal);
        if (!trial.options.retainedRule) assert.deepEqual(trial.sheet.cssRules,[trial.original,trial.originalLocal]);
      },
      prepare:async()=>{},
      execute:async js=>vm.runInContext("(function(){"+js+"})()",current.ctx),
      navigate, catalogSize,
      sample:async session=>{
        const {options,field,listeners,sheet}=current;
        assert.equal(session.pid,current.index+10);
        if (options.throwSample) throw Error("abandoned QA session");
        for (let round=0;round<4;round++) {
          await navigate("components","Component library");
          for (const key of ["r","ro","roc","rocm",""]) {
            field.value=key;
            listeners.get("input")?.({isTrusted:!options.synthetic,target:field});
          }
          await navigate("overview","Control room");
        }
        const max=sheet.cssRules.some(rule=>rule.conditionText)?24:29;
        const percentilesMs=options.badSummary?{p50:16,p95:18,p99:98,max}:{
          p50:16,p95:max-2,p99:max-1,max};
        return {processSampleCount:options.withMemory?1:0,percentilesMs,phaseTrace:{
          first180EventCoverage:1,first180TimeCoverage:1,
          fullWorkload:{count:55,percentilesMs},perEventAdjacentIntervals:{}}};
      }
    }
  };
}

test("counterbalances adjacent exact shell pairs and restores only QA rules",async()=>{
  const fixture=nativeFixture();
  const outcome=await runRenderIsolation(fixture.adapters);
  assert.equal(outcome.status,"observed");
  assert.equal(outcome.schemaVersion,2);
  assert.deepEqual(outcome.samples.map(row=>row.mode),[
    "normal","shell-layout","ink-muted","layout-fence","layout-fence","ink-muted","shell-layout","normal"
  ]);
  for (const [i,pair] of outcome.shellPairs.entries()) {
    assert.deepEqual(pair,{
      status:"observed",order:i?["shell-layout","normal"]:["normal","shell-layout"],
      normal:{count:55,p95:27,p99:28,max:29},contained:{count:55,p95:22,p99:23,max:24},
      deltaMs:{p95:-5,p99:-5,max:-5}
    });
  }
  for (const row of outcome.samples.filter(row=>row.mode==="shell-layout")) {
    assert.equal(row.shell.scope,".shell > .workbench");
    assert.equal(row.shell.containment,"layout size");
    assert.equal(row.shell.restored,true);
    assert.equal(row.shell.overview.at(-1),930);
    assert.equal(row.shell.components.at(-1),1500);
    assert.equal(row.workload.inputs,20);
    assert.equal(row.workload.filtered,4);
    assert.equal(row.workload.cleared,4);
    assert.ok(fixture.trials.every(t=>t.closed && !t.scope.window.__rustyQaRenderStyles));
  }
});

test("nonmatching shell geometry, viewport or CSSOM identity cannot qualify",async()=>{
  for (const [option,step] of [
    ["compact","shell-contract"],["wrongParent","shell-contract"],["alreadyContained","shell-contract"],
    ["changedTrack","shell-contract"],["ineffective","shell-contract"],["wrongRule","rule"],["duplicateSheet","rule"],
  ]) {
    const fixture=nativeFixture({1:{[option]:true}});
    const report=await runRenderIsolation(fixture.adapters);
    assert.deepEqual(report.samples[1],{mode:"shell-layout",status:"incomplete",step},option);
    assert.deepEqual(report.shellPairs[0],{order:["normal","shell-layout"],status:"incomplete"},option);
    assert.equal(report.shellPairs[1].status,"observed",option);
    assert.ok(fixture.trials.every(t=>t.closed),option);
  }
});

test("restores on rejected workload, invalid stats, and unexpected mixed memory or failed cleanup",async()=>{
  for (const [option,step] of [
    ["throwSample","trusted-workload"],["synthetic","trusted-workload"],["badFilter","trusted-workload"],
    ["badSummary","sample"],["withMemory","sample"],["retainedRule","cleanup"],
  ]) {
    const fixture=nativeFixture({1:{[option]:true}});
    const report=await runRenderIsolation(fixture.adapters);
    assert.deepEqual(report.samples[1],{mode:"shell-layout",status:"incomplete",step},option);
    assert.deepEqual(report.shellPairs[0],{order:["normal","shell-layout"],status:"incomplete"},option);
    assert.equal(report.shellPairs[1].status,"observed",option);
    assert.ok(fixture.trials.every(t=>t.closed && t.listeners.size===0),option);
    if (!fixture.trials[1].options.retainedRule) assert.ok(!fixture.trials[1].scope.window.__rustyQaRenderStyles,option);
  }
});
