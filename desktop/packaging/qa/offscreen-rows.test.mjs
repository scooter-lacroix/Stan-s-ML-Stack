import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import {deflateSync} from "node:zlib";
import {intrinsicRule,qualifyBaseline,assertParity,proveCandidate,installRules,restoreRules,pngPixels,comparePng,inject} from "./offscreen-rows.mjs";
import {compareTimingCadence,summarize,directionalBenefit,runParityCase} from "./native-offscreen-isolation.mjs";

const ids=["rocm","wandb"], row=(id,height)=>({id,contract:true,hidden:false,expanded:"false",selected:false,
  line:[0,10,200,height],row:[0,10,200,height+1],contentVisibility:"visible",intrinsic:"none",text:id,checkbox:"Select "+id});
const state=()=>({cssSupport:true,query:"",category:"",dialogOpen:false,inspector:null,focus:"view",focusedLine:null,
  width:1600,height:960,viewportRows:["rocm"],scroll:{top:0,height:3000,width:1600,clientWidth:1600,horizontal:0},
  rows:[row("rocm",49.59375),row("wandb",50.59375)],visibleProof:[{ordinary:true,skipped:false},{ordinary:true,skipped:false}]});
const candidate=()=>{const s=state();s.rows=s.rows.map(r=>({...r,contentVisibility:"auto",intrinsic:r.line[3].toFixed(4)+"px"}));
  s.visibleProof[1]={ordinary:true,skipped:true};return s;};

test("exact per-ID content height, all scoped exclusion selectors, fail on unsupported source",()=>{
  const rules=qualifyBaseline(state(),ids);
  assert.equal(rules.length,2);
  assert.match(rules[0],/data-library-row="rocm"/);
  for(const rule of rules){
    assert.match(rule,/:not\(\[hidden\]\)/);
    assert.match(rule,/aria-expanded="true"/);
    assert.match(rule,/input:checked/);
    assert.match(rule,/:not\(:focus-within\)\{content-visibility:auto;contain-intrinsic-block-size:[\d.]+px\}$/);
  }
  assert.match(rules[0],/49\.59375px/);
  assert.doesNotMatch(rules[0],/50\.59375px/,"outer row separator not added to line intrinsic size");
  for(const id of ['bad"','x\\y','-x','ABC','x\n'])assert.throws(()=>intrinsicRule(id,10));
  for(const h of [0,-1,Infinity,NaN,2049])assert.throws(()=>intrinsicRule("rocm",h));
  for(const mutate of [
    s=>s.cssSupport=false,s=>s.rows[0].hidden=true,s=>s.rows[0].contract=false,s=>s.rows[0].selected=true,
    s=>s.rows[0].expanded="true",s=>s.rows[0].line[3]=0,s=>s.query="rocm",s=>s.category="Foundation",
    s=>s.scroll.top=1,s=>s.inspector={title:"Installed op"},s=>s.scroll.width=1601,s=>s.rows.reverse()
  ]){const s=state();mutate(s);assert.throws(()=>qualifyBaseline(s,ids));}
});

test("strict geometry/scroll/row identity, computed style alone cannot prove skip",()=>{
  const old=state(),fresh=candidate();assert.doesNotThrow(()=>assertParity(old,fresh));
  assert.deepEqual(proveCandidate(fresh),{skip:1,eligible:2,supported:true});
  const noSkip=candidate();noSkip.visibleProof[1].skipped=false;assert.equal(proveCandidate(noSkip).skip,0);
  const visibleSkipped=candidate();visibleSkipped.visibleProof[0].skipped=true;assert.throws(()=>proveCandidate(visibleSkipped));
  const unknown=candidate();unknown.visibleProof[1]=null;assert.equal(proveCandidate(unknown).supported,false);
  for(const mutate of [
    s=>s.rows.reverse(),s=>s.rows[0].line[3]++,s=>s.rows[0].text="changed",s=>s.scroll.height++,
    s=>s.scroll.top++,s=>s.width--,s=>s.focus="different",s=>s.rows[0].selected=true,s=>s.rows[0].hidden=true
  ]){const s=candidate();mutate(s);assert.throws(()=>assertParity(old,s));}
  for(const mutate of [
    s=>s.rows[0].contentVisibility="visible",s=>s.rows[0].intrinsic="1px",
    s=>s.rows[0].expanded="true",s=>s.focusedLine="rocm",s=>s.rows[0].selected=true,s=>s.rows[0].hidden=true
  ]){const s=candidate();mutate(s);assert.throws(()=>proveCandidate(s));}
  const selected=candidate();selected.rows[0].selected=true;selected.rows[0].contentVisibility="visible";
  assert.equal(proveCandidate(selected).eligible,1);
});

function sheetFixture({wrongValue=false,duplicate=false,throws=false,keep=false}={}){
  const ordinary={unrelated:true};
  const sheet={href:"https://fixture.test/app.css",disabled:false,cssRules:[ordinary],
    insertRule(text,i){
      if(throws&&i===2)throw Error("partial insert");
      const h=/block-size:([\d.]+px)/.exec(text)?.[1]??"none";
      this.cssRules.splice(i,0,{style:{getPropertyValue:key=>key==="content-visibility"?(wrongValue?"hidden":"auto"):h}});return i;
    },
    deleteRule(i){assert.notEqual(this.cssRules[i],ordinary,"never remove unrelated CSS");if(!keep)this.cssRules.splice(i,1);}
  };
  const context={URL,window:{},document:{baseURI:"https://fixture.test/",styleSheets:duplicate?[sheet,sheet]:[sheet]}};
  const run=(fn,...args)=>vm.runInNewContext("(function(){"+inject(fn,...args)+"})()",context);
  return {run,sheet,ordinary,context};
}
test("CSSOM ownership, partial install, duplicate sheets, exact cleanup",()=>{
  const rules=qualifyBaseline(state(),ids);
  const f=sheetFixture();assert.equal(f.run(installRules,rules),true);
  assert.equal(f.sheet.cssRules.length,3);assert.equal(f.run(installRules,rules),false);
  assert.equal(f.run(restoreRules),true);assert.deepEqual(f.sheet.cssRules,[f.ordinary]);
  assert.equal(f.context.window.__rustyQaOffscreenRows,undefined);
  for(const opts of [{wrongValue:true},{duplicate:true},{throws:true}]){
    const g=sheetFixture(opts);
    if(opts.throws)assert.throws(()=>g.run(installRules,rules));else assert.equal(g.run(installRules,rules),false);
    assert.equal(g.run(restoreRules),true);assert.deepEqual(g.sheet.cssRules,[g.ordinary]);
  }
  const retained=sheetFixture({keep:true});assert.equal(retained.run(installRules,rules),true);assert.equal(retained.run(restoreRules),false);
  const unrelated=sheetFixture();assert.equal(unrelated.run(installRules,rules),true);
  unrelated.sheet.cssRules.push({other:true});assert.equal(unrelated.run(restoreRules),false);assert.equal(unrelated.sheet.cssRules.length,2);
});

const chunk=(type,body)=>{const n=Buffer.alloc(12+body.length);n.writeUInt32BE(body.length);n.write(type,4);body.copy(n,8);return n;};
const fixturePng=(pixel=[1,2,3])=>{
  const h=Buffer.alloc(13);h.writeUInt32BE(2,0);h.writeUInt32BE(2,4);h[8]=8;h[9]=2;
  // 2 RGB pixels, unfiltered first row; Sub filtered second row.
  const raw=Buffer.from([0,...pixel,8,9,10,1,1,2,3,7,7,7]);
  return Buffer.concat([Buffer.from("89504e470d0a1a0a","hex"),chunk("IHDR",h),chunk("IDAT",deflateSync(raw)),chunk("IEND",Buffer.alloc(0))]);
};
test("PNG pixel receipt counts exact differences rather than encoded-byte equality",()=>{
  const a=fixturePng(),p=pngPixels(a);
  assert.equal(p.width,2);assert.equal(p.height,2);
  assert.deepEqual([...p.rgba],[1,2,3,255,8,9,10,255,1,2,3,255,8,9,10,255]);
  assert.deepEqual(comparePng(a,a),{width:2,height:2,changedPixels:0,maxChannelDelta:0});
  assert.deepEqual(comparePng(a,fixturePng([1,2,5])),{width:2,height:2,changedPixels:1,maxChannelDelta:2});
  assert.throws(()=>pngPixels(a.subarray(0,-1)));assert.throws(()=>pngPixels(Buffer.from("not a PNG")));
});
test("counterbalanced direction never passes without both observed matching pairs and parity",()=>{
  const phases=[];
  for(let c=0;c<4;c++){phases.push("navigation-click:components","hashchange");
    for(let i=0;i<5;i++)phases.push("beforeinput","input");
    phases.push("navigation-click:overview","overview-reentry","hashchange");}
  const events=phases.map((phase,i)=>({phase,at:i*10}));
  const n={events,phases:{observedWorkloadMs:events.length*10},mode:"normal",status:"observed",active:{percentilesMs:{p95:24,p99:29,max:30},above34Ms:0}};
  const c={events,phases:{observedWorkloadMs:events.length*10},mode:"offscreen",status:"observed",active:{percentilesMs:{p95:19,p99:22,max:23},above34Ms:0},skip:{skip:2}};
  const pairs=[summarize([n,c],["normal","offscreen"]),summarize([c,n],["offscreen","normal"])];
  assert.equal(directionalBenefit(true,pairs),true);
  assert.equal(compareTimingCadence(n,c).comparable,true);
  const late=structuredClone(c);late.events[2].at+=19;assert.equal(compareTimingCadence(n,late).comparable,false);
  assert.equal(summarize([n,late],["normal","offscreen"]).status,"descriptive-only");
  const long=structuredClone(c);long.phases.observedWorkloadMs*=1.5;assert.equal(compareTimingCadence(n,long).comparable,false);
  const reordered=structuredClone(c);reordered.events[4].phase="hashchange";assert.equal(compareTimingCadence(n,reordered).comparable,false);
  assert.equal(directionalBenefit(false,pairs),false);
  assert.equal(directionalBenefit(true,[]),false);
  assert.equal(directionalBenefit(true,pairs.slice().reverse()),false);
  const bad=structuredClone(pairs);bad[1].offscreen.above34Ms=1;assert.equal(directionalBenefit(true,bad),false);
  bad[1].offscreen.above34Ms=0;bad[1].deltaMs.p95=0;assert.equal(directionalBenefit(true,bad),false);
  assert.equal(summarize([n,{...c,status:"ineffective"}],["normal","offscreen"]).status,"incomplete");
});
test("partial parity failure still stops witness, restores rules and does not claim observed",async()=>{
  const scripts=[];
  const adapter={navigate:async()=>{throw Error("native route failed");},
    execute:async script=>{scripts.push(script);return script.includes("catalogState")?null:true;},settle:async()=>{}};
  const result=await runParityCase(adapter,ids,"red");
  assert.equal(result.status,"incomplete");assert.equal(result.stage,"baseline");
  assert.ok(scripts.some(script=>script.includes("__rustyQaOffscreenParity?.stop")));
  assert.ok(scripts.some(script=>script.includes("function restoreRules")));
});
