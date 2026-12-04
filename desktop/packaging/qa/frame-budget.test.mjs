import assert from "node:assert/strict";
import test from "node:test";
import {assess} from "./frame-budget.mjs";
import {associateTrace,frameStats,startRecorder} from "./phase-trace.mjs";
import vm from "node:vm";
import {wheelNotches} from "./scroll-trace.mjs";

const trace = (p95=17,p99=17,max=24) => ({
  observedEvents:Array.from({length:4},() => ["navigation-click:components","navigation-click:overview","overview-reentry","beforeinput","input"]).flat()
    .map((phase,index)=>({phase,at:64+index*24})),
  percentilesMs:{p95:16,p99:16},
  phaseTrace:{activeFrameBoundariesMs:{first:32,workloadStart:64,workloadEnd:600,last:624},
    fullWorkload:{count:100,percentilesMs:{p50:16,p95,p99,max},above34Ms:Number(max>34)}}
});
function actualScroll(interval=16) {
  const before = {width:1200,height:640,clientWidth:980,clientHeight:580,maximum:256,top:0,rootY:0,
    visible:["first","second"],point:{x:280,y:240}};
  const wheels=Array.from({length:wheelNotches},(_,i)=>({at:i*3*interval+3,trusted:true,dy:i%2===0 ? 120 : -120,
    mode:0,overCard:true}));
  const movements=wheels.map((event,i)=>({at:event.at+4,before:i%2===0 ? 0 : 120,after:i%2===0 ? 120 : 0}));
  const frames=Array.from({length:wheelNotches*3},(_,i)=>({at:(i+1)*interval,delta:interval}));
  return {kind:"trusted-x11-wheel",witness:{before,advanced:{...before,top:120,visible:["second","third"]},restored:before},
    trace:{wheels,movements,frames,start:0,finish:frames.at(-1).at,maximum:256,initialTop:0,finalTop:0,
      focusPreserved:true,rootMoved:false}};
}
const evidence = (app,control=trace(),scrollInteraction=actualScroll(),simpleScroll) =>
  ({pureFrameInteraction:app,scrollInteraction,controls:{simpleInteractive:control,simpleScroll}});
test("active product frame tails, not idle frames or a minimal baseline, decide readiness",()=>{
  assert.equal(assess(evidence(trace())).passes,true);
  assert.equal(assess(evidence(trace(22,33,43),trace(24,55,56))).passes,false);
  assert.equal(assess(evidence(trace(17,17,44))).passes,false);
  assert.equal(assess(evidence(trace(17,19,23))).passes,false);
});
test("empty/corrupt samples or missing real navigation never qualify",()=>{
  const missing=trace(); missing.observedEvents.pop();
  assert.throws(()=>assess(evidence(missing)),/incomplete/);
  const mismatch=trace(); mismatch.phaseTrace.fullWorkload.above34Ms=1;
  assert.throws(()=>assess(evidence(mismatch)),/inconsistent/);
  assert.throws(()=>assess(evidence(trace(),{})),/missing active/);
});

test("distinguish mathematical frame durations from integer-clock tolerances",()=>{
  const values=frameStats([16,17,33,34,35].map(delta=>({delta})));
  assert.deepEqual([values.aboveOne60HzInterval,values.aboveTwo60HzIntervals,values.above20Ms,values.above34Ms],[4,2,3,1]);
});


test("actual active wheel is independently required and never excused by controls",()=>{
  const slow=assess(evidence(trace(),trace(),actualScroll(40),actualScroll(16)));
  assert.equal(slow.navigationPasses,true);
  assert.equal(slow.scrollPasses,false);
  assert.equal(slow.passes,false);
  assert.equal(slow.scroll.trustedWheels,wheelNotches);
  assert.equal(slow.scroll.overTwoSlots,wheelNotches);
  assert.equal(assess(evidence(trace(),trace(),actualScroll(16),actualScroll(40))).passes,true);
});

test("empty, unwitnessed and synthetic wheel samples cannot qualify",()=>{
  assert.throws(()=>assess(evidence(trace(),trace(),null)),/missing real X11/);
  const noFrames=actualScroll(); noFrames.trace.frames=[];
  assert.throws(()=>assess(evidence(trace(),trace(),noFrames)),/no observations/);
  const partial=actualScroll(); partial.trace.wheels.pop();
  assert.throws(()=>assess(evidence(trace(),trace(),partial)),/incomplete native input/);
  const fabricated=actualScroll(); fabricated.trace.wheels[2].trusted=false;
  assert.throws(()=>assess(evidence(trace(),trace(),fabricated)),/untrusted/);
  const sameCards=actualScroll(); sameCards.witness.advanced.visible=sameCards.witness.before.visible;
  assert.throws(()=>assess(evidence(trace(),trace(),sameCards)),/different card set/);
  const noMovement=actualScroll();
  noMovement.trace.movements.splice(0,2);
  assert.throws(()=>assess(evidence(trace(),trace(),noMovement)),/no witnessed movement/);
  const stoleFocus=actualScroll(); stoleFocus.trace.focusPreserved=false;
  assert.throws(()=>assess(evidence(trace(),trace(),stoleFocus)),/changed focus/);
  const wrongSurface=actualScroll(); wrongSurface.trace.rootMoved=true;
  assert.throws(()=>assess(evidence(trace(),trace(),wrongSurface)),/root\/document scrolled/);
});

test("diagnostic scroll control errors do not overwrite actual product evidence",()=>{
  const invalidControl = actualScroll();
  invalidControl.trace.wheels[0].trusted = false;
  const result = assess(evidence(trace(),trace(),actualScroll(),invalidControl));
  assert.equal(result.passes,true);
  assert.match(result.scrollControlError,/untrusted/);
  const reportedControlError = assess({...evidence(trace(),trace()),scrollErrors:{simpleControl:"Unmatched geometry"}});
  assert.equal(reportedControlError.passes,true);
  assert.equal(reportedControlError.scrollControlError,"Unmatched geometry");
  const productError = {...evidence(trace(),trace()),scrollErrors:{product:"Unchanged scroll position"}};
  assert.throws(()=>assess(productError),/actual X11 wheel observation failed: Unchanged scroll position/);
});

test("live recorder is not ready until its own first actual, complete interval",()=>{
  const callbacks=[],states=[];
  const window={addEventListener(){}};
  const context=vm.createContext({window, document:{addEventListener(){}},
    requestAnimationFrame(fn){ callbacks.push(fn); return callbacks.length; },
    performance:{now:()=>0}});
  vm.runInContext("(function(){"+startRecorder+"})",context)(value=>states.push(value));
  assert.equal(callbacks.length,1);
  callbacks.shift()(20);
  assert.equal(states.length,0);
  assert.equal(window.__rustyQaTrace.frames.length,0);
  callbacks.shift()(37);
  assert.deepEqual(states,[true]);
  assert.deepEqual(JSON.parse(JSON.stringify(window.__rustyQaTrace.frames)),[{at:37,delta:17}]);
  callbacks.shift()(53);
  assert.deepEqual(states,[true],"No per-frame readiness callback");
  assert.equal(window.__rustyQaTrace.frames[1].delta,16);
});

test("archive the exact frame clock bounds without switching to the 180-frame prefix",()=>{
  const t={start:10,finish:2865,events:[{phase:"input",at:40}],
    frames:Array.from({length:182},(_,index)=>({delta:16,at:32+16*index}))};
  const details=associateTrace(t);
  assert.deepEqual(details.activeFrameBoundariesMs,{first:16,workloadStart:40,workloadEnd:2865,last:2928});
  assert.equal(details.first180FrameMs,2880);
  assert.equal(details.fullWorkload.count,178);
});

test("plausible numbers cannot clear a cropped or unbound native sample",()=>{
  for(const [field,value] of [["first",65],["first",64],["last",599],["workloadEnd",Infinity]]){
    const corrupted=trace();corrupted.phaseTrace.activeFrameBoundariesMs[field]=value;
    assert.throws(()=>assess(evidence(corrupted)),/actual frames do not bracket/);
    assert.throws(()=>assess(evidence(trace(),corrupted)),/actual frames do not bracket/);
  }
  const future=trace();future.observedEvents.at(-1).at=601;
  assert.throws(()=>assess(evidence(future)),/observed inputs do not match/);
  const mismatched=trace();mismatched.observedEvents[0].at=66;
  assert.throws(()=>assess(evidence(mismatched)),/observed inputs do not match/);
});
