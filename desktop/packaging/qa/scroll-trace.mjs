// Native QA only. Scroll events are observed; production and control
// positions are moved exclusively by trusted X11 wheel input.
import assert from "node:assert/strict";
import {frameStats} from "./phase-trace.mjs";

export const wheelNotches = 32;

export const inspectScrollViewport = String.raw`
const pane=document.querySelector(".workbench-scroll");
if(!pane)return null;
const region=pane.getBoundingClientRect();
const left=Math.max(0,region.left),right=Math.min(innerWidth,region.right);
const top=Math.max(0,region.top),bottom=Math.min(innerHeight,region.bottom);
const visible=[];
let point=null;
for(const node of pane.querySelectorAll(".component:not([hidden])")) {
  const box=node.getBoundingClientRect();
  const l=Math.max(left,box.left),r=Math.min(right,box.right);
  const t=Math.max(top,box.top),b=Math.min(bottom,box.bottom);
  if(r-l<=1||b-t<=1)continue;
  const id=node.dataset.controlId || node.querySelector("[data-component]")?.dataset.component;
  if(id)visible.push(id);
  if(!point && r-l>=20 && b-t>=20) {
    const x=Math.floor((l+r)/2),y=Math.floor((t+b)/2);
    if(document.elementFromPoint(x,y)?.closest(".component")===node)point={x,y};
  }
}
return {width:innerWidth,height:innerHeight,clientWidth:pane.clientWidth,clientHeight:pane.clientHeight,
  region:{left:region.left,top:region.top,width:region.width},maximum:pane.scrollHeight-pane.clientHeight,
  top:pane.scrollTop,rootY:window.scrollY,visible,point};
`;

export const startScrollRecorder = String.raw`
const pane=document.querySelector(".workbench-scroll");
if(!pane)throw Error("Missing workbench scroll surface");
const t={pane,start:performance.now(),finish:null,frames:[],wheels:[],movements:[],
  initialTop:pane.scrollTop,lastTop:pane.scrollTop,maximum:pane.scrollHeight-pane.clientHeight,
  focus:document.activeElement,focusChanged:false,rootMoved:window.scrollY!==0,previous:null,handle:null,done:false};
t.onWheel=event=>{
  t.wheels.push({at:performance.now(), trusted:event.isTrusted, dy:event.deltaY, mode:event.deltaMode,
    overCard:Boolean(event.target?.closest?.(".component"))});
};
t.onScroll=()=>{
  const top=pane.scrollTop;
  if(top!==t.lastTop) {
    t.movements.push({at:performance.now(),before:t.lastTop,after:top});
    t.lastTop=top;
  }
};
t.onRootScroll=()=>{ if(window.scrollY!==0)t.rootMoved=true; };
t.onFocus=event=>{ if(event.target!==t.focus)t.focusChanged=true; };
pane.addEventListener("wheel",t.onWheel,{capture:true,passive:true});
pane.addEventListener("scroll",t.onScroll,{passive:true});
window.addEventListener("scroll",t.onRootScroll,{passive:true});
document.addEventListener("focusin",t.onFocus,true);
function next(at) {
  if(t.previous!==null)t.frames.push({at,delta:at-t.previous});
  t.previous=at;
  if(t.finish!==null && at>=t.finish+17){t.done=true;t.onDone?.();return;}
  t.handle=requestAnimationFrame(next);
}
t.handle=requestAnimationFrame(next);
window.__rustyQaWheel=t;
`;
export const endScrollWork = "window.__rustyQaWheel.finish=performance.now();";
export const takeScrollRecorder = String.raw`
const t=window.__rustyQaWheel;
const done=arguments[0];
const complete=()=>done({frames:t.frames,wheels:t.wheels,movements:t.movements,
  start:t.start,finish:t.finish,initialTop:t.initialTop,finalTop:t.pane.scrollTop,maximum:t.maximum,
  focusPreserved:!t.focusChanged&&document.activeElement===t.focus,rootMoved:t.rootMoved||window.scrollY!==0});
if(t.done)complete();else t.onDone=complete;
`;
export const cleanupScrollRecorder = String.raw`
const t=window.__rustyQaWheel;
if(t) {
  cancelAnimationFrame(t.handle);
  t.pane.removeEventListener("wheel",t.onWheel,true);
  t.pane.removeEventListener("scroll",t.onScroll);
  window.removeEventListener("scroll",t.onRootScroll);
  document.removeEventListener("focusin",t.onFocus,true);
  delete window.__rustyQaWheel;
}
`;

function ordered(events,label) {
  assert.ok(Array.isArray(events) && events.length > 0,label + ": no observations");
  let prior = -Infinity;
  for (const event of events) {
    assert.ok(Number.isFinite(event?.at) && event.at >= prior,label + ": invalid time ordering");
    prior = event.at;
  }
}

export function analyzeScrollTrace(sample) {
  assert.equal(sample?.kind,"trusted-x11-wheel","product: missing real X11 wheel evidence");
  const {trace,witness} = sample;
  assert.ok(trace && witness,"product: missing scroll trace or viewport witness");
  const {before,advanced,restored} = witness;
  assert.ok(before?.width >= 791 && before.height > 0 && before.clientHeight > 0 && before.maximum > 0 && before.rootY === 0
    && before.point && Number.isInteger(before.point.x) && Number.isInteger(before.point.y),
    "wheel: no scrollable wide workbench with a real card");
  assert.ok(advanced?.top > before.top && advanced.rootY === 0 && restored?.top === before.top && restored.rootY === 0,
    "wheel: actual viewport did not move down and back");
  for (const viewport of [before,advanced,restored]) {
    assert.ok(Array.isArray(viewport.visible) && viewport.visible.length > 0,"wheel: visible card witness is absent");
    assert.equal(viewport.maximum,before.maximum,"wheel: scroll range changed during its witness");
    assert.equal(viewport.clientHeight,before.clientHeight,"wheel: viewport changed size during its witness");
  }
  assert.notDeepEqual(advanced.visible,before.visible,"wheel: scrolling did not expose a different card set");
  assert.equal(trace.initialTop,before.top,"wheel: recorded workload did not start at the witnessed position");
  assert.equal(trace.maximum,before.maximum,"wheel: recorded scroll range differs from witness");
  assert.equal(trace.rootMoved,false,"wheel: root/document scrolled instead of the workbench");
  assert.equal(trace.focusPreserved,true,"wheel: input unexpectedly changed focus");
  assert.ok(Number.isFinite(trace.start) && Number.isFinite(trace.finish) && trace.finish > trace.start,"wheel: invalid workload duration");
  assert.ok(Number.isFinite(trace.initialTop) && trace.initialTop >= 0 && trace.initialTop <= trace.maximum,"wheel: initial offset outside range");

  const {wheels,movements,frames}=trace;
  ordered(wheels,"wheel");
  ordered(movements,"scroll movement");
  ordered(frames,"scroll frame");
  assert.equal(wheels.length,wheelNotches,"wheel: incomplete native input sequence");
  assert.equal(wheels[0].overCard,true,"wheel: pointer did not start over a catalog card");
  assert.ok(wheels.every((event,i) => event.trusted === true && Number.isFinite(event.dy)
    && Math.sign(event.dy)===(i%2===0 ? 1 : -1) && event.at>=trace.start && event.at<=trace.finish),
    "wheel: untrusted, incomplete or incorrect native directions");
  let position=trace.initialTop,up=0,down=0,upPx=0,downPx=0;
  for (const movement of movements) {
    assert.equal(movement.before,position,"scroll movement: discontinuous offsets");
    assert.ok(Number.isFinite(movement.after) && movement.after>=0 && movement.after<=trace.maximum
      && movement.after!==movement.before && movement.at>=wheels[0].at && movement.at<=trace.finish,
      "scroll movement: missing genuine in-range offset change");
    const delta=movement.after-movement.before;
    if(delta>0){down++;downPx+=delta;} else {up++;upPx-=delta;}
    position=movement.after;
  }
  assert.ok(up>0&&down>0,"wheel: both observed movement directions are required");
  assert.equal(trace.finalTop,position,"wheel: final viewport was not witnessed");
  assert.ok(frames.every((frame,i) => Number.isFinite(frame.delta) && frame.delta>0
    && (!i || Math.abs(frame.at-frames[i-1].at-frame.delta)<.001)),
    "scroll frame: nonpositive, gapped or fabricated intervals");
  assert.ok(frames[0].at-frames[0].delta<=wheels[0].at && frames.at(-1).at>=movements.at(-1).at,
    "scroll frame: frame recorder did not cover the wheel motion");

  const active = new Set();
  for (const [i,wheel] of wheels.entries()) {
    const end=wheels[i+1]?.at ?? trace.finish;
    const motion=movements.filter(sample=>sample.at>=wheel.at && (i+1<wheels.length ? sample.at<end : sample.at<=end));
    assert.ok(motion.some(sample=>Math.sign(sample.after-sample.before)===Math.sign(wheel.dy)),
      "wheel: no witnessed movement for native notch " + (i+1));
    const relevant=frames.filter(frame=>frame.at>=wheel.at && frame.at-frame.delta<=motion.at(-1).at);
    assert.ok(relevant.length,"wheel: no measured frame over movement for notch " + (i+1));
    for(const frame of relevant)active.add(frame);
  }
  assert.ok(active.size>=wheelNotches,"wheel: not enough active frames for the complete native input");
  return {fullWorkload:frameStats([...active]),trustedWheels:wheels.length,movements:{up,down,upPx,downPx},
    motionSpanMs:movements.at(-1).at-wheels[0].at,frameCoverageComplete:true};
}

export const makeSimpleScrollDocument = String.raw`
const product=window.__rustyQaScrollGeometry;
document.body.style.margin="0";
document.body.style.background="#0e0d10";
document.body.style.color="#f7f0f2";
const pane=document.createElement("main");
pane.className="workbench-scroll";
pane.tabIndex=-1;
pane.style.cssText="position:absolute;overflow:auto;scrollbar-gutter:stable;left:"+product.region.left+
  "px;top:"+product.region.top+"px;width:"+product.region.width+"px;height:"+product.clientHeight+"px";
document.body.append(pane);
const total=product.clientHeight+product.maximum;
const count=Math.ceil(total/32);
for(let i=0;i<count;i++) {
  const row=document.createElement("div");
  row.className="component";
  row.dataset.controlId="control-"+i;
  // The final row may be shorter than a line box in a given WebKit/font.
  // Clip text so its overflow cannot inflate the matched native scroll range.
  row.style.cssText="box-sizing:border-box;overflow:hidden;white-space:nowrap;background:#1a171d;border-bottom:1px solid #362f39;height:"+Math.min(32,total-i*32)+"px";
  row.textContent="Native scroll control "+(i+1);
  pane.append(row);
}
pane.focus({preventScroll:true});
`;
