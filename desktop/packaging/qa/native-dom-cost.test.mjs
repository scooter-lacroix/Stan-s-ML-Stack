import assert from "node:assert/strict";
import {test} from "node:test";
import {runInNewContext} from "node:vm";
import {installDomCost,readDomCost,removeDomCost,runDomCostDiagnostic} from "./native-dom-cost.mjs";

// Deterministic unit fixture for recording and cleanup, not a browser proof.
function fixture({blockedHook=false,stopTail=false}={}) {
  let now=0,count=22;
  const clock=()=>now;
  const location={hash:""};
  const document={activeElement:null};
  class Element {
    constructor(id) {this.id=id;}
    get innerHTML() {return this.markup;}
    set innerHTML(value) {now+=3;this.markup=value;}
    insertAdjacentHTML() {now+=2;}
    focus() {now+=4;document.activeElement=this;}
    contains(node) {return node===notice||node===view;}
  }
  const view=new Element("view"),notice=new Element("catalog-status"),other=new Element("unrelated");
  const heading={textContent:"Your ML workstation."},field={value:""};
  document.getElementById=id=>({view,"catalog-search":field,"page-title":heading})[id];
  document.querySelector=()=>null;
  document.querySelectorAll=()=>Array(count);
  const bound=new Map();
  const window={
    addEventListener(type,fn,flags) {
      const current=bound.get(type)??[];
      current.push({fn,capture:flags.capture===true});
      bound.set(type,current);
    },
    removeEventListener(type,fn,capture) {
      bound.set(type,bound.get(type).filter(old=>old.fn!==fn||old.capture!==capture));
    },
    scrollTo() {}
  };
  if (blockedHook) Object.defineProperty(Element.prototype,"insertAdjacentHTML",{
    value:Element.prototype.insertAdjacentHTML,configurable:false
  });
  const watched=()=>["innerHTML","insertAdjacentHTML","focus"].map(key=>
    Object.getOwnPropertyDescriptor(Element.prototype,key));
  const baseline=watched();
  const execution=script=>runInNewContext("(function(){"+script+"})()",{window,document,location,performance:{now:clock}});
  function fire(type,target,trusted=true) {
    const event={type,target,isTrusted:trusted};
    for (const {fn,capture} of bound.get(type)??[]) if (capture) fn(event);
    if (type==="hashchange") {
      heading.textContent=location.hash==="#components"?"Explore components.":"Your ML workstation.";
      view.innerHTML="<span>local approved synthetic payload</span>";
      notice.insertAdjacentHTML("beforeend","synthetic fixture");
      other.innerHTML="unrelated secret"; // Must not contribute an operation.
      view.focus({preventScroll:true});
    }
    if (!stopTail) for (const {fn,capture} of bound.get(type)??[]) if (!capture) fn(event);
  }
  function activity({trusted=true}={}) {
    for (let i=0;i<4;i++) {
      for (const route of ["components","overview"]) {
        fire("click",{closest:()=>({dataset:{route}})},trusted);
        location.hash="#"+route;
        fire("hashchange",window,trusted);
        if (route==="components") for (const value of ["r","ro","roc","rocm",""]) {
          field.value=value;
          count=value==="rocm"?2:22;
          fire("input",field,trusted);
        }
      }
    }
  }
  return {execution,activity,assertClean(){
    assert.deepEqual(watched(),baseline);
    assert.ok([...bound.values()].every(entries=>entries.length===0));
    assert.equal(execution(readDomCost),null);
  }};
}

test("separates listener brackets and exact scoped HTML, insert and focus operations",()=>{
  const f=fixture();
  assert.equal(f.execution(installDomCost("product",22)).status,"ready");
  try {
    f.activity();
    const report=f.execution(readDomCost);
    assert.equal(report.status,"observed");
    assert.equal(report.proof.captureCount,36);
    assert.equal(report.proof.bubbleCount,36);
    assert.equal(report.proof.routeArrivals,8);
    assert.equal(report.proof.inputs,20);
    assert.equal(report.distributions["operation/hashchange:components/innerHTML"].count,4);
    assert.equal(report.distributions["operation/hashchange:components/innerHTML"].maxMs,3);
    assert.equal(report.distributions["operation/hashchange:components/insertAdjacentHTML"].maxMs,2);
    assert.equal(report.distributions["operation/hashchange:overview/mainFocus"].maxMs,4);
    assert.equal(report.distributions["event/hashchange:components"].maxMs,12);
    assert.equal(report.distributions["event/input"].zeros,20);
    assert.doesNotMatch(JSON.stringify(report),/local approved synthetic|unrelated secret|rocm/);
  } finally {assert.equal(f.execution(removeDomCost),true);}
  f.assertClean();
});

test("synthetic or unfinished dispatch is incomplete and emits no timings",()=>{
  for (const [options,actions] of [[{}, {trusted:false}],[{stopTail:true},{}]]) {
    const f=fixture(options);
    assert.equal(f.execution(installDomCost("product",22)).status,"ready");
    try {
      f.activity(actions);
      const report=f.execution(readDomCost);
      assert.equal(report.status,"incomplete");
      assert.equal(report.distributions,undefined);
    } finally {assert.equal(f.execution(removeDomCost),true);}
    f.assertClean();
  }
});

test("unsupported required hooks restore any earlier descriptor immediately",()=>{
  const f=fixture({blockedHook:true});
  const status=f.execution(installDomCost("product",22));
  assert.equal(status.status,"unsupported");
  assert.equal(status.support.insertAdjacentHTML,"not-patchable");
  assert.equal(status.cleaned,true);
  f.assertClean();
});

test("a failed workload or uncertain install still cleans and closes each fresh session",async()=>{
  let current=null,opened=0,closed=0,unpatched=0;
  const report=await runDomCostDiagnostic({
    open:async()=>{assert.equal(current,null);current=++opened;},
    prepare:async()=>{},catalogSize:22,
    execute:async script=>{
      if (script===removeDomCost) {unpatched++;return true;}
      if (current===2) throw Error("simulate transport failure after an observer script may have run");
      return {status:"ready"};
    },
    workload:async()=>{throw Error("simulate trusted input failure");},
    close:async()=>{closed++;current=null;}
  });
  assert.equal(report.status,"incomplete");
  assert.equal(report.samples.product.reason,"native-workload-or-session-failed");
  assert.equal(report.samples.minimal.reason,"native-workload-or-session-failed");
  assert.deepEqual([opened,closed,unpatched],[2,2,2]);
});
