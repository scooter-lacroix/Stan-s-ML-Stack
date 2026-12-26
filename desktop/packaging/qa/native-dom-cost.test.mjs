import assert from "node:assert/strict";
import {test} from "node:test";
import {runInNewContext} from "node:vm";
import {installDomCost,readDomCost,removeDomCost,runDomCostDiagnostic} from "./native-dom-cost.mjs";

// Deterministic unit fixture for recording and cleanup, not a browser proof.
function fixture({blockedHook=false,stopTail=false,retained=false,missingIdentity=false,falseZero=false,falseReattach=false,falseRows=false,decoyReattach=false,decoyRows=false,duplicateControl=false}={}) {
  let now=0,count=22;
  const clock=()=>now;
  const location={hash:"#overview"};
  const document={activeElement:null};
  const roots={},controls={};
  class Element {
    constructor(id,klass="") {this.id=id;this.klass=klass;this.classList={contains:name=>name===klass};this.childNodes=[];this.value="";}
    get innerHTML() {return this.markup;}
    set innerHTML(value) {
      now+=3;this.markup=value;
      if(this===view) mount(location.hash.slice(1));
      if(this.id==="catalog-list") this.childNodes=newRows();
    }
    insertAdjacentHTML() {now+=2;}
    replaceChildren(...nodes) {now+=2;this.childNodes=nodes;}
    focus() {now+=4;document.activeElement=this;}
    contains(node) {return node===notice||node===view||view.childNodes.includes(node)||Object.values(controls).includes(node);}
    querySelector(id) {return id.startsWith("#catalog-list input")?null:controls[id.slice(1)]??null;}
    querySelectorAll(query) {return query==="[data-library-row]"?this.childNodes:query.startsWith("#")&&controls[query.slice(1)]?(duplicateControl&&query==="#catalog-list"?[controls[query.slice(1)],new Element("catalog-list")]:[controls[query.slice(1)]]):[];}
  }
  const view=new Element("view"),notice=new Element("catalog-status"),other=new Element("unrelated");
  const heading={textContent:"Control room"};
  const newRows=()=>Array.from({length:22},(_,i)=>new Element("row-"+i));
  function mount(route) {
    if(route==="overview") roots[route]=["control-room-head","signal-console","workspace-rack","orientation"].map(name=>new Element("",name));
    else {
      roots[route]=[new Element("","component-library")];
      for(const id of ["catalog-list","catalog-search","catalog-category","library-inspector"]) controls[id]=new Element(id);
      controls["catalog-list"].childNodes=newRows();
    }
    view.childNodes=roots[route];
  }
  mount("overview");
  document.getElementById=id=>({view,"page-title":heading,...controls})[id];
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
  const watched=()=>["innerHTML","insertAdjacentHTML","focus","replaceChildren"].map(key=>
    Object.getOwnPropertyDescriptor(Element.prototype,key));
  const baseline=watched();
  const execution=script=>runInNewContext("(function(){"+script+"})()",{window,document,location,performance:{now:clock}});
  function fire(type,target,trusted=true) {
    const event={type,target,isTrusted:trusted};
    for (const {fn,capture} of bound.get(type)??[]) if (capture) fn(event);
    if (type==="hashchange") {
      heading.textContent=location.hash==="#components"?"Component library":"Control room";
      const route=location.hash.slice(1);
      if (retained&&roots[route]) {
        if(decoyReattach) {view.replaceChildren(other);view.childNodes=roots[route];}
        else if(falseReattach) view.childNodes=roots[route];
        else view.replaceChildren(...roots[route]);
        if((falseRows||decoyRows)&&route==="components") {
          if(decoyRows) controls["catalog-list"].innerHTML="decoy";
          controls["catalog-list"].childNodes=newRows();
        }
      } else if(falseZero) mount(route);
      else {
        view.innerHTML="<span>local approved synthetic payload</span>";
        if(route==="components") controls["catalog-list"].innerHTML="approved fixture rows";
      }
      if(missingIdentity&&route==="components") controls["catalog-list"].childNodes.pop();
      notice.insertAdjacentHTML("beforeend","synthetic fixture");
      other.innerHTML="unrelated secret"; // Must not contribute an operation.
      view.focus({preventScroll:true});
    }
    if (!stopTail) for (const {fn,capture} of bound.get(type)??[]) if (!capture) fn(event);
  }
  function activity({trusted=true,touch=false}={}) {
    for (let i=0;i<4;i++) {
      for (const route of ["components","overview"]) {
        fire("click",{closest:()=>({dataset:{route}})},trusted);
        location.hash="#"+route;
        fire("hashchange",window,trusted);
        if (touch&&i===0) {
          if(route==="components") {
            fire("pointerdown",controls["catalog-search"],trusted);
            fire("focusin",controls["catalog-search"],trusted);
            fire("focusin",controls["catalog-list"],trusted);
          } else fire("pointerdown",view.childNodes[0],trusted);
        }
        if (route==="components") for (const value of ["r","ro","roc","rocm",""]) {
          const field=controls["catalog-search"];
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
    assert.equal(report.distributions["operation/hashchange:components/innerHTML"].count,8);
    assert.equal(report.routeRetention.arrivals.filter(x=>x.roots==="replaced").length,7);
    assert.equal(report.routeRetention.arrivals[0].roots,"first");
    assert.ok(report.routeRetention.arrivals.every(x=>x.mainHtmlWrites===1));
    assert.equal(report.distributions["operation/hashchange:components/innerHTML"].maxMs,3);
    assert.equal(report.distributions["operation/hashchange:components/insertAdjacentHTML"].maxMs,2);
    assert.equal(report.distributions["operation/hashchange:overview/mainFocus"].maxMs,4);
    assert.equal(report.distributions["event/hashchange:components"].maxMs,15);
    assert.equal(report.distributions["event/input"].zeros,20);
    assert.doesNotMatch(JSON.stringify(report),/local approved synthetic|unrelated secret|rocm/);
  } finally {assert.equal(f.execution(removeDomCost),true);}
  f.assertClean();
});

test("exact retained roots and rows allow zero repeated main HTML writes, with actual reattachments",()=>{
  const f=fixture({retained:true});
  assert.equal(f.execution(installDomCost("product",22)).status,"ready");
  try {
    f.activity();
    const report=f.execution(readDomCost);
    assert.equal(report.status,"observed");
    const a=report.routeRetention.arrivals;
    assert.equal(a.length,8);
    assert.equal(a[0].roots,"first");
    assert.equal(a[0].rows,"first");
    assert.equal(a[0].mainHtmlWrites,1);
    assert.equal(a[0].catalogRowHtmlWrites,1);
    for(const entry of a.slice(1)) {
      assert.equal(entry.roots,"retained");
      assert.equal(entry.mainHtmlWrites,0);
      assert.equal(entry.mainReattachments,1);
      assert.equal(entry.catalogRowHtmlWrites,0);
      if(entry.route==="components") {
        assert.equal(entry.controls,"retained");
        assert.equal(entry.rows,"retained");
      }
    }
    assert.ok(report.routeRetention.cleared.every(x=>x.neutral===true));
    assert.equal(report.distributions["operation/hashchange:components/innerHTML"].count,2);
    assert.doesNotMatch(JSON.stringify(report),/local approved synthetic|unrelated secret|rocm/);
  } finally {assert.equal(f.execution(removeDomCost),true);}
  f.assertClean();
});

test("missing row identity or unobserved fresh/retained operations cannot manufacture a zero-write pass",()=>{
  for(const options of [
    {missingIdentity:true},{duplicateControl:true},{falseZero:true},{retained:true,falseReattach:true},{retained:true,falseRows:true},
    {retained:true,decoyReattach:true},{retained:true,decoyRows:true}
  ]) {
    const f=fixture(options);
    assert.equal(f.execution(installDomCost("product",22)).status,"ready");
    try {
      f.activity();
      const report=f.execution(readDomCost);
      assert.equal(report.status,(options.missingIdentity||options.duplicateControl)?"incomplete":"unsupported");
      assert.equal(report.distributions,undefined);
    } finally {assert.equal(f.execution(removeDomCost),true);}
    f.assertClean();
  }
});

test("pointer/focus custody uses fixed counts without adding timed events; minimal has no identity witness",()=>{
  for(const mode of ["product","minimal"]) {
    const f=fixture();
    assert.equal(f.execution(installDomCost(mode,22)).status,"ready");
    try {
      f.activity({touch:true});
      const report=f.execution(readDomCost);
      assert.equal(report.status,"observed");
      assert.equal(report.proof.captureCount,36);
      if(mode==="product") assert.deepEqual(JSON.parse(JSON.stringify(report.routeRetention.custody)),
        {catalogPointerdown:1,catalogOtherFocus:1,overviewInteraction:1});
      else assert.equal(report.routeRetention,null);
    } finally {assert.equal(f.execution(removeDomCost),true);}
    f.assertClean();
  }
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
