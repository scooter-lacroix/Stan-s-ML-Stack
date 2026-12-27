import assert from "node:assert/strict";
import test from "node:test";
import vm from "node:vm";
import {readFileSync} from "node:fs";
import {makeRouteIdentity,readRouteIdentity,routeIdentityLimit} from "./route-identity.mjs";
import {createHostCorrelation,correlateTrace} from "./phase-correlation.mjs";
import {startRecorder,cleanupRecorder} from "./phase-trace.mjs";

const src=file=>readFileSync(new URL(file,import.meta.url),"utf8");
const source=src("../../ui/app.mjs");
const librarySource=src("../../ui/library-view.mjs");
const native=src("./native-ui.mjs");
function slice(s,start,end){
  const begin=s.indexOf(start),finish=s.indexOf(end,begin);
  assert.ok(begin>=0&&finish>begin,start);
  return s.slice(begin,finish);
}

// The real route admission/render/swap source runs against a deterministic
// DOM and library binder fixture. This is not a native layout/timing test.
function routeFixture(){
  let doc,view,restoredRows=0,disposed=0;
  const byId=new Map(),parkingRequests=[];
  class Node {
    constructor(id="",classes=[],attrs=[]){this.id=id;this.classes=new Set(classes);this.attrs=new Set(attrs);
      this.children=[];this.parentElement=null;this.textContent="";this.hidden=false;}
    get ownerDocument(){return doc;}
    get classList(){return {contains:c=>this.classes.has(c)};}
    get parentNode(){return this.parentElement;}
    get childNodes(){return this.children;}
    get firstChild(){return this.children[0]??null;}
    get firstElementChild(){return this.firstChild;}
    get isConnected(){return this===view||!!this.parentElement?.isConnected;}
    append(...nodes){for(const node of nodes){if(node.parentElement)node.parentElement.children=node.parentElement.children.filter(n=>n!==node);
      node.parentElement=this;this.children.push(node);} }
    replaceChildren(...nodes){for(const child of this.children)child.parentElement=null;this.children=[];this.append(...nodes);}
    contains(node){return node===this||this.children.some(child=>child.contains(node));}
    hasAttribute(name){return this.attrs.has(name);}
    setAttribute(name){this.attrs.add(name);}
    focus(){doc.activeElement=this;}
    querySelector(selector){
      if(selector.startsWith("#"))return doc.getElementById(selector.slice(1));
      if(!byId.has(selector)||!byId.get(selector).isConnected){const item=new Node();byId.set(selector,item);(this===view?this.firstElementChild:this).append(item);}
      return byId.get(selector);
    }
    set innerHTML(markup){
      if(this!==view)return;
      if(markup==="fixture-overview"){
        const h=new Node("",["control-room-head"]),title=new Node("page-title");
        title.textContent="Control room";h.append(title);
        this.replaceChildren(h,new Node("",["signal-console"]),new Node("",["workspace-rack"]),new Node("",["orientation"]));
      }else{
        assert.match(markup,/^<section class="component-library" aria-labelledby="page-title"><header class="library-title"/);
        assert.match(markup,/<h1 id="page-title">Component library<\/h1>/);
        assert.match(markup,/<ul id="catalog-list"/);
        const root=new Node("",["component-library"]),head=new Node("",["library-title"]),title=new Node("page-title");
        title.textContent="Component library";head.append(title);
        const list=new Node("catalog-list"),index=new Node("",["library-index"]);index.append(list);root.append(head,index);
        for(const id of ["catalog-status","selection-count","selection-conflict","library-hidden-selected"])root.append(new Node(id));
        this.replaceChildren(root);
      }
    }
  }
  view=new Node("view");view.scrollTop=0;
  const find=(node,id)=>node.id===id?node:node.children.map(child=>find(child,id)).find(Boolean)??null;
  doc={activeElement:view,getElementById:id=>find(view,id)};
  const modelRoutes=[];modelRoutes.busy=()=>false;modelRoutes.leave=()=>{};
  const state={view:"overview",startup:"ready",platform:"linux",sandbox:"native",observedTarget:{kind:"linux"},
    evidenceRevision:0,workspaceInventory:null,hostCheckEvidence:null,notice:null,selected:new Set(),query:"",category:"",
    catalog:[{id:"rocm",title:"ROCm",category:"core",label:"Core"}]};
  const no=()=>{};
  let next="overview";
  const globals={document:doc,view,state,modal:{open:false},modelRoutes,
    renderedRoute:null,routeVisit:0,parkedOverview:null,parkedCatalog:null,overviewTouched:false,catalogTouched:false,
    renderedInventory:null,noticeNode:null,ownerSlot:null,catalogMount:null,renderedGuideSaveFailed:null,
    renderedOwnerSupported:null,renderedWelcomeReady:null,renderedActivityRoute:null,
    guideRetry:null,firstAnswerControls:null,windowsView:null,
    canRunChecks:()=>true,routeFromLocation:()=>next,routeTitles:{overview:"Control room",components:"Component library"},
    terminalReview:{leaveRoute:no},checksView:{reset:no,routeArrived:no},operations:{unmount:no},preferences:{unmount:no},
    fixedChrome:{matches:true},workbenchScroll:{scrollTop:99},window:{scrollTo:no},
    syncRail:no,syncRocmReview:no,syncNotice:no,nativeSelected:()=>false,
    focusIdentity:()=>null,attachOwner:no,legacyComponentDetails:no,
    overviewRoots:["control-room-head","signal-console","workspace-rack","orientation"],
    overviewActivity:()=>({route:"checks"}),hostGuideSaveFailed:()=>false,guideCheckpointState:()=>"ready",
    overview:()=>"fixture-overview",guideSaveFailure:"",nativeOwnerSupported:()=>false,overviewInventory:()=>null,
    catalogBar:()=>"",indexCatalog:items=>items,catalogNotice:()=>"",validateCatalogSelection:no,filterCatalog:no,renderSelection:no,
    inferenceNav:{contains:()=>true},dismissInference:no,esc:String,
    createLibrary(root,_details,_changed,retained){
      const list=doc.getElementById("catalog-list");
      if(retained){assert.equal(retained.list,list);restoredRows++;}
      const rows=retained?.rows??new Map();
      return {rows,setFilterParking(requested){
        assert.equal(typeof requested,"boolean");
        parkingRequests.push(requested);
      },replace(items){
        list.replaceChildren(...items.map(item=>{
          const row=new Node("",["component","library-row"],["data-library-row"]);rows.set(item.id,{card:row});return row;
        }));
      },retentionSnapshot(){return {list,rows};},dispose(){disposed++;}};
    }};
  const context=vm.createContext(globals);
  const code=[
    slice(librarySource,"export function libraryMarkup(","function rowMarkup(").replace("export function","function"),
    slice(source,"function canReuseOverview(","function syncOverview("),
    slice(source,"function syncOverview(","function guideCheckpointState("),
  ];
  // The complete function slices use exact following declarations.
  // No product route logic is rewritten.
  code.push(slice(source,"function disposeCatalog(","function canSwitchTarget("));
  code.push(slice(source,"function ownsCurrentControl(","const nativeControlRoute"));
  code.push(slice(source,"function onWorkspaceInteraction(",'document.addEventListener("pointerdown"'));
  code.push(slice(source,"function syncCatalog(","function filterCatalog("));
  code.push(slice(source,"function render(quickCheckLauncher=","function announce("));
  code.push(slice(source,"function syncRoute(", 'window.addEventListener("hashchange"'));
  vm.runInContext(code.join("\n"),context);
  // Initial exact Overview render and four ordinary route transitions.
  vm.runInContext("render()",context);
  // Instantiate the real serialized QA recorder, not another identity
  // implementation. No callback or timed workload is needed for this fixture.
  const listeners=[],pageWindow={};
  for(const target of [doc,pageWindow]){
    target.addEventListener=(type,fn,options)=>listeners.push({target,type,fn,options});
    target.removeEventListener=(type,fn,capture)=>{
      const at=listeners.findIndex(row=>row.target===target&&row.type===type&&row.fn===fn&&row.options.capture===capture);
      assert.notEqual(at,-1);listeners.splice(at,1);
    };
  }
  const recorder=vm.createContext({document:doc,window:pageWindow,location:{hash:"#overview"},
    performance:{now:()=>1,timeOrigin:2},requestAnimationFrame:()=>1,cancelAnimationFrame:()=>{}});
  vm.runInContext("(function(){"+startRecorder+"})",recorder)(true,()=>{});
  const capture=route=>JSON.parse(JSON.stringify(pageWindow.__rustyQaTrace.identifyRoute(route,doc.getElementById("page-title"))));
  const cleanup=()=>{vm.runInContext("(function(){"+cleanupRecorder+"})()",recorder);
    assert.equal(listeners.length,0);assert.equal(Object.hasOwn(pageWindow,"__rustyQaTrace"),false);};
  const navigate=route=>{next=route;vm.runInContext("syncRoute()",context);assert.equal(doc.activeElement,view);};
  const owned=(node,route)=>{globals.probeNode=node;globals.probeRoute=route;return vm.runInContext("ownsCurrentControl(probeNode,probeRoute)",context);};
  const touch=node=>{globals.probeNode=node;vm.runInContext("onWorkspaceInteraction({target:probeNode,type:'pointerdown'})",context);};
  return {doc,view,state,navigate,capture,owned,touch,cleanup,counts:()=>({restoredRows,disposed}),
    parkingRequests:()=>parkingRequests.slice()};
}

test("actual renderer park/swap/render path distinguishes retained and new route nodes, with original focus/disconnection/authority",()=>{
  const f=routeFixture();
  const overview=f.capture("overview");
  f.navigate("components");
  const first=f.capture("components"),root=f.view.firstChild,row=f.doc.getElementById("catalog-list").firstElementChild;
  assert.ok(readRouteIdentity(first)?.firstRowId);
  assert.equal(f.owned(row,"components"),true);
  f.navigate("overview");
  assert.deepEqual(f.capture("overview"),overview);
  assert.equal(root.isConnected,false);assert.equal(row.isConnected,false);assert.equal(f.owned(row,"components"),false);
  f.navigate("components");
  assert.deepEqual(f.capture("components"),first);
  assert.equal(f.counts().restoredRows,1);
  assert.equal(f.view.firstChild,root);
  assert.equal(f.doc.getElementById("catalog-list").firstElementChild,row);
  // Pointer interaction retires a possible pressed control, not just a label.
  f.touch(row);f.navigate("overview");f.navigate("components");
  const changed=f.capture("components");
  for(const key of ["titleId","catalogRootId","firstRowId"])assert.notEqual(changed[key],first[key],key);
  assert.equal(root.isConnected,false);assert.equal(f.owned(row,"components"),false);
  const stale=f.doc.getElementById("catalog-list").firstElementChild;
  f.navigate("overview");f.state.evidenceRevision++;f.navigate("components");
  const staleChanged=f.capture("components");
  for(const key of ["titleId","catalogRootId","firstRowId"])assert.notEqual(staleChanged[key],changed[key],key);
  assert.equal(stale.isConnected,false);assert.equal(f.owned(stale,"components"),false);
  assert.equal(f.counts().disposed,3);
  assert.deepEqual(f.parkingRequests(),[true,true,true,true],"native Linux opts in on every new or retained component visit");
  f.cleanup();
});

test("the actual route binder does not opt nonnative or not-ready catalogues into parking",()=>{
  for(const change of [{sandbox:"flatpak"},{platform:"windows",sandbox:"wsl2"},{startup:"loading"}]){
    const f=routeFixture();
    try{
      Object.assign(f.state,change);f.navigate("components");
      assert.deepEqual(f.parkingRequests(),[false]);
    }finally{f.cleanup();}
  }
});

test("bounded weak identities expose no node content and never recycle after capacity",()=>{
  const identify=makeRouteIdentity(2);
  const one={id:"page-title",isConnected:true,textContent:"not recorded"};
  const two={id:"page-title",isConnected:true},three={id:"page-title",isConnected:true};
  assert.deepEqual(identify("overview",one),{titleId:1,catalogRootId:null,firstRowId:null});
  assert.deepEqual(identify("overview",one),{titleId:1,catalogRootId:null,firstRowId:null});
  assert.deepEqual(identify("overview",two),{titleId:2,catalogRootId:null,firstRowId:null});
  assert.equal(identify("overview",three),null);
  assert.equal(identify("overview",one),null);
  const real=makeRouteIdentity(routeIdentityLimit);
  const nodes=Array.from({length:routeIdentityLimit+1},()=>({id:"page-title",isConnected:true}));
  for(let i=0;i<routeIdentityLimit;i++)assert.equal(real("overview",nodes[i]).titleId,i+1);
  assert.equal(real("overview",nodes.at(-1)),null);assert.equal(real("overview",nodes[0]),null);
  assert.equal(readRouteIdentity({titleId:1,catalogRootId:2,firstRowId:3,extra:"not recorded"}),null);
  assert.equal(readRouteIdentity({titleId:1,catalogRootId:1,firstRowId:2}),null);
  assert.equal(readRouteIdentity({titleId:routeIdentityLimit+1,catalogRootId:null,firstRowId:null}),null);
});

const fixtureSource=src("./phase-correlation.test.mjs");
const clockFixture=vm.runInNewContext("("+slice(fixtureSource,"function fixture(","\ntest(\"bounded").trim()+")");
function hosted(surface="product"){
  const x=clockFixture();
  x.host.identitySurface=surface;
  for(let i=0;i<4;i++){
    const c=surface==="product"?{titleId:1,catalogRootId:2,firstRowId:i<2?3:5}:{titleId:1,catalogRootId:null,firstRowId:null};
    const o={titleId:surface==="product"?4:1,catalogRootId:null,firstRowId:null};
    x.host.commands[i*11+2].witness.routeIdentity=c;
    x.host.commands[i*11+9].witness.routeIdentity=o;
  }
  return x;
}
test("route identity reports only final title witnesses; old clock output and frame gate remain equal",()=>{
  const plain=clockFixture(),x=hosted();
  const base=correlateTrace(plain.trace,plain.host),result=correlateTrace(x.trace,x.host);
  const {routeIdentity,...unchanged}=result;
  assert.deepEqual(unchanged,base);
  assert.equal(routeIdentity.status,"observed");
  assert.deepEqual(routeIdentity.visits[1].sameAsPrevious,{title:true,catalogRoot:true,firstRow:true,overviewTitle:true});
  assert.deepEqual(routeIdentity.visits[2].sameAsPrevious,{title:true,catalogRoot:true,firstRow:false,overviewTitle:true});
  const control=hosted("control");
  assert.equal(correlateTrace(control.trace,control.host).routeIdentity.status,"observed");
  control.host.commands[2].witness.routeIdentity.titleId=6;
  assert.equal(correlateTrace(control.trace,control.host).routeIdentity.reason,"route-identity-control-title");
  // A preceding failed poll can carry an otherwise plausible timestamp but
  // never an identity; the final successful poll is the only admitted one.
  const first=x.host.commands[2];
  x.host.commands.splice(2,0,{...first,end:first.start+1,witness:{...first.witness,at:first.witness.at-.5}});
  first.start+=1;
  assert.equal(correlateTrace(x.trace,x.host).routeIdentity.reason,"route-identity-unexpected-sample");
  delete x.host.commands[2].witness.routeIdentity;
  assert.equal(correlateTrace(x.trace,x.host).routeIdentity.status,"observed");
});

test("identity malformed/missing/cross-role/focus samples fail only the optional witness",()=>{
  for(const [name,mutate,reason] of [
    ["missing",x=>delete x.host.commands[2].witness.routeIdentity,"route-identity-shape"],
    ["empty product",x=>x.host.commands[2].witness.routeIdentity={titleId:1,catalogRootId:null,firstRowId:null},"route-identity-shape"],
    ["overflow",x=>x.host.commands[2].witness.routeIdentity.firstRowId=routeIdentityLimit+1,"route-identity-shape"],
    ["alias",x=>x.host.commands[9].witness.routeIdentity.titleId=1,"route-identity-alias"],
    ["focus",x=>x.host.commands[3].witness.routeIdentity={titleId:1,catalogRootId:2,firstRowId:3},"route-identity-unexpected-sample"]
  ]){
    const x=hosted(),before=correlateTrace(x.trace,x.host);
    mutate(x);const after=correlateTrace(x.trace,x.host);
    assert.equal(after.routeIdentity.status,"unavailable",name);assert.equal(after.routeIdentity.reason,reason,name);
    const {routeIdentity:_a,...old}=before,{routeIdentity:_b,...next}=after;
    assert.deepEqual(next,old,name);
  }
  const invalid=hosted();invalid.trace.correlation.overflow=true;
  const after=correlateTrace(invalid.trace,invalid.host);
  assert.equal(after.status,"unavailable");
  assert.deepEqual(after.routeIdentity,{status:"unavailable",reason:"clock-correlation-unavailable"});
});

test("actual title script samples only expected final title, after original page clock, and never adds a browser call",async()=>{
  const navigateCode=slice(native,"async function navigate(","const dimensions").trim();
  const calls=[],order=[],title={id:"page-title",textContent:"Wrong"};
  let ticks=0;
  const document={getElementById(id){assert.equal(id,"page-title");return title;},activeElement:{id:"view"}};
  const window={__rustyQaTrace:{identifyRoute(route,node){order.push("identity");assert.equal(node,title);assert.equal(route,"components");
    return {titleId:1,catalogRootId:2,firstRowId:3};}}};
  const ctx=vm.createContext({document,window,performance:{now(){order.push("clock");return 5;},timeOrigin:7}});
  const execution=async script=>{calls.push("execute");return vm.runInContext("(function(){"+script+"})()",ctx);};
  const element=async()=>{calls.push("element");return "/element";};
  const api=async()=>{calls.push("click");};
  const until=async(check)=>{assert.equal(await check(),false);title.textContent="Component library";assert.equal(await check(),true);};
  const observer=createHostCorrelation(()=>++ticks,"product");
  const navigate=vm.runInContext("("+navigateCode+")",vm.createContext({execution,element,api,until,assert}));
  await navigate("components","Component library",observer);
  assert.deepEqual(calls,["element","click","execute","execute","execute"]);
  assert.deepEqual(order,["clock","clock","identity","clock"]);
  assert.equal(observer.snapshot().commands[2].witness.routeIdentity,undefined);
  assert.deepEqual(observer.snapshot().commands[3].witness.routeIdentity,{titleId:1,catalogRootId:2,firstRowId:3});
  // A refused/failed identity sample cannot suppress the exact title/focus.
  title.textContent="Wrong";
  window.__rustyQaTrace.identifyRoute=()=>{throw Error("optional witness failure");};
  const retry=createHostCorrelation(()=>++ticks,"product");
  await navigate("components","Component library",retry);
  assert.equal(retry.snapshot().commands[3].witness.routeIdentity,null);
  assert.equal(calls.length,10);
});
