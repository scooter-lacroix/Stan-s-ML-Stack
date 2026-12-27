import test from "node:test";
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {decodeLiveAdvisory,liveAdvisoryMarkup,renderHistoricalReport,renderModelHistoricalReport,validInventoryProfileReceipt} from "../../ui/inference-tuning.mjs";

const digest="a".repeat(64),profile=threads=>({settings:[{parameter:"cpuThreads",value:threads}]});
const nativePin=/RUSTY_LLAMA_ARCHIVE_SHA256: &str =\s*"([a-f0-9]{64})"/.exec(
  readFileSync(new URL("../../engine/src/inference_service/mod.rs",import.meta.url),"utf8"))?.[1];
assert.match(nativePin??"",/^[a-f0-9]{64}$/);
const target={id:"native-"+digest,model:"Synthetic fixture model",backend:"llamaCpp",runtime:"Pinned fixture (not hardware)",
  device:"Synthetic device",fingerprint:{modelReceiptSha256:digest,runtimeSha256:nativePin,hardwareSha256:digest,environmentSha256:digest},
  maxContextTokens:4096,observedSlotContextTokens:1024,modelTrainingContextTokens:4096,modelFileBytes:1024,
  baseline:profile(4),parameters:[{parameter:"cpuThreads",values:[1,2,4]}]};
const distribution=values=>{
  if(!values.length)return null;
  const sorted=[...values].sort((a,b)=>a-b),mid=Math.floor(sorted.length/2);
  return {count:sorted.length,min:sorted[0],median:sorted.length%2?sorted[mid]:(sorted[mid-1]+sorted[mid])/2,max:sorted.at(-1)};
};
const durations=[[150,140,160],[90,85,100],[120,125,130],[145,155,165]];
function timing(row,index,elapsed){
  const entry=row.cases[index],w=row.workload;
  entry.samples=elapsed.map(elapsedMs=>({promptTokens:w.promptTokens,generatedTokens:w.generateTokens,elapsedMs,
    firstOutputMs:null,firstTokenMs:null,requestTokensPerSecond:w.generateTokens*1000/elapsedMs,
    prefillTokensPerSecond:null,decodeTokensPerSecond:null}));
  entry.summary=Object.fromEntries(["elapsedMs","firstOutputMs","firstTokenMs","requestTokensPerSecond",
    "prefillTokensPerSecond","decodeTokensPerSecond"].map(key=>[key,distribution(entry.samples.map(s=>s[key]).filter(x=>x!==null))]));
}
function fixture(generated=64){
  const row={id:"tuning-1",target:structuredClone(target),workload:{pattern:"prose",promptTokens:128,generateTokens:generated,repeats:3},
    cancelled:false,invalidatedProfile:false,cases:[["baseline",4],["candidate",1],["candidate",2],["baselineRepeat",4]].map(([kind,threads])=>({
      kind,profile:profile(threads),status:"completed",reason:null,effectiveContextTokens:1024,
      workerPeakRssBytes:null,comparable:true,samples:[],summary:{}
    })),historyStorage:"notSaved",cleanupConfirmed:true,measuredAdvisory:{state:"observedFaster",caseIndex:1}};
  durations.forEach((elapsed,index)=>timing(row,index,elapsed));
  return row;
}
const recommended=row=>decodeLiveAdvisory(row).state==="observedFaster";
test("only the exact unique observed winner is recommended independent of history storage and after cleanup",()=>{
  for(const state of ["saved","full","notSaved","publicationUnconfirmed"]){
    const row=fixture();row.historyStorage=state;
    const advice=decodeLiveAdvisory(row);
    assert.deepEqual([advice.state,advice.caseIndex,advice.threads],["observedFaster",1,1]);
    assert.equal(advice.range.min,640);
    assert.ok(advice.range.min>advice.baseline.max&&advice.range.min>advice.repeat.max&&advice.range.min>advice.otherMaximum);
    const markup=liveAdvisoryMarkup(advice,row.workload);
    assert.match(markup,/highest observed output rate among these tested profiles for this workload/);
    assert.match(markup,/Starting baseline range/);
    assert.match(markup,/Repeat baseline range/);
    assert.match(markup,/no statistical confidence, future speed, RAM\/VRAM fit/);
    assert.doesNotMatch(markup,/data-tuning-action|<button/); // authority adds the action separately, if eligible.
    row.cleanupConfirmed=false;assert.equal(decodeLiveAdvisory(row).reason,"cleanupUnconfirmed");
    delete row.cleanupConfirmed;assert.equal(recommended(row),false);
  }
  const alt=fixture();timing(alt,1,[200,210,220]);alt.measuredAdvisory.caseIndex=2;
  assert.equal(decodeLiveAdvisory(alt).caseIndex,2);
  alt.measuredAdvisory.caseIndex=1;assert.equal(recommended(alt),false);
});
test("corrupted roster, raw/summary evidence, cancellation, context and crossing/touching rates cannot recommend",()=>{
  for(const mutate of [
    r=>delete r.measuredAdvisory,r=>r.measuredAdvisory.caseIndex=0,r=>r.measuredAdvisory.caseIndex=2,
    r=>r.measuredAdvisory.caseIndex=true,r=>r.measuredAdvisory.extra=true,r=>r.cancelled=true,
    r=>r.invalidatedProfile=true,r=>r.cases.length=1,r=>r.cases.pop(),r=>r.cases[2].profile=r.cases[1].profile,
    r=>r.cases[1].profile.settings.push({parameter:"gpuLayers",value:1}),r=>r.cases[1].profile=profile(3),
    r=>{r.target.parameters[0].values.push(8);r.cases[1].profile=profile(8);},
    r=>r.target.observedSlotContextTokens=1025,r=>r.cases[1].effectiveContextTokens=1025,
    r=>r.cases[1].effectiveContextTokens=null,r=>r.workload.repeats=2,
    r=>r.target.fingerprint.environmentSha256="invalid",r=>r.target.fingerprint.hardwareSha256="invalid",
    r=>r.target.fingerprint.runtimeSha256="d".repeat(64),
    r=>r.cases[1].samples[0].promptTokens-=1,r=>r.cases[1].samples[0].generatedTokens-=1,
    r=>r.cases[1].samples[0].elapsedMs=0,r=>r.cases[1].samples[0].elapsedMs=NaN,
    r=>r.cases[1].samples[0].requestTokensPerSecond+=1,
    r=>r.cases[1].summary.requestTokensPerSecond.max+=1,r=>r.cases[1].samples.pop(),
    r=>r.cases[1].comparable=false,r=>Object.assign(r.cases[1],{status:"failed",reason:"invalidEvidence",comparable:false}),
    r=>Object.assign(r.cases[1],{status:"skipped",reason:"workerUnavailable",comparable:false}),
    r=>timing(r,2,[100,120,130]),r=>timing(r,2,[95,120,130]),r=>timing(r,2,[90,85,100]),
    r=>timing(r,0,[100,140,160]),r=>timing(r,3,[100,155,165]),r=>timing(r,3,[170,180,190]),
    r=>{timing(r,1,[200,210,220]);timing(r,2,[190,200,210]);}
  ]){
    const row=fixture();mutate(row);
    const no=decodeLiveAdvisory(row);
    assert.notEqual(no.state,"observedFaster",mutate.toString());
    assert.doesNotMatch(liveAdvisoryMarkup(no,row.workload),/tuning-advisory-action|<button/);
  }
  const no=fixture();no.measuredAdvisory={state:"inconclusive",reason:"baselineDrift"};
  assert.match(liveAdvisoryMarkup(decodeLiveAdvisory(no),no.workload),/baseline ranges do not overlap/);
  for(const reason of [["baselineDrift"],{reason:"baselineDrift"},0,true,null,"displayPrecision","unverified"]){
    no.measuredAdvisory={state:"inconclusive",reason};
    assert.deepEqual(decodeLiveAdvisory(no),{state:"inconclusive",reason:"unverified"});
  }
  const other=fixture();other.target.fingerprint.runtimeSha256="d".repeat(64);
  assert.deepEqual(decodeLiveAdvisory(other),{state:"inconclusive",reason:"unverified"});
});
test("rounded-to-identical values are inconclusive; one output token is request rate only; archives never render advisory",()=>{
  const close=fixture();
  timing(close,0,[40000,40000,40000]);timing(close,1,[39999.999,39999.999,39999.999]);
  timing(close,2,[40001,40001,40001]);timing(close,3,[40000,40000,40000]);
  assert.equal(decodeLiveAdvisory(close).reason,"displayPrecision");
  const one=fixture(1),advice=decodeLiveAdvisory(one);
  assert.equal(advice.state,"observedFaster");
  assert.match(liveAdvisoryMarkup(advice,one.workload),/one-token requests do not establish sustained throughput/);
  const {historyStorage,cleanupConfirmed,measuredAdvisory,...report}=fixture();
  const saved={version:1,archiveId:"benchmark-00000000000000000001-"+"a".repeat(32),recordedMs:1,cleanupConfirmed:true,report};
  assert.equal(recommended(saved.report),false);
  for(const markup of [renderHistoricalReport(saved,1),renderModelHistoricalReport(saved)]){
    assert.doesNotMatch(markup,/Measured recommendation|tuning-advisory-action|Review recommended measured profile|data-tuning-recommendation/);
  }
});

test("actual advice action helper requires one current view/receipt/scope, preserves evidence on loss, and restores focused action",async()=>{
  // Execute the exact production closure helpers (not a copy) against a small
  // DOM custody fixture. The trusted full browser flow is exercised separately.
  const sourceUrl=new URL("../../ui/inference-tuning.mjs",import.meta.url);
  const {readFile}=await import("node:fs/promises");
  const source=await readFile(sourceUrl,"utf8");
  const instrumented=source.replace(/^import (.+) from "(\.\/[^"]+)";$/gm,
    (_whole,clause,path)=>"import "+clause+" from "+JSON.stringify(new URL(path,sourceUrl).href)+";");
  const {same,sameContext,sameProfile,action}=await import("data:text/javascript;base64,"+
    Buffer.from(instrumented+"\nexport {same,sameContext,sameProfile,action};\n").toString("base64"));
  const targetChecks=source.slice(source.indexOf("  const equalTarget="),source.indexOf("  const sameTarget="));
  const helpers=source.slice(source.indexOf("  function invalidateAdvisoryAuthority("),source.indexOf("  function sync(){"));
  const uStart=source.indexOf("  function update(next={}) {"),uEnd=source.indexOf("\n  return {",uStart);
  const update=source.slice(uStart,uEnd);
  assert.ok(targetChecks.includes("matchesAdvisoryTarget")&&helpers.includes("syncAdvisoryAction"));
  const controls=new Function("same","sameContext","sameProfile","action","initial",[
    'let report=initial,current=structuredClone(report.target),latestProfileRunId=report.id;',
    'let mount={hash:"#tuning"},hash="#tuning",context={targetLabel:"native",blocked:false},advisoryAuthority=null,advisoryEpoch=0,profileInventoryUnconfirmed=false;',
    'const target=()=>current,sameVisit=visit=>visit!==null&&mount===visit&&visit.hash===hash;',
    'let applied=null;const appliedProfile=()=>applied;',
    'const body={},document={body,activeElement:body,hasFocus:()=>true};',
    'const title={focus(){document.activeElement=this;}};',
    'const targetScope={textContent:""},get=name=>name==="results-title"?title:targetScope,revealFocus=()=>{};',
    'const slot={button:null,querySelector(){return this.button;},get firstElementChild(){return this.button;},',
    'set innerHTML(markup){const owner=this;this.button={markup,attrs:{},setAttribute(k,v){this.attrs[k]=v;},',
    'remove(){owner.button=null;if(document.activeElement===this)document.activeElement=body;}};}};',
    'const rendered={receipt:report,advice:{state:"observedFaster",caseIndex:1},adviceSlot:slot};',
    'let evaluationOnly=null,review=null;const history={update(){}},sync=()=>syncAdvisoryAction(mount,rendered),busy=()=>false,load=()=>{},dismiss=()=>{review=null;};',
    targetChecks,helpers,update,
    'return {mount:()=>mount,scope:()=>context.targetLabel,epoch:()=>advisoryEpoch,report:()=>report,rendered,slot,title,document,',
    'accept:(visit,scope=context.targetLabel,epoch=advisoryEpoch)=>acceptAdvisoryAuthority(visit,scope,epoch),sync,',
    'clear:invalidateAdvisoryAuthority,changeScope:value=>update({targetLabel:value,blocked:false}),blocked:value=>update({targetLabel:context.targetLabel,blocked:value}),',
    'latest:value=>latestProfileRunId=value,current:value=>current=value,apply:value=>applied=value,depart:()=>{invalidateAdvisoryAuthority();mount={hash:"#tuning"};}};'
  ].join("\n"))(same,sameContext,sameProfile,action,fixture());
  const original=controls.mount();
  controls.sync();assert.equal(controls.slot.button,null);
  controls.accept(original);controls.sync();
  assert.match(controls.slot.button.markup,/data-index="1"/);
  assert.equal(controls.slot.button.attrs["data-tuning-recommendation"],"true");
  controls.document.activeElement=controls.slot.button;
  controls.clear();controls.sync();assert.equal(controls.slot.button,null);
  assert.equal(controls.document.activeElement,controls.title);
  assert.equal(controls.rendered.receipt,controls.report());
  for(const mutate of [
    t=>t.fingerprint.modelReceiptSha256="b".repeat(64),t=>t.fingerprint.runtimeSha256="b".repeat(64),
    t=>t.fingerprint.hardwareSha256="b".repeat(64),t=>t.fingerprint.environmentSha256="b".repeat(64),
    t=>t.modelTrainingContextTokens+=1,t=>t.maxContextTokens+=1,t=>t.baseline.settings[0].value=3,
    t=>t.parameters[0].values[0]=3
  ]){
    const changed=structuredClone(controls.report().target);mutate(changed);
    controls.current(changed);controls.accept(original);controls.sync();assert.equal(controls.slot.button,null);
    controls.current(structuredClone(controls.report().target));
    controls.accept(original);controls.sync();assert.ok(controls.slot.button);
    controls.clear();controls.sync();
  }
  controls.accept(original);controls.sync();assert.ok(controls.slot.button);
  const oldScope=controls.scope(),oldEpoch=controls.epoch();
  controls.changeScope("different");controls.sync();assert.equal(controls.slot.button,null);
  controls.changeScope(oldScope);controls.sync();
  controls.accept(original,oldScope,oldEpoch);controls.sync();assert.equal(controls.slot.button,null);
  controls.accept(original);controls.sync();assert.ok(controls.slot.button);
  controls.depart();controls.sync();assert.equal(controls.slot.button,null);
  controls.accept(original);controls.sync();assert.equal(controls.slot.button,null); // departed late result
  controls.accept(controls.mount());controls.sync();assert.ok(controls.slot.button);
  controls.apply({active:profile(1)});controls.sync();assert.equal(controls.slot.button,null);
  controls.apply(null);controls.sync();assert.ok(controls.slot.button);
  controls.latest(undefined);controls.clear();controls.sync();assert.equal(controls.slot.button,null);
  controls.latest("tuning-1");controls.blocked(true);controls.accept(controls.mount());controls.sync();assert.equal(controls.slot.button,null);
});


const inventoryReceipt=(model,active,canRevert=true)=>({
  targetId:model.id,fingerprint:structuredClone(model.fingerprint),active,canRevert
});
test("native active profile inventory rejects malformed settings and admits an earlier exact reviewed alternative",()=>{
  const current=structuredClone(target),good=inventoryReceipt(current,profile(2),false);
  assert.equal(validInventoryProfileReceipt(good,[current]),true); // canRevert:false can be a restored earlier active profile.
  assert.equal(validInventoryProfileReceipt(inventoryReceipt(current,profile(1)),[current]),true);
  const withGpu=structuredClone(current);
  withGpu.baseline.settings.push({parameter:"gpuLayers",value:0});
  const preserved=profile(1);preserved.settings.push({parameter:"gpuLayers",value:0});
  assert.equal(validInventoryProfileReceipt(inventoryReceipt(withGpu,preserved,false),[withGpu]),true);
  for(const value of [-1,0,1.5,"1",true,null,0x100000000,NaN]){
    const wrong=inventoryReceipt(current,profile(value));
    assert.equal(validInventoryProfileReceipt(wrong,[current]),false,String(value));
  }
  for(const mutate of [
    p=>p.active.settings[0].parameter="unknown",p=>delete p.active.settings[0].value,
    p=>p.active.settings[0].extra=1,p=>p.active.extra=true,p=>p.extra=true,
    p=>p.fingerprint.extra=digest,p=>p.active.settings.push({...p.active.settings[0]}),
    p=>p.active.settings.push({parameter:"gpuLayers",value:0}),p=>p.active.settings=[],
    p=>p.active=null,p=>p.active=profile(3),p=>p.active=profile(4),
    p=>p.canRevert="true",p=>p.targetId="wrong",p=>p.fingerprint.hardwareSha256="d".repeat(64)
  ]){
    const wrong=structuredClone(good);mutate(wrong);
    assert.equal(validInventoryProfileReceipt(wrong,[current]),false,mutate.toString());
  }
  const higher=structuredClone(current);higher.parameters[0].values.push(8);
  assert.equal(validInventoryProfileReceipt(inventoryReceipt(higher,profile(8)),[higher]),false);
  const multi=structuredClone(withGpu);
  multi.parameters.push({parameter:"gpuLayers",values:[0,12]});
  const changed=profile(1);changed.settings.push({parameter:"gpuLayers",value:12});
  assert.equal(validInventoryProfileReceipt(inventoryReceipt(multi,changed),[multi]),false);
  const changedAxis=profile(4);changedAxis.settings.push({parameter:"gpuLayers",value:12});
  assert.equal(validInventoryProfileReceipt(inventoryReceipt(multi,changedAxis),[multi]),false);
  const corruptOption=structuredClone(current);corruptOption.parameters[0].values.push(2);
  assert.equal(validInventoryProfileReceipt(good,[corruptOption]),false);
  assert.equal(validInventoryProfileReceipt(good,[current,current]),false);
  assert.equal(validInventoryProfileReceipt(good,[]),false);
});

test("actual native-profile confirmation and inventory helpers refuse stale scope reads and ambiguous Apply/Revert receipts",async()=>{
  const {readFile}=await import("node:fs/promises");
  const srcUrl=new URL("../../ui/inference-tuning.mjs",import.meta.url),src=await readFile(srcUrl,"utf8");
  const instrumented=src.replace(/^import (.+) from "(\.\/[^"]+)";$/gm,
    (_whole,clause,path)=>"import "+clause+" from "+JSON.stringify(new URL(path,srcUrl).href)+";");
  const {same,sameContext,sameProfile,action,id,usableTarget,evaluationTargetFrom,validInventoryProfileReceipt}=await import("data:text/javascript;base64,"+
    Buffer.from(instrumented+"\nexport {same,sameContext,sameProfile,action,id,usableTarget,evaluationTargetFrom};\n").toString("base64"));
  const checks=src.slice(src.indexOf("  const equalTarget="),src.indexOf("  const sameTarget="));
  const helpers=src.slice(src.indexOf("  function invalidateAdvisoryAuthority("),src.indexOf("  function sync(){"));
  const update=src.slice(src.indexOf("  function update(next={}) {"),src.indexOf("\n  return {",src.indexOf("  function update(next={}) {")));
  const confirm=src.slice(src.indexOf("  async function confirm(){"),src.indexOf("  async function cancel(){"));
  const loadSource=src.slice(src.indexOf("  async function load(origin=null){"),src.indexOf("  function setParameter(){"));
  assert.ok(confirm.includes("profileInventoryUnconfirmed=true")&&loadSource.includes("reading.advisoryEpoch!==advisoryEpoch"));
  const create=new Function("same","sameContext","sameProfile","action","id","usableTarget","evaluationTargetFrom","validInventoryProfileReceipt","initial","kind","responseMode",[
    'let report=initial,current=structuredClone(report.target),latestProfileRunId=report.id;',
    'let mount={hash:"#tuning"},context={targetLabel:"native",blocked:false},advisoryAuthority=null,advisoryEpoch=0,profileInventoryUnconfirmed=false;',
    'let evaluationOnly=null,inventory=[current],selected=current.id,unavailable=null,loaded=false,contextCorrection=false,errorMessage=null,review=null,pending=null,run=null;',
    'const target=()=>inventory.find(t=>t.id===selected),sameVisit=visit=>visit!==null&&mount===visit&&visit.hash==="#tuning";',
    'const profile=value=>({settings:[{parameter:"cpuThreads",value}]});',
    'const state=(active,canRevert)=>({targetId:current.id,fingerprint:current.fingerprint,active,canRevert});',
    'let profiles=kind==="revert"?[state(profile(2),true)]:[],nativeProfiles=structuredClone(profiles),nativeChanged=false,snapshotMode="valid",suppliedProfiles=null,held=null,holdNext=false,lastMessage="";',
    'const profileMatches=(entry,t)=>entry.targetId===t.id&&same(entry.fingerprint,t.fingerprint),appliedProfile=t=>profiles.find(entry=>profileMatches(entry,t));',
    'const body={},document={body,activeElement:body,hasFocus:()=>true};',
    'const title={focus(){document.activeElement=this;}},get=()=>title,revealFocus=()=>{};',
    'const slot={button:null,querySelector(){return this.button;},get firstElementChild(){return this.button;},',
    'set innerHTML(markup){const parent=this;this.button={markup,setAttribute(){},remove(){parent.button=null;}};}};',
    'mount.renderedReport={receipt:report,advice:{state:"observedFaster",caseIndex:1},adviceSlot:slot};',
    'const history={update(){}},sync=()=>syncAdvisoryAction(mount,mount.renderedReport),busy=()=>pending!==null||run!==null;',
    'const dismiss=()=>{review=null;},ownsReviewFocus=()=>false,error=value=>errorMessage=value;',
    'const presentProfile=(_t,message)=>{lastMessage=message;return true;},showReview=()=>sync(),changed=()=>{},announce=()=>{},syncProfile=()=>{},showReport=()=>sync();',
    'const text=cause=>String(cause),status=()=>{},setParameter=()=>{},updateForm=()=>{},reconcileWorkload=()=>{};',
    'const invoke=async(name,args)=>{',
    ' if(name==="inference_tuning_profile_apply"){if(!args.confirmed)throw Error("confirmation missing");nativeChanged=true;',
    '   const actual=kind==="apply"?state(profile(1),true):state(null,false);nativeProfiles=actual.active?[actual]:[];',
    '   if(responseMode==="lost")throw Error("lost native receipt");return {...actual,targetId:"wrong"};}',
    ' if(name==="inference_tuning_inventory"){const receipt={targets:[current],unavailable:null,latestProfileRunId:report.id,',
    '   ...(snapshotMode==="missing"?{}:{profiles:snapshotMode==="wrongTarget"?[state(profile(2),true)].map(p=>({...p,targetId:"native-"+"f".repeat(64)})):snapshotMode==="custom"?structuredClone(suppliedProfiles):structuredClone(nativeProfiles)})};',
    '   if(holdNext){holdNext=false;return new Promise(resolve=>{held=()=>resolve(receipt);});}return receipt;}',
    ' throw Error("unexpected "+name);};',
    checks,helpers,update,confirm,loadSource,
    'return {mount:()=>mount,scope:()=>context.targetLabel,epoch:()=>advisoryEpoch,report:()=>report,rendered:mount.renderedReport,',
    'accept:()=>acceptAdvisoryAuthority(mount,context.targetLabel,advisoryEpoch),update,sync,load,slot,',
    'hold:()=>{holdNext=true;},release:()=>{const resolve=held;held=null;resolve();},isHeld:()=>held!==null,',
    'eligible:()=>canReviewAdvisory(mount,mount.renderedReport),unknown:()=>profileInventoryUnconfirmed,',
    'latest:()=>latestProfileRunId,profiles:()=>profiles,nativeChanged:()=>nativeChanged,message:()=>lastMessage,',
    'snapshot:(mode,receipts=null)=>{snapshotMode=mode;suppliedProfiles=receipts;},beginReview(){review={kind,plan:{id:"tuning-2",target:current,after:kind==="apply"?report.cases[1].profile:null},',
    'adviceAtActivation:kind==="apply"?advisoryAuthority:null};},confirm};'
  ].join("\n"));
  const make=(kind,mode)=>create(same,sameContext,sameProfile,action,id,usableTarget,evaluationTargetFrom,validInventoryProfileReceipt,fixture(),kind,mode);
  const read=make("apply","lost");read.accept();read.sync();assert.ok(read.slot.button);
  const oldEvidence=read.report();read.hold();const pending=read.load();
  assert.equal(read.isHeld(),true);assert.equal(read.slot.button,null);
  const scope=read.scope();read.update({targetLabel:"other",blocked:false});read.update({targetLabel:scope,blocked:false});
  read.release();await pending;
  assert.equal(read.latest(),undefined);assert.equal(read.eligible(),false);assert.equal(read.slot.button,null);
  assert.equal(read.report(),oldEvidence);
  await read.load();assert.equal(read.eligible(),true);
  for(const kind of ["apply","revert"])for(const mode of ["lost","malformed"]){
    const state=make(kind,mode);state.accept();state.sync();assert.ok(state.slot.button);
    const evidence=state.report();
    state.beginReview();await state.confirm();
    assert.equal(state.nativeChanged(),true);assert.equal(state.unknown(),true);
    assert.equal(state.latest(),undefined);assert.deepEqual(state.profiles(),[]);
    assert.match(state.message(),/Could not confirm the profile change. It may already have changed/);
    assert.equal(state.eligible(),false);assert.equal(state.slot.button,null);
    assert.equal(state.rendered.receipt,evidence);
    state.snapshot("missing");await state.load();
    assert.equal(state.unknown(),true);assert.equal(state.latest(),undefined);assert.equal(state.slot.button,null);
    state.snapshot("wrongTarget");await state.load();
    assert.equal(state.unknown(),true);assert.equal(state.latest(),undefined);assert.equal(state.slot.button,null);
    // Matching target/fingerprint alone cannot make a malformed active
    // native receipt resolve the uncertain mutation. Replay the original -1
    // case and nearby invalid wire/eligibility controls through actual load.
    for(const active of [profile(-1),profile(0),profile(1.5),profile("1"),profile(true),profile(0x100000000),
        {settings:[{parameter:"unknown",value:1}]},{settings:[...profile(1).settings,...profile(1).settings]},
        {settings:[{parameter:"cpuThreads",value:1,extra:1}]},profile(3),profile(4),{settings:[]}]){
      state.snapshot("custom",[inventoryReceipt(evidence.target,active)]);
      await state.load();assert.equal(state.unknown(),true,JSON.stringify(active));
      assert.equal(state.latest(),undefined);assert.deepEqual(state.profiles(),[]);
      assert.equal(state.eligible(),false);assert.equal(state.slot.button,null);
      assert.equal(state.rendered.receipt,evidence);
    }
    state.snapshot("valid");await state.load();
    assert.equal(state.unknown(),false);
    // Native has already applied the recommended setting, or genuinely
    // reverted to the unmodified template: only the latter needs a review.
    assert.equal(state.eligible(),kind==="revert");
    assert.equal(Boolean(state.slot.button),kind==="revert");
  }
  // A fresh inventory may legitimately contain a previously applied/reverted
  // alternative other than the latest recommendation on this exact Target.
  const prior=make("revert","lost");prior.accept();prior.sync();prior.beginReview();await prior.confirm();
  assert.equal(prior.unknown(),true);
  prior.snapshot("custom",[inventoryReceipt(prior.report().target,profile(2),false)]);
  await prior.load();assert.equal(prior.unknown(),false);
  assert.equal(prior.profiles()[0].active.settings[0].value,2);
  assert.equal(prior.profiles()[0].canRevert,false);assert.equal(prior.eligible(),true);
});
