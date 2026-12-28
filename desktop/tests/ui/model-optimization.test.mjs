import assert from "node:assert/strict";
import test from "node:test";
import {readFileSync} from "node:fs";
import {createOptimizationHandoff,decodeOptimizationHint,verifiedOptimizationHint,supportsOptimizationHandoff,matchesOptimizationModel} from "../../ui/model-context-handoff.mjs";
import {resolveOptimizationTarget,cpuOptimizationAlternatives,exactOptimizationCases} from "../../ui/inference-tuning.mjs";

const digest="c".repeat(64),pin="2a72d51c7a251d8d5c9c4f8085da0874f5981096932b8ad09aae95ac0fec31a7";
const item={handle:"gguf-"+digest,repo:"fixture/Owned",revision:"a".repeat(40),
  variant:{id:"variant-"+digest,format:"gguf",pinned:true,bytes:128}};
const hint=verifiedOptimizationHint(item);
const context={scope:"linux",targetLabel:"Native fixture",enabled:true,installSupported:true,blocked:false};
const target={id:"native-"+"a".repeat(64),model:item.repo,backend:"llamaCpp",runtime:"Pinned fixture runtime",device:"Fixture CPU",
  fingerprint:{modelReceiptSha256:digest,runtimeSha256:pin,hardwareSha256:"b".repeat(64),environmentSha256:"d".repeat(64)},
  maxContextTokens:4096,observedSlotContextTokens:2048,modelTrainingContextTokens:8192,modelFileBytes:128,
  baseline:{settings:[{parameter:"cpuThreads",value:8},{parameter:"gpuLayers",value:0}]},
  parameters:[{parameter:"cpuThreads",values:[1,4,8]}]};
const copy=structuredClone;
const other={...target,id:"native-"+"f".repeat(64),fingerprint:{...target.fingerprint,modelReceiptSha256:"e".repeat(64)}};
const workload={pattern:"code",promptTokens:64,generateTokens:32,repeats:3};
const profile=n=>({settings:[{parameter:"cpuThreads",value:n},{parameter:"gpuLayers",value:0}]});
const plan={id:"reviewed-fixture",target,workload,cases:[
  {kind:"baseline",profile:profile(8)},{kind:"candidate",profile:profile(1)},
  {kind:"candidate",profile:profile(4)},{kind:"baselineRepeat",profile:profile(8)}],
  memory:{modelFileBytes:128,hostAvailableBytes:256,cgroupHeadroomBytes:null,cgroupState:"noVisibleLimit",requiresAcknowledgement:false}};
const snapshot=targets=>({targets,profiles:[],unavailable:targets.length?null:"readyBaselineRequired",latestProfileRunId:null});

test("optimization handoff is exact, one-use, and retirement cannot select another model",()=>{
  assert.deepEqual(hint,{handle:item.handle,repo:item.repo,revision:item.revision,variantId:item.variant.id,modelFileBytes:128});
  assert.deepEqual(decodeOptimizationHint(hint),hint);
  for(const bad of [null,[],{...hint,extra:1},{...hint,handle:hint.handle+"\n"},{...hint,revision:hint.revision+"\n"},
    {...hint,repo:"fixture/Owned\n"},{...hint,variantId:"variant-"+"b".repeat(64)},{...hint,modelFileBytes:0},
    {...hint,modelFileBytes:"128"},{...hint,modelFileBytes:Infinity},{...hint,modelFileBytes:2**53}])
    assert.equal(decodeOptimizationHint(bad),null);
  assert.equal(verifiedOptimizationHint({...item,variant:{...item.variant,pinned:false}}),null);
  assert.equal(verifiedOptimizationHint({...item,variant:{...item.variant,format:"safetensors"}}),null);
  const handoff=createOptimizationHandoff();
  assert.equal(handoff.offer(hint,context),true);
  handoff.reconcile("tuning",context);
  assert.deepEqual(handoff.take("tuning",context),{hint,retired:false});
  assert.equal(handoff.take("tuning",context),null);
  for(const change of [{blocked:true},{scope:"wsl2"},{targetLabel:"Other"},{restartRequired:true},{cleanupPending:true},
    {enabled:false},{installSupported:false}]){
    if(!Object.hasOwn(change,"targetLabel"))assert.equal(handoff.offer(hint,{...context,...change}),false);
    assert.equal(handoff.offer(hint,context),true);
    handoff.reconcile("tuning",{...context,...change});
    handoff.reconcile("tuning",context);
    assert.deepEqual(handoff.take("tuning",context),{hint,retired:true},"A→B→A cannot revive the requested setup");
    assert.equal(handoff.take("tuning",context),null);
  }
  for(const route of ["services","marketplace","models","preferences"]){
    handoff.offer(hint,context);handoff.reconcile(route,context);
    assert.equal(handoff.take("tuning",context),null,"Route detour discards the intent");
  }
});

test("native model identity and supported CPU alternatives are exact and unambiguous",()=>{
  assert.equal(resolveOptimizationTarget(hint,[other,target]),target);
  assert.deepEqual(cpuOptimizationAlternatives(target),[1,4]);
  // New stopped-service generation is obtained from fresh inventory, not
  // derived from the manifest or remembered prior target ID.
  const next={...target,id:"native-"+"9".repeat(64)};
  assert.equal(resolveOptimizationTarget(hint,[other,next]),next);
  for(const rows of [[],[other],[{...target,parameters:[null]}],[target,target],[target,next],[target,{...next,modelFileBytes:129}],
    [{...target,id:"native-"+digest+"\n"}],[{...target,id:item.handle}],
    [{...target,fingerprint:{...target.fingerprint,runtimeSha256:"a".repeat(64)}}],
    [{...target,modelFileBytes:129}],[{...target,backend:"vllm"}],
    [{...target,fingerprint:{...target.fingerprint,hardwareSha256:"b".repeat(64)+"\n"}}]])
    assert.equal(resolveOptimizationTarget(hint,rows),null);
  const baselineOnly={...target,parameters:[]};
  assert.equal(resolveOptimizationTarget(hint,[baselineOnly]),baselineOnly);
  assert.equal(cpuOptimizationAlternatives(baselineOnly),null);
  for(const mutate of [
    t=>t.parameters[0].values=[1,1,8],t=>t.parameters[0].values=[1,4,16],t=>t.parameters[0].values=[1,8,16],
    t=>t.parameters[0].values=[0,8],t=>t.parameters[0].values=[1,"8"],t=>t.parameters[0].values=[1,2,3,4,8],
    t=>t.parameters=[null],t=>t.parameters.push(copy(t.parameters[0])),t=>t.parameters[0].parameter="gpuLayers",
    t=>t.parameters[0].unknown=true,t=>t.baseline.settings.push(copy(t.baseline.settings[0])),
    t=>t.baseline.settings[0].value=-1,t=>t.baseline.settings[0].value=1,t=>t.baseline.settings[1].value=-1,
    t=>t.baseline.settings[1].parameter="batchTokens"
  ]){
    const bad=copy(target);mutate(bad);
    assert.equal(cpuOptimizationAlternatives(bad),null);
    assert.equal(resolveOptimizationTarget(hint,[bad]),null);
  }
  assert.equal(exactOptimizationCases(plan,target,[1,4]),true);
  for(const mutate of [
    p=>p.cases.pop(),p=>p.cases[1].kind="baseline",p=>p.cases[1].profile.settings[0].value=4,
    p=>p.cases[1].profile.settings[1].value=12,p=>p.cases[2].profile.settings.reverse(),
    p=>p.cases[3].profile.settings[0].value=4,p=>p.cases[2].profile.settings.push({parameter:"batchTokens",value:2})
  ]){
    const bad=copy(plan);mutate(bad);
    // Native profiles have distinct keys; ordering does not change settings.
    if(bad.cases.length===4&&bad.cases[2].profile.settings[0].parameter==="gpuLayers"){
      assert.equal(exactOptimizationCases(bad,target,[1,4]),true);continue;
    }
    assert.equal(exactOptimizationCases(bad,target,[1,4]),false);
  }
  assert.equal(exactOptimizationCases(plan,target,[4,1]),false);
});

const source=name=>readFileSync(new URL("../../ui/"+name,import.meta.url),"utf8");
const slice=(text,start,end)=>{const a=text.indexOf(start),b=text.indexOf(end,a);assert.ok(a>=0&&b>a);return text.slice(a,b);};
test("actual Library action accepts only its visible exact current verified row",()=>{
  const body=slice(source("model-catalog.mjs"),"  function localOptimize(","  function planContext(");
  const make=new Function("item","verifiedOptimizationHint",[
    'let present=true,owns=true,verification=true,available=true,blocked=false,refreshing=false,contained=true,allowed=true;',
    'const sent=[],visibleOwnedModel=handle=>present&&owns&&handle===item.handle?item:null;',
    'const modelProof=()=>verification?{status:"verified"}:null,refreshingInstalled=()=>refreshing,transferBusy=()=>blocked;',
    'const mounted={node:{contains:()=>contained}},optimizeModel=value=>sent.push(value),announce=()=>{};',
    'let optimizationAvailable=true,row=item.handle;',
    'const button={hidden:false,disabled:false,getAttribute:()=>allowed?"false":"true",closest:()=>({dataset:{modelOwned:row}})};',
    body,
    'return {sent,call:()=>localOptimize(item.handle,button),deny(key){',
    'if(key==="apart")owns=false;if(key==="notVerified")verification=false;if(key==="unsupported")optimizationAvailable=false;',
    'if(key==="busy")blocked=true;if(key==="refresh")refreshing=true;if(key==="retired")contained=false;',
    'if(key==="ariaDisabled")allowed=false;if(key==="wrongRow")row="other";if(key==="hidden")button.hidden=true;',
    'if(key==="disabled")button.disabled=true;if(key==="missing")present=false;}};'
  ].join("\n"));
  const good=make(item,verifiedOptimizationHint);good.call();assert.deepEqual(good.sent,[hint]);
  for(const key of ["apart","notVerified","unsupported","busy","refresh","retired","ariaDisabled","wrongRow","hidden","disabled","missing"]){
    const denied=make(item,verifiedOptimizationHint);denied.deny(key);denied.call();assert.deepEqual(denied.sent,[],key);
  }
});

test("actual tuning inventory and preview controller retain exact intent, no fallback or stale review",async()=>{
  const url=new URL("../../ui/inference-tuning.mjs",import.meta.url),text=source("inference-tuning.mjs");
  const instrumented=text.replace(/^import (.+) from "(\.\/[^"]+)";$/gm,
    (_all,clause,path)=>"import "+clause+" from "+JSON.stringify(new URL(path,url).href)+";");
  const helpers=await import("data:text/javascript;base64,"+Buffer.from(instrumented+
    "\nexport {same,sameContext,sameProfile,id,usableTarget,evaluationTargetFrom,memoryFacts,workloadMatches,limit,standardWorkload,workloadBudget,inRange,text};\n").toString("base64"));
  const make=new Function("helpers","hint","context","target","plan","snapshot","other","workload","supportsOptimizationHandoff",[
    'const {same,sameContext,sameProfile,id,usableTarget,evaluationTargetFrom,memoryFacts,workloadMatches,limit,standardWorkload,workloadBudget,inRange,text,',
    'resolveOptimizationTarget,cpuOptimizationAlternatives,exactOptimizationCases,validInventoryProfileReceipt}=helpers;',
    'let mount={hash:"#tuning",optimization:{hint,targetLabel:context.targetLabel,retired:false}},inventory=[],selected="",profiles=[],',
    'evaluationOnly=null,unavailable=null,loaded=false,latestProfileRunId,profileInventoryUnconfirmed=false,review=null,run=null,pending=null,advisoryEpoch=0,advisoryAuthority=null,',
    'contextCorrection=false,errorMessage="",draft={...workload},mode="baseline",param="",values=new Set(),held=null,hold=false,reply=snapshot([target]),previewReply=plan;',
    'const document={activeElement:null,body:{},hasFocus:()=>true},currentTarget=()=>inventory.find(t=>t.id===selected),',
    'targetFn=currentTarget,busy=()=>pending!==null||run!==null,sameVisit=v=>v!==null&&mount===v;',
    // Inject exact target comparison code, but rename target parameter in the
    // fixture scope so the extracted controller sees the real target() helper.
    'const calls=[],invoke=(command,args)=>{calls.push([command,args]);const r=command==="inference_tuning_inventory"?reply:previewReply;',
    'if(hold){hold=false;return new Promise(resolve=>{held=()=>resolve(r);});}return Promise.resolve(r);};',
    'const invalidateAdvisoryAuthority=()=>{advisoryEpoch++;advisoryAuthority=null;},acceptAdvisoryAuthority=()=>{},sync=()=>{},status=()=>{},',
    'error=(message)=>{errorMessage=message},updateForm=()=>{},showReport=()=>{},history={update(){}},reconcileWorkload=()=>{},',
    'presentProfile=()=>{},appliedProfile=()=>null,showReview=()=>{},dismiss=()=>{review=null;},revealFocus=()=>{},',
    'get=key=>({valueAsNumber:workload[key],reportValidity:()=>true,textContent:"",querySelector:()=>null}),',
    'contextCorrectionMessage=()=>"",canReviewAdvisory=()=>false;',
    'const trigger={dataset:{tuningAction:"optimize-review"},setAttribute(){},removeAttribute(){},isConnected:true};document.activeElement=trigger;',
    slice(text,"  const equalTarget=","  const sameTarget="),
    'const sameTarget=expected=>matchesReportTarget(targetFn(),expected);',
    slice(text,"  async function load(origin=null){","  function setParameter(){").replace(/\btarget\(\)/g,"targetFn()"),
    slice(text,"  function setParameter(){","  async function confirm(){").replace(/\btarget\(\)/g,"targetFn()"),
    slice(text,"  function clearOptimizationInventory(){","\n  return {").replace(/\btarget\(\)/g,"targetFn()"),
    'return {load,preview:()=>preview("run",trigger),update,hold:()=>{hold=true;},release:()=>{const r=held;held=null;r()},calls,',
    'reply:value=>{reply=value},plan:value=>{previewReply=value},depart:()=>{mount=null;},manual:()=>{mode="sweep";param="cpuThreads";values=new Set([4]);},',
    'state:()=>({selected,review,mode,values:[...values],draft,latestProfileRunId,evaluationOnly,retired:mount?.optimization.retired,errorMessage})};'
  ].join("\n"));
  const create=()=>make(helpers,hint,{...context},target,plan,snapshot,other,workload,supportsOptimizationHandoff);
  const good=create();await good.load();assert.equal(good.state().selected,target.id);
  assert.deepEqual(good.calls.map(([name])=>name),["inference_tuning_inventory"]);
  good.manual();await good.preview();
  assert.deepEqual(good.calls.at(-1),["inference_tuning_preview",{request:{targetId:target.id,workload,
    search:{kind:"sweep",parameter:"cpuThreads",alternatives:[1,4]}}}]);
  assert.equal(good.state().review.plan.id,plan.id);assert.equal(good.state().mode,"sweep");
  assert.deepEqual(good.state().values,[4]);assert.deepEqual(good.state().draft,workload);
  for(const rows of [[other],[],[target,target],[target,{...target,id:"native-"+"e".repeat(64)}]]){
    const bad=create();bad.reply(snapshot(rows));await bad.load();assert.equal(bad.state().selected,"");
    await bad.preview();assert.equal(bad.state().review,null);assert.equal(bad.calls.length,1);
  }
  const evaluation=create();evaluation.reply({...snapshot([target]),evaluationOnlyTarget:target});
  await evaluation.load();assert.equal(evaluation.state().selected,"");assert.equal(evaluation.state().evaluationOnly,null);
  const malformed=create();await malformed.load();const wrong=copy(plan);wrong.cases[1].profile.settings[1].value=12;
  malformed.plan(wrong);await malformed.preview();assert.equal(malformed.state().review,null);
  const switched=create();switched.hold();const loading=switched.load();
  switched.update({...context,targetLabel:"Other"});switched.update(context);switched.release();await loading;
  assert.equal(switched.state().retired,true);assert.equal(switched.state().selected,"");await switched.preview();
  assert.equal(switched.calls.length,1);
  const busy=create();await busy.load();busy.hold();const previewing=busy.preview();
  busy.update({...context,blocked:true});busy.update(context);busy.release();await previewing;
  assert.equal(busy.state().review,null);assert.equal(busy.state().selected,"");
  const departed=create();departed.hold();const departure=departed.load();departed.depart();
  departed.release();await departure;assert.equal(departed.state().selected,"");
  const newGeneration=create();await newGeneration.load();newGeneration.reply(snapshot([{...target,id:"native-"+"9".repeat(64)}]));
  await newGeneration.load();assert.equal(newGeneration.state().selected,"native-"+"9".repeat(64));
});


test("actual session-route capability remounts preserve a retired exact choice but real departure discards it",()=>{
  const text=source("inference-session-routes.mjs");
  const leave=slice(text,"  function leave() {","  function unavailableTuning()");
  const show=slice(text,"  function show(route,settings,takeChoice) {","  async function observePrevious(");
  const make=new Function("hint","context",[
    'let active="tuning",current=null,stamp=0,tuningChoice={hint,retired:false},entered=[],choice=tuningChoice;',
    'const tuning={optimizationChoice:()=>choice,update(){},unmount(){}};current=tuning;',
    'const services=null,playground=null,titles={tuning:"Tune",services:"Services"},serviceContext=()=>context,tuningContext=()=>context;',
    'const document={createElement:()=>({append(){},dataset:{},setAttribute(){}})},view={replaceChildren(){}};',
    'const unavailableTuning=()=>{},enter=(route,token,takeChoice)=>{tuningChoice=takeChoice?.()??tuningChoice;entered.push([route,tuningChoice]);};',
    leave,show,
    'return {show,leave,entered,optOut:()=>{choice=null;},receipt:()=>tuningChoice};'
  ].join("\n"));
  for(const optOut of [false,true]){
    const fixture=make(hint,{...context});
    if(optOut)fixture.optOut();
    fixture.show("tuning",{...context,enabled:false});
    fixture.show("tuning",context);
    assert.deepEqual(fixture.entered.at(-1),["tuning",optOut?null:{hint,retired:true}]);
    fixture.show("services",context);
    fixture.show("tuning",context);
    assert.deepEqual(fixture.entered.at(-1),["tuning",null]);
  }
});

test("actual confirmation guard retires a stale optimization review before any native call",async()=>{
  const text=source("inference-tuning.mjs");
  const confirm=slice(text,"  async function confirm(){","  async function cancel(){");
  const make=new Function("hint","context","target","plan","resolveOptimizationTarget",[
    'const optimization={hint,retired:false},mount={optimization},inventory=[target];let advisoryEpoch=8;',
    'let review={plan,kind:"run",memory:plan.memory,memoryAcknowledged:false,optimizationAtActivation:optimization,optimizationEpoch:8};',
    'const calls=[],busy=()=>false,sameVisit=()=>true,dismiss=()=>{review=null;},error=()=>{},targetFn=()=>target;',
    'const invoke=(...args)=>{calls.push(args);throw Error("Stale review reached native");};',
    confirm.replace(/\btarget\(\)/g,"targetFn()"),
    'return {confirm,calls,expire(key){if(key==="epoch")advisoryEpoch++;if(key==="retired")optimization.retired=true;',
    'if(key==="route")mount.optimization={hint,retired:false};if(key==="identity")inventory[0]={...target,modelFileBytes:129};},',
    'pending:()=>review};'
  ].join("\n"));
  for(const key of ["epoch","retired","route","identity"]){
    const stale=make(hint,context,target,plan,resolveOptimizationTarget);stale.expire(key);await stale.confirm();
    assert.equal(stale.pending(),null,key);assert.deepEqual(stale.calls,[],key);
  }
});

test("actual Library-to-Tuning route controller keeps its destination through an intervening old-route render",()=>{
  const text=source("model-routes.mjs"),make=new Function("createOptimizationHandoff","supportsOptimizationHandoff","hint","initialContext",[
    'const optimization=createOptimizationHandoff(),location={hash:"#models"},view={};',
    'let active="models",mounted="models",platform="linux",sandbox="native",context=initialContext,note=null,choice=null,next=initialContext,arrival=null;',
    'const models=route=>route==="models"||route==="marketplace",navigate=route=>{location.hash="#"+route;},launchContext=()=>next,announce=()=>{};',
    'const catalog={setLaunchAvailability(){},setStarterAvailable(){},setOptimizationAvailable(){},setLocalComparisonAvailable(){},setHistoryAvailable(){},mount(){},unmount(){},cancelVerification(){}};',
    'const runtime={show(route,settings,take){arrival=take;},leave(){arrival=null;},leaveForSetup(){}};',
    'const describeModels=()=>{};',
    slice(text,"  const ownsLibrary=","  function loadModel("),
    slice(text,"  function mount(route) {","  async function observePreviousInference("),
    'return {choose:()=>chooseOptimization(hint),render(route,settings=initialContext){next=settings;show(route,"linux","native",settings);},',
    'navigate:route=>navigate(route),take:()=>arrival?.(),leave,hash:()=>location.hash};'
  ].join("\n"));
  const create=()=>make(createOptimizationHandoff,supportsOptimizationHandoff,hint,{...context});
  const oldRender=create();oldRender.choose();assert.equal(oldRender.hash(),"#tuning");
  // navigate changes the hash before the app's hashchange changes state.view.
  oldRender.render("models");oldRender.render("tuning");
  assert.deepEqual(oldRender.take(),{hint,retired:false},"Earlier Library render must not turn the choice into a generic default");
  assert.equal(oldRender.take(),null);
  const blocked=create();blocked.choose();blocked.render("models",{...context,blocked:true});
  blocked.render("models",context);blocked.render("tuning",context);
  assert.deepEqual(blocked.take(),{hint,retired:true},"A→blocked→A during the old render remains unavailable");
  const scope=create();scope.choose();scope.render("models",{...context,targetLabel:"Other"});
  scope.render("models",context);scope.render("tuning",context);
  assert.deepEqual(scope.take(),{hint,retired:true});
  const departed=create();departed.choose();departed.navigate("services");departed.render("services");
  departed.navigate("tuning");departed.render("tuning");assert.equal(departed.take(),null);
  const staleState=create();staleState.choose();staleState.navigate("marketplace");
  // Real departure is already visible in the hash even before state.view changes.
  staleState.render("models");staleState.navigate("tuning");staleState.render("tuning");
  assert.equal(staleState.take(),null,"A real hash detour cannot be revived");
  const departedNonModel=create();departedNonModel.choose();departedNonModel.navigate("preferences");
  departedNonModel.leave("preferences");departedNonModel.navigate("tuning");departedNonModel.render("tuning");
  assert.equal(departedNonModel.take(),null);
});

test("service recovery only accepts the precise metadata identity, including bytes",()=>{
  const model={id:hint.handle,label:hint.repo,revision:hint.revision,variantId:hint.variantId,modelFileBytes:hint.modelFileBytes};
  assert.equal(matchesOptimizationModel(hint,model),true);
  for(const bad of [null,{}, {...model,id:other.id},{...model,label:"same-looking/model"},
    {...model,revision:"b".repeat(40)},{...model,variantId:"variant-"+"f".repeat(64)},
    {...model,modelFileBytes:null},{...model,modelFileBytes:129}])
    assert.equal(matchesOptimizationModel(hint,bad),false);
});

test("actual bidirectional route callbacks preserve only the current exact choice across the next render",()=>{
  const text=source("model-routes.mjs"),make=new Function("createOptimizationHandoff","decodeOptimizationHint","supportsOptimizationHandoff","hint","initialContext",[
    'const optimization=createOptimizationHandoff(),location={hash:"#tuning"},view={};',
    'let active="tuning",mounted="tuning",platform="linux",sandbox="native",context=initialContext,note=null,choice=null,next=initialContext,arrival=null;',
    'const models=route=>route==="models"||route==="marketplace",navigate=route=>{location.hash="#"+route;},launchContext=()=>next,announce=()=>{};',
    'const catalog={setLaunchAvailability(){},setStarterAvailable(){},setOptimizationAvailable(){},setLocalComparisonAvailable(){},setHistoryAvailable(){},mount(){},unmount(){},cancelVerification(){}};',
    'const runtime={show(route,settings,take){arrival=take;},leave(){arrival=null;},leaveForSetup(){}};',
    'const describeModels=()=>{};',
    slice(text,"  const ownsLibrary=","  function loadModel("),
    slice(text,"  function mount(route) {","  async function observePreviousInference("),
    'return {recover:()=>reviewOptimizationSetup(hint),resume:()=>chooseOptimization(hint,"services"),render(route,settings=initialContext){next=settings;show(route,"linux","native",settings);},',
    'navigate:route=>navigate(route),take:()=>arrival?.(),leave,hash:()=>location.hash};'
  ].join("\n"));
  const create=()=>make(createOptimizationHandoff,decodeOptimizationHint,supportsOptimizationHandoff,hint,{...context});
  const good=create();good.recover();assert.equal(good.hash(),"#services");
  good.render("tuning");good.render("services");assert.deepEqual(good.take(),{optimizationHint:hint,retired:false});
  assert.equal(good.take(),null);
  good.resume();good.render("services");good.render("tuning");
  assert.deepEqual(good.take(),{hint,retired:false});assert.equal(good.take(),null);
  for(const change of [{blocked:true},{enabled:false},{installSupported:false},{targetLabel:"Different"},{restartRequired:true},{cleanupPending:true}]){
    const stale=create();stale.recover();stale.render("tuning",{...context,...change});stale.render("tuning",context);
    stale.render("services");assert.deepEqual(stale.take(),{optimizationHint:hint,retired:true});
  }
  const away=create();away.recover();away.navigate("marketplace");away.render("marketplace");
  away.navigate("services");away.render("services");assert.equal(away.take(),null);
  const blocked=create();blocked.render("tuning",{...context,blocked:true});blocked.recover();assert.equal(blocked.hash(),"#tuning");
});

test("actual tuning recovery action requires a current unavailable baseline, not retired or malformed evidence",()=>{
  const text=source("inference-tuning.mjs"),make=new Function("supportsOptimizationHandoff","hint","context",
    'const mount={optimization:{hint,retired:false}},reviewOptimizationSetup=()=>{}; let current=true,loaded=true,eligible=null,unavailable="readyBaselineRequired";'+
    'const sameVisit=()=>current,target=()=>eligible;'+slice(text,"  function canReviewOptimizationSetup(){","  function updateForm(")+
    'return {check:canReviewOptimizationSetup,retire:()=>mount.optimization.retired=true,leave:()=>current=false,'+
    'pending:()=>loaded=false,target:()=>eligible={},block:()=>context.blocked=true,unavailable:value=>unavailable=value};');
  for(const reason of [null,"readyBaselineRequired","explicitContextRequired","noVerifiedTarget","effectiveContextUnverified","effectiveContextChanged"]){
    const fixture=make(supportsOptimizationHandoff,hint,{...context});fixture.unavailable(reason);assert.equal(fixture.check(),true);
  }
  for(const reason of ["activeService","invalidEvidence","identityChanged","unsupportedBackend",undefined]){
    const fixture=make(supportsOptimizationHandoff,hint,{...context});fixture.unavailable(reason);assert.equal(fixture.check(),false);
  }
  for(const reason of ["retire","leave","pending","target","block"]){
    const fixture=make(supportsOptimizationHandoff,hint,{...context});fixture[reason]();assert.equal(fixture.check(),false);
  }
});

test("actual stopped-model return waits for this exact launch Ready and explicit Stop then a native terminal",()=>{
  const text=source("inference-services.mjs"),make=new Function("hint","matchesOptimizationModel",[
    'const context={scope:"linux",enabled:true,blocked:false},reviewStoppedOptimization=()=>{}; let owned=true,statusKnown=true,statusError="",statusRead=null,watchPending=null,launchIssue=null,stopFailure=null,review=null;',
    'let inventoryPending=null,modelsPending=null,lookupPending=null,modelIntent=null,runtimeCheck=null,presetLoad=null,nativeSupported=true,restart=false,cleanup=false,locked=false;',
    'const modelRecord={id:hint.handle,label:hint.repo,revision:hint.revision,variantId:hint.variantId,modelFileBytes:hint.modelFileBytes};',
    'const ownsServiceView=()=>owned,needsRestart=()=>restart,awaitsCleanup=()=>cleanup,model=()=>modelRecord,backend=()=>({backend:"rustyLlama"}),blocksHostActions=()=>locked;',
    'const confirmsLaunch=(snapshot,attempt)=>snapshot.id===attempt.id&&snapshot.modelId===hint.handle&&snapshot.purpose==="interactive"&&snapshot.backend==="rustyLlama";',
    'let snapshot={phase:"stopped",id:"prior",modelId:hint.handle,purpose:"interactive",backend:"rustyLlama"};',
    'let optimizationReturn={hint,attempt:null,readyId:null,requestedStop:null};',
    slice(text,"  function optimizationReturnHint(){","  function paintOptimizationReturn()"),
    'return {check:optimizationReturnHint,start(){optimizationReturn.attempt={id:"new"}},phase(phase,id="new",extra={}){snapshot={...snapshot,id,phase,...extra};},',
    'stop(){if(optimizationReturn.readyId===snapshot.id)optimizationReturn.requestedStop=snapshot.id;},lock:()=>locked=true,scope:()=>context.scope="wsl2",unknown:()=>statusError="error",changed:()=>modelRecord.modelFileBytes++};'
  ].join("\n"));
  const create=()=>make(hint,matchesOptimizationModel);
  const valid=create();assert.equal(valid.check(),null);valid.start();valid.phase("ready");assert.equal(valid.check(),null);
  valid.stop();assert.equal(valid.check(),null);valid.phase("stopping");assert.equal(valid.check(),null);
  valid.phase("stopped");assert.deepEqual(valid.check(),hint);
  for(const state of ["starting","failed","stopping","ready"]){valid.phase(state);assert.equal(valid.check(),null);}
  const unobserved=create();unobserved.start();unobserved.phase("stopped");assert.equal(unobserved.check(),null);
  const notStopped=create();notStopped.start();notStopped.phase("ready");notStopped.check();notStopped.phase("stopped");assert.equal(notStopped.check(),null);
  for(const invalid of ["lock","scope","unknown","changed"]){
    const fixture=create();fixture.start();fixture.phase("ready");fixture.check();fixture.stop();fixture.phase("stopped");fixture[invalid]();assert.equal(fixture.check(),null);
  }
  const otherWorker=create();otherWorker.start();otherWorker.phase("ready");otherWorker.check();otherWorker.stop();otherWorker.phase("stopped","other");assert.equal(otherWorker.check(),null);
});
