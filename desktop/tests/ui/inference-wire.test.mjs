import assert from "node:assert/strict";
import test from "node:test";
import {createInferenceServices,decodeLaunchReview,decodeServiceInventory,decodeServiceSnapshot} from "../../ui/inference-services.mjs";
import {utf8Length} from "../../ui/inference-playground.mjs";

const model="gguf-"+"a".repeat(64);
const receipt={id:"b".repeat(32),revision:0,backend:"rustyLlama",modelId:model,purpose:"interactive",phase:"ready",promptFormat:{format:"chatMl",provenance:"matchedModelMetadata"},detail:"",logs:[],logsTruncated:false};
const backend={backend:"rustyLlama",state:"available",detail:"Artifact verified.",
  provenance:{version:"Pinned release",revision:"0123",verification:"pinnedArtifact"},
  options:[{key:"contextSize",label:"Context size",min:1,max:1048576,defaultValue:null}]};

test("inventory reads exact native numeric choices without inventing a default",()=>{
  assert.deepEqual(decodeServiceInventory({backends:[backend]}),[backend]);
  assert.equal(decodeServiceInventory({backends:[backend,backend]}),null);
  assert.equal(decodeServiceInventory({backends:[{...backend,provenance:null}]}),null);
  for(const option of [{...backend.options[0],defaultValue:0},{...backend.options[0],key:"arbitraryFlag"},
    {...backend.options[0],min:5,max:2}]) {
    assert.equal(decodeServiceInventory({backends:[{...backend,options:[option]}]}),null);
  }
});

test("renderer requires owned identity, purpose, revision and bounded logs",()=>{
  assert.deepEqual(decodeServiceSnapshot({...receipt,endpoint:{origin:"http://127.0.0.1:0001",modelAlias:"ignored"}}),receipt);
  assert.equal(decodeServiceSnapshot({...receipt,purpose:"tuning"}).purpose,"tuning");
  for(const candidate of [
    {...receipt,promptFormat:null},{...receipt,promptFormat:{format:"llama3",provenance:"matchedModelMetadata"}},
    {...receipt,promptFormat:{format:"https://test.invalid",provenance:"userSelected"}},
    {...receipt,id:"not-owned"},{...receipt,modelId:"/tmp/unowned.gguf"},{...receipt,purpose:"arbitrary"},
    {...receipt,revision:Infinity},{...receipt,revision:Number.MAX_SAFE_INTEGER+1},
    {...receipt,logs:[{stream:"remote",text:"rejected"}]}, {...receipt,logs:[{stream:"stderr",text:"a".repeat(16385)}]},
    {...receipt,logs:Array.from({length:5},()=>({stream:"stdout",text:"b".repeat(16000)}))}
  ]) assert.equal(decodeServiceSnapshot(candidate),null);
});

test("benchmark snapshots lock host work without announcing chat-service readiness",async()=>{
  const spoken=[], busy=[], subscription={};
  const bench={...receipt,purpose:"tuning",phase:"starting"};
  const services=createInferenceServices({
    createChannel:()=>subscription,
    announce:message=>spoken.push(message),
    onBusyChange:()=>busy.push(services.blocksHostActions()),
    invoke(name,args){
      assert.equal(name,"inference_service_watch");
      assert.equal(args.events,subscription);
      return bench;
    },
  });
  services.update({scope:"linux",targetLabel:"Fixture",enabled:true});
  await services.ensureWatch();
  assert.equal(services.blocksHostActions(),true);
  subscription.onmessage({...bench,phase:"ready",revision:1});
  assert.equal(services.currentService(),null);
  subscription.onmessage({...bench,phase:"stopping",revision:2});
  subscription.onmessage({...bench,phase:"stopped",revision:3});
  assert.equal(services.blocksHostActions(),false);
  assert.deepEqual(spoken,[],"The owned tuning route owns benchmark announcements, not the chat service observer.");
  subscription.onmessage({...receipt,id:"c".repeat(32)});
  assert.equal(services.currentService()?.usable,true);
  assert.deepEqual(busy,[true,false,true]);
  assert.equal(spoken.length,1);
  assert.match(spoken[0],/^Ready for requests\./);
});

test("UTF-8 counts match the actual wire, including whitespace and supplementary scalars",()=>{
  const encoder=new TextEncoder();
  for(const input of ["","  x\n","é","中文","🦆","\ud800a\udd00","é".repeat(100000)]) {
    assert.equal(utf8Length(input),encoder.encode(input).length);
  }
});

test("memory review requires exact finite counts, a real token, allowed settings, and truthful acknowledgement",()=>{
  const base={reviewId:"b".repeat(32),effectiveSettings:{contextSize:2048},memory:{
    modelFileBytes:2048,hostAvailableBytes:1024,cgroupHeadroomBytes:0,cgroupState:"limited",requiresAcknowledgement:true}};
  assert.equal(decodeLaunchReview(base,backend.options)?.knownPressure,true);
  assert.equal(decodeLaunchReview(base,backend.options)?.unknown,false);
  const unrelated={id:base.reviewId,source:"foreign"};
  for (const candidate of [
    {...base,reviewId:unrelated},{...base,reviewId:"fake"},
    {...base,effectiveSettings:{virtualRam:128}},
    {...base,effectiveSettings:{contextSize:0}},
    {...base,memory:{...base.memory,requiresAcknowledgement:false}},
    {...base,memory:{...base.memory,modelFileBytes:0}},
    {...base,memory:{...base.memory,hostAvailableBytes:-1}},
    {...base,memory:{...base.memory,cgroupState:"unavailable"}},
    {...base,memory:{...base.memory,cgroupHeadroomBytes:null}},
  ]) assert.equal(decodeLaunchReview(candidate,backend.options),null);
  const neverClaimFit={...base,memory:{...base.memory,hostAvailableBytes:null,cgroupState:"unavailable",cgroupHeadroomBytes:null}};
  const unknown=decodeLaunchReview(neverClaimFit,backend.options);
  assert.equal(unknown.knownPressure,false);
  assert.equal(unknown.unknown,true);
  assert.equal(unknown.requiresAcknowledgement,true);
});
