// A verified-file observation can suggest a draft context, never authorize a launch.
const contexts=new Set([512,1024,2048,4096,8192,16384,32768]);
const keys=["handle","repo","revision","variantId","contextTokens"];
const handle=value=>typeof value==="string"&&/^gguf-[a-f0-9]{64}$/.test(value);
const digest=value=>typeof value==="string"&&/^[a-f0-9]{64}$/.test(value);
export function decodeContextHint(raw) {
  if(!raw||typeof raw!=="object"||Array.isArray(raw)||Object.keys(raw).length!==keys.length||
     !keys.every(key=>Object.hasOwn(raw,key))||!handle(raw.handle)||
     typeof raw.repo!=="string"||!/^[a-zA-Z0-9][\w.-]{0,95}\/[a-zA-Z0-9][\w.-]{0,95}$/.test(raw.repo)||
     typeof raw.revision!=="string"||!/^[a-f0-9]{40}$/.test(raw.revision)||
     raw.variantId!=="variant-"+raw.handle.slice(5)||!contexts.has(raw.contextTokens))return null;
  return {handle:raw.handle,repo:raw.repo,revision:raw.revision,variantId:raw.variantId,contextTokens:raw.contextTokens};
}
export function verifiedContextHint(item,plan,tokens) {
  if(!item||!plan||!Array.isArray(plan.choices)||!plan.choices.some(row=>row?.contextTokens===tokens))return null;
  return decodeContextHint({handle:item.handle,repo:item.repo,revision:item.revision,
    variantId:item.variant?.id,contextTokens:tokens});
}
export function matchesContextModel(raw,model) {
  const hint=decodeContextHint(raw);
  return Boolean(hint&&model&&model.id===hint.handle&&model.label===hint.repo&&
    model.revision===hint.revision&&model.variantId===hint.variantId);
}
export function canAdoptContext(raw,model,backend) {
  const hint=decodeContextHint(raw);
  if(!hint||!matchesContextModel(hint,model)||backend?.backend!=="rustyLlama"||
     !(backend.state==="detected"&&backend.provenance===null||
       backend.state==="available"&&backend.provenance?.verification==="pinnedArtifact"&&
       digest(backend.provenance.artifactSha256)&&typeof backend.provenance.version==="string"&&
       backend.provenance.version.trim().length>0&&typeof backend.provenance.revision==="string"&&
       backend.provenance.revision.trim().length>0))return false;
  const options=Array.isArray(backend.options)?backend.options.filter(option=>option?.key==="contextSize"):[];
  const option=options[0];
  return options.length===1&&Number.isSafeInteger(option.min)&&Number.isSafeInteger(option.max)&&
    option.min>=0&&option.min<=hint.contextTokens&&hint.contextTokens<=option.max;
}

// A library choice identifies a verified local manifest, not a stopped
// service generation or a profile/run authorization.
const optimizationKeys=["handle","repo","revision","variantId","modelFileBytes"];
export function decodeOptimizationHint(raw) {
  if(!raw||typeof raw!=="object"||Array.isArray(raw)||Object.keys(raw).length!==optimizationKeys.length||
      !optimizationKeys.every(key=>Object.hasOwn(raw,key))||typeof raw.handle!=="string"||raw.handle.length!==69||!handle(raw.handle)||
      typeof raw.repo!=="string"||!/^[a-zA-Z0-9][\w.-]{0,95}\/[a-zA-Z0-9][\w.-]{0,95}$/u.test(raw.repo)||/[\r\n]/.test(raw.repo)||
      typeof raw.revision!=="string"||raw.revision.length!==40||!/^[a-f0-9]{40}$/.test(raw.revision)||
      raw.variantId!=="variant-"+raw.handle.slice(5)||!Number.isSafeInteger(raw.modelFileBytes)||raw.modelFileBytes<=0)return null;
  return {handle:raw.handle,repo:raw.repo,revision:raw.revision,variantId:raw.variantId,modelFileBytes:raw.modelFileBytes};
}
export function verifiedOptimizationHint(item) {
  if(!item||item.variant?.format!=="gguf"||item.variant.pinned!==true)return null;
  return decodeOptimizationHint({handle:item.handle,repo:item.repo,revision:item.revision,
    variantId:item.variant.id,modelFileBytes:item.variant.bytes});
}
// Service lookup is metadata only; the normal launch and fresh tuning
// inventory still attest actual files, runtime and stopped generation.
export function matchesOptimizationModel(raw,model) {
  const hint=decodeOptimizationHint(raw);
  return Boolean(hint&&model&&model.id===hint.handle&&model.label===hint.repo&&
    model.revision===hint.revision&&model.variantId===hint.variantId&&
    model.modelFileBytes===hint.modelFileBytes);
}
export const supportsOptimizationHandoff=context=>context?.scope==="linux"&&context.enabled===true&&
  context.installSupported===true&&!context.restartRequired&&!context.cleanupPending&&
  typeof context.targetLabel==="string"&&context.targetLabel.length>0;
export function createOptimizationHandoff() {
  let pending=null;
  const compatible=context=>pending&&supportsOptimizationHandoff(context)&&!context.blocked&&context.targetLabel===pending.targetLabel;
  return {
    offer(raw,context){
      pending=null;
      const hint=decodeOptimizationHint(raw);
      if(!hint||!supportsOptimizationHandoff(context)||context.blocked)return false;
      pending={hint,targetLabel:context.targetLabel,retired:false};return true;
    },
    reconcile(route,context){
      if(route!=="tuning")pending=null;
      else if(pending&&!compatible(context))pending.retired=true;
    },
    take(route,context){
      // A scope loss during lazy route loading still belongs to this choice,
      // but must lead to an unavailable view, never another default model.
      const result=route==="tuning"&&pending?{hint:pending.hint,retired:pending.retired||!compatible(context)}:null;
      pending=null;return result;
    },
    clear(){pending=null;}
  };
}
