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
