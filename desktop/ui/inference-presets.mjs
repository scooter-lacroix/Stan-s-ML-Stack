// App preferences only: a preset is neither a launch receipt nor an
// inference/runtime capability. No IPC, paths, prompt data or executable IDs.
export const presetKey="rusty-stack.inference-presets.v1";
export const presetCapacity=12;
export const presetTarget="linux-x86_64-native";
const maxRecordLength=12*1024;
const limits=Object.freeze({contextSize:[1,1048576],gpuLayers:[0,512],cpuThreads:[1,4294967295]});
const record=value=>value!==null&&typeof value==="object"&&!Array.isArray(value);
const exact=(value,keys)=>record(value)&&Object.keys(value).length===keys.length&&keys.every(key=>Object.hasOwn(value,key));
const textToken=(value,pattern)=>typeof value==="string"&&!/[\u0000-\u001f\u007f]/.test(value)&&pattern.test(value);
const asciiHex40=value=>textToken(value,/^[0-9a-f]{40}$/);
const nameKey=name=>name.toLowerCase();
const defaultStorage={
  getItem:key=>globalThis.localStorage.getItem(key),
  setItem:(key,value)=>globalThis.localStorage.setItem(key,value),
};
export const presetNameValid=name=>textToken(name,/^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$/)&&name.trim()===name;
const messages=Object.freeze({
  unreadable:"Saved presets could not be read. The existing data was not overwritten.",
  unavailable:"On-device preset storage is unavailable. No preset was saved or removed.",
  full:"All "+presetCapacity+" preset slots are used. Remove a preset before saving another.",
  duplicate:"That preset name is already used. Choose a different name.",
  missing:"That preset is no longer saved.",
});
function assertPreset(value) {
  if(!exact(value,["name","target","backend","runtime","model","settings"])||
    !presetNameValid(value.name)||value.target!==presetTarget||value.backend!=="rustyLlama")return null;
  const {runtime,model,settings}=value;
  if(!exact(runtime,["version","revision","artifactSha256"])||!textToken(runtime.version,/^[\x20-\x7e]{1,120}$/)||
    !runtime.version.trim()||!asciiHex40(runtime.revision)||!textToken(runtime.artifactSha256,/^[0-9a-f]{64}$/)||
    !exact(model,["repo","revision","variantId"])||
    !textToken(model.repo,/^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}\/[A-Za-z0-9_-][A-Za-z0-9_.-]{0,95}$/)||
    !asciiHex40(model.revision)||!textToken(model.variantId,/^variant-[0-9a-f]{64}$/)||
    !record(settings))return null;
  for(const [key,value] of Object.entries(settings)){
    if(!Object.hasOwn(limits,key)||!Number.isSafeInteger(value)||value<limits[key][0]||value>limits[key][1])return null;
  }
  return {name:value.name,target:presetTarget,backend:"rustyLlama",
    runtime:{version:runtime.version,revision:runtime.revision,artifactSha256:runtime.artifactSha256},
    model:{repo:model.repo,revision:model.revision,variantId:model.variantId},
    settings:Object.fromEntries(Object.keys(limits).filter(key=>Object.hasOwn(settings,key)).map(key=>[key,settings[key]]))};
}

export function makePreset(name,backend,model,settings) {
  if(backend?.provenance?.verification!=="pinnedArtifact"||backend.state!=="available"||!model)return null;
  return assertPreset({name,target:presetTarget,backend:backend.backend,
    runtime:{version:backend.provenance.version,revision:backend.provenance.revision,artifactSha256:backend.provenance.artifactSha256},
    model:{repo:model.label,revision:model.revision,variantId:model.variantId},settings});
}

function decode(raw) {
  if(raw===null)return [];
  if(typeof raw!=="string"||raw.length>maxRecordLength)return null;
  try {
    const file=JSON.parse(raw);
    if(!exact(file,["version","presets"])||file.version!==1||!Array.isArray(file.presets)||file.presets.length>presetCapacity)return null;
    const records=[],names=new Set();
    for(const value of file.presets){
      const preset=assertPreset(value);
      if(!preset||names.has(nameKey(preset.name)))return null;
      names.add(nameKey(preset.name));
      records.push(preset);
    }
    return records;
  } catch {return null;}
}

function saveEligibility(saved,name) {
  if(saved.error)return saved.error;
  if(!presetNameValid(name))return "These choices do not identify a valid local launch preset.";
  if(saved.records.some(item=>nameKey(item.name)===nameKey(name)))return messages.duplicate;
  return saved.records.length>=presetCapacity?messages.full:"";
}

export function createPresetStorage(storage=defaultStorage) {
  function read() {
    let raw;
    try {raw=storage.getItem(presetKey);}
    catch {return {records:[],error:messages.unavailable};}
    const records=decode(raw);
    return records?{records,error:""}:{records:[],error:messages.unreadable};
  }
  function write(next) {
    try {
      const raw=JSON.stringify({version:1,presets:next});
      if(raw.length>maxRecordLength)return messages.full;
      storage.setItem(presetKey,raw);
      return "";
    } catch {return messages.unavailable;}
  }
  return {
    read,
    checkSave(name) {
      const saved=read();
      return {saved,error:saveEligibility(saved,name)};
    },
    save(value) {
      const saved=read(),preset=assertPreset(value);
      // The precheck is advisory. Read again after the asynchronous file
      // verification and preserve any edits made since the first read.
      const error=saveEligibility(saved,preset?.name);
      return error||write([...saved.records,preset]);
    },
    remove(reviewed) {
      const saved=read(),expected=assertPreset(reviewed);
      if(saved.error)return saved.error;
      const match=saved.records.find(item=>item.name===expected?.name);
      if(!match)return messages.missing;
      if(JSON.stringify(match)!==JSON.stringify(expected))return "That preset changed after review. Review its removal again.";
      return write(saved.records.filter(item=>item!==match));
    },
  };
}

// Reject known mismatches before asking about an owned model. A verified
// runtime receipt identifies files and current option bounds, not readiness.
export function presetRuntimeError(preset,scope,backend) {
  if(scope!=="linux"||preset.target!==presetTarget)
    return "This preset belongs to native Linux inference, not the current target.";
  if(backend?.backend!==preset.backend||backend.state!=="available"||
    backend.provenance?.verification!=="pinnedArtifact"||backend.provenance.version!==preset.runtime.version||
    backend.provenance.revision!==preset.runtime.revision||backend.provenance.artifactSha256!==preset.runtime.artifactSha256)
    return "The exact saved runtime is not verified on this target. The preset was not loaded.";
  for(const [key,value] of Object.entries(preset.settings)){
    const option=backend.options.find(item=>item.key===key);
    if(!option||value<option.min||value>option.max)
      return (key==="cpuThreads"?"The saved CPU thread count is not available now.":"A saved runtime setting is outside the currently verified range.")+
        " Review new choices and save a new preset; nothing was changed.";
  }
  return "";
}

// A listed model is still only metadata. Bytes, framing and memory must
// pass the ordinary launch workflow; no preset is launch authority.
export function presetModelError(preset,model) {
  return !model||model.label!==preset.model.repo||model.revision!==preset.model.revision||model.variantId!==preset.model.variantId?
    "The exact saved model revision and variant is not owned on this target. The preset was not loaded.":"";
}

export function restoredPreset(preset,scope,backends,model) {
  const backend=backends?.find(item=>item.backend===preset.backend&&item.state==="available");
  const error=presetRuntimeError(preset,scope,backend)||presetModelError(preset,model);
  return error?{error}:{backend,model,settings:preset.settings,error:""};
}

export const presetsSection=`<details class="inference-presets" id="inference-presets" hidden>
  <summary>Saved launch presets</summary>
  <p class="quiet">Load choices into the form only. This does not start a service or download a model.</p>
  <div class="inference-preset-fields">
    <label for="inference-preset-choice">Saved preset</label>
    <select id="inference-preset-choice" aria-describedby="inference-preset-capacity"></select>
    <p class="quiet" id="inference-preset-capacity"></p>
    <div class="actions">
      <button type="button" class="button secondary" id="inference-preset-load">Load preset</button>
      <button type="button" class="button ghost" id="inference-preset-delete">Review preset deletion</button>
    </div>
    <p class="quiet" id="inference-preset-inventory-notice" role="status" hidden>The model inventory could not be read. Use Refresh inventory, then choose Load preset again.</p>
  </div>
  <div id="inference-preset-delete-review" class="inference-preset-delete-review" role="group" aria-labelledby="inference-preset-delete-copy" hidden>
    <p id="inference-preset-delete-copy"></p>
    <div class="actions">
      <button type="button" class="button ghost" id="inference-preset-delete-cancel">Keep preset</button>
      <button type="button" class="button secondary" id="inference-preset-delete-confirm">Delete preset</button>
    </div>
  </div>
  <p role="status" id="inference-preset-message"></p>
</details>`;

export const presetSaveFields=`<details class="inference-presets inference-preset-save" id="inference-preset-save" hidden>
  <summary>Save these launch choices as a preset</summary>
  <p class="quiet" id="inference-preset-save-copy">Saves just your explicit settings and the exact runtime and model choices. Prompt format, running state, and temporary tuning changes are not saved.</p>
  <div class="inference-preset-fields">
    <label for="inference-preset-name">Preset name</label>
    <input type="text" id="inference-preset-name" maxlength="40" autocomplete="off" aria-describedby="inference-preset-save-copy inference-preset-save-status">
    <button type="button" class="button secondary" id="inference-preset-save-button">Save preset</button>
    <button type="button" class="button ghost" id="inference-preset-storage-recheck" hidden>Recheck preset storage</button>
  </div>
  <p id="inference-preset-save-status" role="status"></p>
</details>`;
