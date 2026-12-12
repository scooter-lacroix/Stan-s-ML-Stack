export const automaticPromptFormat = Object.freeze({kind:"modelMetadata"});
const formats = Object.freeze({chatMl:"ChatML", llama3:"Llama 3"});

export function promptFormatFields() {
  return '<details class="inference-service-advanced" id="inference-prompt-format-details">'+
    '<summary>Advanced prompt format</summary><div class="inference-service-field">'+
    '<label for="inference-prompt-format">Conversation format</label>'+
    '<select id="inference-prompt-format" aria-describedby="inference-prompt-format-help">'+
    '<option value="">Match the model’s verified metadata</option>'+
    '<option value="chatMl">ChatML</option><option value="llama3">Llama 3</option></select>'+
    '<p class="quiet" id="inference-prompt-format-help">Use the publisher’s documented format for this model. '+
    'Desktop does not execute embedded templates. If it cannot recognize the model’s format, the automatic option does not start a service.</p></div></details>';
}

export function requestedPromptFormat(value) {
  if (value==="") return automaticPromptFormat;
  return Object.hasOwn(formats,value)?{kind:"explicitBuiltIn",format:value,acknowledged:false}:null;
}

export function reviewPromptFormat(choice) {
  return choice.kind==="modelMetadata"
    ?"Match the verified model metadata at launch; nothing starts if it cannot be recognized"
    :formats[choice.format]+" · manually selected; compatibility is not proved";
}

export function confirmedPromptFormat(choice,acknowledged) {
  return choice.kind==="modelMetadata"?choice:
    acknowledged?{...choice,acknowledged:true}:null;
}

export function decodePromptFormat(value) {
  if (!value || !Object.hasOwn(formats,value.format) ||
      !["matchedModelMetadata","userSelected"].includes(value.provenance)) return null;
  if (value.provenance==="matchedModelMetadata"&&value.format!=="chatMl") return null;
  return {format:value.format,provenance:value.provenance};
}

export function promptFormatLabel(proof) {
  if (!proof) return "Not qualified";
  return formats[proof.format]+(proof.provenance==="matchedModelMetadata"
    ?" · matched verified model metadata":" · manually selected");
}
