import assert from "node:assert/strict";
import test from "node:test";
import {requestedPromptFormat,confirmedPromptFormat,reviewPromptFormat,decodePromptFormat,promptFormatLabel} from "../../ui/inference-prompt-format.mjs";
test("format review has no implicit choice, free-form values, or unchecked manual consent",()=>{
  const automatic=requestedPromptFormat("");
  assert.deepEqual(confirmedPromptFormat(automatic,false),{kind:"modelMetadata"});
  assert.match(reviewPromptFormat(automatic),/nothing starts/);
  assert.equal(requestedPromptFormat("https://invalid.test"),null);
  assert.equal(requestedPromptFormat("chatml"),null);
  const explicit=requestedPromptFormat("llama3");
  assert.equal(confirmedPromptFormat(explicit,false),null);
  assert.deepEqual(confirmedPromptFormat(explicit,true),{kind:"explicitBuiltIn",format:"llama3",acknowledged:true});
  assert.equal(decodePromptFormat({format:"llama3",provenance:"matchedModelMetadata"}),null);
  assert.equal(promptFormatLabel(decodePromptFormat({format:"chatMl",provenance:"matchedModelMetadata"})),
    "ChatML · matched verified model metadata");
  assert.equal(promptFormatLabel(decodePromptFormat({format:"chatMl",provenance:"userSelected"})),
    "ChatML · manually selected");
});
