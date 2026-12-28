import {runtimeCheckMarkup,modelSetupMarkup,mountRuntimeCheck} from "./first-answer-runtime-check.mjs";
import {makeDependencyProbe} from "./runtime-dependency-probe.mjs";

// This optional module is loaded only when the user opens the walkthrough.
export function mountFirstAnswerDependencies(article,{invoke,channel,...ownership}){
  return mountRuntimeCheck(article,{...ownership,probe:makeDependencyProbe({invoke,channel}),canCancel:true,canOpenOwnerSetup:true});
}
import {esc} from "./text.mjs";
import {chapter,firstAnswerPrompt} from "./workbench.mjs";

function lesson(title,description,action,recoveryTitle="",recovery=[],extra="") {
  return '<li><div class="first-answer-lesson"><div><h2>'+title+'</h2><p>'+description+'</p></div>'+action+'</div>'
    +(recovery.length?'<details><summary>'+recoveryTitle+'</summary>'
      +recovery.map(paragraph=>'<p>'+paragraph+'</p>').join("")
      +'</details>':'')+extra+'</li>';
}

export function firstAnswerGuide({scope,enabled,unavailableReason,installSupported}) {
  const canTry=scope==="linux"&&enabled===true&&installSupported===true;
  const open='<article class="first-answer">'
    +chapter("04","Field guide / optional","Your first local answer",
      canTry
        ?"Check the runtime on this computer, then choose a model for your first reply. Nothing starts automatically."
        :"See what this package can prepare for local inference. Opening the guide does not change your setup.");
  const back='<a href="#guide" id="first-answer-back">Back to the stack guide</a>';
  if(!canTry) {
    // The managed service route owns the runtime gate. Do not infer hardware
    // support from the package or imply that files transfer across targets.
    const next=scope==="linux"
      ?"Use the stack guide for the other tools this package can check."
      :scope==="windows-native"
      ?"You can install and verify native components in Guided setup. Storing model files here does not set up chat."
      :scope==="flatpak"
        ?"Keep using this app’s library for files. A separate native Linux desktop app needs its own verified runtime and model."
        :scope==="wsl2"
          ?"Use Guided setup for the existing distribution. Native Windows model files are not a service inside that distribution."
          :"Come back after Desktop identifies the active target.";
    return open+'<section class="first-answer-scope" data-first-answer-blocked><h2>What this target can do</h2><p>'
      +esc(unavailableReason||"The native runtime controls have not been confirmed for this package.")+'</p><p>'+next+'</p><div class="actions">'
      +(scope?'<a class="button secondary" href="#models">Open model library</a>':'')
      +back+'</div></section></article>';
  }
  return open+'<p class="first-answer-target"><strong>Native Linux Desktop</strong> · Check availability before installing.</p>'
    +'<ol class="first-answer-steps" aria-label="First answer steps">'
    +lesson("Check the runtime on this computer",
      "Before picking a model, check whether the pinned Rusty Llama release can find the libraries it needs. Verifying files alone cannot tell you this.",
      '<div class="first-dependency-panel">'+runtimeCheckMarkup+'<a class="first-answer-link" href="#services">Check available runtimes</a></div>',"If verification is unavailable or fails",
      [
        'Rusty llama.cpp is the program that runs the model. <strong>Refresh inventory</strong> only looks for files. <strong>Files found, not checked</strong> does not prove they match the expected build. Read the result below <strong>Verify runtime files</strong>, not the inventory badge. A file check does not test your GPU or tell you whether a model fits in memory.',
        'If the button is unavailable, read the status. Wait for an active benchmark or other operation to finish. If a service is running, choose <strong>Stop service</strong> when you are done using it, then verify.',
        installSupported?'If Rusty Llama says <strong>Not found</strong>, <a id="first-answer-install-runtime" href="#components">open the Rusty Llama installer</a>. Check this computer, review the download and destination, and choose Install reviewed release. Existing component files are never replaced. Return to Services and verify; installing the archive does not install its ROCm system dependencies.':'If Rusty Llama is missing, reopen the packaged application to check which setup actions are available. No files will be installed by this guide.',
        'Review matching ROCm packages below when the loader reports missing or incompatible dependencies. Package review is read-only; choose <strong>Check runtime dependencies</strong> again after the exact libraries are available. You can stop this walkthrough without downloading a model, or browse the Model library separately.'
      ],'<section class="surface summary" data-rocm-plan aria-label="Matching ROCm dependency review"><p role="status">Opening dependency review controls…</p></section>')
    +lesson("Pick a small instruction model",
      "Start with a public model marked <strong>Instruct</strong> by its publisher. Review its license and a smaller <strong>GGUF</strong> variant. GGUF is the format for the local model files. Quantization uses fewer bits to store weights; smaller files cost less disk space but may trade away quality. File size is not the full memory requirement.",
      '<div class="first-dependency-panel">'+modelSetupMarkup+'<p>New to Marketplace? Open <strong>Small instruction model example</strong> there for a search you can review before submitting.</p><p>Prefer to browse first? <a href="#marketplace">Browse models without a runtime check</a>. This won’t start a service.</p></div>',"If you have a model or the download stops",
      ['In the <a href="#models">Model library</a>, choose <strong>Verify files</strong> before <strong>Choose for Services</strong>. For a new download, use the Marketplace review to check the publisher, available space, and exact files first. After it saves, choose <strong>Open download receipt</strong> to find that verified model in the library. If it pauses, use the Downloads tab to review what can resume.'])
    +lesson("Review the local service",
      "After verifying a model, use <strong>Choose for Services</strong> to carry that exact model into the launch. For a first test without using a GPU, choose <strong>Review CPU-only launch</strong>; the pinned build still needs its ROCm libraries. <strong>Review service launch</strong> uses your current settings instead. Neither review starts a service. Confirm the launch, then wait for <strong>Ready for requests</strong>.",
      '<a class="button ghost" href="#services">Go to service launch</a>',"If the model does not become ready",
      ["Read the status and recent logs before retrying. A model’s prompt format is how it expects conversation to be written. If Desktop cannot verify it, check the publisher’s instructions before choosing a built-in format; do not guess. If memory is insufficient, review a smaller verified model."])
    +lesson("Send one safe example",
      'In Playground choose <strong>Use example prompt</strong>, read or edit it, then choose <strong>Send prompt</strong>. A reply is the observed result; visiting these pages does not complete the walkthrough. Use a non-sensitive question for this check.',
      '<a class="button ghost" href="#playground">Open Playground</a>',"See the example or recover a stopped response",
      ['<q>'+esc(firstAnswerPrompt)+'</q> If sending is unavailable or a reply fails, check that the same service is still ready. You can cancel a response in Playground without stopping the service. Choose <strong>Stop service</strong> in Inference services when finished to release its resources.'])
    +'</ol><div class="first-answer-return">'+back+'</div></article>';
}
