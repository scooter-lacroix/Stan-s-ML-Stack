import {esc} from "./text.mjs";
import {chapter,firstAnswerPrompt} from "./workbench.mjs";

function lesson(title,description,action,recoveryTitle="",recovery=[]) {
  return '<li><div class="first-answer-lesson"><div><h2>'+title+'</h2><p>'+description+'</p></div>'+action+'</div>'
    +(recovery.length?'<details><summary>'+recoveryTitle+'</summary>'
      +recovery.map(paragraph=>'<p>'+paragraph+'</p>').join("")
      +'</details>':'')+'</li>';
}

export function firstAnswerGuide({scope,enabled,unavailableReason}) {
  const canTry=scope==="linux"&&enabled===true;
  const open='<article class="first-answer">'
    +chapter("04","Field guide / optional","Your first local answer",
      canTry
        ?"Review a runtime, pick a model, then try one short prompt. This guide does not install, download, or start anything."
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
      +esc(unavailableReason)+'</p><p>'+next+'</p><div class="actions">'
      +(scope?'<a class="button secondary" href="#models">Open model library</a>':'')
      +back+'</div></section></article>';
  }
  return open+'<p class="first-answer-target"><strong>Native Linux Desktop</strong> · Check availability before installing.</p>'
    +'<ol class="first-answer-steps" aria-label="First answer steps">'
    +lesson("Check the runtime",
      "In Inference services, choose <strong>Verify runtime files</strong> for <strong>Rusty llama.cpp</strong>. Wait for <strong>Finished checking the pinned Rusty Llama files</strong> before downloading a model.",
      '<a class="button secondary" href="#services">Check available runtimes</a>',"If verification is unavailable or fails",
      [
        'Rusty llama.cpp is the program that runs the model. <strong>Refresh inventory</strong> only looks for files. <strong>Files found, not checked</strong> does not prove they match the expected build. Read the result below <strong>Verify runtime files</strong>, not the inventory badge. A file check does not test your GPU or tell you whether a model fits in memory.',
        'If the button is unavailable, read the status. Wait for an active benchmark or other operation to finish. If a service is running, choose <strong>Stop service</strong> when you are done using it, then verify.',
        'If Rusty Llama says <strong>Not found</strong>, this desktop does not yet offer an installer for these exact files. <a href="#guide">Guided setup</a> and the <a href="#components">Component library</a> can help with other stack tools. General CLI install, update, or check results do not verify the pinned Desktop runtime.',
        'If the matching files become available, return to Inference services to refresh the inventory, then choose <strong>Verify runtime files</strong>. If you cannot get a successful check, stop this walkthrough without downloading a model.'
      ])
    +lesson("Pick a small instruction model",
      "Start with a public model marked <strong>Instruct</strong> by its publisher. Review its license and a smaller <strong>GGUF</strong> variant. GGUF is the format for the local model files. Quantization uses fewer bits to store weights; smaller files cost less disk space but may trade away quality. File size is not the full memory requirement.",
      '<a class="button ghost" href="#marketplace">Browse model marketplace</a>',"If you have a model or the download stops",
      ['In the <a href="#models">Model library</a>, choose <strong>Verify files</strong> before <strong>Choose for Services</strong>. For a new download, use the Marketplace review to check the publisher, available space, and exact files first. If it pauses, use the Downloads tab to review what can resume.'])
    +lesson("Review the local service",
      "Choose the verified runtime and model, leave advanced settings at their defaults, and review the launch. A service holds the model in memory. Wait for <strong>Ready for requests</strong>, not just <strong>Starting</strong>.",
      '<a class="button ghost" href="#services">Go to service launch</a>',"If the model does not become ready",
      ["Read the status and recent logs before retrying. A model’s prompt format is how it expects conversation to be written. If Desktop cannot verify it, check the publisher’s instructions before choosing a built-in format; do not guess. If memory is insufficient, review a smaller verified model."])
    +lesson("Send one safe example",
      'In Playground choose <strong>Use example prompt</strong>, read or edit it, then choose <strong>Send prompt</strong>. A reply is the observed result; visiting these pages does not complete the walkthrough. Use a non-sensitive question for this check.',
      '<a class="button ghost" href="#playground">Open Playground</a>',"See the example or recover a stopped response",
      ['<q>'+esc(firstAnswerPrompt)+'</q> If sending is unavailable or a reply fails, check that the same service is still ready. You can cancel a response in Playground without stopping the service. Choose <strong>Stop service</strong> in Inference services when finished to release its resources.'])
    +'</ol><div class="first-answer-return">'+back+'</div></article>';
}
