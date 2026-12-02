import {esc} from "./text.mjs";

// The trace is an illustration of the route, not measured telemetry. All user-
// visible state is supplied by the active bridge and is also ordinary text.
const trace='<svg class="bus-lines" viewBox="0 0 560 140" preserveAspectRatio="none" aria-hidden="true" focusable="false" fill="none"><path d="M0 47h91l34-27h141l36 28h258M0 40h85l35-28h155l36 28h249M0 87h87l38 28h141l33-26h261M0 97h80l36 28h157l33-27h254" stroke="currentColor"/><path d="M0 69h112l31-22h103l33 25h281" class="trace-active"/><g class="trace-ports"><circle cx="112" cy="69" r="3"/><circle cx="279" cy="72" r="3"/></g></svg>';
export function chapter(index,section,title,description) {
  return '<header class="page-head"><p class="eyebrow"><span>'+esc(index)+'</span> / '+esc(section)+'</p><h1 id="page-title">'+esc(title)+'</h1><p>'+esc(description)+'</p></header>';
}
function task(number,route,title,description,detail,detailId="") {
  return '<li><a class="task-row"'+(route==="guide"?' id="overview-guide-row"':'')+' href="#'+route+'"><span class="task-index" aria-hidden="true">'+number+'</span><span><strong>'+esc(title)+'</strong><span class="task-description">'+esc(description)+'</span></span><span class="task-detail"'+(detailId?' id="'+detailId+'"':'')+'>'+esc(detail)+'</span><svg aria-hidden="true" viewBox="0 0 16 16" class="route-arrow" fill="none"><path d="M3 12 12 3M4 3h8v8" stroke="currentColor" stroke-width="1.4"/></svg></a></li>';
}
export function controlRoom({target,runtime,detail,tone,source,count,guideLabel,guideStep,guideTotal,guideFinished,guideTitle,showWelcome=false,native=false,activeMarkup,secondMarkup,targetMarkup=""}) {
  return chapter("01","Workspace","Control room","Choose what to run, inspect the target, and review changes before they reach your machine.")
    +'<section class="signal-console" aria-labelledby="signal-target"><div class="signal-context"><p class="instrument-label"><span class="channel-mark" aria-hidden="true"></span>Execution path</p><h2 id="signal-target" data-signal-target>'+esc(target)+'</h2><p id="overview-runtime-description" class="quiet">'+esc(detail)+'</p><div class="actions">'+activeMarkup+secondMarkup+'</div></div>'
    +'<div class="signal-map" role="group" aria-label="Current execution path">'+trace+'<dl class="signal-facts"><div><dt>01 / Target</dt><dd data-signal-target>'+esc(target)+'</dd></div><div><dt>02 / Runtime</dt><dd id="overview-runtime-state" class="'+esc(tone)+'">'+esc(runtime)+'</dd></div><div><dt>03 / Source</dt><dd>'+esc(source)+'</dd></div></dl></div></section>'
    +'<aside class="orientation" aria-label="New to Rusty Stack"'+(showWelcome?'':' hidden')+'><span class="orientation-code">FIELD GUIDE / 01</span><p><strong>Start here if this is your first stack.</strong> Learn what runs where before installing anything.</p><a href="#guide">Start guided setup</a><button type="button" class="orientation-dismiss" '+(native?'data-native-action="pause-intro"':'data-action="pause-intro"')+'>Not now</button></aside>'
    +'<div class="workspace-rack"><section class="work-orders" aria-labelledby="tasks-heading"><div class="section-rule"><h2 id="tasks-heading">Work queue</h2><span>Actions</span></div><ol>'
    +task("01","components","Component library","Inspect sources, versions and available controls.",count,"overview-catalog-count")
    +task("02","checks","System checks","Verify an installation or open the available diagnostics.","Inspect")
    +task("03","guide",guideLabel,"Follow the setup for this target, at your own pace.",guideFinished?"Reopen":"Step "+guideStep+" of "+guideTotal)
    +'</ol></section><section class="session-panel" aria-labelledby="session-heading"><div class="section-rule"><h2 id="session-heading">Session</h2><span>Local</span></div>'
    +(targetMarkup?'<div id="session-target" class="target-control">'+targetMarkup+'</div>':'<div id="session-target" class="session-pair"><span>Execution target</span><strong data-signal-target>'+esc(target)+'</strong></div>')
    +'<div class="session-pair"><span>Guided setup</span><strong id="session-guide-position">'+esc(guideFinished?"Guide complete":guideStep+" of "+guideTotal+" steps")+'</strong></div>'
    +'<div class="next-lesson"><p class="instrument-label">Setup checkpoint</p><h3 id="overview-guide-title">'+esc(guideFinished?'Verify what’s installed':guideTitle)+'</h3><p id="completed-guide-note"'+(guideFinished?'':' hidden')+'>Finishing the guide does not install the stack. <a href="#checks">Check this target</a> before drawing conclusions.</p></div></section></div>';
}
