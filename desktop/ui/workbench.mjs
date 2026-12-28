import {esc} from "./text.mjs";
import {componentSummary,isVerificationEvidence} from "./reports.mjs";

export const firstAnswerPrompt="Explain how the CPU and GPU share work during local language-model inference. Use one example.";
export const inferenceCleanupInstruction="Desktop is confirming that inference work from the previous view stopped. Open Inference services to check the result.";
export const inferenceRestartInstruction="Desktop could not confirm that its inference worker stopped. Close and reopen Rusty Stack before starting another workstation operation.";
export const firstAnswerLink='<a href="#first-answer" class="first-answer-link">First-answer walkthrough</a>';

export function chapter(index,section,title,description) {
  return '<header class="page-head"><p class="eyebrow"><span>'+esc(index)+'</span> / '+esc(section)+'</p><h1 id="page-title">'+esc(title)+'</h1><p>'+esc(description)+'</p></header>';
}
// Short windows use the native picker; tall layouts keep the named step rail.
export function guideControls(steps, current, pickerId, pauseButton) {
  return '<div class="guide-intro-actions" data-guide-controls><span>Walkthrough · four steps</span>'
    +'<div class="guide-step-select"><label for="'+pickerId+'">Guide step '+(current+1)+' of '+steps.length+'</label>'
    +'<select id="'+pickerId+'">'+steps.map((label,index)=>'<option value="'+index+'"'
      +(current===index?' selected':'')+'>'+esc(label)+'</option>').join("")+'</select></div>'+pauseButton+'</div>';
}
// Only bounded observations cross between routes. Raw reports stay on Checks.
export function observedCheck(label, outcome, mode, parsed) {
  const verified=isVerificationEvidence(outcome,parsed) && parsed.items.length>0 && ["core","enhanced"].includes(mode);
  const scoped=verified?componentSummary(parsed):null;
  return {activity:{label,detail:outcome.cancelled||outcome.error?.kind==="canceled"?"Cancelled."
    :outcome.error?.kind==="timeout"?"Timed out. Open System checks for the result."
    :scoped?scoped.summary
    :verified?parsed.detected+" detected · "+parsed.missing+" not detected."
    :outcome.ok===true&&parsed?.success!==false?"Command finished. See System checks for its output."
    :"Check did not pass. See System checks for details."},
    inventory:verified?{detected:parsed.detected,total:parsed.items.length,items:parsed.items,label:scoped?scoped.title:parsed.detected+" detected",detail:scoped?scoped.summary+" Last CLI check, not live inventory.":parsed.missing+" not detected in the "+(mode==="core"?"core":"enhanced")+" verification. This is the last check, not a live inventory."}:null};
}
export const noInventory=()=>({label:"Not checked yet",detail:"The catalog lists available software, not what is installed. Run a read-only check to see what this machine reports."});
export const noActivity=()=>({label:"No checks yet",detail:"Completed check results appear here for this target during this session."});
const activityLinks=Object.freeze({
  checks:{href:"#checks",label:"Open system checks →",kicker:"Last result"},
  services:{href:"#services",label:"Open Inference services →",kicker:"Current operation"},
  tuning:{href:"#tuning",label:"Open Benchmark & Tune →",kicker:"Current operation"}
});
export const overviewActivityAction=route=>Object.hasOwn(activityLinks,route)?activityLinks[route]:activityLinks.checks;
function inventoryItems(inventory) {
  return Array.isArray(inventory?.items)&&inventory.items.length?inventory.items:null;
}
function inventoryMeasure(inventory,items) {
  const {detected}=inventory,total=items.length;
  if (inventory.total!==total || !Number.isSafeInteger(detected) || detected<0 || detected>total) return null;
  return {detected,total,reading:detected+" of "+total+" checked items detected"};
}
function inventoryMeter({detected,total,reading}) {
  // Draw the same measured range independently of platform meter artwork.
  // The native meter remains the only accessible value.
  return '<div class="inventory-meter"><meter min="0" max="'+total+'" value="'+detected
    +'" aria-label="Detected out of checked items" aria-valuetext="'+reading+'">'+reading+'</meter>'
    +'<svg viewBox="0 0 '+total+' 1" preserveAspectRatio="none" aria-hidden="true" focusable="false">'
    +'<rect width="'+detected+'" height="1"/></svg></div>';
}
const inventoryStatus=item=>item.status??(item.installed?"Detected":"Not detected");
function inventoryRows(items) {
  return items.map(item=>'<li><span>'+esc(item.label)+'</span><strong>'+esc(inventoryStatus(item))+'</strong></li>').join("");
}
export function inventoryEvidence(inventory) {
  const items=inventoryItems(inventory);
  if (!items) return "";
  const measure=inventoryMeasure(inventory,items);
  return (measure?inventoryMeter(measure):"")
    +'<details class="inventory-details"><summary>View checked tools <span>'+items.length+'</span></summary><ul aria-label="Observed tool states">'
    +inventoryRows(items)+'</ul></details>';
}
function setInventoryAttribute(node,name,value) {
  const next=String(value);
  if (node.getAttribute(name)!==next) node.setAttribute(name,next);
}
export function updateInventoryEvidence(panel,inventory) {
  const items=inventoryItems(inventory),details=panel.querySelector(".inventory-details");
  if (!items || !details) {
    panel.innerHTML=inventoryEvidence(inventory);
    return;
  }
  // A new receipt may change every reading, but it is still the same
  // disclosure. Keep the summary node, its focus, and its open state.
  const measure=inventoryMeasure(inventory,items),graphic=panel.querySelector(".inventory-meter");
  if (!measure) graphic?.remove();
  else if (!graphic) details.insertAdjacentHTML("beforebegin",inventoryMeter(measure));
  else {
    const {detected,total,reading}=measure,meter=graphic.querySelector("meter");
    setInventoryAttribute(meter,"max",total);
    setInventoryAttribute(meter,"value",detected);
    setInventoryAttribute(meter,"aria-valuetext",reading);
    if (meter.textContent!==reading) meter.textContent=reading;
    setInventoryAttribute(graphic.querySelector("svg"),"viewBox","0 0 "+total+" 1");
    setInventoryAttribute(graphic.querySelector("rect"),"width",detected);
  }
  const count=details.querySelector("summary > span"),nextCount=String(items.length);
  if (count.textContent!==nextCount) count.textContent=nextCount;
  const list=details.querySelector("ul");
  if (list.children.length!==items.length || items.some((item,index)=>{
    const row=list.children[index];
    return row.firstElementChild.textContent!==item.label || row.lastElementChild.textContent!==inventoryStatus(item);
  })) list.innerHTML=inventoryRows(items);
}
export const guideSaveFailure="Rusty Stack couldn’t save this guide checkpoint. You can continue, but reopening may return to the last saved step.";
export const guideSaveRecovery="Guide progress is saved on this device again.";
export const hostGuideStorage=()=>'<p id="host-guide-storage" class="quiet">'+guideSaveFailure+'</p>';
export const overviewGuideStorage=notice=>'<p id="overview-guide-storage" class="quiet">'+esc(notice)+'</p>';

export function controlRoom({target,runtime,detail,tone,source,count,guideLabel,guideStep,guideTotal,guideFinished,guideTitle,
  guideStorageNotice="",showWelcome=false,welcomeDismissDisabled=false,native=false,inventory=noInventory(),activity=noActivity(),primaryMarkup,browseMarkup,refreshMarkup="",targetMarkup=""}) {
  const followActivity=overviewActivityAction(activity.route);
  return '<header class="page-head control-room-head"><div><p class="eyebrow"><span>01</span> / Workspace</p><h1 id="page-title">Control room</h1></div>'
    +'<div class="target-stamp"><span class="instrument-label">Execution target</span><strong id="signal-target" data-signal-target>'+esc(target)+'</strong></div></header>'
    +'<section class="signal-console" aria-labelledby="inventory-title"><div class="signal-context"><p class="instrument-label">Installation evidence</p>'
    +'<h2 id="inventory-title">Component inventory</h2><p class="inventory-reading" id="overview-inventory-reading">'+esc(inventory.label)+'</p>'
    +'<p class="quiet" id="overview-inventory-description">'+esc(inventory.detail)+'</p><div id="overview-inventory-items">'+inventoryEvidence(inventory)+'</div><div class="actions">'+primaryMarkup+browseMarkup+'</div></div>'
    +'<div class="connection-strip" role="group" aria-labelledby="overview-connection-label"><div class="connection-summary"><p class="instrument-label" id="overview-connection-label">Connection</p><p id="overview-runtime-state" class="'+esc(tone)+'">'+esc(runtime)+'</p></div>'
    +'<p id="overview-runtime-description" class="quiet">'+esc(detail)+'</p>'+(refreshMarkup?'<div class="actions">'+refreshMarkup+'</div>':'')
    +'<div id="session-target"'+(targetMarkup?' class="target-control"':'')+'>'+targetMarkup+'</div></div></section>'
    +'<div class="workspace-rack"><section class="receipt-rack" aria-labelledby="receipt-title"><div class="section-rule"><h2 id="receipt-title">Latest activity</h2><span>This session</span></div>'
    +'<div class="receipt-record"><span class="instrument-label" id="overview-activity-kicker">'+followActivity.kicker+'</span><h3 id="overview-activity-label">'+esc(activity.label)+'</h3><p id="overview-activity-detail" class="quiet">'+esc(activity.detail)+'</p><a class="text-action" id="overview-activity-link" href="'+followActivity.href+'">'+esc(followActivity.label)+'</a></div>'
    +'<div class="source-line"><span>'+esc(source)+'</span><strong id="overview-catalog-count">'+esc(count)+'</strong></div></section>'
    +'<section class="guide-checkpoint" aria-labelledby="checkpoint-title"><div class="section-rule"><h2 id="checkpoint-title">Setup checkpoint</h2><span id="session-guide-position">'+esc(guideFinished?"Guide complete":guideStep+" of "+guideTotal+" steps")+'</span></div>'
    +'<p class="instrument-label">Next lesson</p><h3 id="overview-guide-title">'+esc(guideFinished?"Verify what’s installed":guideTitle)+'</h3><a class="task-row" id="overview-guide-row" href="#guide" aria-labelledby="overview-guide-action" aria-describedby="session-guide-position'+(guideStorageNotice?' overview-guide-storage':'')+'"><strong id="overview-guide-action">'+esc(guideLabel)+'</strong><span class="task-detail" aria-hidden="true">'+esc(guideFinished?"Reopen":"Step "+guideStep+" of "+guideTotal)+'</span></a>'
    +(guideStorageNotice?overviewGuideStorage(guideStorageNotice):"")
    +'<p id="completed-guide-note" class="quiet"'+(guideFinished?'':' hidden')+'>Finishing the guide does not install the stack. <a href="#checks">Check this target</a> before drawing conclusions.</p></section></div>'
    +'<aside class="orientation" aria-label="New to Rusty Stack"'+(showWelcome?'':' hidden')+'><span class="orientation-code">FIRST RUN</span><p><strong>New to this stack?</strong> Learn what runs on this machine before installing anything.</p><a href="#guide">Start guided setup</a><button type="button" class="orientation-dismiss" '+(native?'data-native-action="pause-intro"':'data-action="pause-intro"')+(welcomeDismissDisabled?' disabled':'')+'>Not now</button></aside>';
}
