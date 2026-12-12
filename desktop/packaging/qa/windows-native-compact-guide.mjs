// Only a bounded scalar projection may enter the ordinary Windows QA artifact.
const dimensions = Object.freeze({width:600,height:480});
const stages = new Set(["open-guide","first-step","compact-controls","client-geometry",
  "native-target-selection","trusted-step-selection","complete"]);
const pauseResumeFailureStages = new Set(["pause-control","pause-activation","workspace-route",
  "checkpoint-scope","resume-link","resume-activation","resumed-lesson"]);
const controls = ["title","body","stepPicker","executionTarget","continueButton"];
const pauseActivationPhases = new Set(["foreground-check","request-focus","observe-focus","dispatch-enter"]);
const resumeLinkLookups = new Set(["zero","one","ambiguous","unknown"]);

function resumeLinkEvidence(value) {
  const {lookup,eligibility}=value??{};
  if (!resumeLinkLookups.has(lookup) ||
      (eligibility!=="unknown" && (lookup!=="one" || !["disabled","not-focusable"].includes(eligibility)))) {
    return {lookup:"unknown",eligibility:"unknown"};
  }
  return {lookup,eligibility};
}
const integer = value => Number.isSafeInteger(value) && value>=0 && value<=32_768;

export function isCompactGuideClient(sample,ownerPid) {
  return sample?.identity?.pid===ownerPid && sample.identity.title==="Rusty Stack" &&
    /^0x[0-9A-F]+$/i.test(sample.identity.hwnd) && sample.withinWorkArea===true &&
    integer(sample.clientWidth) && integer(sample.clientHeight) && integer(sample.dpi) && sample.dpi>0 &&
    Math.abs(sample.clientWidth*96/sample.dpi-dimensions.width)<=4 &&
    Math.abs(sample.clientHeight*96/sample.dpi-dimensions.height)<=4;
}

export function compactGuideEvidence(raw,before,after,ownerPid,layout) {
  const result={schema:1,status:"unverified",stage:"resize-or-owned-geometry",
    nativeClient:null,controls:null,stepSelectedByKeyboard:false,
    pauseResume:"not-attempted",pauseResumeStage:"not-attempted",cssLayoutViewport:null};
  if (!isCompactGuideClient(before,ownerPid) || !isCompactGuideClient(after,ownerPid) ||
      before.identity.hwnd!==after.identity.hwnd ||
      !["clientX","clientY","clientWidth","clientHeight","dpi"].every(key=>Number.isSafeInteger(before[key])&&before[key]===after[key])) {
    return result;
  }
  result.nativeClient={physicalWidth:before.clientWidth,physicalHeight:before.clientHeight,dpi:before.dpi,
    widthDip:Math.round(before.clientWidth*9600/before.dpi)/100,heightDip:Math.round(before.clientHeight*9600/before.dpi)/100};
  result.stage="owned-uia-unavailable";
  if (raw?.schema!==1 || raw.route!=="CompactGuide" || !stages.has(raw.stage)) return result;
  if (raw.status==="unverified" && raw.stage!=="complete") {
    result.stage=raw.stage;
    return result;
  }
  result.stage="invalid-uia-receipt";
  if (raw.viewport?.width!==before.clientWidth || raw.viewport.height!==before.clientHeight || raw.viewport.dpi!==before.dpi) return result;
  if (raw.status==="observed-clipping" && raw.stage==="client-geometry" && controls.includes(raw.clippedControl)) {
    result.status="observed-clipping";
    result.stage=raw.stage;
    result.clippedControl=raw.clippedControl;
    return result;
  }
  if (raw.status!=="verified-native-client" || raw.stage!=="complete" ||
      raw.stepNavigation!==true || !["SelectionPattern","ValuePattern"].includes(raw.targetSelection) ||
      !["verified","unverified"].includes(raw.pauseResume)) return result;
  const boxes={};
  for (const name of controls) {
    const {left,top,right,bottom}=raw.controls?.[name]??{};
    if (![left,top,right,bottom].every(integer) || left>=right || top>=bottom ||
        right>before.clientWidth || bottom>before.clientHeight) return result;
    boxes[name]={left,top,right,bottom};
  }
  result.status="verified-native-client";
  result.stage="complete";
  result.controls=boxes;
  result.targetSelection=raw.targetSelection;
  result.stepSelectedByKeyboard=true;
  // An unsupported or inconsistent optional witness does not erase real
  // compact geometry and step navigation, or become a positive resume result.
  if (raw.pauseResume==="verified" && raw.pauseResumeStage==="complete") {
    result.pauseResume="verified";
    result.pauseResumeStage="complete";
  } else {
    result.pauseResume="unverified";
    result.pauseResumeStage=raw.pauseResume==="unverified" && pauseResumeFailureStages.has(raw.pauseResumeStage)
      ? raw.pauseResumeStage : "invalid-uia-receipt";
    if (result.pauseResumeStage==="pause-activation" && pauseActivationPhases.has(raw.pauseActivationPhase)) {
      result.pauseActivationPhase=raw.pauseActivationPhase;
    }
    if (result.pauseResumeStage==="resume-link") {
      result.pauseResumeLink=resumeLinkEvidence(raw.pauseResumeLink);
    }
  }
  // Keep CDP's actual value distinct from window DIPs; a scrollbar can make
  // these dimensions differ. No page evaluation, emulation or CSS claim if absent.
  if (integer(layout?.clientWidth) && layout.clientWidth>0 && integer(layout?.clientHeight) && layout.clientHeight>0) {
    result.cssLayoutViewport={width:layout.clientWidth,height:layout.clientHeight,
      near600By480:Math.abs(layout.clientWidth-dimensions.width)<=4 && Math.abs(layout.clientHeight-dimensions.height)<=4};
  }
  return result;
}
