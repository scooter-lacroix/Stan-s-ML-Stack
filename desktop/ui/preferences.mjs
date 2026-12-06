import {esc} from "./text.mjs";
import {chapter} from "./workbench.mjs";

export const preferencesKey="rusty-stack.desktop-preferences.v1";
const CHECKS=Object.freeze({core:"Core checks",enhanced:"Enhanced runtime verification",build:"Find rebuild candidates (does not rebuild)"});
const BENCHMARKS=Object.freeze({"gpu-capability":"GPU capability","memory-bandwidth":"Memory bandwidth","tensor-core":"Tensor core","gemm":"GEMM"});
const MOTIONS=Object.freeze({system:"Follow system",reduced:"Reduce motion"});
const WRAP=Object.freeze({wrapped:"Wrap long lines",scroll:"Keep each line intact; scroll sideways"});
const TARGETS=Object.freeze({native:"Windows (this PC)",wsl2:"Existing WSL 2"});
const SCOPES=Object.freeze({linux:"This Linux machine","flatpak-host":"Linux host",wsl2:"Default WSL 2 distribution","windows-native":"This Windows PC"});
const CLI_SCOPES=Object.freeze(["linux","flatpak-host","wsl2"]);
const BASE_PLAN=Object.freeze({verifyMode:"core",benchmarkName:"gpu-capability",installTarget:Object.freeze({kind:"managedGlobal"})});
const KEYS=["version","motion","reportWrap","plans"];
export const scopeFor=(platform,sandbox,target)=>platform==="windows"?(target==="wsl2"?"wsl2":"windows-native"):
  platform==="linux"?(sandbox==="flatpak"?"flatpak-host":"linux"):null;
export const validEnvironmentName=name=>typeof name==="string"&&name.length<=64&&/^[a-zA-Z0-9]/.test(name)
  &&!/[^a-zA-Z0-9_-]/.test(name)&&name.toLowerCase()!=="global";
const record=value=>value!==null&&typeof value==="object"&&!Array.isArray(value);
const exact=(value,keys)=>record(value)&&Object.keys(value).length===keys.length&&keys.every(key=>Object.hasOwn(value,key));
const has=(map,value)=>typeof value==="string"&&Object.hasOwn(map,value);
const defaultPreferences=()=>({version:1,motion:"system",reportWrap:"wrapped",plans:{}});
const snapshot=value=>structuredClone(value);
function installTarget(value) {
  if (exact(value,["kind"])&&value.kind==="managedGlobal") return {kind:"managedGlobal"};
  if (exact(value,["kind","name"])&&value.kind==="named"&&validEnvironmentName(value.name)) return {kind:"named",name:value.name};
  return null;
}
function plan(value) {
  if (!exact(value,["verifyMode","benchmarkName","installTarget"])||!has(CHECKS,value.verifyMode)||!has(BENCHMARKS,value.benchmarkName)) return null;
  const target=installTarget(value.installTarget);
  return target?{verifyMode:value.verifyMode,benchmarkName:value.benchmarkName,installTarget:target}:null;
}
export function decodePreferences(raw) {
  if (typeof raw!=="string"||!raw||raw.length>2048) return null;
  try {
    const value=JSON.parse(raw);
    if (!exact(value,KEYS)||value.version!==1||!has(MOTIONS,value.motion)||!has(WRAP,value.reportWrap)||!record(value.plans)) return null;
    const plans={};
    for (const scope of Object.keys(value.plans)) {
      if (!CLI_SCOPES.includes(scope)) return null;
      const entry=plan(value.plans[scope]);
      if (!entry) return null;
      plans[scope]=entry;
    }
    return {version:1,motion:value.motion,reportWrap:value.reportWrap,plans};
  } catch { return null; }
}
const defaultStorage={
  getItem:key=>globalThis.localStorage.getItem(key),
  setItem:(key,value)=>globalThis.localStorage.setItem(key,value),
};
function optionList(options,current) {
  return Object.entries(options).map(([value,label])=>'<option value="'+esc(value)+'"'+(value===current?' selected':'')+'>'+esc(label)+'</option>').join("");
}
function select(field,label,copy,value,options,disabled=false) {
  return '<div class="preferences-field"><label for="pref-'+field+'">'+esc(label)+'</label>'
    +'<p id="pref-'+field+'-hint">'+esc(copy)+'</p><select id="pref-'+field+'" data-preference-field="'+field+'" aria-describedby="pref-'+field+'-hint"'+(disabled?' disabled':'')+'>'
    +optionList(options,value)+'</select></div>';
}
const environmentField=(visible,value)=>'<form class="preferences-field" data-preference-environment'+(visible?'':' hidden')+'>'
  +'<label for="pref-environment">Default environment name</label>'
  +'<p id="pref-environment-hint">Use letters, digits, underscores or dashes. Start with a letter or digit. The name global is reserved. The saved default stays in use until you choose Apply. This does not check whether the name exists.</p>'
  +'<input id="pref-environment" aria-describedby="pref-environment-hint" inputmode="text" maxlength="64" required value="'+esc(value)+'">'
  +'<button class="button secondary" id="pref-environment-apply" type="submit">Apply environment</button></form>';
const editableEnvironment=(context,scope)=>CLI_SCOPES.includes(scope)&&context.cli?.install===true;
const action=(label,verb,kind="ghost")=>'<button type="button" class="button '+kind+'" data-preference-action="'+verb+'">'+esc(label)+'</button>';
const headings=(title,body)=>'<div class="preferences-copy"><h2>'+esc(title)+'</h2><p>'+esc(body)+'</p></div>';
const group=(title,body,contents)=>'<section class="surface preferences-group">'+headings(title,body)+'<div class="preferences-fields">'+contents+'</div></section>';

/**
 * UI-only preference state. Host adapters own the existing permission/target
 * checks and guide state; this module never invokes a command on its own.
 * getContext(): {platform,sandbox,target,canChangeTarget,cli?:{verify,benchmark,install}}
 * getGuide(scope): {step,skipped,finished} | null.
 * resetGuide/restoreGuide return "saved", "sessionOnly", or "refused".
 */
export function createPreferences({storage=defaultStorage,root=document.documentElement,announce=()=>{},
  getContext=()=>({}),setRuntimeTarget=()=>false,getGuide=()=>null,
  resetGuide=()=>"refused",restoreGuide=()=>"refused",openGuide=()=>false}={}) {
  let preferences=defaultPreferences(),persistence="",undo=null,review=null,guideNotice=null;
  let mounted=null,currentMarkup="",environmentScope=null;
  // A pending named choice belongs to this visit and scope, not to defaults or storage.
  let environmentDraft=null;
  try {
    const raw=storage.getItem(preferencesKey);
    if (raw!==null && raw!==undefined) {
      const saved=decodePreferences(raw);
      if (saved) preferences=saved;
      else persistence="Saved preferences could not be read. Defaults are in use.";
    }
  } catch { persistence="Preference storage is unavailable; changes may last only for this session."; }
  function applyPresentation() {
    root.dataset.preferenceMotion=preferences.motion;
    root.dataset.preferenceReportWrap=preferences.reportWrap;
  }
  applyPresentation();
  function defaultsFor(scope) { return snapshot(CLI_SCOPES.includes(scope)?preferences.plans[scope]??BASE_PLAN:BASE_PLAN); }
  function write(next,message,remember=true) {
    if (remember) undo={kind:"preferences",previous:preferences};
    if (environmentDraft) {
      const {scope}=environmentDraft;
      const before=preferences.plans[scope]?.installTarget??BASE_PLAN.installTarget;
      const after=next.plans[scope]?.installTarget??BASE_PLAN.installTarget;
      if (before.kind!==after.kind||before.name!==after.name) environmentDraft=null;
    }
    preferences=next;
    applyPresentation();
    try {
      storage.setItem(preferencesKey,JSON.stringify(next));
      persistence="Changes are saved on this device.";
    } catch { persistence="Storage unavailable. Your changes apply for this session only."; }
    announce(message+" "+persistence);
  }
  function reportGuide(scope,message) {
    // Keep guide storage separate from app preference storage. The shared
    // announcer speaks once; this plain paragraph remains available to read.
    guideNotice={scope,message};
    announce(message);
  }
  function currentContext() {
    const context=getContext()||{};
    return {context,scope:scopeFor(context.platform,context.sandbox,context.target)};
  }
  function markup(context,scope) {
    const targetText=SCOPES[scope]??"No runtime target detected";
    const guide=getGuide(scope);
    const canUndo=undo&&(undo.kind==="preferences"||undo.scope===scope);
    const defaults=defaultsFor(scope);
    const starting='Defaults prefill the next review. They do not start a check, a benchmark or an installation.';
    const blocks=[
      group("Appearance","Adjust presentation only; operating-system accessibility protections still apply.",
        select("motion","Motion","Reduced turns off nonessential interface movement.",preferences.motion,MOTIONS)
        +select("report-wrap","CLI report text","Affects raw CLI output and diagnostics, not JSON or file contents.",preferences.reportWrap,WRAP)),
      group("Execution target",context.platform==="windows"?"Choose the runtime for new operations. Switching does not move software or change your system.":scope==="flatpak-host"?"Tools run on the Linux host, outside the app sandbox.":scope==="linux"?"Tools run under your account on this Linux machine.":"Connect the runtime to see where tools will run.",
        context.platform==="windows"?select("target","Runtime target","Choose the Windows setup or your existing default WSL 2 distribution.",
          context.target==="wsl2"?"wsl2":"native",TARGETS,!context.canChangeTarget):'<p class="preferences-value">'+esc(targetText)+'</p>'),
    ];
    const cli=context.cli;
    if (CLI_SCOPES.includes(scope)&&cli&&(cli.verify||cli.benchmark||cli.install)) {
      const named=defaults.installTarget.kind==="named";
      const editNamed=named||environmentDraft!==null;
      blocks.push(group("Next operation defaults",starting,
        (cli.verify?select("verify-mode","Verification mode","Core is the existing baseline. Enhanced examines more runtime details.",
          defaults.verifyMode,CHECKS):"")
        +(cli.benchmark?select("benchmark","Benchmark to preselect","This benchmark is preselected in System checks. It starts only when you choose Run benchmark.",
          defaults.benchmarkName,BENCHMARKS):"")
        +(editableEnvironment(context,scope)?select("install-kind","Install environment","Managed global is the existing CLI scope. Named environments are selected by name, not by path.",
          editNamed?"named":"managedGlobal",{managedGlobal:"Managed global",named:"Named environment"})
          +environmentField(editNamed,named?defaults.installTarget.name:""):"")));
    }
    if (guide) {
      const guideStatus=guide.finished?"Guide completed.":guide.skipped?"Paused at step "+(guide.step+1)+".":"Step "+(guide.step+1)+".";
      blocks.push(group("Guided setup","Guide progress is separate from installation and belongs to the current target.",
        '<p class="preferences-value">'+esc(guide.finished?"Ready to reopen the completed guide.":guideStatus)+'</p>'
        +(guideNotice?'<p id="pref-guide-notice">'+esc(guideNotice.message)+'</p>':"")+'<div class="actions">'
        +action(guide.finished?"Reopen guide":"Resume guide","open-guide")+action("Restart this guide","review-guide")+'</div>'));
    }
    blocks.push(group("Reset preferences","Restore this app’s appearance and future operation defaults only. Your selected runtime, guide progress, files and installed tools stay unchanged.",
      '<div class="actions">'+action("Review reset","review-reset")+ (canUndo?action("Undo "+(undo.kind==="guide"?"guide restart":"last preference change"),"undo"):"")+'</div>'));
    if (review) {
      const isGuide=review.kind==="guide";
      blocks.push('<section class="surface preferences-review" aria-labelledby="pref-review-title" tabindex="-1">'
        +'<h2 id="pref-review-title">'+(isGuide?"Restart guided setup?":"Restore app preferences?")+'</h2><p>'
        +(isGuide?'Only guide progress for '+esc(SCOPES[review.scope])+ ' will be reset. No software changes.':'Only appearance and next operation defaults will be reset.')
        +'</p><div class="actions">'+action("Cancel","cancel")+action(isGuide?"Restart guide":"Restore defaults","confirm","primary")+'</div></section>');
    }
    return chapter("05","Workspace controls","Preferences","Choose how the workbench behaves on this device.")
      +'<div class="preferences-layout">'+blocks.join("")+'</div><p class="preferences-status" role="status">'+esc(persistence)+'</p>';
  }
  function identify(node) {
    if (!mounted?.contains(node)) return null;
    if (node.id==="pref-environment") return {id:node.id,value:node.value,
      selection:[node.selectionStart,node.selectionEnd,node.selectionDirection]};
    if (node.id==="pref-environment-apply") return {id:node.id};
    if (node.dataset.preferenceField) return {field:node.dataset.preferenceField};
    if (node.dataset.preferenceAction) return {action:node.dataset.preferenceAction};
    return null;
  }
  function restoreFocus(previous) {
    if (!previous) return;
    const selector=previous.id?'#'+previous.id:previous.field?'[data-preference-field="'+previous.field+'"]':'[data-preference-action="'+previous.action+'"]';
    const node=mounted?.querySelector(selector);
    if (!node||node.disabled||node.closest("[hidden]")) return;
    node.focus({preventScroll:true});
    if (previous.selection&&node.value===previous.value) node.setSelectionRange(...previous.selection);
  }
  function render(next=mounted) {
    if (!next) return;
    const {context,scope}=currentContext();
    if (guideNotice?.scope!==scope) guideNotice=null;
    const priorEnvironmentScope=environmentScope;
    environmentScope=editableEnvironment(context,scope)?scope:null;
    if (environmentDraft?.scope!==environmentScope) environmentDraft=null;
    const html=markup(context,scope);
    if (mounted===next&&next.firstElementChild&&html===currentMarkup) return;
    const focus=identify(document.activeElement);
    mounted=next;
    mounted.innerHTML=currentMarkup=html;
    if (environmentDraft) mounted.querySelector("#pref-environment").value=environmentDraft.value;
    if (!focus?.id||priorEnvironmentScope===environmentScope) restoreFocus(focus);
  }
  function editPlan(scope,field,value,message) {
    const updated={...defaultsFor(scope),[field]:value};
    if (!CLI_SCOPES.includes(scope)||!plan(updated)) return;
    write({...preferences,plans:{...preferences.plans,[scope]:updated}},message);
  }
  function change(field,value) {
    const {context,scope}=currentContext();
    if (field==="motion"&&has(MOTIONS,value)&&value!==preferences.motion) write({...preferences,motion:value},"Motion preference applied.");
    if (field==="report-wrap"&&has(WRAP,value)&&value!==preferences.reportWrap) write({...preferences,reportWrap:value},"Report text preference applied.");
    if (field==="target"&&context.platform==="windows"&&has(TARGETS,value)&&value!==context.target) {
      if (!context.canChangeTarget||!setRuntimeTarget(value)) {
        announce("Finish or cancel the current operation before changing target.");
        currentMarkup=""; // Reconcile the native select with the effective target.
      }
    }
    if (field==="verify-mode"&&context.cli?.verify&&has(CHECKS,value)) editPlan(scope,"verifyMode",value,"Verification default applied.");
    if (field==="benchmark"&&context.cli?.benchmark&&has(BENCHMARKS,value)) editPlan(scope,"benchmarkName",value,"Benchmark default applied.");
    if (field==="install-kind"&&scope===environmentScope&&editableEnvironment(context,scope)) {
      const target=defaultsFor(scope).installTarget;
      if (value==="managedGlobal") {
        environmentDraft=null;
        if (target.kind!=="managedGlobal") editPlan(scope,"installTarget",{kind:"managedGlobal"},"Install default applied.");
      } else if (value==="named") {
        environmentDraft??={scope,value:target.name??""};
        render();
        mounted.querySelector("#pref-environment").focus();
        return;
      }
    }
    render();
  }
  function perform(verb) {
    const {scope}=currentContext();
    if (verb==="open-guide"&&getGuide(scope)) { openGuide(scope); return; }
    if (verb==="review-reset"||verb==="review-guide") {
      if (verb==="review-guide"&&!getGuide(scope)) return;
      review={kind:verb==="review-guide"?"guide":"preferences",scope,origin:verb};
      render();
      mounted.querySelector('[data-preference-action="cancel"]').focus();
      return;
    }
    if ((verb==="confirm"||verb==="cancel")&&review) {
      const reviewed=review;
      review=null;
      if (verb==="confirm") {
        if (reviewed.kind==="preferences") {
          environmentDraft=null;
          write(defaultPreferences(),"Default app preferences restored.");
        }
        else {
          const prior=reviewed.scope===scope?getGuide(scope):null;
          const result=prior?resetGuide(scope):"refused";
          if (result==="saved"||result==="sessionOnly") {
            undo={kind:"guide",scope,previous:snapshot(prior)};
            reportGuide(scope,result==="saved"?"This guide was reset to step one and saved on this device."
              :"This guide was reset to step one for this session only. Reopening Rusty Stack may return to the last saved step.");
          } else reportGuide(scope,"The guide could not be reset. Review the current guide again.");
        }
      }
      render();
      restoreFocus({action:reviewed.origin});
      return;
    }
    if (verb==="undo"&&undo&&(undo.kind==="preferences"||undo.scope===scope)) {
      const previous=undo;
      if (previous.kind==="guide") {
        const result=restoreGuide(previous.scope,snapshot(previous.previous));
        if (result!=="saved"&&result!=="sessionOnly") {
          reportGuide(scope,"Unable to restore guide progress. Nothing else was changed.");
          render();
          return;
        }
        reportGuide(scope,result==="saved"?"Previous guide progress was restored and saved on this device."
          :"Previous guide progress was restored for this session. Rusty Stack could not save the restore.");
      } else write(previous.previous,"Previous app preferences restored.",false);
      undo=null;
      render();
      restoreFocus({action:previous.kind==="guide"?"review-guide":"review-reset"});
    }
  }
  function handle(event) {
    if (!event.isTrusted||!mounted||!(event.target instanceof Element)||!mounted.contains(event.target)) return false;
    if (event.type==="keydown"&&event.key==="Escape"&&review) {
      event.preventDefault(); perform("cancel"); return true;
    }
    if (event.type==="change"&&event.target.matches("select[data-preference-field]")) {
      change(event.target.dataset.preferenceField,event.target.value); return true;
    }
    if (event.type==="submit"&&event.target.matches("[data-preference-environment]")) {
      event.preventDefault();
      const {scope,context}=currentContext();
      if (scope!==environmentScope||!editableEnvironment(context,scope)||event.target.hidden) return true;
      const input=event.target.querySelector("input");
      if (!validEnvironmentName(input.value)) {
        input.setCustomValidity("Start with a letter or digit; use only letters, digits, underscores or dashes. The name global is reserved.");
        input.reportValidity();
        return true;
      }
      environmentDraft=null;
      editPlan(scope,"installTarget",{kind:"named",name:input.value},"Named environment default applied.");
      render();
      return true;
    }
    if (event.type==="input"&&event.target.id==="pref-environment") {
      event.target.setCustomValidity("");
      const {context,scope}=currentContext();
      if (scope===environmentScope&&editableEnvironment(context,scope)&&!event.target.form.hidden) {
        environmentDraft={scope,value:event.target.value};
      }
      return true;
    }
    const button=event.target.closest("button[data-preference-action]");
    if (event.type==="click"&&button&&!button.disabled) { perform(button.dataset.preferenceAction); return true; }
    return false;
  }
  return {mount:render,handle,unmount(){mounted=null;currentMarkup="";review=null;guideNotice=null;environmentDraft=null;environmentScope=null;},defaultsFor,snapshot:()=>snapshot(preferences)};
}
