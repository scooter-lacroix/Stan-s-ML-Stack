// Shared shortcut review for guided setup and the component index. The
// backend resolves both command and target; the exact pair is retained from
// review to acceptance. A terminal acknowledgement is not operation success.
import {esc} from "./text.mjs";
import {icon} from "./presentation.mjs";
import {validatedPlan} from "./host-plan.mjs";
import {manualInstallHelp} from "./advanced-install.mjs";
const titles={setup:"Set up the CLI in a terminal",install:"Start the stack installer",update:"Review updates in a terminal"};
const errorText=(err,fallback)=>typeof err==="string" && err.trim()?err:typeof err?.message==="string"&&err.message.trim()?err.message:fallback;
export function createTerminalReview({state,view,modal,invoke,announce,render,canLaunch,scopeName,scope,reviewHost=()=>{},receiptCurrent=()=>true,focusIdentity,refocus,channel,installTarget,liveRoute=()=>state.view}) {
  let routeGeneration=0;
  function ownsRoute(ticket) {
    return ticket.routeGeneration===routeGeneration && ticket.route===state.view && ticket.route===liveRoute() && ticket.scope===scope();
  }
  function retire(ticket) {
    if (state.handoff!==ticket) return;
    state.handoff=null;
    if (modal.open) modal.close();
  }
  function leaveRoute() {
    routeGeneration++;
    // Retire only the modal, not an already admitted request or its receipt.
    if (state.handoff) retire(state.handoff);
  }
  function close() { if (state.handoff && !state.launching && modal.open) modal.close(); }
  function fail(err) {
    const node=modal.querySelector("#terminal-error");
    node.hidden=false;
    node.textContent=errorText(err,"The terminal could not start. No completion is confirmed.");
  }
  function active(ticket) { return state.handoff===ticket && modal.open && ownsRoute(ticket); }
  async function open(action,components,origin) {
    if (!Object.hasOwn(titles,action) || !canLaunch(state,action) || state.handoff || modal.open ||
        state.view!==liveRoute() || !view.contains(origin) || origin.disabled) return;
    const request=action==="setup"?{kind:action}:action==="install"?{kind:action,target:installTarget()}:{kind:action,components};
    const ticket={request,action,evidence:state.evidenceRevision,scope:scope(),origin,route:state.view,routeGeneration,focus:focusIdentity(origin),plan:null};
    state.handoff=ticket;
    modal.innerHTML='<div class="terminal-review"><p class="instrument-label">Terminal handoff</p><h2 id="dialog-title">'+esc(titles[action])
      +'</h2><p id="dialog-body">Review the destination and command before opening your terminal. Opening a window does not confirm that the work finished.</p>'
      +'<div id="terminal-plan" role="status">Checking the selected target…</div><p id="terminal-error" class="quiet" role="alert" hidden></p>'
      +'<div class="actions"><button type="button" class="button ghost" data-dialog="close" autofocus>Cancel</button>'
      +'<button type="button" class="button primary" data-dialog="launch" hidden disabled>'+icon("terminal")+'Open terminal</button></div></div>';
    modal.showModal();
    modal.querySelector('[data-dialog="close"]').focus({preventScroll:true});
    try {
      const data=validatedPlan(request,await invoke("preview_host_action",{request}),ticket.scope);
      if (!active(ticket)) return;
      reviewHost(data.target,ticket.evidence);
      ticket.plan=data;
      const manual=data.disposition==="manualOnly";
      const launch=modal.querySelector('[data-dialog="launch"]');
      const allowTerminal=!manual && canLaunch(state,action,{review:false});
      const dest=data.target?.kind==="wsl2"?"WSL 2 / "+data.target.distribution:manual&&ticket.scope==="wsl2"?"Choose and verify the WSL distribution in your own terminal":scopeName(state);
      if (!allowTerminal) {
        modal.querySelector("#dialog-body").textContent=manual ? "Desktop will not start this installation. Review the manual command and its destination."
          : "Terminal handoff is unavailable. Review the command and run it yourself in the selected environment.";
        modal.querySelector('[data-dialog="close"]').textContent="Close";
      }
      modal.querySelector("#terminal-plan").innerHTML='<p class="review-destination"><strong>Target</strong> '+esc(dest)+'</p>'
        +'<pre class="output" tabindex="0" role="region" aria-label="Command"><code>'+data.commands.map(esc).join("\n")+'</code></pre>'
        +'<ul class="review-effects">'+[...data.effects,...data.cautions].map(note=>'<li>'+esc(note)+'</li>').join("")+'</ul>'
        +(manual?manualInstallHelp(request):"");
      launch.hidden=launch.disabled=!allowTerminal;
    } catch (err) { if (active(ticket)) fail(err); }
  }
  async function launch() {
    const ticket=state.handoff;
    if (ticket?.plan?.disposition!=="terminal" || !active(ticket) || !canLaunch(state,ticket.action,{review:false})) return;
    const launch=modal.querySelector('[data-dialog="launch"]'),cancel=modal.querySelector('[data-dialog="close"]');
    try {reviewHost(ticket.plan.target,ticket.evidence);} catch(error) {ticket.plan=null;launch.hidden=launch.disabled=true;fail(error);return;}
    state.launching=true;launch.disabled=cancel.disabled=true;launch.textContent="Requesting terminal…";
    modal.querySelector("#terminal-error").hidden=true;
    const target=ticket.plan.target,evidence=state.evidenceRevision;
    let receipt,accepted=false,early=false,earlyOutcome;
    const settle=outcome=>{
      if (state.terminalReceipt!==receipt) return;
      if (!accepted) {early=true;earlyOutcome=outcome;return;}
      state.terminalReceipt=null;
      if (outcome?.detail && receiptCurrent(target,evidence)) {
        state.notice={title:"Terminal launcher reported a problem",detail:outcome.detail,error:true};
        announce(state.notice.title+".");
      }
      const restore=ownsRoute(ticket)&&document.activeElement===view;
      render();
      if (restore) refocus(ticket.focus);
    };
    try {
      receipt=channel();
      receipt.onmessage=settle;state.terminalReceipt=receipt;
      await invoke("open_host_terminal",{request:ticket.request,confirmed:true,target,receipt});
    } catch (err) {
      if (state.terminalReceipt===receipt) state.terminalReceipt=null;
      state.launching=false;
      if (active(ticket)) {
        fail(err);cancel.disabled=false;
        // An old approval cannot be reused, even for a transient failure.
        ticket.plan=null;launch.disabled=true;
        launch.textContent="Review again to retry";cancel.focus();
      } else {
        retire(ticket);
        const title="Terminal launch could not be confirmed";
        if (receiptCurrent(target,evidence)) {
          const reason=errorText(err,"Review the plan again before trying to open another terminal.");
          const detail=reason.length>1024?reason.slice(0,1024)+"…":reason;
          state.notice={title,detail,error:true,alert:false};
        }
        announce(title+".");
        render();
      }
      return;
    }
    state.launching=false;accepted=true;
    if (receiptCurrent(target,evidence)) state.notice={title:"Terminal launch requested",detail:"Follow the prompts in the terminal if a window opens. Use System checks afterward to verify the result."};
    if (active(ticket)) modal.close();
    else retire(ticket);
    if (!earlyOutcome?.detail) announce("Terminal launch requested.");
    if (early) settle(earlyOutcome); else render();
  }
  modal.addEventListener("cancel",event=>{if (state.handoff && state.launching) event.preventDefault();});
  modal.addEventListener("close",()=>{
    const ticket=state.handoff;
    if (!ticket || modal.open) return;
    state.handoff=null;
    if (!ownsRoute(ticket)) return;
    const node=document.activeElement;
    if (node!==document.body && node!==view && !modal.contains(node)) return;
    if (ticket.origin.isConnected && !ticket.origin.disabled) ticket.origin.focus({preventScroll:true});
    else if (ticket.focus) refocus(ticket.focus); else view.focus({preventScroll:true});
  });
  return {open,launch,close,leaveRoute};
}
