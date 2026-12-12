import {canRunChecks,checks,checkStatus,inferenceGateMessage,nativeCoreSetup,operation,quickCheckProgress} from "./presentation.mjs";

const streams = {output:"CLI output", diagnostics:"CLI diagnostics"};

export function createChecksView(view,route) {
  let mount = null;
  let generation = 0;
  let frameDiagnostics = null;
  let frameModule = null;

  async function loadFrameModule(id) {
    // An import cannot be canceled. Do not retain the departed mount or open
    // the panel on a later visit unless that visit independently requested it.
    const loaded = await (frameModule ??= import("./frame-diagnostics.mjs").catch(() => null));
    if (mount?.id !== id) return;
    if (!loaded) {
      mount.frameStatus.textContent = "Frame diagnostics could not load. Close and reopen Rusty Stack Desktop to try again. Other checks still work.";
      return;
    }
    const {frameSection,frameButton} = mount;
    const focusStart = document.hasFocus() && document.activeElement === frameButton;
    frameSection.removeEventListener("click",activateFrameDiagnostics);
    frameDiagnostics = loaded.createFrameDiagnostics(route);
    frameDiagnostics.mount(frameSection,{focusStart});
  }

  function activateFrameDiagnostics(event) {
    if (!event.isTrusted || !(event.target instanceof Element) || !mount || mount.frameLoadRequested
        || event.target.closest('button[data-frame-action="load"]') !== mount.frameButton) return;
    mount.frameLoadRequested = true;
    // Native disabled would remove keyboard focus while the local script loads.
    mount.frameButton.setAttribute("aria-disabled","true");
    mount.frameStatus.textContent = "Loading local frame diagnostics…";
    void loadFrameModule(mount.id);
  }
  view.addEventListener("toggle",event => {
    const disclosure = event.target;
    if (!mount?.result || !(disclosure instanceof HTMLDetailsElement)
        || !mount.operation.contains(disclosure)) return;
    const stream = disclosure.dataset.reportStream;
    if (!Object.hasOwn(streams,stream)) return;
    const text = disclosure.querySelector("pre");
    if (!disclosure.open) {
      text?.remove();
      return;
    }
    if (text) return;
    const pre = document.createElement("pre");
    pre.className = "output";
    pre.tabIndex = 0;
    pre.setAttribute("role","region");
    pre.setAttribute("aria-label",streams[stream]);
    // Defer both DOM work and a second copy of up to 128 KiB per stream.
    // The current result remains the only data source; never parse raw output.
    pre.textContent = mount.result[stream];
    disclosure.append(pre);
  },true);

  return {
    update(state,nativeView=null,setupChecks=false) {
      if (mount && mount.nativeView!==nativeView) {
        if (frameDiagnostics) frameDiagnostics.unmount();
        else mount.frameSection.removeEventListener("click",activateFrameDiagnostics);
        mount=null;
      }
      if (!mount) {
        view.innerHTML = nativeView ? nativeView.checksShell() : checks(state);
        const frameSection = view.querySelector("#frame-diagnostics");
        mount = {
          id:++generation,
          frameSection,nativeView,
          status:view.querySelector("#check-runtime"),
          inferenceGate:null,
          runtimeSetup:null, coreSetup:view.querySelector("#checks-core-workspace"),
          buttons:view.querySelectorAll("[data-check]"),
          operation:view.querySelector("#operation"),
          statusMarkup:"",
          job:null,
          result:null,
          progress:null
        };
        if (frameDiagnostics) frameDiagnostics.mount(frameSection);
        else {
          mount.frameButton = frameSection.querySelector('[data-frame-action="load"]');
          mount.frameStatus = frameSection.querySelector("#frame-load-status");
          frameSection.addEventListener("click",activateFrameDiagnostics);
        }
      }
      if (nativeView) { nativeView.mount("checks"); return; }
      if(mount.coreSetup&&mount.coreSetup.hidden===nativeCoreSetup(state))mount.coreSetup.hidden=!nativeCoreSetup(state);
      const status = checkStatus(state);
      if (mount.statusMarkup !== status) {
        mount.status.innerHTML = status;
        mount.statusMarkup = status;
      }
      const gateMessage=inferenceGateMessage(state);
      if(gateMessage) {
        if(!mount.inferenceGate) {
          mount.inferenceGate=document.createElement("p");
          mount.inferenceGate.id="checks-inference-gate";
          mount.inferenceGate.className="quiet";
          mount.status.after(mount.inferenceGate);
        }
        if(mount.inferenceGate.textContent!==gateMessage)mount.inferenceGate.textContent=gateMessage;
      } else if(mount.inferenceGate) {
        mount.inferenceGate.remove();mount.inferenceGate=null;
      }
      if(setupChecks&&!mount.runtimeSetup){
        const panel=document.createElement("section");
        panel.id="checks-runtime-setup";panel.className="spaced-banner";
        panel.setAttribute("aria-label","Resume inference setup");
        panel.innerHTML='<p class="quiet">Your model choice is kept for this visit. These checks report what the CLI saw; they do not verify the pinned inference files.</p>'
          +'<a class="button secondary" id="checks-runtime-return" href="#services">Return to Inference services</a>';
        mount.status.after(panel);
        mount.runtimeSetup=panel;
      }else if(!setupChecks&&mount.runtimeSetup){
        mount.runtimeSetup.remove();mount.runtimeSetup=null;
      }
      const disabled = !canRunChecks(state);
      for (const button of mount.buttons) {
        if (button.disabled !== disabled) button.disabled = disabled;
      }
      let focusedResult=null;
      // Build the in-flight shell once; keep the focused Cancel action mounted
      // across acknowledgement and retry, without touching an expanded result.
      if (mount.job!==state.job||mount.result!==state.result) {
        const focusWasInJob=mount.job&&mount.operation.contains(document.activeElement);
        mount.operation.innerHTML=operation(state);
        mount.job=state.job;
        mount.result=state.result;
        const cancel=state.job?mount.operation.querySelector('[data-action="cancel"]'):null;
        mount.progress=cancel?{cancel,label:cancel.querySelector("span"),detail:mount.operation.querySelector("#quick-check-detail")}:null;
        if (focusWasInJob&&state.result) focusedResult=mount.operation.querySelector("#operation-title");
      }
      if (mount.progress) {
        const {pending,label,detail}=quickCheckProgress(state.job);
        const fields=mount.progress, disabled=String(pending);
        if (fields.cancel.getAttribute("aria-disabled")!==disabled) fields.cancel.setAttribute("aria-disabled",disabled);
        if (fields.label.textContent!==label) fields.label.textContent=label;
        if (fields.detail.textContent!==detail) fields.detail.textContent=detail;
      }
      return focusedResult;
    },
    reset() {
      if (!mount) return;
      if (frameDiagnostics) frameDiagnostics.unmount();
      else mount.frameSection.removeEventListener("click",activateFrameDiagnostics);
      mount = null;
    },
    routeArrived(from,to,viewFocused) {
      frameDiagnostics?.routeArrived(from,to,viewFocused);
    }
  };
}
