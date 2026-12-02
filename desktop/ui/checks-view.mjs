import {canRunChecks,checks,checkStatus,operation} from "./presentation.mjs";

const streams = {output:"CLI output", diagnostics:"CLI diagnostics"};

export function createChecksView(view,frameDiagnostics) {
  let mount = null;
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
    update(state) {
      if (!mount) {
        view.innerHTML = checks(state);
        mount = {
          status:view.querySelector("#check-runtime"),
          buttons:view.querySelectorAll("[data-check]"),
          operation:view.querySelector("#operation"),
          statusMarkup:"",
          operationMarkup:"",
          job:null,
          result:null
        };
        frameDiagnostics.mount(view.querySelector("#frame-diagnostics"));
      }
      const status = checkStatus(state);
      if (mount.statusMarkup !== status) {
        mount.status.innerHTML = status;
        mount.statusMarkup = status;
      }
      const disabled = !canRunChecks(state);
      for (const button of mount.buttons) {
        if (button.disabled !== disabled) button.disabled = disabled;
      }
      // A job can mutate its cancellation state in place; a settled result
      // is immutable and need not allocate its summary again on status updates.
      if (state.job || mount.job !== state.job || mount.result !== state.result) {
        const markup = operation(state);
        if (mount.operationMarkup !== markup || mount.result !== state.result) {
          mount.operation.innerHTML = markup;
          mount.operationMarkup = markup;
        }
        mount.job = state.job;
        mount.result = state.result;
      }
    },
    reset() {
      if (mount) frameDiagnostics.unmount();
      mount = null;
    }
  };
}
