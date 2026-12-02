// Read-only handoff for settings that older companions own inside their
// interactive install flow. This never claims to read the user's CLI config.
const terminalGuide = `<section class="advanced-install-guide" aria-labelledby="advanced-install-guide">
  <h3 id="advanced-install-guide">Where to make these choices in the terminal</h3>
  <ol>
    <li>Review your installation in Desktop, then open the terminal. The CLI can create the selected Python environment before its installer appears.</li>
    <li>In the terminal, continue to component selection. Use <kbd>Space</kbd> to select <strong>ONNX Runtime</strong> or <strong>vLLM</strong> if needed. Press <kbd>Enter</kbd> to open <strong>Configuration</strong>.</li>
    <li>Move to a setting with the arrow keys. Press <kbd>Enter</kbd> to cycle choices. Press <kbd>n</kbd> to review and continue; press <kbd>s</kbd> only if you want to save terminal settings for future runs.</li>
    <li>Review the components and their dependencies before starting. Environments, packages and host tools are managed by the CLI, not by this guide.</li>
  </ol>
  <dl class="advanced-install-topics">
    <div>
      <dt>ONNX install method</dt>
      <dd><strong>MIGraphX wheel</strong> is the normal PyPI package. <strong>Legacy ROCm wheel</strong> may not match the installed ROCm. <strong>Source build</strong> compiles against the installed ROCm tools and takes longer and needs build prerequisites.</dd>
    </div>
    <div>
      <dt>ONNX version</dt>
      <dd>The current installer pins the MIGraphX wheel to <strong>1.27.1</strong> by default, with <strong>1.25.0</strong> as its legacy override. The override does not choose a version for the legacy ROCm wheel or source build.</dd>
    </div>
    <div>
      <dt>vLLM source release</dt>
      <dd><strong>vLLM version lag</strong> skips the newest 0–5 candidates (default: 1). <strong>vLLM min release age</strong> adds 7, 14, 30, 60 or 90 days (default: off). The source build aims for the newest release satisfying both. If no release qualifies or the lookup fails, the installer can use its pinned fallback instead.</dd>
    </div>
    <div>
      <dt>Install method and Python</dt>
      <dd>The terminal’s <strong>Install Method</strong> on the final review is separate from the environment chosen in Desktop. Leave it on <strong>auto</strong> unless you need the terminal’s <strong>global</strong> or <strong>venv</strong> package-handling option. When creating a managed environment the CLI tries <strong>uv</strong> if available, then falls back to Python’s <strong>venv</strong>. Desktop doesn’t switch Python tools.</dd>
    </div>
  </dl>
</section>`;

const fields = [
  {
    key:"onnxMethod", flag:"--onnx-method", label:"ONNX installation method",
    help:"Affects ONNX Runtime only if you select that component in the terminal.",
    values:[["migraphx","MIGraphX wheel (PyPI)"],["prebuilt","Legacy ROCm wheel (PyPI)"],["source","Build ONNX from source"]]
  },
  {
    key:"onnxVersion", flag:"--onnx-version", label:"MIGraphX wheel version",
    help:"Choose MIGraphX explicitly to set a pin. Legacy 1.25.0 is for deliberate compatibility testing, not the recommended default.",
    values:[["default","Companion’s default pin"],["1.27.1","Pin 1.27.1"],["1.25.0","Pin 1.25.0 (legacy)"]]
  },
  {
    key:"vllmVersionLag", flag:"--vllm-version-lag", label:"vLLM version lag",
    help:"Skip this many newest release candidates. Applies only when building selected vLLM from source.",
    numeric:true, values:[[0,"0 · Skip none"],...[1,2,3,4,5].map(value=>[value,String(value)])]
  },
  {
    key:"vllmMinAgeDays", flag:"--vllm-min-age-days", label:"vLLM minimum release age",
    help:"Combine with version lag. The CLI may use its fallback if no eligible release is found.",
    numeric:true, values:[[0,"Off · No age minimum"],...[7,14,30,60,90].map(value=>[value,value+" days"])]
  }
];
const hasValue = (field,value) => field.values.some(([candidate])=>candidate===value);
const inputId = key => "advanced-install-"+key;
const markupFor = ({key,label,help,values}) => `<div class="host-op-control">
  <label for="${inputId(key)}">${label}</label>
  <select id="${inputId(key)}" aria-describedby="${inputId(key)}-hint">
    <option value="">Keep installer setting</option>
    ${values.map(([value,name])=>`<option value="${value}">${name}</option>`).join("")}
  </select>
  <p id="${inputId(key)}-hint">${help}</p>
</div>`;

function content() {
  return `<p>Optional choices for this installation only. Desktop checks the installed CLI when you review the plan. You’ll still choose the components in the terminal. Blank overrides keep the installer’s settings.</p>
    <div class="advanced-install-fields" role="group" aria-label="One-run inference options">${fields.map(markupFor).join("")}</div>
    <div class="host-op-buttons"><button type="button" class="button ghost" data-advanced-install-reset>Clear advanced choices</button></div>
    ${terminalGuide}`;
}

export function advancedInstallMarkup() {
  return '<details class="host-op-disclosure advanced-install"><summary>Advanced installer settings</summary></details>';
}

/** The live form is the only draft; it is never persisted or replayed on remount. */
export function mountAdvancedInstall(disclosure,status,signal) {
  let selects, method, pin, resetButton;
  let blocked, ready;
  function options() {
    if (!selects) return undefined;
    const overrides={};
    for (const [index,field] of fields.entries()) {
      if (!selects[index].value || (selects[index]===pin && method.value!=="migraphx")) continue;
      const value=field.numeric ? Number(selects[index].value) : selects[index].value;
      if (hasValue(field,value)) overrides[field.key]=value;
    }
    return Object.keys(overrides).length ? overrides : undefined;
  }
  function applyAvailability() {
    if (!selects) return;
    for (const select of selects) select.disabled=blocked || !ready || (select===pin && method.value!=="migraphx");
    resetButton.disabled=blocked;
  }
  function sync(nextBlocked,nextReady) {
    if (nextBlocked===blocked && nextReady===ready) return;
    blocked=nextBlocked;
    ready=nextReady;
    applyAvailability();
  }
  function changed() {
    if (method.value!=="migraphx" && pin.value) pin.value="";
    pin.disabled=blocked || !ready || method.value!=="migraphx";
    const count=Object.keys(options()??{}).length;
    const message=count ? count+" advanced choice"+(count===1?"":"s")+" to check in this review." : "";
    if (status.textContent!==message) status.textContent=message;
    if (status.hidden!==!message) status.hidden=!message;
  }
  function reset() {
    if (!selects) return;
    for (const select of selects) if (select.value) select.value="";
    changed();
  }
  disclosure.addEventListener("toggle",()=>{
    if (!disclosure.open || selects) return;
    disclosure.insertAdjacentHTML("beforeend",content());
    selects=fields.map(({key})=>disclosure.querySelector("#"+inputId(key)));
    [method,pin]=selects;
    resetButton=disclosure.querySelector("[data-advanced-install-reset]");
    applyAvailability();
    disclosure.addEventListener("change",event=>{
      if (event.isTrusted && !blocked && ready && selects.includes(event.target)) changed();
    },{signal});
    resetButton.addEventListener("click",event=>{
      if (event.isTrusted && !blocked) reset();
    },{signal});
  },{signal});
  return {options,reset,sync};
}

/** Both reviewed and manual commands must name the exact selected destination. */
export function verifyInstallCommand(request,{disposition,commands}) {
  const target=request.target;
  const named=target?.kind==="named" && typeof target.name==="string" && /^[A-Za-z0-9]/.test(target.name)
    && !/[^A-Za-z0-9_-]/.test(target.name) && target.name.length<=64 && target.name.toLowerCase()!=="global";
  if (!named && target?.kind!=="managedGlobal") throw new Error("The installer destination is invalid. Nothing was run.");
  const argv=["rusty-stack","install",...(named?["--env",target.name]:["--global"])];
  if (disposition==="terminal") {
    argv.push("--reviewed-target");
    for (const field of fields) {
      if (Object.hasOwn(request.options??{},field.key)) argv.push(field.flag,String(request.options[field.key]));
    }
  }
  if (commands.length!==1 || commands[0]!==argv.join(" ")) {
    const description=request.options&&disposition==="terminal" ? "advanced plan" : "install plan";
    throw new Error("The host did not return the exact "+description+". Nothing was run.");
  }
}

export function manualInstallHelp(request) {
  return '<h3>Manual install with this CLI</h3>'
    +'<p>Desktop could not verify that the installed CLI supports this reviewed install plan. It will not open a terminal for this plan.</p>'
    +(request.options?'<p>Your advanced choices remain in Desktop. The manual command does not pass them.</p>':'')
    +'<ol class="review-effects"><li>To enable handoff, install or update the Rusty Stack CLI in the selected environment. See Guided setup for <code>cargo install rusty-stack --locked</code>, then review this installation again.</li>'
    +'<li>To continue manually, open the terminal for the selected environment and run the command shown above. Check the destination in the installer before proceeding. If you cannot confirm it, cancel and update the CLI first.</li>'
    +'<li>Use <kbd>Space</kbd> to choose components and <kbd>Enter</kbd> to open <strong>Configuration</strong>. Set ONNX or vLLM options there. Press <kbd>n</kbd> to review and continue, or <kbd>s</kbd> only if you want to save the settings.</li></ol>';
}
