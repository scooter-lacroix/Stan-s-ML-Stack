// Only trusted, static guide strings are interpolated here.
const disclose = (label,body) => '<details class="advanced-install-step"><summary>'+label
  +'</summary><div class="advanced-install-step-body">'+body+'</div></details>';
const chooseComponents = 'Use <kbd>Space</kbd> to select <strong>ONNX Runtime</strong> or <strong>vLLM</strong>. '
  +'Press <kbd>Enter</kbd> to open <strong>Configuration</strong>.';
const configure = 'Use the arrow keys to reach a setting and <kbd>Enter</kbd> to cycle its choices. '
  +'Press <kbd>n</kbd> to review and continue. Press <kbd>s</kbd> only if you want to save terminal settings for future runs.';

// The companion owns these controls in the terminal. This is not a view of the
// user's saved CLI settings, and opening any step has no side effects.
const terminalGuide = `<section class="advanced-install-guide" aria-labelledby="advanced-install-guide">
  <h3 id="advanced-install-guide">In the terminal</h3>
  <p>Choose the components you want, then check the destination and dependencies before you install.</p>
  ${disclose("1. Open the installer and choose components",
    "<p>Review the plan in Desktop, then open the terminal. The CLI can create the selected Python environment before the installer appears.</p>"
    +"<p>"+chooseComponents+"</p>")}
  ${disclose("2. Set ONNX or vLLM options",
    `<p>${configure}</p>
    <dl class="advanced-install-reference">
      <dt>ONNX install method</dt>
      <dd><strong>MIGraphX wheel</strong> is the normal PyPI package. The <strong>Legacy ROCm wheel</strong> may not match the installed ROCm. A <strong>source build</strong> compiles against your installed ROCm tools, takes longer and needs build prerequisites.</dd>
      <dt>MIGraphX wheel version</dt>
      <dd>The companion pins <strong>1.27.1</strong> by default; <strong>1.25.0</strong> is the legacy override. This pin does not change the ROCm wheel or source build.</dd>
      <dt>vLLM source release</dt>
      <dd><strong>Version lag</strong> skips the newest 0–5 candidates (default: 1). <strong>Minimum release age</strong> sets a floor of 7, 14, 30, 60 or 90 days (default: off). The CLI aims for the newest release that satisfies both. If none qualifies or the lookup fails, it can use its pinned fallback.</dd>
    </dl>`)}
  ${disclose("3. Check the destination and review changes",
    `<p>Review the components and their dependencies before starting. The CLI manages environments, packages and host tools.</p>
    <p>The final review’s <strong>Install Method</strong> is separate from the environment chosen in Desktop. Leave it on <strong>auto</strong> unless you need the CLI’s <strong>global</strong> or <strong>venv</strong> package handling.</p>
    <p>To create a managed environment, the CLI tries <strong>uv</strong> if available, then Python’s <strong>venv</strong>. Desktop doesn’t switch Python tools.</p>`)}
</section>`;

const onnxFields = [
  {
    key:"onnxMethod", flag:"--onnx-method", label:"ONNX installation method",
    help:"Choose a package or build against your installed ROCm tools.",
    values:[["migraphx","MIGraphX wheel (PyPI)"],["prebuilt","Legacy ROCm wheel (PyPI)"],["source","Build ONNX from source"]]
  },
  {
    key:"onnxVersion", flag:"--onnx-version", label:"MIGraphX wheel version",
    help:"Available with the MIGraphX wheel. Use legacy 1.25.0 only to test compatibility.",
    values:[["default","Companion’s default pin"],["1.27.1","Pin 1.27.1"],["1.25.0","Pin 1.25.0 (legacy)"]]
  }
];
const vllmFields = [
  {
    key:"vllmVersionLag", flag:"--vllm-version-lag", label:"vLLM version lag",
    help:"Skip this many of the newest release candidates.",
    numeric:true, values:[[0,"0 · Skip none"],...[1,2,3,4,5].map(value=>[value,String(value)])]
  },
  {
    key:"vllmMinAgeDays", flag:"--vllm-min-age-days", label:"vLLM minimum release age",
    help:"Works with version lag. If none qualify, the CLI may use its pinned fallback.",
    numeric:true, values:[[0,"Off · No age minimum"],...[7,14,30,60,90].map(value=>[value,value+" days"])]
  }
];
const fields = [...onnxFields,...vllmFields];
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

function pair(name,label,description,options) {
  const hint=inputId(name)+"-group-hint";
  return `<fieldset class="advanced-install-pair" aria-describedby="${hint}">
    <legend>${label}</legend>
    <p id="${hint}">${description}</p>
    <div class="advanced-install-pair-fields">${options.map(markupFor).join("")}</div>
  </fieldset>`;
}

function content() {
  return `<div class="advanced-install-intro">
      <p><strong>These choices apply to this install only.</strong> You still choose components in the terminal.</p>
      <p>Desktop checks your CLI when you review. Choose “Keep installer setting” to leave an option unchanged.</p>
    </div>
    <div class="advanced-install-fields">
      ${pair("onnx","ONNX Runtime","Only used if you select ONNX Runtime in the terminal.",onnxFields)}
      ${pair("vllm","vLLM source releases","Only used when building vLLM from source.",vllmFields)}
    </div>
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
  return '<div class="advanced-install-recovery"><h3>Manual install with this CLI</h3>'
    +'<p>Desktop could not verify that the installed CLI supports this reviewed install plan. It will not open a terminal for this plan.</p>'
    +(request.options?'<p>Your advanced choices remain in Desktop. The manual command does not pass them.</p>':'')
    +'<p>To continue, run the command above yourself after checking the destination, or update the CLI and review again in Desktop.</p>'
    +disclose("Run the command yourself",
      "<p>Open the terminal for the selected environment and run the command shown above. Check the destination in the installer before proceeding. If you cannot confirm it, cancel and update the CLI first.</p>"
      +"<p>"+chooseComponents+" Set your ONNX or vLLM options there. "+configure+"</p>")
    +disclose("Update the CLI to retry in Desktop",
      "<p>Install or update the Rusty Stack CLI for the selected host or WSL distribution. See Guided setup for <code>cargo install rusty-stack --locked</code>, then review this installation again.</p>")
    +'</div>';
}
