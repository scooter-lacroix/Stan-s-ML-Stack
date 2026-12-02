// Only the offline temporal algorithm's controls cross IPC. All file paths
// are picked by the native host; nothing here enumerates a renderer's files.
export const temporalMode = Object.freeze({
  label:"Stabilize correction across frames",
  instructions:"Use matching linear RGB PFM frames and RGB motion/depth guides. Windows will ask for each input and a new results folder. This blends a supplied correction across frames, not the original images."
});

const numbers=Object.freeze([
  {name:"alpha",label:"History weight",min:0,max:1,value:0.65,
    hint:"0 to 1. At 0, no history is blended even when Carry forward is selected."},
  {name:"cap",label:"Correction limit",min:0,max:1,value:0.25,
    hint:"0 to 1 relative to local brightness. At 0, the final relative cap is disabled."},
  {name:"jitterX",label:"Horizontal jitter (pixels)",min:-4,max:4,value:0,
    hint:"−4 to 4 pixels added to the horizontal motion offset."},
  {name:"jitterY",label:"Vertical jitter (pixels)",min:-4,max:4,value:0,
    hint:"−4 to 4 pixels added to the vertical motion offset."}
]);

const modeHelp=Object.freeze({
  reset:"Choose the current base, edited image, and motion/depth guide. The new folder contains the edited colour and zeroed history.",
  "carry-forward":"Choose the current base, edited image, and motion/depth guide, plus the previous guide and previous history.pfm. Only matching history can contribute."
});

const id = field => "native-temporal-"+field;

export function temporalControls(visible) {
  return '<fieldset class="native-image-options temporal-controls" data-image-kind="temporal"'+(visible?'':' hidden disabled')+'>'
    +'<legend>Temporal correction controls</legend><div class="temporal-controls-grid native-image-options">'
    +'<div class="temporal-field native-image-field"><label for="'+id("mode")+'">Frame history</label>'
    +'<select id="'+id("mode")+'" aria-describedby="'+id("mode-help")+'"><option value="reset">Reset history</option>'
    +'<option value="carry-forward">Carry forward</option></select></div>'
    +'<div class="temporal-field native-image-field"><label for="'+id("depth")+'">Depth convention</label>'
    +'<select id="'+id("depth")+'" aria-describedby="'+id("depth-help")+'">'
    +'<option value="normal">Normal depth</option><option value="reversed">Reversed depth</option></select>'
    +'<small class="quiet temporal-help" id="'+id("depth-help")+'">Normal: near is 0. Reversed: near is 1. Match both guides.</small></div>'
    +numbers.map(({name,label,min,max,value,hint})=>
      '<div class="temporal-field native-image-field"><label for="'+id(name)+'">'+label+'</label>'
      +'<input type="number" id="'+id(name)+'" min="'+min+'" max="'+max+'" step="any" value="'+value+'" required aria-describedby="'+id(name+"-help")+'">'
      +'<small class="quiet temporal-help" id="'+id(name+"-help")+'">'+hint+'</small></div>').join("")
    +'</div><p class="quiet temporal-help" id="'+id("mode-help")+'" aria-live="polite">'+modeHelp.reset+'</p>'
    +'<p class="quiet temporal-help">Motion/depth guide: R and G point from this pixel to its previous position in pixels. B is depth (0 to 1, or NaN for missing depth). All images must match in size.</p>'
    +'<details class="temporal-help"><summary>Frame size limits</summary><p class="quiet">Each frame can have up to 16,384 pixels per side and 16,777,216 pixels total.</p></details>'
    +'<p class="quiet temporal-help">The new folder must not already exist. Both colour.pfm and history.pfm are saved together.</p></fieldset>';
}

export function refreshTemporalHelp(node) {
  if (node?.id!==id("mode") || !Object.hasOwn(modeHelp,node.value)) return;
  node.closest(".temporal-controls").querySelector("#"+id("mode-help")).textContent=modeHelp[node.value];
}

export function readTemporalSettings(panel) {
  const root=panel.querySelector(".temporal-controls");
  const mode=root.querySelector("#"+id("mode")).value;
  const depth=root.querySelector("#"+id("depth")).value;
  if (!Object.hasOwn(modeHelp,mode) || !["normal","reversed"].includes(depth)) return null;
  const values={mode,depth};
  for (const {name,min,max} of numbers) {
    const field=root.querySelector("#"+id(name));
    const value=field.valueAsNumber;
    if (!field.reportValidity() || !Number.isFinite(value) || value<min || value>max) return null;
    values[name]=value;
  }
  return values;
}
