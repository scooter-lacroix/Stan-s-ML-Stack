// Supplemental native-QA observations. Never feed these clocks into the frame
// budget, change inputs, add browser calls, or infer layout/paint from rAF.
import {readRouteIdentity,qualifyRouteIdentity} from "./route-identity.mjs";
export const limits = Object.freeze({frames:4096,events:512,commands:512});
// Browser timestamps in hosted WebKit are quantized to milliseconds. These
// margins apply only to whether the optional cross-clock witness is usable.
const CLOCK_SLACK_MS = 1;
const MAX_OFFSET_WIDTH_MS = 5;
const number = value => Number.isFinite(value) && value>=0;
const navKinds = route => [`find-${route}`,`click-${route}`,`title-${route}`,`focus-${route}`];
const kinds = new Set([...navKinds("components"),...navKinds("overview"),"find-search","type-search","clear-key"]);
const titleOrFocus = kind => kind.startsWith("title-")||kind.startsWith("focus-");
const eventRows = [
  ["navigation-click:components","click-components"],["hashchange","click-components"],
  ...Array.from({length:4},()=>[["beforeinput","type-search"],["input","type-search"]]).flat(),
  ["beforeinput","clear-key"],["input","clear-key"],
  ["navigation-click:overview","click-overview"],["overview-reentry","click-overview"]
];

// All records are small fixed labels and monotonic times. Command paths,
// payloads, output, user input and WebDriver/session identifiers never enter it.
export function createHostCorrelation(now,identitySurface=null) {
  const commands=[];
  let overflow=false;
  const save = (kind,start,end,witness) => {
    if(commands.length>=limits.commands){overflow=true;return;}
    commands.push({kind,start,end,witness});
  };
  return {
    async observe(kind,run,page=false) {
      const start=now();
      let witness=null;
      try {
        const result=await run();
        if(!page)return result;
        if(result && typeof result==="object" && Object.hasOwn(result,"value")){
          witness={at:result.at,origin:result.origin};
          if(Object.hasOwn(result,"routeIdentity"))witness.routeIdentity=readRouteIdentity(result.routeIdentity);
          return result.value;
        }
        // Preserve the original assertion if the driver returned a scalar.
        // The supplemental clock witness will be explicitly unavailable.
        return result;
      } finally {save(kind,start,now(),witness);}
    },
    sync(kind,run) {
      const start=now();
      try { return run(); }
      finally {save(kind,start,now(),null);}
    },
    snapshot:()=>({commands,overflow,...(identitySurface===null?{}:{identitySurface})})
  };
}

function pageWitness(trace) {
  const p=trace?.correlation;
  if(!p||p.overflow!==false||!Array.isArray(p.frames)||!Array.isArray(p.events)
    ||p.frames.length>limits.frames||p.events.length>limits.events
    ||!Array.isArray(trace.frames)||!Array.isArray(trace.events)
    ||p.frames.length!==trace.frames.length||p.events.length!==trace.events.length
    ||p.events.length!==4*eventRows.length||p.frames.length<180
    ||!number(trace.start)||!number(trace.finish)||trace.finish<=trace.start
    ||!number(p.origin)||p.origin===0||!p.first||!trace.frames[0])
    return {reason:"page-shape-or-overflow"};
  const first=p.first;
  if(!number(first.stamp)||!number(first.entry)||first.entry<first.stamp-CLOCK_SLACK_MS
    ||first.entry<trace.start||first.stamp!==trace.frames[0].at-trace.frames[0].delta)
    return {reason:"first-frame-clock"};
  if(first.entry>trace.events[0]?.at)return {reason:"frame-clock-coverage"};
  let previous=first;
  const frames=[];
  for(const [i,f] of p.frames.entries()){
    const original=trace.frames[i];
    if(!f||!number(f.stamp)||!number(f.entry)||!Number.isFinite(original?.delta)
      ||f.stamp!==original.at||f.stamp-previous.stamp!==original.delta
      ||original.delta<=0||f.entry<previous.entry||f.entry<f.stamp-CLOCK_SLACK_MS
      // Each successor rAF was requested only after the previous callback
      // actually entered. A successor stamp cannot precede that earlier
      // entry in this same clock domain (allow its millisecond rounding).
      ||previous.entry>f.stamp+CLOCK_SLACK_MS)
      return {reason:"frame-clock-or-order"};
    frames.push({stamp:f.stamp,entry:f.entry,entryMinusStampMs:f.entry-f.stamp,
      entryIntervalMs:f.entry-previous.entry});
    previous=f;
  }
  if(previous.stamp<trace.finish+17||first.stamp>trace.events[0]?.at
    ||frames[0].entry>trace.events[0]?.at)
    return {reason:"frame-clock-coverage"};
  let lastCapture=trace.start;
  const events=[];
  for(const [i,event] of p.events.entries()){
    const original=trace.events[i];
    if(!event||event.phase!==eventRows[i%eventRows.length][0]||event.phase!==original?.phase
      ||!number(event.capture)||event.capture!==original.at
      ||event.capture<lastCapture||event.capture>trace.finish
      ||(event.post!==null&&(!number(event.post)||event.post<event.capture||event.post>trace.finish)))
      return {reason:"event-clock-or-order"};
    lastCapture=event.capture;
    // Older/synthetic event stamps may have a different clock domain. Keep
    // capture/envelope evidence, but never subtract an unverified event stamp.
    const stampUsable=number(event.stamp)&&event.stamp>=trace.start-CLOCK_SLACK_MS
      &&event.stamp<=event.capture+CLOCK_SLACK_MS;
    events.push({phase:event.phase,capture:event.capture,
      eventStamp:stampUsable?event.stamp:null,
      captureMinusEventStampMs:stampUsable?event.capture-event.stamp:null,
      post:event.post,dispatchEnvelopeMs:event.post===null?null:event.post-event.capture});
  }
  return {origin:p.origin,first:{stamp:first.stamp,entry:first.entry},frames,events};
}

function hostWitness(host,page,trace) {
  if(!host||host.overflow!==false||!Array.isArray(host.commands)
    ||!host.commands.length||host.commands.length>limits.commands)return {reason:"host-shape-or-overflow"};
  const commands=[];
  let previousEnd=0,previousPage=trace.start,lower=-Infinity,upper=Infinity;
  let anchorProblem=null,anchorCount=0;
  for(const c of host.commands){
    if(!c||!kinds.has(c.kind)||!number(c.start)||!number(c.end)
      ||c.start<previousEnd||c.end<c.start)return {reason:"host-command-clock-or-order"};
    previousEnd=c.end;
    let pageAt=null;
    if(titleOrFocus(c.kind)){
      if(!c.witness||c.witness.origin!==page.origin||!number(c.witness.at)
        ||c.witness.at<previousPage||c.witness.at>trace.finish){
        anchorProblem="page-anchor-domain-or-order";
      }else{
        pageAt=c.witness.at;previousPage=pageAt;anchorCount++;
        lower=Math.max(lower,c.start-pageAt-CLOCK_SLACK_MS);
        upper=Math.min(upper,c.end-pageAt+CLOCK_SLACK_MS);
      }
    }else if(c.witness!==null)return {reason:"unexpected-page-anchor"};
    commands.push({kind:c.kind,start:c.start,end:c.end,pageAt});
  }
  // Four ordinary cycles, including every find/click/title/focus, native value
  // and clear call; title polling may repeat but no phase can be skipped.
  let cursor=0;
  const cycles=[];
  const next=kind=>{
    if(commands[cursor]?.kind!==kind)return null;
    return cursor++;
  };
  const route = name=>{
    if(next("find-"+name)===null)return null;
    const click=next("click-"+name);
    let title=next("title-"+name);
    if(click===null||title===null)return null;
    // Only the final title poll returned the expected heading; earlier
    // unsuccessful polls cannot bound a route arrival.
    while(commands[cursor]?.kind==="title-"+name)title=cursor++;
    const focus=next("focus-"+name);
    return focus===null?null:{commandIndex:click,title,focus};
  };
  for(let i=0;i<4;i++){
    const components=route("components");
    if(components===null||next("find-search")===null)return {reason:"host-workload-order"};
    const type=next("type-search"),clear=next("clear-key"),overview=route("overview");
    if(type===null||clear===null||overview===null)return {reason:"host-workload-order"};
    cycles.push({"click-components":components,"type-search":{commandIndex:type},
      "clear-key":{commandIndex:clear},"click-overview":overview});
  }
  if(cursor!==commands.length)return {reason:"host-workload-order"};
  const alignment = anchorProblem??(!anchorCount||!Number.isFinite(lower)||!Number.isFinite(upper)||lower>upper
    ?"clock-offset-inconsistent":upper-lower>MAX_OFFSET_WIDTH_MS?"clock-offset-too-wide":null);
  if(alignment)return {commands,alignment:{status:"unavailable",reason:alignment,anchors:anchorCount}};
  const associations=[];
  for(const [i,event] of page.events.entries()){
    const binding=cycles[Math.floor(i/eventRows.length)][eventRows[i%eventRows.length][1]];
    const {commandIndex,title,focus}=binding;
    const c=commands[commandIndex];
    // The exact stock routes in both product and simple control render their
    // title on ordinary hashchange. The same-page click/hash captures occur
    // before the final successful title and focus scripts can observe that
    // route. Do not use a prior failed title poll, command return, or a
    // cross-clock estimate for this bound.
    if(title!==undefined&&event.capture>Math.min(commands[title].pageAt,commands[focus].pageAt)+CLOCK_SLACK_MS)
      return {commands,alignment:{status:"unavailable",reason:"route-anchor-contradiction",anchors:anchorCount}};
    const earliest=event.capture+lower,latest=event.capture+upper;
    // An impossible event-before-send is a witness contradiction, not a
    // negative "latency". A range straddling send is honest uncertainty.
    if(!Number.isFinite(earliest)||!Number.isFinite(latest)
      ||earliest>latest||latest<c.start||earliest>commands.at(-1).end+CLOCK_SLACK_MS)
      return {commands,alignment:{status:"unavailable",reason:"event-command-contradiction",anchors:anchorCount}};
    associations.push({eventIndex:i,commandIndex,
      captureFromSendMs:[earliest-c.start,latest-c.start],
      captureFromReturnMs:[earliest-c.end,latest-c.end]});
  }
  return {commands,alignment:{status:"bounded",anchors:anchorCount,offsetMs:[lower,upper],
    uncertaintyMs:upper-lower,associations},...(host.identitySurface===undefined?{}:{routeIdentity:qualifyRouteIdentity(host,cycles)})};
}

export function correlateTrace(trace,host) {
  // Invalid or incomplete supplemental data does not fail or change the
  // existing native acceptance calculation. It is never a positive result.
  const identityUnavailable=host?.identitySurface===undefined?{}:{
    routeIdentity:{status:"unavailable",reason:"clock-correlation-unavailable"}
  };
  const page=pageWitness(trace);
  if(page.reason)return {status:"unavailable",reason:page.reason,...identityUnavailable};
  const h=hostWitness(host,page,trace);
  const safePage={first:page.first,frames:page.frames,events:page.events,
    usableEventStamps:page.events.filter(e=>e.eventStamp!==null).length,
    observedPostDispatch:page.events.filter(e=>e.post!==null).length};
  const note="Correlation only: event stamps are browser clocks, envelopes are not exclusive handler CPU, rAF is not presentation, and command intervals are not OS delivery latency.";
  if(h.reason)return {status:"partial",page:safePage,alignment:{status:"unavailable",reason:h.reason},note,...identityUnavailable};
  return {status:h.alignment.status==="bounded"?"observed":"partial",page:safePage,
    commands:h.commands,alignment:h.alignment,note,...(h.routeIdentity?{routeIdentity:h.routeIdentity}:identityUnavailable)};
}
