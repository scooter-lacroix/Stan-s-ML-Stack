// Private QA transport only: ephemeral loopback endpoint, owned profile and
// ordinary packaged UI events. No Tauri invocation or DOM state injection.
import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {lstat,readFile,realpath} from "node:fs/promises";
import path from "node:path";
import {createInterface} from "node:readline";
import {fileURLToPath} from "node:url";
import {setTimeout as sleep} from "node:timers/promises";
import {classifyOwnedProfile} from "./windows-native-profile.mjs";

export async function until(probe,label,timeout=30_000,interval=125) {
  const deadline = performance.now() + timeout;
  for (;;) {
    const value = await probe();
    if (value) return value;
    if (performance.now() >= deadline) throw new Error("Timed out waiting for " + label + ".");
    await sleep(interval);
  }
}

function requests(send) {
  let sequence = 0;
  const pending = new Map();
  const finish = (id,value,error) => {
    const entry = pending.get(id);
    if (!entry) return;
    pending.delete(id);
    clearTimeout(entry.timer);
    if (error) entry.reject(new Error(String(error)));
    else entry.resolve(value);
  };
  return {
    receive(data) { finish(data.id,data.result,data.error?.message ?? data.error); },
    close(reason) { for (const id of pending.keys()) finish(id,null,reason); },
    request(payload) { return new Promise((resolve,reject) => {
      const id = ++sequence;
      const timer = setTimeout(()=>finish(id,null,"Owned Windows QA request timed out."),12_000);
      pending.set(id,{timer,resolve,reject});
      try { send({...payload,id}); } catch (error) { finish(id,null,error.message); }
    }); },
  };
}

async function profilePort(profile) {
  for (const dir of [profile,path.join(profile,"EBWebView")]) {
    const file = path.join(dir,"DevToolsActivePort");
    const info = await lstat(file).catch(error=>error.code==="ENOENT" ? null : Promise.reject(error));
    if (!info) continue;
    assert.ok(info.isFile() && !info.isSymbolicLink() && info.size<=512,"Unsafe WebView port file.");
    const [port,browser] = (await readFile(file,"utf8")).trim().split(/\r?\n/);
    if (/^\d{1,5}$/.test(port) && +port>0 && +port<=65535 && /^\/devtools\/browser\/[a-f0-9-]+$/i.test(browser)) return {port,browser};
  }
  return null;
}

function debuggerUrl(raw,port) {
  const url = new URL(raw);
  assert.equal(url.protocol,"ws:");
  assert.ok(["127.0.0.1","localhost","[::1]"].includes(url.hostname));
  assert.equal(url.port,port);
  assert.equal(url.username+url.password+url.search+url.hash,"");
  url.hostname = "127.0.0.1";
  return url;
}

async function ownedTarget(profile) {
  const entry = await profilePort(profile);
  if (!entry) return null;
  const get = async name => {
    const reply = await fetch("http://127.0.0.1:"+entry.port+"/json/"+name,{redirect:"error",signal:AbortSignal.timeout(1500)});
    if (!reply.ok) throw new Error("Private WebView endpoint refused its discovery request.");
    return reply.json();
  };
  const version = await get("version").catch(()=>null);
  if (!version) return null;
  assert.equal(debuggerUrl(version.webSocketDebuggerUrl,entry.port).pathname,entry.browser);
  const pages = (await get("list")).filter(target=>target.type==="page" && /^https?:\/\/tauri\.localhost(?:[/?#]|$)/.test(target.url));
  assert.ok(pages.length<=1,"More than one packaged WebView target responded.");
  if (!pages.length || !pages[0].webSocketDebuggerUrl) return null;
  const url = debuggerUrl(pages[0].webSocketDebuggerUrl,entry.port);
  assert.match(url.pathname,/^\/devtools\/page\/[a-f0-9-]+$/i);
  return url;
}

export async function webviewUi(app,profile,pwsh) {
  const helper = spawn(pwsh,["-NoLogo","-NoProfile","-NonInteractive","-File",
    fileURLToPath(new URL("./windows-native-win32.ps1",import.meta.url))],
    {windowsHide:true,stdio:["pipe","pipe","ignore"]});
  let socket, cdp, ready=false, failure=null;
  const native = requests(packet=>helper.stdin.write(JSON.stringify(packet)+"\n"));
  const lines = createInterface({input:helper.stdout});
  helper.on("error",error=>{ failure=error; native.close(error.message); });
  helper.stdin.on("error",error=>{ failure=error; native.close(error.message); });
  helper.on("exit",()=>{ failure ??= new Error("Owned Windows QA helper exited."); native.close(failure.message); });
  lines.on("line",line=>{
    try {
      const data = JSON.parse(line);
      if (data.ready) ready=true;
      else native.receive(data);
    } catch (error) { failure=error; }
  });
  const close = () => {
    socket?.close();
    cdp?.close("Private WebView transport closed.");
    native.close("Owned Windows QA helper closed.");
    lines.close();
    helper.stdin.end();
    if (helper.exitCode===null) helper.kill();
  };
  const check = () => {
    if (failure) throw failure;
    assert.equal(app.exitCode,null,"The installed application exited.");
    assert.equal(app.signalCode,null,"The installed application was terminated.");
  };
  try {
    await until(()=>{ check(); return ready; },"Win32 witness");
    const url = await until(async()=>{ check(); return ownedTarget(profile); },"private installed WebView endpoint",45_000);
    const rows = await native.request({op:"webview-profile",pid:app.pid});
    assert.equal(rows.length,1,"Private browser must be an observed child of the installed app.");
    const canonical = await realpath(profile);
    const location = classifyOwnedProfile(profile,rows[0].dataDir) ?? classifyOwnedProfile(canonical,rows[0].dataDir);
    assert.ok(location && rows[0].parentPid===app.pid,"Private WebView2 profile was not owned by the installed app.");
    const ownedProfile = location==="root" ? profile : path.join(profile,location);
    assert.equal(classifyOwnedProfile(canonical,await realpath(ownedProfile)),location);
    assert.ok((await lstat(path.join(ownedProfile,"Local State"))).isFile(),"No real private WebView profile was created.");
    socket = new WebSocket(url);
    cdp = requests(packet=>socket.send(JSON.stringify(packet)));
    socket.addEventListener("message",msg=>cdp.receive(JSON.parse(msg.data)));
    socket.addEventListener("close",()=>cdp.close("Private WebView disconnected."));
    await until(()=>{ check(); return socket.readyState===WebSocket.OPEN; },"private browser transport",10_000);
    const method = (method,params)=>cdp.request({method,params});
    const text = async expression=>{
      check();
      const reply = await method("Runtime.evaluate",{expression,returnByValue:true});
      if (reply.exceptionDetails) throw new Error("Owned WebView could not expose the named UI state.");
      return reply.result.value;
    };
    const read = (fn,...args)=>text("(" + fn.toString() + ")(..." + JSON.stringify(args) + ")");
    const click = async selector=>{
      const point = await read(sel=>{
        const control = document.querySelector(sel);
        if (!control || control.disabled || control.getAttribute("aria-disabled")==="true") return null;
        control.scrollIntoView({block:"center"});
        const r=control.getBoundingClientRect(), x=r.x+r.width/2, y=r.y+r.height/2;
        return control.contains(document.elementFromPoint(x,y)) ? {x,y} : null;
      },selector);
      assert.ok(point,"A named product control was missing, disabled or obscured.");
      await method("Input.dispatchMouseEvent",{type:"mousePressed",button:"left",buttons:1,clickCount:1,...point});
      await method("Input.dispatchMouseEvent",{type:"mouseReleased",button:"left",buttons:0,clickCount:1,...point});
    };
    const type = async word=>{
      for (const ch of word) {
        assert.match(ch,/^[a-z-]$/);
        const vk = ch==="-" ? 189 : ch.toUpperCase().charCodeAt(0);
        const event={key:ch,code:ch==="-" ? "Minus" : "Key"+ch.toUpperCase(),
          windowsVirtualKeyCode:vk,nativeVirtualKeyCode:vk};
        await method("Input.dispatchKeyEvent",{type:"rawKeyDown",...event});
        await method("Input.dispatchKeyEvent",{type:"char",text:ch,unmodifiedText:ch,...event});
        await method("Input.dispatchKeyEvent",{type:"keyUp",...event});
      }
    };
    return {read,click,type,close,witness:{parentPid:rows[0].parentPid,ownedBrowser:true}};
  } catch (error) { close(); throw error; }
}
