#!/usr/bin/env python3
"""Non-product, no-input, no-export WebKitGTK Inspector visibility preflight."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit
from guards import mounts_readonly, verified_bundle_map, valid_child_status
from private_bus import CONFIG, has_private_bus

REV = "0ce88f68eb70acf97c1667c8733587e68d138b4d"
ORIGIN = "rustyfixture://fixture"
FIXTURE = ORIGIN + "/#components"
LIB = Path("/work/squashfs-root/usr/lib/libwebkit2gtk-4.1.so.0")
WEB = Path("/work/squashfs-root/webkit-processes/WebKitWebProcess")
BUNDLE = Path("/work/squashfs-root")
HELPERS = BUNDLE / "webkit-processes"
JSC = BUNDLE / "usr/lib/libjavascriptcoregtk-4.1.so.0"
GTK = BUNDLE / "usr/lib/libgtk-3.so.0"
GTK_HOOK = BUNDLE / "apprun-hooks/linuxdeploy-plugin-gtk.sh"
SOURCE = Path("/qa/source")
WITNESS = Path("/qa/asset-witness.json")
WITNESS_SHA = "76e6b2790560ca5da645c6442cb6d60a2754c427d5501f464b3bddcfdad983b5"
CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
MIME = {".html":"text/html", ".css":"text/css", ".mjs":"text/javascript", ".svg":"image/svg+xml"}
BLOCKED_ENV = ("GITHUB_TOKEN","GH_TOKEN","ACTIONS_RUNTIME_TOKEN","SSH_AUTH_SOCK",
 "DBUS_SYSTEM_BUS_ADDRESS","WEBKIT_DISABLE_SANDBOX_THIS_IS_DANGEROUS","WEBKIT_FORCE_SANDBOX",
 "WEBKIT_ENABLE_DEBUG_PERMISSIONS_IN_SANDBOX","WEBKIT_INSPECTOR_SERVER","WEBKIT_INSPECTOR_HTTP_SERVER",
 "WEBKIT_EXEC_PATH","TAURI_WEBVIEW_AUTOMATION","TAURI_AUTOMATION","LD_PRELOAD","LD_AUDIT")
# Initial shell starts under --clearenv. Permit only the fixed launcher,
# Xvfb/D-Bus, and ordinary authenticated AppRun GTK paths. Unknown hook
# variables fail closed; no broader environment may be inherited.
ALLOWED_ENV = frozenset("""PATH LC_ALL HOME XDG_RUNTIME_DIR XDG_CONFIG_HOME
 XDG_CACHE_HOME XDG_DATA_HOME OUTER_PID_NS OUTER_MOUNT_NS OUTER_NET_NS
 EXPECTED_APPIMAGE_SHA EXPECTED_WEBKIT_SHA EXPECTED_JSC_SHA
 EXPECTED_WEBPROCESS_SHA EXPECTED_GTK_SHA EXPECTED_GTK_HOOK_SHA DISPLAY XAUTHORITY
 DBUS_SESSION_BUS_ADDRESS APPDIR LD_LIBRARY_PATH WEBKIT_INJECTED_BUNDLE_PATH
 PWD OLDPWD SHLVL _ XDG_DATA_DIRS XDG_CONFIG_DIRS GTK_PATH GTK_DATA_PREFIX
 GTK_EXE_PREFIX GTK_IM_MODULE_FILE GDK_PIXBUF_MODULEDIR GDK_PIXBUF_MODULE_FILE
 GIO_MODULE_DIR GIO_EXTRA_MODULES GSETTINGS_SCHEMA_DIR GTK_THEME
 GST_PLUGIN_SYSTEM_PATH_1_0 GST_PLUGIN_SYSTEM_PATH GST_PLUGIN_PATH_1_0
 GST_PLUGIN_PATH GST_PRESET_PATH QT_QPA_PLATFORMTHEME FONTCONFIG_PATH
 FONTCONFIG_FILE XDG_CURRENT_DESKTOP""".split())
def allowed_environment(env):
    return all(k in ALLOWED_ENV and k not in BLOCKED_ENV for k in env)
class Refused(Exception):
    pass
def need(ok, stage):
    if not ok:
        raise Refused(stage)
def git_blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()
def extract_bridge(smoke, manifest):
    begin = "await page.addInitScript(({catalog, config}) => {"
    end = "},{catalog,config:bridge});"
    need(smoke.count(begin)==smoke.count(end)==1, "bridge-source")
    start=smoke.index(begin)+len(begin)
    stop=smoke.index(end)
    need(start<stop, "bridge-source")
    catalog=[{"id":i["id"],"version":i["version"],"category":i["category"],
      "validationTier":i["validation_tier"],"dependencies":i.get("dependencies") or [],
      "exclusiveGroup":i.get("exclusive_group") or "","minRocmVersion":i.get("min_rocm_version") or ""}
      for i in manifest["components"]]
    need(len(catalog)==22 and len({r["id"] for r in catalog})==22, "catalog-identity")
    return ("(({catalog,config})=>{"+smoke[start:stop]+"})("+json.dumps({"catalog":catalog,"config":{}},ensure_ascii=True)+");").encode(), [r["id"] for r in catalog]
def load_exact(source, witness):
    need(witness["commit"]==REV, "source-revision")
    result={}
    for row in witness["files"]:
        name=row["path"]
        need((name.startswith("desktop/ui/") and "/" not in name.removeprefix("desktop/ui/") and Path(name).suffix in MIME) or
             name in ("desktop/tests/ui/smoke.mjs","rusty-stack/src/core/fixtures/baseline_manifest.json"),"asset-path")
        p=source/name
        need(row["mode"]=="100644" and p.is_file() and p.resolve()==p and p.stat().st_size==row["size"],"asset-identity")
        data=p.read_bytes()
        need(git_blob(data)==row["sha"] and name not in result,"asset-hash")
        result[name]=data
    need(len(result)==51,"asset-count")
    smoke=result.pop("desktop/tests/ui/smoke.mjs").decode()
    manifest=json.loads(result.pop("rusty-stack/src/core/fixtures/baseline_manifest.json"))
    bridge,ids=extract_bridge(smoke,manifest)
    assets={"/"+Path(k).name:v for k,v in result.items()}
    assets["/"]=assets["/index.html"]
    return assets,bridge,ids
def request_path(uri,assets):
    try:p=urlsplit(uri)
    except (TypeError,ValueError):return None
    if p.scheme!="rustyfixture" or p.netloc!="fixture" or p.query or (p.fragment and (p.path!="/" or p.fragment!="components")):
        return None
    return p.path if p.path in assets else None
def status_fields(path):
    return dict(l.split(":",1) for l in path.read_text().splitlines() if ":" in l)
def start_ticks(path):
    return int(path.read_text().rsplit(")",1)[1].split()[19])
def private_boundary():
    need(os.getuid()!=0,"nonroot")
    for env,ns in (("OUTER_PID_NS","pid"),("OUTER_MOUNT_NS","mnt"),("OUTER_NET_NS","net")):
        value=os.environ.get(env)
        need(value and value!=os.readlink("/proc/self/ns/"+ns),"private-namespace")
    need(re.search(r"^CapEff:\s*0+$",Path("/proc/self/status").read_text(),re.M),"capabilities")
    dev=Path("/proc/net/dev").read_text().splitlines()[2:]
    need([v.partition(":")[0].strip() for v in dev]==["lo"],"private-network")
    for p in ("/home","/root","/etc/ssh","/dev/dri","/usr/local","/run/dbus/system_bus_socket","/run/log/journal","/var/log/journal","/run/systemd/journal"):
        need(not Path(p).exists(),"private-mounts")
    for p in ("block","bus","class","dev","devices"):
        need(not any((Path("/sys")/p).iterdir()),"private-sys")
    need(allowed_environment(os.environ),"private-environment")
    need(mounts_readonly(Path("/proc/self/mountinfo").read_text(), ["/qa", str(BUNDLE), str(CONFIG)]),"immutable-mounts")
    need(os.environ.get("APPDIR")==str(BUNDLE) and os.environ.get("LD_LIBRARY_PATH")==str(BUNDLE/"usr/lib") and os.environ.get("WEBKIT_INJECTED_BUNDLE_PATH")==str(HELPERS/"injected-bundle") and Path.cwd()==BUNDLE,"bundle-environment")
    need(HELPERS.resolve(strict=True)==HELPERS and (HELPERS/"injected-bundle").resolve(strict=True)==HELPERS/"injected-bundle","canonical-helpers")
    need(os.environ.get("HOME")=="/work/home" and os.environ.get("XDG_RUNTIME_DIR")=="/run/user","private-profile")
    m=re.fullmatch(r":(\d+)(?:\.0)?",os.environ.get("DISPLAY",""))
    auth=os.environ.get("XAUTHORITY","")
    need(m and auth.startswith("/tmp/"),"private-display")
    need(stat.S_ISSOCK(Path("/tmp/.X11-unix/X"+m[1]).stat().st_mode) and
        Path(auth).is_file(),"private-display")
    need(has_private_bus(os.environ.get("DBUS_SESSION_BUS_ADDRESS","")),"private-session-bus")
def owned_webprocess():
    # Read only owned descendants within the already-qualified private namespace.
    rows={}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():continue
        try:
            st=(p/"status").read_text()
            fields=dict(l.split(":",1) for l in st.splitlines() if ":" in l)
            rows[int(p.name)]=fields
        except (OSError,KeyError,ValueError):continue
    mine=os.getpid()
    def child(pid):
        seen=set()
        while pid in rows and pid not in seen:
            if pid==mine:return True
            seen.add(pid)
            try:pid=int(rows[pid]["PPid"])
            except (KeyError,ValueError):return False
        return False
    roles=[pid for pid,f in rows.items() if child(pid) and f.get("Name","").strip()=="WebKitWebProces"]
    if len(roles)!=1:return False
    pid=roles[0]; proc=Path("/proc")/str(pid); parent=rows.get(mine,{})
    try:
        # Stable start ticks sandwich all security/ancestry/executable reads.
        start=start_ticks(proc/"stat")
        fields=status_fields(proc/"status")
        ancestors={pid:fields}
        current=pid
        while current!=mine:
            current=int(ancestors[current]["PPid"])
            if current in ancestors:return False
            ancestors[current]=status_fields(Path("/proc")/str(current)/"status")
        exe_matches=(proc/"exe").resolve(strict=True)==WEB.resolve(strict=True)
        nested_pid=os.readlink(proc/"ns/pid")!=os.readlink("/proc/self/ns/pid")
        nested_mount=os.readlink(proc/"ns/mnt")!=os.readlink("/proc/self/ns/mnt")
        return valid_child_status(fields,parent,pid,start,start_ticks(proc/"stat"),exe_matches,nested_pid,nested_mount,current==mine)
    except (OSError,ValueError,KeyError,IndexError):return False

P=C.c_void_p; I=C.c_int; S=C.c_char_p
CALL=C.CFUNCTYPE(None,P,P)
ASYNC=C.CFUNCTYPE(None,P,P,P)
def bind(lib,name,ret,*args):
    fn=getattr(lib,name);fn.restype=ret;fn.argtypes=args;return fn
class API:
    def __init__(self,engine):
        self.w=C.CDLL(str(engine));self.g=C.CDLL(str(GTK) if engine==LIB else "libgtk-3.so.0")
        self.callbacks=[]
        self.d=C.CDLL("libgdk-3.so.0"); self.pix=C.CDLL("libgdk_pixbuf-2.0.so.0")
        self.o=C.CDLL("libgobject-2.0.so.0");self.gl=C.CDLL("libglib-2.0.so.0")
        self.io=C.CDLL("libgio-2.0.so.0");self.soup=C.CDLL("libsoup-3.0.so.0")
        specs={
          "w":[("webkit_web_context_new_ephemeral",P),("webkit_web_context_set_sandbox_enabled",None,P,I),("webkit_web_context_add_path_to_sandbox",None,P,S,I),("webkit_web_context_get_sandbox_enabled",I,P),
            ("webkit_web_context_register_uri_scheme",None,P,S,CALL,P,P),("webkit_web_context_get_security_manager",P,P),
            ("webkit_security_manager_register_uri_scheme_as_secure",None,P,S),("webkit_security_manager_register_uri_scheme_as_cors_enabled",None,P,S),
            ("webkit_uri_scheme_request_get_uri",S,P),("webkit_uri_scheme_response_new",P,P,C.c_int64),
            ("webkit_uri_scheme_response_set_content_type",None,P,S),("webkit_uri_scheme_response_set_status",None,P,C.c_uint,S),
            ("webkit_uri_scheme_response_set_http_headers",None,P,P),("webkit_uri_scheme_request_finish_with_response",None,P,P),
            ("webkit_web_view_new_with_context",P,P),("webkit_web_view_get_user_content_manager",P,P),
            ("webkit_user_script_new",P,S,I,I,P,P),("webkit_user_content_manager_add_script",None,P,P),("webkit_user_script_unref",None,P),
            ("webkit_web_view_get_settings",P,P),("webkit_settings_set_enable_developer_extras",None,P,I),
            ("webkit_web_view_get_inspector",P,P),("webkit_web_inspector_show",None,P),("webkit_web_inspector_detach",None,P),
            ("webkit_web_inspector_get_web_view",P,P),("webkit_web_inspector_get_inspected_uri",S,P),("webkit_web_inspector_close",None,P),
            ("webkit_web_view_load_uri",None,P,S),("webkit_web_view_get_uri",S,P),("webkit_web_view_is_loading",I,P),
            ("webkit_web_view_evaluate_javascript",None,P,S,C.c_ssize_t,S,S,P,ASYNC,P),("webkit_web_view_evaluate_javascript_finish",P,P,P,P),
            ("webkit_get_major_version",C.c_uint),("webkit_get_minor_version",C.c_uint),("webkit_get_micro_version",C.c_uint)],
          "g":[("gtk_init_check",I,P,P),("gtk_window_new",P,I),("gtk_window_set_title",None,P,S),("gtk_window_set_default_size",None,P,I,I),
            ("gtk_container_add",None,P,P),("gtk_widget_show_all",None,P),("gtk_events_pending",I),("gtk_main_iteration_do",I,I),
            ("gtk_widget_get_toplevel",P,P),("gtk_widget_get_visible",I,P),("gtk_widget_get_mapped",I,P),("gtk_window_get_title",S,P),
            ("gtk_widget_get_window",P,P),("gtk_widget_destroy",None,P)],
          "d":[("gdk_window_get_width",I,P),("gdk_window_get_height",I,P),("gdk_pixbuf_get_from_window",P,P,I,I,I,I)],
          "pix":[("gdk_pixbuf_savev",I,P,S,S,P,P,P)], "o":[("g_object_unref",None,P)],
          "gl":[("g_bytes_new",P,P,C.c_size_t),("g_bytes_unref",None,P),("g_error_free",None,P)],
          "io":[("g_memory_input_stream_new_from_bytes",P,P),("g_cancellable_new",P),("g_cancellable_cancel",None,P)],
          "soup":[("soup_message_headers_new",P,I),("soup_message_headers_append",None,P,S,S)]}
        for key,items in specs.items():
            for name,ret,*args in items:setattr(self,name,bind(getattr(self,key),name,ret,*args))
    def wait(self, check, stage, timeout=8):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            for _ in range(128):
                if time.monotonic()>=end or not self.gtk_events_pending():break
                self.gtk_main_iteration_do(0)
            result=check()
            if result:return result
            time.sleep(.025)
        raise Refused(stage)
    def evaluate(self,view,script):
        done=[]
        @ASYNC
        def callback(obj,res,_):
            error=P()
            value=self.webkit_web_view_evaluate_javascript_finish(obj,res,C.byref(error))
            if value:self.g_object_unref(value)
            if error:self.g_error_free(error)
            done.append(bool(value and not error))
        cancel=self.g_cancellable_new()
        need(cancel,"evaluate-cancellable")
        self.callbacks.append((callback,cancel))
        self.webkit_web_view_evaluate_javascript(view,script.encode(),-1,None,None,cancel,callback,None)
        try:
            self.wait(lambda:done,"evaluate-timeout")
        except Refused:
            # Retain pending callback until the process exits; cancel but never
            # resume the timed-out Inspector or reuse this fixture.
            self.g_cancellable_cancel(cancel)
            raise
        self.callbacks.remove((callback,cancel));self.g_object_unref(cancel)
        need(done[0],"evaluate-refused")
    def screenshot(self,window,name):
        need(self.gtk_widget_get_mapped(window) and self.gtk_widget_get_visible(window),"inspector-mapping")
        gdk=self.gtk_widget_get_window(window);need(gdk,"inspector-window")
        w=self.gdk_window_get_width(gdk);h=self.gdk_window_get_height(gdk)
        need(300<=w<=1920 and 200<=h<=1080,"inspector-size")
        p=self.gdk_pixbuf_get_from_window(gdk,0,0,w,h);need(p,"inspector-pixels")
        try:need(self.gdk_pixbuf_savev(p,str(name).encode(),b"png",None,None,None),"inspector-png")
        finally:self.g_object_unref(p)
def visible_labels(text):
    normalized=" ".join(text.lower().split())
    return {k:bool(re.search(p,normalized)) for k,p in {
      "timelines":r"\btimelines\b","layoutRendering":r"\blayout\s*(?:&|and)\s*rendering\b","export":r"\bexport\b"}.items()}
def main():
    private_boundary()
    need(sha(WITNESS)==WITNESS_SHA,"witness-digest")
    witness=json.loads(WITNESS.read_text());assets,bridge,ids=load_exact(SOURCE,witness)
    expected=os.environ.get("EXPECTED_WEBKIT_SHA",""); expected_web=os.environ.get("EXPECTED_WEBPROCESS_SHA","")
    expected_jsc=os.environ.get("EXPECTED_JSC_SHA",""); expected_gtk=os.environ.get("EXPECTED_GTK_SHA","")
    expected_app=os.environ.get("EXPECTED_APPIMAGE_SHA",""); expected_hook=os.environ.get("EXPECTED_GTK_HOOK_SHA","")
    need(all(re.fullmatch(r"[a-f0-9]{64}",v) for v in (expected,expected_web,expected_jsc,expected_gtk,expected_app,expected_hook)),"bundle-witness")
    need(all(p.resolve(strict=True).is_relative_to(BUNDLE) and sha(p)==d for p,d in ((LIB,expected),(WEB,expected_web),(JSC,expected_jsc),(GTK,expected_gtk),(GTK_HOOK,expected_hook))),"bundle-hash")
    a=API(LIB);need(a.gtk_init_check(None,None),"gtk-display")
    maps=Path("/proc/self/maps").read_text()
    need(all(verified_bundle_map(maps,p.name,p,BUNDLE,d) for p,d in ((LIB,expected),(JSC,expected_jsc),(GTK,expected_gtk))),"mapped-engine")
    version=[a.webkit_get_major_version(),a.webkit_get_minor_version(),a.webkit_get_micro_version()]
    need(version==[2,54,3],"engine-version")
    ctx=a.webkit_web_context_new_ephemeral();need(ctx,"renderer-context")
    # Same narrow public read-only helper admission as authenticated product Wry.
    a.webkit_web_context_set_sandbox_enabled(ctx,1)
    a.webkit_web_context_add_path_to_sandbox(ctx,str(HELPERS).encode(),1)
    need(a.webkit_web_context_get_sandbox_enabled(ctx),"renderer-sandbox")
    manager=a.webkit_web_context_get_security_manager(ctx)
    a.webkit_security_manager_register_uri_scheme_as_secure(manager,b"rustyfixture")
    a.webkit_security_manager_register_uri_scheme_as_cors_enabled(manager,b"rustyfixture")
    @CALL
    def uri(request,_):
        try:path=request_path(a.webkit_uri_scheme_request_get_uri(request).decode(),assets)
        except (AttributeError,UnicodeError):path=None
        body=assets.get(path,b"")
        bytes_=a.g_bytes_new(body,len(body))
        stream=a.g_memory_input_stream_new_from_bytes(bytes_)
        response=a.webkit_uri_scheme_response_new(stream,len(body))
        a.webkit_uri_scheme_response_set_content_type(response,MIME.get(Path(path or "").suffix,"text/html" if path=="/" else "text/plain").encode())
        a.webkit_uri_scheme_response_set_status(response,200 if path else 404,None)
        hdr=a.soup_message_headers_new(1) # SOUP_MESSAGE_HEADERS_RESPONSE
        a.soup_message_headers_append(hdr,b"Content-Security-Policy",CSP.encode())
        a.webkit_uri_scheme_response_set_http_headers(response,hdr) # transfer full
        a.webkit_uri_scheme_request_finish_with_response(request,response)
        a.g_object_unref(response);a.g_object_unref(stream);a.g_bytes_unref(bytes_)
    a.webkit_web_context_register_uri_scheme(ctx,b"rustyfixture",uri,None,None)
    app=a.gtk_window_new(0);a.gtk_window_set_title(app,b"Rusty Stack private debug fixture")
    a.gtk_window_set_default_size(app,1600,960)
    view=a.webkit_web_view_new_with_context(ctx)
    a.gtk_container_add(app,view)
    # Top-frame, document-start. Exact fixture bridge only; no real IPC.
    allow=(S*2)(b"rustyfixture://fixture/*",None)
    script=a.webkit_user_script_new(bridge,1,0,C.cast(allow,P),None)
    a.webkit_user_content_manager_add_script(a.webkit_web_view_get_user_content_manager(view),script)
    a.webkit_user_script_unref(script)
    a.webkit_settings_set_enable_developer_extras(a.webkit_web_view_get_settings(view),1)
    a.gtk_widget_show_all(app)
    a.webkit_web_view_load_uri(view,FIXTURE.encode())
    a.wait(lambda: not a.webkit_web_view_is_loading(view) and a.webkit_web_view_get_uri(view)==FIXTURE.encode(),"fixture-load")
    a.wait(owned_webprocess,"owned-bundled-webprocess")
    # Reject a partial/incorrect app fixture; JavaScript throws instead of yielding a fake receipt.
    expected_js=json.dumps(ids)
    probe="(()=>{let rows=[...document.querySelectorAll('#catalog-list > .library-row')].map(x=>x.dataset.libraryRow);if(document.querySelector('#page-title')?.textContent!=='Component library'||JSON.stringify(rows)!==JSON.stringify("+expected_js+"))throw Error('fixture not ready');true})()"
    def ready():
        try:a.evaluate(view,probe);return True
        except Refused as e:
            if str(e)!="evaluate-refused":raise
            return False
    a.wait(ready,"fixture-catalog-not-ready")
    inspector=a.webkit_web_view_get_inspector(view);need(inspector,"inspector")
    try:
        a.webkit_web_inspector_show(inspector)
        iv=a.wait(lambda:a.webkit_web_inspector_get_web_view(inspector),"inspector-view")
        a.webkit_web_inspector_detach(inspector)
        win=a.wait(lambda:(w if (w:=a.gtk_widget_get_toplevel(iv)) and w!=app and a.gtk_widget_get_mapped(w) else None),"separate-inspector-window")
        title=a.gtk_window_get_title(win) or b""
        need(b"Web Inspector" in title and a.webkit_web_inspector_get_inspected_uri(inspector)==FIXTURE.encode(),"inspector-title-target")
        a.evaluate(view,"console.profile('Rusty isolated preflight'); true")
        end=time.monotonic()+.5
        while time.monotonic()<end:
            for _ in range(128):
                if time.monotonic()>=end or not a.gtk_events_pending():break
                a.gtk_main_iteration_do(0)
            time.sleep(.025)
        a.evaluate(view,"console.profileEnd('Rusty isolated preflight'); true")
        # No click, keyboard, export, or phase timing. Only visible label witness.
        screenshots=tempfile.TemporaryDirectory(prefix="private-inspector-",dir="/work")
        screenshot=Path(screenshots.name)/"preflight.png"
        def labels():
            a.screenshot(win,screenshot)
            r=subprocess.run(["tesseract",str(screenshot),"stdout","-l","eng","--psm","11"],capture_output=True,timeout=3,check=True)
            need(len(r.stdout)<=16384,"ocr-bound")
            found=visible_labels(r.stdout.decode())
            return found if all(found.values()) else None
        found=a.wait(labels,"inspector-timeline-controls-unverified",timeout=8)
        return {"status":"preflight-observed","engineVersion":version,"engineSha256":expected,"webprocessSha256":expected_web,"sourceCommit":REV,
          "appimageSha256":expected_app,"jscSha256":expected_jsc,"gtkSha256":expected_gtk,"gtkHookSha256":expected_hook,"visibleControls":found,"scope":"fixture only; no export, phase trace or timings"}
    finally:
        a.webkit_web_inspector_close(inspector);a.gtk_widget_destroy(app)
        if "screenshots" in locals():screenshots.cleanup()
if __name__=="__main__":
    try:result=main()
    except Refused as e:result={"status":"incomplete","stage":str(e),"scope":"fixture only; no timing"}
    except Exception:result={"status":"incomplete","stage":"preflight-runtime-error","scope":"fixture only; no timing"}
    result.setdefault("sourceCommit",REV)
    print(json.dumps(result,sort_keys=True))
