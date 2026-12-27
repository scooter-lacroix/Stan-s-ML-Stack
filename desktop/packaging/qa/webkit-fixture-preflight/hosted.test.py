"""Offline exact-source, event and artifact-negative controls; never provisions."""
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

import hosted as m

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get("RUSTY_FIXTURE_SOURCE_ROOT", str(HERE.parents[3]))).resolve(strict=True)
TEST_ROOT = os.environ.get("RUSTY_FIXTURE_TEST_DIR")


def event(head="a"*40, base="b"*40):
    a = {"full_name":m.REPO}
    return {"action":"synchronize","repository":{**a,"private":False,"owner":{"login":m.OWNER}},
            "pull_request":{"number":50,"user":{"login":m.OWNER},"body":m.MARKER.format(head=head),
                            "head":{"sha":head,"repo":a},"base":{"sha":base,"repo":a}}}


ENV = {"GITHUB_EVENT_NAME":"pull_request","GITHUB_RUN_ATTEMPT":"1","GITHUB_REPOSITORY":m.REPO}


class EventGateTests(unittest.TestCase):
    def test_exact_event(self):
        self.assertEqual(m.require_event(event(), ENV), ("a"*40,"b"*40))

    def test_non_owner_cross_repo_stale_marker_manual_and_retry_refused(self):
        for change in (
            lambda x: x.update(action="opened"),
            lambda x: x["repository"].update(private=True),
            lambda x: x["repository"].update(owner={"login":"other"}),
            lambda x: x["pull_request"].update(user={"login":"other"}),
            lambda x: x["pull_request"].update(number=49),
            lambda x: x["pull_request"]["head"].update(repo={"full_name":"someone/other"}),
            lambda x: x["pull_request"]["base"].update(repo={"full_name":"someone/other"}),
            lambda x: x["pull_request"].update(body=m.MARKER.format(head="c"*40)),
            lambda x: x["pull_request"].update(body=m.MARKER.format(head="a"*8)),
        ):
            value = copy.deepcopy(event())
            change(value)
            with self.assertRaises(m.Refused):
                m.require_event(value, ENV)
        for change in ({"GITHUB_EVENT_NAME":"workflow_dispatch"}, {"GITHUB_RUN_ATTEMPT":"2"},
                       {"GITHUB_REPOSITORY":"other/repo"}):
            with self.assertRaises(m.Refused):
                m.require_event(event(), {**ENV,**change})


class ExactSourceTests(unittest.TestCase):
    def test_git_merge_authenticates_all_real_51_and_modified_asset_refuses(self):
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as raw:
            base = Path(raw).resolve(strict=True)
            repo = base/"repo"
            repo.mkdir()
            def git(*args):
                return subprocess.run(["git","-C",str(repo),*args], check=True,
                                      capture_output=True, timeout=15).stdout.decode().strip()
            git("init","-q","--object-format=sha1","-b","baseline")
            git("config","user.email","fixture@example.invalid")
            git("config","user.name","synthetic QA fixture")
            helpers = repo/m.PREFIX
            helpers.mkdir(parents=True)
            for name in (*m.HELPERS,"hosted.py"):
                p = helpers/name
                p.write_bytes((HERE/name).read_bytes())
                p.chmod(0o755 if name=="fixture-owned.sh" else 0o644)
            witness = json.loads((HERE/"asset-witness.json").read_bytes())
            for row in witness["files"]:
                p = repo/row["path"]
                p.parent.mkdir(parents=True,exist_ok=True)
                data = (SOURCE/row["path"]).read_bytes()
                self.assertEqual(m.blob(data),row["sha"],row["path"])
                p.write_bytes(data)
            git("add",".")
            git("commit","-qm","synthetic base with exact product assets")
            git("checkout","-qb","head")
            (repo/"head-note").write_text("head")
            git("add","head-note")
            git("commit","-qm","head")
            head = git("rev-parse","HEAD")
            git("checkout","-q","baseline")
            (repo/"base-note").write_text("base")
            git("add","base-note")
            git("commit","-qm","base")
            parent = git("rev-parse","HEAD")
            git("merge","-q","--no-ff","head","-m","synthetic merge")
            merge = git("rev-parse","HEAD")
            self.assertEqual(m.checkout_identity(repo,head,parent,merge),
                             (merge,git("rev-parse","HEAD^{tree}")))
            # Reproduce the default actions/checkout depth-1 boundary.
            # Git's commit pretty-printer hides the parent list here, but the
            # exact commit header remains readable without a network fetch.
            shallow = base/"shallow"
            subprocess.run(["git","clone","-q","--no-local","--depth","1","--branch","baseline",
                            str(repo),str(shallow)],check=True,capture_output=True,timeout=15)
            pretty=subprocess.run(["git","-C",str(shallow),"show","-s","--format=%P",merge],
                                  check=True,capture_output=True,timeout=5).stdout.strip()
            self.assertEqual(pretty,b"")
            self.assertEqual(m.checkout_identity(shallow,head,parent,merge),
                             (merge,git("rev-parse","HEAD^{tree}")))
            shallow_assets=base/"shallow-staged"
            shallow_assets.mkdir()
            m.stage_fixture(shallow,merge,shallow_assets)
            with self.assertRaises(m.Refused):
                m.checkout_identity(repo,head,parent,"d"*40)
            with self.assertRaises(m.Refused):
                m.checkout_identity(repo,"d"*40,parent,merge)
            dst=base/"staged"
            dst.mkdir()
            m.stage_fixture(repo,merge,dst)
            files=list((dst/"source").rglob("*"))
            self.assertEqual(len([p for p in files if p.is_file()]),51)
            for item in witness["files"]:
                p=dst/"source"/item["path"]
                self.assertEqual(m.blob(p.read_bytes()), item["sha"])
            # Actual same-size modified worktree is rejected by exact tree
            # identity rather than accidentally admitted by its length.
            path = repo/"desktop/ui/app.css"
            data = path.read_bytes()
            path.write_bytes(bytes([data[0]^1])+data[1:])
            refused=base/"refused"
            refused.mkdir()
            with self.assertRaises(m.Refused):
                m.stage_fixture(repo,merge,refused)
            path.write_bytes(data)
            m.stage_fixture(repo,merge,refused/"valid-again")
            # A valid exact Git tree with changed fixture assets also refuses.
            path.write_bytes(bytes([data[0]^1])+data[1:])
            git("add","desktop/ui/app.css")
            git("commit","-qm","changed asset")
            with self.assertRaises(m.Refused):
                m.stage_fixture(repo,git("rev-parse","HEAD"),base/"different-tree")


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve()
        self.host={"id":"ubuntu","version_id":"26.04","architecture":"x86_64"}
        dist=self.root/"dist"
        ev=self.root/"linux-engine-evidence"
        qa=self.root/"native-ui-evidence"
        for p in (dist,ev,qa):p.mkdir()
        self.app=dist/m.APPIMAGE
        self.app.write_bytes(b"inert fixture, not an executable or package")
        self.appsha=hashlib.sha256(self.app.read_bytes()).hexdigest()
        (dist/(m.APPIMAGE+".sha256")).write_text(self.appsha+"  "+m.APPIMAGE+"\n")
        self.notice=dist/m.NOTICES
        self.write_notice(self.appsha)
        self.engine={key:hex(i+1)[2:]*64 for i,key in enumerate(m.ENGINE_FILES)}
        abi={"schema":1,"appimage_sha256":self.appsha,"source_security_suite":"Debian trixie-security",
             "engine_package_version":"2.54.3-0+deb13u1",
             "engine":{key:{"file":file,"payload_sha256":self.engine[key]} for key,file in m.ENGINE_FILES.items()}}
        (dist/"appimage-abi.json").write_text(json.dumps(abi))
        (dist/"debian-security-webkit.txt").write_text("synthetic provenance fixture")
        (ev/"host.txt").write_text("synthetic host fixture")
        scope={"schema":1,"appimage_sha256":self.appsha,"host":self.host,"host_identity_complete":True,
               "launch_mode":"extract-and-run","ordinary_launch":"verified","eager_linkage_launch":"verified","mapped_engine":"verified"}
        self.scope=ev/"appimage-qa-scope.json"
        self.scope.write_text(json.dumps(scope))
        runtime={"appimage_sha256":self.appsha,"engine_package_version":abi["engine_package_version"],
                 "mapped_executable":"usr/bin/rusty-stack-desktop",
                 "mapped_engine":{key:{"file":m.ENGINE_FILES[key]+".1","sha256":self.engine[key]}
                                  for key in ("libwebkit2gtk-4.1.so.0","libjavascriptcoregtk-4.1.so.0")}}
        self.runtime=ev/"runtime-map.json"
        self.runtime.write_text(json.dumps(runtime))
        trace={"phaseTrace":{"fullWorkload":{"count":2}}}
        self.stock=qa/"native-linux-ui.json"
        self.stock.write_text(json.dumps({"pureFrameInteraction":trace,"controls":{"simpleInteractive":trace}}))

    def write_notice(self, sha):
        with tarfile.open(self.notice,"w:gz") as tar:
            body=json.dumps({"schema":1,"appimage":m.APPIMAGE,"appimage_sha256":sha}).encode()
            member=tarfile.TarInfo("manifest.json");member.size=len(body)
            tar.addfile(member, io.BytesIO(body))
        checksum=hashlib.sha256(self.notice.read_bytes()).hexdigest()
        (self.notice.parent/(m.NOTICES+".sha256")).write_text(checksum+"  "+m.NOTICES+"\n")

    def test_precise_artifact_ordinary_capture_and_notice_identity(self):
        _, _, result, engine=m.verify_artifact(self.root,self.host)
        self.assertEqual(result["appimageSha256"],self.appsha)
        self.assertEqual(result["noticeSha256"],hashlib.sha256(self.notice.read_bytes()).hexdigest())
        self.assertEqual(result["stockCaptureSha256"],hashlib.sha256(self.stock.read_bytes()).hexdigest())
        self.assertEqual(engine,self.engine)

    def test_modified_actual_package_or_wrong_notice_pair_refused(self):
        self.write_notice("d"*64)
        with self.assertRaises(m.Refused):
            m.verify_artifact(self.root,self.host)
        self.write_notice(self.appsha)
        self.app.write_bytes(b"modified package")
        with self.assertRaises(m.Refused):
            m.verify_artifact(self.root,self.host)

    def test_wrong_mapped_engine_and_missing_control_refused(self):
        raw=self.runtime.read_bytes()
        runtime=json.loads(raw)
        runtime["mapped_engine"]["libwebkit2gtk-4.1.so.0-FALSE"]={"sha256":"e"*64}
        runtime["mapped_engine"]["libwebkit2gtk-4.1.so.0"]["sha256"]="f"*64
        self.runtime.write_text(json.dumps(runtime))
        with self.assertRaises(m.Refused):
            m.verify_artifact(self.root,self.host)
        self.runtime.write_bytes(raw)
        self.stock.write_text(json.dumps({"pureFrameInteraction":{"phaseTrace":{"fullWorkload":{"count":1}}},"controls":{}}))
        with self.assertRaises(m.Refused):
            m.verify_artifact(self.root,self.host)

    def test_incomplete_or_positive_sanitized_fixture_receipt(self):
        _, _, evidence, engine=m.verify_artifact(self.root,self.host)
        result={"status":"preflight-observed","sourceCommit":m.FIXTURE_BASE,
                "appimageSha256":self.appsha,"engineVersion":[2,54,3],
                "engineSha256":engine["libwebkit2gtk-4.1.so.0"],"jscSha256":engine["libjavascriptcoregtk-4.1.so.0"],
                "webprocessSha256":engine["WebKitWebProcess"],"gtkSha256":"a"*64,"gtkHookSha256":"b"*64,
                "visibleControls":{"timelines":True,"layoutRendering":True,"export":True},
                "untrustedExtra":"not retained"}
        self.assertNotIn("untrustedExtra",m.fixture_result(json.dumps(result),evidence,engine))
        result["gtkHookSha256"]="wrong"
        with self.assertRaises(m.Refused):
            m.fixture_result(json.dumps(result),evidence,engine)
        result={"status":"incomplete","stage":"namespace-permission","sourceCommit":m.FIXTURE_BASE,"raw":"not retained"}
        self.assertEqual(m.fixture_result(json.dumps(result),evidence,engine),{"status":"incomplete","stage":"namespace-permission"})
        result["stage"]="arbitrary-private-text"
        with self.assertRaises(m.Refused):
            m.fixture_result(json.dumps(result),evidence,engine)


if __name__=="__main__":
    unittest.main()
