"""Host-only controls. No model, wheels, network, or user files required."""
import copy
import importlib.util
import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path

def load_module(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

acq=load_module("acquire")
qual=load_module("qualify")

class Proof(unittest.TestCase):
    def worker(self,code):
        return subprocess.Popen([sys.executable,"-I","-c",code],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                start_new_session=True,env={"PATH":"/usr/bin:/bin"})
    def test_real_child_receipt(self):
        child=self.worker("import sys; print(sys.stdin.readline().strip(),flush=True)")
        self.assertEqual(qual.bounded_worker_result(child,["continue"],2),b"continue\n")
        self.assertEqual(child.returncode,0)
    def test_real_child_timeout_exact_reap(self):
        child=self.worker("import time;time.sleep(30)")
        with self.assertRaisesRegex(RuntimeError,"timed out"):
            qual.bounded_worker_result(child,[],.1)
        self.assertEqual(child.returncode,-9)
    def test_real_child_output_bound(self):
        child=self.worker("import sys;sys.stdout.write('x'*1000000);sys.stdout.flush()")
        with self.assertRaisesRegex(RuntimeError,"exceeded bound"):
            qual.bounded_worker_result(child,[],2,64)
        self.assertEqual(child.returncode,-9)
    def test_real_child_diagnostic_bound(self):
        child=self.worker("import sys;sys.stderr.write(\'x\'*1000000);sys.stderr.flush()")
        with self.assertRaisesRegex(RuntimeError,"diagnostics exceeded bound"):
            qual.bounded_worker_result(child,[],2)
        self.assertEqual(child.returncode,-9)
    def test_leader_exit_with_closed_stdio_live_descendant_rejected_and_cleaned(self):
        read_fd,write_fd=os.pipe()
        script=("import os,subprocess,sys;"
                "p=subprocess.Popen([sys.executable,'-I','-c','import time;time.sleep(30)'],"
                "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);"
                "os.write(int(sys.argv[1]),str(p.pid).encode());os.close(int(sys.argv[1]))")
        child=subprocess.Popen([sys.executable,"-I","-c",script,str(write_fd)],
                               stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                               start_new_session=True,pass_fds=(write_fd,))
        os.close(write_fd)
        descendant=None
        try:
            with self.assertRaisesRegex(RuntimeError,"live same-group descendants"):
                qual.bounded_worker_result(child,[],2)
            descendant=int(os.read(read_fd,32))
            try:
                state=Path(f"/proc/{descendant}/stat").read_text().rsplit(")",1)[-1].split()[0]
                self.assertIn(state,("Z","X"))
            except FileNotFoundError:
                pass
        finally:
            if descendant is None:
                raw=os.read(read_fd,32)
                if raw: descendant=int(raw)
            os.close(read_fd)
            if descendant is not None:
                # Only fixture-owned process; cleanup safety if a negative
                # assertion failed before the supervisor could terminate it.
                try:
                    stat=Path(f"/proc/{descendant}/stat").read_text().rsplit(")",1)[-1].split()
                    if int(stat[2])==child.pid and stat[0] not in ("Z","X"):
                        os.kill(descendant,signal.SIGKILL)
                except FileNotFoundError: pass
    def test_real_child_failed_exit(self):
        child=self.worker("import sys;sys.exit(3)")
        with self.assertRaisesRegex(RuntimeError,"worker failed"):
            qual.bounded_worker_result(child,[],2)
        self.assertEqual(child.returncode,3)
    def test_bounded_duplicate_and_nonfinite_receipt(self):
        for raw in (b'{"step":1,"step":2}',b'{"loss":NaN}',b'{}'*5000):
            with self.assertRaises((ValueError,RuntimeError)):qual.parse_json(raw,4096)
    def manifest(self):
        wheels=[]
        for p,v in acq.ROOTS.items():
            if p=="torch":
                wheels.append({**acq.TORCH,"package":p,"version":v,"source":"torch","expandedBytes":752615864})
            else:
                wheels.append({"name":p+"-synthetic.whl","package":p,"version":v,
                               "source":"pypi","url":"https://files.pythonhosted.org/synthetic.whl",
                               "size":1,"sha256":"a"*64,"expandedBytes":1})
        return {"schema":acq.SCHEMA,"commit":"1"*40,"base":acq.BASE,"assets":acq.ASSETS,
                "roots":acq.ROOTS,"interpreter":acq.interpreter(),"acquisitionRun":"42",
                "acquisitionAttempt":1,"wheels":wheels}
    def test_manifest_identity_and_refusal(self):
        root=self.manifest()
        self.assertEqual(len(acq.validate_manifest(root,"1"*40)),len(acq.ROOTS))
        for edit in (lambda x:x.update(commit="2"*40),
                     lambda x:x["wheels"].pop(),
                     lambda x:x["interpreter"].update(binarySha256="0"*64),
                     lambda x:x.update(acquisitionAttempt=2),
                     lambda x:x.update(acquisitionRun="bad"),
                     lambda x:x["wheels"].append(x["wheels"][0]),
                     lambda x:x["wheels"][1].update(url="https://example.net/file"),
                     lambda x:x["wheels"][1].update(version="1;anything"),
                     lambda x:x["wheels"][0].update(sha256="0"*64)):
            x=copy.deepcopy(root);edit(x)
            with self.assertRaises(ValueError):acq.validate_manifest(x,"1"*40)
    def test_acquisition_run_metadata_required(self):
        repo="owner/rusty"
        commit="1"*40
        run={"id":42,"head_sha":commit,"run_attempt":1,"event":"workflow_dispatch","status":"completed",
             "path":".github/workflows/desktop.yml","repository":{"full_name":repo},
             "head_repository":{"full_name":repo},"conclusion":"failure"}
        job={"name":"Linux CPU training qualification","conclusion":"success","id":99,"steps":[
             {"name":"Acquire wheel and base bodies without executing dependency code","conclusion":"success"},
             {"name":"Evidence of record","conclusion":"success"},
             {"name":"Offline worker qualification (fail closed without network namespace)","conclusion":"skipped"}]}
        jobs={"total_count":1,"jobs":[job]}
        self.assertEqual(acq.verify_acquisition_run(run,jobs,repo,commit,"42")["jobId"],99)
        for key,value in (("event","pull_request"),("head_sha","2"*40),("run_attempt",2),
                          ("path",".github/workflows/other.yml"),("status","in_progress")):
            bad=copy.deepcopy(run);bad[key]=value
            with self.assertRaises(ValueError):acq.verify_acquisition_run(bad,jobs,repo,commit,"42")
        bad=copy.deepcopy(jobs);bad["jobs"][0]["steps"][0]["conclusion"]="skipped"
        with self.assertRaises(ValueError):acq.verify_acquisition_run(run,bad,repo,commit,"42")
    def test_source_host_controls(self):
        for url,category in (("http://pypi.org/x","pypi"),("https://pypi.org.evil.test/x","pypi"),
                             ("https://a:h@pypi.org/x","pypi"),("https://huggingface.co.evil/x","model")):
            with self.assertRaises(ValueError):acq.approved_url(url,category)

if __name__=="__main__":
    unittest.main()
