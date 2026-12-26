"""Mock lifecycle checks. PG200_EXIT_SMOKE / PG200_EXIT_STREAM opt into Edge."""
import json
import io
from contextlib import redirect_stdout
from hashlib import sha256
import os
import re
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import run_view as viewer

FLAGS = getattr(sp,"CREATE_NO_WINDOW",0)
CONFIG = (12,["depth-xyz"],False,True,True)


class Shutdown(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pg200-exit-test-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root/".sim_out/v19"
        self.enterContext(patch.object(viewer,"OUT",self.out))
        self.node = shutil.which("node")
        self.assertTrue(self.node)

    def mock(self, mode, maximum=6):
        cmd = [self.node, str(Path(__file__).with_name("mock_present.cjs")), str(self.root), mode]
        config=(20,*CONFIG[1:]) if mode=="stream" else CONFIG
        station=mode in ("edge","stream")
        if station:
            folder=self.root/"contest_20000101_000000_000000"
            folder.mkdir()
            process=Mock()
            process.poll.return_value=None
            def finish(timeout):
                self.assertTrue((folder/"stop").exists())
                for name in ("trace.json","summary.json"):
                    (folder/name).touch()
                return 0
            process.wait.side_effect=finish
            def stop(log,timeout):
                viewer.stop_session(process,folder,log,timeout,config)
            with patch.object(viewer,"RESULTS",self.root):
                self.raw=viewer.supervise(cmd,maximum,FLAGS,stop=stop,minimum=config[0])
        else:
            self.raw=viewer.supervise(cmd,maximum,FLAGS)
        self.assertNotIn("private text",self.raw[2])
        return viewer.check_client(*self.raw,*config,station=station)

    def test_complete(self):
        audit,capture = self.mock("ok")
        self.assertIsNotNone(capture,audit)
        name,payload = capture
        result=json.loads(payload)
        self.assertEqual(result["views"][0]["trace"]["duration"],12000)
        self.assertEqual(result["shutdown"]["edge_exit_code"],0)
        self.assertEqual(len(list(self.out.glob("browser_*.json"))),0)
        for args in ((13,*CONFIG[1:]),(12,["depth-xyz","xyz"],*CONFIG[2:]),(*CONFIG[:-1],False)):
            self.assertIsNone(viewer.check_client(*self.raw,*args)[1])
        self.assertIsNone(viewer.check_client(0,"client_timeout",self.raw[2],*CONFIG)[1])
        self.assertIsNone(viewer.check_client(1,None,self.raw[2],*CONFIG)[1])
        self.assertIsNone(viewer.check_client(0,None,self.raw[2].replace("closed",""),*CONFIG)[1])
        for event in ("quiesced","exited","drained","disconnected","closed"):
            self.assertIsNone(viewer.check_client(0,None,self.raw[2].replace(event,""),*CONFIG)[1])
        for event in ("detached","disconnected","closed"):
            late = re.sub("client-step "+event+r" \d+","client-step "+event+" 100000",self.raw[2])
            self.assertIsNone(viewer.check_client(0,None,late,*CONFIG)[1])
        draft = self.out/audit["diagnostic"]
        data = json.loads(draft.read_bytes())
        data["report"]["views"][0]["trace"]["after"][0][0] -= 100.
        changed = json.dumps(data).encode("ascii")
        draft.write_bytes(changed)
        self.assertIsNone(viewer.check_client(*self.raw,*CONFIG)[1])
        output = self.raw[2].replace(audit["diagnostic_sha"],sha256(changed).hexdigest())
        self.assertIsNone(viewer.check_client(0,None,output,*CONFIG)[1])

    def test_failure_after_capture(self):
        for mode,reason in (("page","page_close_timeout"),("browser","browser_close_timeout"),
                            ("pausewait","page_close_timeout"),("pausefailed","page_close_failed"),
                            ("exitwait","edge_exit_timeout"),("drainwait","pipe_drain_timeout"),
                            ("cleanupwait","browser_cleanup_timeout"),
                            ("rejected","browser_close_failed"),("deadline","browser_close_timeout")):
            with self.subTest(mode=mode):
                audit,capture = self.mock(mode,1.5 if mode=="deadline" else 6)
                self.assertIsNone(capture)
                self.assertEqual(audit["reason"],reason,audit)
                data = json.loads((self.out/audit["diagnostic"]).read_bytes())
                self.assertFalse(data["qualified"] or data["images"])
                self.assertEqual(data["report"]["views"][0]["trace"]["ids"],[50,51])
                self.assertEqual(len(list(self.out.glob("browser_*.json"))),0)

    def test_abnormal(self):
        for mode in ("killed","nonzero","signal","premature","missing"):
            with self.subTest(mode=mode):
                audit,capture = self.mock(mode)
                self.assertIsNone(capture)
                self.assertNotEqual(audit["returncode"],0)
                self.assertEqual(audit["reason"],"browser_close_failed" if mode=="missing"
                                 else "abnormal_edge_exit")

    def test_slow_natural_exit(self):
        audit,capture = self.mock("slow")
        self.assertIsNotNone(capture,audit)
        ticks = dict(audit["client_steps"])
        self.assertGreater(ticks["exited"]-ticks["disconnected"],30)

    @unittest.skipUnless(os.environ.get("PG200_EXIT_SMOKE")=="1" and os.name=="nt",
                         "opt-in Windows headless Edge lifecycle only")
    def test_blank_edge(self):
        audit,capture = self.mock("edge",maximum=54)
        self.assertIsNotNone(capture,audit)
        details=json.loads(capture[1])["shutdown"]
        self.assertTrue(details["win_job_empty"])
        print("about:blank shutdown",details,flush=True)

    @unittest.skipUnless(os.environ.get("PG200_EXIT_STREAM")=="1" and os.name=="nt",
                         "opt-in Windows loopback Canvas + WebGL2 shutdown only")
    def test_stream_edge(self):
        audit,capture = self.mock("stream",maximum=74)
        self.assertIsNotNone(capture,audit)
        details=json.loads(capture[1])["shutdown"]
        self.assertTrue(details["win_job_empty"])
        line=re.search(r"^synthetic-only (\d+) (\d+) (\d+) (\d+)\s*$",self.raw[2],re.M)
        self.assertIsNotNone(line)
        elapsed,frames,count,inflight=map(int,line.groups())
        self.assertGreaterEqual(elapsed,20000)
        self.assertGreaterEqual(frames,300)
        self.assertEqual(count,frames*2304*1024)
        print("synthetic 2D+WebGL2 only",dict(elapsed_ms=elapsed,frames=frames,bytes=count,
              inflight=inflight,shutdown=details),flush=True)

    def test_partial(self):
        for mode in ("short","early"):
            audit,capture = self.mock(mode)
            self.assertIsNone(capture)
            self.assertNotIn("diagnostic",audit)
        self.assertFalse(self.out.exists())

    def test_denied(self):
        with patch.object(viewer,"owned_client",side_effect=OSError("private text")):
            audit,capture = self.mock("ok")
        self.assertIsNone(capture)
        self.assertEqual(audit["reason"],"client_isolation")
        self.assertEqual(audit["client_steps"],[])
        self.assertFalse(self.out.exists())

    def orchestrate(self, mode, server_code=0):
        self.out.mkdir(parents=True)
        station = "contest_20000101_000000_000000"
        proof = "proof19_20000101_000000_000000"
        folder = self.root/station
        folder.mkdir()
        start = dict(trial19=proof, registered=True, history=False, split_surface=True)
        supervise, popen = viewer.supervise,sp.Popen
        def synthetic(command,maximum,flags,**kwargs):
            self.assertEqual(kwargs.pop("minimum"),12)
            mock = [self.node,str(Path(__file__).with_name("mock_present.cjs")),str(self.root),mode]
            return supervise(mock,5,flags,**kwargs)
        def station_only(command,stdout,**opts):
            if command[0]==self.node:
                return popen(command,stdout=stdout,**opts)
            self.assertIn("--chart",command)
            self.assertIn("--split-surface",command)
            stdout.write((station+"\nhttp://127.0.0.1:18719/\n").encode("ascii"))
            stdout.flush()
            process = Mock(returncode=server_code)
            process.poll.return_value = None
            def finish(timeout):
                self.assertTrue((folder/"stop").exists())
                if mode=="badanchor":
                    self.assertEqual(timeout,20)  # Final cleanup only.
                process.poll.return_value = server_code
                (folder/"summary.json").touch()
                if mode!="missingtrace":
                    (folder/"trace.json").touch()
                return server_code
            process.wait.side_effect=finish
            return process
        with patch.object(viewer,"RESULTS",self.root), patch.object(viewer,"get",return_value=start), \
                patch.object(viewer,"supervise",side_effect=synthetic), \
                patch.object(viewer,"save",return_value="abort.json") as save, \
                patch.object(sp,"Popen",side_effect=station_only), patch.object(sp,"run"), \
                patch.object(viewer.verify_chain,"run",return_value="checked") as verify, \
                redirect_stdout(io.StringIO()):
            def run():
                return viewer.run(proof,12,["depth-xyz"],False,"iocp",18719,
                                  pipeline=True,lead=True,split_surface=True)
            if mode=="ok" and not server_code:
                self.assertEqual(run(),"checked")
                verify.assert_called_once()
                save.assert_not_called()
                browser = self.out/verify.call_args.args[1]
                result=json.loads(browser.read_bytes())
                self.assertEqual(result["views"][0]["trace"]["duration"],12000)
                self.assertGreaterEqual(result["shutdown"]["station_drain_ms"],0)
                self.assertEqual(list(self.out.glob("diagnostic_*")),[])
            else:
                with self.assertRaises(viewer.ClientError):
                    run()
                verify.assert_not_called()
                self.assertEqual(list(self.out.glob("browser_*.json")),[])
                self.assertEqual(save.call_args.args[0],"aborted_view")
                record = save.call_args.args[1]
                self.assertTrue(record["split_surface"] and record["lead"])
                self.assertFalse(record["qualified"] or record["images"])
                self.assertEqual(record["reason"],"browser_close_timeout" if mode=="browser" else "station_stop_failed")
                self.assertEqual("stationstopped" in dict(record["client_steps"]),mode=="browser")
                if os.name=="nt":
                    self.assertTrue(record["job_tail"]["node_exited"])
            self.assertTrue((self.root/station/"stop").exists())

    def test_orchestration(self):
        self.orchestrate("ok")

    def test_browser_failure(self):
        self.orchestrate("browser")

    def test_station_failure(self):
        self.orchestrate("ok",1)

    def test_anchor_not_ready_for_stop(self):
        self.orchestrate("badanchor")

    def test_missing_trace(self):
        self.orchestrate("missingtrace")

    @unittest.skipUnless(os.name=="nt","Windows anonymous job")
    def test_child_reaped(self):
        # A newly created child holds an exclusive test file open longer
        # than its parent. Job closure must release it promptly.
        lock = self.root/"isolated.tmp"
        code = ("import sys,time; f=open(sys.argv[1],'xb'); print('ready',flush=True); time.sleep(8)")
        owner = ("import sys,subprocess as s; assert sys.stdin.buffer.read()==b'GO\\n';"
                 "proc=s.Popen([sys.executable,'-I','-S','-c',sys.argv[1],sys.argv[2]],"
                 "stdout=s.PIPE,creationflags=s.CREATE_NO_WINDOW);"
                 "print(proc.stdout.readline().decode().strip(),flush=True)")
        args = [sys.executable,"-I","-S","-c",owner,code,str(lock)]
        tail = {}
        rc,issue,stdout = viewer.supervise(args,5,FLAGS,job_tail=tail)
        self.assertEqual((rc,issue,stdout.strip()),(0,"client_descendants","ready"))
        self.assertGreaterEqual(tail["active"],1)
        self.assertTrue(tail["node_exited"])
        self.assertTrue(lock.exists())
        end = time.monotonic()+2.
        while True:
            try:
                lock.unlink()
                break
            except PermissionError:
                if time.monotonic()>=end:
                    raise
                time.sleep(.02)


if __name__=="__main__":
    unittest.main()
