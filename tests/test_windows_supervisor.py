"""the supervisor still saves what happened if cleanup breaks, keep the real child exit results"""
import os
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

from scripts import windows_run as w


class SupervisorTests(unittest.TestCase):
    def test_reused_descendant_pid_is_not_waited_on_or_reported_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            process=Mock(pid=123,returncode=0)
            process.poll.side_effect=[None,0,0,0]
            root=Mock(pid=123)
            root.is_running.return_value=True
            old_child=Mock(pid=456)
            old_child.create_time.return_value=1.0
            old_child.is_running.return_value=False  # psutil says the process is gone or its PID got handed to somebody else
            root.children.return_value=[old_child]
            with patch.object(w.subprocess,'Popen',return_value=process), \
                 patch.object(w.psutil,'Process',return_value=root), \
                 patch.object(w.psutil,'wait_procs',side_effect=lambda children,timeout: ([],children)) as wait, \
                 patch.object(w.time,'sleep'):
                record=w.supervise(['python','-m','example'],{},Path(tmp)/'reuse.log',30)
            wait.assert_called_once_with([],timeout=10)
            old_child.kill.assert_not_called()
            self.assertEqual(record['remaining_descendant_pids'],[])
            self.assertEqual(record['exit_code'],0)

    @unittest.skipUnless(os.name=='nt','Windows process flags')
    def test_real_success_and_failure_have_durable_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            for code in (0,7):
                path=Path(tmp)/f'{code}.log'
                record=w.supervise([sys.executable,'-c',f'print("child"); raise SystemExit({code})'],
                                   os.environ.copy(),path,30)
                self.assertEqual(json.loads(path.with_suffix('.status.json').read_text()),record)
                self.assertEqual(record['exit_code'],code)
                self.assertEqual(record['child_exit_code'],code)
                self.assertEqual(record['remaining_descendant_pids'],[])
                self.assertEqual(record['supervisor_errors'],[])
                self.assertIn('child',path.read_text())

    def test_cleanup_failure_writes_failure_not_missing_or_fake_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            child=Mock(pid=123,returncode=0)
            child.poll.return_value=0
            root=Mock(pid=123)
            root.is_running.side_effect=w.psutil.AccessDenied(123)
            with patch.object(w.subprocess,'Popen',return_value=child), \
                 patch.object(w.psutil,'Process',return_value=root), \
                 patch.object(w.psutil,'wait_procs',return_value=([],[])):
                path=Path(tmp)/'failed.log'
                record=w.supervise(['python','-m','example'],{},path,30)
            self.assertEqual(record['child_exit_code'],0)
            self.assertEqual(record['exit_code'],1)
            self.assertTrue(record['supervisor_errors'])
            saved=json.loads(path.with_suffix('.status.json').read_text())
            self.assertEqual(saved['exit_code'],1)
            self.assertTrue(saved['supervisor_errors'])


if __name__=='__main__':
    unittest.main()
