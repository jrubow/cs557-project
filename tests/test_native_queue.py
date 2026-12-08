"""Queue recovery, provenance and inactivity checks; no Minecraft required."""
import csv
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from combat_rl.native_io import save_checkpoint, sha256, write_json
from combat_rl.ppo import ActorCritic, NativePPO, PPOSettings
from scripts.run_native_study import make_jobs, resume_checkpoint, verify_completed, verify_sources
from scripts.windows_run import supervise


class NativeQueueTests(unittest.TestCase):
    def test_interrupted_two_file_save_preserves_previous_complete_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'attempt-1/latest.pt'
            agent = NativePPO(ActorCritic(2, [2], [4]), PPOSettings(n_steps=4, batch_size=4))
            agent.total_steps = 10240
            save_checkpoint(agent, target, {})
            agent.total_steps = 20480
            original_write = write_json
            def crash_after_model(path, value):
                if Path(path).name=='latest.json':
                    raise OSError('simulated interruption after replacing model')
                original_write(path, value)
            with patch('combat_rl.native_io.write_json', side_effect=crash_after_model):
                with self.assertRaises(OSError):
                    save_checkpoint(agent, target, {})
            recovered = resume_checkpoint(root)
            self.assertEqual(recovered.name, 'previous.pt')
            restored, _ = NativePPO.load(recovered)
            self.assertEqual(restored.total_steps, 10240)

    def test_budget_seed_counts_and_held_out_ranges_are_predeclared(self):
        for profile, count in [('overnight', 5), ('full', 9)]:
            jobs = make_jobs(profile)
            fresh = [j for j in jobs if j['kind']=='train' and 'condition' in j]
            self.assertEqual(len(fresh), count)
            self.assertEqual(len([j for j in fresh if j['condition']=='C']), 3)
            self.assertEqual(len(set(j['id'] for j in jobs)), len(jobs))
            self.assertTrue(all(j['first_seed'] >= 400000 for j in jobs if j['kind']=='evaluate'))
            seen = set()
            for job in jobs:
                if 'parent' in job:
                    self.assertIn(job['parent'], seen)
                seen.add(job['id'])

    def test_resumes_latest_complete_save_skips_partial_or_corrupt_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for attempt, steps, valid in [(1, 10240, True), (2, 20480, True), (3, 30720, False)]:
                target = root/f'attempt-{attempt}'/'latest.pt'
                target.parent.mkdir()
                target.write_bytes(b'checkpoint'+str(steps).encode())
                write_json(target.with_suffix('.json'), dict(timesteps=steps, checkpoint_sha256=sha256(target) if valid else 'bad'))
            self.assertEqual(resume_checkpoint(root).parent.name, 'attempt-2')

    def test_edited_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/'source/combat_rl'
            source.mkdir(parents=True)
            script = source/'ppo.py'
            script.write_text('original')
            protocol = dict(source_sha256={'combat_rl/ppo.py': sha256(script)}, imports={})
            verify_sources(root, protocol)
            script.write_text('changed')
            with self.assertRaisesRegex(RuntimeError, 'edited'):
                verify_sources(root, protocol)

    def test_eval_requires_exact_scenarios_and_unchanged_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root/'model.pt'
            model.write_bytes(b'model')
            output = root/'episodes.csv'
            with output.open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerows([['scenario_seed'], [400000], [400001]])
            write_json(output.with_suffix('.json'), dict(episodes=2, model_sha256=sha256(model)))
            job = dict(id='example', kind='evaluate', first_seed=400000, episodes=2)
            result = dict(artifact=str(output), sha256=sha256(output))
            verify_completed(job, result, model)
            model.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'provenance'):
                verify_completed(job, result, model)

    @unittest.skipUnless(os.name=='nt', 'Windows supervisor')
    def test_watchdog_recovers_stall_without_a_total_wall_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stalled = supervise([sys.executable, '-c', 'import time; time.sleep(30)'], os.environ.copy(),
                                 root/'stall.log', None, heartbeat_path=root/'missing', stall_seconds=.5)
            self.assertEqual(stalled['exit_code'], 124)
            self.assertEqual(stalled['stop_reason'], 'no_progress')
            self.assertFalse(stalled['remaining_descendant_pids'])
            heartbeat = root/'heartbeat'
            # Runs for longer than the inactivity threshold, while making progress.
            code = ('from pathlib import Path; import time; p=Path('+repr(str(heartbeat))+'); '
                    '[(p.write_text(str(i)), time.sleep(.1)) for i in range(12)]')
            live = supervise([sys.executable, '-c', code], os.environ.copy(), root/'live.log', None,
                              heartbeat_path=heartbeat, stall_seconds=.7)
            self.assertEqual(live['exit_code'], 0)
            self.assertIsNone(live['stop_reason'])


if __name__=='__main__':
    unittest.main()
