"""Conversion correctness and common plotting semantics, with no simulator."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from combat_rl.legacy_logs import action_offset, convert_session, read_table, verify_session, write_table
from combat_rl.training_curves import read_episodes, episode_bins, curve_statistics


class ExperimentLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.progress = self.root/'progress.csv'
        self.monitor = self.root/'episodes.monitor.csv'
        rows = [
            {'time/iterations':'1', 'time/total_timesteps':'104', 'time/time_elapsed':'2',
             'train/entropy_loss':'', 'train/n_updates':'', 'train/loss':''},
            {'time/iterations':'2', 'time/total_timesteps':'108', 'time/time_elapsed':'4',
             'train/entropy_loss':'-1.250000', 'train/n_updates':'260', 'train/loss':'0.3'},
            {'time/iterations':'3', 'time/total_timesteps':'112', 'time/time_elapsed':'6',
             'train/entropy_loss':'-1.00e-05', 'train/n_updates':'270', 'train/loss':'0.2'},
        ]
        write_table(self.progress, list(rows[0]), rows)
        self.monitor.write_text('#{"t_start": 1234, "env_id": null}\n'
            'r,l,t,kills,elapsed_seconds,batches_completed\n3.2,5,2.5,1,1.0,0\n4.7,6,5.9,3,1.2,1\n')
        self.target = self.root/'canonical'

    def test_continuation_offsets_and_missing_measurements(self):
        meta = convert_session(self.progress,self.monitor,self.target,identity={'condition':'C','seed':2})
        self.assertEqual(meta['starting_steps'],100)
        self.assertEqual(meta['rollout_actions'],4)
        self.assertEqual(meta['implementation'],'stable-baselines3')
        rows = read_episodes(self.target/'episodes.csv')
        self.assertEqual([int(r['total_steps']) for r in rows],[105,111])
        self.assertEqual(rows[0]['wall_seconds'],'2.5')
        self.assertEqual(rows[0]['elapsed_seconds'],'1.0')
        self.assertEqual(rows[0]['waves_completed'],'')
        self.assertEqual(rows[0]['damage_dealt'],'')
        self.assertEqual(rows[1]['batches_completed'],'1')
        self.assertEqual(meta['sources'][0]['comments'],['#{"t_start": 1234, "env_id": null}'])

    def test_entropy_epoch_counter_and_metric_alignment(self):
        convert_session(self.progress,self.monitor,self.target)
        _,rows,_ = read_table(self.target/'updates.csv')
        self.assertEqual(rows[0]['entropy'],'')
        self.assertEqual(rows[0]['metric_steps'],'')
        self.assertEqual(float(rows[1]['entropy']),1.25)
        self.assertEqual(rows[1]['metric_steps'],'104')
        self.assertEqual(rows[1]['optimizer_epochs'],'260')
        self.assertEqual(rows[1]['updates'],'')
        self.assertEqual(rows[1]['native_steps'],'')
        self.assertEqual(rows[1]['loss'],'')
        self.assertEqual(rows[1]['last_minibatch_loss'],'0.3')
        verify_session(self.progress,self.monitor,self.target)

    def test_tampering_is_rejected_and_originals_are_retained(self):
        convert_session(self.progress,self.monitor,self.target)
        self.assertTrue(self.progress.is_file())
        self.assertTrue(self.monitor.is_file())
        p=self.target/'episodes.csv'
        p.write_text(p.read_text().replace('3.2','3.9'))
        with self.assertRaisesRegex(ValueError,'hash changed'):
            verify_session(self.progress,self.monitor,self.target)

    def test_reconversion_does_not_overwrite(self):
        convert_session(self.progress,self.monitor,self.target)
        with self.assertRaises(FileExistsError):
            convert_session(self.progress,self.monitor,self.target)

    def test_inconsistent_offsets_rejected(self):
        rows=[{'time/iterations':str(i),'time/total_timesteps':str(n)} for i,n in [(1,104),(2,108),(3,113)]]
        with self.assertRaises(ValueError):action_offset(rows)

    def test_extra_columns_cannot_be_silently_dropped(self):
        fields,rows,_=read_table(self.progress)
        for row in rows:row['train/unrecognized']='1'
        write_table(self.progress,fields+['train/unrecognized'],rows)
        with self.assertRaisesRegex(ValueError,'Unmapped'):
            convert_session(self.progress,self.monitor,self.target)

    def test_monitor_cannot_exceed_recorded_progress(self):
        self.monitor.write_text(self.monitor.read_text().replace('4.7,6,','4.7,60,'))
        with self.assertRaisesRegex(ValueError,'extend beyond'):
            convert_session(self.progress,self.monitor,self.target)

    def test_bin_boundaries_and_explicit_rollout_overshoot(self):
        rows=[dict(total_steps=n,waves_completed=w,kills=k) for n,w,k in
              [(1,0,0),(50000,1,1),(50001,2,3),(100000,3,6),(100001,5,15)]]
        dropped=episode_bins(rows,end_step=100000)
        folded=episode_bins(rows,end_step=100000,overflow='fold')
        self.assertEqual([r['episodes'] for r in dropped],[2,2])
        self.assertEqual([r['episodes'] for r in folded],[2,3])
        self.assertEqual(dropped[1]['waves'],2.5)
        self.assertEqual(folded[1]['kills'],8.0)

    def test_missing_wave_metric_is_not_zero(self):
        rows=[dict(total_steps=10,waves_completed='',kills='3')]
        result=episode_bins(rows)
        self.assertEqual(result[0]['waves'],'')
        self.assertEqual(result[0]['kills'],3)

    def test_curve_weights_seeds_equally_and_rejects_duplicates(self):
        rows=[dict(condition='C',seed=s,end_step=50000,episodes=n,waves=w)
              for s,n,w in [(0,1000,0),(1,10,2)]]
        steps,means,sd=curve_statistics(rows,'C','waves',expected_seeds=2)
        self.assertEqual(means.tolist(),[1])
        self.assertAlmostEqual(sd[0],2**.5)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            curve_statistics(rows+rows[:1],'C','waves')
        with self.assertRaisesRegex(ValueError,'different action bins'):
            curve_statistics(rows+[dict(condition='C',seed=0,end_step=100000,waves=2)],'C','waves')

    def test_origins_cannot_be_pooled(self):
        rows=[dict(condition='C',seed=i,end_step=50000,waves=i,implementation=origin)
              for i,origin in enumerate(['stable-baselines3','project-owned-ppo'])]
        with self.assertRaisesRegex(ValueError,'implementations separately'):
            curve_statistics(rows,'C','waves')


if __name__=='__main__':unittest.main()
