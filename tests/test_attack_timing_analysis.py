import unittest
from scripts.analyze_attack_timing import analyze_episode


class AttackTimingTests(unittest.TestCase):
    def rows(self,n):
        result_list = []
        for t_item in range(1, n + 1):
            result_list.append(dict(tick=t_item, attack=0, damage=0.0, crit=0))
        return result_list

    def test_first_gap_and_cooldown_boundary_and_sweep_are_counted_once(self):
        rows=self.rows(25)
        for t in (1,5,17):
            rows[t-1]['attack']=1
        rows[6]['damage']=2
        rows[7]['damage']=3
        rows[19]['damage']=8
        rows[19]['crit']=1
        r=analyze_episode(rows)
        self.assertEqual(r['groups']['first_unknown']['requests'],1)
        self.assertEqual(r['groups']['early']['damage_associated'],1)
        self.assertEqual(r['groups']['early']['damage'],5)
        self.assertEqual(r['groups']['cooldown_spaced']['damage_associated'],1)
        self.assertEqual(r['groups']['cooldown_spaced']['damage_and_crit'],1)

    def test_late_feedback_and_episode_end_are_separate(self):
        rows=self.rows(18)
        rows[0]['attack']=1
        rows[4]['damage']=5
        rows[16]['attack']=1
        r=analyze_episode(rows)
        self.assertEqual(r['unassigned_damage_ticks'],1)
        self.assertEqual(r['groups']['cooldown_spaced']['censored_requests'],1)
        self.assertEqual(r['groups']['cooldown_spaced']['complete_window_requests'],0)
        extended=analyze_episode(rows,window=4)
        self.assertEqual(extended['unassigned_damage_ticks'],0)

    def test_gapped_traces_are_rejected(self):
        with self.assertRaises(ValueError):
            analyze_episode(self.rows(5)[1:])


if __name__=='__main__':
    unittest.main()
