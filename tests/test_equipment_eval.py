import copy
import unittest
from combat_rl.config import load_config
from combat_rl.equipment_eval import PROFILES, changed_config


class EquipmentProtocolTests(unittest.TestCase):
    def test_only_one_equipment_component_changes_and_input_stays_frozen(self):
        base = load_config("configs/comparison.json")
        original = copy.deepcopy(base)
        for profile in PROFILES:
            result = changed_config(base, profile)
            changed_list = []
            for k_item in base['environment']:
                if result['environment'][k_item] != base['environment'][k_item]:
                    changed_list.append(k_item)
            changed = changed_list
            self.assertEqual(len(changed), 0 if profile == "iron_reference" else 1)
            self.assertTrue(set(changed) <= {"weapon", "armor"})
            result["environment"]["weapon"] = base["environment"]["weapon"]
            result["environment"]["armor"] = base["environment"]["armor"]
            self.assertEqual(result, base)
        self.assertEqual(base, original)
