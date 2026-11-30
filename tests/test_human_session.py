"""Human input and pre-episode gating, using SDL's offscreen driver."""
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
from collections import defaultdict
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import pygame
from combat_rl.human import keyboard_action, wait_until_ready
from combat_rl.task import COMPACT_NVECS
from combat_rl.human_session import require_idle


class HumanInterfaceTests(unittest.TestCase):
    def test_starting_runtime_blocks_session_before_socket_opens(self):
        process=SimpleNamespace(info=dict(pid=999999,name="python.exe",cmdline=["python", "-m", "combat_rl.equipment_eval"]))
        with patch("psutil.process_iter", return_value=[process]):
            with self.assertRaisesRegex(RuntimeError,"active"):
                require_idle()

    def test_simultaneous_controls_stay_in_policy_action_space(self):
        keys=defaultdict(bool, {key:True for key in [pygame.K_s, pygame.K_a, pygame.K_RIGHT,
             pygame.K_LCTRL, pygame.K_UP, pygame.K_SPACE, pygame.K_LSHIFT, pygame.K_f]})
        action=keyboard_action(keys, pygame)
        self.assertEqual(action.tolist(), [2,1,4,0,1,1,1])
        self.assertTrue(all(0 <= a < n for a,n in zip(action,COMPACT_NVECS)))

    def test_ready_screen_can_begin_or_abort_without_environment(self):
        pygame.init()
        try:
            screen=pygame.display.set_mode((700,650))
            font=pygame.font.Font(None,20)
            for key,expected in [(pygame.K_RETURN,True),(pygame.K_ESCAPE,False)]:
                pygame.event.clear()
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN,key=key))
                self.assertEqual(wait_until_ready(screen,font,0,5,pygame),expected)
        finally:
            pygame.quit()
