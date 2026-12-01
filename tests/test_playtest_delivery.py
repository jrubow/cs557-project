"""Exercise the Windows delivery tools in disposable directories, never real saves."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import zipfile


@unittest.skipUnless(os.name == 'nt', 'Windows PowerShell delivery tools')
class PlaytestDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cs557-playtest-')
        self.root = Path(self.temp.name)
        self.package = self.root / 'package with spaces'
        self.package.mkdir()
        self.game = self.root / 'minecraft with spaces'
        self.world = self.game / 'saves/CS557-ENDLESS-P02'
        source = Path(__file__).resolve().parents[1] / 'playtest'
        for name in ['Install.ps1', 'Collect-Results.ps1']:
            shutil.copyfile(source / name, self.package / name)
        files = {'level.dat': b'synthetic level fixture', 'cs557-protocol.json': b'{"scenario_seed":52002}',
                 'datapacks/test.mcfunction': b'synthetic datapack fixture'}
        for name, contents in files.items():
            p = self.package / 'world' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(contents)
        (self.package / 'world-sha256.json').write_text(json.dumps(
            {name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()}))
        self.video = self.root / 'synthetic recording.mp4'
        self.video.write_bytes(b'synthetic fixture; not a human result or playable video')
        self.log = self.game / 'logs/latest.log'

    def tearDown(self):
        self.temp.cleanup()

    def invoke(self, script, *args):
        # Match launching the .cmd from Explorer, without the host's PS7 modules.
        env = {k: v for k, v in os.environ.items() if k.upper() != 'PSMODULEPATH'}
        return subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
                               '-File', str(self.package / script), *map(str, args)],
                              capture_output=True, text=True, timeout=30, env=env)

    def install(self):
        result = self.invoke('Install.ps1', '-GameDirectory', self.game, '-NonInteractive')
        self.assertEqual(result.returncode, 0, result.stderr)

    def events(self, complete=True):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        content = '[00:00:00] [Render thread/INFO]: [CHAT] CS557_START: one-shot endless batch attempt started.\n'
        if complete:
            content += '[00:03:00] [Render thread/INFO]: [CHAT] CS557_RESULT kills=42 batches=14 ticks=3851 reason=death\n'
        self.log.write_text(content)

    def collect(self):
        return self.invoke('Collect-Results.ps1', '-VideoPath', self.video,
                           '-OutputDirectory', self.root / 'exports')

    def test_install_does_not_overwrite_existing_world(self):
        self.world.mkdir(parents=True)
        marker = self.world / 'level.dat'
        marker.write_bytes(b'existing world')
        result = self.invoke('Install.ps1', '-GameDirectory', self.game, '-NonInteractive')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(marker.read_bytes(), b'existing world')
        self.assertFalse((self.package / 'installation.json').exists())

    def test_complete_attempt_export_preserves_video_and_score(self):
        self.install()
        self.events()
        result = self.collect()
        self.assertEqual(result.returncode, 0, result.stderr)
        archive, = (self.root / 'exports').glob('*.zip')
        with zipfile.ZipFile(archive) as z:
            score_name, = [n for n in z.namelist() if n.endswith('/result.json')]
            score = json.loads(z.read(score_name).decode('utf-8-sig'))
            self.assertEqual((score['participant'], score['kills'], score['batches_completed'],
                              score['elapsed_game_seconds']), ('P02', 42, 14, 192.55))
            self.assertTrue(score['video_review_pending'])
            video_name, = [n for n in z.namelist() if n.endswith('.mp4')]
            self.assertEqual(z.read(video_name), self.video.read_bytes())

    def test_incomplete_attempt_and_modified_pack_are_not_exported(self):
        self.install()
        self.events(complete=False)
        self.assertNotEqual(self.collect().returncode, 0)
        self.events()
        (self.world / 'datapacks/test.mcfunction').write_text('changed')
        self.assertNotEqual(self.collect().returncode, 0)
        self.assertFalse((self.root / 'exports').exists())

    def test_open_world_is_not_collected(self):
        self.install()
        self.events()
        # Windows denies the exclusive lock probe while this handle remains open.
        with (self.world / 'session.lock').open('wb'):
            self.assertNotEqual(self.collect().returncode, 0)
        self.assertFalse((self.root / 'exports').exists())


if __name__ == '__main__':
    unittest.main()
