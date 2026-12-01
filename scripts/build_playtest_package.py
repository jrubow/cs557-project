"""Build a small Windows playtest ZIP; Minecraft itself is not redistributed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def build_package(output, template):
    import nbtlib
    from combat_rl.native_human_pack import build_pack

    root = Path(__file__).resolve().parents[1]
    demo_path = root / 'reports/meeting-20261125/media/batch-42-kills.episode.json'
    demo = json.loads(demo_path.read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=False)
    world = output / 'world'
    world.mkdir()
    protocol = build_pack(world / 'datapacks/cs557_human', demo['model_config'], demo['scenario_seed'])
    level = nbtlib.load(template)
    data = level['Data']
    if str(data['Version']['Name']) != '1.21':
        raise ValueError('Template must be a Minecraft Java 1.21 level.dat')
    data.pop('Player', None)
    data['LevelName'] = nbtlib.String('CS557 COLLABORATOR - Endless')
    data['allowCommands'] = nbtlib.Byte(1)
    data['SpawnX'], data['SpawnY'], data['SpawnZ'] = map(nbtlib.Int, [0, 65, 0])
    data['SpawnAngle'] = nbtlib.Float(protocol['initial_yaw'])
    data['DayTime'], data['Time'], data['LastPlayed'] = map(nbtlib.Long, [18000, 0, 0])
    data['GameType'] = nbtlib.Int(0)
    data['hardcore'] = nbtlib.Byte(0)
    data['Difficulty'] = nbtlib.Byte(2)
    data['raining'] = data['thundering'] = nbtlib.Byte(0)
    data['GameRules']['spawnRadius'] = nbtlib.String('0')
    data['DataPacks']['Enabled'] = nbtlib.List[nbtlib.String](['vanilla', 'file/cs557_human'])
    data['ScheduledEvents'] = nbtlib.List[nbtlib.Compound]([])
    data['CustomBossEvents'] = nbtlib.Compound()
    # Only level configuration is copied. No terrain, players, scores, or completed attempt.
    level.save(world / 'level.dat')
    protocol.update(task='native_human_endless_batch', attempts=1, practice_attempts=0,
                    limit_game_seconds=300, batch_size=3, weapon='iron_sword', armor='iron',
                    healing=False, minecraft_version='1.21',
                    comparison='New collaborator demonstration; keep separate from P01 and best-of-three agent showcase.',
                    template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(),
                    agent_demo_model_sha256=demo['model_sha256'])
    (world / 'cs557-protocol.json').write_text(json.dumps(protocol, indent=2) + '\n', encoding='utf-8')
    hashes = {p.relative_to(world).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(world.rglob('*')) if p.is_file()}
    (output / 'world-sha256.json').write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf-8')
    for name in ['Install.cmd', 'Install.ps1', 'Collect-Results.cmd', 'Collect-Results.ps1', 'START-HERE.txt']:
        shutil.copyfile(root / 'playtest' / name, output / name)
    archive = output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file(): z.write(p, Path(output.name) / p.relative_to(output))
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--template', type=Path, required=True)
    args = parser.parse_args()
    print(build_package(args.output, args.template))
