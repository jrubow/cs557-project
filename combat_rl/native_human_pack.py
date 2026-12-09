"""make a Minecraft 1.21 world for one endless-group try with normal human controls"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from combat_rl.endless import EndlessCombatEnv
from combat_rl.env import arena_commands


def build_pack(destination, config, seed=52002, *, qa=False, batches=200):
    destination.mkdir(parents=True, exist_ok=False)
    def json_file(rel, value):
        path=destination/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    def function(name, commands):
        path=destination/'data/cs557/function'/f'{name}.mcfunction'
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('\n'.join(commands)+'\n',encoding='utf-8')
    json_file('pack.mcmeta',{'pack':{'pack_format':48,'description':'CS557 one-shot human endless arena'}})
    json_file('data/minecraft/tags/function/load.json',{'values':['cs557:load']})
    json_file('data/minecraft/tags/function/tick.json',{'values':['cs557:tick']})
    env=EndlessCombatEnv(copy.deepcopy(config),mode='batch',batch_size=3,max_seconds=300)
    env.np_random=np.random.default_rng(seed)
    yaw=float(env.np_random.uniform(-180,180))
    spawn_commands_list = []
    for item_item in range(batches):
        spawn_commands_list.append(env._spawn_commands(3))
    spawn_commands = spawn_commands_list
    player='@a[limit=1]'
    function('load',[
        'scoreboard objectives add cs_state dummy',
        'scoreboard objectives add cs_kills minecraft.killed:minecraft.zombie',
        'scoreboard objectives add cs_damage minecraft.custom:minecraft.damage_dealt',
        'scoreboard objectives add cs_taken minecraft.custom:minecraft.damage_taken',
        'scoreboard objectives add cs_deaths deathCount',
        'scoreboard objectives add cs_start trigger',
        'execute unless score #phase cs_state matches 0.. run scoreboard players set #phase cs_state 0',
    ])
    function('setup',arena_commands(config)+env._loadout_commands(yaw)+[
        'gamerule doPatrolSpawning false','gamerule doTraderSpawning false','gamerule doInsomnia false',
        'gamerule announceAdvancements false','gamerule spawnRadius 0',
        'scoreboard players set #phase cs_state 1',
        'scoreboard players set #twenty cs_state 20',
        'scoreboard players set #three cs_state 3',
        'scoreboard players set #ticks cs_state 0',
        'scoreboard players set #batches cs_state 0',
        'scoreboard players set #seconds cs_state 0',
        f'data modify storage cs557:run result set value {{state:"waiting_for_video",scenario_seed:{seed},batch_size:3,limit_ticks:6000,qa:{str(qa).lower()}}}',
        'tellraw @a {"text":"CS557_READY: arena prepared. Wait for the recording check before starting.","color":"yellow"}',
    ])
    function('arm',[
        'execute unless score #phase cs_state matches 1 run return 0',
        'scoreboard players set #phase cs_state 2',
        'scoreboard players enable @a cs_start',
        'data modify storage cs557:run result.state set value "armed"',
        'tellraw @a [{"text":"VIDEO READY. One attempt. Type /trigger cs_start to begin a 5-second countdown. ","color":"green"},{"text":"[START]","bold":true,"clickEvent":{"action":"run_command","value":"/trigger cs_start"}}]',
    ])
    function('countdown',[
        'scoreboard players set #phase cs_state 3',
        'scoreboard players set #countdown cs_state 100',
        'scoreboard players reset @a cs_start',
        *env._loadout_commands(yaw),
        'tellraw @a {"text":"CS557_COUNTDOWN: close chat and get ready. Your one attempt begins in 5 seconds.","color":"gold"}',
    ])
    function('countdown_tick',[
        'scoreboard players remove #countdown cs_state 1',
        'execute if score #countdown cs_state matches 60 run title @a title {"text":"3","color":"gold"}',
        'execute if score #countdown cs_state matches 40 run title @a title {"text":"2","color":"gold"}',
        'execute if score #countdown cs_state matches 20 run title @a title {"text":"1","color":"gold"}',
        'execute if score #countdown cs_state matches 0 run function cs557:start',
    ])
    function('start',[
        'execute unless score #phase cs_state matches 3 run return 0',
        'effect clear @a minecraft:instant_health',
        'scoreboard players set @a cs_kills 0',
        'scoreboard players set @a cs_damage 0',
        'scoreboard players set @a cs_taken 0',
        'scoreboard players set @a cs_deaths 0',
        'scoreboard players set #ticks cs_state 0',
        'scoreboard players set #batches cs_state 0',
        'scoreboard players set #next cs_state 0',
        'scoreboard players set #threshold cs_state 3',
        'scoreboard players set #phase cs_state 4',
        'data modify storage cs557:run result.state set value "running"',
        'title @a times 0 10 5','title @a title {"text":"GO","color":"green"}',
        'function cs557:spawn_next',
        'tellraw @a {"text":"CS557_START: one-shot endless batch attempt started.","color":"green"}',
    ])
    function('spawn_next',[
        *[f'execute if score #next cs_state matches {i} run function cs557:spawn/{i:03}' for i in range(batches)],
        'scoreboard players add #next cs_state 1',
    ])
    for i,commands in enumerate(spawn_commands):
        function(f'spawn/{i:03}',commands)
    function('clear_batch',[
        'scoreboard players add #batches cs_state 1',
        'scoreboard players add #threshold cs_state 3',
        'execute if score #ticks cs_state matches ..5999 run function cs557:spawn_next',
    ])
    snapshot=[
        f'execute store result storage cs557:run result.kills int 1 run scoreboard players get {player} cs_kills',
        'execute store result storage cs557:run result.batches int 1 run scoreboard players get #batches cs_state',
        'execute store result storage cs557:run result.ticks int 1 run scoreboard players get #ticks cs_state',
        f'execute store result storage cs557:run result.damage_dealt double 0.1 run scoreboard players get {player} cs_damage',
        f'execute store result storage cs557:run result.damage_taken double 0.1 run scoreboard players get {player} cs_taken',
        f'execute store result storage cs557:run result.final_health float 0.01 run data get entity {player} Health 100',
    ]
    function('snapshot',snapshot)
    function('active',[
        'scoreboard players add #ticks cs_state 1',
        'scoreboard players operation #seconds cs_state = #ticks cs_state',
        'scoreboard players operation #seconds cs_state /= #twenty cs_state',
        'execute if entity @a[scores={cs_deaths=1..}] run function cs557:finish_death',
        'execute if score #phase cs_state matches 4 if entity @a[nbt={Health:0.0f}] run function cs557:finish_death',
        'scoreboard players set #alive cs_state 0',
        'execute as @e[type=minecraft:zombie,tag=cs557_enemy] unless entity @s[nbt={Health:0.0f}] run scoreboard players add #alive cs_state 1',
        f'execute if score #phase cs_state matches 4 if score #alive cs_state matches 0 if score {player} cs_kills >= #threshold cs_state run function cs557:clear_batch',
        'execute if score #phase cs_state matches 4 if score #ticks cs_state matches 6000.. run function cs557:finish_time',
        'function cs557:snapshot',
        'title @a actionbar [{"text":"Kills: "},{"score":{"name":"@a[limit=1]","objective":"cs_kills"}},{"text":"  |  Batches: "},{"score":{"name":"#batches","objective":"cs_state"}},{"text":"  |  Seconds: "},{"score":{"name":"#seconds","objective":"cs_state"}},{"text":" / 300"}]',
    ])
    for reason in ['death','time']:
        function(f'finish_{reason}',[
            'scoreboard players set #phase cs_state 5',
            f'data modify storage cs557:run result.terminal_reason set value "{reason if reason=="death" else "time_limit"}"',
            'data modify storage cs557:run result.state set value "complete"',
            'function cs557:snapshot',
            'tellraw @a [{"text":"CS557_RESULT kills="},{"score":{"name":"@a[limit=1]","objective":"cs_kills"}},{"text":" batches="},{"score":{"name":"#batches","objective":"cs_state"}},{"text":" ticks="},{"score":{"name":"#ticks","objective":"cs_state"}},{"text":" reason='+reason+'"}]',
            'tellraw @a {"text":"Attempt complete. Results are saved. There is no retry in this session.","color":"gold"}',
            'kill @e[type=minecraft:zombie,tag=cs557_enemy]',
        ])
    function('tick',[
        'execute if score #phase cs_state matches 0 if entity @a run function cs557:setup',
        'execute if score #phase cs_state matches 4 run function cs557:active',
        'execute if score #phase cs_state matches 3 run function cs557:countdown_tick',
        'execute if score #phase cs_state matches 2 if entity @a[scores={cs_start=1..}] run function cs557:countdown',
    ])
    if qa:
        function('qa_start',['function cs557:arm','function cs557:countdown','scoreboard players set #countdown cs_state 0','function cs557:start'])
        function('qa_clear',['kill @e[type=minecraft:zombie,tag=cs557_enemy]','scoreboard players set @a cs_kills 3'])
        function('qa_timeout',['scoreboard players set #ticks cs_state 5999'])
    return dict(scenario_seed=seed,initial_yaw=yaw,spawn_batches=spawn_commands,qa=qa)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--template',type=Path,required=True)
    parser.add_argument('--qa',action='store_true')
    args=parser.parse_args()
    import nbtlib
    root=Path(__file__).resolve().parents[1]
    demo=json.loads((root/'sample_runs/showcase_42/episode.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    pack=args.output/'datapacks/cs557_human'
    plan=build_pack(pack,demo['model_config'],demo['scenario_seed'],qa=args.qa)
    level=nbtlib.load(args.template)
    data=level['Data']
    data.pop('Player',None)
    data['LevelName']=nbtlib.String('CS557 Arena QA' if args.qa else 'CS557 ONE SHOT - Endless Human')
    data['allowCommands']=nbtlib.Byte(1)
    data['SpawnX']=nbtlib.Int(0)
    data['SpawnY']=nbtlib.Int(65)
    data['SpawnZ']=nbtlib.Int(0)
    data['SpawnAngle']=nbtlib.Float(plan['initial_yaw'])
    data['DayTime']=nbtlib.Long(18000)
    data['Time']=nbtlib.Long(0)
    data['GameRules']['spawnRadius']=nbtlib.String('0')
    data['DataPacks']['Enabled']=nbtlib.List[nbtlib.String](['vanilla','file/cs557_human'])
    data['LastPlayed']=nbtlib.Long(0)
    data['ScheduledEvents']=nbtlib.List[nbtlib.Compound]([])
    level.save(args.output/'level.dat')
    plan.update(task='native_human_endless_batch',attempts=1,practice_attempts=0,limit_game_seconds=300,
                batch_size=3,weapon='iron_sword',armor='iron',healing=False,scenario_seed=52002,
                comparison='One human attempt against the selected 42-kill agent showcase; not an average-vs-average study.',
                template_sha256=hashlib.sha256(args.template.read_bytes()).hexdigest(),
                agent_demo_model_sha256=demo['model_sha256'])
    (args.output/'cs557-protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(args.output)


if __name__=='__main__':
    main()
