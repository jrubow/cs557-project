"""switch training settings at the planned stages for our PPO seed runs"""
from copy import deepcopy
from dataclasses import replace


def evaluation_task(saved, task):
    if task == 'saved':
        return deepcopy(saved)
    if task == 'five-wave':
        return None
    if task == 'endless3':
        return dict(mode='batch', batch_size=3, max_seconds=300)
    raise ValueError(f'Unknown evaluation task: {task}')


def apply_recipe(agent, metadata, recipe):
    """change settings once when a stage changes, keep the weights and the moving averages Adam remembers"""
    record = deepcopy(metadata)
    if record['origin']['implementation'] != 'project-owned-ppo' or agent.native_steps != agent.total_steps:
        raise ValueError('These recipes require entirely native training ancestry')
    if record['condition'] != 'C':
        raise ValueError('These continuation recipes are specified for condition C')
    if recipe not in ('survival10', 'endless3'):
        raise ValueError(f'Unknown training recipe: {recipe}')
    if recipe == 'survival10':
        if record.get('task_spec'):
            raise ValueError('Survival stage must follow five-wave training')
        record['config']['reward']['damage_taken'] = 10.0
        record['config']['training'].update(learning_rate=1e-4, gamma=.995)
        agent.settings = replace(agent.settings, learning_rate=1e-4, gamma=.995)
        for group in agent.optimizer.param_groups:
            group['lr'] = 1e-4
    else:
        if record['config']['reward']['damage_taken'] != 10.0 or agent.settings.gamma != .995:
            raise ValueError('Endless stage must follow the survival10 recipe')
        record['task_spec'] = evaluation_task(None, 'endless3')
    record.setdefault('stage_history', []).append(dict(recipe=recipe, starting_steps=agent.total_steps,
                                                       parent_sha256=record.get('resume_sha256')))
    return record
