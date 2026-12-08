"""Short Minecraft integration checks only; never launches the overnight study."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.import_sb3 import import_checkpoint
from combat_rl.native_io import save_checkpoint, sha256, source_hashes, write_json
from scripts.run_native_study import ensure_idle, runtime_environment
from scripts.windows_run import supervise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fresh', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    import torch
    torch.set_num_threads(1)
    original_hashes = {str(args.fresh): sha256(args.fresh)}
    imported = {}
    for name in ('survival10_4M_seed0', 'batch_plus1M_seed0'):
        original = ROOT/'reports/meeting-20261125/checkpoints'/name/'final.zip'
        original_hashes[str(original)] = sha256(original)
        agent, record = import_checkpoint(original)
        output = args.output/'imports'/f'{name}.pt'
        save_checkpoint(agent, output, record)
        imported[name] = (output, agent.total_steps)
    jobs = [('fresh-resume', ['-m', 'combat_rl.native_train', '--resume', str(args.fresh), '--steps', '10240',
                              '--run-dir', str(args.output/'fresh-resume')]),
            ('fresh-eval', ['-m', 'combat_rl.native_evaluate', '--model', str(args.output/'fresh-resume/final.pt'),
                            '--first-seed', '59000', '--episodes', '3', '--output', str(args.output/'fresh-eval.csv')])]
    for name, extra in (('survival10_4M_seed0', 8192), ('batch_plus1M_seed0', 2048)):
        model, total = imported[name]
        if name.startswith('survival'):
            jobs.append((name+'-before', ['-m', 'combat_rl.native_evaluate', '--model', str(model),
                         '--first-seed', '59100', '--episodes', '3', '--output', str(args.output/(name+'-before.csv'))]))
        jobs.append((name+'-train', ['-m', 'combat_rl.native_train', '--resume', str(model), '--steps', str(total+extra),
                                     '--run-dir', str(args.output/(name+'-train'))]))
        jobs.append((name+'-after', ['-m', 'combat_rl.native_evaluate', '--model', str(args.output/(name+'-train')/'final.pt'),
                     '--first-seed', '59100' if name.startswith('survival') else '59200', '--episodes', '3',
                     '--output', str(args.output/(name+'-after.csv'))]))
    receipts = []
    for name, command in jobs:
        ensure_idle(8000)
        print('SHORT VALIDATION: '+name, flush=True)
        receipt = supervise([sys.executable, *command], runtime_environment(), args.output/(name+'.log'), 1800)
        receipts.append(dict(job=name, receipt=receipt))
        write_json(args.output/'progress.json', dict(completed=len(receipts), total=len(jobs), latest=name))
        if receipt['exit_code'] or receipt['remaining_descendant_pids'] or receipt['supervisor_errors']:
            raise RuntimeError(f'Integration check failed: {name}')
    if any(sha256(path)!=digest for path,digest in original_hashes.items()):
        raise RuntimeError('An input checkpoint changed')
    summaries = {p.name: json.loads(p.read_text()) for p in args.output.glob('*.json')
                 if p.with_suffix('.csv').exists()}
    result = dict(status='passed', scope='Short integration checks, not a full learning comparison',
                  source_sha256=source_hashes(), input_sha256=original_hashes, original_checkpoints_unchanged=True,
                  jobs=receipts, evaluations=summaries)
    write_json(args.output/'validation.json', result)
    print('All short Minecraft checks passed.', flush=True)


if __name__ == '__main__':
    main()
