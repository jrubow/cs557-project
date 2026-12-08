"""Normalize archived SB3 logs; remove originals only after graph verification."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.legacy_logs import convert_session, digest, verify_session


def identity(relative):
    """Identity for the four named historical studies, from their run directories."""
    text = relative.as_posix()
    match = re.search(r'([ABC])_seed(\d+)', text)
    if match:
        return dict(condition=match[1], seed=int(match[2]))
    if relative.parts[0] not in ('cs557-optimization', 'cs557-survival', 'cs557-endless-calibration-recovery'):
        return {}
    match = re.search(r'_seed(\d+)', text)
    return dict(condition='C', seed=int(match[1]) if match else 0)


def convert_archive(root):
    root = Path(root).resolve()
    sessions = []
    matched_sources = set()
    for progress in sorted(root.rglob('progress.csv')):
        monitors = list(progress.parent.glob('*.monitor.csv'))
        if not monitors:
            monitors = list(progress.parent.parent.glob('*.monitor.csv'))
        if len(monitors) != 1:
            raise ValueError(f'Expected one monitored environment for {progress}')
        monitor = monitors[0]
        if monitor in matched_sources:
            raise ValueError('One monitor cannot be assigned to multiple progress logs')
        destination = progress.parent
        if (destination/'log-schema.json').exists():
            metadata = verify_session(progress, monitor, destination)
        else:
            metadata = convert_session(progress, monitor, destination,
                                       identity=identity(progress.relative_to(root)))
        sources = {p.relative_to(root).as_posix():digest(p) for p in (monitor, progress)}
        files = {p.relative_to(root).as_posix():digest(p) for p in
                 (destination/name for name in ('episodes.csv', 'updates.csv', 'log-schema.json'))}
        sessions.append(dict(directory=destination.relative_to(root).as_posix(), sources=sources,
                             files=files, episodes=metadata['episode_rows'], updates=metadata['update_rows']))
        matched_sources.update((monitor, progress))
    if matched_sources != set(root.rglob('*.monitor.csv')) | set(root.rglob('progress.csv')):
        raise ValueError('An original log has no matching conversion')
    if not sessions:
        raise ValueError('No original logs found')
    index = dict(schema_version=1, implementation='stable-baselines3', sessions=sessions,
                 note='Schema conversion only. Original trainer, measurements and source hashes retained. See docs/experiment-logs.md.')
    (root/'conversion-index.json').write_text(json.dumps(index, indent=2)+'\n', encoding='utf-8')
    return index


def remove_originals(root, verification):
    root = Path(root).resolve()
    verification = json.loads(Path(verification).read_text())
    index_path = root/'conversion-index.json'
    if (verification.get('passed') is not True or
            verification.get('conversion_index_sha256') != digest(index_path)):
        raise ValueError('The graph verification does not cover this conversion')
    for name, expected in verification['generated_files'].items():
        if digest(ROOT/name) != expected:
            raise ValueError(f'Graph/input changed since verification: {name}')
    for name, expected in verification['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=expected:
            raise ValueError(f'Code changed since graph verification: {name}')
    index = json.loads(index_path.read_text())
    originals = []
    for session in index['sessions']:
        for name, expected in {**session['sources'], **session['files']}.items():
            path = (root/name).resolve()
            if not path.is_relative_to(root) or digest(path) != expected:
                raise ValueError(f'Unsafe path or changed file: {name}')
        originals.extend((root/name).resolve() for name in session['sources'])
    # Every exact file target was checked before any deletion. No recursive deletion.
    for path in originals:
        path.unlink()
    packet = root.parent.parent
    provenance_path = packet/'asset-provenance.json'
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        names = {p.relative_to(packet).as_posix() for p in originals}
        provenance['copied_files'] = [r for r in provenance['copied_files'] if r['path'] not in names]
        provenance['converted_training_logs'] = dict(index=index_path.relative_to(packet).as_posix(),
            index_sha256=digest(index_path), sessions=len(index['sessions']), original_files=len(originals),
            note='Original hashes and field mappings are in the conversion index and session sidecars; these files are conversions, not byte-for-byte source copies.')
        provenance_path.write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    return len(originals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'reports/meeting-20261125/evidence/training-logs')
    parser.add_argument('--remove-originals', action='store_true')
    parser.add_argument('--verification', type=Path)
    args = parser.parse_args()
    if args.remove_originals:
        if not args.verification:
            parser.error('--verification is required before removing original files')
        print(json.dumps(dict(removed_original_files=remove_originals(args.root,args.verification))))
    else:
        index = convert_archive(args.root)
        print(json.dumps(dict(sessions=len(index['sessions']),
                              episodes=sum(r['episodes'] for r in index['sessions']),
                              update_rows=sum(r['updates'] for r in index['sessions']))))


if __name__=='__main__':
    main()
