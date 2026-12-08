"""Prove archival conversion preserves cells, curve values and rendered figures."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.legacy_logs import digest, verify_session


def verify(backup, output):
    from PIL import Image, ImageChops
    backup = Path(backup).resolve()
    logs = Path('reports/meeting-20261125/evidence/training-logs')
    index = json.loads((ROOT/logs/'conversion-index.json').read_text())
    for session in index['sessions']:
        sources = list(session['sources'])
        progress = next(name for name in sources if name.endswith('/progress.csv'))
        monitor = next(name for name in sources if name.endswith('.monitor.csv'))
        verify_session(backup/logs/progress, backup/logs/monitor, ROOT/logs/session['directory'])
        for name, expected in session['files'].items():
            assert digest(ROOT/logs/name)==expected, name
    def rows(path):
        with path.open(newline='') as stream:return list(csv.DictReader(stream))
    numeric = {}
    generated = {}
    for name in ('reports/poster-20261129/learning-curve-bins.csv',
                 'reports/native-ppo-20261207/study/learning-curve-bins.csv'):
        before,after=rows(backup/name),rows(ROOT/name)
        assert len(before)==len(after), name
        for old,new in zip(before,after):
            if 'training_seed' in old:old['seed']=old.pop('training_seed')
            assert all(old[k]==new[k] for k in old), (name,old,new)
        numeric[name]=len(after)
        generated[name]=digest(ROOT/name)
    figures = ('reports/poster-20261129/figures/learning-curves.pdf',
               'reports/final-paper-20261203/figures/learning-curves.pdf',
               'reports/final-paper-20261203/figures/behavior-history.pdf')
    render=backup/'verification-renders';render.mkdir(exist_ok=True)
    pixel_checks=[]
    for name in figures:
        images=[]
        for number,source in enumerate((backup/name,ROOT/name)):
            target=render/(source.parent.parent.name+'-'+source.stem+f'-{number}')
            subprocess.run(['pdftoppm','-singlefile','-png','-r','180',str(source),str(target)],
                           check=True,capture_output=True)
            with Image.open(target.with_suffix('.png')) as im:images.append(im.convert('RGB'))
        assert images[0].size==images[1].size and ImageChops.difference(*images).getbbox() is None,name
        pixel_checks.append(name)
        generated[name]=digest(ROOT/name)
    name='reports/poster-20261129/figures/learning-curves.png'
    with Image.open(backup/name) as a, Image.open(ROOT/name) as b:
        assert a.size==b.size and ImageChops.difference(a.convert('RGB'),b.convert('RGB')).getbbox() is None
    generated[name]=digest(ROOT/name);pixel_checks.append(name)
    # Timing estimates and reported training coverage must also stay unchanged.
    old=json.loads((backup/'reports/poster-20261129/hardware-summary.json').read_text())
    new=json.loads((ROOT/'reports/poster-20261129/hardware-summary.json').read_text())
    for a,b in zip(old['original_training_runs'],new['original_training_runs']):
        assert {k:v for k,v in a.items() if k!='source'}=={k:v for k,v in b.items() if k!='source'}
    old=json.loads((backup/'reports/poster-20261129/analysis-summary.json').read_text())
    new=json.loads((ROOT/'reports/poster-20261129/analysis-summary.json').read_text())
    assert {k:v for k,v in old.items() if k!='inputs'}=={k:v for k,v in new.items() if k!='inputs'}
    code=['combat_rl/training_curves.py','combat_rl/legacy_logs.py','combat_rl/report.py',
          'scripts/normalize_legacy_logs.py','scripts/analyze_poster.py',
          'scripts/export_native_study.py','reports/final-paper-20261203/build_assets.py',
          'scripts/verify_log_migration.py']
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for name in code}
    receipt=dict(passed=True,date='2026-12-08',sessions=len(index['sessions']),
        original_files=sum(len(s['sources']) for s in index['sessions']),
        canonical_files=sum(len(s['files']) for s in index['sessions']),
        episode_rows=sum(s['episodes'] for s in index['sessions']),
        update_rows=sum(s['updates'] for s in index['sessions']),
        all_original_cells_verified=True,identical_numeric_bins=numeric,
        pixel_identical_figures=pixel_checks,render_dpi=180,
        original_commit='95c7df4b6815aa265b86d3d8d76bcd783376cd6b',
        conversion_index_sha256=digest(ROOT/logs/'conversion-index.json'),generated_files=generated,
        source_sha256=source_hashes,source_hash_normalization='CRLF converted to LF before SHA-256',
        note='Converted data retain SB3 provenance. Native training logs were not rewritten. Raw originals backed up locally and retained in Git history. Training queue not launched.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backup',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/log-format-migration-20261208/verification.json')
    args=parser.parse_args()
    result=verify(args.backup,args.output)
    print(json.dumps({k:result[k] for k in ('passed','sessions','episode_rows','update_rows','identical_numeric_bins','pixel_identical_figures')}))
