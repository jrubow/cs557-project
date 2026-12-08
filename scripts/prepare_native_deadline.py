"""Prepare a balanced five-seed native study targeting about 17 hours; never run it."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_native_eight_seed import REUSED,prepare,rounded


def make_jobs():
    jobs=[]
    def evaluate(parent,group,seed,task='five-wave',reference=None):
        jobs.append(dict(id=f'test_{group}_seed{seed}',kind='evaluate',parent=parent,group=group,seed=seed,
                         episodes=30,first_seed=530000 if task=='five-wave' else 540000,task=task,
                         estimate_reference=reference))
    for seed in range(5):
        for condition in ('A','B','C'):
            name=f'fresh_{condition}_seed{seed}'
            jobs.append(dict(id=name,kind='train',condition=condition,seed=seed,stage='fresh_1M',
                             target=1000000,starting_steps=0,reuse=(condition,seed) in REUSED))
            evaluate(name,condition+'_1M',seed)
    for seed in range(5):
        parent=f'fresh_C_seed{seed}'
        evaluate(parent,'C_1M_endless',seed,'endless3',('before_batch_plus1M_seed0',30))
        name=f'survival_C_plus250k_seed{seed}'
        jobs.append(dict(id=name,kind='train',parent=parent,seed=seed,stage='survival_plus250k',
                         speed_category='survival',recipe='survival10',target=rounded(1000000)+250000,
                         starting_steps=rounded(1000000)))
        evaluate(name,'survival_1p25M_waves',seed,reference=('after_survival10_4M_seed0',30))
        evaluate(name,'survival_1p25M_endless',seed,'endless3',('before_batch_plus1M_seed0',30))
    for seed in range(5):
        parent=f'survival_C_plus250k_seed{seed}';name=f'endless_C_plus100k_seed{seed}'
        start=rounded(rounded(1000000)+250000)
        jobs.append(dict(id=name,kind='train',parent=parent,seed=seed,stage='endless_plus100k',
                         speed_category='endless',recipe='endless3',target=start+100000,starting_steps=start))
        evaluate(name,'endless_plus100k',seed,'endless3',('after_batch_plus1M_seed0',30))
        evaluate(name,'endless_transfer_waves',seed,reference=('after_survival10_4M_seed0',30))
    return jobs


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--prior',type=Path,default=ROOT/'reports/native-ppo-20261207/study')
    args=parser.parse_args()
    prepare(args.study.resolve(),args.prior.resolve(),jobs=make_jobs(),profile='five-seed-deadline',seed_count=5,
            episodes_per_policy=30,active_budget_hours=20,
            paired_groups=[('A_1M','B_1M'),('B_1M','C_1M'),('C_1M','survival_1p25M_waves'),
                           ('C_1M_endless','survival_1p25M_endless'),('survival_1p25M_endless','endless_plus100k'),
                           ('survival_1p25M_waves','endless_transfer_waves')])
