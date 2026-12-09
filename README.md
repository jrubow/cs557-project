Run in a Conda prompt on Windows:

git clone --branch final-submission https://github.com/jrubow/cs557-project.git

cd cs557-project

conda env create -f environment-windows.yml

conda activate cs557-windows

python -m pip install -e ".[native-train,train,analysis,video,human]"

python scripts/windows_run.py --timeout 86400 --log runs/train-C.log -- -m combat_rl.native_train --config configs/comparison.json --condition C --seed 0 --steps 1000000 --wall-seconds 82800 --run-dir runs/C_seed0

python scripts/windows_run.py --timeout 3600 --log results/evaluate-C.log -- -m combat_rl.native_evaluate --model sample_runs/fresh_C_seed0/final.pt --first-seed 400000 --episodes 50 --output results/C.csv

python scripts/windows_run.py --timeout 3600 --log results/evaluate-endless.log -- -m combat_rl.native_evaluate --model sample_runs/continue_batch_plus1M_seed0/final.pt --task endless3 --first-seed 400000 --episodes 10 --output results/endless.csv

python -m unittest discover -s tests -v

python scripts/validate_native_ppo.py --output results/reference-check.json

python scripts/analyze_attack_timing.py --output results/attack-timing

python -m combat_rl.training_curves --runs sample_runs/fresh_A_seed0/training/attempt-1 sample_runs/fresh_B_seed0/training/attempt-1 --output results/example-curves.png --end-step 1000000 --overflow fold

combat_rl/: source code; PPO is in ppo.py.

configs/: experiment settings.

scripts/: run and analysis scripts.

tests/: tests.

sample_runs/: selected checkpoints, logs, and evaluations. Fresh runs use our PPO; continuation runs start from SB3-trained policies.

The videos are in recordings.
