"""Run two practice and five predeclared scored human episodes, then matched PPO."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


def require_idle():
    """Catch starting/switching jobs as well as a runtime already listening."""
    import psutil
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        if process.info["pid"] == os.getpid():
            continue
        try:
            name=(process.info["name"] or "").lower()
            command=" ".join(process.info["cmdline"] or []).lower()
            if ("python" in name or "java" in name) and (
                    "craftground_runtime_mc121" in command or "combat_rl." in command):
                raise RuntimeError("Another CS557 simulator/session is active; wait until it finishes")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError("Minecraft port 8000 is occupied")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", default="P01", help="Anonymous ID, e.g. P01 or P02")
    parser.add_argument("--output-root", type=Path, default=Path("results/human"))
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", args.participant):
        parser.error("Use a short anonymous ID containing only letters, digits, _ or -")
    try:
        require_idle()
    except RuntimeError as error:
        parser.error(str(error))
    root = Path(__file__).resolve().parents[1]
    model = root / "reports/meeting-20261125/checkpoints/survival10_4M_seed0/final.zip"
    meta = json.loads(model.with_suffix(".json").read_text())
    target = args.output_root.resolve() / f"{args.participant}_{datetime.now():%Y%m%d_%H%M%S}"
    target.mkdir(parents=True, exist_ok=False)
    config = target / "config.json"
    config.write_text(json.dumps(meta["config"], indent=2)+"\n")
    protocol = dict(participant=args.participant, condition="C", practice_seeds=[54080, 54081],
                    scored_seeds=list(range(300100, 300105)),
                    policy="survival10_4M_seed0", model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                    note="Contextual human benchmark; two practice rounds, five scored. No selected retries; all attempts retained. Diagram interface, same structured input/action set; not normal Minecraft controls.")
    (target / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n")
    for name, split, first, count in [("practice", "validation", 54080, 2), ("scored", "test", 300100, 5)]:
        output = target / f"{name}.csv"
        command = [sys.executable, str(root / "scripts/windows_run.py"), "--timeout", "86400",
                   "--log", str(target / f"{name}.log"), "--", "-m", "combat_rl.human", "--config", str(config),
                   "--condition", "C", "--episodes", str(count), "--split", split, "--first-seed", str(first),
                   "--participant", args.participant, "--ready-screen", "--output", str(output)]
        print(f"Starting {name}: {count} episodes. Focus the structured-observation window; press ENTER to begin.", flush=True)
        subprocess.run(command, cwd=root, check=True)
        result = json.loads(output.with_suffix(".json").read_text())
        if result["episodes_completed"] != count:
            print(f"Session stopped early. Partial results preserved in {target}; do not discard unsuccessful attempts.")
            return
    print("Human session complete. Running the fixed PPO comparator on the same five scenarios.", flush=True)
    subprocess.run([sys.executable, str(root / "scripts/windows_run.py"), "--timeout", "1800",
                    "--log", str(target / "matched-ppo.log"), "--", "-m", "combat_rl.evaluate", "--model", str(model),
                    "--split", "test", "--first-seed", "300100", "--episodes", "5", "--output", str(target / "matched-ppo.csv")],
                   cwd=root, check=True)
    print(f"Saved practice, scored results, and matched PPO: {target}", flush=True)


if __name__ == "__main__":
    main()
