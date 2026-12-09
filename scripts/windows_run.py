"""run Python in Windows Conda, watch the clock and clean up the child processes
example: python scripts/windows_run.py --timeout 1800 --log runs/smoke.log -- -m combat_rl.smoke --timeout-seconds 1800
needs the project train dependencies and the stuff in environment-windows.yml
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from combat_rl.native_io import write_json


def original_processes_alive(processes):
    """is_running checks it is still the same process, an old PID can belong to a new guy"""
    alive = []
    for process in processes:
        try:
            if process.is_running():
                alive.append(process)
        except psutil.NoSuchProcess:
            pass
    return alive


def supervise(command, env, log_path, timeout, *, heartbeat_path=None, stall_seconds=None):
    """save what happened to the child processes and cleanup, even if the watching helper broke"""
    started, known, errors = time.monotonic(), {}, []
    last_progress, last_stamp = started, None
    stop_reason = None
    process, root, code, child_code = None, None, 1, None
    with log_path.open('x', encoding='utf-8') as log:
        try:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                       env=env, creationflags=subprocess.CREATE_NO_WINDOW)
            root = psutil.Process(process.pid)
            while process.poll() is None:
                for parent in [root, *list(known.values())]:
                    try:
                        if not parent.is_running():
                            continue
                        for child in parent.children(recursive=True):
                            known[(child.pid, child.create_time())] = child
                    except psutil.NoSuchProcess:
                        pass
                if heartbeat_path is not None and heartbeat_path.exists():
                    stamp = heartbeat_path.stat().st_mtime_ns
                    if stamp != last_stamp:
                        last_stamp, last_progress = stamp, time.monotonic()
                if timeout is not None and time.monotonic()-started > timeout:
                    log.write('\nEXTERNAL TIMEOUT\n')
                    stop_reason = 'wall_timeout'
                    code = 124
                    break
                if stall_seconds is not None and time.monotonic()-last_progress > stall_seconds:
                    log.write('\nNO PROGRESS: inactivity watchdog\n')
                    stop_reason = 'no_progress'
                    code = 124
                    break
                time.sleep(.2)
            else:
                code = child_code = process.returncode
        except (Exception, KeyboardInterrupt) as error:
            errors.append(repr(error))
        finally:
            for child in reversed(([root] if root is not None else [])+list(known.values())):
                try:
                    if child.is_running():
                        child.kill()
                except psutil.NoSuchProcess:
                    pass
                except Exception as error:
                    errors.append(repr(error))
            if process is not None:
                try:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=10)
                except Exception as error:
                    errors.append(repr(error))
            try:
                # a long queue can keep going after a child process is gone
                # some other app can get that old PID number later, sneaky little number swap
                # dont wait on that app or call it a child process that survived our cleanup
                waiting = original_processes_alive(known.values())
                _, alive = psutil.wait_procs(waiting, timeout=10)
                alive = original_processes_alive(alive)
            except Exception as error:
                errors.append(repr(error))
                alive = list(known.values())  # no idea if cleanup worked, dont call it clean
            if errors:
                log.write('\nSUPERVISOR ERRORS: '+json.dumps(errors)+'\n')
                if code == 0:
                    code = 1
    record = dict(exit_code=code, child_exit_code=child_code,
                  wall_seconds=time.monotonic()-started, command=command,
                  remaining_descendant_pids=[p.pid for p in alive], supervisor_errors=errors,
                  stop_reason=stop_reason)
    write_json(log_path.with_suffix('.status.json'), record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, required=True, help="Wall seconds")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("python_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.python_args[:1] == ['--']:
        python_args = args.python_args[1:]
    else:
        python_args = args.python_args
    if os.name != "nt" or args.timeout <= 0 or not python_args:
        parser.error("Requires Windows, a positive timeout, and Python arguments after --")
    prefix = Path(sys.executable).parent
    java_home = prefix / "Library/lib/jvm"
    if not (java_home / "bin/java.exe").is_file():
        parser.error("Run with Python from the Conda environment containing Java 21")
    env = os.environ.copy()
    env["CONDA_PREFIX"] = str(prefix)
    env["JAVA_HOME"] = str(java_home)
    env["PATH"] = os.pathsep.join(str(prefix / d) for d in
                                 ["Library/lib/jvm/bin", "Library/bin", "Scripts", ""]) + os.pathsep + env["PATH"]
    env["CMAKE_PREFIX_PATH"] = str(prefix / "Library")
    env["GRADLE_USER_HOME"] = str(prefix / "gradle-cache")
    env["PYTHONUNBUFFERED"] = env["PYTHONUTF8"] = "1"
    env['CS557_SUPERVISED_WINDOWS'] = '1'
    args.log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, *python_args]
    record = supervise(command, env, args.log, args.timeout)
    print(json.dumps(record), flush=True)
    if not record['remaining_descendant_pids']:
        return record['exit_code']
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
