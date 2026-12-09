"""film the real Minecraft window for one try and keep all the footage"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg',type=Path,required=True)
    parser.add_argument('--game-log',type=Path,required=True)
    parser.add_argument('--world',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--window-title',default='Minecraft* 1.21 - Singleplayer')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    def save(name,value):
        temporary=args.output/(name+'.tmp')
        temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
        temporary.replace(args.output/name)
    protocol=json.loads((args.world/'cs557-protocol.json').read_text())
    assert not protocol['qa'] and protocol['attempts']==1
    shutil.copyfile(args.world/'cs557-protocol.json',args.output/'protocol.json')
    save('datapack-hashes.json',{p.relative_to(args.world).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (args.world/'datapacks').rglob('*') if p.is_file()})
    options=args.game_log.parent.parent/'options.txt'
    if options.exists():
        shutil.copyfile(options,args.output/'minecraft-options.txt')
    raw=args.output/'full-recording.mkv'
    progress=args.output/'capture-progress.txt'
    command=[str(args.ffmpeg),'-hide_banner','-loglevel','warning','-n','-f','gdigrab','-framerate','30',
             '-draw_mouse','0','-i','title='+args.window_title,'-vf','scale=1920:-2','-c:v','libx264',
             '-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-progress',str(progress),'-stats_period','1',str(raw)]
    started=time.monotonic()
    started_utc=datetime.now(timezone.utc).isoformat()
    state=dict(status='starting',recording_started_utc=started_utc,attempt_started=False,
               attempt_complete=False,window_title=args.window_title,video_only=True,wall_timeout=None)
    save('recording-status.json',state)
    offset=args.game_log.stat().st_size
    buffered=''
    result=None
    finish_at=None
    ready=False
    recording_code=None
    with (args.output/'capture.log').open('x',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
        state['recorder_pid']=process.pid
        save('recording-status.json',state)
        try:
            while process.poll() is None:
                now=time.monotonic()
                if not ready and progress.exists():
                    frames=re.findall(r'^frame=(\d+)',progress.read_text(errors='replace'),re.M)
                    if frames and int(frames[-1])>=5:
                        ready=True
                        state.update(status='recording_ready',frames_confirmed=int(frames[-1]))
                        save('recording-status.json',state)
                        print('Recording ready. Start gate may now be armed.',flush=True)
                with args.game_log.open('rb') as source:
                    source.seek(offset)
                    chunk=source.read()
                    offset=source.tell()
                if chunk:
                    buffered+=chunk.decode('utf-8',errors='replace')
                    lines=buffered.split('\n')
                    buffered=lines.pop()
                    for line in lines:
                        if '[CHAT] CS557_' not in line:
                            continue
                        with (args.output/'attempt-events.log').open('a',encoding='utf-8') as events:
                            events.write(line+'\n')
                        if 'CS557_START:' in line:
                            state.update(status='recording_attempt',attempt_started=True,
                                         start_observed_utc=datetime.now(timezone.utc).isoformat(),
                                         approximate_start_video_seconds=now-started)
                            save('recording-status.json',state)
                        match=re.search(r'CS557_RESULT kills=(\d+) batches=(\d+) ticks=(\d+) reason=(death|time)',line)
                        if match and state['attempt_started'] and result is None:
                            kills,batches,ticks=map(int,match.group(1,2,3))
                            result=dict(participant='P01',task='native_human_endless_batch',attempt=1,
                                        kills=kills,batches_completed=batches,elapsed_game_ticks=ticks,
                                        elapsed_game_seconds=ticks/20,terminal_reason=match.group(4),
                                        scenario_seed=protocol['scenario_seed'],source_log_line=line,
                                        comparison='Single human attempt versus selected 42-kill agent showcase; not population performance.')
                            save('result.json',result)
                            state.update(attempt_complete=True,status='recording_postroll',
                                         approximate_end_video_seconds=now-started)
                            save('recording-status.json',state)
                            finish_at=now+8
                if (args.output/'STOP_RECORDING').exists() or (finish_at is not None and now>=finish_at):
                    process.stdin.write(b'q\n')
                    process.stdin.flush()
                    break
                if not ready and now-started>30:
                    raise RuntimeError('Recorder did not produce frames; do not arm the attempt')
                time.sleep(.25)
            recording_code=process.wait(timeout=60)
            if recording_code!=0:
                raise RuntimeError(f'Video capture exited {recording_code}')
        except BaseException as error:
            state.update(status='recording_error',error=repr(error))
            save('recording-status.json',state)
            if process.poll() is None:
                process.stdin.write(b'q\n')
                process.stdin.flush()
                process.wait(timeout=60)
            raise
    mp4=args.output/'full-recording.mp4'
    subprocess.run([str(args.ffmpeg),'-hide_banner','-loglevel','error','-n','-i',str(raw),'-c','copy',
                    '-movflags','+faststart',str(mp4)],check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    state.update(status='complete' if result else 'stopped_without_complete_attempt',capture_exit_code=recording_code,
                 video=str(mp4),video_bytes=mp4.stat().st_size,video_sha256=hashlib.sha256(mp4.read_bytes()).hexdigest(),
                 finished_utc=datetime.now(timezone.utc).isoformat())
    save('recording-status.json',state)
    print(json.dumps(state),flush=True)


if __name__=='__main__':
    main()
