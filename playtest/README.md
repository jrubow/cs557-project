# Windows collaborator playtest

[Download the Windows playtest ZIP](CS557-Endless-Playtest-Windows.zip?raw=true).
Send this ZIP to the participant. They extract it and follow `START-HERE.txt`.
They need their own working Minecraft Java Edition login
and **release 1.21**. The package contains a fresh singleplayer world, an installer,
and a result exporter. It contains no Minecraft runtime, account credentials,
trained model, or completed human attempt.

The default participant is P02: one scored attempt, no endless practice. This
matches the prior demonstration's rules: batches of three, iron equipment, no
healing, seed 52002, and a 300-game-second limit. The world uses the existing
native datapack builder without changing combat logic or the spawn sequence.
The installer refuses to overwrite a world. Opening the arena does not start it.

Recording is **manual**, using Game Bar or a tested OBS setup. The participant
must inspect a short recording before starting combat and keep the full scored
recording. The exporter includes the selected video unchanged, parsed score,
relevant Minecraft event lines, saved counters, and hashes. It does not upload
anything. Video review remains pending until the organizer checks the recording.

This is a new collaborator result, separate from P01 and from the selected
best-of-three agent video. Do not silently replace the completed poster result.
If practice or retries are later allowed, record that protocol change explicitly.

The scripts are tested with Windows PowerShell 5.1 in disposable directories:
existing-world refusal, complete-score/video export, incomplete/tampered-attempt
refusal, and refusal to collect a save while its lock is held. The delivered
datapack is checked against the previously played and validated native arena.
The collaborator's game launch and screen capture still need the local checks in
the instructions. A synthetic fixture used by automated tests is not study data.

For maintainers, `scripts/build_playtest_package.py` builds the ZIP from the
existing agent episode configuration and a Java 1.21 `level.dat` template. Build
dependencies are the project's base environment and `nbtlib==2.0.4`; participants
do not install these. Only level configuration is reused: player data, terrain,
statistics and scoreboards are never copied into the new world.
