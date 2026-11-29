@echo off
rem Runs the three cinematic simulations one after another (fireball, mushroom, sand).
rem Options: -Out G:\nukesim_out, -Only mushroom,sand, -Force (run even if the disk looks too small),
rem          -Fresh (ignore checkpoints and finished runs, start from frame 1)
rem Resumable: after a crash or Ctrl+C, run it again and it continues from the last checkpoint.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_all.ps1" %*
