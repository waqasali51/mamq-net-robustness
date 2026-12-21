r"""Start a repo command through WMI (Win32_Process.Create) so it is not a child of the terminal or
the Claude desktop app (an app update or restart kills its child processes). CUDA works there.
Output is appended to the given log file. Windows only; elsewhere use nohup.

Usage (repo root): .venv\Scripts\python.exe scripts\launch_detached.py logs\queue.log scripts\run_queue.py configs\A_baseline.yaml ...
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = str(Path.cwd())
PY = str(Path(ROOT) / ".venv" / "Scripts" / "python.exe")


def q(s):
    return f'"{s}"' if (" " in s or ";" in s) else s


log, script, args = sys.argv[1], sys.argv[2], sys.argv[3:]
inner = " ".join([q(PY), "-u", "-X", "utf8", q(script)] + [q(a) for a in args]) + f" >> {q(log)} 2>&1"
ps = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments "
      "@{CommandLine=$env:WMI_CMD; CurrentDirectory=$env:WMI_CWD}; 'rc ' + $r.ReturnValue + ' pid ' + $r.ProcessId")
out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                     env=dict(os.environ, WMI_CMD=f'cmd.exe /c "{inner}"', WMI_CWD=ROOT))
print(out.stdout.strip() or out.stderr.strip())
