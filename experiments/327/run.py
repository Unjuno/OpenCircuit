import subprocess, sys
from pathlib import Path

for script, checkpoint in [
    ("generate", "env322"),
    ("stage324", "env324"),
    ("stage325", "env325"),
]:
    if not Path(checkpoint + ".json").exists():
        subprocess.run([sys.executable, script + ".py"], check=True)
