import subprocess
import sys
from datetime import datetime

stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
root = f"outputs/{stamp}"

runs = [
    [sys.executable, "run_centralized.py", "--out", f"{root}/centralized"],
    ["flwr", "run", ".", "--run-config",
     f"partition='iid' output-dir='{root}/fed_iid'"],
    ["flwr", "run", ".", "--run-config",
     f"partition='noniid-labeldir' dir-alpha=0.5 output-dir='{root}/fed_noniid_a0.5'"],
]

for cmd in runs:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

print("Wyniki w:", root)