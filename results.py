import csv
import json
import os
import time


def run_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def save_json(path: str, name: str, data: dict) -> None:
    with open(os.path.join(run_dir(path), name), "w") as f:
        json.dump(data, f, indent=2, default=str)


class HistoryLogger:
    FIELDS = ["step", "train_loss", "train_acc", "val_loss", "val_acc", "wall_time"]

    def __init__(self, path: str):
        self.file = os.path.join(run_dir(path), "history.csv")
        self.t0 = time.time()
        with open(self.file, "w", newline="") as f:
            csv.DictWriter(f, self.FIELDS).writeheader()

    def log(self, **row):
        row["wall_time"] = round(time.time() - self.t0, 3)
        with open(self.file, "a", newline="") as f:
            csv.DictWriter(f, self.FIELDS).writerow({k: row.get(k) for k in self.FIELDS})