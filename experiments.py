import csv
import os
import subprocess
import sys


EXPERIMENTS = [
    {
        "name": "baseline",
        "train_args": ["--epochs", "15", "--lr", "1e-3", "--image_size", "128"],
    },
    {
        "name": "improved_lr",
        "train_args": ["--epochs", "20", "--lr", "5e-4", "--image_size", "128"],
    },
    {
        "name": "improved_resolution",
        "train_args": ["--epochs", "20", "--lr", "1e-3", "--image_size", "224"],
    },
]


def parse_metrics(metrics_path: str):
    metrics = {}
    with open(metrics_path, "r", encoding="utf-8") as f:
        for line in f:
            if ":" in line:
                k, v = line.strip().split(":")
                metrics[k.strip()] = float(v.strip())
    return metrics


def main():
    rows = []
    for cfg in EXPERIMENTS:
        name = cfg["name"]
        ckpt_dir = os.path.join("runs", name, "checkpoints")
        out_dir = os.path.join("runs", name, "outputs")
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)

        train_cmd = [
            sys.executable,
            "train.py",
            "--checkpoint_dir",
            ckpt_dir,
            "--patience",
            "15",
        ] + cfg["train_args"]
        subprocess.run(train_cmd, check=True)

        eval_cmd = [
            sys.executable,
            "evaluate.py",
            "--checkpoint",
            os.path.join(ckpt_dir, "best.pt"),
            "--split_file",
            os.path.join(ckpt_dir, "data_split.json"),
            "--output_dir",
            out_dir,
        ]
        subprocess.run(eval_cmd, check=True)

        metrics = parse_metrics(os.path.join(out_dir, "metrics.txt"))
        metrics["experiment"] = name
        rows.append(metrics)

    os.makedirs("runs", exist_ok=True)
    table_path = os.path.join("runs", "experiment_results.csv")
    fieldnames = ["experiment", "iou", "precision", "recall", "f1", "mae"]
    with open(table_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"Saved comparison table to {table_path}")


if __name__ == "__main__":
    main()
