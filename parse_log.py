"""从训练日志解析出 history.json（训练中途截断时补全记录）。

用法：python parse_log.py results_main.log results/main_resnetb_se/history.json --epochs 20
"""
import argparse
import json
import re

PAT = re.compile(
    r"epoch\s+(\d+)/(\d+)\s+lr=([\d.]+)\s+train_loss=([\d.]+)\s+train_acc=([\d.]+)\s+"
    r"val_loss=([\d.]+)\s+val_acc=([\d.]+)\s+\(([\d.]+)s\)"
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("log")
    p.add_argument("out")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--meta", default="{}", help="额外 meta JSON")
    args = p.parse_args()

    h = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    times = []
    with open(args.log, encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = PAT.search(line)
            if m:
                h["lr"].append(float(m.group(3)))
                h["train_loss"].append(float(m.group(4)))
                h["train_acc"].append(float(m.group(5)))
                h["val_loss"].append(float(m.group(6)))
                h["val_acc"].append(float(m.group(7)))
                times.append(float(m.group(8)))
    best_epoch = max(range(len(h["val_acc"])), key=lambda i: h["val_acc"][i]) + 1
    meta = {"epochs_planned": args.epochs, "epochs_run": len(times),
            "best_epoch": best_epoch, "best_val_acc": max(h["val_acc"]),
            "sec_per_epoch": round(sum(times) / len(times), 1)}
    meta.update(json.loads(args.meta))
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "history": h}, f, ensure_ascii=False, indent=2)
    print(f"parsed {len(times)} epochs, best epoch {best_epoch}, "
          f"val {max(h['val_acc']):.4f}")


if __name__ == "__main__":
    main()
