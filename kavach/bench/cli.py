"""``kavach bench run | all | table``."""
from __future__ import annotations

import glob
import os
import sys

from kavach.bench.attacks import ATTACKS
from kavach.bench.run import BenchConfig, results_table, run_one


def add_parser(subparsers) -> None:
    p = subparsers.add_parser("bench", help="Backdoor-detection benchmark on CIFAR-10 / GTSRB vs published defenses")
    sub = p.add_subparsers(dest="bench_command", required=True)
    common = []
    for name in ("run", "all"):
        q = sub.add_parser(name, help="one experiment" if name == "run" else "the full grid (datasets x attacks)")
        common.append(q)
        if name == "run":
            q.add_argument("--dataset", default="cifar10", choices=["cifar10", "gtsrb", "synthetic"])
            q.add_argument("--attack", default="badnets", choices=ATTACKS)
        else:
            q.add_argument("--datasets", nargs="+", default=["cifar10", "gtsrb"])
            q.add_argument("--attacks", nargs="+", default=list(ATTACKS), choices=ATTACKS)
            q.add_argument("--skip-existing", action="store_true", help="skip runs whose result file exists")
    for q in common:
        q.add_argument("--rate", type=float, help="poison rate (default 0.1; SIG 0.5 of the target class)")
        q.add_argument("--arch", default="resnet18", choices=["resnet18", "smallcnn"])
        q.add_argument("--epochs", type=int, default=30)
        q.add_argument("--trusted-fraction", type=float, default=0.1)
        q.add_argument("--subset", type=int, help="cap the training set size (quick runs)")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--data-root", default="bench_data")
        q.add_argument("--out", default="bench_results")
        q.add_argument("--device")
    t = sub.add_parser("table", help="Markdown table from result files")
    t.add_argument("--results", default="bench_results")
    t.add_argument("--out")


def _cfg(args, dataset, attack) -> BenchConfig:
    rate = args.rate if args.rate is not None else (0.5 if attack == "sig" else 0.1)
    return BenchConfig(dataset=dataset, attack=attack, rate=rate, arch=args.arch, epochs=args.epochs,
                       trusted_fraction=args.trusted_fraction, subset=args.subset, seed=args.seed,
                       data_root=args.data_root, out_dir=args.out, device=args.device)


def dispatch(args) -> int:
    log = lambda *a: print(*a, file=sys.stderr, flush=True)  # noqa: E731
    if args.bench_command == "run":
        r = run_one(_cfg(args, args.dataset, args.attack), log)
        log(f"  -> {r['path']}")
        return 0
    if args.bench_command == "all":
        from kavach.bench.data import load
        for ds in args.datasets:
            data = load(ds, args.data_root)
            for a in args.attacks:
                cfg = _cfg(args, ds, a)
                path = os.path.join(cfg.out_dir, f"{ds}_{a}_{cfg.arch}_s{cfg.seed}.json")
                if args.skip_existing and os.path.exists(path):
                    log(f"[bench] skip {path} (exists)")
                    continue
                run_one(cfg, log, data=data)
        text = results_table(glob.glob(os.path.join(args.out, "*.json")))
        print(text)
        return 0
    if args.bench_command == "table":
        text = results_table(glob.glob(os.path.join(args.results, "*.json")))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        print(text)
        return 0
    return 1
