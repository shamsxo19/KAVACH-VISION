"""``kavach bench run | all | table | repair | repair-table | summary``."""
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
    helps = {"run": "one experiment", "all": "the full grid (datasets x attacks)",
             "repair": "repair the poisoned models: KAVACH filter + retrain vs fine-pruning (grid)"}
    for name in ("run", "all", "repair"):
        q = sub.add_parser(name, help=helps[name])
        common.append(q)
        if name == "run":
            q.add_argument("--dataset", default="cifar10", choices=["cifar10", "gtsrb", "synthetic"])
            q.add_argument("--attack", default="badnets", choices=ATTACKS)
        else:
            q.add_argument("--datasets", nargs="+", default=["cifar10", "gtsrb"])
            q.add_argument("--attacks", nargs="+", default=list(ATTACKS), choices=ATTACKS)
            q.add_argument("--skip-existing", action="store_true", help="skip runs whose result file exists")
        if name == "repair":
            q.add_argument("--remove-p", type=float, default=0.05, help="remove samples with KAVACH p below this")
            q.add_argument("--remove-p-target", type=float, default=0.5,
                           help="looser threshold inside the inferred target class (second pass)")
            q.add_argument("--ft-epochs", type=int, default=10, help="fine-pruning fine-tune epochs")
            q.add_argument("--oracle", action="store_true", help="also retrain without exactly the poison (upper bound)")
    for q in common:
        q.add_argument("--rate", type=float, help="poison rate (default 0.1; SIG 0.5 of the target class)")
        q.add_argument("--arch", default="resnet18", choices=["resnet18", "smallcnn"])
        q.add_argument("--epochs", type=int, default=30)
        q.add_argument("--trusted-fraction", type=float, default=0.1)
        q.add_argument("--subset", type=int, help="cap the training set size (quick runs)")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--target", type=int, default=0, help="the attacker's target class")
        q.add_argument("--data-root", default="bench_data")
        q.add_argument("--out", default="bench_results")
        q.add_argument("--device")
    for name in ("table", "repair-table"):
        t = sub.add_parser(name, help="Markdown table from " + ("detection" if name == "table" else "repair")
                           + " result files")
        t.add_argument("--results", default="bench_results")
        t.add_argument("--out")
    s = sub.add_parser("summary", help="Mean ± std over seeds, from all detection and repair result files")
    s.add_argument("--results", default="bench_results")
    s.add_argument("--out")


def _cfg(args, dataset, attack) -> BenchConfig:
    rate = args.rate if args.rate is not None else (0.5 if attack == "sig" else 0.1)
    return BenchConfig(dataset=dataset, attack=attack, rate=rate, arch=args.arch, epochs=args.epochs,
                       trusted_fraction=args.trusted_fraction, subset=args.subset, seed=args.seed, target=args.target,
                       data_root=args.data_root, out_dir=args.out, device=args.device)


def _complete_repair(path: str) -> bool:
    """A repair result counts as done only if it has every current method (older files are re-run;
    their cached models are reused)."""
    import json
    from kavach.bench.repair import METHODS
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        res = json.load(f).get("results", {})
    return all(m in res for m in METHODS if m != "oracle_retrain")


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
                path = os.path.join(cfg.out_dir, f"{ds}_{a}_{cfg.arch}{cfg.sid}.json")
                if args.skip_existing and os.path.exists(path):
                    log(f"[bench] skip {path} (exists)")
                    continue
                run_one(cfg, log, data=data)
        text = results_table([p for p in glob.glob(os.path.join(args.out, "*.json"))
                              if not os.path.basename(p).startswith("repair_")])
        print(text)
        return 0
    if args.bench_command == "repair":
        from kavach.bench.data import load
        from kavach.bench.repair import repair_table, run_repair
        for ds in args.datasets:
            data = load(ds, args.data_root)
            for a in args.attacks:
                cfg = _cfg(args, ds, a)
                path = os.path.join(cfg.out_dir, f"repair_{ds}_{a}_{cfg.arch}{cfg.sid}.json")
                if args.skip_existing and _complete_repair(path):
                    log(f"[repair] skip {path} (exists)")
                    continue
                run_repair(cfg, log, data=data, remove_p=args.remove_p, oracle=args.oracle, ft_epochs=args.ft_epochs,
                           remove_p_target=args.remove_p_target)
        print(repair_table(glob.glob(os.path.join(args.out, "repair_*.json"))))
        return 0
    if args.bench_command in ("table", "repair-table", "summary"):
        if args.bench_command == "summary":
            from kavach.bench.summary import summary
            text = summary(args.results)
        elif args.bench_command == "table":
            paths = [p for p in glob.glob(os.path.join(args.results, "*.json"))
                     if not os.path.basename(p).startswith("repair_")]
            text = results_table(paths)
        else:
            from kavach.bench.repair import repair_table
            text = repair_table(glob.glob(os.path.join(args.results, "repair_*.json")))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        print(text)
        return 0
    return 1
