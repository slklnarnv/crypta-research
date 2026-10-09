"""Command-line entry point: ``crypta <command>``.

Commands import their modules lazily so that, e.g., ``crypta encrypt`` does
not pay for PyTorch start-up.
"""

from __future__ import annotations

import argparse
import json
import sys

# Training distribution of the learned controller: (tier, length, plugs, budget).
# Lengths/plug counts bracket the benchmark grid; the benchmark uses the
# disjoint *test* split, so no benchmark plaintext is ever seen in training.
CONTROLLER_CONFIGS = [
    (1, 75, 10, 500_000),
    (1, 150, 10, 300_000),
    (2, 150, 6, 8_000_000),
    (2, 150, 10, 8_000_000),
    (2, 250, 6, 8_000_000),
    (2, 250, 10, 8_000_000),
    (2, 400, 10, 8_000_000),
    (3, 400, 6, 30_000_000),
]


def _encrypt(args) -> None:
    from .enigma import EnigmaKey, EnigmaMachine

    key = EnigmaKey.parse(args.rotors, args.rings, args.positions, args.plugs, args.reflector)
    print(EnigmaMachine(key).encrypt(args.text))


def _build_ngrams(args) -> None:
    from .scoring.ngram import NgramModel

    m = NgramModel.build()
    print("englishness anchors (ioc, uni, bi, tri, quad)")
    print("  english:", m.eng_mean.round(4))
    print("  random: ", m.rand_mean.round(4))


def _train_controller(args) -> None:
    from .agent.learned import train

    train(CONTROLLER_CONFIGS, episodes_per_config=args.episodes, iterations=args.iterations,
          epochs=args.epochs, workers=args.workers, seed=args.seed)


def _train_scorer(args) -> None:
    from .scoring.neural import train

    train(n_train=args.samples, epochs=args.epochs, seed=args.seed)


def _bench(args) -> None:
    from .bench.runner import run_experiment

    run_experiment(args.experiment, workers=args.workers, seeds=args.seeds)


def _figures(args) -> None:
    from .bench.figures import make_all

    make_all()


def _solve(args) -> None:
    from .search.solve import solve

    res = solve(args.ciphertext, budget=args.budget, policy=args.policy,
                rotors=args.rotors, rings=args.rings, positions=args.positions, reflector=args.reflector)
    print(json.dumps(res, indent=2))


def _serve(args) -> None:
    import uvicorn

    uvicorn.run("crypta.api.main:app", host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="crypta", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("encrypt", help="encrypt/decrypt text with an explicit key")
    e.add_argument("text")
    e.add_argument("--rotors", default="I II III")
    e.add_argument("--rings", default="AAA")
    e.add_argument("--positions", default="AAA")
    e.add_argument("--plugs", default="")
    e.add_argument("--reflector", default="B")
    e.set_defaults(fn=_encrypt)

    sub.add_parser("build-ngrams", help="download corpus, build n-gram tables").set_defaults(fn=_build_ngrams)

    t = sub.add_parser("train-controller", help="fitted MC policy iteration for the learned controller")
    t.add_argument("--episodes", type=int, default=12)
    t.add_argument("--iterations", type=int, default=4)
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--workers", type=int, default=None, help="default: sized from cores and free memory")
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=_train_controller)

    s = sub.add_parser("train-scorer", help="train the neural decryption-quality estimator")
    s.add_argument("--samples", type=int, default=120_000)
    s.add_argument("--epochs", type=int, default=6)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_train_scorer)

    b = sub.add_parser("bench", help="run a benchmark experiment on the test split")
    b.add_argument("experiment")
    b.add_argument("--workers", type=int, default=None, help="default: sized from cores and free memory")
    b.add_argument("--seeds", type=int, default=None, help="override seeds per cell")
    b.set_defaults(fn=_bench)

    sub.add_parser("figures", help="render plots + tables from results/").set_defaults(fn=_figures)

    v = sub.add_parser("solve", help="recover the key of a ciphertext")
    v.add_argument("ciphertext")
    v.add_argument("--rotors", help="known rotor order, e.g. 'II IV V'")
    v.add_argument("--rings", help="known ring settings, e.g. 'BUL'")
    v.add_argument("--positions", help="known start positions, e.g. 'WXC'")
    v.add_argument("--reflector", default="B")
    v.add_argument("--budget", type=int, default=8_000_000)
    v.add_argument("--policy", default="rules")
    v.set_defaults(fn=_solve)

    r = sub.add_parser("serve", help="start the API (and dashboard if built)")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8000)
    r.set_defaults(fn=_serve)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
