"""Entry points for the retained native 1080p benchmarks."""

import argparse
import importlib
import sys

SUITES = {
    "train": "experiments.pht_tok.train",
    "evaluate": "experiments.pht_tok.evaluate",
    "runtime": "experiments.pht_tok.profile",
    "paired-runtime": "experiments.pht_tok.runtime_pair",
    "network": "experiments.pht_tok.network",
    "compare": "experiments.pht_tok.compare",
    "figures": "experiments.pht_tok.figures",
    "mutations": "experiments.pht_tok.mutations",
    "seal": "experiments.pht_tok.drec.calibrate",
    "drec-verify": "experiments.pht_tok.drec.verify",
    "dcvc": "baselines.dcvc_uf.evaluate",
    "adaptok": "baselines.adaptok.cli",
    "adaptok-latency": "baselines.adaptok.benchmark",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("args", nargs=argparse.REMAINDER, help="arguments accepted by the selected suite")
    options = parser.parse_args()
    sys.argv = [f"{parser.prog} {options.suite}", *options.args]
    importlib.import_module(SUITES[options.suite]).main()


if __name__ == "__main__":
    main()
