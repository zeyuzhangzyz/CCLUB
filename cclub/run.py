"""python -m cclub.run --config experiments/v1_paper/config.yaml --out results/v1"""
import argparse

from .experiment import run_experiment, to_markdown


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True, help="new output directory")
    p.add_argument("--jobs", type=int, default=1, help="seeds run in parallel")
    p.add_argument("--seeds", type=int, nargs="*", help="override the config's seeds")
    p.add_argument("--rounds", type=int, help="override the config's horizon")
    p.add_argument("--t-off", type=int, help="override the config's warm-start budget")
    args = p.parse_args()
    print(to_markdown(run_experiment(args.config, args.out, args.jobs, args.seeds, args.rounds, args.t_off)))


if __name__ == "__main__":
    main()
