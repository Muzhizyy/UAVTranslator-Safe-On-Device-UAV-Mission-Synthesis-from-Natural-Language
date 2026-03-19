from llamafactory.cli import main
import sys

if len(sys.argv) < 2:
    raise SystemExit("Usage: run_llamafactory_train.py <config.yaml>")

sys.argv = ["llamafactory-cli", "train", sys.argv[1]]
main()
