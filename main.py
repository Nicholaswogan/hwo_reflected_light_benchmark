import argparse
import importlib

MODELS = ("picaso", "rfast")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the reflected-light benchmark.")
    parser.add_argument("models", nargs="*", choices=MODELS, default=list(MODELS),
                        help="models to run (default: all)")
    args = parser.parse_args()

    # Import lazily so each model's dependencies are only needed when it runs.
    for model in args.models:
        importlib.import_module(f"{model}_benchmark").main()
