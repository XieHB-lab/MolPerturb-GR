import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molperturb_gr.config import Config
from molperturb_gr.pipeline import run_training

def main():
    p = argparse.ArgumentParser(description="Train MolPerturb-GR using the reference three-stage pipeline.")
    p.add_argument("--root", default=r"E:\diffusion")
    p.add_argument("--no-global", action="store_true")
    p.add_argument("--no-external", action="store_true")
    args = p.parse_args()
    run_training(Config(root=Path(args.root)), run_global=not args.no_global, run_external=not args.no_external)

if __name__ == "__main__": main()
