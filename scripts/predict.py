import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from molperturb_gr.inference import predict_csv

def main():
    p = argparse.ArgumentParser(description="Predict Delta and Gpost with MolPerturb-GR.")
    p.add_argument("--input", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-prefix", required=True)
    p.add_argument("--smiles-column", default="SMILES")
    p.add_argument("--gene-order", default=None)
    p.add_argument("--batch-size", type=int, default=256)
    a = p.parse_args()
    print("Saved:", *predict_csv(a.input, a.output_prefix, a.encoder, a.checkpoint,
                                smiles_col=a.smiles_column, gene_order_file=a.gene_order,
                                batch_size=a.batch_size), sep="\n")

if __name__ == "__main__": main()
