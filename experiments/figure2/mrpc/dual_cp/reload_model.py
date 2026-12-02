"""Reload one saved structurally pruned model using the packaged source snapshot.

Example after downloading all outputs:
python reload_model.py --source PATH/local_source --run PATH/results/mrpc_dual_cp_flops/flops_0.6
"""
import argparse
import json
import sys
from pathlib import Path
import torch
from transformers import BertConfig, BertForSequenceClassification


def load_pruned_model(source, run):
    sys.path.insert(0, str(source))
    from src.utils.extract import extract_config, extract_key
    from src.utils.submodule import Architecture
    model = BertForSequenceClassification(BertConfig.from_dict(json.loads((run / "dense_config.json").read_text())))
    architecture = Architecture(model, extract_key("bert_classifier"), extract_config("bert", model))
    head_mask = torch.load(run / "head_mask.pt", map_location="cpu", weights_only=True)
    neuron_mask = torch.load(run / "neuron_mask.pt", map_location="cpu", weights_only=True)
    architecture.prune(head_mask, neuron_mask)
    model.load_state_dict(torch.load(run / "best_state_dict.pt", map_location="cpu", weights_only=True))
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    model = load_pruned_model(args.source, args.run)
    print("Loaded parameters:", sum(parameter.numel() for parameter in model.parameters()))
