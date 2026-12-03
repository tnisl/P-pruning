"""Score the original UVW v1 test blocks by article category at 60% FLOPs."""

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from gpt2_masks import gates
from uvw import BLOCK_SIZE, DATASET, REVISION, SPLIT_BLOCKS, load_articles, pack_articles

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pruning_source'))
from src.mask.kcm import apply_recipe
from src.utils.extract import extract_config, extract_key
from src.utils.submodule import Architecture


SOURCE_SHA256 = 'eeb3f693414c08e34bd574309a851373b4479aa292f914dd0769727a55f268c0'
METHOD_DIRS = {
    'dense': 'baseline',
    'dual_cp': 'dual_cp/flops_0.6',
    'mask_tuning': 'postprune/mask_tuning/flops_0.6',
    'kcm': 'postprune/kcm/flops_0.6',
}
GROUPS = ('người', 'đơn vị phân loại', 'còn lại')


def load_source(input_root):
    for path in input_root.rglob('baseline_manifest.json'):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('source_sha256') == SOURCE_SHA256 and manifest.get('dataset') == 'uvw':
            return path.parent.parent, manifest
    raise FileNotFoundError(f'Attach output of UVW Figure 3 v1 under {input_root}')


def load_model(root, method, device):
    dense_dir = root / 'baseline/best_model'
    directory = root / METHOD_DIRS[method]
    masks = None
    if method == 'dual_cp':
        config = AutoConfig.from_pretrained(dense_dir)
        model = AutoModelForCausalLM.from_config(config, attn_implementation='eager')
        structure = torch.load(directory/'masks.pt', map_location='cpu', weights_only=True)
        architecture = Architecture(model, extract_key('gpt2_lm'), extract_config('gpt2', model))
        architecture.prune(structure['heads'], structure['neurons'])
        model.load_state_dict(torch.load(directory/'best_state_dict.pt', map_location='cpu', weights_only=True))
        model.to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(dense_dir, attn_implementation='eager').to(device)
        if method == 'mask_tuning':
            state = torch.load(directory/'masks.pt', map_location='cpu', weights_only=True)
            masks = (state['heads'].to(device), state['neurons'].to(device))
        elif method == 'kcm':
            recipe = torch.load(directory/'recipe.pt', map_location='cpu', weights_only=True)
            apply_recipe(model, recipe)
    return model.eval(), masks


def article_indices(spans, block_size):
    # Position zero in each original block has no causal prediction.
    lengths = torch.tensor([stop - start for _, start, stop in spans])
    packed = torch.repeat_interleave(torch.arange(len(spans)), lengths)
    return packed.reshape(-1, block_size)[:, 1:].flatten()


@torch.inference_mode()
def score_articles(model, masks, input_ids, articles):
    context = gates(model, *masks) if masks is not None else nullcontext()
    losses = []
    with context:
        for block in input_ids:
            ids = torch.tensor([block], device=model.device)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1]
            losses.append(F.cross_entropy(logits.float(), ids[0, 1:], reduction='none').double().cpu())
    return torch.bincount(articles, weights=torch.cat(losses))


def summarize(rows):
    count = sum(row['predicted_tokens'] for row in rows)
    loss = math.fsum(row['nll_sum'] for row in rows) / count if count else None
    return {'articles': len(rows), 'predicted_tokens': count, 'loss': loss,
            'perplexity': math.exp(loss) if loss is not None else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=Path('/kaggle/input'))
    parser.add_argument('--output-dir', type=Path, default=Path('/kaggle/working/uvw_grouped'))
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root, manifest = load_source(args.input_root)
    subset = manifest['dataset_subset']
    if (subset['dataset'], subset['revision'], subset['seed']) != (DATASET, REVISION, manifest['seed']):
        raise ValueError('UVW dataset identity differs from the original run')

    tokenizer = AutoTokenizer.from_pretrained(root / 'baseline/best_model')
    test = load_articles(['test'], ['id', 'content', 'main_category'])['test']
    blocks, test_manifest, spans = pack_articles(test, tokenizer, SPLIT_BLOCKS['test'], manifest['seed'])
    if test_manifest != subset['splits']['test']:
        raise ValueError('Repacked articles differ from the original test subset')
    article_labels = dict(zip(test['id'], test['main_category']))
    original_blocks = blocks['input_ids']
    article_for_prediction = article_indices(spans, BLOCK_SIZE)
    counts = torch.bincount(article_for_prediction, minlength=len(spans)).tolist()
    articles = [{'id': ident, 'main_category': article_labels[ident], 'predicted_tokens': count}
                for (ident, _, _), count in zip(spans, counts, strict=True)]
    longest = max(range(len(articles)), key=lambda idx: counts[idx])

    output = {'source_script_version_id': 377410272, 'source_sha256': SOURCE_SHA256,
              'test_subset': test_manifest, 'longest_article': articles[longest], 'methods': {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for method, directory in METHOD_DIRS.items():
        print(f'START {method}', flush=True)
        original = json.loads((root/directory/'results.json').read_text(encoding='utf-8'))
        model, masks = load_model(root, method, device)
        sums = score_articles(model, masks, original_blocks, article_for_prediction).tolist()
        del model, masks
        rows = [{**article, 'nll_sum': sums[idx] if idx < len(sums) else 0.0}
                for idx, article in enumerate(articles)]
        overall = summarize(rows)
        reference = original['test']
        if (overall['predicted_tokens'] != reference['predicted_tokens'] or
                not math.isclose(overall['loss'], reference['loss'], abs_tol=0.002)):
            raise ValueError(f'{method}: regenerated test loss differs from v1: {overall} vs {reference}')
        grouped = {group: [] for group in GROUPS}
        for row in rows:
            label = row['main_category']
            grouped[label if label in GROUPS[:2] else 'còn lại'].append(row)
        result = {'target_flops': original.get('target', 1.0), 'actual_flops': original.get('actual', 1.0),
                  'reference_test': reference, 'overall': overall,
                  'without_longest_article': summarize(rows[:longest] + rows[longest + 1:]),
                  'groups': {group: summarize(entries) for group, entries in grouped.items()}}
        output['methods'][method] = {**result, 'per_article': rows}
        (args.output_dir/'results.json').write_text(json.dumps(output, indent=2, ensure_ascii=False,
                                                               allow_nan=False), encoding='utf-8')
        print(f'DONE {method}: {json.dumps(result, ensure_ascii=False)}', flush=True)


if __name__ == '__main__':
    main()
