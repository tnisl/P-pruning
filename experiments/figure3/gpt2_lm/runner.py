"""Appended to prepare.py bootstrap; paper settings with explicit port provenance."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='0', USE_TF='0', USE_FLAX='0', TOKENIZERS_PARALLELISM='false')
import subprocess, sys
import importlib.metadata
import time
print('Runtime:', sys.version, flush=True)
# Kaggle now runs Python 3.13. Tokenizers 0.19.x (required by transformers
# 4.44) has no compatible binary there; never fall back to a Rust source build.
requirements = ['transformers==4.57.3', 'tokenizers==0.22.1', 'huggingface-hub==0.36.2',
                'datasets==4.4.1' if OPTIONS['dataset'] == 'uvw' else 'datasets==2.21.0',
                'accelerate==1.11.0', 'scipy', 'scikit-learn']
def installed(requirement):
    name, _, version = requirement.partition('==')
    try:
        found = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return False
    return not version or found == version
if not all(installed(item) for item in requirements):
    for attempt in range(1, 4):
        print(f'Installing runtime dependencies, attempt {attempt}/3', flush=True)
        result = subprocess.run([sys.executable, '-m', 'pip', 'install',
            '--only-binary=tokenizers', '--retries', '2', '--timeout', '30', *requirements])
        if result.returncode == 0:
            break
        if attempt == 3:
            raise RuntimeError('Dependency installation failed after 3 attempts. If the log says '
                'NameResolutionError, Kaggle networking/DNS is unavailable in this session. '
                'Internet is requested in notebook metadata; restart the job when connectivity returns. '
                'No training has started.')
        time.sleep(15)
else:
    print('Pinned dependencies already installed; skipping pip network access.', flush=True)
import gc, json, math, random, time
import importlib.metadata
from contextlib import nullcontext
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, default_data_collator, set_seed
from datasets import load_dataset
from itertools import chain
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(APP))
from src.utils.extract import extract_config, extract_key
from src.utils.submodule import Architecture
from src.mask.collect import collect_hidden_states
from src.mask.cluster import derive_head_tree, derive_neuron_tree, calculate_retained_head, calculate_retained_neuron
from src.utils.flops import flops_per_head, flops_per_neuron
from gpt2_masks import gates, fisher, search, rescale

assert torch.cuda.is_available(), 'GPU required'
torch.set_num_threads(4)
set_seed(OPTIONS['seed'])
dataset_name = OPTIONS['dataset']
result_root = Path('/kaggle/working/results') / dataset_name
result_root.mkdir(parents=True, exist_ok=True)
def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def stage_directory(stage):
    directory = result_root / stage
    directory.mkdir(exist_ok=True)
    save(directory/'manifest.json', {**manifest, 'stage': stage})
    save(directory/'data_sizes.json', {key: len(split) for key, split in data.items()})
    return directory

task = {'wikitext2': 'wikitext-2-v1', 'ptb': 'penn_treebank', 'uvw': 'undertheseanlp/UVW-2026'}[dataset_name]
epochs = 20 if dataset_name == 'ptb' else 10
model_options = {'revision': '607a30d783dfa663caf39e06633721c8d4cfcd7e'} if dataset_name == 'uvw' else {}
manifest = {**OPTIONS, 'source_sha256': SOURCE_SHA256, 'model': 'gpt2', 'epochs': epochs, **model_options,
    'python': sys.version, 'packages': {name: importlib.metadata.version(name) for name in
        ['torch','transformers','tokenizers','datasets','accelerate','huggingface-hub']},
    'mask_tuning_status': 'gpt2-v3: upstream search-only teacher, damped reconstruction, held-out train selection',
    'kcm_status': 'gpt2-v3: independent FFN-only KCM, held-out train selection',
    'evaluation': '512-token nonoverlapping blocks, token-weighted causal NLL; no PPL clipping'}
tokenizer = AutoTokenizer.from_pretrained('gpt2', **model_options)
if dataset_name == 'uvw':
    from uvw import load_uvw_with_train_spans

    print('Preparing pinned UVW-2026 splits', flush=True)
    data, manifest['dataset_subset'], train_spans = load_uvw_with_train_spans(tokenizer, OPTIONS['seed'])
else:
    # Preserve the original PTB and WikiText-2 grouping recipe.
    raw = load_dataset('ptb_text_only', task, trust_remote_code=True) if dataset_name == 'ptb' else load_dataset('wikitext', task)
    column = 'sentence' if dataset_name == 'ptb' else 'text'

    def tokenize(batch):
        return tokenizer(batch[column])

    def group(batch):
        joined={k:list(chain.from_iterable(v)) for k,v in batch.items()}
        length=len(joined['input_ids'])//512*512
        result={k:[v[i:i+512] for i in range(0,length,512)] for k,v in joined.items()}
        result['labels']=[x.copy() for x in result['input_ids']]
        return result

    tokens = raw.map(tokenize, batched=True, remove_columns=raw['train'].column_names)
    blocks = tokens.map(group, batched=True)
    data = {'train':blocks['train'],'valid':blocks['validation'],'test':blocks['test']}
for split, ds in data.items():
    if not len(ds) or any(len(row) != 512 for row in ds['input_ids']):
        raise RuntimeError(f'{split}: repo grouping emitted short blocks; preprocessing must be reviewed')
print('Data blocks:', {key: len(split) for key, split in data.items()}, flush=True)
def loader(ds, size=1):
    return DataLoader(ds, batch_size=size, collate_fn=default_data_collator, shuffle=False)
def fresh():
    return AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager', **model_options).cuda()
@torch.no_grad()
def evaluate(model, ds, h=None, n=None):
    model.eval(); total = 0.; count = 0
    with gates(model,h,n) if h is not None else nullcontext():
        for batch in loader(ds):
            batch = {k:v.cuda() for k,v in batch.items()}
            tokens = int((batch['labels'][:,1:] != -100).sum())
            total += float(model(**batch).loss) * tokens; count += tokens
    loss = total/count
    if not math.isfinite(loss): raise RuntimeError('Nonfinite evaluation loss')
    ppl = math.exp(loss) if loss < 700 else None
    return {'loss':loss, 'perplexity':ppl, 'overflow':ppl is None, 'predicted_tokens':count}
def train(model, directory):
    args=TrainingArguments(output_dir=str(directory/'checkpoints'), learning_rate=1e-4,
        num_train_epochs=epochs, per_device_train_batch_size=OPTIONS['micro_batch'],
        gradient_accumulation_steps=32//OPTIONS['micro_batch'], per_device_eval_batch_size=1,
        eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,
        metric_for_best_model='loss',greater_is_better=False,save_total_limit=1,
        save_only_model=dataset_name == 'uvw',
        seed=OPTIONS['seed'],data_seed=OPTIONS['seed'],fp16=False,report_to='none',
        logging_steps=50,optim='adamw_torch',weight_decay=0.,warmup_ratio=0.)
    trainer=Trainer(model=model,args=args,train_dataset=data['train'],eval_dataset=data['valid'],
                    data_collator=default_data_collator,processing_class=tokenizer)
    start=time.perf_counter(); trainer.train()
    result={'train_seconds':time.perf_counter()-start,'validation':evaluate(model,data['valid']),
            'test':evaluate(model,data['test'])}
    save(directory/'results.json',result)
    return result

def run_baseline(OUT):
    print('START baseline', flush=True)
    model=fresh(); result=train(model,OUT)
    model.save_pretrained(OUT/'best_model');tokenizer.save_pretrained(OUT/'best_model')
    save(OUT/'baseline_manifest.json',{**manifest,'stage':'baseline','task':task})
    print('DONE baseline: '+json.dumps(result),flush=True)


def select_dual_cp_masks(config, ratio, head_trees, neuron_trees, attention, neurons, allocation=5):
    seq_len = 512  # Same reference, even when calibration uses a longer window.
    head_cost = flops_per_head(seq_len, config['d_emb'], config['head_size'])
    neuron_cost = flops_per_neuron(seq_len, config['d_emb'])
    attention_cost = head_cost * config['head_num'] * config['layer_num']
    ffn_cost = neuron_cost * config['d_ffn'] * config['layer_num']
    total = attention_cost + ffn_cost
    removed = (1 - ratio) * total / (1 + allocation)
    if attention_cost - removed <= 0 or ffn_cost - allocation * removed <= 0:
        raise RuntimeError(f'Lambda {allocation} budget infeasible')
    head_threshold, heads = calculate_retained_head(
        seq_len, config, attention_cost - removed, head_trees, attention)
    neuron_threshold, ffn = calculate_retained_neuron(
        seq_len, config, ffn_cost - allocation * removed, neuron_trees, neurons)
    actual = float((head_cost * heads.sum() + neuron_cost * ffn.sum()) / total)
    if actual > ratio + 1e-6:
        raise RuntimeError('Budget exceeded')
    return heads, ffn, {'target': ratio, 'actual': actual, 'flops_reference_tokens': seq_len,
                        'attention_retained': float(head_cost * heads.sum() / attention_cost),
                        'ffn_retained': float(neuron_cost * ffn.sum() / ffn_cost),
                        'head_threshold': head_threshold, 'neuron_threshold': neuron_threshold}


def prepare_dual_cp(OUT):
    base=fresh(); config=extract_config('gpt2',base)
    calibration=data['train'].remove_columns('labels')
    indices=random.sample(range(len(calibration)), min(3000,len(calibration)))
    save(OUT/'calibration_indices.json',indices)
    attention,neurons=collect_hidden_states(Architecture(base,extract_key('gpt2_lm'),config),loader(Subset(calibration,indices)))
    order=random.sample(range(len(attention[0])),200)
    attention=[x[order] for x in attention];neurons=[x[order] for x in neurons]
    _,ht=derive_head_tree(config,attention);_,nt=derive_neuron_tree(config,neurons)
    del base;gc.collect();torch.cuda.empty_cache()
    return config, ht, nt, attention, neurons


def run_dual_cp(OUT):
    results=[]
    config, ht, nt, attention, neurons = prepare_dual_cp(OUT)
    for ratio in OPTIONS['ratios']:
        print(f'START dual_cp FLOPs={ratio:.1f}', flush=True)
        directory=OUT/f'flops_{ratio:.1f}';directory.mkdir(exist_ok=True)
        h,n,budget=select_dual_cp_masks(config,ratio,ht,nt,attention,neurons)
        set_seed(OPTIONS['seed']);model=fresh()
        arch=Architecture(model,extract_key('gpt2_lm'),config);arch.prune(h,n);model.cuda()
        torch.save({'heads':h,'neurons':n},directory/'masks.pt')
        result=train(model,directory)
        torch.save(model.state_dict(),directory/'best_state_dict.pt')
        result.update(target=ratio,actual=budget['actual']);save(directory/'results.json',result)
        result['method']='dual_cp'
        save(directory/'results.json',result)
        results.append(result);save(OUT/'results.json',results)
        print(f'DONE dual_cp FLOPs={ratio:.1f}: '+json.dumps(result),flush=True)
        del model,arch;gc.collect();torch.cuda.empty_cache()


def grouped_test_data(seed):
    from uvw_scoring import load_grouped_test

    grouped = load_grouped_test(tokenizer, seed, manifest['dataset_subset']['splits']['test'])
    if grouped[0] != list(data['test']['input_ids']):
        raise ValueError('Grouped test tokens differ from the standard test split')
    return grouped


def evaluate_test_groups(model, grouped, test, directory):
    from uvw_scoring import scored_rows, summarize, summarize_groups

    rows = scored_rows(model, None, *grouped)
    total = summarize(rows)
    if (total['predicted_tokens'] != test['predicted_tokens'] or
            not math.isclose(total['loss'], test['loss'], abs_tol=0.002)):
        raise ValueError('Grouped and standard test scores differ')
    save(directory/'per_article.json', rows)
    return summarize_groups(rows)


def run_lambda_ablation(directory):
    seed = OPTIONS['seed']
    ratio = OPTIONS['ratios'][0]
    set_seed(seed)
    print('START shared Dual-CP calibration', flush=True)
    config, ht, nt, attention, neurons = prepare_dual_cp(directory)
    results, masks = {}, {}
    for allocation in (3, 5, 7):
        heads, ffn, budget = select_dual_cp_masks(config, ratio, ht, nt, attention, neurons, allocation)
        masks[allocation] = (heads, ffn)
        results[allocation] = {'lambda': allocation, **budget}
        run_dir = directory/f'lambda_{allocation}'
        run_dir.mkdir(exist_ok=True)
        torch.save({'heads': heads, 'neurons': ffn}, run_dir/'masks.pt')
        save(directory/'results.json', results)
        print(f'DONE mask lambda={allocation}: {budget}', flush=True)
    del ht, nt, attention, neurons

    grouped = grouped_test_data(seed)
    for allocation, (heads, ffn) in masks.items():
        print(f'START finetune lambda={allocation}', flush=True)
        set_seed(seed)
        model = fresh()
        Architecture(model, extract_key('gpt2_lm'), config).prune(heads, ffn)
        model.cuda()
        result = results[allocation]
        run_dir = directory/f'lambda_{allocation}'
        result['validation_before_finetune'] = evaluate(model, data['valid'])
        save(directory/'results.json', results)
        result['after_finetune'] = train(model, run_dir)
        save(directory/'results.json', results)
        result['test_groups'] = evaluate_test_groups(model, grouped, result['after_finetune']['test'], run_dir)
        save(directory/'results.json', results)
        print(f'DONE finetune lambda={allocation}: {json.dumps(result, ensure_ascii=False)}', flush=True)
        del model
        torch.cuda.empty_cache()


def run_calibration_ablation(directory, *, light=False):
    from calibration_sampling import LIGHT_QUOTAS, calibration_groups, sample_pair
    from context_ablation import mask_jaccard
    from uvw import BLOCK_SIZE, GROUPS, load_articles

    seed = OPTIONS['seed']
    rng = random.Random(seed)
    blocks = rng.sample(range(len(data['train'])), min(3000, len(data['train'])))
    save(directory/'calibration_indices.json', blocks)
    calibration = data['train'].remove_columns('labels')
    batches = loader(Subset(calibration, blocks))
    articles = load_articles(['train'], ['id', 'main_category'])['train']
    groups = calibration_groups(train_spans, dict(zip(articles['id'], articles['main_category'])), blocks)
    base = fresh()
    config = extract_config('gpt2', base)
    architecture = Architecture(base, extract_key('gpt2_lm'), config)
    results, masks = {}, {}
    strategies = ('stratified_light',) if light else ('random', 'stratified')
    for calibration_seed in (seed, seed + 1, seed + 2):
        sample_rng = rng if calibration_seed == seed else random.Random(calibration_seed)
        samples = sample_pair(groups, sample_rng, group_counts=LIGHT_QUOTAS if light else None)
        if light:
            samples = {'stratified_light': samples['stratified']}
        for strategy, indices in samples.items():
            print(f'START calibration {strategy} seed={calibration_seed}', flush=True)
            run_dir = directory/f'{strategy}_{calibration_seed}'
            run_dir.mkdir(exist_ok=True)
            counts = dict.fromkeys(GROUPS, 0)
            anchors = []
            for index in indices:
                block, position = divmod(index, BLOCK_SIZE)
                label = GROUPS[groups[block, position]]
                counts[label] += 1
                anchors.append({'train_block': blocks[block], 'position': position, 'group': label})
            save(run_dir/'anchors.json', anchors)
            attention, neurons = collect_hidden_states(architecture, batches, token_indices=indices)
            ht = derive_head_tree(config, attention)[1]
            nt = derive_neuron_tree(config, neurons)[1]
            heads, ffn, budget = select_dual_cp_masks(config, OPTIONS['ratios'][0], ht, nt, attention, neurons)
            del ht, nt, attention, neurons
            masks[strategy, calibration_seed] = (heads, ffn)
            result = {'strategy': strategy, 'calibration_seed': calibration_seed, 'anchor_groups': counts,
                      'lambda': 5, **budget}
            if calibration_seed != seed:
                ref_heads, ref_ffn = masks[strategy, seed]
                result['jaccard_vs_primary_seed'] = {'heads': mask_jaccard(heads, ref_heads),
                                                     'neurons': mask_jaccard(ffn, ref_ffn)}
            if strategy == 'stratified':
                ref_heads, ref_ffn = masks['random', calibration_seed]
                result['jaccard_vs_paired_random'] = {'heads': mask_jaccard(heads, ref_heads),
                                                     'neurons': mask_jaccard(ffn, ref_ffn)}
            results[run_dir.name] = result
            torch.save({'heads': heads, 'neurons': ffn}, run_dir/'masks.pt')
            save(directory/'results.json', results)
            print(f'DONE calibration {strategy} seed={calibration_seed}: {budget}', flush=True)
    del base, architecture
    torch.cuda.empty_cache()

    grouped = grouped_test_data(seed)
    for strategy in strategies:
        print(f'START finetune {strategy} seed={seed}', flush=True)
        set_seed(seed)
        model = fresh()
        Architecture(model, extract_key('gpt2_lm'), config).prune(*masks[strategy, seed])
        model.cuda()
        run_dir = directory/f'{strategy}_{seed}'
        result = results[run_dir.name]
        result['validation_before_finetune'] = evaluate(model, data['valid'])
        save(directory/'results.json', results)
        result['after_finetune'] = train(model, run_dir)
        save(directory/'results.json', results)
        result['test_groups'] = evaluate_test_groups(model, grouped, result['after_finetune']['test'], run_dir)
        save(directory/'results.json', results)
        print(f'DONE finetune {strategy}: {json.dumps(result, ensure_ascii=False)}', flush=True)
        del model
        torch.cuda.empty_cache()


def run_context_ablation(directory):
    from context_ablation import CONTEXT_LENGTHS, collect_aligned, mask_jaccard, sample_windows, similarity_summary

    seed = OPTIONS['seed']
    ratio = OPTIONS['ratios'][0]
    windows, anchors = sample_windows(list(chain.from_iterable(data['train']['input_ids'])), train_spans, seed)
    save(directory/'anchors.json', anchors)
    print(f'Sampled {len(anchors)} paired anchors across {len({a["article_id"] for a in anchors})} articles', flush=True)
    model = fresh()
    config = extract_config('gpt2', model)
    architecture = Architecture(model, extract_key('gpt2_lm'), config)
    results, masks = {}, {}
    for length in CONTEXT_LENGTHS:
        print(f'START calibration context={length}', flush=True)
        attention, neurons = collect_aligned(architecture, windows, length, OPTIONS['micro_batch'])
        head_distances, head_trees = derive_head_tree(config, attention)
        head_similarity = similarity_summary(head_distances)
        del head_distances
        neuron_distances, neuron_trees = derive_neuron_tree(config, neurons)
        neuron_similarity = similarity_summary(neuron_distances)
        del neuron_distances
        heads, ffn, budget = select_dual_cp_masks(config, ratio, head_trees, neuron_trees, attention, neurons)
        masks[length] = (heads, ffn)
        results[length] = {**budget, 'attention_similarity': head_similarity, 'ffn_similarity': neuron_similarity}
        run_dir = directory/f'context_{length}'
        run_dir.mkdir(exist_ok=True)
        torch.save({'heads': heads, 'neurons': ffn}, run_dir/'masks.pt')
        save(directory/'results.json', results)
        print(f'DONE calibration context={length}: {budget}', flush=True)
    del model, architecture
    torch.cuda.empty_cache()

    for length, (heads, ffn) in masks.items():
        result = results[length]
        result['jaccard_vs_512'] = {'heads': mask_jaccard(heads, masks[512][0]),
                                    'neurons': mask_jaccard(ffn, masks[512][1])}
        model = fresh()
        Architecture(model, extract_key('gpt2_lm'), config).prune(heads, ffn)
        result['validation_before_finetune'] = evaluate(model.cuda(), data['valid'])
        save(directory/'results.json', results)
        print(f'DONE validation context={length}: {result["validation_before_finetune"]}', flush=True)
        del model
        torch.cuda.empty_cache()

    for length, (heads, ffn) in masks.items():
        print(f'START finetune context={length}', flush=True)
        set_seed(seed)
        model = fresh()
        Architecture(model, extract_key('gpt2_lm'), config).prune(heads, ffn)
        result = train(model.cuda(), directory/f'context_{length}')
        results[length]['after_finetune'] = result
        save(directory/'results.json', results)
        print(f'DONE finetune context={length}: {result}', flush=True)
        del model
        torch.cuda.empty_cache()


def run_postprune(OUT, baseline=None):
    results=[]
    if baseline is None:
        candidates = [path.parent for path in Path('/kaggle/input').rglob('baseline_manifest.json')
                      if json.loads(path.read_text())['dataset'] == dataset_name]
        if len(candidates) != 1:
            raise RuntimeError(f'Expected one baseline output: {candidates}')
        baseline = candidates[0]
    baseline_manifest = json.loads((baseline/'baseline_manifest.json').read_text())
    if baseline_manifest['seed'] != OPTIONS['seed']:
        raise RuntimeError('Baseline seed mismatch')
    if dataset_name == 'uvw' and any(baseline_manifest.get(key) != manifest[key]
                                      for key in ('revision', 'dataset_subset')):
        raise RuntimeError('Baseline GPT-2 revision or UVW subset mismatch')
    shuffled_train = data['train'].shuffle(seed=OPTIONS['seed'])
    # Set aside disjoint training blocks before computing scores or fitting scales.
    holdout_size = min(64, len(shuffled_train) // 4)
    if not holdout_size:
        raise RuntimeError('Post-pruning requires at least four training blocks')
    calibration_size = min(2000, len(shuffled_train) - holdout_size)
    calibration = shuffled_train.select(range(calibration_size))
    scale_holdout = shuffled_train.select(range(calibration_size, calibration_size + holdout_size))
    batches = loader(calibration)
    save(OUT/'calibration.json', {'fit_blocks': calibration_size, 'holdout_blocks': holdout_size})

    def choose_scales(model, candidates):
        losses = {name: evaluate(model, scale_holdout, heads, neurons)['loss']
                  for name, (heads, neurons) in candidates.items()}
        winner = min(losses, key=losses.get)
        return candidates[winner], {'selected': winner, 'train_holdout_loss': losses}

    methods=['kcm','mask_tuning'] if OPTIONS['method']=='both' else [OPTIONS['method']]
    for method in methods:
        # Reload an independent baseline and reset randomness for each method.
        set_seed(OPTIONS['seed'])
        method_out=OUT/method
        method_out.mkdir(exist_ok=True)
        print(f'START METHOD {method}: calibration',flush=True)
        model=AutoModelForCausalLM.from_pretrained(baseline/'best_model',attn_implementation='eager').cuda().eval()
        if method=='mask_tuning':
            hg,ng=fisher(model,batches)
        else:
            from src.mask.kcm import collect_statistics,build_rankings,make_recipe
            statistics=collect_statistics(model,batches,scale_tokens=200,seed=OPTIONS['seed'])
            scores,diagnostics=build_rankings(model,statistics)
            save(method_out/'kcm_diagnostics.json',diagnostics)
        method_results=[]
        for ratio in OPTIONS['ratios']:
            print(f'START {method} FLOPs={ratio:.1f}',flush=True)
            directory=method_out/f'flops_{ratio:.1f}';directory.mkdir(exist_ok=True)
            if method=='mask_tuning':
                th,tn,_=search(model,hg,ng,math.sqrt(ratio),SOURCE,rearrange=False)
                h,n,actual=search(model,hg,ng,ratio,SOURCE)
                tuned_h,tuned_n,audit=rescale(model,batches,th,tn,h.clone(),n.clone())
                (h,n), selection = choose_scales(model, {
                    'binary': (h,n), 'sequential': (tuned_h,tuned_n),
                })
                torch.save({'heads':h.cpu(),'neurons':n.cpu(),'audit':audit,
                            'selection':selection},directory/'masks.pt')
                current=model
            else:
                import copy
                from src.mask.kcm import apply_recipe
                recipe=make_recipe(model,scores,statistics,ratio,512)
                kh=torch.ones(model.config.n_layer,model.config.n_head,device='cuda')
                kn=torch.stack(recipe['masks']).float().cuda()
                local_n=torch.stack(recipe['scales']).to(kn.device)
                _,sequential_n,reconstruction=rescale(
                    model,batches,kh,torch.ones_like(kn),kh.clone(),kn.clone(),neurons_only=True)
                (_,chosen_n), selection = choose_scales(model, {
                    'binary': (kh,kn), 'local': (kh,local_n), 'sequential': (kh,sequential_n),
                })
                recipe['scales']=list(chosen_n.cpu())
                recipe['selection']=selection
                recipe['sequential_audit']=reconstruction
                recipe['revision']='gpt2-v3'
                torch.save(recipe,directory/'recipe.pt')
                current=apply_recipe(copy.deepcopy(model),recipe).cuda()
                actual=recipe['budget']['actual_relative_flops'];h=n=None
            result={'target':ratio,'actual':actual,'method':method,'revision':'gpt2-v3',
                    'reconstruction':selection,
                    'validation':evaluate(current,data['valid'],h,n),'test':evaluate(current,data['test'],h,n)}
            results.append(result);method_results.append(result)
            save(directory/'results.json',result)
            save(method_out/'results.json',method_results);save(OUT/'results.json',results)
            print(f'DONE {method} FLOPs={ratio:.1f}: '+json.dumps(result),flush=True)
            if current is not model:del current
            gc.collect();torch.cuda.empty_cache()
        if method=='mask_tuning':del current,hg,ng,h,n,th,tn
        else:del statistics,scores
        del model
        gc.collect();torch.cuda.empty_cache()
        print(f'DONE METHOD {method}',flush=True)


stage = OPTIONS['stage']
if stage in ('baseline', 'all'):
    baseline_dir = stage_directory('baseline')
    run_baseline(baseline_dir)
    gc.collect();torch.cuda.empty_cache()
if stage in ('postprune', 'all'):
    run_postprune(stage_directory('postprune'), baseline_dir if stage == 'all' else None)
if stage in ('dual_cp', 'all'):
    run_dual_cp(stage_directory('dual_cp'))
if stage == 'context_ablation':
    run_context_ablation(stage_directory(stage))
if stage == 'lambda_ablation':
    run_lambda_ablation(stage_directory(stage))
if stage == 'calibration_ablation':
    run_calibration_ablation(stage_directory(stage))
if stage == 'calibration_light':
    run_calibration_ablation(stage_directory(stage), light=True)
