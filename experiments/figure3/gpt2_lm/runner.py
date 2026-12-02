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
                'datasets==2.21.0', 'accelerate==1.11.0', 'scipy', 'scikit-learn']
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
from src.utils.data import get_dataset
from src.utils.extract import extract_config, extract_key
from src.utils.submodule import Architecture
from src.mask.collect import collect_hidden_states
from src.mask.cluster import derive_head_tree, derive_neuron_tree, calculate_retained_head, calculate_retained_neuron
from src.utils.flops import flops_per_head, flops_per_neuron
from gpt2_masks import gates, fisher, search, rescale

assert torch.cuda.is_available(), 'GPU required'
torch.set_num_threads(4)
set_seed(OPTIONS['seed'])
OUT = Path('/kaggle/working/results') / OPTIONS['dataset'] / OPTIONS['stage']
OUT.mkdir(parents=True, exist_ok=True)
def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
save(OUT/'manifest.json', {**OPTIONS, 'source_sha256': SOURCE_SHA256,
    'python': sys.version, 'packages': {name: importlib.metadata.version(name) for name in
        ['torch','transformers','tokenizers','datasets','accelerate','huggingface-hub']},
    'mask_tuning_status': 'gpt2-v3: upstream search-only teacher, damped reconstruction, held-out train selection',
    'kcm_status': 'gpt2-v3: independent FFN-only KCM, held-out train selection', 'evaluation': '512-token nonoverlapping blocks, token-weighted causal NLL; no PPL clipping'})
task = 'wikitext-2-v1' if OPTIONS['dataset'] == 'wikitext2' else 'penn_treebank'
epochs = 10 if OPTIONS['dataset'] == 'wikitext2' else 20
tokenizer = AutoTokenizer.from_pretrained('gpt2')
# Same tokenize/concatenate/block recipe as src/utils/data.py, with explicit
# datasets-2.x PTB script opt-in and one process for deterministic grouping.
raw = load_dataset('ptb_text_only', 'penn_treebank', trust_remote_code=True) if task == 'penn_treebank' else load_dataset('wikitext', task)
column = 'sentence' if task == 'penn_treebank' else 'text'
def tokenize(batch):
    return tokenizer(batch[column])
tokens = raw.map(tokenize, batched=True, remove_columns=raw['train'].column_names)
def group(batch):
    joined={k:list(chain.from_iterable(v)) for k,v in batch.items()}
    length=len(joined['input_ids'])//512*512
    result={k:[v[i:i+512] for i in range(0,length,512)] for k,v in joined.items()}
    result['labels']=[x.copy() for x in result['input_ids']]
    return result
blocks=tokens.map(group,batched=True)
data = {'train':blocks['train'],'valid':blocks['validation'],'test':blocks['test']}
for split, ds in data.items():
    if min(map(len, ds['input_ids'])) != 512:
        raise RuntimeError(f'{split}: repo grouping emitted short blocks; preprocessing must be reviewed')
save(OUT/'data_sizes.json', {k: len(v) for k,v in data.items()})
def loader(ds, size=1):
    return DataLoader(ds, batch_size=size, collate_fn=default_data_collator, shuffle=False)
def fresh():
    return AutoModelForCausalLM.from_pretrained('gpt2', attn_implementation='eager').cuda()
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
        seed=OPTIONS['seed'],data_seed=OPTIONS['seed'],fp16=False,report_to='none',
        logging_steps=50,optim='adamw_torch',weight_decay=0.,warmup_ratio=0.)
    trainer=Trainer(model=model,args=args,train_dataset=data['train'],eval_dataset=data['valid'],
                    data_collator=default_data_collator,tokenizer=tokenizer)
    start=time.perf_counter(); trainer.train()
    result={'train_seconds':time.perf_counter()-start,'validation':evaluate(model,data['valid']),
            'test':evaluate(model,data['test'])}
    save(directory/'results.json',result)
    return result

results=[]
if OPTIONS['stage']=='baseline':
    model=fresh(); result=train(model,OUT)
    model.save_pretrained(OUT/'best_model');tokenizer.save_pretrained(OUT/'best_model')
    save(OUT/'baseline_manifest.json',{**OPTIONS,'task':task})
    print(json.dumps(result),flush=True)
elif OPTIONS['stage']=='dual_cp':
    base=fresh(); config=extract_config('gpt2',base)
    calibration=data['train'].remove_columns('labels')
    indices=random.sample(range(len(calibration)), min(3000,len(calibration)))
    save(OUT/'calibration_indices.json',indices)
    attention,neurons=collect_hidden_states(Architecture(base,extract_key('gpt2_lm'),config),loader(Subset(calibration,indices)))
    order=random.sample(range(len(attention[0])),200)
    attention=[x[order] for x in attention];neurons=[x[order] for x in neurons]
    _,ht=derive_head_tree(config,attention);_,nt=derive_neuron_tree(config,neurons)
    del base;gc.collect();torch.cuda.empty_cache()
    hc=flops_per_head(512,768,64);nc=flops_per_neuron(512,768)
    ac=hc*144;fc=nc*3072*12;total=ac+fc
    for ratio in OPTIONS['ratios']:
        print(f'START dual_cp FLOPs={ratio:.1f}', flush=True)
        directory=OUT/f'flops_{ratio:.1f}';directory.mkdir(exist_ok=True)
        removed=(1-ratio)*total/6
        if ac-removed<=0 or fc-5*removed<=0: raise RuntimeError('Original lambda5 budget infeasible')
        _,h=calculate_retained_head(512,config,ac-removed,ht,attention)
        _,n=calculate_retained_neuron(512,config,fc-5*removed,nt,neurons)
        actual=float((hc*h.sum()+nc*n.sum())/total)
        if actual>ratio+1e-6:raise RuntimeError('Budget exceeded')
        set_seed(OPTIONS['seed']);model=fresh()
        arch=Architecture(model,extract_key('gpt2_lm'),config);arch.prune(h,n);model.cuda()
        torch.save({'heads':h,'neurons':n},directory/'masks.pt')
        result=train(model,directory)
        torch.save(model.state_dict(),directory/'best_state_dict.pt')
        result.update(target=ratio,actual=actual);save(directory/'results.json',result)
        result['method']='dual_cp'
        save(directory/'results.json',result)
        results.append(result);save(OUT/'results.json',results)
        print(f'DONE dual_cp FLOPs={ratio:.1f}: '+json.dumps(result),flush=True)
        del model,arch;gc.collect();torch.cuda.empty_cache()
else:
    candidates=list(Path('/kaggle/input').rglob('baseline_manifest.json'))
    candidates=[p for p in candidates if json.loads(p.read_text())['dataset']==OPTIONS['dataset']]
    if len(candidates)!=1:raise RuntimeError(f'Expected one baseline output: {candidates}')
    manifest=json.loads(candidates[0].read_text())
    if manifest['seed']!=OPTIONS['seed']:raise RuntimeError('Baseline seed mismatch')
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
        model=AutoModelForCausalLM.from_pretrained(candidates[0].parent/'best_model',attn_implementation='eager').cuda().eval()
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
