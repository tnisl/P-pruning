"""CPU-only UIT-VSFC data/calibration audit; no training or Kaggle calls."""
from pathlib import Path
from collections import Counter, defaultdict
import bisect
import hashlib
import io
import json
import random
import re
import unicodedata
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from pyvi import ViTokenizer
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE / 'dataset_audit'
OUT.mkdir(exist_ok=True)
REPO = 'uitnlp/vietnamese_students_feedback'

def fetch(url):
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    return r.content

def norm(s):
    return ' '.join(unicodedata.normalize('NFC', str(s)).lower().split())

def distribution(frame):
    c = Counter(int(v) for v in frame['sentiment'])
    return {str(k): {'n': c[k], 'pct': round(c[k] / len(frame) * 100, 4)} for k in (0,1,2)}

meta_path = OUT / 'source.json'
if meta_path.exists():
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
else:
    meta = json.loads(fetch(f'https://huggingface.co/api/datasets/{REPO}/revision/refs%2Fconvert%2Fparquet'))
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
revision = meta['sha']
frames, provenance = {}, {}
for split, expected in [('train',11426),('validation',1583),('test',3166)]:
    files = sorted(f['rfilename'] for f in meta['siblings']
                   if f['rfilename'].startswith(f'default/{split}/') and f['rfilename'].endswith('.parquet'))
    if not files:
        raise RuntimeError(f'No {split} parquet shards')
    parts, provenance[split] = [], []
    for name in files:
        local = OUT / (split + '-' + Path(name).name)
        if not local.exists():
            local.write_bytes(fetch(f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{name}'))
        blob=local.read_bytes()
        parts.append(pd.read_parquet(io.BytesIO(blob)))
        provenance[split].append({'file': name, 'sha256': hashlib.sha256(blob).hexdigest()})
    frames[split]=pd.concat(parts,ignore_index=True)
    assert len(frames[split])==expected
    print(split, len(frames[split]), distribution(frames[split]), flush=True)

report={'repo': REPO, 'revision':revision, 'provenance':provenance,
        'label_names': {'0':'negative','1':'neutral','2':'positive'},
        'class_distribution':{s:distribution(df) for s,df in frames.items()}}

tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'phobert-base-v2'),local_files_only=True,token=False)
encoded={}
report['lengths']={}
report['duplicate_audit']={}
report['examples']={str(c):[] for c in (0,1,2)}
for split,frame in frames.items():
    cache=OUT/f'{split}-tokens.json'
    if cache.exists():
        enc=json.loads(cache.read_text(encoding='utf-8'))
    else:
        sentences=[ViTokenizer.tokenize(str(s)) for s in frame['sentence']]
        enc={'segmented_words':[len(s.split()) for s in sentences],
             'input_ids':tokenizer(sentences,add_special_tokens=True,truncation=False)['input_ids']}
        cache.write_text(json.dumps(enc,ensure_ascii=False),encoding='utf-8')
    encoded[split]=enc
    lens=np.array([len(row) for row in enc['input_ids']])
    summaries={}
    for c in ('all',0,1,2):
        keep=np.ones(len(frame),dtype=bool) if c=='all' else frame['sentiment'].to_numpy()==c
        v=lens[keep]
        summaries[str(c)]={'n':int(len(v)),'bpe_with_special_mean':float(v.mean()),
                           'bpe_with_special_median':float(np.median(v)),
                           'bpe_with_special_p90':float(np.quantile(v,.9)),
                           'bpe_with_special_max':int(v.max()),
                           'segmented_word_mean':float(np.array(enc['segmented_words'])[keep].mean()),
                           'over_128_n':int((v>128).sum())}
    report['lengths'][split]=summaries
    texts=[norm(s) for s in frame['sentence']]
    groups=defaultdict(list)
    for text,label in zip(texts,frame['sentiment']):groups[text].append(int(label))
    conflicts={k:v for k,v in groups.items() if len(set(v))>1}
    report['duplicate_audit'][split]={'unique_sentences':len(groups),
        'duplicate_extra_rows':len(frame)-len(groups),
        'conflicting_sentence_groups':len(conflicts),
        'rows_in_conflicting_groups':sum(map(len,conflicts.values()))}
    if split=='train':
        for text,labels in conflicts.items():
            if len(report.get('conflicting_train_examples',[]))>=5:break
            report.setdefault('conflicting_train_examples',[]).append({'text':text,'labels':labels})
        for text,label in zip(frame['sentence'],frame['sentiment']):
            if len(report['examples'][str(label)])<3:
                report['examples'][str(label)].append(str(text))
    print(split,'lengths',summaries,'duplicates',report['duplicate_audit'][split],flush=True)

train=frames['train']
train_labels=train['sentiment'].to_numpy()
tr_groups=defaultdict(set)
for text,label in zip(train['sentence'],train_labels):tr_groups[norm(text)].add(int(label))
report['overlap_with_train']={}
for split in ('validation','test'):
    frame=frames[split]
    report['overlap_with_train'][split]={
        'same_text_n':sum(norm(t) in tr_groups for t in frame['sentence']),
        'same_text_same_label_n':sum(int(l) in tr_groups.get(norm(t),set()) for t,l in zip(frame['sentence'],frame['sentiment']))}

report['calibration_reconstruction']={}
for seed in (2024,42,123):
    rng=random.Random(seed)
    indices=rng.sample(range(len(train)),3000)
    token_lists=[encoded['train']['input_ids'][i][:127]+[tokenizer.eos_token_id]
                 if len(encoded['train']['input_ids'][i])>128 else encoded['train']['input_ids'][i]
                 for i in indices]
    ends=np.cumsum([len(v) for v in token_lists]).tolist()
    samples=rng.sample(range(ends[-1]),200)
    sampled_labels=Counter();examples=set();special=0;tokens=Counter();label_docs=defaultdict(set)
    for flat in samples:
        row=bisect.bisect_right(ends,flat)
        position=flat-(ends[row-1] if row else 0)
        idx=indices[row];label=int(train_labels[idx]);tid=token_lists[row][position]
        sampled_labels[label]+=1;examples.add(idx);label_docs[label].add(idx)
        special+=int(tid in tokenizer.all_special_ids)
        tokens[tokenizer.convert_ids_to_tokens(tid)]+=1
    item={'selected_sentence_labels':dict(Counter(int(train_labels[i]) for i in indices)),
          'valid_token_labels':dict(Counter({c:sum(len(tok) for idx,tok in zip(indices,token_lists) if int(train_labels[idx])==c) for c in (0,1,2)})),
          'sampled_token_labels':dict(sampled_labels),
          'distinct_contributing_sentences':len(examples),
          'distinct_contributing_sentences_per_label':{c:len(label_docs[c]) for c in (0,1,2)},
          'special_tokens_n':special,'most_frequent_sampled_tokens':tokens.most_common(12)}
    report['calibration_reconstruction'][str(seed)]=item
    print('CALIBRATION',seed,json.dumps(item,ensure_ascii=False),flush=True)

overall_tokens=Counter(tid for row in encoded['train']['input_ids'] for tid in row if tid not in tokenizer.all_special_ids)
report['train_bpe_common_tokens']=[(tokenizer.convert_ids_to_tokens(k),v) for k,v in overall_tokens.most_common(25)]
report['train_bpe_top20_share']=sum(v for _,v in overall_tokens.most_common(20))/sum(overall_tokens.values())
negation_groups=defaultdict(list)
for i,row in train.iterrows():
    text=norm(row['sentence'])
    key=' '.join(t for t in text.split() if t not in {'không','chưa','chẳng','chả'})
    negation_groups[key].append((int(i),int(row['sentiment']),text))
pairs=[]
for items in negation_groups.values():
    for i,a in enumerate(items):
        for b in items[i+1:]:
            if a[1]!=b[1] and a[2]!=b[2] and len(a[2])>15 and len(b[2])>15:
                pairs.append({'a_id':a[0],'a_label':a[1],'a_text':a[2],
                              'b_id':b[0],'b_label':b[1],'b_text':b[2]})
report['negation_minimal_pairs']=pairs
report['calibration_note']='Reconstruction uses the current pinned public data revision and tokenizer files on disk; confirm against saved calibration.json/logs to claim exact identity with past jobs. Label counts are audit only; pruning receives no labels.'
path=OUT/'audit.json'
path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('SAVED',path,flush=True)
