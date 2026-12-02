"""Fine-tune BERT on GLUE QNLI once; evaluate validation and export blind test predictions."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="0", USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false")
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--only-binary=tokenizers",
                "transformers==4.57.3", "tokenizers==0.22.1", "datasets==4.4.1", "accelerate==1.11.0", "scikit-learn", "scipy"], check=True)
import csv, json, time
from pathlib import Path
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, default_data_collator, set_seed

SEED=2024
OUT=Path('/kaggle/working/results/qnli_baseline')
OUT.mkdir(parents=True,exist_ok=True)
assert torch.cuda.is_available(), 'T4 GPU required'
set_seed(SEED)
tokenizer=AutoTokenizer.from_pretrained('bert-base-uncased')
raw=load_dataset('nyu-mll/glue','qnli')
assert len(raw['train'])==104743 and len(raw['validation'])==5463
assert set(raw['train']['label']) <= {0,1} and set(raw['validation']['label']) <= {0,1}
def tokenize(batch):
    return tokenizer(batch['question'], batch['sentence'],padding='max_length',truncation=True,max_length=128)
train=raw['train'].map(tokenize,batched=True,remove_columns=['question','sentence','idx'])
valid=raw['validation'].map(tokenize,batched=True,remove_columns=['question','sentence','idx'])
assert set(raw['test']['label']) == {-1}, 'Expected hidden GLUE test labels; review evaluation setup'
test=raw['test'].map(tokenize,batched=True,remove_columns=raw['test'].column_names)
def metrics(p):
    preds=np.argmax(p.predictions,axis=-1)
    return {'accuracy':accuracy_score(p.label_ids,preds),'f1':f1_score(p.label_ids,preds)}
model=AutoModelForSequenceClassification.from_pretrained('bert-base-uncased',num_labels=2)
args=TrainingArguments(output_dir=str(OUT/'checkpoints'),learning_rate=2e-5,num_train_epochs=4,
    per_device_train_batch_size=16,per_device_eval_batch_size=8,eval_strategy='epoch',save_strategy='epoch',
    load_best_model_at_end=True,metric_for_best_model='accuracy',greater_is_better=True,save_total_limit=1,
    seed=SEED,data_seed=SEED,fp16=False,optim='adamw_torch',weight_decay=0.,warmup_ratio=0.,
    lr_scheduler_type='linear',report_to='none',logging_steps=100,dataloader_num_workers=0)
trainer=Trainer(model=model,args=args,processing_class=tokenizer,train_dataset=train,eval_dataset=valid,
                data_collator=default_data_collator,compute_metrics=metrics)
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start=time.perf_counter()
trained=trainer.train(); torch.cuda.synchronize(); duration=time.perf_counter()-start
validation=trainer.evaluate()
trainer.save_model(str(OUT/'best_model')); tokenizer.save_pretrained(OUT/'best_model')
trainer.state.save_to_json(str(OUT/'trainer_state.json'))
pred=trainer.predict(test,metric_key_prefix='blind_test').predictions.argmax(-1)
with (OUT/'QNLI.tsv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.writer(f,delimiter='\t');writer.writerow(['index','prediction']);writer.writerows(zip(raw['test']['idx'],pred.tolist()))
selected={'seed':SEED,'task':'qnli','validation':validation,'training':trained.metrics,'training_seconds':duration,
          'evaluation_note':'GLUE QNLI test labels are hidden; QNLI.tsv contains blind predictions. Validation is not test.',
          'learning_rate':2e-5,'batch_size':16,'epochs':4,'max_length':128}
(OUT/'selected_trial.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
(OUT/'summary.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
print(f"QNLI validation: Accuracy={100*validation['eval_accuracy']:.2f}% F1={100*validation['eval_f1']:.2f}%; test predictions in QNLI.tsv",flush=True)
