"""Package source and one Figure-3 job without submitting it."""
import argparse,base64,hashlib,io,json,zipfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--username',required=True)
p.add_argument('--dataset',choices=['wikitext2','ptb','uvw'],required=True)
p.add_argument('--stage',choices=['baseline','dual_cp','postprune','all','context_ablation','lambda_ablation','calibration_ablation','calibration_light'],required=True)
p.add_argument('--method',choices=['kcm','mask_tuning','both'])
p.add_argument('--seed',type=int,default=2024)
p.add_argument('--micro-batch',type=int,default=2)
p.add_argument('--ratios',type=float,nargs='+')
a=p.parse_args()
a.method = a.method or ('both' if a.stage == 'all' else 'mask_tuning')
ablation = a.stage in ('context_ablation', 'lambda_ablation', 'calibration_ablation', 'calibration_light')
a.ratios = a.ratios or ([.6] if ablation else [.9,.8,.7,.6,.5])
if ablation and (a.dataset != 'uvw' or a.ratios != [.6]):
    p.error(f'{a.stage} requires UVW and a single 0.6 FLOPs target')
if a.micro_batch<1 or 32%a.micro_batch:p.error('micro-batch must divide effective batch 32')
if any(r not in [.9,.8,.7,.6,.5] for r in a.ratios):p.error('Figure3 ratios are .9,.8,.7,.6,.5')
folder=Path(__file__).resolve().parent
source=folder.parents[1]/'shared'/'pruning_source'
buffer=io.BytesIO()
with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:
    for f in source.rglob('*'):
        if f.is_file() and '__pycache__' not in f.parts and f.suffix in ['.py','.md']:
            z.write(f,'source/'+f.relative_to(source).as_posix())
    for name in ('gpt2_masks.py', 'uvw.py', 'context_ablation.py', 'uvw_scoring.py', 'calibration_sampling.py'):
        z.write(folder/name, 'app/'+name)
payload=buffer.getvalue()
options=vars(a).copy();options.pop('username')
slug=f'p-pruning-{a.dataset}-gpt2-'+(a.method if a.stage=='postprune' else a.stage.replace('_','-'))
job=folder/'jobs'/slug;job.mkdir(parents=True,exist_ok=True)
bootstrap=f'''from pathlib import Path
import base64,io,zipfile
ROOT=Path('/kaggle/working/figure3_source');ROOT.mkdir(parents=True,exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode({base64.b64encode(payload).decode()!r}))).extractall(ROOT)
SOURCE=ROOT/'source';APP=ROOT/'app'
OPTIONS={options!r}
SOURCE_SHA256={hashlib.sha256(payload).hexdigest()!r}
'''
(job/'run.py').write_text(bootstrap+(folder/'runner.py').read_text(encoding='utf-8'),encoding='utf-8')
metadata=dict(id=f'{a.username}/{slug}',title=slug,code_file='run.py',language='python',kernel_type='script',
              is_private=True,enable_gpu=True,enable_internet=True,machine_shape='NvidiaTeslaT4',
              dataset_sources=[],competition_sources=[],model_sources=[],
              kernel_sources=[f'{a.username}/p-pruning-{a.dataset}-gpt2-baseline'] if a.stage=='postprune' else [])
(job/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('Prepared jobs/' + slug)
