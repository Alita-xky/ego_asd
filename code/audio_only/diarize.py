"""12-08 audio-only diarization baseline, step 2 (DiariZen venv, CPU): every exported test wav -> RTTM.
怎么用: . $A/venv/bin/activate; HF_HOME=$A/hf HF_HUB_OFFLINE=1 python $R/code/audio_only/diarize.py --model BUT-FIT/diarizen-wavlm-large-s80-md-v2 --tag diarizen_v2 --part 0 --nparts 10"""
import argparse, glob, os, time
import torch
A = os.environ.get('AO', '/home/ma-user/modelarts/user-job-dir/ego_asd/audio_only')
p = argparse.ArgumentParser(); p.add_argument('--model', required=True); p.add_argument('--tag', required=True)
p.add_argument('--part', type=int, default=0); p.add_argument('--nparts', type=int, default=1); p.add_argument('--threads', type=int, default=6); a = p.parse_args()
torch.set_num_threads(a.threads)
from diarizen.pipelines.inference import DiariZenPipeline
pipe = DiariZenPipeline.from_pretrained(a.model)
wavs = sorted(glob.glob(f'{A}/wav/*/*.wav'), key=lambda f: (f.split('/')[-2], int(os.path.basename(f)[:-4])))[a.part::a.nparts]
for f in wavs:
    src, vi = f.split('/')[-2], os.path.basename(f)[:-4]; o = f'{A}/out/{a.tag}/{src}/{vi}.rttm'
    if os.path.exists(o): continue
    os.makedirs(os.path.dirname(o), exist_ok=True); t = time.time()
    res = pipe(f)
    with open(o + '.tmp', 'w') as w:
        for turn, _, spk in res.itertracks(yield_label=True):
            w.write(f'SPEAKER {src}_{vi} 1 {turn.start:.3f} {turn.end - turn.start:.3f} <NA> <NA> spk{spk} <NA> <NA>\n')
    os.replace(o + '.tmp', o); print('DIAR', a.tag, src, vi, round(time.time() - t, 1), 's', flush=True)
print('DIAR_PART_DONE', a.part, flush=True)
