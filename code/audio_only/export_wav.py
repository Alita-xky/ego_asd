"""12-08 audio-only diarization baselines, step 1 (main env): the exact 16 kHz audio our method hears (cache audio16k.npy,
2 channels averaged to mono) for every test view of EgoCom / EasyCom9 / Ego4D -> <A>/wav/<src>/<vi>.wav + list.json.
怎么用: . $R/zhao_env.sh; cd $R/code; python3 audio_only/export_wav.py [split=test] [srcs]"""
import json, os, sys
import numpy as np
from scipy.io import wavfile
from avsl.ident_gt import base_of
A = os.environ.get('AO', '/home/ma-user/modelarts/user-job-dir/ego_asd/audio_only')
SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'test'                      # 12-22: 'val' -> <A>/wav_val (EgoCom val, to set online DiariZen's delta)
SRCS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['egocom', 'easycom9', 'ego4d']
for src in SRCS:
    b = base_of(src, SPLIT); d = f'{A}/wav/{src}' if SPLIT == 'test' else f'{A}/wav_{SPLIT}/{src}'; os.makedirs(d, exist_ok=True); lst = {}
    for vi, V in enumerate(b.views):
        x = np.load(os.path.join(V.dir, 'audio16k.npy')).astype(np.float32).mean(1)
        wavfile.write(f'{d}/{vi}.wav', 16000, np.clip(x, -32768, 32767).astype(np.int16))
        lst[vi] = dict(name=V.name, dir=V.dir, sec=len(x) / 16000)
    json.dump(lst, open(f'{d}/list.json', 'w'), indent=1); print('WAV', src, len(lst), round(sum(v['sec'] for v in lst.values()) / 3600, 2), 'h', flush=True)
