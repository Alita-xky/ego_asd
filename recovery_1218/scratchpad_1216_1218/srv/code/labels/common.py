"""Shared paths and helpers for the EgoCom labelling pipeline.

记什么: where data lives on the node, conversation -> videos/persons, speech timelines at 25 fps.
"""
import csv, glob, json, os
import numpy as np

FPS = 25                     # label / ASD frame rate (Light-ASD works at 25 fps, 100 Hz MFCC)
SR = 16000                   # working audio rate
EGO = os.environ.get('EGO_ROOT', '/scratch/egocom')
META = os.environ.get('EGO_META', '/scratch/ego_label/meta')       # copy of repo egocom_dataset + timelines.json
WORK = os.environ.get('EGO_WORK', '/scratch/ego_label/work')       # caches (big)
OUT = os.environ.get('EGO_OUT', '/workspace/ego_asd/labels_out')   # labels + reports (kept)
MODELS = os.environ.get('EGO_MODELS', '/scratch/models')


def video_rows():
    return list(csv.DictReader(open(os.path.join(META, 'video_info.csv'))))


def conv_info(conv):
    """persons, camera persons and file paths of one conversation_id."""
    tl = json.load(open(os.path.join(META, 'timelines.json')))[conv]
    vids = {}
    for v in video_rows():
        if v['conversation_id'] != conv:
            continue
        name = v['video_name']
        mp4 = glob.glob(os.path.join(EGO, 'egocom720p', 'EGOCOM', '720p', '*', name + '.MP4'))
        vids[int(v['video_speaker_id'])] = {'name': name, 'mp4': mp4[0] if mp4 else None,
                                            'wav': os.path.join(EGO, 'egocom_audio_only', name + '.wav'),
                                            'duration': int(v['duration_seconds'])}
    # EgoCom ships some videos with another device's audio (found 11-22: day_2__con_1 parts 1<->3, day_2__con_2 parts
    # 1<->2; own-voice loudness vs transcript and left/right level vs face position both point the same way).
    # META/audio_swap.json {conv: {view: device whose wav belongs to that view's head}} pairs each video with its audio.
    sw = os.path.join(META, 'audio_swap.json')
    sw = json.load(open(sw)).get(conv, {}) if os.path.exists(sw) else {}
    wavs = {p: v['wav'] for p, v in vids.items()}
    for p, v in vids.items():
        if str(p) in sw:
            v['wav'] = wavs[int(sw[str(p)])]; v['wav_from'] = int(sw[str(p)])
    persons = sorted(int(k) for k in tl['segments'])
    return {'conv': conv, 'persons': persons, 'cams': sorted(vids), 'videos': vids,
            'segments': {int(k): v for k, v in tl['segments'].items()}, 'duration': tl['duration']}


def speech_mask(segments, n, fps=FPS, pad=0.0):
    """boolean [n] at fps: True where any segment covers the frame centre."""
    m = np.zeros(n, bool)
    for s, e in segments:
        a, b = int(np.ceil((s - pad) * fps)), int(np.floor((e + pad) * fps))
        m[max(a, 0):max(min(b + 1, n), 0)] = True
    return m


def workdir(conv, *sub):
    d = os.path.join(WORK, conv, *sub)
    os.makedirs(d, exist_ok=True)
    return d


def outdir(conv, *sub):
    d = os.path.join(OUT, conv, *sub)
    os.makedirs(d, exist_ok=True)
    return d
