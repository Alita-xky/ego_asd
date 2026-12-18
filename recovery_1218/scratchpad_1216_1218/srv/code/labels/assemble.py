"""Assemble stage: who is each face track, then per-frame labels, statistics and RTTM.

Identity (v2, after the pilot showed mirrors and noisy profile/blurred faces):
  1 seed: cluster only good tracks (long, confident, big faces) by ArcFace embedding.
  2 name the main clusters with the "a person is (almost) never in their own camera" rule: Hungarian on
    the share of each cluster's face-time that falls in each person's own view (a person without a camera
    gets a fixed medium cost, so the cluster seen everywhere goes to them).
  3 every track -> the most similar person centroid. Most similar = the view's own wearer -> mirror
    reflection (kept, flagged). Too dissimilar or ambiguous -> unknown.
  Check, independent of 2: Light-ASD lip-sync AUC of each person's tracks against that person's transcript
  timeline (should be clearly > 0.5) and against the other persons' timelines (should be lower).
Speaking = transcript words (main label). Side label "sound" = the person's own glasses hear them (near-field
VAD from the audio stage): also covers laughs / backchannels whose words have no time in the transcript.
-1 = no near-field signal (person has no camera, or identity unknown).
Clock: transcript and near-field masks are on the transcript clock; each view's labels use them shifted by that
device's offset (audio stage, lag{p}), so labels follow the sound in that video. <conv>.rttm = transcript clock,
<conv>_P<p>.rttm = clock of view p's video/wav.
记什么 (OUT/<conv>/): labels_P<p>.csv (one row per face per 25 fps frame), frames_P<p>.csv
(wearer / off-screen speaking per frame), <conv>.rttm, identity.json, summary.json
怎么用: python -m labels.assemble <conversation_id>
"""
import csv, json, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering
from .common import FPS, conv_info, speech_mask, workdir, outdir
from .audio import auc, shift

CLUSTER_DIST = 0.5         # cosine distance threshold for seeding clusters
GOOD_MIN_DET = 12          # good track: >= 12 detected frames,
GOOD_MIN_SCORE = 0.65      #   mean detection score >= 0.65,
GOOD_MIN_SIZE = 40         #   median face height >= 40 px
NOCAM_COST = 0.25          # Hungarian cost for a person without a camera
SIM_MIN, MARGIN_MIN = 0.30, 0.08   # track -> person: cosine similarity floor and margin over the runner-up


def lipsync(tracks, q, talkv, n):
    pos, neg = [], []
    for t in tracks:
        y = talkv[t['view']][q][t['frames'].clip(0, n - 1)]
        pos.append(t['asd'][y]); neg.append(t['asd'][~y])
    pos = np.concatenate(pos) if pos else np.zeros(0); neg = np.concatenate(neg) if neg else np.zeros(0)
    return round(auc(pos, neg), 3) if len(pos) >= FPS and len(neg) >= FPS else None


def run(conv):
    ci = conv_info(conv); cams, persons = ci['cams'], ci['persons']
    n = int(ci['duration'] * FPS)
    talk = {p: speech_mask(ci['segments'].get(p, []), n) for p in persons}
    az = np.load(workdir(conv) + '/audio.npz')
    sound = {p: az[f'd{p}'][1][:n] > 0.5 for p in cams if f'd{p}' in az.files}
    lag = {p: int(az[f'lag{p}']) if f'lag{p}' in az.files else 0 for p in cams}
    talkv = {p: {q: shift(talk[q], lag[p], False) for q in persons} for p in cams}     # per view clock
    soundv = {p: {q: shift(sound[q], lag[p], False) for q in sound} for p in cams}
    T = []
    for p in cams:
        z = np.load(workdir(conv) + f'/faces_P{p}.npz', allow_pickle=True)
        for i, t in enumerate(z['tracks']):
            t = dict(t); t['view'] = p; t['id'] = f'P{p}_T{i:03d}'; T.append(t)
    rep = {'conv': conv, 'cams': cams, 'persons': persons, 'tracks': len(T)}
    if not T:
        json.dump(rep, open(outdir(conv) + '/summary.json', 'w'), indent=1); print(rep); return
    E = np.stack([t['emb'] for t in T]); dur = np.array([len(t['frames']) / FPS for t in T])
    good = np.array([t['det'].sum() >= GOOD_MIN_DET and t['score'][t['det']].mean() >= GOOD_MIN_SCORE and
                     np.median(t['boxes'][:, 3] - t['boxes'][:, 1]) >= GOOD_MIN_SIZE for t in T])
    gi = np.where(good)[0]
    rep['good_tracks'] = int(len(gi)); rep['good_seconds'] = round(float(dur[gi].sum()), 1)
    lab = AgglomerativeClustering(n_clusters=None, metric='cosine', linkage='average',
                                  distance_threshold=CLUSTER_DIST).fit_predict(E[gi]) if len(gi) > 1 else np.zeros(len(gi), int)
    cl = sorted(np.unique(lab), key=lambda c: -dur[gi][lab == c].sum())[: len(persons)]
    # share of each main cluster's face-time inside each person's own view
    share = np.zeros((len(cl), len(persons)))
    for a, c in enumerate(cl):
        idx = gi[lab == c]; tot = dur[idx].sum()
        for b, q in enumerate(persons):
            share[a, b] = dur[idx][[T[i]['view'] == q for i in idx]].sum() / tot if q in cams else NOCAM_COST
    r, c_ = linear_sum_assignment(share)
    seed = {persons[b]: gi[lab == cl[a]] for a, b in zip(r, c_)}
    cent = {q: E[idx].mean(0) / np.linalg.norm(E[idx].mean(0)) for q, idx in seed.items()}
    rep['seed'] = {str(q): {'cluster_seconds': round(float(dur[idx].sum()), 1),
                            'share_in_own_view': round(float(share[list(r).index(a)][persons.index(q)]), 3)}
                   for a, (q, idx) in zip(r, seed.items())}
    # every track -> nearest person centroid
    qs = sorted(cent); C = np.stack([cent[q] for q in qs]); S = E @ C.T
    for i, t in enumerate(T):
        o = np.argsort(-S[i]); best, sim = qs[o[0]], float(S[i, o[0]])
        marg = sim - float(S[i, o[1]]) if len(o) > 1 else 1.0
        t['sim'], t['margin'] = sim, marg
        if sim < SIM_MIN or marg < MARGIN_MIN:
            t['identity'], t['note'] = -1, 'unknown'
        elif best == t['view']:
            t['identity'], t['note'] = best, 'reflection'
        else:
            t['identity'], t['note'] = best, 'person'
    # check: lip-sync AUC of each person's (non-reflection) tracks vs every person's timeline
    rep['lipsync_auc'] = {}
    for q in persons:
        tq = [t for t in T if t['identity'] == q and t['note'] == 'person']
        rep['lipsync_auc'][str(q)] = {f'vs_P{x}': lipsync(tq, x, talkv, n) for x in persons}
    sec = lambda f: round(float(sum(d for t, d in zip(T, dur) if f(t))), 1)
    rep['face_seconds'] = round(float(dur.sum()), 1)
    rep['identity_seconds'] = {**{f'P{q}': sec(lambda t, q=q: t['identity'] == q and t['note'] == 'person') for q in persons},
                               'reflection': sec(lambda t: t['note'] == 'reflection'), 'unknown': sec(lambda t: t['note'] == 'unknown')}
    json.dump({'centroid_persons': qs, 'tracks': {t['id']: {'identity': t['identity'], 'note': t['note'],
                                                           'sim': round(t['sim'], 3), 'margin': round(t['margin'], 3),
                                                           'seconds': round(len(t['frames']) / FPS, 2)} for t in T}},
              open(outdir(conv) + '/identity.json', 'w'), indent=1)
    # per-frame labels
    stats = {}
    for p in cams:
        vt = [t for t in T if t['view'] == p]
        talk, sound = talkv[p], soundv[p]          # this view's clock from here on
        visible = {q: np.zeros(n, bool) for q in persons}
        with open(outdir(conv) + f'/labels_P{p}.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['video', 'frame', 'time', 'track', 'x1', 'y1', 'x2', 'y2', 'identity', 'id_note', 'speaking', 'sound', 'asd_logit', 'detected'])
            for t in vt:
                q = t['identity']
                for i, k in enumerate(t['frames']):
                    if k >= n: break
                    if q in visible and t['note'] == 'person': visible[q][k] = True
                    spk = int(talk[q][k]) if q in talk else -1
                    snd = int(sound[q][k]) if q in sound else -1
                    b = t['boxes'][i]
                    w.writerow([ci['videos'][p]['name'], int(k), f'{k / FPS:.2f}', t['id'], *[f'{x:.1f}' for x in b], q, t['note'], spk, snd, f'{t["asd"][i]:.2f}', int(t['det'][i])])
        wearer = talk[p]
        off = np.zeros(n, bool); off_who = [[] for _ in range(n)]
        for q in persons:
            if q == p: continue
            m = talk[q] & ~visible[q]
            off |= m
            for k in np.where(m)[0]: off_who[k].append(q)
        with open(outdir(conv) + f'/frames_P{p}.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['frame', 'time', 'wearer_speaking', 'offscreen_speaking', 'offscreen_who', 'visible_speaking', 'wearer_sound', 'sound_who'])
            for k in range(n):
                vis_spk = [q for q in persons if q != p and talk[q][k] and visible[q][k]]
                w.writerow([k, f'{k / FPS:.2f}', int(wearer[k]), int(off[k]), ' '.join(map(str, off_who[k])), ' '.join(map(str, vis_spk)),
                            int(sound[p][k]) if p in sound else -1, ' '.join(str(q) for q in sound if sound[q][k])])
        others_talk = np.any([talk[q] for q in persons if q != p], 0)
        stats[p] = {'wearer_speaking_s': round(wearer.sum() / FPS, 1),
                    'others_speaking_s': round(others_talk.sum() / FPS, 1),
                    'others_speaking_visible_frac': round(float((others_talk & ~off).sum() / max(others_talk.sum(), 1)), 3),
                    'offscreen_speaking_s': round(off.sum() / FPS, 1),
                    'wearer_sound_s': round(sound[p].sum() / FPS, 1) if p in sound else None,
                    'wearer_sound_not_transcript_s': round((sound[p] & ~wearer).sum() / FPS, 1) if p in sound else None,
                    'tracks': len(vt), 'face_seconds': round(sum(len(t['frames']) for t in vt) / FPS, 1)}
    rep['per_view'] = stats
    rep['lag_s'] = {p: lag[p] / FPS for p in cams}
    for name, off in [(conv, 0.0)] + [(f'{conv}_P{p}', lag[p] / FPS) for p in cams]:
        with open(outdir(conv) + f'/{name}.rttm', 'w') as f:
            for q in persons:
                for s, e in ci['segments'].get(q, []):
                    f.write(f'SPEAKER {name} 1 {max(s + off, 0):.2f} {e - s:.2f} <NA> <NA> P{q} <NA> <NA>\n')
    json.dump(rep, open(outdir(conv) + '/summary.json', 'w'), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    run(sys.argv[1])
