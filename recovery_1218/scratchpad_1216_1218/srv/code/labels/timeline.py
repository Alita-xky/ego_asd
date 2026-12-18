"""Build 'who speaks when' timelines from EgoCom word-level transcripts.

记什么: per conversation_id, per speaker_id, a list of speech segments [start, end] (seconds),
made by merging consecutive words of the same speaker when the gap is short.
怎么用: python timeline.py <egocom_dataset dir> <out dir>
Writes timelines.json and prints sanity statistics (speaker-id mapping, overlap, gaps).
"""
import csv, json, os, sys, collections

MERGE_GAP = 0.5   # s: words of one speaker closer than this become one segment
PUNCT = set('.,?!;:-"\'')


def load_words(path):
    words = collections.defaultdict(list)  # conv -> [(start, end, speaker, word)]
    for r in csv.DictReader(open(path)):
        w = r['word'].strip()
        if not w or all(c in PUNCT for c in w):
            continue  # punctuation rows repeat the previous word's timing
        if r['startTime'] == '':
            continue
        s = float(r['startTime'])
        e = float(r['endTime']) if r['endTime'] != '' else s + 0.3  # 343 rows lack an end time
        words[r['conversation_id']].append((s, e, int(r['speaker_id']), w))
    return words


def merge(words, gap=MERGE_GAP):
    segs = collections.defaultdict(list)
    for s, e, spk, _ in sorted(words):
        L = segs[spk]
        if L and s - L[-1][1] <= gap:
            L[-1][1] = max(L[-1][1], e)
        else:
            L.append([s, e])
    return segs


def total(segs):
    return sum(e - s for s, e in segs)


def overlap(a, b):
    i = j = 0; t = 0.0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo: t += hi - lo
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return t


def main(ds, out):
    vids = list(csv.DictReader(open(os.path.join(ds, 'video_info.csv'))))
    words = load_words(os.path.join(ds, 'ground_truth_transcriptions.csv'))
    conv_vids = collections.defaultdict(list)
    for v in vids:
        conv_vids[v['conversation_id']].append(v)
    res, stats = {}, collections.Counter()
    print(f'{"conversation":28s} cams  cam_ids  transcript_ids  dur  speech%  overlap%  words')
    for conv, vs in sorted(conv_vids.items()):
        cam_ids = sorted(int(v['video_speaker_id']) for v in vs)
        dur = max(int(v['duration_seconds']) for v in vs)
        w = words.get(conv, [])
        segs = merge(w)
        tr_ids = sorted(segs)
        spk_time = {k: total(v) for k, v in segs.items()}
        ov = sum(overlap(segs[a], segs[b]) for i, a in enumerate(tr_ids) for b in tr_ids[i + 1:])
        speech = sum(spk_time.values())
        # name/camera check: does person_N in the video name equal video_speaker_id?
        name_ok = all(v['video_name'].split('person_')[1].split('_')[0] == v['video_speaker_id'] for v in vs)
        stats['name_matches_speaker_id'] += name_ok
        stats['convs'] += 1
        stats['transcript_ids_superset_of_cams'] += set(cam_ids) <= set(tr_ids)
        print(f'{conv:28s} {len(vs):4d}  {str(cam_ids):8s} {str(tr_ids):14s} {dur:5d}  {100*speech/max(dur,1):6.1f}  {100*ov/max(speech,1e-9):7.1f}  {len(w):6d}')
        res[conv] = {'duration': dur, 'camera_speaker_ids': cam_ids,
                     'videos': {v['video_speaker_id']: v['video_name'] for v in vs},
                     'segments': {str(k): v for k, v in segs.items()},
                     'speech_seconds': spk_time}
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, 'timelines.json'), 'w'))
    print(dict(stats))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
