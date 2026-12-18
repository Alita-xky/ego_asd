"""Batch: label every EgoCom conversation, a few at a time; each finished one is copied to /workspace right away.

记什么 (/scratch/ego_label/batch/): STATUS (one line, refreshed every minute), progress.jsonl (one line per
conversation: ok / fail + failed stage + seconds), logs/<conv>.log. Outputs OUT/<conv> -> KEEP/<conv>, the small
WORK files (audio/faces npz) -> KEEP/<conv>/work, then KEEP/<conv>/DONE2. After labelling, avsl.prep builds the training
cache (/scratch, not copied); a prep failure is recorded but does not block the copy. Failed conversations are recorded,
never silently dropped; rerunning redoes only conversations without KEEP/<conv>/DONE2: first those never labelled,
then those labelled by the v1 batch (11-20, WORK lost with /scratch: faces redone, old labels moved to KEEP/_v1/<conv>).
New lease (/scratch wiped): conversations with KEEP/<conv>/DONE2 are not labelled again; their label files and WORK npz are
copied back from KEEP and only the training cache is rebuilt (~6 min per 75 min of video; needs the EgoCom videos).
怎么用: python -m labels.batch [--workers 4] [--review 8]   (--review N: review clips for N evenly spaced conversations)
"""
import argparse, json, os, subprocess, sys, threading, time, queue
from concurrent.futures import ThreadPoolExecutor, as_completed
from .common import OUT, WORK, video_rows

KEEP = os.environ.get('EGO_KEEP', '/workspace/ego_asd/labels_out')
B = os.environ.get('EGO_BATCH', '/scratch/ego_label/batch')
CACHE = os.environ.get('AVSL_CACHE', '/scratch/ego_label/avsl_cache')
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
lock = threading.Lock()
DEVS = [d for d in os.environ.get('EGO_DEVS', '').split(',') if d]   # e.g. npu:0,...,npu:7 (Ascend box); empty = EGO_DEV / default
slots = queue.Queue()                                                  # one device per running conversation
state = {'running': {}, 'ok': 0, 'fail': [], 'copied': 0, 'copy_fail': [], 'prep_fail': [], 'done_s': 0.0}


def note(rec):
    with lock, open(f'{B}/progress.jsonl', 'a') as f:
        f.write(json.dumps(rec) + '\n')


def label(conv, review, vsec):
    t0 = time.time(); stages = ['audio', 'faces', 'assemble'] + (['review'] if review else [])
    with lock: state['running'][conv] = 'audio'
    failed = None; dev = slots.get(); env = dict(os.environ, EGO_DEV=dev) if dev else None
    with open(f'{B}/logs/{conv}.log', 'w') as log:
        for s in stages:
            mark = f'{WORK}/{conv}/{s}.ok'          # audio/faces are slow: never redo a finished one
            if s in ('audio', 'faces') and os.path.exists(mark): continue
            with lock: state['running'][conv] = s
            args = [sys.executable, '-m', f'labels.{s}', conv] + (['2'] if s == 'review' else [])
            if subprocess.run(args, cwd=CODE, stdout=log, stderr=subprocess.STDOUT, env=env).returncode != 0:
                failed = s; break
            if s in ('audio', 'faces'): open(mark, 'w').close()
    slots.put(dev)
    if failed is None:
        with lock: state['running'][conv] = 'prep'
        with open(f'{B}/logs/{conv}.prep.log', 'w') as log:
            if subprocess.run([sys.executable, '-m', 'avsl.prep', conv], cwd=CODE, stdout=log, stderr=subprocess.STDOUT).returncode != 0:
                with lock: state['prep_fail'].append(conv)
    with lock:
        state['running'].pop(conv, None); state['done_s'] += vsec
        if failed: state['fail'].append(conv)
        else: state['ok'] += 1
    note({'conv': conv, 'ok': failed is None, 'failed_stage': failed, 'prep_ok': conv not in state['prep_fail'], 'seconds': round(time.time() - t0), 'video_s': vsec})
    return conv


def restore_prep(conv, vsec):
    """already labelled and saved on an earlier lease: copy labels + WORK npz back from KEEP, rebuild the cache only."""
    t0 = time.time()
    with lock: state['running'][conv] = 'restore'
    cmd = (f'mkdir -p {WORK}/{conv} {OUT}/{conv} && cp {KEEP}/{conv}/work/* {WORK}/{conv}/ && '
           f'cp {KEEP}/{conv}/*.csv {KEEP}/{conv}/*.json {KEEP}/{conv}/*.rttm {OUT}/{conv}/')
    ok = subprocess.run(['bash', '-c', cmd], timeout=3600).returncode == 0
    if ok:
        with lock: state['running'][conv] = 'prep'
        with open(f'{B}/logs/{conv}.prep.log', 'w') as log:
            ok = subprocess.run([sys.executable, '-m', 'avsl.prep', conv], cwd=CODE, stdout=log, stderr=subprocess.STDOUT).returncode == 0
    with lock:
        state['running'].pop(conv, None); state['done_s'] += vsec
        if ok: state['ok'] += 1
        else: state['prep_fail'].append(conv)
    note({'conv': conv, 'mode': 'restore', 'ok': ok, 'prep_ok': ok, 'seconds': round(time.time() - t0), 'video_s': vsec})
    return None                                            # nothing new to copy to KEEP


def copier(q):
    """/workspace (sshfs) can stall; copies run here so labelling never waits on it."""
    while True:
        conv = q.get()
        if conv is None: return
        ok = False
        for _ in range(3):
            old = f'mkdir -p {KEEP}/_v1 && mv {KEEP}/{conv} {KEEP}/_v1/{conv} && ' if os.path.exists(f'{KEEP}/{conv}/DONE') and not os.path.exists(f'{KEEP}/_v1/{conv}') else ''
            p = subprocess.Popen(['bash', '-c', old + f'mkdir -p {KEEP} && cp -r {OUT}/{conv} {KEEP}/ && mkdir -p {KEEP}/{conv}/work && '
                                  f'cp {WORK}/{conv}/*.npz {WORK}/{conv}/*.ok {KEEP}/{conv}/work/ && touch {KEEP}/{conv}/DONE2'])
            try:
                ok = p.wait(timeout=1800) == 0
            except subprocess.TimeoutExpired:
                p.kill()
            if ok: break
            time.sleep(60)
        with lock:
            if ok: state['copied'] += 1
            else: state['copy_fail'].append(conv)


def status(total, total_s, t0, stop):
    while not stop.is_set():
        with lock:
            el = time.time() - t0; rate = state['done_s'] / el if el > 60 and state['done_s'] else 0
            eta = (total_s - state['done_s']) / rate / 60 if rate else -1
            line = (f"{time.strftime('%m-%d %H:%M')} ok={state['ok']} fail={len(state['fail'])} total={total} "
                    f"copied={state['copied']} copy_fail={len(state['copy_fail'])} prep_fail={len(state['prep_fail'])} elapsed={el / 60:.0f}min eta={eta:.0f}min "
                    f"running={state['running']} failed={state['fail']}")
        open(f'{B}/STATUS', 'w').write(line + '\n')
        stop.wait(60)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--workers', type=int, default=4); ap.add_argument('--review', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(f'{B}/logs', exist_ok=True)
    vsec = {}
    for v in video_rows():
        vsec[v['conversation_id']] = vsec.get(v['conversation_id'], 0) + int(v['duration_seconds'])
    allc = sorted(vsec)
    rev = set(allc[i] for i in range(0, len(allc), max(1, len(allc) // max(a.review, 1))))  if a.review else set()
    v1 = lambda c: os.path.exists(f'{KEEP}/{c}/DONE') or os.path.exists(f'{KEEP}/_v1/{c}/DONE')
    todo = [c for c in sorted(allc, key=lambda c: (v1(c), -vsec[c])) if not os.path.exists(f'{KEEP}/{c}/DONE2')]
    rev = set(c for c in rev if not v1(c))                   # v1 convs already have review clips
    redo = [c for c in sorted(allc, key=lambda c: -vsec[c])
            if os.path.exists(f'{KEEP}/{c}/DONE2') and not os.path.exists(f'{CACHE}/{c}/DONE')]
    note({'start': time.strftime('%m-%d %H:%M'), 'restore_prep': len(redo), 'todo': len(todo), 'all': len(allc), 'workers': a.workers, 'review': sorted(rev & set(todo))})
    for i in range(a.workers):
        slots.put(DEVS[i % len(DEVS)] if DEVS else None)
    q = queue.Queue(); cp = threading.Thread(target=copier, args=(q,), daemon=True); cp.start()
    stop = threading.Event(); t0 = time.time()
    st = threading.Thread(target=status, args=(len(todo) + len(redo), sum(vsec[c] for c in todo + redo), t0, stop), daemon=True); st.start()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(restore_prep, c, vsec[c]) for c in redo] + [ex.submit(label, c, c in rev, vsec[c]) for c in todo]
        for f in as_completed(futs):
            c = f.result()
            if c is not None and c not in state['fail']: q.put(c)
    q.put(None); cp.join()
    subprocess.run(['bash', '-c', f'mkdir -p {KEEP}/_batch && cp -r {B}/. {KEEP}/_batch/'], timeout=1800)
    stop.set(); time.sleep(1)
    with lock:
        line = f"BATCH_DONE ok={state['ok']} fail={state['fail']} copied={state['copied']} copy_fail={state['copy_fail']} prep_fail={state['prep_fail']} minutes={(time.time() - t0) / 60:.0f}"
    open(f'{B}/STATUS', 'w').write(line + '\n'); note({'end': line}); print(line)


if __name__ == '__main__':
    main()
