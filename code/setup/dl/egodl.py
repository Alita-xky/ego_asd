#!/usr/bin/env python3
"""Resumable EgoCom downloader: chunked range requests via GitHub-release proxies,
size checks, spot-check vs direct GitHub, streaming extraction. Re-run to resume."""
import os, sys, time, random, subprocess, threading, queue, fcntl

D = os.environ.get('EGO_D', '/scratch/egocom'); P = D + '/parts'; ST = D + '/STATUS'
GH = 'https://github.com/facebookresearch/EgoCom-Dataset/releases/download/v1.0/'
ROUTES = ['https://cdn.gh-proxy.com/' + GH, 'https://edgeone.gh-proxy.com/' + GH,
          'https://ghfast.top/' + GH, GH]
SEQ = [1, 1, 1, 0, 2, 1, 0, 2, 3]          # route per attempt (cycled); edgeone first: cdn.gh-proxy serves ranges at ~0.2 MB/s on the NPU box
CH = 64 << 20
NW = int(os.environ.get('NW', '6'))
DSETS = ['egocom_audio_only', 'egocom720p']
REPO_SHA = '67f439fcb306acdcfcb8597e2acdf1c3afb8f684'
REPO_FILES = {'egocom_dataset/video_info.csv': 771328,
              'egocom_dataset/ground_truth_transcriptions.csv': 10244595,
              'egocom_dataset/speaker_labels/raw_audio_speaker_labels.json': 301460,
              'egocom_dataset/speaker_labels/rev_ground_truth_speaker_labels.json': 326503}

lk = threading.Lock()
def log(*a):
    with lk:
        print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)

MAN = [(l.split()[0], int(l.split()[1])) for l in open(D + '/manifest.txt') if l.strip()]
SIZE = dict(MAN)
fails = []          # fatal problems
unverified = []     # spot checks that could not reach GitHub
state = {'extract': {}, 'repo': 'pending', 'spot_ok': 0}

def part_done(n):
    f = os.path.join(P, n)
    return os.path.exists(f) and os.path.getsize(f) == SIZE[n]

def chunks(n):
    s = SIZE[n]
    return [(i, i * CH, min(s, (i + 1) * CH) - 1) for i in range((s + CH - 1) // CH)]

def fetch(url, a, b, out, slow):
    L = b - a + 1
    cmd = ['curl', '-sS', '-L', '--connect-timeout', '20', '--speed-limit', str(slow),
           '--speed-time', '60', '-m', '1200', '-r', '%d-%d' % (a, b),
           '--max-filesize', str(L), '-w', '%{http_code}', '-o', out, url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1300)
        code, rc, err = r.stdout.strip(), r.returncode, r.stderr.strip()[:120]
    except subprocess.TimeoutExpired:
        code, rc, err = '', -9, 'timeout'
    ok = rc == 0 and code == '206' and os.path.exists(out) and os.path.getsize(out) == L
    return ok, '%s rc=%s %s' % (code, rc, err)

# ---------------- download ----------------
pending = {}; plock = threading.Lock(); done_q = queue.Queue()

def assemble(n):
    cd = os.path.join(P, n + '.d'); tmp = os.path.join(P, n + '.tmp')
    with open(tmp, 'wb') as o:
        for i, _, _ in chunks(n):
            with open(os.path.join(cd, '%04d' % i), 'rb') as f:
                while True:
                    buf = f.read(8 << 20)
                    if not buf: break
                    o.write(buf)
    if os.path.getsize(tmp) != SIZE[n]:
        fails.append('assemble size ' + n); log('FAIL assemble size', n); return
    os.rename(tmp, os.path.join(P, n))
    for i, _, _ in chunks(n): os.remove(os.path.join(cd, '%04d' % i))
    os.rmdir(cd)
    log('PART_OK', n, SIZE[n]); done_q.put(n)

def worker(q):
    while True:
        try: n, i, a, b = q.get_nowait()
        except queue.Empty: return
        cd = os.path.join(P, n + '.d'); out = os.path.join(cd, '%04d' % i)
        ok = os.path.exists(out) and os.path.getsize(out) == b - a + 1
        att = 0
        while not ok and att < 40:
            r = SEQ[att % len(SEQ)]; att += 1
            ok, info = fetch(ROUTES[r] + n, a, b, out + '.tmp', 5000 if r == 3 else 100000)
            if ok: os.rename(out + '.tmp', out)
            else:
                log('retry', n, i, 'route', r, info); time.sleep(min(60, 3 * att))
        if not ok:
            fails.append('chunk %s/%d' % (n, i)); log('FAIL chunk', n, i); continue
        with plock:
            pending[n] -= 1; last = pending[n] == 0
        if last: assemble(n)

# ---------------- spot check vs direct GitHub ----------------
def spot():
    while True:
        n = done_q.get()
        if n is None: return
        okf = os.path.join(P, n + '.ok')
        if os.path.exists(okf): continue
        res = 'ok'
        for k in range(2):
            off = random.randrange(0, SIZE[n] - 16384)
            tmp = D + '/logs/spot.tmp'
            got = False
            for t in range(6):
                ok, info = fetch(GH + n, off, off + 16383, tmp, 1000)
                if ok: got = True; break
                time.sleep(10)
            if not got: res = 'unverified'; continue
            with open(os.path.join(P, n), 'rb') as f:
                f.seek(off); local = f.read(16384)
            if local != open(tmp, 'rb').read():
                res = 'MISMATCH'; break
        if res == 'ok':
            open(okf, 'w').write('ok\n'); state['spot_ok'] += 1; log('SPOT_OK', n)
        elif res == 'unverified':
            unverified.append(n); log('SPOT_UNVERIFIED (github unreachable)', n)
        else:
            fails.append('spot mismatch ' + n); log('FAIL SPOT_MISMATCH', n, '-> deleting part')
            os.remove(os.path.join(P, n))

# ---------------- extraction ----------------
def extract(ds):
    dst = os.path.join(D, ds); mark = os.path.join(dst, '.EXTRACT_OK')
    if os.path.exists(mark):
        state['extract'][ds] = 'ok(prev)'; return
    names = [n for n, _ in MAN if n.startswith(ds + '.')]
    while not all(part_done(n) for n in names):
        if fails: state['extract'][ds] = 'skipped'; return
        time.sleep(20)
    os.makedirs(dst, exist_ok=True)
    state['extract'][ds] = 'running'; log('EXTRACT_START', ds)
    files = ' '.join(os.path.join(P, n) for n in names)
    cmd = 'set -o pipefail; cat %s | gzip -dc | tar -xf - -C %s' % (files, dst)
    r = subprocess.run(['nice', '-n', '10', 'bash', '-c', cmd], capture_output=True, text=True)
    if r.returncode == 0:
        cnt = sum(len(f) for _, _, f in os.walk(dst))
        sz = subprocess.run(['du', '-sb', dst], capture_output=True, text=True).stdout.split()[0]
        open(mark, 'w').write('files=%d bytes=%s %s\n' % (cnt, sz, time.ctime()))
        state['extract'][ds] = 'ok files=%d' % cnt; log('EXTRACT_OK', ds, 'files', cnt, 'bytes', sz)
    else:
        state['extract'][ds] = 'FAIL'; fails.append('extract ' + ds)
        log('FAIL EXTRACT', ds, r.returncode, r.stderr[-400:])

# ---------------- repo ----------------
def repo():
    dst = D + '/repo'
    for t in range(6):
        if not os.path.isdir(dst + '/.git'):
            url = 'https://github.com/facebookresearch/EgoCom-Dataset.git'
            if t >= 3: url = 'https://ghfast.top/' + url
            subprocess.run(['rm', '-rf', dst])
            r = subprocess.run(['git', 'clone', '-q', url, dst], capture_output=True, text=True, timeout=3600)
            if r.returncode: log('repo clone retry', t, r.stderr[-200:]); time.sleep(30); continue
        head = subprocess.run(['git', '-C', dst, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        bad = [f for f, s in REPO_FILES.items()
               if not os.path.exists(os.path.join(dst, f)) or os.path.getsize(os.path.join(dst, f)) != s]
        fsck = subprocess.run(['git', '-C', dst, 'fsck', '--no-dangling'], capture_output=True, text=True).returncode
        if head == REPO_SHA and not bad and fsck == 0:
            state['repo'] = 'ok'; log('REPO_OK', head); return
        log('repo check failed head=%s bad=%s fsck=%s' % (head, bad, fsck)); subprocess.run(['rm', '-rf', dst])
    state['repo'] = 'FAIL'; fails.append('repo')

# ---------------- status ----------------
def got_bytes():
    t = 0
    for n, s in MAN:
        f = os.path.join(P, n)
        if os.path.exists(f) and os.path.getsize(f) == s: t += s; continue
        cd = os.path.join(P, n + '.d')
        if os.path.isdir(cd):
            for x in os.listdir(cd):
                try: t += os.path.getsize(os.path.join(cd, x))
                except OSError: pass
    return t

def status_loop(stop):
    tot = sum(s for _, s in MAN); hist = []
    while not stop.is_set():
        g = got_bytes(); now = time.time(); hist.append((now, g)); hist[:] = [h for h in hist if now - h[0] <= 300]
        rate = (g - hist[0][1]) / max(1, now - hist[0][0])
        eta = (tot - g) / rate / 60 if rate > 0 else -1
        nd = sum(part_done(n) for n, _ in MAN)
        line = ('%s got=%.2f/%.2fGB parts=%d/%d rate5min=%.1fMB/s eta=%.0fmin spot_ok=%d extract=%s repo=%s fails=%d\n'
                % (time.strftime('%m-%d %H:%M:%S'), g / 1e9, tot / 1e9, nd, len(MAN), rate / 1e6, eta,
                   state['spot_ok'], state['extract'], state['repo'], len(fails)))
        open(ST + '.tmp', 'w').write(line); os.replace(ST + '.tmp', ST)
        stop.wait(30)

def main():
    os.makedirs(P, exist_ok=True); os.makedirs(D + '/logs', exist_ok=True)
    lockf = open(D + '/dl.lock', 'w')
    try: fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError: print('ALREADY RUNNING'); sys.exit(1)
    log('START workers=%d parts=%d' % (NW, len(MAN)))
    q = queue.Queue()
    for n, s in MAN:
        if part_done(n):
            if not os.path.exists(os.path.join(P, n + '.ok')): done_q.put(n)
            continue
        os.makedirs(os.path.join(P, n + '.d'), exist_ok=True)
        cs = chunks(n); pending[n] = len(cs)
        for c in cs: q.put((n,) + c)
    stop = threading.Event()
    th = [threading.Thread(target=status_loop, args=(stop,), daemon=True),
          threading.Thread(target=repo), threading.Thread(target=spot)]
    th += [threading.Thread(target=extract, args=(ds,)) for ds in DSETS]
    ws = [threading.Thread(target=worker, args=(q,)) for _ in range(NW)]
    for t in th + ws: t.start()
    for t in ws: t.join()
    log('DOWNLOAD_PHASE_END fails=%d' % len(fails))
    done_q.put(None)
    for t in th[1:]: t.join()
    time.sleep(1); stop.set(); time.sleep(1)
    sp = sum(os.path.exists(os.path.join(P, n + '.ok')) for n, _ in MAN)
    msg = 'parts=%d/%d spot_ok=%d unverified=%s extract=%s repo=%s fails=%s' % (
        sum(part_done(n) for n, _ in MAN), len(MAN), sp, unverified, state['extract'], state['repo'], fails)
    final = ('DONE ' if not fails else 'FAIL ') + msg
    log(final)
    with open(ST, 'a') as f: f.write(time.strftime('%m-%d %H:%M:%S ') + final + '\n')

if __name__ == '__main__':
    main()
