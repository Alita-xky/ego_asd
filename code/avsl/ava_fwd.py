"""Local HTTP relay for AVA's S3 mirror, with parallel read-ahead.

Why: ffmpeg's proxy request ('GET http://host:80/...') is rejected by the ModelArts notebook proxy (curl/requests work),
and one connection through that proxy gets only ~16-40 KB/s, while parallel connections add up. ffmpeg (proxy env unset)
reads http://127.0.0.1:<port>/trainval/<file>; each ranged GET is served as 206 by fetching consecutive CHUNK-byte
pieces from https://ava-dataset.s3.amazonaws.com with K parallel requests (through the env proxy), written in order.
A seek by ffmpeg = a new request; the abandoned stream stops at the next write (at most K chunks wasted).
怎么用: python ava_fwd.py 8899 [K]   then  env -u http_proxy -u HTTP_PROXY ffmpeg -i http://127.0.0.1:8899/trainval/x.mkv ...
"""
import http.server, re, socketserver, sys, threading
from concurrent.futures import ThreadPoolExecutor
import requests

S3 = 'https://ava-dataset.s3.amazonaws.com'; CHUNK = 512 * 1024
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SIZE, LOCK = {}, threading.Lock()


def size_of(path):
    with LOCK:
        if path in SIZE: return SIZE[path]
    for _ in range(5):
        try:
            r = requests.head(S3 + path, timeout=60)
            if r.status_code == 200:
                with LOCK: SIZE[path] = int(r.headers['Content-Length'])
                return SIZE[path]
            return None
        except Exception:
            continue
    return None


def fetch(path, a, b):
    for _ in range(8):
        try:
            r = requests.get(S3 + path, headers={'Range': f'bytes={a}-{b}'}, timeout=90)
            if r.status_code == 206 and len(r.content) == b - a + 1: return r.content
        except Exception:
            pass
    raise IOError(f'chunk {a}-{b} failed')


class H(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def _head(self, code, a, b, n):
        self.send_response(code)
        self.send_header('Accept-Ranges', 'bytes'); self.send_header('Content-Length', str(b - a + 1))
        if code == 206: self.send_header('Content-Range', f'bytes {a}-{b}/{n}')
        self.end_headers()

    def do_HEAD(self):
        n = size_of(self.path)
        if n is None: self.send_error(404); return
        self._head(200, 0, n - 1, n)

    def do_GET(self):
        n = size_of(self.path)
        if n is None: self.send_error(404); return
        m = re.match(r'bytes=(\d*)-(\d*)', self.headers.get('Range', '') or '')
        a = int(m.group(1)) if m and m.group(1) else 0; b = int(m.group(2)) if m and m.group(2) else n - 1
        b = min(b, n - 1)
        if a >= n: self.send_error(416); return
        self._head(206 if m else 200, a, b, n)
        starts = list(range(a, b + 1, CHUNK))
        with ThreadPoolExecutor(K) as ex:
            futs = {}
            try:
                for i, s in enumerate(starts):
                    for j in range(i, min(i + K, len(starts))):
                        if j not in futs: futs[j] = ex.submit(fetch, self.path, starts[j], min(starts[j] + CHUNK - 1, b))
                    self.wfile.write(futs.pop(i).result())
            except Exception:
                self.close_connection = True                 # client gone (seek) or chunk failed: stop this stream
                for f in futs.values(): f.cancel()

    def log_message(self, *a): pass


class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


if __name__ == '__main__':
    TS(('127.0.0.1', int(sys.argv[1])), H).serve_forever()
