# -*- coding: utf-8 -*-
"""listen_pick.py - 用耳朵選出每句最準的開始時間，確認後可以套用到歌詞站

    .\\.venv-whisperx\\Scripts\\python.exe tools\\listen_pick.py            開啟聽選頁 http://localhost:8790
    .\\.venv-whisperx\\Scripts\\python.exe tools\\listen_pick.py report     看各方法和你選的差多少
    .\\.venv-whisperx\\Scripts\\python.exe tools\\listen_pick.py --rebuild  重新整理要聽的句子

只列出 align_compare.py 跑過的歌，而且只挑幾種方法差很多的句子。
畫面上不會說哪個時間是哪種方法，免得影響判斷。選的結果存在 tools/listen_picks.json。
按「套用到歌詞站」並確認後才會改 songs.json，改之前會先備份到 tools/_song_backups/。
"""
import argparse
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, '_compare_cache')
TASKS = os.path.join(CACHE, 'listen_tasks.json')
PICKS = os.path.join(HERE, 'listen_picks.json')
SONGS = os.path.join(HERE, '..', 'songs.json')
BACKUPS = os.path.join(HERE, '_song_backups')
PORT = 8790
LOCK = threading.Lock()

VOTERS = ('舊方法', '已知歌詞', 'MMS+已知歌詞', '第二輪重對', 'MMS 不靠骨架')
SHOWN = VOTERS + ('三方投票', '投票+開口', 'Echora')
VS_SITE = 0.3       # 程式的結果和網站現有時間差超過這麼多秒也要聽
NEED = ('audio.wav', 'voc_stereo.npy', 'em_mms.npy', 'known_stereo.json', 'anchor_mono.json')
SAME = 0.15         # 差不到這麼多秒的候選當成同一個，耳朵分不出來


def load_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_json(path, value):
    with open(path + '.tmp', 'w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=1)
    os.replace(path + '.tmp', path)


def merge(times):
    """{方法: 秒} -> [{'t': 秒, 'who': [方法...]}]，太接近的併成一個。"""
    groups = []
    for who, t in sorted(times.items(), key=lambda x: x[1]):
        if groups and t - groups[-1][0][1] <= SAME:
            groups[-1].append((who, t))
        else:
            groups.append([(who, t)])
    return [{'t': round(float(np.median([t for _, t in g])), 2), 'who': [w for w, _ in g]}
            for g in groups]


def build_tasks():
    import align_compare as ac
    import aligner
    _, songs = ac.load_songs()
    picks = load_json(PICKS, {})        # 選過的一定要留著，不然報表會少掉它們
    out = []
    for song in songs:
        d = os.path.join(CACHE, ac.safe_name(song['title']))
        if not all(os.path.exists(os.path.join(d, n)) for n in NEED):
            continue
        print(f"  整理 {song['title']} ...", flush=True)
        c = ac.prepare(song, 'cpu')
        res = ac.methods(c)
        if '三方投票' not in res:
            continue
        for i, line in enumerate(song['lines']):
            times = {k: res[k][i][0] for k in SHOWN if k in res}
            voters = [times[k] for k in VOTERS]
            key = f"{song['videoId']}-{i + 1}"
            if key not in picks and ac.asn.is_label(c['plains'][i]):
                continue
            if (key not in picks and not aligner.unsure(times['投票+開口'], voters)
                    and abs(times['投票+開口'] - line['time']) <= VS_SITE):
                continue
            times['網站現有'] = line['time']
            cands = merge(times)
            # 固定亂數：順序看不出規律，但重開頁面後不會變
            np.random.default_rng([len(out), i]).shuffle(cands)
            near = lambda j: c['plains'][j] if 0 <= j < len(c['plains']) else ''
            out.append({'id': key, 'song': song['title'],
                        'dir': os.path.basename(d), 'line': i + 1, 'text': near(i),
                        'before': near(i - 1), 'after': near(i + 1), 'times': times, 'cands': cands,
                        'lo': round(max(0.0, min(times.values()) - 4), 2),
                        'hi': round(max(times.values()) + 7, 2)})
    out.sort(key=lambda t: t['id'] not in picks)    # 選過的排前面，打開就從沒聽過的開始
    save_json(TASKS, out)
    return out


def clip(task, vocals):
    """切出一小段 16-bit WAV。"""
    d = os.path.join(CACHE, task['dir'])
    if vocals:
        sr, a = 16000, np.load(os.path.join(d, 'voc_stereo.npy'), mmap_mode='r')
        part = np.array(a[int(task['lo'] * sr):int(task['hi'] * sr)])
        pcm = (np.clip(part / max(1e-6, np.abs(part).max()) * 0.9, -1, 1) * 32767).astype('<i2').tobytes()
        ch = 1
    else:
        with wave.open(os.path.join(d, 'audio.wav'), 'rb') as w:
            sr, ch = w.getframerate(), w.getnchannels()
            w.setpos(min(w.getnframes(), int(task['lo'] * sr)))
            pcm = w.readframes(int((task['hi'] - task['lo']) * sr))
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as w:
        w.setnchannels(ch)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def report(tasks, picks):
    rows = [(t, picks[t['id']]['t']) for t in tasks
            if t['id'] in picks and picks[t['id']].get('t') is not None]
    out = []
    for m in SHOWN + ('網站現有',):
        d = np.array([abs(t['times'][m] - p) for t, p in rows if m in t['times']])
        if len(d):
            out.append({'name': m, 'median': round(float(np.median(d)), 2),
                        'half': int((d > .5).sum()), 'one': int((d > 1).sum())})
    return {'n': len(rows), 'rows': out}


def plain(line):
    """比對用歌詞：和 align_compare 一樣取自畫面上的 text，去掉振假名、讀音標註和空白。"""
    text = re.sub(r'<rt>.*?</rt>|</?ruby>', '', line['text'])
    return re.sub(r'\{[^}]*\}|\s', '', text)


def plan_changes(songs, tasks, picks):
    """選好的時間 -> (要改的, 不能改的)。songs 會直接套上修改，但不寫檔。"""
    by = {s['videoId']: s for s in songs}
    changes, blocked = [], []
    for t in tasks:
        new = picks.get(t['id'], {}).get('t')
        if new is None:
            continue
        song, i = by.get(t['id'].rsplit('-', 1)[0]), t['line'] - 1
        row = {'id': t['id'], 'song': t['song'], 'line': t['line'], 'text': t['text'], 'to': new}
        if not song or i >= len(song['lines']) or plain(song['lines'][i]) != plain(t):
            blocked.append({**row, 'why': '歌詞已經改過，對不到這一句'})
        elif abs(song['lines'][i]['time'] - new) >= 0.005:
            changes.append({**row, 'from': song['lines'][i]['time'], '_l': song['lines'], '_i': i})
    # 全部套上後再檢查順序；有衝突的退回，再檢查一次
    while True:
        for c in changes:
            c['_l'][c['_i']]['time'] = c['to']
        bad = [c for c in changes if
               (c['_i'] > 0 and c['_l'][c['_i'] - 1]['time'] >= c['to']) or
               (c['_i'] + 1 < len(c['_l']) and c['_l'][c['_i'] + 1]['time'] <= c['to'])]
        if not bad:
            break
        for c in bad:
            c['_l'][c['_i']]['time'] = c['from']
            blocked.append({k: v for k, v in c.items() if k[0] != '_'} | {'why': '會和前後句的順序顛倒'})
        changes = [c for c in changes if c not in bad]
    for c in changes:
        lines, i = c['_l'], c['_i']
        line, prev = lines[i], lines[i - 1] if i else None
        # 前一句原本就和這句重疊的話是刻意的，不要動它
        if prev and prev['end'] <= c['from'] + 0.005 and prev['end'] > c['to']:
            prev['end'] = round(max(prev['time'] + 0.05, c['to'] - 0.02), 2)
        if line['end'] < c['to'] + 0.3:     # 開始移到結尾附近或之後，保留原本的長度
            end = c['to'] + max(0.3, line['end'] - c['from'])
            if i + 1 < len(lines):
                end = min(end, max(c['to'] + 0.05, lines[i + 1]['time'] - 0.02))
            line['end'] = round(end, 2)
    return [{k: v for k, v in c.items() if k[0] != '_'} for c in changes], blocked


def apply_changes(tasks, seen):
    """seen 是使用者在畫面上確認過的內容；和現在算出來的不同就不寫。"""
    with LOCK:
        songs = load_json(SONGS, [])
        changes, _ = plan_changes(songs, tasks, load_json(PICKS, {}))
        key = lambda rows: [[c['id'], c['from'], c['to']] for c in rows]
        if not changes or key(changes) != seen:
            return None
        os.makedirs(BACKUPS, exist_ok=True)
        name = f"songs-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 1000000:06d}.json"
        shutil.copyfile(SONGS, os.path.join(BACKUPS, name))
        with open(SONGS + '.tmp', 'w', encoding='utf-8') as f:   # 格式和 add_song_new.py 一樣
            json.dump(songs, f, ensure_ascii=False, indent=2)
        os.replace(SONGS + '.tmp', SONGS)
        return {'n': len(changes), 'backup': name}


class Handler(BaseHTTPRequestHandler):
    tasks = []

    def send(self, body, kind='application/json; charset=utf-8', code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get('Host') in (f'localhost:{PORT}', f'127.0.0.1:{PORT}')

    def do_GET(self):
        url = urlparse(self.path)
        if not self.local():
            return self.send({}, code=403)
        if url.path == '/':
            with open(os.path.join(HERE, 'listen_pick.html'), 'rb') as f:
                return self.send(f.read(), 'text/html; charset=utf-8')
        if url.path == '/tasks':
            hide = lambda t: {k: v for k, v in t.items() if k not in ('times', 'dir', 'cands')}
            return self.send({'picks': load_json(PICKS, {}), 'tasks': [
                {**hide(t), 'cands': [c['t'] for c in t['cands']]} for t in self.tasks]})
        if url.path == '/report':
            return self.send(report(self.tasks, load_json(PICKS, {})))
        if url.path == '/changes':
            changes, blocked = plan_changes(load_json(SONGS, []), self.tasks, load_json(PICKS, {}))
            return self.send({'changes': changes, 'blocked': blocked})
        if url.path == '/clip':
            q = parse_qs(url.query)
            t = next((t for t in self.tasks if t['id'] == q.get('id', [''])[0]), None)
            if t:
                return self.send(clip(t, 'vocals' in q), 'audio/wav')
        self.send({}, code=404)

    def do_POST(self):
        origin = self.headers.get('Origin')
        if not self.local() or origin not in (f'http://localhost:{PORT}', f'http://127.0.0.1:{PORT}'):
            return self.send({}, code=403)
        try:
            b = json.loads(self.rfile.read(min(200000, int(self.headers.get('Content-Length', 0)))))
            if self.path == '/apply':
                done = apply_changes(self.tasks, b['seen'])
                return self.send(done or {'error': '資料剛剛變了'}, code=200 if done else 409)
            t = next(t for t in self.tasks if t['id'] == b['id'])
            value = None if b['t'] is None else round(float(b['t']), 2)
            if value is not None and not t['lo'] <= value <= t['hi']:
                raise ValueError
        except (ValueError, KeyError, TypeError, StopIteration):
            return self.send({'error': '資料不對'}, code=400)
        with LOCK:
            picks = load_json(PICKS, {})
            picks[t['id']] = {'song': t['song'], 'line': t['line'], 'text': t['text'], 't': value}
            save_json(PICKS, picks)
        self.send({'ok': True})

    def log_message(self, *_):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', nargs='?', choices=['serve', 'report'], default='serve')
    ap.add_argument('--rebuild', action='store_true')
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    tasks = None if a.rebuild else load_json(TASKS, None)
    if tasks is None:
        tasks = build_tasks()
    if a.cmd == 'report':
        r = report(tasks, load_json(PICKS, {}))
        print(f"你選過 {r['n']} 句。和你選的時間比：")
        for x in r['rows']:
            print(f"  中位差 {x['median']:.2f}s  >0.5s {x['half']:2d}  >1s {x['one']:2d}  {x['name']}")
        return
    Handler.tasks = tasks
    print(f"共 {len(tasks)} 句，請開 http://localhost:{PORT}  （Ctrl+C 結束）", flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()


if __name__ == '__main__':
    main()
