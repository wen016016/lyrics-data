# -*- coding: utf-8 -*-
"""align_compare.py - 比較新舊對齊方法（不會修改 songs.json）

用法:
    .\\.venv-whisperx\\Scripts\\python.exe tools\\align_compare.py run "歌名" ["歌名2" ...]
    .\\.venv-whisperx\\Scripts\\python.exe tools\\align_compare.py run --device cpu "歌名"
    .\\.venv-whisperx\\Scripts\\python.exe tools\\align_compare.py show "歌名"

run  會下載音檔並跑模型，每一步都存進 tools/_compare_cache/，中斷後可以接著跑。
show 只用快取重新計算報表，幾秒就好。

注意: songs.json 裡的時間軸是「舊程式 + 人工調整」，不是標準答案。
      所以報表只拿它抓 1 秒以上的大落差，細節請用耳朵確認。
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import add_song_new as asn          # noqa: E402  (同時把 stdout 設成 UTF-8)
import aligner                      # noqa: E402
from align_bench import load_songs, prep_texts, safe_name  # noqa: E402

CACHE = os.path.join(HERE, '_compare_cache')
F = aligner.FRAME_SEC


def song_dir(song):
    d = os.path.join(CACHE, safe_name(song['title']))
    os.makedirs(d, exist_ok=True)
    return d


def step(path, label, fn):
    """有快取就讀，沒有就計算並存檔。先寫暫存檔再改名，避免中斷留下半個檔。"""
    if os.path.exists(path):
        if path.endswith('.npy'):
            return np.load(path)
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    t0 = time.time()
    print(f"  [{label}] ...", flush=True)
    val = fn()
    if path.endswith('.npy'):
        tmp = path[:-4] + '.tmp.npy'
        np.save(tmp, val)
    else:
        tmp = path + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(val, f, ensure_ascii=False)
    os.replace(tmp, path)
    print(f"  [{label}] {time.time() - t0:.0f}s", flush=True)
    return val


def prepare(song, device):
    """跑所有需要模型的步驟，回傳快取內容。"""
    device = aligner.resolve_device(device)
    d = song_dir(song)
    p = lambda n: os.path.join(d, n)
    plains, align_texts, join_prev = prep_texts(song)
    lang = aligner.detect_language(plains, None)

    wav = p('audio.wav')
    if not os.path.exists(wav):
        src = asn.download_audio(song['videoId'])
        shutil.copyfile(src, wav + '.tmp')
        os.replace(wav + '.tmp', wav)
        os.remove(src)
    audio = asn.load_wav(wav)

    def sep(hq):
        v, ok = aligner.separate_vocals(audio, device=device, verbose=False, hq=hq)
        if not ok:
            raise RuntimeError("人聲分離失敗")
        return v

    voc_old = step(p('voc_mono.npy'), '人聲分離(舊:單聲道)', lambda: sep(None))
    voc_new = step(p('voc_stereo.npy'), '人聲分離(新:立體聲)',
                   lambda: sep(asn.load_wav_hq(wav)))

    # --- 舊方法的聲學模型 ---
    tok, feat, model = None, None, None
    name = aligner.HF_ALIGN_MODELS[lang]

    def ctc_inputs():
        nonlocal tok, feat, model
        if model is None:
            tok, feat, model = aligner.load_ctc_model(name, device=device)
        vocab = tok.get_vocab()
        blank = tok.pad_token_id if tok.pad_token_id is not None else vocab.get('<pad>', 0)
        delim = vocab.get(getattr(tok, 'word_delimiter_token', '|'))
        tg, tl, _, _ = aligner.build_targets(align_texts, lang, vocab, blank, delim)
        return tg, tl, blank

    def ctc_meta():
        tg, tl, blank = ctc_inputs()
        used = sorted(set(tg) | {blank})
        col = {t: i for i, t in enumerate(used)}
        return {'used': used, 'cols': [col[t] for t in tg], 'line': tl,
                'blank': col[blank]}

    meta = step(p('ctc_meta.json'), 'CTC 字表', ctc_meta)

    def emis(v):
        ctc_inputs()
        return aligner.compute_emissions(v, model, feat, device=device,
                                         keep_tokens=meta['used'], verbose=False)

    em_old = step(p('em_mono.npy'), '聲學模型(舊)', lambda: emis(voc_old))
    em_new = step(p('em_stereo.npy'), '聲學模型(新人聲)', lambda: emis(voc_new))
    model = None
    aligner.free_gpu()

    # --- MMS 羅馬字模型（中文/韓文沒有羅馬字轉換，跳過）---
    mms = None
    if lang in ('ja',) or lang in aligner.SPACE_DELIMITED:
        import torchaudio
        vocab = torchaudio.pipelines.MMS_FA.get_dict(star=None)
        tg, tl = aligner.build_romaji_targets(align_texts, lang, vocab)

        def mms_em():
            m, _ = aligner.load_mms(device)
            return aligner.compute_emissions(voc_new, m, None, device=device,
                                             keep_tokens=list(range(len(vocab))),
                                             verbose=False)
        mms = {'em': step(p('em_mms.npy'), 'MMS 模型', mms_em),
               'cols': tg, 'line': tl, 'blank': 0}

    # --- 歌聲模型 Echora（只用在日文）---
    echora = None
    if lang == 'ja':
        path = p('em_echora.npy')
        if not os.path.exists(path):
            em = aligner.echora_emissions(voc_new, device, verbose=False)
            if em is not None:
                step(path, 'Echora 模型', lambda: em)
        if os.path.exists(path):
            tg, tl = aligner.build_romaji_targets(align_texts, lang, aligner.ECHORA_VOCAB)
            echora = {'em': np.load(path), 'cols': tg, 'line': tl}

    # --- Whisper：舊的先聽寫再比對、新的直接用歌詞對時 ---
    wm = None

    def whisper():
        nonlocal wm
        if wm is None:
            wm = aligner.load_whisper('large-v3', device=device)
        return wm

    def transcribe(v):
        ct, ll = aligner.whisper_anchor_times(v, align_texts, lang, device=device,
                                              verbose=False)
        return aligner.anchor_line_bounds(ct, ll, len(plains), verbose=False)

    known = lambda v: aligner.whisper_known_text_bounds(whisper(), v, align_texts, lang)
    an_old = step(p('anchor_mono.json'), 'Whisper 聽寫(舊)', lambda: transcribe(voc_old))
    al_new = step(p('known_stereo.json'), 'Whisper 已知歌詞(新人聲)', lambda: known(voc_new))

    return dict(plains=plains, align_texts=align_texts, join_prev=join_prev, lang=lang,
                audio_len=len(audio) / aligner.SAMPLE_RATE, voc_old=voc_old,
                voc_new=voc_new, meta=meta, em_old=em_old, em_new=em_new, mms=mms, echora=echora,
                an_old=an_old, al_new=al_new)


def methods(c):
    """回傳 {方法名: [(start, end), ...]}。"""
    n = len(c['plains'])
    cc = [len(''.join(p.split())) for p in c['plains']]

    def fin(em, voc, cols, line, blank, bounds, prefer=None):
        exp = (aligner.expected_frames_from_anchors(bounds, line, n, em.shape[0])
               if bounds is not None else None)
        r = aligner.finalize(em, voc, cols, line, n, blank, c['audio_len'],
                             anchor_bounds=bounds, expected_frames=exp,
                             char_counts=cc, join_prev=c['join_prev'],
                             verbose=False, prefer=prefer)
        return r

    m = c['meta']
    out = {
        '舊方法': fin(c['em_old'], c['voc_old'], m['cols'], m['line'], m['blank'],
                    c['an_old']),
        '已知歌詞': fin(c['em_new'], c['voc_new'], m['cols'], m['line'], m['blank'],
                     c['al_new'], 'anchor'),
    }
    if c['mms']:
        k = c['mms']
        for label, b in (('MMS+聽寫', c['an_old']), ('MMS+已知歌詞', c['al_new'])):
            out[label] = fin(k['em'], c['voc_new'], k['cols'], k['line'],
                             k['blank'], b, 'ctc')
        # 正式流程用的就是「投票+開口」；取中間值的留著比較
        out['三方投票'] = aligner.vote_results(
            [out['舊方法'], out['已知歌詞'], out['MMS+已知歌詞']])
        out['MMS 不靠骨架'] = fin(k['em'], c['voc_new'], k['cols'], k['line'], k['blank'],
                              None, 'ctc')

        others = []
        if c['echora']:
            e = c['echora']
            r = fin(e['em'], c['voc_new'], e['cols'], e['line'], aligner.ECHORA_BLANK, None, 'ctc')
            out['Echora'] = [{**x, 'time': max(0.0, x['time'] - aligner.ECHORA_LATE)} for x in r]
            others = [[x['time'] - aligner.ECHORA_LATE for x in r]]

        def realign(b):
            out['第二輪重對'] = fin(c['em_new'], c['voc_new'], m['cols'], m['line'],
                                m['blank'], b, 'ctc')
            return out['第二輪重對']
        out['投票+開口'] = aligner.vote_two_rounds(
            [out['舊方法'], out['已知歌詞'], out['MMS+已知歌詞']], realign, out['MMS 不靠骨架'],
            aligner.frame_rms(c['voc_new'], c['em_new'].shape[0]),
            [(k['em'], k['cols'], k['line'], k['blank']),
             (c['em_new'], m['cols'], m['line'], m['blank'])], others)
    labels = [asn.is_label(p) for p in c['plains']]     # ~~前奏~~ 這種標示不對人聲
    if any(labels):
        out = {k: asn.place_labels([x for x, lab in zip(r, labels) if not lab], labels, c['audio_len'])
               for k, r in out.items()}
    return {k: [(x['time'], x['end']) for x in r] for k, r in out.items()}


def onset_distance(starts, vocals, total):
    """每句開頭離最近的「人聲由靜變響」有多遠（秒）。連唱的句子本來就沒有起音，僅供參考。"""
    rms = aligner.frame_rms(vocals, total)
    thr = np.percentile(rms, 90) * 0.15
    on = [f for f in range(6, total)
          if rms[f] >= thr and (rms[f - 6:f] < thr).all()]
    if not on:
        return None
    on = np.array(on) * F
    return np.array([np.abs(on - s).min() for s in starts])


def report(song, c):
    res = methods(c)
    cur = [(l.get('time'), l.get('end')) for l in song['lines']]
    total = c['em_new'].shape[0]
    print(f"\n=== {song['title']} ({len(cur)} 行, {c['audio_len']:.0f}s) ===")
    print("  和網站現有時間軸比（現有的不是標準答案，只看大落差）")
    print(f"  {'中位差':>7} {'>0.5s':>6} {'>1s':>5} {'>3s':>5} {'起音差':>7}  方法")
    for name, r in res.items():
        d = np.array([abs(a[0] - b[0]) for a, b in zip(r, cur)])
        o = onset_distance([a[0] for a in r], c['voc_new'], total)
        os_ = f"{np.median(o):7.2f}" if o is not None else '      -'
        print(f"  {np.median(d):7.2f} {(d > .5).sum():6d} {(d > 1).sum():5d} "
              f"{(d > 3).sum():5d} {os_}  {name}")
    o = onset_distance([a[0] for a in cur], c['voc_new'], total)
    if o is not None:
        print(f"  {'-':>7} {'-':>6} {'-':>5} {'-':>5} {np.median(o):7.2f}  (網站現有)")

    names = list(res)
    print("\n  任兩種方法或現有時間軸差 0.8 秒以上的句子：")
    print("  行   現有 | " + ' | '.join(names))
    for i in range(len(cur)):
        v = [cur[i][0]] + [res[k][i][0] for k in names]
        if max(v) - min(v) > 0.8:
            print(f"  L{i + 1:02d} {v[0]:6.2f} | "
                  + ' | '.join(f"{x:6.2f}" for x in v[1:])
                  + f"  {c['plains'][i][:18]}")

    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'show'])
    ap.add_argument('titles', nargs='+')
    ap.add_argument('--device', default='auto', help='auto / cuda / cpu')
    a = ap.parse_args()
    _, songs = load_songs()
    by = {s['title']: s for s in songs}
    for t in a.titles:
        if t not in by:
            print(f"找不到歌曲: {t}")
            continue
        if a.cmd == 'show' and not os.path.isdir(os.path.join(CACHE, safe_name(t))):
            print(f"還沒跑過: {t}")
            continue
        print(f"\n--- {t} ---", flush=True)
        report(by[t], prepare(by[t], a.device))


if __name__ == '__main__':
    main()
