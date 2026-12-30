# -*- coding: utf-8 -*-
"""batch_check.py - 一次檢查很多首歌的時間軸（不會修改 songs.json）

    .\\.venv-whisperx\\Scripts\\python.exe tools\\batch_check.py               檢查 songs.json 裡全部的歌
    .\\.venv-whisperx\\Scripts\\python.exe tools\\batch_check.py "歌名" ...     只檢查這幾首
    .\\.venv-whisperx\\Scripts\\python.exe tools\\batch_check.py --list         看哪些跑過了，不分析

建議在有 NVIDIA 顯卡的電腦上跑，會自動用 GPU。可以放著不管：
跑過的會跳過，中途關掉再執行會接著跑，某一首失敗不會影響其他首。
最後會整理出需要聽的句子，用 listen_pick.py 打開來聽。
"""
import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import align_compare as ac      # noqa: E402  (同時把 stdout 設成 UTF-8)
import aligner                  # noqa: E402
import listen_pick              # noqa: E402


def done(song):
    d = os.path.join(ac.CACHE, ac.safe_name(song['title']))
    return all(os.path.exists(os.path.join(d, n)) for n in listen_pick.NEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('titles', nargs='*')
    ap.add_argument('--device', default='auto', help='auto / cuda / cpu')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    _, songs = ac.load_songs()
    unknown = [t for t in a.titles if t not in {s['title'] for s in songs}]
    if unknown:
        sys.exit(f"找不到這些歌: {'、'.join(unknown)}")
    songs = [s for s in songs if not a.titles or s['title'] in a.titles]
    todo = [s for s in songs if not done(s)]
    print(f"共 {len(songs)} 首，跑過 {len(songs) - len(todo)} 首，還有 {len(todo)} 首")
    if a.list:
        for s in songs:
            print(f"  {'完成' if done(s) else '還沒'}  {s['title']}")
        return
    device = aligner.resolve_device(a.device)
    failed = []
    for i, s in enumerate(todo, 1):
        t0 = time.time()
        print(f"\n[{i}/{len(todo)}] {s['title']}  {time.strftime('%H:%M')}", flush=True)
        try:
            ac.prepare(s, device)
            print(f"  完成，{(time.time() - t0) / 60:.1f} 分鐘", flush=True)
        except KeyboardInterrupt:
            print("\n已停止，下次執行會接著跑。")
            return
        except (Exception, SystemExit) as e:     # 下載失敗時 add_song_new 會 sys.exit
            failed.append(s['title'])
            print(f"  失敗，先跳過: {e}", flush=True)
            if not isinstance(e, SystemExit):
                traceback.print_exc()
        aligner.free_gpu()

    print("\n整理需要聽的句子...", flush=True)
    tasks = listen_pick.build_tasks()
    picks = listen_pick.load_json(listen_pick.PICKS, {})
    left = [t for t in tasks if t['id'] not in picks]
    count = {}
    for t in left:
        count[t['song']] = count.get(t['song'], 0) + 1
    print(f"\n要聽 {len(left)} 句：")
    for name, n in sorted(count.items(), key=lambda x: -x[1]):
        print(f"  {n:3d} 句  {name}")
    if failed:
        print(f"\n失敗 {len(failed)} 首（多半是 YouTube 暫時擋下載，晚點再執行一次）: {'、'.join(failed)}")
    print("\n開始聽: .\\.venv-whisperx\\Scripts\\python.exe tools\\listen_pick.py")


if __name__ == '__main__':
    main()
