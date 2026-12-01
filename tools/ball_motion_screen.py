"""Rank observed ball centers by departure from their adjacent observed neighbors.

Optionally build the image panels used for the secondary source-view check. Pass
a source root containing gz/, dg/ and long360/ with per-camera MP4s in each.
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np



def ranked_centers(folder, limit):
    with gzip.open(folder / 'motion.jsonl.gz', 'rt') as stream:
        obs = [r for r in map(json.loads, stream) if r['ball_provenance'] == 'observed']
    rows = []
    for left, center, right in zip(obs, obs[1:], obs[2:]):
        i, j, k = (r['frame'] for r in (left, center, right))
        if max(j - i, k - j) > 4:
            continue
        a, b, c = (np.asarray(r['ball_m']) for r in (left, center, right))
        interpolant = a + (c - a) * (j - i) / (k - i)
        rows.append({'frame': j, 'departure_m': float(np.linalg.norm(b - interpolant)),
                     'neighbors': [i, k], 'center_m': b.tolist()})
    return sorted(rows, key=lambda r: (-r['departure_m'], r['frame']))[:limit]


def panel(folder, videos, records, destination):
    import cv2
    from reproject_motion import project
    from PIL import Image, ImageDraw
    cameras = {c['camera_id']: c for c in json.loads((folder / 'source_cameras.json').read_text())['records']}
    grid = Image.new('RGB', (126 * len(records), 4 * 132), '#eeeff1')
    draw = ImageDraw.Draw(grid)
    for row, cid in enumerate((0, 10, 20, 30)):
        camera = cameras[cid]
        source = list(videos.rglob(f'{cid}.mp4'))
        if len(source) != 1:
            raise ValueError(f'Expected one video for camera {cid}: {source}')
        cap = cv2.VideoCapture(str(source[0]))
        try:
            for col, rec in enumerate(records):
                x, y = np.rint(project([rec['center_m']], camera)[0]).astype(int)
                if not (0 <= x < camera['width'] and 0 <= y < camera['height']):
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, rec['frame'])
                ok, img = cap.read()
                if not ok:
                    raise ValueError(f"Unable to decode {source[0]} frame {rec['frame']}")
                rad = 45 if camera['width'] < 3000 else 60
                padded = cv2.copyMakeBorder(img, rad, rad, rad, rad, cv2.BORDER_CONSTANT)
                crop = cv2.resize(padded[y:y+2*rad+1, x:x+2*rad+1], (124, 110))
                grid.paste(Image.fromarray(crop[:, :, ::-1]), (col * 126, row * 132))
                draw.text((col * 126 + 2, row * 132 + 111),
                          f"{rec['frame']} c{cid} {rec['departure_m']:.2f}", fill='#1f2021')
        finally:
            cap.release()
    grid.save(destination, quality=95)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--videos', type=Path)
    parser.add_argument('--limit', type=int, default=9)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit must be positive')
    args.output.mkdir(exist_ok=True, parents=True)
    report = {}
    for scene in ('gz', 'long360'):
        folder = args.data / scene
        rows = ranked_centers(folder, args.limit)
        report[scene] = rows
        if args.videos:
            panel(folder, args.videos / scene, sorted(rows, key=lambda r: r['frame']),
                  args.output / f'{scene}-turns.jpg')
    (args.output / 'motion_screen.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
