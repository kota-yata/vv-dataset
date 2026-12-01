"""Select close encounters and track reappearances and generate source-image panels."""
import argparse
import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from reproject_motion import project

TORSO = [5, 6, 11, 12]
CAMERAS = (0, 10, 20, 30)


def data(folder):
    with gzip.open(folder / 'motion.jsonl.gz', 'rt') as stream:
        frames = [{p['id']: p for p in r['players']} for r in map(json.loads, stream)]
    cameras = {c['camera_id']: c for c in json.loads((folder/'source_cameras.json').read_text())['records']}
    return frames, cameras


def centers(players):
    return {tid: np.mean(p['landmarks_m'][11:13], axis=0)[:2] for tid, p in players.items()
            if all(x is not None for x in p['landmarks_m'][11:13])}


def select(frames, colors):
    candidates = []
    histories = defaultdict(list)
    for i, players in enumerate(frames):
        hips = centers(players)
        for tid in hips:
            histories[tid].append(i)
        if 8 <= i < len(frames) - 8:
            for a, b in sorted(combinations(sorted(hips), 2)):
                if all(t in frames[k] for k in (i-8, i+8) for t in (a,b)):
                    candidates.append((float(np.linalg.norm(hips[a]-hips[b])), i, a, b))
    events = []
    for d, fi, a, b in sorted(candidates):
        if any(set(e['tracks']) == {a,b} or abs(e['frames'][1]-fi) < 25 for e in events):
            continue
        events.append(dict(kind='encounter', tracks=[a,b], frames=[fi-8,fi,fi+8], separation_m=d))
        if len(events)==2:
            break
    for d, fi, a, b in sorted(candidates):
        if colors[str(a)] == colors[str(b)]:
            events.append(dict(kind='same-jersey encounter', tracks=[a,b], frames=[fi-8,fi,fi+8], separation_m=d))
            break
    gaps = [(b-a-1,tid,a,b) for tid,idx in histories.items() for a,b in zip(idx,idx[1:]) if b>a+1]
    if gaps:
        gap,tid,a,b=max(gaps)
        events.append(dict(kind='reappearance', tracks=[tid], frames=[a,b], missing_pelvis_frames=gap))
    return events


def coordinates(p, camera):
    points = project(p['landmarks_m'], camera)
    torso = points[TORSO]
    if np.isfinite(torso).all():
        shoulder = np.mean(torso[:2], axis=0)
        hip = np.mean(torso[2:], axis=0)
    else:
        hips = p['landmarks_m'][11:13]
        if any(x is None for x in hips):
            return None
        pelvis = np.mean(hips, axis=0)
        hip, shoulder = project([pelvis, pelvis + [0, 0, .45]], camera)
        if not np.isfinite([hip, shoulder]).all():
            return None
    mid = .5*(shoulder+hip)
    if (mid<0).any() or (mid >= [camera['width'],camera['height']]).any():
        return None
    return mid, max(5., np.linalg.norm(shoulder-hip))


def rank_views(event, frames, cameras):
    scored=[]
    candidate_views = sorted(cameras) if event['kind']=='reappearance' else CAMERAS
    for cid in candidate_views:
        camera=cameras[cid]
        scores=[]
        for fi in event['frames']:
            people={tid:coordinates(p,camera) for tid,p in frames[fi].items()}
            for tid in event['tracks']:
                torso=people.get(tid)
                if torso is None:
                    scores.append(0.)
                    continue
                mid,size=torso
                nearby=[np.linalg.norm(mid-q[0])/size for other,q in people.items()
                        if other!=tid and q is not None]
                scores.append(size*min(1., min(nearby,default=1.)))
        scored.append((min(scores),cid))
    return [cid for _,cid in sorted(scored, reverse=True)[:2]]


def contact_sheet(scene, events, frames, cameras, directory, output):
    import cv2
    from PIL import Image, ImageDraw
    captures={}
    count=sum(len(e['tracks'])*2 for e in events)
    panel=Image.new('RGB',(540,150*count),'#f1f1ef')
    draw=ImageDraw.Draw(panel)
    row=0
    for e in events:
        for cid in e['views']:
            if cid not in captures:
                src=list(directory.rglob(f'{cid}.mp4'))
                if len(src)!=1:
                    raise ValueError(f'Expected one file for camera {cid} under {directory}')
                captures[cid]=cv2.VideoCapture(str(src[0]))
            cap=captures[cid]
            images=[]
            for fi in e['frames']:
                cap.set(cv2.CAP_PROP_POS_FRAMES,fi)
                ok,im=cap.read()
                if not ok:
                    raise ValueError(fi)
                images.append(im)
            for tid in e['tracks']:
                for col,(fi,im) in enumerate(zip(e['frames'],images)):
                    torso=coordinates(frames[fi][tid],cameras[cid])
                    if torso is None:
                        continue
                    mid,size=torso
                    r=max(12,int(1.3*size))
                    x,y=np.rint(mid).astype(int)
                    pad=cv2.copyMakeBorder(im,r,r,r,r,cv2.BORDER_CONSTANT)
                    crop=pad[y:y+2*r+1,x:x+2*r+1]
                    image=Image.fromarray(cv2.resize(crop,(132,132))[:,:,::-1])
                    panel.paste(image,(col*180,row*150))
                    draw.text((col*180+2,row*150+132),f'track {tid} / c{cid} / f{fi}',fill='black')
                row+=1
    for cap in captures.values():
        cap.release()
    panel.save(output/f'{scene}.jpg',quality=94)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--groups',type=Path,default=Path(__file__).resolve().parents[1]/'results/identity_audit/source_jersey_groups.json')
    p.add_argument('--videos',type=Path,help='source root containing gz/, dg/, long360/ with camera-numbered MP4 files')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    report={}
    groups=json.loads(a.groups.read_text())
    for scene in ('gz','dg','long360'):
        frames,cams=data(a.data/scene)
        events=select(frames,groups[scene])
        for event in events:
            event['views']=rank_views(event,frames,cams)
        report[scene]=events
        if a.videos:
            contact_sheet(scene,events,frames,cams,a.videos/scene,a.output)
    (a.output/'selected_events.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
