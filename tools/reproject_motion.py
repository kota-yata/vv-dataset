"""Image-space check of released landmarks against sparse independent 2D detections."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TORSO = [5, 6, 11, 12]


def project(points, c):
    pts = np.array([p if p is not None else [np.nan]*3 for p in points])
    xyz = pts @ np.array(c['camera_from_world']).T + c['translation_m']
    xy = xyz[:,:2]/xyz[:,2:3]
    xy[xyz[:,2]<=0] = np.nan
    x,y=xy.T
    k1,k2,p1,p2,k3=(c['distortion']+[0])[:5]
    r=x*x+y*y
    scale=1+r*(k1+r*(k2+r*k3))
    uv=np.stack((x*scale+2*p1*x*y+p2*(r+2*x*x), y*scale+p1*(r+2*y*y)+2*p2*x*y),axis=1)
    K=np.array(c['K'])
    return uv@K[:2,:2].T+K[:2,2]


def check(folder):
    cameras={c['camera_id']:c for c in json.loads((folder/'source_cameras.json').read_bytes())['records']}
    with gzip.open(folder/'motion.jsonl.gz','rt') as f:
        frames={row['frame']:row for row in map(json.loads,f)}
    errors=defaultdict(list)
    matched=unmatched=0
    by_camera = defaultdict(lambda: dict(projected=0, matched=0, unmatched=0, unmatched_four_torso_in_bounds=0))
    with gzip.open(folder/'validation_detections.jsonl.gz','rt') as f:
        for row in map(json.loads,f):
            players=frames[row['frame']]['players']; detections=np.array(row['xyc'])
            costs=np.full((len(players),len(detections)),1e5)
            projected=[project(p['landmarks_m'],cameras[row['camera']]) for p in players]
            for i,q in enumerate(projected):
                for j,obs in enumerate(detections):
                    valid=np.isfinite(q[TORSO]).all(axis=1)&(obs[TORSO,2]>=.3)
                    if valid.sum()>=3:
                        costs[i,j]=np.median(np.linalg.norm(q[TORSO][valid]-obs[TORSO,:2][valid],axis=1))
            ii,jj=linear_sum_assignment(costs)
            pairs=[(i,j) for i,j in zip(ii,jj) if costs[i,j]<35]
            matched+=len(pairs);unmatched+=len(players)-len(pairs)
            camera = cameras[row['camera']]
            counts = by_camera[row['camera']]
            counts['projected'] += len(players)
            counts['matched'] += len(pairs)
            counts['unmatched'] += len(players) - len(pairs)
            associated = {i for i, j in pairs}
            for i, image_xy in enumerate(projected):
                if i not in associated:
                    torso = image_xy[TORSO]
                    inside = ((torso >= 0) & (torso < [camera['width'], camera['height']])).all()
                    counts['unmatched_four_torso_in_bounds'] += int(inside)
            for i,j in pairs:
                dist=np.linalg.norm(projected[i]-detections[j,:,:2],axis=1)
                for z,e in enumerate(dist):
                    if np.isfinite(e) and detections[j,z,2]>=.3:
                        errors[players[i]['provenance'][z]].append(e)
    return dict(matched=matched,unmatched=unmatched,by_camera=dict(sorted(by_camera.items())),errors_px={k:dict(n=len(v),median=float(np.median(v)),p90=float(np.quantile(v,.9))) for k,v in errors.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default=Path('data'),type=Path)
    args=p.parse_args()
    print(json.dumps({seq:check(args.data/seq) for seq in ('gz','dg','long360')},indent=2))
