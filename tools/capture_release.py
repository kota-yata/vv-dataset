"""Generate the full 30-view optical layer and a prespecified held-out validation subset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

from rgb_hull import ROOT,TRAIN,audit,camera_matrices,carve,library,render


def digest(path):
    hasher=hashlib.sha256()
    with path.open('rb') as f:
        while chunk:=f.read(1<<20):
            hasher.update(chunk)
    return hasher.hexdigest()


@lru_cache(None)
def setup(data,seq,lib):
    return camera_matrices(data/seq/'cameras.json'),library(lib)


def process(job):
    seq,frame,count,args=job
    matrices,lib=setup(args.data,seq,args.library)
    root=args.output/seq/f'frame_{frame:06d}'
    receipt=root/'complete.json'
    if receipt.exists():
        record=json.loads(receipt.read_bytes())
        if (root/'hull_30views_5mm.ply').stat().st_size==record['bytes']:
            return seq,frame
        raise IOError(f'Incomplete existing output at {root}')
    started=time.monotonic()
    photos=root/'rgb'
    native=args.surfaces/seq/f'frame_{frame:06d}.ply'
    render(native,photos,matrices,lib)
    variants={30:list(range(30))}
    subset=frame in {count//4,count//2,3*count//4} or (seq=='gz' and 123<=frame<=127)
    if subset:
        variants.update({14:TRAIN[::2],28:TRAIN})
    for n,views in variants.items():
        out=root/f'hull_{n}views_5mm.ply'
        points=carve(photos,matrices,views,.005,out,lib)
        if n==30:
            size=out.stat().st_size
            primary=dict(points=points,bytes=size,sha256=digest(out))
        else:
            result=audit(native,out,photos,matrices)
            result.update(sequence=seq,frame=frame,pitch_mm=5,training_cameras=views)
            (root/f'audit_{n}views_5mm.json').write_text(json.dumps(result,indent=2)+'\n')
    rgb_rows=[dict(file=p.name,sha256=digest(p),bytes=p.stat().st_size) for p in sorted(photos.glob('camera_*.png'))]
    assert len(rgb_rows)==30
    record=dict(sequence=seq,frame=frame,time_s=frame/25,view_count=30,pitch_mm=5,
                calibration_sha256=digest(args.data/seq/'cameras.json'),native_sha256=digest(native),
                rgb=rgb_rows,validation_subset=subset,**primary)
    tmp=receipt.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,indent=2)+'\n')
    tmp.replace(receipt)
    return seq,frame


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surfaces',type=Path,required=True)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--sequences',choices=['gz','dg','long360'],nargs='+',default=['gz','dg','long360'])
    args=p.parse_args()
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[name]='1'
    for seq in args.sequences:
        count={'gz':250,'dg':250,'long360':700}[seq]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[(seq,i,count,args) for i in range(count)]
            for _,i in pool.map(process,jobs,chunksize=1):
                if (i+1)%25==0:print(seq,i+1,'/',count,flush=True)


if __name__=='__main__':
    main()
