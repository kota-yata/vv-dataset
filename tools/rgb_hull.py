"""Render calibrated RGB views of the public surfaces, carve RGB silhouettes, and score held-out views.

Dependencies: Python/NumPy/Pillow/SciPy and a C++17 compiler. Fixed black background,
two-sided triangles, 1024x540. RGB carving has no access to a surface reference.
"""
import argparse
import ctypes
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull, cKDTree
from generate_surface import VERTEX,sphere_samples
from tile_workload import read_points

ROOT=Path(__file__).resolve().parents[1]
W,H=1024,540
HELD=(4,26)
TRAIN=[i for i in range(30) if i not in HELD]


def camera_matrices(path):
    matrices=[]
    for camera in json.loads(path.read_bytes())['cameras']:
        T=np.array(camera['extrinsics']['world_from_camera'])
        Rt=T[:3,:3].T
        extrinsic=np.column_stack((Rt,-Rt@(T[:3,3]/100)))
        K=np.array(camera['intrinsics']['K'],float)
        K[0,:]*=W/camera['resolution']['width']
        K[1,:]*=H/camera['resolution']['height']
        matrices.append(np.r_[(K@extrinsic).ravel(),K[0,0],K[1,1],K[0,2],K[1,2]])
    assert len(matrices)==30
    return np.array(matrices)


def read_native(path):
    with path.open('rb') as f:
        for _ in range(32):
            line=f.readline()
            if line==b'end_header\n': break
        else:
            raise ValueError('No PLY header')
        return np.fromfile(f,VERTEX)


def native_topology(ball):
    def sphere(n):
        return n,ConvexHull(sphere_samples(n)).simplices
    def tube(r,c):
        f=[]
        for j in range(r-1):
            for i in range(c):
                a=j*c+i;b=j*c+(i+1)%c;f += [(a,b,a+c),(b,b+c,a+c)]
        for i in range(1,c-1):
            f += [(0,i,i+1),((r-1)*c,(r-1)*c+i,(r-1)*c+i+1)]
        return r*c,np.array(f)
    if ball:
        parts=[sphere(1536)]
    else:
        half=[tube(16,24)]*4+[sphere(144),sphere(96),sphere(128),sphere(192),tube(16,32),tube(7,24),sphere(256)]
        parts=[tube(36,64),sphere(768),sphere(160),sphere(64)]+half+half
    offset=0
    triangles=[]
    for n,f in parts:
        triangles.append(f+offset)
        offset+=n
    return offset,np.concatenate(triangles).astype('int32')


native_topology=lru_cache(maxsize=2)(native_topology)


def mesh(source):
    parts=read_native(source)
    triangles=[]
    for tid in np.unique(parts['track_id']):
        ids=np.flatnonzero(parts['track_id']==tid)
        n,faces=native_topology(tid==0)
        assert len(ids)==n and np.array_equal(parts['sample_id'][ids],np.arange(n))
        triangles.append(ids[faces])
    return (np.ascontiguousarray(parts['position']),np.ascontiguousarray(parts['color']),
            np.ascontiguousarray(np.concatenate(triangles),dtype='int32'))


def library(path):
    lib=ctypes.CDLL(str(path.resolve()))
    p=ctypes.c_void_p;i=ctypes.c_int
    lib.rgb_render.argtypes=[i,p,p,i,p,i,i,p,p];lib.rgb_render.restype=None
    lib.rgb_carve.argtypes=[i,p,p,i,i,ctypes.c_double,ctypes.c_char_p];lib.rgb_carve.restype=i
    return lib


def render(native,out,matrices,lib):
    xyz,colors,faces=mesh(native)
    out.mkdir(parents=True,exist_ok=True)
    canvas=np.empty((H,W,3),np.uint8)
    for i,mat in enumerate(matrices):
        lib.rgb_render(len(xyz),xyz.ctypes.data,colors.ctypes.data,len(faces),faces.ctypes.data,W,H,mat.ctypes.data,canvas.ctypes.data)
        Image.fromarray(canvas).save(out/f'camera_{i:02d}.png',compress_level=2)


def carve(rgb_dir,calibration,selection,pitch,out,lib):
    # Every input to this function is a photograph, calibration or common algorithm setting.
    images=np.stack([np.array(Image.open(rgb_dir/f'camera_{i:02d}.png').convert('RGB')) for i in selection])
    matrices=np.ascontiguousarray(calibration[selection])
    n=lib.rgb_carve(len(images),matrices.ctypes.data,images.ctypes.data,W,H,pitch,str(out).encode())
    if n<=0: raise RuntimeError('Empty/failed visual hull')
    return n


def occupancy(xyz,P,radius_pixels):
    import scipy.ndimage as nd
    d=xyz@P[:12].reshape(3,4)[:,:3].T+P[:12].reshape(3,4)[:,3]
    good=d[:,2]>.05
    xy=np.floor(d[good,:2]/d[good,2:]).astype(int)
    xy=xy[(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H)]
    mask=np.zeros((H,W),bool)
    mask[xy[:,1],xy[:,0]]=True
    return nd.maximum_filter(mask,size=2*radius_pixels+1)


def audit(native,hull,photos,calibration,heldout=HELD):
    points=read_points(hull)
    xyz=np.column_stack([points[x] for x in ('x','y','z')])
    ref=np.array(read_native(native)['position'])
    held={}
    for index in heldout:
        mask=np.any(np.array(Image.open(photos/f'camera_{index:02d}.png'))>0,axis=2)
        estimate=occupancy(xyz,calibration[index],0)
        held[str(index)]=float(np.count_nonzero(mask&estimate)/np.count_nonzero(mask|estimate))
    # Use every reference sample, including invisible overlap in the analytic body. Uniform
    # stride keeps reference-to-hull search exact and caps the reverse-direction runtime.
    tree=cKDTree(xyz)
    d1=tree.query(ref)[0]
    step=max(1,len(xyz)//80000)
    d2=cKDTree(ref).query(xyz[::step])[0]
    return dict(points=len(xyz),heldout_pixel_iou=held,ref_to_hull_median_mm=1000*float(np.median(d1)),
                ref_to_hull_p95_mm=1000*float(np.quantile(d1,.95)),hull_to_ref_median_mm=1000*float(np.median(d2)),
                hull_to_ref_p95_mm=1000*float(np.quantile(d2,.95)),hull_distance_stride=step)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation',choices=['build','render','carve','audit','run'])
    p.add_argument('--library',type=Path,default=Path(tempfile.gettempdir())/'mpsvv_rgb_hull.so')
    p.add_argument('--sequence',choices=['gz','dg','long360'])
    p.add_argument('--surfaces',type=Path)
    p.add_argument('--data',type=Path,default=ROOT/'data')
    p.add_argument('--output',type=Path,default=Path('rgb-hull'))
    p.add_argument('--frame',type=int,default=0)
    p.add_argument('--cameras',type=int,choices=[14,28,30],nargs='+',default=[14,28])
    p.add_argument('--pitch-mm',type=float,default=5.)
    args=p.parse_args()
    if args.operation=='build':
        subprocess.run(['c++','-std=c++17','-O3','-fPIC','-shared',str(Path(__file__).with_name('rgb_hull_core.cpp')),'-o',str(args.library)],check=True)
        return
    matters=camera_matrices(args.data/args.sequence/'cameras.json')
    lib=library(args.library)
    work=args.output/args.sequence/f'frame_{args.frame:06d}'
    photos=work/'rgb'
    native=args.surfaces/args.sequence/f'frame_{args.frame:06d}.ply' if args.surfaces else None
    start=time.monotonic()
    if args.operation in ['render','run']:render(native,photos,matters,lib)
    for num in args.cameras:
        selection={14:TRAIN[::2],28:TRAIN,30:list(range(30))}[num]
        hull=work/f'hull_{num}views_{args.pitch_mm:g}mm.ply'
        if args.operation in ['run','carve']:carve(photos,matters,selection,args.pitch_mm/1000,hull,lib)
        if args.operation in ['run','audit']:
            result=audit(native,hull,photos,matters,heldout=() if num==30 else HELD)
            result.update(frame=args.frame,sequence=args.sequence,pitch_mm=args.pitch_mm,training_cameras=selection)
            (work/f'audit_{num}views_{args.pitch_mm:g}mm.json').write_text(json.dumps(result,indent=2)+'\n')
    print(args.sequence,args.frame,args.operation,round(time.monotonic()-start,2),'s',flush=True)


if __name__=='__main__':
    main()
