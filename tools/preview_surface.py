"""Render native MPSVV surface PLY sequences over a schematic court using a fixed view."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from generate_surface import VERTEX


def read_frame(path):
    with path.open('rb') as src:
        for line in src:
            if line == b'end_header\n':
                return np.fromfile(src, dtype=VERTEX)
    raise ValueError(f'Missing PLY header in {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_dir', type=Path, help='Extracted directory with frames.json and PLYs')
    parser.add_argument('video', type=Path)
    parser.add_argument('--label', required=True)
    args = parser.parse_args()
    report = json.loads((args.archive_dir/'frames.json').read_bytes())
    width, height = 1280, 624
    az, el = np.deg2rad([-85,22])
    toward = np.array([np.cos(az)*np.cos(el),np.sin(az)*np.cos(el),np.sin(el)])
    right = np.array([-np.sin(az),np.cos(az),0])
    up = np.cross(toward,right)
    projection = np.stack([right,up])
    lo,hi = np.full(2,np.inf),np.full(2,-np.inf)
    for f in report['frames']:
        path = args.archive_dir/f"frame_{f['frame']:06d}.ply"
        xy = read_frame(path)['position']@projection.T
        if len(xy):
            lo = np.minimum(lo,xy.min(0))
            hi = np.maximum(hi,xy.max(0))
    scale = min((width-76)/(hi-lo)[0],(height-126)/(hi-lo)[1])
    center = (lo+hi)/2
    def screen(x):
        return np.rint((np.asarray(x)@projection.T-center)*[scale,-scale]+[width/2,height/2+22]).astype('int32')
    sky = np.full((height,width,3),[239,242,240],np.uint8)
    wood = (241,226,205)
    key = (220,199,177)
    paint = (255,252,244)
    def contour(points, color, fill=False, closed=True):
        polygon = screen(points)
        if fill:
            cv2.fillPoly(sky,[polygon],color,lineType=cv2.LINE_AA)
        else:
            cv2.polylines(sky,[polygon],closed,color,2,cv2.LINE_AA)
    court = [(0,-7.5,0),(0,7.5,0),(28,7.5,0),(28,-7.5,0)]
    contour(court,wood,True)
    for end,bound in [(0,5.8),(28,22.2)]:
        area = [(end,-2.45,0),(bound,-2.45,0),(bound,2.45,0),(end,2.45,0)]
        contour(area,key,True)
        contour(area,paint)
    contour(court,paint)
    contour([(14,-7.5,0),(14,7.5,0)],paint,closed=False)
    angles = np.linspace(0,2*np.pi,200)
    for x in (5.8,14,22.2):
        contour(np.column_stack([x+1.8*np.cos(angles),1.8*np.sin(angles),angles*0]),paint)
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',
         f'{width}x{height}','-r',str(report['fps']),'-i','-','-an','-c:v','libx264','-crf','21',
         '-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(args.video)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for f in report['frames']:
            points=read_frame(args.archive_dir/f"frame_{f['frame']:06d}.ply")
            xyz=points['position']
            xy=screen(xyz)
            depth=xyz@toward
            painter=np.argsort(depth)
            image=sky.copy()
            color=points['color'].copy()
            # Mild height shading preserves jersey/skin separation in the overview.
            color=np.uint8(color*(.78+.22*np.clip(xyz[:,2]/1.9,0,1))[:,None])
            ball=points['track_id']==0
            if ball.any():
                bx,by=screen(xyz[ball].mean(axis=0))
                cv2.circle(image,(bx,by),max(5,round(.16*scale)),(178,74,32),1,cv2.LINE_AA)
            # Increasing depth means nearer to this orthographic camera.
            xy=xy[painter]
            col=color[painter]
            image[xy[:,1],xy[:,0]]=col
            cv2.rectangle(image,(12,10),(309,44),(248,249,246),-1)
            label=f"{args.label}    {f['time_s']:.2f} s    #{f['frame']:03d}"
            cv2.putText(image,label,(21,33),cv2.FONT_HERSHEY_SIMPLEX,.64,(28,47,57),1,cv2.LINE_AA)
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('FFmpeg failed')


if __name__=='__main__':
    main()
