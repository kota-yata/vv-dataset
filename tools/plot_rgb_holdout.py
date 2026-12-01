"""Compare one held-out RGB crop and a reprojection of its 28-view hull."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rgb_hull import camera_matrices,ROOT,W,H
from tile_workload import read_points


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('figure',type=Path)
    args=p.parse_args()
    folder=args.capture/'gz/frame_000125'
    cam=26
    ref=np.array(Image.open(folder/'rgb'/f'camera_{cam:02d}.png'))
    points=read_points(folder/'hull_28views_5mm.ply')
    xyz=np.column_stack([points[n] for n in ('x','y','z')])
    colors=np.column_stack([points[n] for n in ('r','g','b')])
    KRT=camera_matrices(ROOT/'data/gz/cameras.json')[cam][:12].reshape(3,4)
    rel=xyz@KRT[:,:3].T+KRT[:,3]
    depth=rel[:,2]
    uv=np.floor(rel[:,:2]/depth[:,None]).astype(np.int32)
    use=np.flatnonzero((depth>.05)&(uv[:,0]>=0)&(uv[:,0]<W)&(uv[:,1]>=0)&(uv[:,1]<H))
    z_order=use[np.argsort(depth[use],kind='stable')[::-1]]
    cloud=np.zeros_like(ref)
    cloud[uv[z_order,1],uv[z_order,0]]=colors[z_order]
    a,b=ref.any(axis=2),cloud.any(axis=2)
    diff=np.zeros_like(ref)
    diff[a&b]=(173,176,180)
    diff[a&~b]=(0,180,246)
    diff[b&~a]=(255,127,43)
    crop=(slice(212,385),slice(515,855))
    fig,axes=plt.subplots(1,3,figsize=(3.35,.85))
    for ax,img,title in zip(axes,(ref,cloud,diff),('Held-out RGB','28-view hull','Occupancy')):
        ax.imshow(img[crop],interpolation='nearest')
        ax.set_title(title,fontsize=7.1,pad=2)
        ax.set_axis_off()
    fig.subplots_adjust(left=0,right=1,top=.8,bottom=0,wspace=.055)
    fig.savefig(args.figure,dpi=320)


if __name__=='__main__':
    main()
