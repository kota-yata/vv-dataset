"""Plot the two camera workloads; requires matplotlib and NumPy."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    with (args.results/'tile_workload_frames.csv').open() as f:
        rows=list(csv.DictReader(f))
    report=json.loads((args.results/'tile_workload_summary.json').read_bytes())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
                         'xtick.major.size':2.0,'ytick.major.size':2.0})
    fig, (left,right)=plt.subplots(1,2,figsize=(3.35,1.6),gridspec_kw={'width_ratios':[1.42,1.]})
    colors={'fixed':'#355D87','ball':'#A54122'}
    for view,label,line,mark in [('fixed','Fixed','--','s'),('ball','Ball-follow','-','o')]:
        by_time=[int(r['oracle_bytes']) for r in rows if r['view']==view and int(r['tile_m'])==2]
        fps=report['fps']
        values=np.array(by_time).reshape(-1,10).mean(axis=1)*8*fps/1e9
        centers=(np.arange(len(values))+.5)*10/fps
        left.plot(centers,values,color=colors[view],ls=line,lw=1.35,label=label)
        data=[r for r in report['summary'] if r['view']==view]
        right.plot([r['tile_m'] for r in data],[100*r['delayed_point_recall'] for r in data],
                   color=colors[view],ls=line,marker=mark,ms=3.1,lw=1.15)
    left.set_xlim(0,10)
    left.set_ylim(bottom=0)
    left.set_xticks([0,5,10]);left.set_xlabel('Time (s)',labelpad=1.5)
    left.set_title('Payload (Gbit/s)',fontsize=7.4,loc='left',pad=3)
    right.set(ylim=(80,101),xticks=[1,2,4],yticks=[80,90,100],xlim=(.7,4.3))
    right.set_xlabel('Tile width (m)',labelpad=1.5)
    right.set_title('Delayed recall (%)',fontsize=7.4,loc='left',pad=3)
    for ax in (left,right):
        ax.grid(axis='y',lw=.4,color='#d6d9dd')
        ax.set_axisbelow(True)
    fig.legend(*left.get_legend_handles_labels(),frameon=False,ncol=2,
               loc='upper center',bbox_to_anchor=(.53,.98),borderaxespad=0.,
               handlelength=2.0,columnspacing=1.4,handletextpad=.4)
    fig.subplots_adjust(left=.1,right=.98,bottom=.23,top=.72,wspace=.43)
    fig.savefig(args.output,dpi=240,metadata={'Creator':'MPSVV tools/plot_tile_workload.py'})


if __name__=='__main__':
    main()
