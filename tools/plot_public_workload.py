"""Plot the native-surface workload summary; requires matplotlib and NumPy."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    sequences=json.loads(args.summary.read_bytes())['sequences']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
                         'xtick.major.size':2.,'ytick.major.size':2.})
    fig,(payload,recall)=plt.subplots(1,2,figsize=(3.35,1.68),gridspec_kw={'width_ratios':[1.35,1.]})
    colors=['#355D87','#A54122']
    for j,(view,label,style,marker) in enumerate((('fixed','Fixed','--','s'),('ball','Ball-follow','-','o'))):
        rates=[]
        for seq in ('gz','dg','long360'):
            r,=[r for r in sequences[seq]['paired'] if r['tile_m']==2 and r['view']==view]
            rates.append(r['oracle_mbps'])
        x=np.arange(3)+(j-.5)*.36
        payload.bar(x,rates,.32,color=colors[j],zorder=3)
        rows=[r for r in sequences['long360']['paired'] if r['view']==view]
        recall.plot([r['tile_m'] for r in rows],[100*r['delayed_point_recall'] for r in rows],
                    linestyle=style,marker=marker,markersize=3.25,linewidth=1.15,color=colors[j],label=label)
    payload.set(xticks=np.arange(3),xticklabels=['GZ','DG','Long360'],ylim=(0,167),yticks=[0,50,100,150])
    payload.set_title('Payload at 2 m (Mbit/s)',fontsize=7.1,loc='left',pad=3)
    recall.set(xlim=(.7,4.3),ylim=(58,102),xticks=[1,2,4],yticks=[60,80,100])
    recall.set_title('Long360 recall (%)',fontsize=7.1,loc='left',pad=3)
    recall.set_xlabel('Tile width (m)',labelpad=1.5)
    for axis in (payload,recall):
        axis.set_axisbelow(True)
        axis.grid(axis='y',lw=.4,color='#d6d9dd')
    fig.legend(*recall.get_legend_handles_labels(),frameon=False,ncol=2,
               loc='upper center',bbox_to_anchor=(.51,.995),borderaxespad=0,
               handlelength=1.8,columnspacing=1.5,handletextpad=.45)
    fig.subplots_adjust(left=.105,right=.98,top=.69,bottom=.23,wspace=.41)
    fig.savefig(args.output,dpi=240,metadata={'Creator':'MPSVV tools/plot_public_workload.py'})


if __name__=='__main__':
    main()
