"""Aggregate the 30-view corpus and the prespecified two-view holdout experiment."""
import argparse
import json
from pathlib import Path
from statistics import mean,median


def load(path):
    return json.loads(path.read_bytes())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('--output',type=Path,default=Path('results/rgb_hull_summary.json'))
    args=p.parse_args()
    report=dict(w=1024,h=540,voxel_mm=5,fps=25,cameras=30,heldout_camera_ids=[4,26],
                source_rgb='Unlit analytic bodies, flat source colors and black background. No court fixture or lighting simulation.',
                score='Mean foreground silhouette IoU across two excluded views and three predetermined frames per clip. Geometry statistics are medians across those three per-frame statistics. Native reference includes hidden/overlapping surfaces.',
                sequences={})
    all_rows={14:[],28:[]}
    for seq,n in [('gz',250),('dg',250),('long360',700)]:
        root=args.root/seq
        rows=[load(root/f'frame_{i:06d}'/'complete.json') for i in range(n)]
        assert [r['frame'] for r in rows]==list(range(n))
        assert all(r['view_count']==30 and r['pitch_mm']==5 and len(r['rgb'])==30 for r in rows)
        eval_frames=[n//4,n//2,3*n//4]
        budgets={}
        for cam_count in [14,28]:
            d=[load(root/f'frame_{i:06d}'/f'audit_{cam_count}views_5mm.json') for i in eval_frames]
            all_rows[cam_count].extend(d)
            budgets[str(cam_count)]=stats(d)
        report['sequences'][seq]=dict(frames=n,rgb_images=n*30,pts_min=min(r['points'] for r in rows),
                                      pts_max=max(r['points'] for r in rows),pts_total=sum(r['points'] for r in rows),
                                      ply_bytes=sum(r['bytes'] for r in rows),rgb_bytes=sum(v['bytes'] for r in rows for v in r['rgb']),
                                      validation_frames=eval_frames,budgets=budgets)
    report['pooled']={str(k):stats(v) for k,v in all_rows.items()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


def stats(ds):
    return dict(heldout_iou_mean=mean(x for d in ds for x in d['heldout_pixel_iou'].values()),
                hull_to_native_median_mm=median(d['hull_to_ref_median_mm'] for d in ds),
                hull_to_native_p95_mm=median(d['hull_to_ref_p95_mm'] for d in ds),
                native_to_hull_median_mm=median(d['ref_to_hull_median_mm'] for d in ds),
                native_to_hull_p95_mm=median(d['ref_to_hull_p95_mm'] for d in ds))


if __name__=='__main__':
    main()
