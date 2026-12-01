"""Measure coverage and empty-view sensitivity from the release's 2 m tile experiment."""
import argparse
import csv
import gzip
from itertools import groupby
import json
from pathlib import Path


def coverage(root):
    with (root/'results/procedural_workload_frames.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if int(r['tile_m']) == 2]
    result = {}
    for clip in ('gz', 'dg', 'long360'):
        with gzip.open(root/'data'/clip/'motion.jsonl.gz', 'rt') as f:
            frames = [json.loads(line) for line in f]
        runs = []
        for present, group in groupby(frames, key=lambda r: r['ball_m'] is not None):
            if present:
                run = list(group)
                runs.append([run[0]['frame'], run[-1]['frame']])
        views = {view: {int(r['frame']):r for r in rows if r['sequence'] == clip and r['view'] == view}
                 for view in ('fixed','ball')}
        paired = set(views['ball']) & set(views['fixed'])
        nonempty = [i for i in paired if all(int(v[i]['in_frustum_points']) > 0 for v in views.values())]
        rates = {view: sum(int(tbl[i]['oracle_bytes']) for i in nonempty)*8*25/1e6/len(nonempty)
                 for view, tbl in views.items()}
        result[clip] = dict(ball_valid_runs_inclusive=runs, paired_frames=len(paired),
                            empty_frames={v:sum(int(tbl[i]['in_frustum_points']) == 0 for i in paired)
                                          for v,tbl in views.items()}, paired_nonempty=len(nonempty),
                            nonempty_oracle_mbps=rates)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(coverage(args.root), indent=2))
