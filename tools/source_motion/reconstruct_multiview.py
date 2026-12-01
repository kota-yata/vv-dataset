#!/usr/bin/env python3
"""Same-timestamp person association and robust geometric triangulation.

No 3D pose network, kinematic prior, floor forcing, temporal coordinate filter,
motion prediction or missing-joint completion. Previous frames are used only to
assign identity labels to independently reconstructed, unchanged coordinates.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import linear_sum_assignment
from geometry import Camera, COCO_NAMES, linear_triangulate, robust_triangulate, epipolar_cost

ROOT = Path(__file__).resolve().parents[1]
CORE = [5, 6, 11, 12]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def metric_cameras(calibration, court):
    S, Q, d = court['meters_per_colmap_unit'], np.asarray(court['R_colmap_to_metric']), np.asarray(court['t_colmap_to_metric_m'])
    cameras = {}
    for record in calibration['cameras']:
        c = Camera.from_record(record)
        R = c.R@Q.T
        cameras[c.id] = Camera(c.id, c.K, c.distortion, R, S*c.t-R@d, record)
    return cameras


def load_observations(directory, frames=None):
    by_frame = defaultdict(dict)
    manifest = []
    for path in sorted(directory.glob('*.jsonl')):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if frames is None or r['frame_index'] in frames:
                by_frame[r['frame_index']][int(r['view_id'])] = r
        manifest.append(dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return by_frame, manifest


def prepare_detections(record, camera, allow_outside_court=False):
    detections = []
    for source in record['detections']:
        p = np.asarray(source['keypoints_coco17_xyc'], float).copy()
        width,height=record['image_size_wh']
        in_frame=(p[:,0]>=0)&(p[:,0]<width)&(p[:,1]>=0)&(p[:,1]<height)&np.isfinite(p).all(axis=1)
        p[~in_frame,2]=0.
        # The same four measured torso landmarks define every view's center.
        # A partially out-of-frame torso must not vote with an extrapolated or
        # differently defined center. Raw network outputs remain unchanged.
        if not np.all(p[CORE, 2] > .3):
            continue
        norm = camera.normalize(p[:, :2])
        good = p[CORE, 2] > .3
        center = np.mean(norm[CORE][good], axis=0)
        # Geometry-only candidate selection. A ray is tested against the floor;
        # no measured point is actually moved onto that plane.
        ankle_good=p[[15,16],2]>.25
        if ankle_good.any() and not allow_outside_court:
            ankle = np.mean(norm[[15,16]][ankle_good], axis=0)
            ray = camera.R.T@np.r_[ankle, 1.]
            C = camera.center
            if abs(ray[2]) < 1e-9:
                continue
            ground = C+ray*(-C[2]/ray[2])
            if not (-1.5 < ground[0] < 29.5 and -9 < ground[1] < 9):
                continue
        detections.append(dict(source=source, points=p, normalized=norm, center=center,
                               key=(camera.id, int(source['detection_id']))))
    return detections


def associate_frame(records, cameras, min_views=6, radius_px=18., allow_outside_court=False):
    """Independent 3D torso consensus associates detections across cameras."""
    views = [v for v in sorted(records) if cameras[v].record['split']=='train']
    detections = {v:prepare_detections(records[v], cameras[v],allow_outside_court) for v in views}
    views = [v for v in views if detections[v]]
    # Eight distributed views generate proposals; all available non-test views
    # vote and are used for final reconstruction. No frame0-specific IDs.
    anchors = [views[i] for i in np.unique(np.linspace(0,len(views)-1,min(8,len(views)),dtype=int))]
    proposals = []
    for va, vb in itertools.combinations(anchors, 2):
        ca, cb = cameras[va], cameras[vb]
        for a in detections[va]:
            for b in detections[vb]:
                error = epipolar_cost(a['center'][None],b['center'][None],ca,cb)[0]
                if error > 9.:
                    continue
                x = linear_triangulate([a['center'],b['center']],[ca.P,cb.P])
                lo_x,hi_x,lo_y,hi_y=(-4,32,-13,13) if allow_outside_court else (-.5,28.5,-8,8)
                if not np.isfinite(x).all() or not (lo_x<x[0]<hi_x and lo_y<x[1]<hi_y and .55<x[2]<2.3):
                    continue
                if (ca.R@x+ca.t)[2]<=0 or (cb.R@x+cb.t)[2]<=0:
                    continue
                proposals.append(x)
    if not proposals:
        return [], dict(candidate_counts={str(v):len(d) for v,d in detections.items()}, proposals=0)
    proposals = np.asarray(proposals)
    per_view_index, per_view_error = [], []
    for v in views:
        c = cameras[v]
        q = proposals@c.R.T+c.t
        uv = q[:, :2]/q[:, 2:3]
        observed = np.stack([d['center'] for d in detections[v]])
        dist = np.linalg.norm((uv[:,None]-observed[None])*np.diag(c.K)[:2],axis=-1)
        ix = np.argmin(dist,axis=1);er = dist[np.arange(len(ix)),ix]
        er[q[:,2]<=0] = np.inf
        per_view_index.append(ix);per_view_error.append(er)
    indices, errors = np.stack(per_view_index,axis=1), np.stack(per_view_error,axis=1)
    support = errors<radius_px
    count = support.sum(axis=1)
    score = count-np.minimum(errors,radius_px).sum(axis=1)/(len(views)*radius_px)
    order = np.argsort(score)[::-1]
    used=set();groups=[];centers=[]
    for pi in order:
        if count[pi] < min_views:
            break
        keys=[detections[v][indices[pi,k]]['key'] for k,v in enumerate(views) if support[pi,k]]
        if sum(key not in used for key in keys)<min_views:
            continue
        if any(np.linalg.norm(proposals[pi]-x)<.35 for x in centers):
            continue
        members={v:detections[v][indices[pi,k]] for k,v in enumerate(views)
                 if support[pi,k] and detections[v][indices[pi,k]]['key'] not in used}
        # Refit torso to remove seed-pair bias, then rematch observed torso
        # centers. Every individual joint still needs independent consensus.
        for _ in range(2):
            vv=list(members)
            xyz=linear_triangulate([members[v]['center'] for v in vv],[cameras[v].P for v in vv])
            updated={}
            for v in views:
                c=cameras[v];q=c.R@xyz+c.t
                if q[2]<=0:continue
                er=np.array([np.linalg.norm((d['center']-q[:2]/q[2])*np.diag(c.K)[:2])
                             if d['key'] not in used else np.inf for d in detections[v]])
                di=int(np.argmin(er))
                if er[di]<radius_px:updated[v]=detections[v][di]
            if len(updated)<min_views:break
            members=updated
        if len(members)<min_views:continue
        vv=list(members)
        xyz=linear_triangulate([members[v]['center'] for v in vv],[cameras[v].P for v in vv])
        if any(np.linalg.norm(xyz-x)<.35 for x in centers):continue
        groups.append(members);centers.append(xyz)
        used.update(d['key'] for d in members.values())
        if len(groups)>=(32 if allow_outside_court else 18):break
    return groups, dict(candidate_counts={str(v):len(d) for v,d in detections.items()},
                        proposals=len(proposals), groups=len(groups),
                        torso_centers_metric_m=[x.tolist() for x in centers])


def triangulate_person(members, cameras, min_views=4, threshold_px=8.):
    views=sorted(members)
    joints=[];details=[]
    for joint in range(17):
        obs=np.array([members[v]['points'][joint] for v in views])
        r=robust_triangulate(obs[:,:2],obs[:,2],[cameras[v] for v in views],
                             min_views=min_views,threshold_px=threshold_px,min_inlier_fraction=.5,
                             ambiguity_distance=.25,ambiguity_weight_ratio=.85)
        joints.append(r['xyz']);details.append(r)
    if any(joints[j] is None for j in [5,6,11,12]):return None
    common_core=set.intersection(*(set(details[j]['views']) for j in CORE))
    if len(common_core)<6:return None
    pelvis=(np.array(joints[11])+np.array(joints[12]))*.5
    if not (-.5<pelvis[0]<28.5 and -8.<pelvis[1]<8. and .35<pelvis[2]<2.):return None
    colors=np.array([d['source']['appearance_rgb'] for d in members.values() if d['source'].get('appearance_rgb') is not None])
    color=np.median(colors,axis=0) if len(colors) else np.array([128,128,128])
    return dict(joints_metric_m=joints, joint_valid=[x is not None for x in joints],
                joint_observations=details, pelvis_metric_m=pelvis.tolist(),
                appearance_rgb=color.tolist(),
                torso_common_inlier_views=sorted(common_core),
                associations={str(v):int(members[v]['source']['detection_id']) for v in views})


def assign_ids(people, previous, next_id):
    """Nearest observed positions assign labels only; coordinates are untouched."""
    matched=set()
    if people and previous:
        new=np.array([p['pelvis_metric_m'] for p in people])
        old=np.array([p['pelvis_metric_m'] for p in previous])
        cost=np.linalg.norm(new[:,None]-old[None],axis=-1)
        # Appearance helps distinguish crossing dark/white jerseys without
        # changing geometry or predicting where an occluded player will go.
        nc=np.array([p['appearance_rgb'] for p in people]).mean(axis=1)
        oc=np.array([p['appearance_rgb'] for p in previous]).mean(axis=1)
        score=cost+.8*np.abs(nc[:,None]-oc[None])/255.
        aa,bb=linear_sum_assignment(score)
        for a,b in zip(aa,bb):
            if cost[a,b]<1.2:
                people[a]['track_id']=previous[b]['track_id'];matched.add(a)
    for i,p in enumerate(people):
        if i not in matched:p['track_id']=next_id;next_id+=1
    return next_id


class ObservedIdentityLinks:
    """Link labels across short gaps using only the last actual observation."""
    def __init__(self,max_gap_frames=10):
        self.max_gap_frames=max_gap_frames;self.observed={};self.next_id=1

    def assign(self,people,frame_index):
        active={tid:(fi,p) for tid,(fi,p) in self.observed.items() if frame_index-fi<=self.max_gap_frames}
        ordered=sorted(active.values(),key=lambda x:x[0],reverse=True)
        self.next_id=assign_ids(people,[p for _,p in ordered],self.next_id)
        for p in people:
            previous=active.get(p['track_id'])
            p['identity_gap_frames']=frame_index-previous[0]-1 if previous else None
            active[p['track_id']]=(frame_index,p)
        self.observed=active


def reconstruct_frame(payload):
    frame, records, cameras, min_views, threshold = payload
    if len(records)<len(cameras):raise ValueError(f'Frame {frame}: expected {len(cameras)} camera records, got {len(records)}')
    started=time.monotonic();groups,diag=associate_frame(records,cameras)
    people=[p for g in groups if (p:=triangulate_person(g,cameras,min_views,threshold)) is not None]
    diag['groups_rejected_by_torso_geometry']=len(groups)-len(people)
    return frame, people, dict(frame_index=frame,people=len(people),complete_limbs=sum(all(p['joint_valid'][5:]) for p in people),
                              seconds=time.monotonic()-started,association=diag)


def attach_ball(out, ball_path):
    """Attach independently measured samples. Missing observations stay null."""
    ball=json.loads(ball_path.read_text())
    if float(ball['fps']) != float(out['metadata']['fps']):raise ValueError('Ball and person native frame rates differ')
    by_frame={f.get('frame_index',f.get('frame')):f for f in ball['frames']}
    if any(f['frame_index'] not in by_frame for f in out['frames']):raise ValueError('Ball file does not cover requested frame range including missing observations')
    for f in out['frames']:
        b=by_frame[f['frame_index']];xyz=b.get('position_metric_m')
        if xyz is not None and (len(xyz)!=3 or not np.isfinite(xyz).all()):raise ValueError('Invalid ball XYZ')
        f['ball_metric_m']=xyz
        f['ball_world_cm']=(np.asarray(xyz)*[100,-100,100]).tolist() if xyz is not None else None
        f['ball_observation']=b
    out['metadata']['ball_source']=dict(path=str(ball_path.resolve()),sha256=hashlib.sha256(ball_path.read_bytes()).hexdigest(),
                                      views_used='All available source views; the heldout body evaluation does not apply to the ball.')


def metadata(calibration,court,cameras,observation_manifest):
    reflect=np.diag([1.,-1.,1.])
    render=[]
    for v in [0,10,20,30]:
        c=cameras[v]
        render.append(dict(name=f'Camera_Source_{v:02d}',location_cm=(reflect@c.center*100).tolist(),
                           forward_world=(reflect@c.R.T[:,2]).tolist(),up_world=(-reflect@c.R.T[:,1]).tolist(),
                           fx_px=float(c.K[0,0]),image_width_px=c.record['raw']['width'],image_height_px=c.record['raw']['height'],
                           calibration_note='Comparison reference is rectified to square pixels with fx=fy=source fx, matching the Unreal pinhole.'))
    return dict(sequence='VRU_Basketball_'+calibration.get('sequence','gz'),fps=calibration['fps'],frame_count=calibration['frame_count'],
                joint_names=COCO_NAMES,coordinate_system='unreal_cm',source_world_units=calibration['world_units'],
                metric_transform=court,metric_to_unreal='UE_cm = 100 * [metric_x, -metric_y, metric_z]',
                method='Independent-frame image detections + calibrated multiview triangulation',
                observation_acceptance='Outside-image keypoints excluded; all four torso landmarks in-frame and sharing >=6 inlier views. Each joint needs >=50% view consensus; competing refitted consensuses with >=85% weighted support separated by >0.25m are marked ambiguous/null.',
                temporal_coordinate_prediction=False,temporal_smoothing=False,gap_filling=False,
                foot_locking=False,root_motion_correction=False,learned_3d_pose=False,
                identity_association='Nearest last observed pelvis and jersey appearance within 10 frames; labels only. No motion extrapolation, coordinate modification, or creation of samples during a gap.',
                appearance_group='Dark/light shirt brightness for display only; not annotated teams or person roles.',
                quality_parameters=dict(minimum_joint_views=4,reprojection_threshold_undistorted_px=8,
                    minimum_inlier_fraction=.5,minimum_common_torso_views=6,ambiguity_distance_m=.25,
                    ambiguity_weight_ratio=.85,identity_max_gap_frames=10,
                    note='Provisional observation acceptance thresholds; not a body-motion model or a guarantee of 3D ground truth.'),
                heldout_camera_ids=[0,10,20,30],observations=observation_manifest,
                render_cameras=render,court=dict(corners_world_cm=[[0,750,0],[2800,750,0],[2800,-750,0],[0,-750,0]]),
                limitations=['2D detections are image estimates, not annotated ground truth.',
                  'Metric scale comes from nominal court dimensions and observed landmarks, not a survey.',
                  'Missing or inconsistent joints remain null. Rig-only bones have no observed motion.',
                  'Identity labels may fragment at missing observations; trajectories are not filled.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations',type=Path,default=ROOT/'data/pose2d')
    parser.add_argument('--cameras',type=Path,default=ROOT/'data/source/cameras.json')
    parser.add_argument('--court-config',type=Path,default=ROOT/'config/court.json')
    parser.add_argument('--output',type=Path,default=ROOT/'data/reconstruction')
    parser.add_argument('--frames',type=int,default=250)
    parser.add_argument('--min-joint-views',type=int,default=4)
    parser.add_argument('--reprojection-threshold',type=float,default=8.)
    parser.add_argument('--workers',type=int,default=1,help='Independent timestamps may run concurrently; identity labels are assigned afterward in order.')
    parser.add_argument('--ball',type=Path,help='Optional observed-only ball file, without temporal filling')
    args=parser.parse_args()
    calibration=json.loads(args.cameras.read_text())
    court=json.loads(args.court_config.read_text());cameras=metric_cameras(calibration,court)
    observations,manifest=load_observations(args.observations,set(range(args.frames)))
    out=dict(metadata=metadata(calibration,court,cameras,manifest),frames=[])
    out['metadata']['calibration_source']=dict(path=str(args.cameras.resolve()),sha256=hashlib.sha256(args.cameras.read_bytes()).hexdigest(),provenance=calibration.get('calibration_provenance','author-provided'))
    out['metadata']['quality_parameters'].update(minimum_joint_views=args.min_joint_views,
                                                reprojection_threshold_undistorted_px=args.reprojection_threshold)
    report=dict(frames=[],start_time=time.time(),parameters=dict(min_joint_views=args.min_joint_views,reprojection_threshold_px=args.reprojection_threshold))
    identities=ObservedIdentityLinks()
    S,Q,d=court['meters_per_colmap_unit'],np.asarray(court['R_colmap_to_metric']),np.asarray(court['t_colmap_to_metric_m'])
    jobs=[(f,observations.get(f,{}),cameras,args.min_joint_views,args.reprojection_threshold) for f in range(args.frames)]
    pool=ProcessPoolExecutor(max_workers=args.workers) if args.workers>1 else None
    results=pool.map(reconstruct_frame,jobs) if pool else map(reconstruct_frame,jobs)
    for frame,people,frame_report in results:
        identities.assign(people,frame)
        for p in people:
            p['joints_world_cm']=[(np.asarray(x)*[100,-100,100]).tolist() if x is not None else None for x in p['joints_metric_m']]
            p['joints_colmap']=[(Q.T@(np.asarray(x)-d)/S).tolist() if x is not None else None for x in p['joints_metric_m']]
            p['appearance_group']='dark' if np.mean(p['appearance_rgb'])<100 else 'light'
            p['role']='unannotated_person'
            p['pose_status']='multiview_observed_no_temporal_completion'
        out['frames'].append(dict(frame_index=frame,timestamp_seconds=frame/calibration['fps'],players=people,ball_world_cm=None))
        report['frames'].append(frame_report)
        print(f'Frame {frame}: {len(people)} people; {frame_report["complete_limbs"]} complete limbs; {frame_report["seconds"]:.2f}s',flush=True)
    if pool:pool.shutdown()
    if args.ball:
        attach_ball(out,args.ball)
    out['metadata']['frame_count']=args.frames
    report['elapsed_seconds']=time.time()-report.pop('start_time')
    report['track_count']=identities.next_id-1
    report['parameters'].update(out['metadata']['quality_parameters'])
    write_json(args.output/'reconstruction.json',out)
    write_json(args.output/'reconstruction_report.json',report)


if __name__=='__main__':main()
