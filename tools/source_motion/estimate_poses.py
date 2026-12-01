#!/usr/bin/env python3
"""Independent, unsmoothed RTMDet person + RTMPose COCO17 image observations.

One JSONL file per numeric camera ID. Coordinates refer to the original
distorted video pixels; calibration/undistortion belongs to triangulation.
All detections above the stated confidence threshold are retained, including
spectators. There is no temporal tracking, 3D lifting, interpolation, pose
prediction, motion prior, or temporal smoothing in this script.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
from rtmlib import RTMDet, RTMPose

ROOT = Path(__file__).resolve().parents[1]
COCO17 = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
          'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
          'left_wrist', 'right_wrist', 'left_hip', 'right_hip', 'left_knee',
          'right_knee', 'left_ankle', 'right_ankle']
EDGES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12),
         (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
MODELS = None
COURT_FILTER = None


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def session(path: Path, threads: int, provider: str = 'cpu') -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    providers=['CPUExecutionProvider']
    if provider in ('coreml','coreml_full'):
        if provider == 'coreml_full':
            options.add_free_dimension_override_by_name('batch',1)
        if 'CoreMLExecutionProvider' not in ort.get_available_providers():
            raise RuntimeError('Requested CoreML provider is unavailable')
        providers=[('CoreMLExecutionProvider',{'ModelFormat':'MLProgram','MLComputeUnits':'ALL','RequireStaticInputShapes':'1'}),'CPUExecutionProvider']
    return ort.InferenceSession(str(path), options, providers=providers)


def make_models(model_dir: Path, variant: str, threads: int, provider: str = 'cpu'):
    # Use rtmlib's exact released preprocessing and decoding, while configuring
    # ONNX Runtime threads directly instead of constructing an extra session.
    detector = RTMDet.__new__(RTMDet)
    detector.session = session(model_dir / f'rtmdet-{variant}_person.onnx', threads, provider)
    detector.model_input_size = tuple(detector.session.get_inputs()[0].shape[2:])
    detector.mean = np.array((103.53, 116.28, 123.675))
    detector.std = np.array((57.375, 57.12, 58.395))
    detector.backend, detector.device = 'onnxruntime', 'cpu'
    pose = RTMPose.__new__(RTMPose)
    # The pose export has a dynamic batch dimension. Keep that network on CPU;
    # CoreML is only used for the detector's fixed input shape.
    pose.session = session(model_dir / 'rtmpose-m_body7.onnx', threads, 'coreml_full' if provider=='coreml_full' else 'cpu')
    pose.model_input_size = (192, 256)
    pose.mean = np.array((123.675, 116.28, 103.53))
    pose.std = np.array((58.395, 57.12, 57.375))
    pose.backend, pose.device, pose.to_openpose = 'onnxruntime', 'cpu', False
    return detector, pose


def initialize(model_dir: str, variant: str, threads: int, court_config: str | None = None,
               cameras_path: str | None = None, provider: str = 'cpu'):
    global MODELS, COURT_FILTER
    cv2.setNumThreads(1)
    MODELS = make_models(Path(model_dir), variant, threads, provider)
    if court_config:
        cfg = json.loads(Path(court_config).read_text())
        Q = np.asarray(cfg['R_colmap_to_metric'], float)
        scale = cfg['meters_per_colmap_unit']
        offset = np.asarray(cfg['t_colmap_to_metric_m'], float)
        COURT_FILTER = {}
        for camera in json.loads(Path(cameras_path).read_text())['cameras']:
            R, t = np.asarray(camera['R']), np.asarray(camera['t'])
            COURT_FILTER[camera['camera_id']] = dict(
                K=np.asarray(camera['raw']['K']), distortion=np.asarray(camera['raw']['distortion_opencv']),
                ray_rotation=R@Q.T, origin=scale*Q@(-R.T@t)+offset)


def candidate_in_court(box: np.ndarray, view: int):
    """Conservative image-space ROI: do bbox-base rays cross the court volume?

    No foot position is inferred or published. This is only an inclusion test
    with a 0.5 m boundary margin and a 1 m jump allowance. Three bbox-base rays
    retain separated feet. Slightly below-floor rays allow calibration error.
    """
    if COURT_FILTER is None:
        return True
    camera = COURT_FILTER[view]
    pixels = np.asarray([[box[0]+q*(box[2]-box[0]),box[3]] for q in (.2,.5,.8)],float)
    xy = cv2.undistortPoints(pixels.reshape(-1,1,2),camera['K'],camera['distortion'])[:,0]
    rays = np.column_stack([xy,np.ones(len(xy))])@camera['ray_rotation']
    # The fitted court convention is X in [0,28] and Y in [-7.5,7.5] metres.
    with np.errstate(divide='ignore',invalid='ignore'):
        a = (np.asarray([-.5,-8.,-.25])-camera['origin'])/rays
        b = (np.asarray([28.5,8.,1.])-camera['origin'])/rays
    near, far = np.minimum(a,b).max(1), np.maximum(a,b).min(1)
    return bool(np.any(far >= np.maximum(near,0)))


def detect(image: np.ndarray, threshold: float, view: int):
    detector, pose = MODELS
    normalized, ratio = detector.preprocess(image)
    outputs = detector.inference(normalized)
    if len(outputs) != 2 or outputs[0].ndim != 3 or outputs[0].shape[-1] != 5:
        raise RuntimeError('Expected official RTMDet person export dets/labels outputs')
    dets, labels = outputs[0][0], outputs[1][0]
    keep = (dets[:, 4] >= threshold) & (labels == 0)
    dets = dets[keep].copy()
    dets[:, :4] /= ratio
    # These boxes and confidences are directly from the model's baked-in NMS.
    # Only invalid / padding-only boxes are removed; no court ROI is applied.
    h, w = image.shape[:2]
    valid = (dets[:, 2] > dets[:, 0]) & (dets[:, 3] > dets[:, 1])
    valid &= (dets[:, 0] < w) & (dets[:, 1] < h) & (dets[:, 2] > 0) & (dets[:, 3] > 0)
    dets = dets[valid]
    candidates = [dict(detection_id=i,bbox_xyxy_px=box[:4].tolist(),detector_score=float(box[4]),
                       pose_inferred=candidate_in_court(box,view)) for i,box in enumerate(dets)]
    for candidate in candidates:
        candidate['rejection_reason'] = None if candidate['pose_inferred'] else 'bbox_base_rays_do_not_intersect_margin_and_jump_court_volume'
    ids = [c['detection_id'] for c in candidates if c['pose_inferred']]
    dets = dets[ids]
    if not len(dets):
        return dets, np.empty((0, 17, 3), np.float32), ids, candidates
    # The published RTMPose export pipeline requests to_rgb=True; rtmlib's
    # affine/normalization helpers do not perform that channel conversion.
    points, scores = pose(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dets[:, :4].tolist())
    keypoints = np.concatenate([points, scores[..., None]], axis=-1).astype(np.float32)
    if keypoints.shape != (len(dets), 17, 3) or not np.isfinite(keypoints).all():
        raise RuntimeError(f'Invalid RTMPose output {keypoints.shape}')
    return dets, keypoints, ids, candidates


def appearance(image: np.ndarray, points: np.ndarray, box: np.ndarray):
    h, w = image.shape[:2]
    torso = points[[5, 6, 12, 11]]
    if (torso[:, 2] >= .3).all():
        polygon = torso[:, :2]
        # Inset the raw 2D torso to limit background and skin contamination.
        polygon = polygon.mean(0) + .65 * (polygon - polygon.mean(0))
        method = 'median_rgb_in_inset_observed_shoulder_hip_quad'
    else:
        x0, y0, x1, y1 = box
        dx, dy = x1 - x0, y1 - y0
        polygon = np.array([[x0+.3*dx, y0+.28*dy], [x0+.7*dx, y0+.28*dy],
                            [x0+.7*dx, y0+.58*dy], [x0+.3*dx, y0+.58*dy]])
        method = 'median_rgb_in_bbox_torso_region_low_pose_confidence'
    x0, y0 = np.maximum(np.floor(polygon.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(polygon.max(0)).astype(int)+1, [w, h])
    if x1 <= x0 or y1 <= y0:
        return None, method, 0
    mask = np.zeros((y1-y0, x1-x0), np.uint8)
    cv2.fillConvexPoly(mask, np.round(polygon - [x0, y0]).astype(np.int32), 1)
    pixels = image[y0:y1, x0:x1][mask.astype(bool)]
    if not len(pixels):
        return None, method, 0
    return np.median(pixels[:, ::-1], axis=0).tolist(), method, len(pixels)


def overlay(image: np.ndarray, detections: list, destination: Path):
    for d in detections:
        color = (80, 220, 255)
        box = np.round(d['bbox_xyxy_px']).astype(int)
        cv2.rectangle(image, tuple(box[:2]), tuple(box[2:]), color, 2)
        cv2.putText(image, f"{d['detection_id']} {d['detector_score']:.2f}", tuple(box[:2]),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)
        k = np.asarray(d['keypoints_coco17_xyc'])
        for i, j in EDGES:
            if min(k[i, 2], k[j, 2]) >= .3:
                cv2.line(image, tuple(np.round(k[i, :2]).astype(int)),
                         tuple(np.round(k[j, :2]).astype(int)), (20, 255, 30), 2)
        for x, y, c in k:
            if c >= .3:
                cv2.circle(image, (round(x), round(y)), 3, (40, 60, 250), -1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destination), image)


def process_view(video_path: str, output_dir: str, frame_limit: int,
                 threshold: float, stride: int, signature: str, overwrite: bool):
    video, output = Path(video_path), Path(output_dir)
    view = int(video.stem)
    destination = output / f'{view:02d}.jsonl'
    report_path = output / f'{view:02d}_report.json'
    if destination.exists() and report_path.exists() and not overwrite:
        previous = json.loads(report_path.read_text())
        if previous.get('run_signature') == signature and previous.get('output_sha256') == sha256(destination):
            return previous
        raise RuntimeError(f'Existing output differs from requested run: {destination}')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video {video}')
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    target = min(total, frame_limit) if frame_limit > 0 else total
    temporary = destination.with_suffix('.jsonl.partial')
    start = time.perf_counter()
    counts, candidate_counts, elapsed = [], [], []
    written = 0
    with temporary.open('w') as stream:
        for frame_index in range(target):
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f'Decode failed view={view} frame={frame_index}')
            if frame_index % stride:
                continue
            t = time.perf_counter()
            boxes, keypoints, ids, candidates = detect(image, threshold, view)
            detections = []
            for i, box, points in zip(ids, boxes, keypoints):
                rgb, method, n = appearance(image, points, box[:4])
                detections.append(dict(detection_id=i, bbox_xyxy_px=box[:4].tolist(),
                                       detector_score=float(box[4]), keypoints_coco17_xyc=points.tolist(),
                                       appearance_rgb=rgb, appearance_method=method, appearance_pixel_count=n))
            record = dict(view_id=view, frame_index=frame_index, timestamp_sec=frame_index/fps,
                          image_size_wh=[width, height], split=video.parent.name, detections=detections,
                          bbox_candidates=candidates)
            stream.write(json.dumps(record, separators=(',', ':'))+'\n')
            if frame_index in (0, 125, 249):
                overlay(image.copy(), detections, output/'overlays'/f'view{view:02d}_frame{frame_index:04d}.jpg')
            counts.append(len(detections))
            candidate_counts.append(len(candidates))
            elapsed.append(time.perf_counter()-t)
            written += 1
            if written == 1 or written % 10 == 0:
                stream.flush()
            if written % 50 == 0:
                print(json.dumps(dict(view_id=view, completed_frames=written, last_frame=frame_index,
                                      elapsed_sec=round(time.perf_counter()-start, 2))), flush=True)
    cap.release()
    temporary.replace(destination)
    report = dict(view_id=view, source_video=str(video.resolve()), source_sha256=sha256(video),
                  fps=fps, source_frame_count=total, frame_limit=target, stride=stride,
                  processed_frames=written, detections=sum(counts), detection_count_range=[min(counts),max(counts)],
                  bbox_candidates=sum(candidate_counts), rejected_before_pose=sum(candidate_counts)-sum(counts),
                  elapsed_sec=time.perf_counter()-start, inference_sec_mean=float(np.mean(elapsed)),
                  output=str(destination.resolve()), output_sha256=sha256(destination), run_signature=signature)
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(view_id=view, complete=True, processed_frames=written,
                          elapsed_sec=round(report['elapsed_sec'], 2))), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--videos', type=Path, default=ROOT/'data/source/raw/videos')
    parser.add_argument('--output', type=Path, default=ROOT/'data/pose2d')
    parser.add_argument('--model-dir', type=Path, default=ROOT/'data/models')
    parser.add_argument('--court-config',type=Path,help='Optional calibrated court volume ROI before pose inference')
    parser.add_argument('--cameras',type=Path,default=ROOT/'data/source/cameras.json')
    parser.add_argument('--detector', choices=['nano','m'], default='m')
    parser.add_argument('--score-threshold', type=float, default=.25)
    parser.add_argument('--frame-limit', type=int, default=250)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--views', type=int, nargs='*')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--provider', choices=['cpu','coreml','coreml_full'], default='cpu')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.stride < 1 or args.workers < 1 or args.threads < 1:
        parser.error('stride/workers/threads must be positive')
    videos = sorted(args.videos.glob('*/*.mp4'), key=lambda p:int(p.stem))
    if args.views is not None:
        videos = [p for p in videos if int(p.stem) in args.views]
    if not videos or len({p.stem for p in videos}) != len(videos):
        raise RuntimeError('Expected uniquely named camera videos in train/test directories')
    args.output.mkdir(parents=True, exist_ok=True)
    models = [args.model_dir/f'rtmdet-{args.detector}_person.onnx', args.model_dir/'rtmpose-m_body7.onnx']
    metadata = dict(schema_version=1, operation='independent_per_image_person_detection_and_pose',
                    keypoint_names=COCO17, coordinates='original_distorted_video_pixels',
                    detector=f'RTMDet-{args.detector} person official OpenMMLab ONNX', pose='RTMPose-m body7 COCO17',
                    detector_score_threshold=args.score_threshold, nms='baked_in_official_export',
                    image_channels={'detector':'BGR','pose':'RGB'},
                    frame_limit=args.frame_limit, stride=args.stride,
                    model_sha256={p.name:sha256(p) for p in models},
                    model_resolved_paths={p.name:str(p.resolve()) for p in models},
                    script_sha256=sha256(Path(__file__)),
                    versions={p:importlib.metadata.version(p) for p in ['rtmlib','onnxruntime','numpy','opencv-python']},
                    temporal_processing=False, three_dimensional_lifting=False, hole_filling=False,
                    geometric_roi_filtering=bool(args.court_config), tracking=False,
                    execution_provider=args.provider,
                    provider_scope={'cpu':'CPU detector and pose','coreml':'CoreML fixed-shape detector with CPU fallback; CPU pose','coreml_full':'CoreML detector and batch-one pose with CPU fallback; original ONNX model bytes unchanged'}[args.provider],
                    appearance='raw image median RGB diagnostic; no person IDs inferred',
                    holdout_views=[0,10,20,30])
    if args.court_config:
        metadata['court_roi'] = dict(court_sha256=sha256(args.court_config),cameras_sha256=sha256(args.cameras),
                                    minimum_m=[-.5,-8.,-.25],maximum_m=[28.5,8.,1.],
                                    method='Three raw bbox-base rays intersect expanded court volume; no inferred point positions',
                                    rejected_candidates='All retained with bbox, score, and rejection_reason')
    signature = hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()
    metadata['run_signature'] = signature
    (args.output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    jobs = [(str(p),str(args.output),args.frame_limit,args.score_threshold,args.stride,signature,args.overwrite) for p in videos]
    start = time.perf_counter()
    reports = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(args.model_dir),args.detector,args.threads,
                                       str(args.court_config) if args.court_config else None,str(args.cameras),args.provider)) as pool:
        futures = [pool.submit(process_view,*job) for job in jobs]
        for future in as_completed(futures):
            reports.append(future.result())
    summary = dict(**metadata, views=sorted(reports,key=lambda r:r['view_id']),
                   elapsed_sec=time.perf_counter()-start,
                   total_frames=sum(r['processed_frames'] for r in reports),
                   total_detections=sum(r['detections'] for r in reports))
    (args.output/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(complete=True,total_frames=summary['total_frames'],
                          total_detections=summary['total_detections'],elapsed_sec=summary['elapsed_sec'])),flush=True)


if __name__ == '__main__':
    main()
