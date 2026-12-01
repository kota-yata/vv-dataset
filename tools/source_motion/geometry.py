"""Per-timestamp multi-view geometry. No motion model or body-pose prior."""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import cv2
from scipy.optimize import least_squares

COCO_NAMES = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
              'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
              'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
              'left_knee', 'right_knee', 'left_ankle', 'right_ankle']
COCO_EDGES = [(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),
              (11,13),(13,15),(12,14),(14,16),(0,1),(0,2),(1,3),(2,4)]


@dataclass
class Camera:
    id: int
    K: np.ndarray
    distortion: np.ndarray
    R: np.ndarray
    t: np.ndarray
    record: dict

    @classmethod
    def from_record(cls, r):
        return cls(int(r['camera_id']), np.asarray(r['raw']['K'],dtype=float),
                   np.asarray(r['raw']['distortion_opencv'],dtype=float), np.asarray(r['R'],dtype=float), np.asarray(r['t'],dtype=float), r)

    @property
    def P(self):
        return np.column_stack([self.R, self.t])

    @property
    def center(self):
        return -self.R.T@self.t

    def normalize(self, xy):
        xy = np.asarray(xy, float)
        return cv2.undistortPoints(xy.reshape(-1, 1, 2), self.K, self.distortion).reshape(xy.shape)

    def project(self, xyz, distorted=True):
        xyz = np.asarray(xyz, float)
        if distorted:
            uv, _ = cv2.projectPoints(xyz.reshape(-1,3), cv2.Rodrigues(self.R)[0], self.t, self.K, self.distortion)
            return uv.reshape(*xyz.shape[:-1], 2)
        p = xyz@self.R.T+self.t
        return p[..., :2]/p[..., 2:3]


def linear_triangulate(normalized, projections, weights=None):
    xy, P = np.asarray(normalized), np.asarray(projections)
    rows = (xy[..., None]*P[:, None, 2, :] - P[:, :2, :])
    if weights is not None:
        rows = rows*np.sqrt(np.asarray(weights))[:, None, None]
    _, _, V = np.linalg.svd(rows.reshape(-1, 4), full_matrices=False)
    h = V[-1]
    if abs(h[3]) < 1e-10:
        return np.full(3, np.nan)
    return h[:3]/h[3]


def reprojection_errors(point, normalized, P, focal):
    q = np.einsum('vij,j->vi', P, np.r_[point, 1.])
    uv = q[:, :2]/q[:, 2:3]
    error = np.linalg.norm((uv-normalized)*focal, axis=-1)
    error[q[:, 2] <= 0] = np.inf
    return error


def robust_triangulate(xy_px, scores, cameras, min_views=3, threshold_px=8., min_angle_deg=2., max_pairs=80,
                       min_inlier_fraction=0., ambiguity_distance=None, ambiguity_weight_ratio=.85):
    """RANSAC consensus then image-only weighted least squares, one joint.

    No anthropometric, temporal, floor, contact or velocity objective is used.
    Reprojection is evaluated in undistorted pixel units; output retains views.
    """
    xy_px, scores = np.asarray(xy_px), np.asarray(scores)
    good = np.isfinite(xy_px).all(axis=1) & np.isfinite(scores) & (scores >= .25)
    for i,camera in enumerate(cameras):
        raw=camera.record.get('raw',{})
        if 'width' in raw and 'height' in raw:
            good[i] &= (0<=xy_px[i,0]<raw['width'] and 0<=xy_px[i,1]<raw['height'])
    idx = np.flatnonzero(good)
    empty = dict(valid=False, reason='insufficient_observations', xyz=None, views=[], count=0,available_views=len(idx))
    if len(idx) < min_views:
        return empty
    cams = [cameras[i] for i in idx]
    uv = np.stack([c.normalize(xy_px[i:i+1])[0] for c, i in zip(cams, idx)])
    P = np.stack([c.P for c in cams])
    focal = np.stack([np.diag(c.K)[:2] for c in cams])
    centers = np.stack([c.center for c in cams])
    weights = np.clip(scores[idx], .05, 1.)**2
    pairs = np.array(list(itertools.combinations(range(len(idx)), 2)))
    if len(pairs) > max_pairs:
        # Deterministic coverage across the input camera ordering.
        pairs = pairs[np.linspace(0, len(pairs)-1, max_pairs, dtype=int)]
    # Batched pair DLT is exactly the same frame-local hypotheses as the loop,
    # but avoids thousands of tiny Python/SVD calls per timestamp.
    pair_P = P[pairs]
    rows = uv[pairs, :, None]*pair_P[:, :, None, 2, :] - pair_P[:, :, :2, :]
    rows *= np.sqrt(weights[pairs])[:, :, None, None]
    _, _, V = np.linalg.svd(rows.reshape(-1,4,4), full_matrices=False)
    h = V[:, -1]
    safe = np.abs(h[:,3]) > 1e-10
    hypotheses = h[:, :3]/np.where(safe, h[:,3], np.nan)[:,None]
    rays = hypotheses[:,None]-centers[pairs]
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(np.sum(rays[:,0]*rays[:,1],axis=-1),-1,1)))
    q = np.einsum('vij,pj->pvi', P, np.column_stack([hypotheses,np.ones(len(hypotheses))]))
    with np.errstate(divide='ignore',invalid='ignore'):
        trial_errors = np.linalg.norm((q[:,:,:2]/q[:,:,2:3]-uv[None])*focal[None],axis=-1)
    trial_errors[q[:,:,2]<=0] = np.inf
    masks = trial_errors < threshold_px
    counts = masks.sum(axis=1)
    eligible = np.flatnonzero(safe & (np.minimum(angles,180-angles)>=min_angle_deg) & (counts>=min_views))
    if not len(eligible):
        return {**empty, 'reason':'no_multiview_consensus'}
    weighted_counts = np.sum(masks[eligible]*weights[None],axis=1)
    medians = np.array([np.median(trial_errors[i,masks[i]]) for i in eligible])
    chosen = eligible[np.lexsort((-medians,weighted_counts,counts[eligible]))[-1]]
    x, inside = hypotheses[chosen], masks[chosen]
    for _ in range(3):
        P_fit, target, f, w = P[inside], uv[inside], focal[inside], weights[inside]

        def residual(point):
            q = np.einsum('vij,j->vi', P_fit, np.r_[point, 1.])
            return (((q[:, :2]/q[:, 2:3]-target)*f)*np.sqrt(w[:, None])).ravel()

        fit = least_squares(residual, x, method='lm', max_nfev=25, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        x = fit.x
        errors = reprojection_errors(x, uv, P, focal)
        updated = errors < threshold_px
        if updated.sum() < min_views:
            return {**empty, 'reason':'refit_lost_consensus'}
        if np.array_equal(updated, inside):
            break
        inside = updated
    rays = x-centers[inside]; rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    angles = np.degrees(np.arccos(np.clip(rays@rays.T, -1, 1)))
    if inside.mean()<min_inlier_fraction:
        return {**empty,'reason':'minority_view_consensus','candidate_xyz':x.tolist(),'candidate_views':[cams[i].id for i in np.flatnonzero(inside)]}
    if ambiguity_distance is not None and inside.mean()<.9:
        # Correlated occlusion errors can create two different 3D points with
        # similar image evidence. Do not use a body/motion prior to choose one.
        # Refit competing camera subsets, then mark an unresolved point missing.
        best_weight=float(np.sum(weights[inside]))
        trial_weights=np.sum(masks*weights[None],axis=1)
        alternatives=eligible[np.argsort(trial_weights[eligible])[::-1]]
        seen={inside.tobytes()};tested=0
        for ai in alternatives:
            alt=masks[ai]
            if trial_weights[ai]<ambiguity_weight_ratio*best_weight:break
            signature=alt.tobytes()
            if signature in seen:continue
            seen.add(signature)
            if alt.mean()<min_inlier_fraction:continue
            xa=linear_triangulate(uv[alt],P[alt],weights[alt])
            if not np.isfinite(xa).all():continue
            pa,ta,fa,wa=P[alt],uv[alt],focal[alt],weights[alt]
            def residual_alt(point):
                qa=np.einsum('vij,j->vi',pa,np.r_[point,1.])
                return (((qa[:,:2]/qa[:,2:3]-ta)*fa)*np.sqrt(wa[:,None])).ravel()
            xa=least_squares(residual_alt,xa,method='lm',max_nfev=20).x
            ea=reprojection_errors(xa,uv,P,focal);ia=ea<threshold_px
            if (ia.sum()>=min_views and ia.mean()>=min_inlier_fraction and
                    np.sum(weights[ia])>=ambiguity_weight_ratio*best_weight and
                    np.linalg.norm(xa-x)>ambiguity_distance):
                return {**empty,'reason':'ambiguous_multiview_consensus','candidate_xyz':x.tolist(),
                        'alternative_xyz':xa.tolist(),'candidate_separation':float(np.linalg.norm(xa-x)),
                        'candidate_views':[cams[i].id for i in np.flatnonzero(inside)],
                        'alternative_views':[cams[i].id for i in np.flatnonzero(ia)]}
            tested+=1
            if tested>=12:break
    return dict(valid=True, reason='multiview_observed', xyz=x.tolist(),
                views=[cams[i].id for i in np.flatnonzero(inside)], count=int(inside.sum()),
                available_views=len(idx),inlier_fraction=float(inside.mean()),
                median_reprojection_px=float(np.median(errors[inside])),
                max_reprojection_px=float(np.max(errors[inside])),
                maximum_ray_angle_deg=float(angles.max()),
                rejected_views=[cams[i].id for i in np.flatnonzero(~inside)])


def epipolar_cost(a_xy, b_xy, camera_a, camera_b):
    """Symmetric epipolar distance for corresponding normalized landmarks."""
    R = camera_b.R@camera_a.R.T
    t = camera_b.t-R@camera_a.t
    tx = np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
    E = tx@R
    a = np.concatenate([a_xy, np.ones((*a_xy.shape[:-1],1))], axis=-1)
    b = np.concatenate([b_xy, np.ones((*b_xy.shape[:-1],1))], axis=-1)
    la, lb = b@E, a@E.T
    numerator = np.abs(np.sum(b*lb, axis=-1))
    fa, fb = np.mean(np.diag(camera_a.K)[:2]), np.mean(np.diag(camera_b.K)[:2])
    return .5*numerator*(fa/np.maximum(np.linalg.norm(la[..., :2],axis=-1),1e-12)+
                         fb/np.maximum(np.linalg.norm(lb[..., :2],axis=-1),1e-12))
