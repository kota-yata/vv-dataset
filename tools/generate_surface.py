"""Generate the MPSVV analytic surface layer from published 17-landmark motion."""
import argparse
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

VERTEX = np.dtype([('position', '<f4', 3), ('color', 'u1', 3),
                   ('track_id', '<u2'), ('sample_id', '<u2')])
HEADER = """ply
format binary_little_endian 1.0
element vertex {count}
property float x
property float y
property float z
property uchar red
property uchar green
property uchar blue
property ushort track_id
property ushort sample_id
end_header
"""
UP = np.array([0., 0., 1.])
WHITE = (232, 232, 220)
DARK = (32, 45, 61)
ACCENT = (235, 131, 52)
HAIR = (47, 35, 30)
SKINS = [(175, 117, 83), (209, 158, 117), (140, 91, 70), (219, 172, 135)]
DIGITS = ['111101101101111','010110010010111','111001111100111','111001111001111',
          '101101111001001','111100111001111','111100111101111','111001010010010',
          '111101111101111','111101111001111']


def unit(v, fallback=UP):
    length = np.linalg.norm(v)
    return fallback if length < 1e-8 else v/length


def projected(axis, guide):
    lateral = guide-axis*np.dot(axis, guide)
    if np.linalg.norm(lateral) < 1e-8:
        basis = np.eye(3)[np.argmin(abs(axis))]
        lateral = basis-axis*np.dot(axis, basis)
    return unit(lateral)


@lru_cache(None)
def sphere_samples(n):
    index = np.arange(n)
    h = (index+.5)*2/n-1
    angle = index*(np.pi*(3-np.sqrt(5)))
    r = np.sqrt(1-h*h)
    return np.stack([r*np.cos(angle),r*np.sin(angle),h], axis=1)


@lru_cache(None)
def tube_samples(rings, around):
    t = np.repeat((np.arange(rings)+.5)/rings, around)
    # Stagger neighbouring rings while keeping the sample layout fixed over time.
    angle = 2*np.pi*(np.tile(np.arange(around),rings)+.5*(np.repeat(np.arange(rings),around)%2))/around
    return t, np.cos(angle), np.sin(angle)


def solid(n, color):
    return np.broadcast_to(color,(n,3)).astype(np.uint8,copy=True)


def ellipsoid(center, axes, radii, n, color):
    params = sphere_samples(n)
    xyz = center+(params*radii)@axes
    return xyz, solid(n,color)


def tube(start, end, guide, profile, rings, around, color):
    d = end-start
    axis = unit(d)
    lateral = projected(axis,guide)
    front = np.cross(axis,lateral)
    t,ca,sa = tube_samples(rings,around)
    profile = np.asarray(profile)
    width = np.interp(t,profile[:,0],profile[:,1])
    depth = np.interp(t,profile[:,0],profile[:,2])
    xyz = start+t[:,None]*d+(width*ca)[:,None]*lateral+(depth*sa)[:,None]*front
    return xyz,solid(len(xyz),color)


def number_mark(rgb, u, v, track, mark):
    digits = str(track)
    w = 4*len(digits)-1
    col = np.floor((u+.5)*w).astype(int)
    row = np.floor((.5-v)*5).astype(int)
    for i,digit in enumerate(digits):
        c = col-4*i
        valid = (row>=0)&(row<5)&(c>=0)&(c<3)
        selected = np.flatnonzero(valid)
        painted = np.frombuffer(DIGITS[int(digit)].encode(),np.uint8)[row[valid]*3+c[valid]]==49
        rgb[selected[painted]] = mark


def athlete(j, track, width, dark):
    skin=SKINS[(track-1)%len(SKINS)]
    kit,mark=(DARK,WHITE) if dark else (WHITE,DARK)
    midhip=(j[11]+j[12])/2
    shoulder=(j[5]+j[6])/2
    up=unit(shoulder-midhip)
    left=projected(up,j[5]-j[6])
    front=np.cross(up,left)
    axes=np.stack([left,front,up])
    parts=[]
    scale=width/.38
    torso=[(0,.44,.29),(.18,.45,.29),(.43,.43,.29),(.74,.50,.32),(.93,.48,.27),(1,.26,.20)]
    profile=[(t,w*width,d*width) for t,w,d in torso]
    body,colors=tube(midhip-.08*scale*up,shoulder+.045*scale*up,left,profile,36,64,kit)
    t,ca,sa=tube_samples(36,64)
    colors[(t<.05)|(np.abs(ca)>.985)] = ACCENT
    colors[(t>.94)&(abs(ca)<.68)] = skin
    original=colors.copy()
    number_mark(colors,ca/.95,(t-.65)/.26,track,mark)
    colors[abs(sa)<.7] = original[abs(sa)<.7]
    parts.append((body,colors))
    ears=(j[3]+j[4])/2
    head,colors=ellipsoid(ears+.004*scale*up, axes, np.array([.082,.092,.115])*scale,768,skin)
    local=sphere_samples(768)
    colors[local[:,2]>.45+.23*local[:,1]] = HAIR
    parts.append((head,colors))
    parts.append(ellipsoid((ears+shoulder)/2,axes,np.array([.059,.059,.087])*scale,160,skin))
    parts.append(ellipsoid(j[0],axes,np.array([.018,.022,.023])*scale,64,skin))
    for side in range(2):
        sh,el,wr=j[5+side],j[7+side],j[9+side]
        hip,kn,an=j[11+side],j[13+side],j[15+side]
        # Surface primitives are joined by overlap; each limb follows the observed endpoints.
        for a,b,r1,r2,clr in [(sh,el,.069,.047,skin),(el,wr,.050,.030,skin),
                               (hip,kn,.096,.056,skin),(kn,an,.060,.034,skin)]:
            profile=[(0,.88*r1,.88*r1),(.25,r1,r1),(.55,.73*r1+.27*r2,.73*r1+.27*r2),(1,r2,r2)]
            parts.append(tube(a,b,left,[(t,w*scale,d*scale) for t,w,d in profile],16,24,clr))
        for center,r,clr,n in [(sh,.071,skin,144),(el,.047,skin,96),(kn,.056,skin,128)]:
            parts.append(ellipsoid(center,axes,np.full(3,r*scale),n,clr))
        forearm=unit(wr-el,-up)
        handleft=projected(forearm,left)
        parts.append(ellipsoid(wr+.046*scale*forearm,np.stack([handleft,np.cross(forearm,handleft),forearm]),
                               np.array([.037,.025,.075])*scale,192,skin))
        thigh=kn-hip
        shorts,colors=tube(hip-.11*unit(thigh)*scale,hip+.6*thigh,left,
                           [(0,.113*scale,.111*scale),(.65,.108*scale,.110*scale),(1,.093*scale,.094*scale)],
                           16,32,kit)
        colors[tube_samples(16,32)[0]>.91]=ACCENT
        parts.append((shorts,colors))
        parts.append(tube(an,an+.24*(kn-an),left,[(0,.038*scale,.038*scale),(1,.052*scale,.052*scale)],
                          7,24,WHITE))
        foot,colors=ellipsoid(an+scale*(.062*front-.034*UP),axes,np.array([.055,.129,.049])*scale,256,mark)
        colors[sphere_samples(256)[:,2]<-.32]=ACCENT
        parts.append((foot,colors))
    return vertices(*[np.concatenate(a) for a in zip(*parts)], track)


def basketball(center):
    samples=sphere_samples(1536)
    rgb=solid(len(samples),(222,111,39))
    x,y,z=samples.T
    seam=(abs(x)<.024)|(abs(y)<.024)|(abs(z)<.024)|(abs(abs(z)-.53-.18*x)<.018)
    rgb[seam]=(57,40,34)
    return vertices(np.asarray(center)+.12*samples,rgb,0)


def vertices(xyz,rgb,track):
    result=np.empty(len(xyz),VERTEX)
    result['position']=xyz
    result['color']=rgb
    result['track_id']=track
    result['sample_id']=np.arange(len(xyz))
    return result


def thin(points, pitch):
    xyz=points['position'].astype(np.float64)
    cells=np.floor(xyz/pitch).astype(np.int64)
    distance=((xyz-(cells+.5)*pitch)**2).sum(axis=1)
    # Sort by cell, squared distance to its centre, then original ordinal.
    idx=np.lexsort((np.arange(len(xyz)),distance,cells[:,2],cells[:,1],cells[:,0]))
    order=cells[idx]
    chosen=idx[np.r_[True,np.any(order[1:]!=order[:-1],axis=1)]]
    return points[np.sort(chosen)]


def complete(person):
    joints=person['landmarks_m']
    return len(joints)==17 and all(j is not None and len(j)==3 and all(v is not None for v in j) for j in joints)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motion",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--voxel-mm",type=float,default=0,help="Optional cubic cell width (mm); zero writes every native sample")
    parser.add_argument("--frames",default=":",help="Half-open frame slice START:STOP, e.g. 0:1")
    args=parser.parse_args()
    if not np.isfinite(args.voxel_mm) or args.voxel_mm<0:parser.error("Invalid voxel pitch")
    bounds=args.frames.split(':')
    if len(bounds)!=2:parser.error("Use START:STOP")
    with gzip.open(args.motion,'rt') as handle:
        frames=[json.loads(line) for line in handle]
    ids=sorted({p['id'] for f in frames for p in f['players']})
    widths={}
    for track in ids:
        spans=[np.linalg.norm(np.subtract(p['landmarks_m'][5],p['landmarks_m'][6])) for f in frames
               for p in f['players'] if p['id']==track and complete(p)]
        if spans: widths[track]=float(np.clip(np.median(spans),.30,.50))
    args.out.mkdir(parents=True,exist_ok=True)
    stats=[]
    for f in frames[slice(*(int(v) if v else None for v in bounds))]:
        bodies=[]
        visible=[]
        for p in sorted(f['players'],key=lambda p:p['id']):
            if complete(p):
                tid=p['id']
                bodies.append(athlete(np.asarray(p['landmarks_m']),tid,widths[tid],ids.index(tid)%2==0))
                visible.append(tid)
        if f['ball_m'] is not None:
            bodies.append(basketball(f['ball_m']))
        points=np.concatenate(bodies) if bodies else np.empty(0,VERTEX)
        native=len(points)
        if args.voxel_mm and native:points=thin(points,args.voxel_mm/1000)
        payload=HEADER.format(count=len(points)).encode()+points.tobytes()
        filename=f"frame_{f['frame']:06d}.ply"
        (args.out/filename).write_bytes(payload)
        stats.append(dict(frame=f['frame'],time_s=f['seconds'],players=visible,ball=f['ball_m'] is not None,
                          native_points=native,points=len(points),bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest()))
    manifest=dict(format_version=1,fps=25,landmarks_sha256=hashlib.sha256(args.motion.read_bytes()).hexdigest(),
                  units='metres',voxel_mm=args.voxel_mm,shoulder_width_m=widths,frames=stats)
    (args.out/'frames.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f"{args.out}: {len(stats)} frames, {sum(f['points'] for f in stats):,} points",flush=True)


if __name__=='__main__':
    main()
