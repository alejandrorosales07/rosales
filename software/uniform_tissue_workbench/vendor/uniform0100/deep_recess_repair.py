"""Geometry proposal for large signal-void recesses; review required.

This cannot determine whether a recess represents anatomy or an MRI artifact.
It is used only when the filled-envelope policy is explicitly selected.
The supplied Windows launcher selects that policy following the B/B decision.
"""
import numpy as np
from scipy import ndimage as ndi
import math


def propose_repair(mask,spacing,maximum_padded_voxels=256_000_000):
    if not isinstance(mask,np.ndarray) or mask.ndim!=3 or mask.dtype!=np.bool_ or not mask.any():
        raise ValueError('A nonempty 3D boolean mask is required')
    try:
        steps=np.asarray(spacing,dtype=float)
        valid=(steps.shape==(3,) and np.isfinite(steps).all() and np.all(steps>0)
               and not any(isinstance(x,(bool,np.bool_)) for x in np.asarray(spacing,dtype=object).flat))
    except (TypeError,ValueError):valid=False
    if not valid:
        raise ValueError('Positive physical spacing is required')
    if type(maximum_padded_voxels) is not int or maximum_padded_voxels<1:
        raise ValueError('maximum_padded_voxels must be a positive integer')
    radius=8.
    if np.any(steps<radius/maximum_padded_voxels):
        raise ValueError('Physical spacing exceeds the configured distance-workspace budget')
    padding=tuple((int(np.ceil(radius/s))+3,)*2 for s in spacing)
    padded_voxels=math.prod(n+a+b for n,(a,b) in zip(mask.shape,padding))
    if padded_voxels>maximum_padded_voxels:
        raise ValueError('Distance-workspace budget exceeded; raise the explicit budget only with sufficient memory')
    padded=np.pad(mask,padding,mode='edge')
    dilated=ndi.distance_transform_edt(~padded,sampling=steps)<=radius
    closed=ndi.distance_transform_edt(dilated,sampling=steps)>radius
    crop=tuple(slice(a,-b) for a,b in padding)
    adds=closed[crop]&~mask
    labels,count=ndi.label(adds)
    sizes=np.bincount(labels.ravel());boxes=ndi.find_objects(labels)
    chosen=np.zeros_like(mask);regions=[]
    volume_per_voxel=float(np.prod(spacing))
    depth_work_voxels=0;depth_evaluations=0;depth_padding=np.ceil(radius/steps).astype(int)+1
    for label,box in enumerate(boxes,1):
        if box is None:continue
        volume=float(sizes[label]*volume_per_voxel)
        if not 1000<=volume<=10000:continue
        span=np.array([(sl.stop-sl.start)*spacing[a] for a,sl in enumerate(box)])
        if span.min()<12 or span.max()>60:continue
        if any(sl.start==0 or sl.stop==mask.shape[a] for a,sl in enumerate(box)):continue
        region=labels[box]==label
        # Every closing addition is within radius of original foreground.
        # This expanded box contains every possible nearest foreground source.
        neighborhood=tuple(slice(max(0,sl.start-int(depth_padding[a])),min(mask.shape[a],sl.stop+int(depth_padding[a]))) for a,sl in enumerate(box))
        local=mask[neighborhood]
        if not local.any():raise RuntimeError('Closing addition lacks a foreground source within its physical radius')
        distance=ndi.distance_transform_edt(~local,sampling=steps)
        inner=tuple(slice(sl.start-neighborhood[a].start,sl.stop-neighborhood[a].start) for a,sl in enumerate(box))
        depth=float(distance[inner][region].max())
        depth_work_voxels+=int(local.size);depth_evaluations+=1
        if depth<5.5:continue
        chosen[box]|=region
        regions.append({'volume_mm3':volume,'depth_mm':depth,'span_mm':span.tolist(),
                        'bounds_zyx':[[sl.start,sl.stop-1] for sl in box]})
    result=ndi.binary_fill_holes(mask|chosen)
    changed=int(np.count_nonzero(result&~mask))
    info={'scope':'Opt-in geometry proposal; not a detector of anatomical truth',
          'closing_radius_mm':radius,'regions':regions,'added_voxels':changed,
          'requires_review':True,'flags':[],
          'distance_workspace_padded_voxels':padded_voxels,
          'depth_distance_evaluations':depth_evaluations,
          'depth_distance_voxels_processed':depth_work_voxels,
          'depth_method':'Exact local EDT after coarse component tests; unchanged physical rule'}
    if changed/mask.sum()>.005:
        info['flags'].append('deep_recess_proposal_exceeds_budget_skipped')
        info['added_voxels']=0
        return mask,info
    if changed:info['flags'].append('deep_recess_filled_requires_explicit_review')
    return result,info
