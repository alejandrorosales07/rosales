"""Bounded, MRI-only boundary refinement for experimental Auto Uniform 0.9.

No case identifiers, absolute voxel coordinates, or reference masks are used.
Parameters were selected using two public development cases. This is not an
anatomical classifier or a guarantee of accuracy on unseen scans.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import ndimage as ndi


def refine_boundary(image, mask, spacing, *, cut_fraction=.375, grow_fraction=.35,
                    radius_mm=1.25, maximum_changed_fraction=.02,
                    connection_repair=None, protected_foreground=None):
    if not isinstance(image,np.ndarray) or image.ndim!=3 or image.shape!=mask.shape:
        raise ValueError('MRI and mask must be 3D arrays on the same grid')
    if mask.dtype!=np.bool_ or not mask.any():
        raise ValueError('Expected a nonempty boolean mask')
    if protected_foreground is not None:
        if protected_foreground.shape!=mask.shape or protected_foreground.dtype!=np.bool_ or np.any(protected_foreground&~mask):
            raise ValueError('Protected foreground must be a boolean subset of the existing mask')
    if not np.isfinite(image).all() or len(spacing)!=3 or any(not math.isfinite(float(x)) or x<=0 for x in spacing):
        raise ValueError('Finite MRI values and positive physical spacing are required')
    if not (0<cut_fraction<=1 and 0<grow_fraction<=1 and 0<radius_mm<=3 and 0<maximum_changed_fraction<=.05):
        raise ValueError('Invalid boundary refinement controls')
    info={'enabled':True,'radius_mm':float(radius_mm),'cut_fraction':float(cut_fraction),
          'grow_fraction':float(grow_fraction),'maximum_changed_fraction':maximum_changed_fraction,
          'changed_voxels':0,'added_voxels':0,'removed_voxels':0,'flags':[],
          'scope':'MRI-only bounded refinement; two-case development tuning; human review required'}
    lower=float(np.percentile(image,.05))
    scale=float(np.percentile(image[mask],99.5))-lower
    if not math.isfinite(scale) or scale<=0:
        info['flags'].append('boundary_polish_insufficient_contrast_skipped')
        return mask,info
    normalized=np.asarray((image-lower)/scale,dtype=np.float32)
    inside=ndi.distance_transform_edt(mask,sampling=spacing).astype(np.float32)
    outside=ndi.distance_transform_edt(~mask,sampling=spacing).astype(np.float32)
    shell=(outside>=2)&(outside<=6)
    if np.count_nonzero(shell)<100:
        info['flags'].append('boundary_polish_insufficient_air_skipped')
        return mask,info
    small_sigma=np.array([.5/s for s in spacing])
    sigma=np.array([4./s for s in spacing])
    smooth=ndi.gaussian_filter(normalized,small_sigma,mode='nearest')
    mean=ndi.gaussian_filter(normalized,sigma,mode='nearest')
    occupancy=ndi.gaussian_filter(mask.astype(np.float32),sigma,mode='nearest')
    weight=ndi.gaussian_filter(shell.astype(np.float32),sigma)
    air=ndi.gaussian_filter(np.where(shell,normalized,0),sigma)/np.maximum(weight,1e-5)
    tissue=(mean-(1-occupancy)*air)/np.maximum(occupancy,.05)
    tissue=np.maximum(tissue,air+.03)
    cut_threshold=air+cut_fraction*(tissue-air)
    grow_threshold=air+grow_fraction*(tissue-air)
    cuts=mask&(inside<=radius_mm)&(normalized<cut_threshold)&(smooth<cut_threshold)
    if protected_foreground is not None:
        cuts &= ~protected_foreground
        info['explicitly_protected_foreground_voxels']=int(protected_foreground.sum())
    grows=(~mask)&(outside<=radius_mm)&(normalized>grow_threshold)&(smooth>grow_threshold)
    result=(mask&~cuts)|grows
    # Respect source field-of-view cuts instead of inventing missing anatomy.
    for axis in range(3):
        for edge in [0,-1]:
            sl=[slice(None)]*3;sl[axis]=edge
            if np.any(mask[tuple(sl)]):
                result[tuple(sl)]=mask[tuple(sl)]
    result=ndi.binary_fill_holes(result)
    connectivity=ndi.generate_binary_structure(3,1)
    labels,count=ndi.label(result,structure=connectivity)
    if count>1:
        sizes=np.bincount(labels.ravel());sizes[0]=0
        largest=labels==int(sizes.argmax())
        protected=mask&~cuts
        if np.any(protected&~largest):
            # Restore local cut regions that disconnect supported tissue, using
            # the existing core's repair routine. Never invent an external bridge.
            if connection_repair is None:
                info['flags'].append('boundary_polish_protected_disconnect_skipped')
                return mask,info
            result,repair=connection_repair(mask|result,result,protected)
            info['connection_repair']=repair
            if np.any(protected&~result):
                info['flags'].append('boundary_polish_protected_disconnect_skipped')
                return mask,info
        else:
            result=largest
    if np.any(result&~mask&(outside>radius_mm+1e-5)):
        info['flags'].append('boundary_polish_unsupported_cavity_sealing_skipped')
        return mask,info
    added=int(np.count_nonzero(result&~mask))
    removed=int(np.count_nonzero(mask&~result))
    fraction=(added+removed)/int(mask.sum())
    info['proposed_changed_fraction']=float(fraction)
    if fraction>maximum_changed_fraction:
        info['flags'].append('boundary_polish_large_change_skipped')
        return mask,info
    info.update(changed_voxels=added+removed,added_voxels=added,removed_voxels=removed,
                normalization_lower=lower,normalization_scale=scale)
    if added+removed:
        info['flags'].append('mri_boundary_polished_review_required')
    return result,info
