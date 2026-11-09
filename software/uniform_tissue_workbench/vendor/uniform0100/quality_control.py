"""Descriptive acquisition-coverage evidence, without changing MRI or labels."""
from __future__ import annotations
import math
import numpy as np

def audit_coverage(image,mask,spacing,margin_mm=4.0):
    """Flag foreground near acquired faces; a flag does not prove truncation.

    Intensity transitions compare raw values with a local exterior-plane
    baseline, so positive intensity gain and offset do not change the ratio.
    There is no anatomical completion, smoothing or extrapolation.
    """
    from auto_uniform import validate_grid
    try:
        steps=np.asarray(spacing,dtype=float)
        valid=(steps.shape==(3,) and np.isfinite(steps).all() and np.all(steps>0)
               and not any(isinstance(x,(bool,np.bool_)) for x in np.asarray(spacing,dtype=object).flat))
    except (TypeError,ValueError):valid=False
    if not valid:raise ValueError('Three positive finite spacing values required')
    validate_grid(image,tuple(steps))
    if not isinstance(mask,np.ndarray) or mask.shape!=image.shape or mask.dtype!=np.bool_ or not mask.any():
        raise ValueError('A nonempty boolean mask on the MRI grid is required')
    if isinstance(margin_mm,(bool,np.bool_)) or not isinstance(margin_mm,(int,float,np.integer,np.floating)) or not math.isfinite(margin_mm) or margin_mm<=0:
        raise ValueError('margin_mm must be finite and positive')
    rows=[];flags=[]
    for axis,names in enumerate([('z0','zmax'),('y0','ymax'),('x0','xmax')]):
        counts=mask.sum(axis=tuple(a for a in range(3) if a!=axis));occupied=np.flatnonzero(counts)
        for high,name in enumerate(names):
            k=int(occupied[-1] if high else occupied[0]);distance=(mask.shape[axis]-1-k if high else k)*steps[axis]
            row={'face':name,'axis_zyx':axis,'high_face':bool(high),'nearest_foreground_plane':k,
                 'foreground_distance_from_acquired_face_mm':float(distance),
                 'foreground_voxels_on_terminal_plane':int(counts[k]),'touches_acquired_face':bool(distance==0),
                 'within_review_margin':bool(distance<=margin_mm),'abrupt_near_face_signal_transition':False,
                 'interpretation':'Coverage evidence requiring review; not proof of missing anatomy'}
            outside=k+1 if high else k-1
            if 0<=outside<mask.shape[axis] and distance<=margin_mm and counts[k]>=8:
                terminal=np.take(image,k,axis)[np.take(mask,k,axis)].astype(np.float64)
                exterior=np.take(image,outside,axis).astype(np.float64)
                scale=max(float(np.abs(terminal).max()),float(np.abs(exterior).max()),np.finfo(float).tiny)
                normalized_terminal=terminal/scale;normalized_exterior=exterior/scale
                b=float(np.median(normalized_exterior));i=float(np.percentile(normalized_terminal,90));o=float(np.percentile(normalized_exterior,99.9))
                gap=i-b
                ratio=float(max(0.,o-b)/gap) if gap>np.finfo(float).eps*max(1.,abs(i),abs(b)) else None
                baseline,inside,out=b*scale,i*scale,o*scale
                row.update(terminal_foreground_signal_p90=inside,adjacent_plane_signal_p999=out,
                           adjacent_plane_signal_median=baseline,adjacent_to_terminal_contrast_ratio=ratio)
                row['abrupt_near_face_signal_transition']=bool(ratio is not None and ratio<.1)
            if row['touches_acquired_face'] and 'foreground_reaches_acquisition_face_review_required' not in flags:
                flags.append('foreground_reaches_acquisition_face_review_required')
            if row['abrupt_near_face_signal_transition'] and 'near_face_signal_transition_review_required' not in flags:
                flags.append('near_face_signal_transition_review_required')
            rows.append(row)
    return {'method':'raw_MRI_and_label_acquisition_coverage_audit','margin_mm':float(margin_mm),
            'faces':rows,'flags':flags,'MRI_changed':False,'labels_changed':False,
            'anatomical_coverage_established':False,'signal_ratio_is_probability':False}

def describe_world_faces(audit,axis_codes_xyz):
    opposite={'R':'L','L':'R','A':'P','P':'A','S':'I','I':'S'}
    if len(axis_codes_xyz)!=3 or any(x not in opposite for x in axis_codes_xyz):
        raise ValueError('Three valid anatomical axis codes required')
    result=[]
    for row in audit['faces']:
        direction=axis_codes_xyz[2-row['axis_zyx']]
        result.append(dict(row,world_face=direction if row['high_face'] else opposite[direction]))
    return result
