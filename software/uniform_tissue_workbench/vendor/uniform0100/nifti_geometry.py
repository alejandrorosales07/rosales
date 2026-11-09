"""Validate a regular grid while tolerating equivalent coded-header precision.

The selected affine and source voxels are never changed. A non-orthogonal
sform is accepted only when its coded orthogonal qform agrees at all image
corners within both 0.01 mm and 1% of the smallest voxel dimension.
"""
from itertools import product
import numpy as np


def check_regular_geometry(image):
    affine=np.asarray(image.affine,dtype=float)
    if len(image.shape)!=3 or affine.shape!=(4,4) or not np.isfinite(affine).all():
        raise ValueError('A finite three-dimensional image affine is required')
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    if np.any(spacing<=0):raise ValueError('Image spacing must be positive')
    direction=affine[:3,:3]/spacing
    gram=direction.T@direction
    info={'spacing_xyz_mm':spacing.tolist(),'maximum_orthogonality_error':float(np.max(np.abs(gram-np.eye(3)))),
          'source_grid_changed':False,'mode':'regular'}
    if np.allclose(gram,np.eye(3),rtol=0,atol=1e-5):return info
    q,qcode=image.get_qform(coded=True);s,scode=image.get_sform(coded=True)
    if not qcode or not scode or q is None or s is None:
        raise ValueError('Non-orthogonal geometry requires consistent coded qform and sform')
    q=np.asarray(q,dtype=float);s=np.asarray(s,dtype=float)
    if not np.isfinite(q).all() or not np.allclose(s,affine,rtol=0,atol=1e-8):
        raise ValueError('Cannot establish equivalent coded geometry')
    qspacing=np.linalg.norm(q[:3,:3],axis=0)
    if np.any(qspacing<=0):raise ValueError('Invalid coded qform spacing')
    qdirection=q[:3,:3]/qspacing
    if not np.allclose(qdirection.T@qdirection,np.eye(3),rtol=0,atol=1e-5):
        raise ValueError('Coded qform is not a regular grid')
    corners=np.array(list(product(*[(0,n-1) for n in image.shape])),dtype=float)
    selected_world=corners@affine[:3,:3].T+affine[:3,3]
    q_world=corners@q[:3,:3].T+q[:3,3]
    maximum=float(np.linalg.norm(selected_world-q_world,axis=1).max())
    limit=float(min(.01,.01*float(spacing.min())))
    if maximum>limit:
        raise ValueError(f'Sheared or inconsistent coded geometry: corner displacement {maximum:.6g} mm exceeds {limit:.6g} mm')
    info.update({'mode':'near_orthogonal_coded_header','coded_form_maximum_corner_displacement_mm':maximum,
                 'maximum_allowed_corner_displacement_mm':limit})
    return info
