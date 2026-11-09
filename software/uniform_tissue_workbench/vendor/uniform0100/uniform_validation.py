"""Agreement with declared human-reviewed labels, using physical boundary voxels.

Distances are nearest boundary-voxel-center distances, not area-weighted
surfel metrics. AI-only drafts are ineligible references. Assisted references
require explicit agreement-only mode. Declarations cannot prove independence.
"""
from pathlib import Path
import argparse,hashlib,json
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def binary(image):
 a=np.asarray(image.dataobj)
 if a.ndim!=3 or not np.isfinite(a).all() or not np.isin(a,[0,1]).all():raise ValueError('Masks must be finite 3D binary 0/1 labels')
 if image.header.get_xyzt_units()[0]!='mm':raise ValueError('Millimeter geometry is required')
 if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3,:3]))<1e-12:raise ValueError('Finite nonsingular geometry is required')
 return a.astype(bool)

def compare_binary_images(prediction,reference,tolerance_mm=1.):
 p,r=binary(prediction),binary(reference)
 if not np.isfinite(tolerance_mm) or tolerance_mm<=0:raise ValueError('Tolerance must be finite and positive')
 if p.shape!=r.shape:raise ValueError('Different shapes; no automatic resampling')
 corners=np.array([[i,j,k] for i in [0,p.shape[0]-1] for j in [0,p.shape[1]-1] for k in [0,p.shape[2]-1]])
 shift=float(np.linalg.norm(nib.affines.apply_affine(prediction.affine,corners)-nib.affines.apply_affine(reference.affine,corners),axis=1).max());limit=min(.01,.01*float(nib.affines.voxel_sizes(reference.affine).min()))
 if shift>limit:raise ValueError('Different physical grids; no automatic resampling')
 if not r.any():raise ValueError('Reference must be nonempty')
 n,m=int(p.sum()),int(r.sum());intersection=int((p&r).sum());result={'dice':2*intersection/(n+m),'jaccard':intersection/int((p|r).sum()),'prediction_voxels':n,'reference_voxels':m,'extra_voxels_relative_to_reference':int((p&~r).sum()),'missing_voxels_relative_to_reference':int((r&~p).sum()),'maximum_grid_corner_displacement_mm':shift,'allowed_grid_corner_displacement_mm':limit,'tolerance_mm':float(tolerance_mm),'distance_definition':'Nearest six-connected boundary-voxel centers in full-affine world coordinates; no area weighting','hausdorff95_definition':'Maximum of the two directed 95th percentiles, equally weighted boundary voxels','anatomical_truth_established':False}
 if n==0:
  result.update(mean_symmetric_surface_voxel_distance_mm=None,hausdorff95_surface_voxel_mm=None,surface_voxel_agreement_at_tolerance=0.,surface_distance_status='undefined for empty prediction');return result
 structure=ndi.generate_binary_structure(3,1);a=nib.affines.apply_affine(prediction.affine,np.argwhere(p&~ndi.binary_erosion(p,structure=structure,border_value=0)));b=nib.affines.apply_affine(reference.affine,np.argwhere(r&~ndi.binary_erosion(r,structure=structure,border_value=0)))
 d=cKDTree(b).query(a,workers=1)[0];e=cKDTree(a).query(b,workers=1)[0]
 result.update(mean_symmetric_surface_voxel_distance_mm=float((d.sum()+e.sum())/(len(d)+len(e))),hausdorff95_surface_voxel_mm=float(max(np.percentile(d,95),np.percentile(e,95))),surface_voxel_agreement_at_tolerance=float(((d<=tolerance_mm).sum()+(e<=tolerance_mm).sum())/(len(d)+len(e))),surface_distance_status='defined');return result

def evaluate_reference(prediction_path,reference_path,manifest_path,allow_assisted_agreement=False,tolerance_mm=1.):
 if Path(prediction_path).resolve()==Path(reference_path).resolve():raise ValueError('Prediction and reference must be distinct files')
 m=json.loads(Path(manifest_path).read_text())
 if m.get('human_review_completed') is not True:raise ValueError('Human review incomplete; AI-only drafts cannot be references')
 kind=m.get('annotation_type')
 if kind not in ['manual_unassisted','manual_assisted']:raise ValueError('Record manual_unassisted or manual_assisted provenance')
 if kind=='manual_assisted' and not allow_assisted_agreement:raise ValueError('Assisted labels require explicit agreement-only mode')
 if not isinstance(m.get('rater_id'),str) or not m['rater_id'].strip():raise ValueError('Rater identity required')
 for key in ['reference_sha256','source_mri_sha256','annotation_protocol_sha256']:
  s=m.get(key)
  if not isinstance(s,str) or len(s)!=64 or any(c not in '0123456789abcdef' for c in s):raise ValueError('Invalid '+key)
 if sha(reference_path)!=m['reference_sha256']:raise ValueError('Reference does not match reviewed manifest')
 result=compare_binary_images(nib.load(prediction_path),nib.load(reference_path),tolerance_mm)
 result.update(schema_version=1,prediction_sha256=sha(prediction_path),**{k:m[k] for k in ['reference_sha256','source_mri_sha256','annotation_protocol_sha256','annotation_type','rater_id']},identical_prediction_and_reference_bytes=sha(prediction_path)==m['reference_sha256'],interpretation='Agreement with assisted human-reviewed annotation; not independent validation' if kind=='manual_assisted' else 'Agreement with declared unassisted manual annotation; rater and image limitations apply');return result

def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('prediction',type=Path);p.add_argument('reference',type=Path);p.add_argument('--reference-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-assisted-agreement',action='store_true');p.add_argument('--tolerance-mm',type=float,default=1.);a=p.parse_args(argv)
 if a.output.exists():p.error('Choose a new output JSON')
 try:
  result=evaluate_reference(a.prediction,a.reference,a.reference_manifest,a.allow_assisted_agreement,a.tolerance_mm);a.output.parent.mkdir(parents=True,exist_ok=True)
  with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
 except (ValueError,OSError,KeyError) as e:p.exit(2,f'Auto Uniform comparison: {e}\n')
 print(result['interpretation']);return 0
if __name__=='__main__':raise SystemExit(main())
