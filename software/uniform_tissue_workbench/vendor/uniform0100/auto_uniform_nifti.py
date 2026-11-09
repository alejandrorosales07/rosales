#!/usr/bin/env python3
"""Generate a native-grid Uniform candidate from a single-file T1 NIfTI."""
from pathlib import Path
import argparse,dataclasses,hashlib,json,platform,tempfile,time
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import auto_uniform as au
from nifti_geometry import check_regular_geometry
from quality_control import describe_world_faces

ADAPTER_VERSION='canonical-native-grid-2'


def branch_boundary_context(process_affine):
    """Protect nonlateral acquired faces; ambiguous orientation protects all.

    Only coded, checked NIfTI geometry can justify the lateral-face exception.
    Core/SIP array callers retain all six faces unless they supply context.
    Broad truncation protection always remains active on every axis.
    """
    affine=np.asarray(process_affine,dtype=np.float64)
    if affine.shape!=(4,4) or not np.isfinite(affine).all():
        raise ValueError('A finite 4x4 processing affine is required')
    steps=np.linalg.norm(affine[:3,:3],axis=0)
    if np.any(steps<=0):raise ValueError('Processing affine has a zero-length axis')
    cosines=np.abs(affine[0,:3]/steps)
    lateral=int(np.argmax(cosines))
    confident=bool(cosines[lateral]>=.9)
    axes=tuple(sorted(2-axis for axis in range(3) if not confident or axis!=lateral))
    return {'protected_axes_zyx':list(axes),'lateral_axis_xyz':lateral if confident else None,
            'maximum_lateral_direction_cosine':float(cosines[lateral]),
            'minimum_lateral_direction_cosine':.9,
            'policy':'All acquired faces protected except a clearly identified lateral axis; all broad cut caps protected'}


def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def coded_forms_equal(left,right):
    for name in ['qform','sform']:
        a,c=getattr(left,'get_'+name)(coded=True);b,d=getattr(right,'get_'+name)(coded=True)
        if int(c)!=int(d) or ((a is None)!=(b is None)) or (a is not None and not np.array_equal(a,b)):return False
    return True


def generate_from_nifti(input_path,output_path,settings=None,processing_orientation='canonical',qc_path=None,progress=None):
    """Generate without resampling, preserve native grid, and refuse overwrites.

    QC is opt-in. A late QC publication failure explicitly reports the valid
    retained mask; publication of two files is not an atomic transaction.
    """
    source,destination=Path(input_path).resolve(),Path(output_path).absolute()
    qc=None if qc_path is None else Path(qc_path).absolute()
    if source==destination.resolve() or destination.exists():raise ValueError('Choose a new output distinct from the source')
    if not str(destination).lower().endswith(('.nii','.nii.gz')):raise ValueError('Output must end in .nii or .nii.gz')
    if processing_orientation not in ['canonical','native']:raise ValueError('Invalid processing orientation')
    if qc is not None and (qc.exists() or qc.resolve() in [source,destination.resolve()]):raise ValueError('Choose a new QC path distinct from input and output')
    settings=au.Settings(mask_policy='filled-envelope') if settings is None else settings
    started=time.perf_counter();source_sha=sha256(source);image=nib.load(source)
    if not isinstance(image,(nib.Nifti1Image,nib.Nifti2Image)):raise ValueError('Input must be a single-file NIfTI-1 or NIfTI-2')
    if len(image.shape)!=3 or image.header.get_xyzt_units()[0]!='mm':raise ValueError('Input must be 3D with millimeter units')
    if not int(image.header['qform_code']) and not int(image.header['sform_code']):raise ValueError('Explicit coded geometry is required')
    geometry=check_regular_geometry(image)
    dtype=np.float64 if image.get_data_dtype().itemsize>=8 or abs(getattr(image.dataobj,'inter',0) or 0)>1e6 else np.float32
    native=image.get_fdata(dtype=dtype)
    if processing_orientation=='canonical':
        transform=nib.orientations.ornt_transform(nib.orientations.io_orientation(image.affine),nib.orientations.axcodes2ornt(('R','A','S')))
        data=nib.orientations.apply_orientation(native,transform)
        process_affine=image.affine@nib.orientations.inv_ornt_aff(transform,image.shape)
        inverse=nib.orientations.ornt_transform(nib.orientations.axcodes2ornt(('R','A','S')),nib.orientations.io_orientation(image.affine))
    else:data=native;process_affine=image.affine;transform=None;inverse=None
    spacing=nib.affines.voxel_sizes(process_affine)
    generation_started=time.perf_counter()
    boundary_context=branch_boundary_context(process_affine) if settings.weak_branch_cleanup else None
    extra={} if boundary_context is None else {'branch_cut_face_axes':tuple(boundary_context['protected_axes_zyx'])}
    mask,details=au.generate_mask(np.ascontiguousarray(data.transpose(2,1,0)),tuple(spacing[::-1]),settings,progress=progress,**extra)
    generation_seconds=time.perf_counter()-generation_started
    severe={'unusual_volume_fraction','large_volume_increase_during_filling','large_disconnected_foreground_removed','substantial_final_boundary_change'}
    failed=sorted(severe.intersection(details['flags']))
    if failed:raise ValueError('Mask rejected by plausibility checks: '+', '.join(failed))
    values=mask.transpose(2,1,0)
    if inverse is not None:values=nib.orientations.apply_orientation(values,inverse)
    values=np.ascontiguousarray(values,dtype=np.uint8)
    components=ndi.label(values,structure=ndi.generate_binary_structure(3,1))[1]
    cavities=int(np.count_nonzero(ndi.binary_fill_holes(values)&~values.astype(bool)))
    if components!=1 or cavities:raise ValueError('Output must have one connected component and zero enclosed 3D cavities')
    header=image.header.copy();header.set_data_dtype(np.uint8);header.set_slope_inter(1,0);header.set_intent('label');header['cal_min']=0;header['cal_max']=1;header['descrip']=b'Auto Uniform candidate; anatomical review required'
    result=image.__class__(values,image.affine,header)
    for name in ['qform','sform']:
        affine,code=getattr(image,'get_'+name)(coded=True);getattr(result,'set_'+name)(affine,int(code))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.uniform_',dir=destination.parent) as temp:
        staged=Path(temp)/destination.name;nib.save(result,staged);check=nib.load(staged)
        if check.__class__ is not image.__class__ or not np.array_equal(check.affine,image.affine) or not coded_forms_equal(check,image) or not np.array_equal(np.asarray(check.dataobj),values):raise ValueError('Exact NIfTI class/grid/forms/label round-trip verification failed')
        del check
        record={'schema_version':1,'software_version':au.VERSION,'adapter_version':ADAPTER_VERSION,'input_sha256':source_sha,'output_sha256':sha256(staged),'processing_orientation':processing_orientation,'processing_axis_codes':list(nib.aff2axcodes(process_affine)),'array_reordering_without_resampling':True,'settings':dataclasses.asdict(settings),'input_shape':list(image.shape),'output_shape':list(values.shape),'input_image_class':image.__class__.__name__,'source_grid_preserved_exactly':True,'coded_forms_preserved_exactly':True,'foreground_voxels':int(values.sum()),'foreground_volume_ml':float(values.sum()*abs(np.linalg.det(image.affine[:3,:3]))/1000),'components':components,'enclosed_cavity_voxels':cavities,'structural_checks_passed':True,'independent_anatomical_accuracy_measured':False,'generation_seconds':generation_seconds,'total_seconds_before_publication':time.perf_counter()-started,'geometry_check':geometry,'flags':details['flags'],'stage_details':details,'python':platform.python_version(),'numpy':np.__version__,'nibabel':nib.__version__}
        record['weak_branch_acquisition_boundary_context']=boundary_context
        record['acquisition_world_faces']=describe_world_faces(details['acquisition_coverage'],nib.aff2axcodes(process_affine))
        staged_qc=None
        if qc is not None:
            staged_qc=Path(temp)/'qc.json';staged_qc.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        if sha256(source)!=source_sha:raise ValueError('Source file changed during generation; output not published')
        au.publish_new_file(staged,destination)
        if qc is not None:
            try:qc.parent.mkdir(parents=True,exist_ok=True);au.publish_new_file(staged_qc,qc)
            except OSError as error:raise RuntimeError(f'Valid mask retained at {destination}; QC report publication failed: {error}') from error
    return record


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--version',action='version',version=au.VERSION)
    parser.add_argument('input',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--mask-policy',choices=['mri-boundary','filled-envelope'],default='filled-envelope');parser.add_argument('--no-boundary-polish',action='store_true');parser.add_argument('--processing-orientation',choices=['canonical','native'],default='canonical');parser.add_argument('--qc-json',type=Path)
    branches=parser.add_mutually_exclusive_group()
    branches.add_argument('--weak-branch-cleanup',dest='weak_branch_cleanup',action='store_true',help='Enable bounded low-signal branch cleanup (default); inspect edits')
    branches.add_argument('--no-weak-branch-cleanup',dest='weak_branch_cleanup',action='store_false',help='Disable branch cleanup for comparison')
    parser.set_defaults(weak_branch_cleanup=True)
    parser.add_argument('--no-smoothing',action='store_true',default=True,help='No Gaussian-dependent stages; enabled by default')
    args=parser.parse_args(argv)
    try:r=generate_from_nifti(args.input,args.output,au.Settings(mask_policy=args.mask_policy,weak_branch_cleanup=args.weak_branch_cleanup),args.processing_orientation,args.qc_json,progress=lambda s:print(s,flush=True))
    except (ValueError,OSError,RuntimeError) as error:parser.exit(2,f'Auto Uniform: {error}\n')
    print(f'Saved {args.output}; {r["generation_seconds"]:.2f} s generation. Anatomical review required.');print('Review flags:',', '.join(r['flags']) or 'none');return 0


if __name__=='__main__':raise SystemExit(main())
