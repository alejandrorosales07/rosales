"""Create a separate NIfTI proposal from a mask; never overwrite its source."""
from pathlib import Path
import argparse,tempfile
import nibabel as nib
import numpy as np
from deep_recess_repair import propose_repair
from auto_uniform import publish_new_file
from nifti_geometry import check_regular_geometry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.output.exists() or args.output.resolve()==args.input.resolve():parser.error('Choose a new output')
    image=nib.load(args.input)
    if len(image.shape)!=3 or image.header.get_xyzt_units()[0]!='mm':parser.error('3D millimeter mask required')
    try:geometry=check_regular_geometry(image)
    except ValueError as error:parser.error(str(error))
    spacing=np.asarray(geometry['spacing_xyz_mm'])
    raw=np.asarray(image.dataobj)
    if not set(np.unique(raw)).issubset({0,1}):parser.error('Binary 0/1 mask required')
    mask=np.ascontiguousarray(raw.transpose(2,1,0)>0)
    result,info=propose_repair(mask,tuple(spacing[::-1]))
    info['geometry_check']=geometry
    header=image.header.copy();header.set_data_dtype(np.uint8)
    output=nib.Nifti1Image(result.transpose(2,1,0).astype('u1'),image.affine,header)
    q,qc=image.get_qform(coded=True);s,sc=image.get_sform(coded=True)
    output.set_qform(q,int(qc));output.set_sform(s,int(sc))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent,prefix='.uniform_') as d:
        tmp=Path(d)/args.output.name;nib.save(output,tmp);publish_new_file(tmp,args.output.absolute())
    print(info)
    print('Saved a proposal for review. Natural anatomy and MRI artifacts cannot be distinguished by this rule.')


if __name__=='__main__':main()
