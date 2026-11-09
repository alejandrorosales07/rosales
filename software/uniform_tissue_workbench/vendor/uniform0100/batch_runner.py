"""Recoverable NIfTI MRI batches with immutable sources and verified resume."""
from __future__ import annotations
from pathlib import Path
import argparse,concurrent.futures,csv,dataclasses,datetime,hashlib,html,json,math,multiprocessing,os,re,tempfile,time
import nibabel as nib
import numpy as np
import auto_uniform as au
from auto_uniform_nifti import generate_from_nifti

RUNTIME_MODULES=('auto_uniform.py','auto_uniform_nifti.py','surface_branches.py','branch_roots.py',
 'nifti_geometry.py','mri_boundary_refinement.py','deep_recess_repair.py',
 'propose_deep_recess_repair.py','uniform_validation.py','quality_control.py','batch_runner.py')
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024**2),b''):digest.update(chunk)
    return digest.hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def fingerprint():
    folder=Path(__file__).resolve().parent
    return hashlib.sha256(json.dumps({n:sha(folder/n) for n in RUNTIME_MODULES},sort_keys=True).encode()).hexdigest()
IMPORTED_FINGERPRINT=fingerprint()
def atomic_text(path,text):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.batch-stage-',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='') as stream:stream.write(text);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:Path(name).unlink(missing_ok=True)
def save_json(path,value):atomic_text(path,json.dumps(value,indent=2,allow_nan=False)+'\n')
def discover(source,output):
    source=Path(source).resolve();output=Path(output).resolve();root=source if source.is_dir() else source.parent
    if not source.exists():raise ValueError('Input does not exist')
    candidates=[source] if source.is_file() else sorted(source.rglob('*'),key=lambda p:p.as_posix().casefold())
    rows=[];skipped=[]
    for p in candidates:
        if not p.is_file() or not p.name.lower().endswith(('.nii','.nii.gz')):continue
        resolved=p.resolve();relative=p.relative_to(root).as_posix()
        if not resolved.is_relative_to(root) or resolved.is_relative_to(output):
            skipped.append({'input':relative,'reason':'outside selected tree or inside output tree'});continue
        try:
            image=nib.load(p)
            description=bytes(image.header['descrip']).split(b'\0',1)[0].decode('utf-8','replace')
            if int(image.header['intent_code'])==1002 or description.startswith('Auto Uniform candidate'):
                skipped.append({'input':relative,'reason':'generated/binary label volume; original MRI required'});continue
            shape=tuple(int(n) for n in image.shape)
            if len(shape)!=3:raise ValueError('Expected a 3D volume')
            header_error=None;voxels=math.prod(shape)
        except Exception as error:header_error=type(error).__name__+': '+str(error);voxels=0;shape=None
        case_id=hashlib.sha256(relative.encode()).hexdigest()[:12]
        stem=p.name[:-7] if p.name.lower().endswith('.nii.gz') else p.stem
        slug=re.sub(r'[^A-Za-z0-9._-]+','_',stem).strip('._')[:60] or 'case'
        case_dir='cases/'+slug+'_'+case_id
        rows.append({'case_id':case_id,'input':relative,'source_path':str(resolved),'source_sha256':sha(resolved),
                     'shape':shape,'voxels':voxels,'header_error':header_error,
                     'mask_file':case_dir+'/mask.nii.gz','qc_file':case_dir+'/qc.json','status':'planned'})
    if not rows:raise ValueError('No original NIfTI MRI inputs found')
    if len({r['mask_file'].casefold() for r in rows})!=len(rows):raise ValueError('Case output collision')
    return rows,skipped
def memory_budget_bytes(explicit_gib=None):
    if explicit_gib is not None:
        if isinstance(explicit_gib,bool) or not math.isfinite(explicit_gib) or explicit_gib<=0:raise ValueError('Memory budget must be finite and positive')
        return int(explicit_gib*1024**3)
    limits=[]
    try:limits.append(int(os.sysconf('SC_PHYS_PAGES'))*int(os.sysconf('SC_PAGE_SIZE')))
    except (ValueError,OSError,AttributeError):pass
    for n in ['/sys/fs/cgroup/memory.max','/sys/fs/cgroup/memory/memory.limit_in_bytes']:
        try:
            value=Path(n).read_text().strip()
            if value!='max' and 0<int(value)<2**60:limits.append(int(value))
        except (ValueError,OSError):pass
    if os.name=='nt':
        try:
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['totalPhys','availPhys','totalPage','availPage','totalVirtual','availVirtual','availExtended']]
            status=MemoryStatus();status.length=ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):limits.append(int(status.availPhys))
        except (AttributeError,OSError):pass
    return int(.65*min(limits or [4*1024**3]))
def process_case(task,output,settings,orientation,expected_fingerprint):
    row=dict(task);started=time.perf_counter();row['started_utc']=utc();out=Path(output)
    mask=out/row['mask_file'];qc=out/row['qc_file']
    try:
        if fingerprint()!=expected_fingerprint:raise ValueError('Generator files changed after batch planning; restart with a fresh process')
        if sha(row['source_path'])!=row['source_sha256']:raise ValueError('MRI changed after batch planning')
        if row['header_error']:raise ValueError(row['header_error'])
        if mask.exists() or qc.exists():raise FileExistsError('Existing output is not eligible for overwrite')
        record=generate_from_nifti(row['source_path'],mask,au.Settings(**settings),orientation,qc)
        if fingerprint()!=expected_fingerprint:raise ValueError('Generator files changed during generation; retained output requires review')
        if sha(row['source_path'])!=row['source_sha256']:raise ValueError('MRI source changed during batch')
        row.update(status='generated',runtime_fingerprint=expected_fingerprint,mask_sha256=sha(mask),qc_sha256=sha(qc),
            foreground_voxels=record['foreground_voxels'],QC_flags=record['flags'],generation_seconds=record['generation_seconds'])
    except Exception as error:
        row.update(status='partial_requires_review' if mask.exists() or qc.exists() else 'failed',
                   error_type=type(error).__name__,error=str(error))
        if mask.exists():row['retained_mask_sha256']=sha(mask)
    row['wall_seconds']=time.perf_counter()-started;row['finished_utc']=utc()
    return row
def csv_text(value):
    text=str(value)
    return "'"+text if text[:1] in ['\t','\r','\n'] or text.lstrip().startswith(('=','+','-','@')) else text
def safe_report_link(value):
    from pathlib import PurePosixPath
    if not isinstance(value,str) or not value.startswith('cases/') or ':' in value or '\\' in value:return None
    path=PurePosixPath(value)
    return value if not path.is_absolute() and '..' not in path.parts else None
def render_reports(output,manifest):
    import io
    stream=io.StringIO(newline='');writer=csv.writer(stream)
    writer.writerow(['input','status','mask','qc','foreground_voxels','generation_seconds','review_flags','error'])
    for row in manifest['tasks']:
        writer.writerow([csv_text(row.get(k,'')) for k in ['input','status','mask_file','qc_file','foreground_voxels','generation_seconds']]+[csv_text('; '.join(row.get('QC_flags',[]))),csv_text(row.get('error',''))])
    atomic_text(Path(output)/'batch_summary.csv',stream.getvalue())
    rows=[]
    for row in manifest['tasks']:
        generated=row['status']=='generated';status='Generated; review required' if generated else row['status'].replace('_',' ')
        mask_link,qc_link=safe_report_link(row.get('mask_file')),safe_report_link(row.get('qc_file'))
        links=(' <a href="'+html.escape(mask_link,quote=True)+'">Mask</a> · <a href="'+html.escape(qc_link,quote=True)+'">QC</a>') if generated and mask_link and qc_link else ''
        detail='; '.join(row.get('QC_flags',[])) or row.get('error','')
        rows.append('<tr><td>'+html.escape(row['input'])+'</td><td>'+html.escape(status)+'</td><td>'+str(row.get('foreground_voxels',''))+'</td><td>'+links+'</td><td>'+html.escape(detail)+'</td></tr>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Auto Uniform batch review</title><style>body{font:16px system-ui,sans-serif;line-height:1.5;background:#f3f6fa;color:#172b3a;margin:0}main{max-width:1200px;margin:40px auto;padding:28px;background:white;border-radius:12px}h1{margin-top:0}table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;vertical-align:top;padding:12px;border-bottom:1px solid #dce4ec;overflow-wrap:anywhere}th{background:#eaf2f7}a{color:#006f86}.note{padding:16px;background:#edf7fa;border-left:4px solid #008698}small{color:#526473}</style><main><h1>Auto Uniform batch review</h1><p class="note">Masks contain the filled head foreground. Smoothing is off. Generated files still require anatomical review; successful processing does not establish anatomical accuracy.</p>'''
    page+='<p><strong>'+str(sum(r['status']=='generated' for r in manifest['tasks']))+' of '+str(len(manifest['tasks']))+'</strong> MRI files generated. Open the mask with its original MRI in 3D Slicer. Review coverage and edited boundaries in each QC file.</p>'
    page+='<table><thead><tr><th>Source MRI</th><th>Result</th><th>Foreground voxels</th><th>Files</th><th>Review details</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table><p><a href="batch_summary.csv">CSV summary</a> · <a href="batch_manifest.json">Provenance and run record</a></p><small>Auto Uniform '+html.escape(manifest['software_version'])+'</small></main></html>'
    atomic_text(Path(output)/'batch_report.html',page)
def run_batch(source,output=None,workers=1,resume=False,orientation='canonical',mask_policy='filled-envelope',memory_budget_gib=None):
    if type(workers) is not int or workers not in (1,2):raise ValueError('Use one or two workers')
    if not isinstance(resume,bool) or orientation not in ('canonical','native'):raise ValueError('Invalid resume or orientation')
    source=Path(source).resolve()
    if not source.exists():raise ValueError('Input does not exist')
    if output is None:
        if resume:raise ValueError('Resume requires an existing output directory')
        for index in range(1,10000):
            candidate=Path.cwd()/('Auto_Uniform_results'+('' if index==1 else '_'+str(index).zfill(3)))
            try:candidate.mkdir();output=candidate;break
            except FileExistsError:continue
        if output is None:raise ValueError('No fresh output directory available')
    output=Path(output).resolve();record_path=output/'batch_manifest.json'
    if output==source or (source.is_file() and output==source.parent):raise ValueError('Use a separate output directory')
    settings=dataclasses.asdict(au.Settings(mask_policy=mask_policy));identity=fingerprint()
    if identity!=IMPORTED_FINGERPRINT:raise ValueError('Generator files changed since import; restart Python before running a batch')
    tasks,skipped=discover(source,output);budget=memory_budget_bytes(memory_budget_gib)
    estimate=max(int(r['voxels'])*160+64*1024**2 for r in tasks)
    if estimate>budget:raise ValueError('Conservative memory estimate exceeds batch budget; provide a suitable explicit --memory-budget-gib or a machine with more memory')
    effective=min(workers,max(1,budget//estimate));resumed=0
    if resume:
        if not record_path.is_file():raise ValueError('Resume requires a matching batch manifest')
        manifest=json.loads(record_path.read_text());previous={r['case_id']:r for r in manifest['tasks']}
        if manifest.get('runtime_fingerprint')!=identity or manifest.get('settings')!=settings or manifest.get('orientation')!=orientation or manifest.get('source')!=str(source):raise ValueError('Generator, settings or input changed; choose a fresh output directory')
        if set(previous)!=set(r['case_id'] for r in tasks):raise ValueError('Input file set changed; choose a fresh output directory')
        for index,row in enumerate(tasks):
            old=previous[row['case_id']]
            if any(old.get(k)!=row[k] for k in ['case_id','input','source_path','mask_file','qc_file']):raise ValueError('Manifest source or output paths changed; existing files preserved')
            if old['source_sha256']!=row['source_sha256']:raise ValueError('Input changed since original batch; existing outputs preserved')
            mask,qc=output/row['mask_file'],output/row['qc_file']
            if old['status']=='generated':
                if not mask.is_file() or not qc.is_file() or sha(mask)!=old.get('mask_sha256') or sha(qc)!=old.get('qc_sha256'):raise ValueError('Completed output changed or is missing; existing files preserved')
                tasks[index]=dict(old,resume_verified=True);resumed+=1
            elif mask.exists() or qc.exists():raise ValueError('Partial output requires review; resume will not overwrite it')
    else:
        if record_path.exists() or (output.exists() and any(output.iterdir())):raise ValueError('Choose a fresh empty output directory or explicitly resume the recorded batch')
        output.mkdir(parents=True,exist_ok=True)
        manifest={'schema_version':1,'created_utc':utc(),'software_version':au.VERSION,'source':str(source),'runtime_fingerprint':identity,'settings':settings,'orientation':orientation}
    manifest.update(tasks=tasks,skipped_inputs=skipped,status='running',requested_workers=workers,effective_workers=effective,
        memory_budget_bytes=budget,estimated_peak_bytes_per_job=estimate,memory_estimate_is_hard_limit=False,resume_verified_skip_count=resumed)
    save_json(record_path,manifest)
    pending=[(i,r) for i,r in enumerate(tasks) if r['status']!='generated']
    def accept(index,row):
        tasks[index]=row;manifest['tasks']=tasks;save_json(record_path,manifest)
    if effective==1:
        for i,row in pending:accept(i,process_case(row,str(output),settings,orientation,identity))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=effective,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures={pool.submit(process_case,row,str(output),settings,orientation,identity):i for i,row in pending}
            for future in concurrent.futures.as_completed(futures):
                i=futures[future]
                try:row=future.result()
                except Exception as error:row=dict(tasks[i],status='failed',error_type=type(error).__name__,error=str(error))
                accept(i,row)
    manifest.update(status='completed' if all(r['status']=='generated' for r in tasks) else 'completed_with_errors',finished_utc=utc(),anatomical_accuracy_established=False)
    save_json(record_path,manifest);render_reports(output,manifest)
    return manifest,output
def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('input',type=Path);parser.add_argument('output',nargs='?',type=Path)
    parser.add_argument('--workers',type=int,choices=[1,2],default=1);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--processing-orientation',choices=['canonical','native'],default='canonical');parser.add_argument('--mask-policy',choices=['filled-envelope','mri-boundary'],default='filled-envelope')
    parser.add_argument('--memory-budget-gib',type=float);args=parser.parse_args(argv)
    try:manifest,output=run_batch(args.input,args.output,args.workers,args.resume,args.processing_orientation,args.mask_policy,args.memory_budget_gib)
    except (ValueError,OSError,KeyError,json.JSONDecodeError) as error:parser.exit(2,'Auto Uniform batch: '+str(error)+'\n')
    print('Saved batch report:',output/'batch_report.html');print('Status:',manifest['status'],'| workers:',manifest['effective_workers'],'| verified resume skips:',manifest['resume_verified_skip_count'])
    return 0 if manifest['status']=='completed' else 1
if __name__=='__main__':raise SystemExit(main())
