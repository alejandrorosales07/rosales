"""Run independent regression suites and retain complete logs as JSON."""
from pathlib import Path
import argparse,json,os,re,subprocess,sys,time
CORE_SUITES=('check_automation.py','check_robustness.py','check_refinement.py','check_ears.py','check_surface_cleanup.py','check_file_only.py','check_gaps.py','check_mri_boundary.py','check_examples.py','check_weak_branches.py','check_branch_roots.py','check_no_smoothing.py','check_connections.py','check_improvements.py','check_precision.py','check_efficiency.py','check_coverage.py')
NIFTI_SUITES=('check_nifti_io.py','check_nifti_geometry.py','check_nifti_adapter.py','check_reference_validation.py','check_batch.py')
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--include-nifti',action='store_true');p.add_argument('--json',type=Path);a=p.parse_args(argv)
 if a.json and a.json.exists():p.error('Choose a new JSON report')
 root=Path(__file__).resolve().parent;env=os.environ.copy();env['PYTHONPATH']=str(root)+os.pathsep+env.get('PYTHONPATH','');rows=[]
 for n in CORE_SUITES+(NIFTI_SUITES if a.include_nifti else ()):
  print(n,flush=True);started=time.perf_counter();r=subprocess.run([sys.executable,str(root/'tests'/n)],env=env,cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace');print(r.stdout,end='',flush=True);m=re.search(r'Ran (\d+) tests?',r.stdout);rows.append({'suite':n,'passed':r.returncode==0,'test_methods':int(m.group(1)) if m else 0,'suite_kind':'unittest' if m else 'standalone_assertions','seconds':time.perf_counter()-started,'log':r.stdout})
 report={'all_passed':all(r['passed'] for r in rows),'suite_count':len(rows),'test_method_count':sum(r['test_methods'] for r in rows),'standalone_assertion_suite_count':sum(r['suite_kind']=='standalone_assertions' for r in rows),'results':rows,'python':sys.version,'platform':sys.platform,'interpretation':'Engineering checks, not anatomical accuracy.'}
 if a.json:
  a.json.parent.mkdir(parents=True,exist_ok=True)
  with a.json.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
 print(f"{sum(r['passed'] for r in rows)}/{len(rows)} suites passed; {report['test_method_count']} test methods.");return 0 if report['all_passed'] else 1
if __name__=='__main__':raise SystemExit(main())
