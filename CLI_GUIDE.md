# Command line and cohorts

Use the configured Linux/WSL processing interpreter, not Slicer's embedded Python. Setup paths are visible under Advanced setup. Installers and model/licensing notes are in MODELS_AND_DATA.md; processing details are in PROCESSING.md, REGIONS.md, ANATOMY.md and REFERENCE_VALIDATION.md.

## One participant

```bash
"/home/USER/.venvs/auto_uniform/bin/python" -m uniform_tissue_workbench pipeline \
  --t1 /data/P001/T1.nii.gz --t2 /data/P001/T2.nii.gz \
  --flair /data/P001/FLAIR.nii.gz \
  --forknet-weights /models/pipeline/forknet \
  --lst-models /models/pipeline/lst --hdbet-models /models/pipeline/hd-bet \
  --regions-python /home/USER/.venvs/auto_uniform_regions/bin/python \
  --regions-cache /models/pipeline/regions --refine-anatomy \
  --output /results/P001 --case-name P001 --threads 4 --device cpu
```

Replace USER and all paths with your actual settings. Omit FLAIR/LST/HD-BET arguments when FLAIR is unavailable; FLAIR-derived lesion burden then stays unavailable. Omit the regions arguments and --refine-anatomy for the tissue-only workflow. Keep original and derived files together. Use --resume only for an interrupted run with matching input/settings/code identities; retain the matching old release for older incomplete runs. A failed final refinement must not be replaced with earlier masks.

## Sequential cohort processing

Create a CSV with `name,t1,t2,flair,output` columns. Use one unique new output folder per participant. A wrapper can call the exact same verified pipeline without a shell:

```python
import csv
import subprocess
import sys

with open('participants.csv', newline='') as source:
    for row in csv.DictReader(source):
        command = [sys.executable, '-m', 'uniform_tissue_workbench', 'pipeline',
                   '--t1', row['t1'], '--t2', row['t2'],
                   '--forknet-weights', '/models/pipeline/forknet',
                   '--output', row['output'], '--case-name', row['name'],
                   '--threads', '4', '--device', 'cpu']
        if row.get('flair'):
            command += ['--flair', row['flair'], '--lst-models', '/models/pipeline/lst',
                        '--hdbet-models', '/models/pipeline/hd-bet']
        # Add the regions arguments shown above for that workflow.
        subprocess.run(command, check=True)
```

Run the wrapper with the processing interpreter. It stops on failure and preserves outputs already completed. This is a documented use of the CLI, not a new cohort GUI or an automatic scheduler. On a cluster, one participant per scheduler job can use the same command; choose resources from measured peak memory and intermediate storage rather than launching unrestricted parallel inference.

## WSL storage and resources

Microsoft recommends Linux-native storage for Linux workloads. Working under /home can reduce I/O overhead compared with /mnt/c, but no speedup is asserted without measurement on your computer. This release keeps existing project locations; it does not silently stage, migrate or delete participant files. Changing locations also affects project references, source provenance and resumability. A future staging feature needs explicit verified copy/publish and recovery tests.

`desktop-check --cache /models/pipeline --output-directory /results` reports available processing memory, cgroup limits when visible and output-disk space. The 8 GiB available-memory and 10 GiB free-disk warnings are advisory thresholds, not measured requirements or guarantees. WSL memory limits are not automatically changed. An exit code suggesting a terminated worker does not establish OOM without system evidence.

Ordinary commands retain JSON output. The hidden desktop terminal-record option is an internal transport contract and is unnecessary in cohort wrappers. Optional research commands are documented in RESEARCH.md.
