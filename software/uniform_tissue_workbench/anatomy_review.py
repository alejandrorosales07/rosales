"""Portable before/after review: exact labels, display-only quantized MRI."""

from pathlib import Path
import base64, gzip, html, json, tempfile, os
import numpy as np


def _atomic_text(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=".review-text-",
        mode="w",
        encoding="utf-8",
        delete=False,
    ) as f:
        stage = Path(f.name)
        f.write(value)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.replace(stage, path)
    finally:
        stage.unlink(missing_ok=True)


def write_contact_sheets(root, t1, labels, changes, unresolved, schema):
    """Every native orthogonal slice, including empty planes, at native pixels."""
    from PIL import Image, ImageDraw, ImageFont

    root = Path(root) / "all_slice_contact_sheets"
    root.mkdir(exist_ok=True)
    positive = np.asarray(t1)[np.asarray(t1) > 0]
    high = float(np.percentile(positive, 99.5)) if len(positive) else 1
    gray = np.rint(np.clip(np.asarray(t1) / max(high, 1e-10), 0, 1) * 255).astype(
        np.uint8
    )
    colors = np.zeros((16, 3), dtype=float)
    for row in schema["labels"]:
        colors[row["id"]] = np.array(row["rgba"][:3]) * 255
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    files = []
    for axis in range(3):
        shape = np.take(gray, 0, axis).T.shape
        h, w = shape
        tile_w = w + 6
        tile_h = h + 24
        for first in range(0, gray.shape[axis], 64):
            sheet = Image.new("RGB", (tile_w * 8, tile_h * 8), (12, 17, 25))
            draw = ImageDraw.Draw(sheet)
            for j, index in enumerate(range(first, min(first + 64, gray.shape[axis]))):
                g = gray.take(index, axis).T[::-1]
                lab = labels.take(index, axis).T[::-1].astype(int)
                rgb = np.repeat(g[:, :, None], 3, axis=2).astype(float)
                mask = lab > 0
                rgb[mask] = rgb[mask] * 0.82 + colors[lab[mask]] * 0.18
                pending = unresolved.take(index, axis).T[::-1] > 0
                change = changes.take(index, axis).T[::-1]
                rgb[pending] = [245, 160, 30]
                rgb[np.isin(change, [1, 2, 3, 6])] = [30, 240, 125]
                rgb[np.isin(change, [4, 5, 7, 9])] = [255, 102, 13]
                rgb[change == 8] = [255, 64, 64]
                x = (j % 8) * tile_w
                y = (j // 8) * tile_h
                draw.text(
                    (x + 3, y + 2),
                    f"Axis {axis} / slice {index}",
                    fill=(235, 242, 250),
                    font=font,
                )
                sheet.paste(
                    Image.fromarray(np.rint(rgb).astype(np.uint8)), (x + 3, y + 20)
                )
            name = f"axis_{axis}_slices_{first:03d}_{min(first + 63, gray.shape[axis] - 1):03d}.png"
            with tempfile.NamedTemporaryFile(
                dir=root, prefix=".sheet-", suffix=".png", delete=False
            ) as f:
                stage = Path(f.name)
            try:
                sheet.save(stage)
                os.replace(stage, root / name)
            finally:
                stage.unlink(missing_ok=True)
            files.append(name)
    return dict(
        slices=sum(gray.shape),
        files=files,
        display="T1 and revised tissue colours; green=named relabel; amber=retained unresolved candidate; orange=withheld unclassified head foreground",
        native_pixel_scale=True,
    )


def write_slicer_script(root):
    script = '''"""Slicer console: exec(open(r"FULL_PATH/Open_Anatomy_Review_in_Slicer.py").read()); load_anatomy_review(r"FULL_PATH")"""
from pathlib import Path
import json,hashlib
import numpy as np
import slicer

def load_anatomy_review(directory, isolate_display=True):
    root=Path(directory).resolve();report=json.loads((root/'anatomy.json').read_text())
    for name,digest in report['sha256'].items():
        p=root/name
        if not p.resolve().is_relative_to(root) or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed review file: '+name)
    previously_visible=[]
    if isolate_display:
        for node in slicer.util.getNodesByClass('vtkMRMLSegmentationNode'):
            display=node.GetDisplayNode()
            if display is not None and display.GetVisibility():previously_visible.append(node);display.SetVisibility(False)
    t1=slicer.util.loadVolume(str(root/report['viewer_mri']),{'name':report['case_name']+'_T1'})
    new=slicer.util.loadSegmentation(str(root/'Tissues_Revised.seg.nrrd'),{'name':report['case_name']+'_Revised_review_required'})
    if t1 is None or new is None:raise RuntimeError('MRI/segmentation loading failed')
    old=slicer.util.loadSegmentation(str(root/'Tissues_Original.seg.nrrd'),{'name':report['case_name']+'_Original_tissues'})
    if old is None:raise RuntimeError('Original tissue loading failed')
    old.GetDisplayNode().SetVisibility(False)
    extras={}
    for role,filename in [('Changes','Tissue_changes.seg.nrrd'),('Unresolved_candidates','Unresolved_candidates.seg.nrrd'),('Unclassified_head','Unclassified_head.seg.nrrd'),('Previous_tissues','Tissues_Previous.seg.nrrd')]:
        if not (root/filename).is_file():continue
        node=slicer.util.loadSegmentation(str(root/filename),{'name':report['case_name']+'_'+role})
        if node is None:raise RuntimeError('Review overlay loading failed')
        node.GetDisplayNode().SetVisibility(False);extras[role]=node
    for node in [new,old]:
        node.GetSegmentation().SetConversionParameter('Smoothing factor','0.0')
        node.GetSegmentation().SetConversionParameter('Joint smoothing','0')
        node.GetSegmentation().SetConversionParameter('Decimation factor','0.0')
    new.GetDisplayNode().SetOpacity2DFill(.15);new.GetDisplayNode().SetOpacity2DOutline(.9)
    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    slicer.util.setSliceViewerLayers(background=t1);slicer.util.resetSliceViews()
    slicer.util.selectModule('SegmentEditor');editor=slicer.modules.segmenteditor.widgetRepresentation().self().editor
    editor.setSegmentationNode(new);editor.setSourceVolumeNode(t1)
    return dict(T1=t1,revised=new,original=old,previously_visible_segmentations=previously_visible,**extras)
'''
    _atomic_text(Path(root, "Open_Anatomy_Review_in_Slicer.py"), script)


def write_html(
    root,
    image,
    t1,
    t2,
    old,
    new,
    flags,
    changes,
    schema,
    case_name,
    *,
    uniform=None,
    audit_report=None,
    flag_definitions=None,
    previous=None,
    review_queue=None,
    review_support=None,
    lesion_review=None,
    wmh=None,
    flair=None,
):
    """All native voxels, no network. Geometry and IDs are never resampled.

    MRI is quantized only in this viewer; original scientific NIfTI bytes are
    retained separately. Every categorical label byte is exact.
    """
    root = Path(root)
    shape = list(old.shape)
    arrays = {}
    windows = {}
    flag_values = np.asarray(flags)
    change_values = np.asarray(changes)
    if (
        flag_values.shape != tuple(shape)
        or not np.isfinite(flag_values).all()
        or not np.equal(flag_values, np.floor(flag_values)).all()
        or np.any((flag_values < 0) | (flag_values > 65535))
    ):
        raise ValueError("Exact aligned uint16 review flags required")
    if (
        change_values.shape != tuple(shape)
        or not np.isin(change_values, range(10)).all()
    ):
        raise ValueError("Known aligned categorical change codes required")
    for name, v in [("T1", t1), ("T2", t2), ("FLAIR", flair)]:
        if v is None:
            continue
        if np.shape(v) != tuple(shape) or not np.isfinite(v).all():
            raise ValueError("Finite native-grid display MRI required: " + name)
        positive = np.asarray(v)[np.asarray(v) > 0]
        hi = float(np.percentile(positive, 99.5)) if len(positive) else 1.0
        v = np.rint(np.clip(np.asarray(v) / max(hi, 1e-10), 0, 1) * 255).astype(
            np.uint8
        )
        arrays[name] = v
        windows[name] = dict(low=0, high=hi, display_only_8bit=True)
    arrays.update(
        original=np.asarray(old, dtype=np.uint8),
        revised=np.asarray(new, dtype=np.uint8),
        flags=np.asarray(flags, dtype="<u2"),
        changes=np.asarray(changes, dtype=np.uint8),
    )
    allowed = [0, *[row["id"] for row in schema["labels"]]]
    for name, values in [("original", old), ("revised", new), ("previous", previous)]:
        if values is not None and (
            np.shape(values) != tuple(shape) or not np.isin(values, allowed).all()
        ):
            raise ValueError("Known aligned viewer labels required: " + name)
    if previous is not None:
        arrays["previous"] = np.asarray(previous, dtype=np.uint8)
    if wmh is not None:
        if np.shape(wmh) != tuple(shape) or not np.isin(wmh, [0, 1]).all():
            raise ValueError("Aligned binary LST candidate overlay required")
        arrays["WMH"] = np.asarray(wmh, dtype=np.uint8)
    if uniform is not None:
        if np.shape(uniform) != tuple(shape) or not np.isin(uniform, [0, 1]).all():
            raise ValueError("Aligned binary head foreground required")
        arrays["foreground"] = np.asarray(uniform, dtype=np.uint8)
    encoded = {
        k: base64.b64encode(
            gzip.compress(np.ascontiguousarray(v).tobytes(), mtime=0)
        ).decode("ascii")
        for k, v in arrays.items()
    }
    meta = dict(
        shape=shape,
        affine=image.affine.tolist(),
        case_name=case_name,
        labels=schema["labels"],
        windows=windows,
        all_orthogonal_slices=sum(shape),
        changed_voxels=int(np.count_nonzero(changes)),
        quarantined_voxels=int(np.count_nonzero(np.isin(changes, [4, 5, 7, 9]))),
        excluded_outside_head_voxels=int(np.count_nonzero(changes == 8)),
        array_dtypes={k: ("u2" if k == "flags" else "u1") for k in arrays},
        audit_report=audit_report,
        flag_definitions=flag_definitions or {},
        review_queue=review_queue,
        review_support=review_support,
        lesion_review=lesion_review,
    )
    # JSON is data inside nonexecuting script elements. Escape '<' defensively.
    payload = json.dumps(
        dict(meta=meta, arrays=encoded), separators=(",", ":")
    ).replace("<", "\\u003c")
    _atomic_text(
        root / "review.html", _document_template().replace("__PAYLOAD__", payload)
    )


def _document_template():
    return r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Anatomical review</title><style>
*{box-sizing:border-box}body{margin:0;background:#0c1119;color:#e6edf4;font:15px system-ui,sans-serif}header,main{max-width:1450px;margin:auto;padding:22px}h1{font-size:25px;margin:0 0 8px}p{line-height:1.55;color:#b7c7d9}label,button,select{font:inherit}button,select{background:#233247;color:#edf5ff;border:1px solid #52667b;border-radius:5px;padding:7px}button{cursor:pointer}label,select{max-width:100%}td,th{text-align:left;padding:8px 12px;border-bottom:1px solid #233247}tbody tr{cursor:pointer}.controls{display:flex;gap:17px;flex-wrap:wrap;align-items:center;padding:14px 0}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px}.pane{background:#111e2b;padding:12px;border-radius:8px}canvas{width:100%;image-rendering:pixelated;background:black;display:block}.slider{width:100%;margin:12px 0}.key{color:#8ff0c3}.small{font-size:13px}#error{color:#ffb5b5}.info{white-space:pre-line;font-variant-numeric:tabular-nums}@media(max-width:800px){.grid{grid-template-columns:1fr}}
</style><header><h1 id="heading">Loading anatomical review…</h1><p>Original and revised labels on the exact native voxel grid. Green marks supported named relabels; orange marks incompatible predictions withheld as unclassified head foreground. The whole-head mask is preserved. This review remains unfinished: both automated methods can be wrong. MRI contrast here is display-only; use the supplied NIfTI files for measurements.</p><div id="error" role="alert"></div>
<div class="controls"><label>Image <select id="modality"></select></label><label>Labels <select id="label"><option value="all">All tissues</option><option value="none">Hide tissue colours</option></select></label><label>Version <select id="version"><option value="revised">Revised</option><option value="original">Original</option></select></label><label><input id="changed" type="checkbox" checked> Show changes</label><label><input id="unclassified" type="checkbox" checked> Show withheld head regions</label><label><input id="flagged" type="checkbox"> Show flagged voxels</label><label>Review signal <select id="flagtype"><option value="all">All review signals</option></select></label><label>Opacity <input id="opacity" type="range" min="0" max="80" value="25"></label><button id="toggle">Toggle before/after</button><button id="next">Next changed axial slice</button><button id="nextflag">Next flagged axial slice for label</button></div><p id="summary" class="small"></p></header>
<main><section class="pane"><strong>Spatial review queue</strong><p class="small">Priority regions are review locations, not verified errors. Human notes do not edit labels or certify accuracy.</p><div class="controls"><button id="queueprev">Previous region</button><button id="queuenext">Next region</button><label>Status <select id="reviewstatus"><option value="unreviewed">Unreviewed</option><option value="looks_consistent">Looks consistent</option><option value="needs_correction">Needs correction</option><option value="uncertain">Uncertain</option></select></label><label>Note <input id="reviewnote" maxlength="5000"></label><button id="exportledger">Download review notes</button><label>Import notes <input id="importledger" type="file" accept=".json"></label></div><p id="queueinfo" class="info small"></p><div class="controls"><label><input id="wmh" type="checkbox"> Show LST candidates</label><button id="nextlesion">Next LST cluster</button></div><p id="lesioninfo" class="small"></p></section><div class="grid" id="panes"></div><p id="voxel" class="info small">Move the pointer over an image to inspect exact label IDs and native RAS position.</p><p class="small">Axial: columns I, rows J. Coronal: columns I, rows K. Sagittal: columns J, rows K. Images follow native axes, with the affine used for RAS coordinates; they are not standardized radiological views. No interpolation or smoothing is applied to label data.</p><details><summary>Every-label volume and review coverage</summary><p>Volumes are predictions inside unchanged Uniform. Anatomical review remains required.</p><div style="overflow:auto"><table><thead><tr><th>Label</th><th>mL</th><th>Head voxels</th><th>Neural audit</th><th>Review</th></tr></thead><tbody id="labeltable"></tbody></table></div></details></main>
<script type="application/json" id="data">__PAYLOAD__</script><script>
'use strict';(async()=>{try{const pack=JSON.parse(document.getElementById('data').textContent),m=pack.meta,s=m.shape,vol={},byId=new Map(m.labels.map(x=>[x.id,x]));
for(const [key,value] of Object.entries(pack.arrays)){const compressed=Uint8Array.from(atob(value),c=>c.charCodeAt(0));const buffer=await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();if(buffer.byteLength!==s[0]*s[1]*s[2]*(m.array_dtypes?.[key]==='u2'?2:1))throw Error('Voxel payload byte length mismatch');if(m.array_dtypes?.[key]==='u2'){const view=new DataView(buffer);vol[key]=Uint16Array.from({length:buffer.byteLength/2},(_,i)=>view.getUint16(i*2,true))}else vol[key]=new Uint8Array(buffer);if(vol[key].length!==s[0]*s[1]*s[2])throw Error('Voxel payload length mismatch: '+key)}
const $=id=>document.getElementById(id);$('heading').textContent=m.case_name+' · tissue review';document.title=m.case_name+' tissue review';$('summary').textContent=m.changed_voxels.toLocaleString()+' changed voxels ('+m.quarantined_voxels.toLocaleString()+' withheld) · '+m.all_orthogonal_slices+' native orthogonal slices · exact categorical labels · no smoothing';
for(const key of Object.keys(m.windows)){const o=document.createElement('option');o.value=o.textContent=key;$('modality').append(o)}for(const row of m.labels){const o=document.createElement('option');o.value=row.id;o.textContent=row.id+' · '+row.name.replaceAll('_',' ');$('label').append(o)}
for(const [bit,name] of Object.entries(m.flag_definitions||{})){const o=document.createElement('option');o.value=bit;o.textContent=name;$('flagtype').append(o)}
for(const row of m.audit_report?.labels||[]){const tr=document.createElement('tr');for(const value of [row.name.replaceAll('_',' '),row.volume_ml_inside_Uniform.toFixed(3),row.inside_Uniform_voxels.toLocaleString(),row.neural_audited_head_voxels.toLocaleString(),'Required']){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>{$('label').value=String(row.id);$('flagged').checked=true;redraw()};$('labeltable').append(tr)}
const flagMatches=n=>vol.flags[n]&&($('flagtype').value==='all'||(vol.flags[n]&Number($('flagtype').value)));
const labelMatches=n=>['all','none'].includes($('label').value)||vol[$('version').value][n]===Number($('label').value);
if(vol.previous){const option=document.createElement('option');option.value='previous';option.textContent='Previous review';$('version').append(option)}
let focusXYZ=null,hoveredXYZ=null;const flat=(i,j,k)=>(i*s[1]+j)*s[2]+k;const panes=[];const position=[Math.floor(s[0]/2),Math.floor(s[1]/2),Math.floor(s[2]/2)];const names=['Sagittal (native I)','Coronal (native J)','Axial (native K)'];
function ijk(axis,x,y,index){return axis===0?[index,x,y]:axis===1?[x,index,y]:[x,y,index]}
function inspectVoxel(xyz){hoveredXYZ=xyz.slice();const n=flat(...xyz),ras=m.affine.slice(0,3).map(row=>row[3]+row.slice(0,3).reduce((v,a,i)=>v+a*xyz[i],0)),name=id=>byId.get(id)?.name??(vol.foreground?(vol.foreground[n]?'Unclassified head foreground':'Outside head foreground'):'Unclassified / outside'),version=$('version').value,id=vol[version][n];$('voxel').textContent='Inspected IJK: '+xyz.join(', ')+'  |  RAS mm: '+ras.map(v=>v.toFixed(3)).join(', ')+'\nDisplayed ('+version+'): '+id+' '+name(id)+'\nOriginal: '+vol.original[n]+' '+name(vol.original[n])+'  →  Revised: '+vol.revised[n]+' '+name(vol.revised[n])+'  |  Review bits: '+vol.flags[n]}
function draw(p){const axis=p.axis,index=Number(p.slider.value),w=axis===0?s[1]:s[0],h=axis===2?s[1]:s[2],ctx=p.canvas.getContext('2d'),pixels=ctx.createImageData(w,h),base=vol[$('modality').value],labels=vol[$('version').value],selection=$('label').value,alpha=Number($('opacity').value)/100;let count=0;
for(let y=0;y<h;y++)for(let x=0;x<w;x++){const xyz=ijk(axis,x,h-1-y,index),n=flat(...xyz),v=base[n],id=labels[n],dst=(y*w+x)*4;let rgb=[v,v,v];const row=byId.get(id);if(row&&selection!=='none'&&(selection==='all'||Number(selection)===id))rgb=rgb.map((b,c)=>Math.round(b*(1-alpha)+row.rgba[c]*255*alpha));if($('flagged').checked&&flagMatches(n)&&labelMatches(n))rgb=[220,70,190];if(vol.changes[n]){count++;if($('changed').checked&&[1,2,3,6].includes(vol.changes[n]))rgb=[45,240,140]}if($('unclassified').checked&&[4,5,7,9].includes(vol.changes[n]))rgb=[255,102,13];if($('changed').checked&&vol.changes[n]===8)rgb=[255,64,64];if($('wmh').checked&&vol.WMH?.[n])rgb=[255,235,90];if(focusXYZ&&index===focusXYZ[axis]){const fx=axis===0?focusXYZ[1]:focusXYZ[0],fy=axis===2?focusXYZ[1]:focusXYZ[2];if((x===fx&&Math.abs(h-1-y-fy)<=5)||(h-1-y===fy&&Math.abs(x-fx)<=5))rgb=[0,255,255]}pixels.data.set([...rgb,255],dst)}ctx.putImageData(pixels,0,0);p.title.textContent=names[axis]+' · slice '+index+' / '+(s[axis]-1)+' · '+count+' changes'}
function redraw(){panes.forEach(draw);if(hoveredXYZ)inspectVoxel(hoveredXYZ)}
for(const axis of [2,1,0]){const panel=document.createElement('section');panel.className='pane';const title=document.createElement('div'),canvas=document.createElement('canvas'),slider=document.createElement('input');slider.className='slider';slider.type='range';slider.min=0;slider.max=s[axis]-1;slider.value=position[axis];canvas.width=axis===0?s[1]:s[0];canvas.height=axis===2?s[1]:s[2];panel.append(title,slider,canvas);$('panes').append(panel);const p={axis,title,canvas,slider};panes.push(p);slider.oninput=()=>draw(p);canvas.onpointermove=e=>{const rect=canvas.getBoundingClientRect(),x=Math.min(canvas.width-1,Math.max(0,Math.floor((e.clientX-rect.left)*canvas.width/rect.width))),y=canvas.height-1-Math.min(canvas.height-1,Math.max(0,Math.floor((e.clientY-rect.top)*canvas.height/rect.height)));inspectVoxel(ijk(axis,x,y,Number(slider.value)))}}
for(const id of ['modality','label','version','changed','unclassified','flagged','flagtype','wmh','opacity'])$(id).oninput=redraw;$('toggle').onclick=()=>{const versions=vol.previous?['revised','previous','original']:['revised','original'];$('version').value=versions[(versions.indexOf($('version').value)+1)%versions.length];redraw()};$('next').onclick=()=>{const p=panes[0],current=Number(p.slider.value);for(let step=1;step<=s[2];step++){const k=(current+step)%s[2];let found=false;for(let i=0;i<s[0]&&!found;i++)for(let j=0;j<s[1];j++)if(vol.changes[flat(i,j,k)]&&labelMatches(flat(i,j,k))){found=true;break}if(found){p.slider.value=k;draw(p);break}}};$('nextflag').onclick=()=>{const p=panes[0],current=Number(p.slider.value);for(let step=1;step<=s[2];step++){const k=(current+step)%s[2];let found=false;for(let i=0;i<s[0]&&!found;i++)for(let j=0;j<s[1];j++){const n=flat(i,j,k);if(flagMatches(n)&&labelMatches(n)){found=true;break}}if(found){$('flagged').checked=true;p.slider.value=k;redraw();break}}};

const queue=m.review_queue?.items||[],support=m.review_support||{},reviewNotes=new Map(),knownRegions=new Set(queue.map(row=>row.region_id)),statuses=['unreviewed','looks_consistent','needs_correction','uncertain'];let queueIndex=-1,lesionIndex=-1;
function focus(ijk){if(ijk.length!==3||ijk.some((v,i)=>!Number.isInteger(v)||v<0||v>=s[i]))throw Error('Invalid native review position');focusXYZ=ijk.slice();for(const p of panes)p.slider.value=String(ijk[p.axis]);inspectVoxel(ijk);redraw()}
function queueText(){if(queueIndex<0){$('queueinfo').textContent=queue.length.toLocaleString()+' priority regions. Select a tissue and choose Next region.';return}const row=queue[queueIndex],note=reviewNotes.get(row.region_id)||{status:'unreviewed',note:''};$('reviewstatus').value=note.status;$('reviewnote').value=note.note;const name=byId.get(row.review_identity_id)?.name.replaceAll('_',' ')||'Unclassified identity';$('queueinfo').textContent='Region '+(queueIndex+1)+' / '+queue.length+' · '+name+' · priority '+row.priority_tier+' · '+row.voxels.toLocaleString()+' voxels ('+row.volume_ml.toFixed(3)+' mL)\nIJK '+row.representative_ijk.join(', ')+' · RAS mm '+row.representative_RAS_mm.map(v=>v.toFixed(3)).join(', ')+' · protected LST voxels '+row.protected_lesion_voxels+'\nNotes for '+reviewNotes.size+' regions. Notes do not establish anatomical truth.'}
function moveQueue(step){const selection=$('label').value,indices=queue.map((row,i)=>i).filter(i=>['all','none'].includes(selection)||queue[i].review_identity_id===Number(selection));if(!indices.length){$('queueinfo').textContent='No priority regions for this selection. Every voxel remains available in the slice views.';return}let at=indices.indexOf(queueIndex);if(at<0)at=step>0?-1:0;queueIndex=indices[(at+step+indices.length)%indices.length];$('version').value='revised';queueText();focus(queue[queueIndex].representative_ijk)}
$('queueprev').onclick=()=>moveQueue(-1);$('queuenext').onclick=()=>moveQueue(1);
function saveNote(){if(queueIndex<0)return;const status=$('reviewstatus').value,note=$('reviewnote').value;if(!statuses.includes(status)||note.length>5000)throw Error('Invalid review note');reviewNotes.set(queue[queueIndex].region_id,{region_id:queue[queueIndex].region_id,status,note});queueText()}
$('reviewstatus').oninput=saveNote;$('reviewnote').oninput=saveNote;
function exportLedger(){return{format:'native-review-ledger-v1',queue_sha256:support.spatial_queue_sha256,tissues_sha256:support.tissue_sha256,case_name:m.case_name,reviews:[...reviewNotes.values()].sort((a,b)=>a.region_id-b.region_id),notes_are_not_anatomical_reference:true,labels_modified:false}}
function importLedger(ledger){if(!ledger||ledger.format!=='native-review-ledger-v1'||ledger.queue_sha256!==support.spatial_queue_sha256||ledger.tissues_sha256!==support.tissue_sha256||!Array.isArray(ledger.reviews))throw Error('These notes belong to different or revised data');const incoming=new Map();for(const row of ledger.reviews){const note=row?.note===undefined?'':row.note;if(!row||!Number.isInteger(row.region_id)||!knownRegions.has(row.region_id)||incoming.has(row.region_id)||!statuses.includes(row.status)||typeof note!=='string'||note.length>5000)throw Error('Invalid or duplicate review record');incoming.set(row.region_id,{region_id:row.region_id,status:row.status,note})}reviewNotes.clear();for(const [key,value]of incoming)reviewNotes.set(key,value);queueText();return reviewNotes.size}
window.exportReviewLedger=exportLedger;window.importReviewLedger=importLedger;
$('exportledger').onclick=()=>{try{const blob=new Blob([JSON.stringify(exportLedger(),null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download='tissue_review_notes.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000)}catch(error){$('error').textContent=error.message}};
$('importledger').onchange=async()=>{try{const file=$('importledger').files?.[0];if(file){if(file.size>64*1024*1024)throw Error('Review note file exceeds 64 MiB');importLedger(JSON.parse(await file.text()))}}catch(error){$('error').textContent='Could not import notes: '+error.message}};
for(const id of ['queueprev','queuenext','reviewstatus','reviewnote','exportledger','importledger'])$(id).disabled=!queue.length;
const lesions=m.lesion_review?.mapped_T1_clusters||[];$('wmh').disabled=!vol.WMH;$('nextlesion').disabled=!lesions.length;
$('lesioninfo').textContent=m.lesion_review?.status==='measured'?'LST candidate burden: '+m.lesion_review.native_candidate_volume_ml.toFixed(3)+' mL on the original FLAIR grid. Yellow is the T1 overlay. Candidate masks are unchanged.':'No measured FLAIR/LST candidates supplied. Missing lesion data is not zero burden.';
$('nextlesion').onclick=()=>{if(!lesions.length)return;lesionIndex=(lesionIndex+1)%lesions.length;$('wmh').checked=true;$('version').value='revised';focus(lesions[lesionIndex].representative_ijk)};
for(const p of panes)p.canvas.onpointerdown=e=>{const rect=p.canvas.getBoundingClientRect(),x=Math.min(p.canvas.width-1,Math.max(0,Math.floor((e.clientX-rect.left)*p.canvas.width/rect.width))),y=p.canvas.height-1-Math.min(p.canvas.height-1,Math.max(0,Math.floor((e.clientY-rect.top)*p.canvas.height/rect.height)));focus(ijk(p.axis,x,y,Number(p.slider.value)))};
window.addEventListener?.('keydown',event=>{if(event.ctrlKey||event.metaKey||event.altKey||['INPUT','SELECT','TEXTAREA'].includes(event.target?.tagName))return;if(event.key==='n'){moveQueue(1);event.preventDefault()}if(event.key==='b')$('toggle').onclick();if(event.key==='1'&&vol.T1){$('modality').value='T1';redraw()}if(event.key==='2'&&vol.T2){$('modality').value='T2';redraw()}});
queueText();

redraw();window.reviewReady=true;
}catch(error){document.getElementById('error').textContent='Could not load review: '+error.message+'. Open the supplied NIfTI and segmentation files in Slicer.';console.error(error)}})();
</script></html>"""

    return dict(
        all_native_voxels_available=True,
        orthogonal_slices=sum(shape),
        MRI_display_windows=windows,
        categorical_label_quantization=False,
    )
