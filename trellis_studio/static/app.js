import * as THREE from 'three';

const $ = id => document.getElementById(id);
const labels = {gaussian:'Gaussian',mesh:'Mesh',radiance_field:'Radiance Field'};
const descriptions = {gaussian:'点基元外观：细调覆盖范围、局部颜色和透明度，不创建表面三角面。',mesh:'显式表面几何：直接推拉选区表面、平滑和减少真实三角面。',radiance_field:'空间体场：沿任意轴查看生成场切片，并对体渲染颜色、密度、不透明度和深度进行分析。'};
const defaults = {rotation:0,rotation_x:0,rotation_y:0,translate_x:0,translate_y:0,translate_z:0,scale:1,crop_min:-.55,crop_max:.55,opacity:1,density:1,keep:1,exposure:1,tint:'#e63b2e',tint_strength:0,region_enabled:false,region_action:'none',region_x:0,region_y:0,region_z:0,region_width:.5,region_depth:.5,region_height:.5,region_feather:.25,smooth:0,gs_size:1,gs_prune:0,mesh_displace:0,mesh_brush_strokes:[],rf_section_enabled:false,rf_section_axis:'z',rf_section_center:0,rf_section_width:1.1};
let selectedFile=null,selectedViews=[],exampleId=null,current=null,kind='gaussian',background='dark',pollTimer=null,renderVersion=0,renderURL=null;
const viewRoles=['正面','左侧','右侧','背面'];
let drafts={gaussian:{...defaults},mesh:{...defaults},radiance_field:{...defaults}},applied=structuredClone(drafts);
let renderRunning=false,renderPending=false,pendingQuality='final';
const editHistory={gaussian:{undo:[],redo:[]},mesh:{undo:[],redo:[]},radiance_field:{undo:[],redo:[]}};
let comparing=false,editTimer=null,assetStats={},originalCache=null;
const originalImage=document.createElement('img');originalImage.id='original-image';originalImage.alt='同一视角下的原始资产';originalImage.draggable=false;originalImage.hidden=true;$('viewport').append(originalImage);
const compareLabels=document.createElement('div');compareLabels.className='compare-labels';compareLabels.hidden=true;compareLabels.innerHTML='<span>原始资产</span><span>当前修改</span>';$('viewport').append(compareLabels);
const logRanges={opacity:[.0001,1],density:[.001,3],keep:[.001,1]};
function sliderValue(k,v){if(k==='tint_strength')return 100*v;if(!logRanges[k])return v;const [lo,hi]=logRanges[k];return 100*Math.log(v/lo)/Math.log(hi/lo);}
function editValue(k,v){if(k==='tint_strength')return Number(v)/100;if(!logRanges[k])return Number(v);const [lo,hi]=logRanges[k];return Number((lo*(hi/lo)**(Number(v)/100)).toPrecision(5));}
function editStatus(message,state='ready'){$('edit-status').textContent=message;$('edit-status').dataset.state=state;}
function clearPreviewState(){clearTimeout(editTimer);clearTimeout(requestRender.timer);assetStats={};if(originalCache)URL.revokeObjectURL(originalCache.url);originalCache=null;originalImage.hidden=true;compareLabels.hidden=true;$('asset-stats').textContent='生成后显示当前资产数量';$('region-settings').hidden=true;$('selection-count').textContent='选区中尚未包含资产元素';updateHistoryButtons();editStatus('正在载入资产…','busy');}
const escapeHTML=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const bytes=n=>n>=2**20?(n/2**20).toFixed(2)+' MiB':(n/1024).toFixed(1)+' KiB';
const seconds=n=>Number.isFinite(n)?n.toFixed(2)+' s':'—';
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('toast').hidden=true,6000);}
async function api(path,options={}){const r=await fetch(path,options);if(!r.ok){let detail;try{detail=(await r.json()).detail}catch{detail=r.statusText}throw Error(typeof detail==='string'?detail:JSON.stringify(detail));}return r;}
function jsonPost(body){return {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)};}
function selectImage(url,name){$('input-preview').src=url;$('input-preview').hidden=false;$('upload-prompt').hidden=true;$('input-caption').textContent=name;}
function upload(file){if(!file)return;if(file.size>20*1024*1024){toast('每张图片不能超过 20 MB');return;}selectedFile=file;selectedViews=[];exampleId=null;selectImage(URL.createObjectURL(file),file.name);$('multi-view-list').innerHTML='';}
 function renderViewList(){
 selectedViews.forEach(view=>{if(view.previewUrl)URL.revokeObjectURL(view.previewUrl);});
 $('multi-view-list').replaceChildren(...selectedViews.map((view,index)=>{
  const row=document.createElement('div');row.className='multi-view-row';
  const image=document.createElement('img');view.previewUrl=URL.createObjectURL(view.file);image.src=view.previewUrl;image.alt=view.file.name;
  const name=document.createElement('span');name.textContent=view.file.name;
  const role=document.createElement('select');role.setAttribute('aria-label',`第 ${index+1} 张照片的视角`);
  const allowed=['正面','左侧','右侧','背面','斜侧','其他'];
  role.replaceChildren(...allowed.map(value=>{const option=document.createElement('option');option.value=value;option.textContent=value;option.selected=value===view.role;return option;}));
  role.onchange=()=>{selectedViews[index].role=role.value;};
  row.append(image,name,role);return row;
 }));
 if(selectedViews.length){selectedFile=selectedViews[0].file;selectImage(URL.createObjectURL(selectedFile),`多视图 · ${selectedViews.length} 张`);}
}
function uploadMany(files){
 const selected=Array.from(files||[]);
 if(!selected.length)return;
 if(selected.length<2||selected.length>4){toast('多视图请一次选择 2 到 4 张同一物体的照片。');return;}
 if(selected.some(file=>file.size>20*1024*1024)){toast('每张图片不能超过 20 MB。');return;}
 selectedViews=selected.map((file,index)=>({file,role:viewRoles[index]||'其他'}));
 selectedFile=selectedViews[0].file;exampleId=null;renderViewList();
}
$('file-input').addEventListener('change',e=>{if($('multi-view-mode').checked)uploadMany(e.target.files);else upload(e.target.files[0]);});
$('multi-file-input').addEventListener('change',e=>uploadMany(e.target.files));
$('multi-view-mode').onchange=()=>{$('multi-view-panel').hidden=!$('multi-view-mode').checked;if(!$('multi-view-mode').checked&&selectedViews.length){selectedViews.forEach(view=>{if(view.previewUrl)URL.revokeObjectURL(view.previewUrl);});selectedViews=[];selectedFile=null;$('multi-view-list').innerHTML='';$('input-preview').hidden=true;$('upload-prompt').hidden=false;$('input-caption').textContent='从你熟悉的物体开始';}};
$('drop-zone').addEventListener('dragover',e=>{e.preventDefault();$('drop-zone').classList.add('drag');});
$('drop-zone').addEventListener('dragleave',()=>$('drop-zone').classList.remove('drag'));
$('drop-zone').addEventListener('drop',e=>{e.preventDefault();$('drop-zone').classList.remove('drag');if($('multi-view-mode').checked)uploadMany(e.dataTransfer.files);else upload(e.dataTransfer.files[0]);});
$('clear-input').onclick=()=>{selectedViews.forEach(view=>{if(view.previewUrl)URL.revokeObjectURL(view.previewUrl);});selectedFile=null;selectedViews=[];exampleId=null;$('file-input').value='';$('multi-file-input').value='';$('input-preview').hidden=true;$('upload-prompt').hidden=false;$('input-caption').textContent='从你熟悉的物体开始';$('multi-view-list').innerHTML='';};
$('random-seed').onclick=e=>{e.preventDefault();$('seed').value=Math.floor(Math.random()*2147483647);};
for(const id of ['steps','cfg'])$(id).oninput=() => $(id+'-value').textContent=$(id).value;
document.querySelectorAll('.nav').forEach(b=>b.onclick=()=>{document.querySelectorAll('.nav').forEach(x=>x.classList.toggle('active',x===b));document.querySelectorAll('.page').forEach(p=>p.classList.toggle('active',p.id===b.dataset.page));$('page-label').textContent={workspace:'生成与编辑',experiments:'实验与记录',guide:'项目说明'}[b.dataset.page];if(b.dataset.page==='experiments')refreshExperiments();});
async function refreshHistory(){const tasks=await (await api('/api/tasks')).json();$('history').innerHTML=tasks.length?tasks.map(t=>`<button class="history-item ${current?.id===t.id?'selected':''}" data-id="${t.id}"><img src="/runs/${t.id}/input.png" alt=""><span><b>${escapeHTML(t.name)}</b><small>${escapeHTML({complete:'三种表示已保存',running:t.message,queued:'等待生成',failed:'生成失败',interrupted:'任务已中断'}[t.status]||t.status)}</small></span></button>`).join(''):'<p class="muted">生成的资产会保存在这里</p>';$('history').querySelectorAll('button').forEach(b=>b.onclick=()=>openTask(b.dataset.id));return tasks;}
$('refresh-history').onclick=()=>refreshHistory().catch(e=>toast(e.message));
async function openTask(id){clearTimeout(pollTimer);clearPreviewState();renderVersion++;current=await(await api('/api/tasks/'+id)).json();drafts={gaussian:{...defaults},mesh:{...defaults},radiance_field:{...defaults}};applied=structuredClone(drafts);for(const h of Object.values(editHistory)){h.undo=[];h.redo=[];}populateEdits();selectImage('/runs/'+id+'/input.png',current.name);exampleId=current.source==='procedural'?current.name:null;selectedFile=null;selectedViews=[];$('multi-view-mode').checked=(current.views?.length||0)>1;$('multi-view-panel').hidden=!$('multi-view-mode').checked;if($('multi-view-mode').checked){for(const record of current.views){const blob=await(await api('/runs/'+id+'/'+record.file)).blob();selectedViews.push({file:new File([blob],(record.name||record.role)+'.png',{type:'image/png'}),role:record.role});}renderViewList();}else if(!exampleId){const blob=await(await api('/runs/'+id+'/input.png')).blob();selectedFile=new File([blob],current.name+'.png',{type:'image/png'});}for(const key of ['seed','steps','cfg'])$(key).value=current.options[key];$('steps-value').textContent=current.options.steps;$('cfg-value').textContent=current.options.cfg;$('remove-bg').checked=current.options.remove_background;$('multi-view-mode-select').value=current.options.multi_view_mode||'multidiffusion';await showTask();refreshHistory();}
function progress(t){$('task-progress').hidden=false;$('progress-message').textContent=t.message;$('progress-bar').style.width=t.progress+'%';$('progress-number').textContent=t.progress+'%';}
async function showTask(){const t=current;if(!t)return;const busy=['running','queued'].includes(t.status);$('generate').disabled=busy;$('apply-edits').disabled=t.status!=='complete';$('export').disabled=t.status!=='complete';
 if(t.status!=='complete'){$('render-image').hidden=true;originalImage.hidden=true;compareLabels.hidden=true;$('empty-state').hidden=false;$('view-hint').hidden=true;$('metrics-panel').hidden=true;$('preprocess-panel').hidden=true;$('download-all').classList.add('disabled');$('download-all').removeAttribute('href');editStatus(busy?'生成完成后即可编辑':'等待资产');}
 if(busy){progress(t);pollTimer=setTimeout(pollTask,1800);return;}
 $('task-progress').hidden=true;
 if(t.status!=='complete'){toast(t.message);return;}
 $('empty-state').hidden=true;$('render-image').hidden=false;$('view-hint').hidden=false;
 $('render-image').src='/runs/'+t.id+'/'+kind+'.png';
 $('preprocess-panel').hidden=false;$('preprocess-preview').src='/runs/'+t.id+'/preprocessed.png';
 $('download-all').classList.remove('disabled');$('download-all').href='/runs/'+t.id+'/assets.zip';
 $('metrics-link').href='/runs/'+t.id+'/metrics.json';showMetrics(t.metrics);requestRender();}
async function pollTask(){if(!current)return;try{current=await(await api('/api/tasks/'+current.id)).json();await showTask();if(!['queued','running'].includes(current.status))refreshHistory();}catch(e){toast(e.message);$('generate').disabled=false;}}
$('generate').onclick=async()=>{if(!selectedFile&&!exampleId){toast('请先上传图片或选择一个自建示例。');return;}
const options={seed:Number($('seed').value),steps:Number($('steps').value),cfg:Number($('cfg').value),remove_background:$('remove-bg').checked,multi_view_mode:$('multi-view-mode-select').value};
 if(!Number.isInteger(options.seed)||options.seed<0||options.seed>2147483647){toast('随机种子需要是 0 到 2147483647 的整数');return;}
 $('generate').disabled=true;try{let response;if(exampleId)response=await api('/api/examples/'+exampleId+'/generate',jsonPost(options));else if(selectedViews.length>1){const form=new FormData();for(const view of selectedViews)form.append('images',view.file);form.append('view_roles',JSON.stringify(selectedViews.map(view=>view.role)));form.append('options',JSON.stringify(options));response=await api('/api/generate-multi',{method:'POST',body:form});}else{const form=new FormData();form.append('image',selectedFile);form.append('options',JSON.stringify(options));response=await api('/api/generate',{method:'POST',body:form});}
 current=await response.json();clearPreviewState();renderVersion++;drafts={gaussian:{...defaults},mesh:{...defaults},radiance_field:{...defaults}};applied=structuredClone(drafts);for(const h of Object.values(editHistory)){h.undo=[];h.redo=[];}populateEdits();clearTimeout(pollTimer);await showTask();refreshHistory();}catch(e){toast(e.message);$('generate').disabled=false;}};
function syncWorkbench(){const data={
gaussian:{eyebrow:'外观基元 / GAUSSIAN',title:'调整外观，保留细节',description:'每个点保存位置、颜色、大小和不透明度。适合外观微调、稀疏化和局部配色；点数量变化看 Gaussian 计数，最终可导出 PLY。',hint:'Gaussian 是带大小和透明度的点，不是封闭表面。点变大可能互相覆盖；较大的裁剪范围只是显示/清理高斯点。',tasks:[['gaussian-soft','柔化高斯外观'],['gaussian-prune','稀疏化：保留主要点'],['gaussian-tint','给局部改色']],export:'PLY 会保存点位置、颜色、大小、方向和透明度；曝光与预览背景不导出。'},
 mesh:{eyebrow:'显式表面 / MESH',title:'直接修改表面和拓扑',description:'Mesh 由顶点和三角面组成。选中一个空间盒形区域后，可以沿表面法线鼓起或压入；平滑和减面会改变真实几何，可在 GLB 中查看。',hint:'选区位移改变顶点坐标，不是纹理凸凹；边界处自动柔化。粗糙网格可能变形，修改前后可用线框检查，撤销可回退。',tasks:[['mesh-bulge','选区表面鼓起'],['mesh-press','选区表面压入'],['mesh-wire','看真实三角线框']],export:'GLB 会保存当前表面位移、平滑、减面、颜色和整体变换；线框和法线视图只是检查方式。'},
 radiance_field:{eyebrow:'空间体场 / RADIANCE FIELD',title:'探索体密度与空间分布',description:'Radiance Field 在空间中记录密度与颜色。用 X/Y/Z 薄层切开生成场，观察不透明度和相机空间深度；局部密度与改色写入 RF ZIP。',hint:'薄层来自单图生成的预测空间场，不等于物体真实内部扫描；薄层厚度受稀疏叶节点尺寸限制。颜色/不透明度/深度只是预览模式，不会改变 RF 系数。',tasks:[['rf-section','查看 Z 轴空间薄层'],['rf-alpha','看累积不透明度'],['rf-depth','看相机空间深度'],['rf-density','降低局部密度']],export:'RF ZIP 会保存裁剪、空间薄层、局部密度与颜色；独立加载需要本项目的 RF 渲染器。'}
}[kind];
 $('specialty-workbench').dataset.kind=kind;$('role-eyebrow').textContent=data.eyebrow;$('role-title').textContent=data.title;$('role-description').textContent=data.description;$('specialty-hint').textContent=data.hint;$('export-explanation').textContent=data.export;
 $('specialty-tasks').replaceChildren(...data.tasks.map(([id,label])=>{const b=document.createElement('button');b.type='button';b.dataset.specialTask=id;b.textContent=label;return b;}));
 document.querySelectorAll('.representation-choice').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.chooseKind===kind)));
 $('selection-purpose').textContent=kind==='gaussian'?'选区用于控制高斯外观、点清理或颜色；透明度和大小可在边缘柔化范围内渐变。':kind==='mesh'?'选区直接作用于实际顶点/三角面；用边缘柔化避免突然形成台阶。':'选区作用于稀疏空间叶节点的颜色或密度；空间切片是另一种更直接的场分布检查方式。';
 $('scope-indicator').textContent=drafts[kind].region_enabled?'作用范围：盒形选区 · 预览框线可开关':'作用范围：整个资产';
 $('region_feather-value').textContent=Math.round(drafts[kind].region_feather*100)+'%';
 $('rf-section-settings').hidden=!drafts.radiance_field.rf_section_enabled;$('rf-mode').value=rfMode;
 document.querySelectorAll('.kind-control').forEach(x=>x.hidden=x.dataset.for!==kind);
 $('open-mesh').hidden=kind!=='mesh';$('texture-option').hidden=kind!=='mesh';$('common-transform').querySelector('summary span').textContent=kind==='radiance_field'?'保存为场景变换':'保存进当前资产';
 updateWorkbenchResult(assetStats[kind]);
}
let rfMode='color';
document.querySelectorAll('.rep').forEach(b=>b.onclick=()=>{clearTimeout(editTimer);clearTimeout(requestRender.settle);applyDraft(false);kind=b.dataset.kind;document.querySelectorAll('.rep').forEach(x=>x.classList.toggle('active',x===b));$('edit-kind').textContent=labels[kind];$('export').textContent='导出当前 '+labels[kind]+' ↓';$('representation-description').textContent=descriptions[kind];document.querySelectorAll('.kind-control').forEach(x=>x.hidden=x.dataset.for!==kind);$('preset-kind').textContent={gaussian:'试试：高斯外观',mesh:'试试：表面鼓起',radiance_field:'试试：体场切片'}[kind];populateEdits();syncWorkbench();requestRender();});
document.querySelectorAll('.representation-choice').forEach(b=>b.onclick=()=>document.querySelector('.rep[data-kind="'+b.dataset.chooseKind+'"]').click());
document.querySelectorAll('.rep').forEach(b=>b.addEventListener('click',()=>{$('open-mesh').hidden=kind!=='mesh';}));
function readEdits(){return {...drafts[kind]};}
function outputValue(k,v){if(k.startsWith('rotation'))return Math.round(v)+'°';if(['scale','density','gs_size'].includes(k))return Number(v).toFixed(2)+'×';if(['keep','opacity','tint_strength','region_feather','gs_prune'].includes(k))return Number((v*100).toPrecision(3))+'%';if(k==='smooth')return Math.round(v)+' 次';if(k==='mesh_displace')return Number(v).toFixed(3);return Number(v).toFixed(2);}
function populateEdits(){for(const[k,v]of Object.entries(drafts[kind])){const input=$(k);if(!input)continue;if(input.type==='checkbox')input.checked=Boolean(v);else if(input.type==='color'||input.tagName==='SELECT')input.value=v;else input.value=sliderValue(k,v);const output=$(k+'-value');if(output)output.textContent=outputValue(k,v);}$('region-settings').hidden=!drafts[kind].region_enabled;$('rf-section-settings').hidden=!drafts[kind].rf_section_enabled;updateHistoryButtons();}
function updateHistoryButtons(){const h=editHistory[kind];if($('undo-edit')){$('undo-edit').disabled=!h?.undo.length;$('redo-edit').disabled=!h?.redo.length;}}
function updateWorkbenchResult(stats){
 if(!stats){$('specialty-result').textContent='等待当前表示的实时统计。';return;}
 const n=x=>Number(x||0).toLocaleString('zh-CN');
 let text='';
 if(kind==='gaussian')text=`点基元：${n(stats.primitives)} / ${n(stats.original_primitives)} · 本次清理 ${n(stats.pruned_primitives)} 点 · 当前尺寸 ${outputValue('gs_size',drafts.gaussian.gs_size)}`;
 else if(kind==='mesh')text=`真实网格：${n(stats.vertices)} 顶点 · ${n(stats.faces)} 三角面 · 选区位移 ${outputValue('mesh_displace',drafts.mesh.mesh_displace)}`;
 else text=`稀疏体场：${n(stats.leaves)} / ${n(stats.original_leaves)} 叶节点 · 薄层保留 ${n(stats.section_kept)} · 平均屏幕不透明度 ${(100*(stats.mean_alpha||0)).toFixed(1)}%`;
 $('specialty-result').textContent=text;
}
function commitDraft(render=true,record=true,quality='final'){clearTimeout(editTimer);if(current?.status!=='complete')return false;const edits=readEdits();if(edits.crop_min>=edits.crop_max){editStatus('裁剪下限必须小于上限，请调整范围。','error');return false;}const before=applied[kind];if(JSON.stringify(before)!==JSON.stringify(edits)){if(record){const h=editHistory[kind];h.undo.push(structuredClone(before));if(h.undo.length>80)h.undo.shift();h.redo=[];}applied[kind]=edits;updateHistoryButtons();}if(render)requestRender(quality);return true;}
function applyDraft(render=true){return commitDraft(render,true);}
function restoreEditState(value,target){target.push(structuredClone(applied[kind]));const next=structuredClone(value);applied[kind]=next;drafts[kind]=structuredClone(next);populateEdits();requestRender();}
$('undo-edit').onclick=()=>{const h=editHistory[kind];if(h.undo.length)restoreEditState(h.undo.pop(),h.redo);};
$('redo-edit').onclick=()=>{const h=editHistory[kind];if(h.redo.length)restoreEditState(h.redo.pop(),h.undo);};
function inputEditValue(input){if(input.type==='checkbox')return input.checked;if(input.type==='range')return editValue(input.id,input.value);return input.value;}
function scheduleEdit(input){const key=input.id;drafts[kind][key]=inputEditValue(input);const output=$(key+'-value');if(output)output.textContent=outputValue(key,drafts[kind][key]);if(key==='region_enabled')$('region-settings').hidden=!input.checked;if(key==='rf_section_enabled')$('rf-section-settings').hidden=!input.checked;if(key==='keep'&&kind==='mesh'&&Number(input.value)<99)$('mesh-mode').value='overlay';if(kind==='mesh'&&drafts.mesh.region_enabled&&drafts.mesh.region_action==='tint'&&drafts.mesh.tint_strength>0)$('mesh-mode').value='color';$('scope-indicator').textContent=drafts[kind].region_enabled?'作用范围：盒形选区 · 预览框线可开关':'作用范围：整个资产';if(current?.status!=='complete')return;editStatus('参数已更改 · 正在更新预览…','busy');clearTimeout(editTimer);clearTimeout(requestRender.settle);editTimer=setTimeout(()=>commitDraft(true,true,'preview'),key==='keep'||key==='smooth'||key==='mesh_displace'?240:55);requestRender.settle=setTimeout(()=>commitDraft(true,true,'final'),key==='keep'||key==='smooth'||key==='mesh_displace'?500:210);}
for(const k of Object.keys(defaults)){const input=$(k);if(!input)continue;input.addEventListener('input',()=>scheduleEdit(input));input.addEventListener('change',()=>scheduleEdit(input));}
$('apply-edits').onclick=()=>applyDraft();
$('reset-edits').onclick=()=>{drafts[kind]={...defaults};populateEdits();applyDraft();};
$('preset-rotate').onclick=()=>{drafts[kind].rotation=90;populateEdits();applyDraft();};
$('preset-small').onclick=()=>{drafts[kind].scale=.5;populateEdits();applyDraft();};
$('preset-crop').onclick=()=>{const s=assetStats[kind];drafts[kind].crop_min=defaults.crop_min;drafts[kind].crop_max=s?Math.round((s.z_min+s.z_max)*50)/100:0;populateEdits();applyDraft();};
$('preset-kind').onclick=()=>$('specialty-tasks').querySelector('button')?.click();
$('rf-mode').onchange=()=>{rfMode=$('rf-mode').value;requestRender();};
$('specialty-tasks').onclick=e=>{
 const task=e.target.closest('[data-special-task]')?.dataset.specialTask;if(!task)return;
 const d=drafts[kind],bounds=assetStats[kind];
 const setRegion=()=>{d.region_enabled=true;d.region_action='none';d.region_x=0;d.region_y=0;d.region_z=0;d.region_width=.5;d.region_depth=.5;d.region_height=.5;};
 if(task==='gaussian-soft'){d.region_enabled=false;d.gs_size=1.65;d.opacity=.7;d.gs_prune=0;}
 if(task==='gaussian-prune'){d.region_enabled=false;d.gs_size=1;d.opacity=1;d.gs_prune=.8;}
 if(task==='gaussian-tint'){setRegion();d.region_action='tint';d.tint='#ffc43d';d.tint_strength=.85;d.gs_size=1;d.gs_prune=0;d.opacity=1;}
 if(task==='mesh-bulge'||task==='mesh-press'){setRegion();d.mesh_displace=task==='mesh-bulge'?.075:-.075;d.keep=1;d.smooth=0;$('mesh-mode').value='overlay';}
 if(task==='mesh-wire')$('mesh-mode').value='overlay';
 if(task==='rf-section'){d.rf_section_enabled=true;d.rf_section_axis='z';d.rf_section_center=0;d.rf_section_width=.16;rfMode='alpha';}
 if(task==='rf-alpha')rfMode='alpha';
 if(task==='rf-depth')rfMode='depth';
 if(task==='rf-density'){setRegion();d.density=.18;rfMode='color';}
 if((task==='mesh-bulge'||task==='mesh-press')&&bounds){for(const key of ['region_x','region_y','region_z'])d[key]=(bounds.bounds_min[['region_x','region_y','region_z'].indexOf(key)]+bounds.bounds_max[['region_x','region_y','region_z'].indexOf(key)])/2;}
 populateEdits();syncWorkbench();applyDraft();
};
$('select-upper').onclick=()=>setSelectionHalf('z',1);
$('select-lower').onclick=()=>setSelectionHalf('z',-1);
$('select-all').onclick=()=>{drafts[kind].region_enabled=false;drafts[kind].region_action='none';populateEdits();syncWorkbench();applyDraft();};
function setSelectionHalf(axis,direction){
 const stats=assetStats[kind];if(!stats){toast('请等待当前资产统计完成。');return;}
 const d=drafts[kind],index={x:0,y:1,z:2}[axis],min=stats.bounds_min,max=stats.bounds_max,mid=(min[index]+max[index])/2,half=(max[index]-min[index])/2;
 d.region_enabled=true;d.region_action='none';
 for(let i=0;i<3;i++){const key=['region_x','region_y','region_z'][i],size=max[i]-min[i];d[key]=i===index?mid+direction*half/2:mid;d[['region_width','region_depth','region_height'][i]]=Math.min(1.2,Math.max(.02,i===index?half+.025:size+.025));}
 if(kind==='radiance_field'&&axis==='z')d.rf_section_enabled=false;
 populateEdits();syncWorkbench();applyDraft();
}
$('compare-toggle').onclick=()=>{comparing=!comparing;$('compare-toggle').setAttribute('aria-pressed',String(comparing));$('viewport').classList.toggle('comparing',comparing);originalImage.hidden=true;compareLabels.hidden=true;requestRender();};
$('mesh-mode').onchange=()=>requestRender();$('show_region').onchange=()=>requestRender();
function showAssetStats(stats,view){assetStats[view.kind]=stats;const count=n=>Number(n).toLocaleString('zh-CN');let text;if(view.kind==='mesh')text=count(stats.faces)+' / '+count(stats.original_faces)+' 三角面 · 保留 '+(100*stats.faces/stats.original_faces).toFixed(2)+'% · '+count(stats.vertices)+' 顶点';else if(view.kind==='gaussian')text=count(stats.primitives)+' / '+count(stats.original_primitives)+' Gaussian · 不透明度 '+outputValue('opacity',view.edits.opacity);else text=count(stats.leaves)+' / '+count(stats.original_leaves)+' 空间叶节点 · 密度 '+outputValue('density',view.edits.density);$('asset-stats').textContent=text;if(view.edits.region_enabled)$('selection-count').textContent='盒形范围包含 '+count(stats.selected_elements||0)+' 个元素'+(view.edits.region_action==='remove'?' · 正在删除选区':view.edits.region_action==='keep'?' · 只保留选区':view.edits.region_action==='tint'?' · 应用区域改色':' · 应用局部资产编辑');else if(view.kind==='mesh'&&view.edits.mesh_brush_strokes.length)$('selection-count').textContent='表面笔刷影响 '+count(stats.selected_elements||0)+' 个顶点；推拉和颜色修改已应用';$('scope-indicator').textContent=view.kind==='mesh'&&view.edits.mesh_brush_strokes.length?'作用范围：Mesh 表面笔刷 · '+view.edits.mesh_brush_strokes.length+' 个笔触':view.edits.region_enabled?'作用范围：盒形选区 · '+count(stats.selected_elements||0)+' 个元素':'作用范围：整个资产';if(view.kind==='radiance_field'&&view.edits.rf_section_enabled)$('selection-count').textContent='空间薄层保留 '+count(stats.section_kept)+' / '+count(stats.original_leaves)+' 个叶节点；层厚精度受网格分辨率限制';updateWorkbenchResult(stats);const legend=view.kind==='radiance_field'?({color:'辐射场颜色 · 体渲染合成',alpha:'辐射场累积不透明度 · 白色更遮挡',depth:'相机空间深度 · 红近 / 蓝远'}[view.rf_mode]):view.kind==='mesh'?({normal:'Mesh 表面法线',overlay:'真实三角面线框叠加',wireframe:'真实三角面线框',color:'Mesh 顶点颜色'}[view.mesh_mode]):'Gaussian 点基元 · 可调点大小与透明度';$('render-legend').textContent=legend;$('render-legend').hidden=false;}
async function requestRender(quality='final'){if(current?.status!=='complete')return;renderPending=true;pendingQuality=quality;renderVersion++;if(renderRunning)return;renderRunning=true;$('render-busy').hidden=false;editStatus(quality==='preview'?'交互预览…':'正在生成高清预览…','busy');
 while(renderPending){renderPending=false;const version=renderVersion,id=current.id,resolution=pendingQuality==='preview'?256:512;
 const view={kind,yaw:Number($('yaw').value),pitch:Number($('pitch').value),distance:Number($('distance').value),resolution,background,mesh_mode:$('mesh-mode').value,rf_mode:rfMode,show_region:$('show_region').checked,edits:{...applied[kind]}};
try{const r=await api('/api/tasks/'+id+'/view',jsonPost(view));const stats=JSON.parse(r.headers.get('X-Asset-Stats')||'null');const blob=await r.blob();let originalURL=null;
 if(comparing&&version===renderVersion){const originalView={...view,edits:{...defaults},show_region:false},key=JSON.stringify([id,originalView]);if(originalCache?.key!==key){const originalResponse=await api('/api/tasks/'+id+'/view',jsonPost(originalView));const originalBlob=await originalResponse.blob();if(originalCache)URL.revokeObjectURL(originalCache.url);originalCache={key,url:URL.createObjectURL(originalBlob)};}originalURL=originalCache.url;}
 if(version===renderVersion&&current?.id===id){if(renderURL)URL.revokeObjectURL(renderURL);renderURL=URL.createObjectURL(blob);$('render-image').src=renderURL;$('render-image').hidden=false;if(originalURL){originalImage.src=originalURL;originalImage.hidden=false;compareLabels.hidden=false;}if(stats)showAssetStats(stats,view);editStatus('已更新 · '+resolution+'px · '+(stats?.render_ms??'—')+' ms');$('export-status').replaceChildren();}}
 catch(e){if(version===renderVersion){toast(e.message);editStatus('预览未更新：'+e.message,'error');}}}
 renderRunning=false;$('render-busy').hidden=true;}
for(const id of ['yaw','pitch','distance'])$(id).addEventListener('input',()=>{if($(id+'-value'))$(id+'-value').textContent=$(id).value+'°';clearTimeout(requestRender.timer);requestRender.timer=setTimeout(()=>requestRender('preview'),55);clearTimeout(requestRender.settle);requestRender.settle=setTimeout(()=>requestRender('final'),240);});
$('reset-view').onclick=()=>{$('yaw').value=30;$('pitch').value=15;$('distance').value=2.2;$('yaw-value').textContent='30°';$('pitch-value').textContent='15°';requestRender();};
$('background-toggle').onclick=()=>{background=background==='dark'?'light':'dark';$('viewport').style.background=background==='dark'?'#101721':'#f0f2f7';requestRender();};
let drag=null;$('viewport').onpointerdown=e=>{if(current?.status!=='complete'||e.altKey)return;drag={x:e.clientX,y:e.clientY,yaw:Number($('yaw').value),pitch:Number($('pitch').value)};$('viewport').classList.add('is-dragging');$('viewport').setPointerCapture(e.pointerId);};
$('viewport').onpointermove=e=>{if(!drag)return;let yaw=drag.yaw+(e.clientX-drag.x)*.5;yaw=((yaw+540)%360)-180;let pitch=Math.max(-75,Math.min(75,drag.pitch+(e.clientY-drag.y)*.3));$('yaw').value=yaw;$('pitch').value=pitch;$('yaw-value').textContent=Math.round(yaw)+'°';$('pitch-value').textContent=Math.round(pitch)+'°';clearTimeout(requestRender.timer);requestRender.timer=setTimeout(()=>requestRender('preview'),45);};
$('viewport').onpointerup=()=>{if(drag){clearTimeout(requestRender.timer);drag=null;$('viewport').classList.remove('is-dragging');requestRender('final');}};$('viewport').onpointercancel=()=>{drag=null;$('viewport').classList.remove('is-dragging');requestRender('final');};
$('viewport').addEventListener('wheel',e=>{if(current?.status!=='complete')return;e.preventDefault();$('distance').value=Math.max(1.4,Math.min(4,Number($('distance').value)+Math.sign(e.deltaY)*.1));clearTimeout(requestRender.timer);requestRender.timer=setTimeout(()=>requestRender('preview'),65);clearTimeout(requestRender.settle);requestRender.settle=setTimeout(()=>requestRender('final'),250);},{passive:false});
$('export').onclick=async()=>{if(current?.status!=='complete')return;const edits=readEdits();if(edits.crop_min>=edits.crop_max){toast('裁剪下限必须小于上限');return;}commitDraft(false,true);requestRender();$('export').disabled=true;$('export-status').textContent='导出已排队…';try{let op=await(await api('/api/tasks/'+current.id+'/export',jsonPost({kind,edits,textured:kind==='mesh'&&$('textured').checked,pbr:kind==='mesh'&&$('pbr-enabled').checked,texture_size:Number($('pbr-size').value),roughness:Number($('pbr-roughness').value),metallic:Number($('pbr-metallic').value),pbr_max_faces:Number($('pbr-max-faces').value)}))).json();while(['queued','running'].includes(op.status)){await new Promise(r=>setTimeout(r,1500));op=await(await api('/api/operations/'+op.id)).json();$('export-status').textContent=op.message;}if(op.status==='failed')throw Error(op.message);$('export-status').replaceChildren();const a=document.createElement('a');a.href=op.url;a.textContent=$('pbr-enabled').checked&&kind==='mesh'?'下载 PBR 材质包 ZIP ↓':'下载编辑后的 '+labels[kind]+' 文件 ↓';a.download='';$('export-status').append(a);a.click();}catch(e){toast(e.message);$('export-status').textContent=e.message;}finally{$('export').disabled=false;}};
function showMetrics(m){if(!m)return;$('metrics-panel').hidden=false;$('metrics-cards').innerHTML=`<div class="metric-card"><small>共享生成阶段</small><strong>${m.generation_shared_seconds.toFixed(1)}<span>s</span></strong></div><div class="metric-card"><small>本次显存峰值</small><strong>${(m.peak_allocated_mib/1024).toFixed(2)}<span>GiB</span></strong></div><div class="metric-card"><small>总用时（含预览与保存）</small><strong>${m.total_seconds.toFixed(1)}<span>s</span></strong></div>`;
 $('metrics-table').innerHTML='<table><thead><tr><th>表示</th><th>解码</th><th>原生存储</th><th>渲染中位数</th></tr></thead><tbody>'+Object.keys(labels).map(k=>`<tr><td>${labels[k]}</td><td>${seconds(m.times['decode_'+k])}</td><td>${bytes(m.statistics[k].compressed_npz_bytes)}</td><td>${seconds(m.render_benchmark[k].median)}</td></tr>`).join('')+'</tbody></table>';}
async function refreshExperiments(){const tasks=await(await api('/api/tasks')).json();$('experiment-table').innerHTML=tasks.length?'<table><thead><tr><th>物体</th><th>来源</th><th>状态</th><th>种子 / 步数</th><th>共享生成</th><th></th></tr></thead><tbody>'+tasks.map(t=>`<tr><td>${escapeHTML(t.name)}</td><td>${t.source==='procedural'?'自建合成':'上传图片'}</td><td><span class="status-pill ${t.status==='failed'?'failed':''}">${escapeHTML({complete:'成功',running:'生成中',queued:'排队',failed:'失败',interrupted:'中断'}[t.status]||t.status)}</span></td><td>${t.options.seed} / ${t.options.steps}</td><td>${seconds(t.metrics?.generation_shared_seconds)}</td><td><button class="table-action" data-id="${t.id}">打开 ↗</button></td></tr>`).join('')+'</tbody></table>':'<p class="muted">还没有实验任务。</p>';$('experiment-table').querySelectorAll('button').forEach(b=>b.onclick=()=>{document.querySelector('.nav[data-page=workspace]').click();openTask(b.dataset.id);});const p=await(await api('/api/project')).json();if(p.training)$('training-summary').innerHTML=`<p class="muted">官方 SparseStructureVaeTrainer · ${p.training.samples} 个合成三维样本 · ${p.training.actual_optimizer_calls} 次真实更新 · 检查点重载${p.training.checkpoint_reload_exact?'一致':'待验证'}。<br>用于验证训练链路，不代表完整预训练或收敛质量。</p>`;}
$('refresh-experiments').onclick=()=>refreshExperiments().catch(e=>toast(e.message));
$('rating-form').onsubmit=async e=>{e.preventDefault();if(current?.status!=='complete'){toast('请先打开一个已经完成的资产');return;}const values=Object.fromEntries(new FormData(e.target));for(const k of Object.keys(values))values[k]=Number(values[k]);try{await api('/api/tasks/'+current.id+'/rating',jsonPost({...values,kind,observer:$('observer').value,note:$('rating-note').value}));$('rating-status').textContent=' 已保存 '+labels[kind]+' 的评价';}catch(err){toast(err.message);}};
async function init(){try{const health=await(await api('/api/health')).json();$('connection').textContent=health.model_loaded?'生成模型已就绪':'本地服务已连接';const examples=await(await api('/api/examples')).json();$('examples').innerHTML=examples.map(ex=>`<button title="${escapeHTML(ex.id)}" data-id="${ex.id}"><img src="${ex.url}" alt="${escapeHTML(ex.id)}"></button>`).join('');$('examples').querySelectorAll('button').forEach(b=>b.onclick=e=>{e.preventDefault();exampleId=b.dataset.id;selectedFile=null;selectImage(examples.find(x=>x.id===exampleId).url,exampleId+' · 自建合成物体');});const tasks=await refreshHistory();const latest=tasks.find(t=>t.status==='complete');if(latest)await openTask(latest.id);else{$('apply-edits').disabled=true;$('export').disabled=true;}}catch(e){$('connection').textContent='连接失败';toast(e.message);}}
syncWorkbench();
init();

$('pbr-roughness').oninput=()=>{$('pbr-roughness-value').textContent=Number($('pbr-roughness').value).toFixed(2);};
$('pbr-metallic').oninput=()=>{$('pbr-metallic-value').textContent=Number($('pbr-metallic').value).toFixed(2);};
$('pbr-enabled').onchange=()=>{if($('pbr-enabled').checked)$('textured').checked=false;};
$('textured').onchange=()=>{if($('textured').checked)$('pbr-enabled').checked=false;};

let meshViewer=null;
function meshNativeToGlbMatrix(edits){
 const radians=Math.PI/180;
 const rotation=new THREE.Euler(edits.rotation_x*radians,edits.rotation_y*radians,edits.rotation*radians,'XYZ');
 const transform=new THREE.Matrix4().compose(
  new THREE.Vector3(edits.translate_x,edits.translate_y,edits.translate_z),
  new THREE.Quaternion().setFromEuler(rotation),
  new THREE.Vector3(edits.scale,edits.scale,edits.scale));
 // Native TRELLIS meshes are Z-up. Match the server's native-to-glTF basis
 // change (x, y, z) -> (x, z, -y) before applying brush coordinates.
 return new THREE.Matrix4().makeRotationX(-Math.PI/2).multiply(transform);
}
async function openMeshEditor(enableBrush=false){
 if(current?.status!=='complete')return;
 $('open-mesh').disabled=true;
 try{
  commitDraft(false,true);
  const edits=readEdits();
  let op=await(await api('/api/tasks/'+current.id+'/export',jsonPost({
   kind:'mesh',edits,textured:false,pbr:false,
   texture_size:Number($('pbr-size').value),
   roughness:Number($('pbr-roughness').value),
   metallic:Number($('pbr-metallic').value)
  }))).json();
  while(['queued','running'].includes(op.status)){
   await new Promise(resolve=>setTimeout(resolve,500));
   op=await(await api('/api/operations/'+op.id)).json();
  }
  if(op.status!=='complete')throw Error(op.message);
  const {showMesh}=await import('/static/mesh-viewer.js');
  $('mesh-dialog').showModal();
  if(meshViewer)meshViewer.dispose();
  const transform=meshNativeToGlbMatrix(edits);
  const previewCenters=drafts.mesh.mesh_brush_strokes.map(stroke=>
   new THREE.Vector3(...stroke.center).applyMatrix4(transform).toArray());
  meshViewer=await showMesh($('mesh-live'),op.url,{
   onBrushPoint:()=>{$('mesh-brush-count').textContent='已选 '+(meshViewer?.getBrushPointsWorld().length||0)+' 个笔刷点';},
   brushRadius:Number($('mesh-brush-radius').value)*edits.scale
  });
  meshViewer.setBrushPoints(previewCenters,Number($('mesh-brush-radius').value)*edits.scale);
  if(enableBrush){meshViewer.setBrushEnabled(true);$('mesh-brush-toggle').dataset.enabled='true';$('mesh-brush-toggle').textContent='结束表面选择';}
 }catch(e){toast(e.message);}
 finally{$('open-mesh').disabled=false;}
}
$('open-mesh').onclick=()=>openMeshEditor();
$('mesh-close').onclick=()=>{$('mesh-dialog').close();meshViewer?.dispose();meshViewer=null;};
$('mesh-wireframe').onclick=()=>meshViewer?.toggleWireframe();
$('mesh-brush-toggle').onclick=async()=>{
 if(!meshViewer){await openMeshEditor(true);return;}
 const enabled=$('mesh-brush-toggle').dataset.enabled!=='true';
 $('mesh-brush-toggle').dataset.enabled=String(enabled);
 $('mesh-brush-toggle').textContent=enabled?'结束表面选择':'开始选择表面';
 meshViewer.setBrushEnabled(enabled);
};
$('mesh-brush-radius').oninput=()=>{
 $('mesh-brush-radius-value').textContent=Number($('mesh-brush-radius').value).toFixed(3);
 meshViewer?.setBrushRadius(Number($('mesh-brush-radius').value)*drafts.mesh.scale);
};
$('mesh-brush-undo').onclick=()=>{
 const points=meshViewer?.getBrushPointsWorld()||[];
 points.pop();meshViewer?.setBrushPoints(points,Number($('mesh-brush-radius').value)*drafts.mesh.scale);
 $('mesh-brush-count').textContent=points.length?'已选 '+points.length+' 个笔刷点':'未选表面';
};
$('mesh-brush-clear').onclick=()=>{
 meshViewer?.setBrushPoints([],Number($('mesh-brush-radius').value)*drafts.mesh.scale);
 $('mesh-brush-count').textContent='未选表面';
};
$('mesh-brush-apply').onclick=()=>{
 if(!meshViewer){toast('请先打开 Mesh 自由查看窗口，再用笔刷选择表面。');return;}
 const worldPoints=meshViewer.getBrushPointsWorld();
 if(!worldPoints.length){toast('先在模型表面拖动笔刷进行选择。');return;}
 const glbToNative=meshNativeToGlbMatrix(drafts.mesh).invert();
 const radius=Number($('mesh-brush-radius').value);
 const strokes=worldPoints.map(point=>({
  center:new THREE.Vector3(...point).applyMatrix4(glbToNative).toArray(),
  radius
 }));
 drafts.mesh.mesh_brush_strokes=[...drafts.mesh.mesh_brush_strokes,...strokes].slice(-256);
 drafts.mesh.region_enabled=false;
 populateEdits();commitDraft(true,true);
 $('mesh-brush-count').textContent='已应用 '+strokes.length+' 个笔刷点，可调整鼓起/压入强度';
 meshViewer?.dispose();meshViewer=null;$('mesh-brush-toggle').dataset.enabled='false';$('mesh-brush-toggle').textContent='打开笔刷窗口';
 openMeshEditor();
};
$('mesh-dialog').addEventListener('cancel',()=>{meshViewer?.dispose();meshViewer=null;});
