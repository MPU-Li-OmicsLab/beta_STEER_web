import {loadRuntime,runtimeInfo,buildFrozenState,runInference,HIER_ACTIONS,HIGH_ACTIONS,LOW_ACTIONS,normalizeRegimenSignature,normalizeBetaIdentity} from './inference.js';

let timelineRows=[];
let currentCsvText='';
let lastOutput=null;

const $=s=>document.querySelector(s);
const $$=s=>[...document.querySelectorAll(s)];
const fmt=(x,d=3)=>Number.isFinite(x)?Number(x).toFixed(d):'—';
const pct=x=>Number.isFinite(x)?`${(100*x).toFixed(1)}%`:'—';
const yesno=x=>x?'Yes':'No';

function toast(msg){const t=$('#toast');t.textContent=msg;t.classList.add('show');setTimeout(()=>t.classList.remove('show'),2200);}

function parseCsv(text){
  const rows=[];let row=[],cell='',q=false;
  for(let i=0;i<text.length;i++){
    const c=text[i];
    if(q){if(c==='"'&&text[i+1]==='"'){cell+='"';i++;}else if(c==='"')q=false;else cell+=c;}
    else{if(c==='"')q=true;else if(c===','){row.push(cell);cell='';}else if(c==='\n'){row.push(cell);rows.push(row);row=[];cell='';}else if(c!=='\r')cell+=c;}
  }
  if(cell.length||row.length){row.push(cell);rows.push(row);}
  if(!rows.length)return [];
  const head=rows[0].map(x=>x.trim());
  const idx={t:head.indexOf('time_from_t0_hours'),m:head.indexOf('measurement'),v:head.indexOf('value')};
  if(Object.values(idx).some(i=>i<0))throw new Error('CSV must contain time_from_t0_hours, measurement, and value.');
  return rows.slice(1).map(r=>({time_from_t0_hours:(r[idx.t]??'').trim(),measurement:(r[idx.m]??'').trim(),value:(r[idx.v]??'').trim()})).filter(r=>r.time_from_t0_hours||r.measurement||r.value);
}

async function loadCsvFile(file){
  if(!file)return;
  const text=await file.text(); const rows=parseCsv(text); timelineRows=rows;currentCsvText=text;
  const valid=rows.filter(r=>Number.isFinite(Number(r.time_from_t0_hours))&&r.measurement&&Number.isFinite(Number(r.value)));
  $('#file-name').textContent=file.name;$('#file-count').textContent=`${valid.length} numeric rows`;$('#upload-meta').hidden=false;$('#download-uploaded').hidden=false;updateValidation();toast('Timeline loaded');
}

function collectForm(){
  const ids=['decision_hour','sex_raw','age_years','weight_kg','height_cm','bmi','admission_type','race_ethnicity','charlson','chronic_kidney_disease','chronic_liver_disease','copd','diabetes','heart_failure','hypertension','immunosuppression','malignancy','current_regimen_signature','current_beta_lactam_identity','current_n_drugs','current_n_beta_lactams','current_beta_lactam_masi_min','current_beta_lactam_masi_max','current_is_carbapenem','current_is_anti_pseudomonal_beta_lactam','current_is_anti_mrsa','current_is_anaerobic_addon','current_is_atypical_coverage','current_is_aminoglycoside','current_is_fluoroquinolone','current_is_polymyxin','hours_since_last_regimen_change','same_regimen_streak_hours','regimen_change_count_since_t0','regimen_changed_vs_previous_node','regimen_comparison_available','regimen_state_available','regimen_state_uncertain','interval_actual_discordance_flag'];
  const o={};for(const id of ids){const el=$(`#${id}`);if(el)o[id]=el.value;}return o;
}

function validationErrors(){
  const f=collectForm(),e=[];
  if(!f.decision_hour)e.push('Select a decision time.');
  if(!f.sex_raw)e.push('Select sex.');
  if(!Number.isFinite(Number(f.age_years)))e.push('Enter age.');
  if(!Number.isFinite(Number(f.current_n_drugs)))e.push('Enter active antibacterials.');
  if(!Number.isFinite(Number(f.current_n_beta_lactams)))e.push('Enter active β-lactams.');
  if(Number(f.current_n_beta_lactams)>0&&!f.current_beta_lactam_identity.trim())e.push('Enter the current β-lactam identity.');
  if(!f.current_regimen_signature.trim())e.push('Enter the current regimen signature.');
  if(!timelineRows.length)e.push('Upload a timeline CSV.');
  return e;
}
function updateValidation(){const e=validationErrors(),b=$('#run-btn'),v=$('#validation');b.disabled=e.length>0||!runtimeInfo();v.textContent=e.length?e[0]:'Inputs ready for local calculation.';v.classList.toggle('error',e.length>0);}

function actionMeta(key){return runtimeInfo().meta.actions.find(a=>a.key===key)||{code:'Ø',title:key,description:''};}
function robustNames(mask){return HIER_ACTIONS.filter((_,i)=>mask[i]);}
function modeLabel(mode){return ({SINGLE_ACTION_CONFIDENT:'Single action · confident',SINGLE_ACTION_REVIEW_REQUIRED:'Single action · review required',SET_VALUED_ASSIST:'Set-valued assist',ABSTAIN_NO_SAFE_ACTION:'Abstain · no safe action',ABSTAIN_OOD:'Abstain · OOD',ABSTAIN_UNCERTAINTY:'Abstain · uncertainty'})[mode]||mode;}

function renderResult(result,audit,state){
  lastOutput={result,audit,state,generated_at:new Date().toISOString()};
  const u=result.uncertainty,s=result.safety,p=result.policy;
  const abstain=u.mode.startsWith('ABSTAIN');
  const primary=abstain?'':u.primary;
  const am=primary?actionMeta(primary):{code:'Ø',title:u.mode==='ABSTAIN_OOD'?'Abstain — state out of distribution':u.mode==='ABSTAIN_NO_SAFE_ACTION'?'Abstain — no physiologically safe action':'Abstain — uncertainty too high',description:'No single model-supported action is displayed for this state.'};
  $('#result-empty').style.display='none';$('#result-content').classList.add('show');
  $('#rec-code').textContent=am.code;$('#rec-action').textContent=am.title;$('#rec-desc').textContent=am.description;$('#mode-badge').textContent=modeLabel(u.mode);
  $('#metric-robust').textContent=String(u.robust.filter(Boolean).length);$('#metric-safe').textContent=String(s.safe.filter(Boolean).length);$('#metric-ood').textContent=u.ood?'OOD':'In range';
  $('#metric-ood').className=u.ood?'bad':'good';
  const robust=robustNames(u.robust),assist=robustNames(u.assist);const set=$('#set-row');set.innerHTML='';
  for(const a of robust){const m=actionMeta(a),sp=document.createElement('span');sp.className='pill';sp.textContent=`${m.code} ${m.short}`;if(u.advisory[HIER_ACTIONS.indexOf(a)])sp.classList.add('warn');set.appendChild(sp);}
  if(!robust.length){const sp=document.createElement('span');sp.className='pill';sp.textContent='No robust action retained';set.appendChild(sp);}
  $('#status-ood').textContent=`${fmt(u.dist,2)} / ${fmt(runtimeInfo().thresholds.OOD.threshold,2)}`;$('#status-ood').className=u.ood?'bad':'good';
  $('#status-observed').textContent=`${audit.observedDynamicVariables} variables`;$('#status-observed').className=audit.observedDynamicVariables>0?'good':'bad';
  $('#status-advisory').textContent=u.advisory.some(Boolean)?'Present':'None';$('#status-advisory').className=u.advisory.some(Boolean)?'warn-text':'good';
  const mini=$('#candidate-mini');mini.innerHTML='';
  HIER_ACTIONS.forEach((a,i)=>{const m=actionMeta(a),line=document.createElement('div');line.className='candidate-line';const tag=u.robust[i]?'robust':s.safe[i]?'safe':'no';line.innerHTML=`<span class="code">${m.code}</span><div><div style="display:flex;justify-content:space-between;gap:6px"><span>${m.short}</span><strong>${pct(p.piHier[i])}</strong></div><div class="bar"><i style="width:${Math.max(0,Math.min(100,p.piHier[i]*100))}%"></i></div></div><span class="tag ${tag}">${u.robust[i]?'Robust':s.safe[i]?'Safe':'Filtered'}</span><span class="tag ${p.leafSupport[i]?'safe':'no'}">${p.leafSupport[i]?'Support':'No sup.'}</span>`;mini.appendChild(line);});
  renderTable(result);
  $('#tech-ood').textContent=`${fmt(u.dist,4)} (threshold ${fmt(runtimeInfo().thresholds.OOD.threshold,4)})`;
  $('#tech-entropy').textContent=`${fmt(u.pent,4)} (threshold ${fmt(runtimeInfo().thresholds.policy_entropy_threshold,4)})`;
  $('#tech-support').textContent=p.leafSupport.map((v,i)=>v?actionMeta(HIER_ACTIONS[i]).code:'').filter(Boolean).join(', ')||'None';
  $('#tech-assist').textContent=assist.map(a=>actionMeta(a).code).join(', ')||'None';
  $('#tech-robust').textContent=robust.map(a=>actionMeta(a).code).join(', ')||'None';
  $('#tech-reasons').textContent=u.reasons.join(' · ')||'None';
  $('#reason-list').innerHTML=u.reasons.length?`Reason codes: ${u.reasons.map(x=>`<code>${x}</code>`).join(' ')}`:'No global uncertainty reason codes.';
  $('#ignored-note').textContent=audit.ignoredStructural.length?`Ignored under the frozen MIMIC-IV structural profile: ${audit.ignoredStructural.map(k=>runtimeInfo().meta.measurements[k]||k).join(', ')}.`:'';
  $('#download-state').disabled=false;
  setTimeout(()=>$('#recommendation').scrollIntoView({behavior:'smooth',block:'start'}),80);
}

function renderTable(r){
  const tb=$('#candidate-table-body');tb.innerHTML='';const T=runtimeInfo().thresholds;
  HIER_ACTIONS.forEach((a,i)=>{const m=actionMeta(a),tr=document.createElement('tr');let qsd,sofa='—',risk='—',rollback='—',adv='—';
    if(a==='Maintain')qsd=r.uncertainty.mc.high[0].sd;else if(a==='Rescue')qsd=r.uncertainty.mc.high[2].sd;else{const j=i-1,sa=r.safety.endpoints.sofa24[a],rr=r.safety.endpoints.rescue72[a];qsd=Math.max(r.uncertainty.mc.high[1].sd,r.uncertainty.mc.low[j].sd);sofa=fmt(sa.rdUcb,4);risk=pct(sa.riskReduceMean);rollback=pct(rr.riskReduceMean);adv=r.uncertainty.advisory[i]?(r.uncertainty.advisoryReason[a]||'Review'):'—';}
    tr.innerHTML=`<td><strong>${m.code}</strong></td><td>${m.short}</td><td>${pct(r.policy.muHier[i])}</td><td>${pct(r.policy.piHier[i])}</td><td>${r.policy.leafSupport[i]?'Yes':'No'}</td><td>${r.safety.safe[i]?'Yes':'No'}</td><td>${r.uncertainty.robust[i]?'Yes':'No'}</td><td>${fmt(qsd,4)}</td><td>${sofa}</td><td>${risk}</td><td>${rollback}</td><td>${adv}</td>`;tb.appendChild(tr);});
}

function run(){
  try{
    const e=validationErrors();if(e.length){toast(e[0]);return;}
    const form=collectForm();const built=buildFrozenState(form,timelineRows);if(built.audit.observedDynamicVariables<1)throw new Error('No model-eligible dynamic measurement is available at this decision time.');
    const result=runInference(built.state);renderResult(result,built.audit,built.state);
  }catch(err){console.error(err);$('#validation').textContent=err.message||String(err);$('#validation').classList.add('error');toast('Calculation could not be completed');}
}

function populateOptions(){
  const meta=runtimeInfo().meta;
  for(const h of meta.decision_hours){const o=document.createElement('option');o.value=h;o.textContent=`${h} h`;$('#decision_hour').appendChild(o);}
  for(const x of meta.categorical_options.admission_type||[]){const o=document.createElement('option');o.value=x;o.textContent=x;$('#admission_type').appendChild(o);}
  for(const x of meta.categorical_options.race_ethnicity||[]){if(x==='')continue;const o=document.createElement('option');o.value=x;o.textContent=x;$('#race_ethnicity').appendChild(o);}
  const bd=$('#beta-list'),rd=$('#regimen-list');for(const x of meta.categorical_options.current_beta_lactam_identity||[]){if(!x)continue;const o=document.createElement('option');o.value=x;bd.appendChild(o);}for(const x of meta.categorical_options.current_regimen_signature||[]){if(!x)continue;const o=document.createElement('option');o.value=x;rd.appendChild(o);}
  $('#model-hash').textContent=meta.model_integrity.recovered_critic_sha256.slice(0,16)+'…';
}

function loadDemo(){
  const vals={decision_hour:'48',sex_raw:'Male',age_years:'65',weight_kg:'75',height_cm:'175',current_regimen_signature:'piperacillin_tazobactam|vancomycin',current_beta_lactam_identity:'piperacillin_tazobactam',current_n_drugs:'2',current_n_beta_lactams:'1',current_beta_lactam_masi_min:'8',current_beta_lactam_masi_max:'8',current_is_carbapenem:'0',current_is_anti_pseudomonal_beta_lactam:'1',current_is_anti_mrsa:'1',current_is_anaerobic_addon:'0',current_is_atypical_coverage:'0',current_is_aminoglycoside:'0',current_is_fluoroquinolone:'0',current_is_polymyxin:'0',hours_since_last_regimen_change:'24',regimen_change_count_since_t0:'0',regimen_changed_vs_previous_node:'0'};
  for(const [k,v] of Object.entries(vals)){const el=$(`#${k}`);if(el)el.value=v;}
  timelineRows=[{time_from_t0_hours:'46',measurement:'Heart rate',value:'92'},{time_from_t0_hours:'47',measurement:'Mean arterial pressure',value:'74'},{time_from_t0_hours:'45',measurement:'Serum creatinine',value:'1.1'},{time_from_t0_hours:'44',measurement:'White blood cell count',value:'11.2'},{time_from_t0_hours:'43',measurement:'Sequential Organ Failure Assessment (SOFA) score',value:'5'},{time_from_t0_hours:'22',measurement:'Sequential Organ Failure Assessment (SOFA) score',value:'6'},{time_from_t0_hours:'47',measurement:'Peripheral oxygen saturation (SpO2)',value:'96'},{time_from_t0_hours:'47',measurement:'Fraction of inspired oxygen (FiO2)',value:'0.4'},{time_from_t0_hours:'45',measurement:'Blood urea nitrogen',value:'22'},{time_from_t0_hours:'45',measurement:'Serum sodium',value:'139'},{time_from_t0_hours:'45',measurement:'Serum potassium',value:'4.2'},{time_from_t0_hours:'45',measurement:'Platelet count',value:'210'}];
  currentCsvText='time_from_t0_hours,measurement,value\n'+timelineRows.map(r=>`${r.time_from_t0_hours},"${r.measurement}",${r.value}`).join('\n');$('#file-name').textContent='demo_timeline.csv';$('#file-count').textContent=`${timelineRows.length} numeric rows`;$('#upload-meta').hidden=false;$('#download-uploaded').hidden=false;updateValidation();toast('Demo example loaded');
}

function downloadBlob(text,name,type='text/plain'){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;document.body.appendChild(a);a.click();setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove();},200);}

async function init(){
  try{await loadRuntime('.');populateOptions();$('#runtime-status').textContent='Frozen runtime loaded · local browser inference';$('#runtime-status').classList.add('ok');updateValidation();}
  catch(e){console.error(e);$('#runtime-status').textContent='Runtime failed to load. Open this site through GitHub Pages or a local web server.';$('#validation').textContent='Model runtime unavailable.';$('#validation').classList.add('error');}
  $$('input,select').forEach(el=>el.addEventListener('input',updateValidation));
  $('#run-btn').addEventListener('click',run);$('#demo-btn').addEventListener('click',loadDemo);
  const input=$('#csv-file'),box=$('#upload-box');$('#choose-file').addEventListener('click',()=>input.click());input.addEventListener('change',()=>loadCsvFile(input.files[0]));
  ['dragenter','dragover'].forEach(ev=>box.addEventListener(ev,e=>{e.preventDefault();box.classList.add('drag');}));['dragleave','drop'].forEach(ev=>box.addEventListener(ev,e=>{e.preventDefault();box.classList.remove('drag');}));box.addEventListener('drop',e=>loadCsvFile(e.dataTransfer.files[0]));
  $('#download-uploaded').addEventListener('click',()=>downloadBlob(currentCsvText,'betaSTEER_uploaded_timeline.csv','text/csv'));
  $('#download-state').addEventListener('click',()=>{if(lastOutput)downloadBlob(JSON.stringify(lastOutput,null,2),'betaSTEER_result_audit.json','application/json');});
}

document.addEventListener('DOMContentLoaded',init);
