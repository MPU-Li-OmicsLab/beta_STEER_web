// beta-STEER browser inference core — no external dependencies.
// Deterministic backbone, physiologic safety and OOD are exact translations
// of the frozen Python pipeline. The 64-draw critic dropout layer uses a
// reproducible browser PRNG (not PyTorch CUDA RNG), so near an uncertainty
// threshold the browser result should be treated as review-required.

export const HIGH_ACTIONS = ['Maintain','Reduce','Rescue'];
export const LOW_ACTIONS = ['A1','A2','A3','A4'];
export const HIER_ACTIONS = ['Maintain','Reduce_A1','Reduce_A2','Reduce_A3','Reduce_A4','Rescue'];
const REDUCE = 1;
const EPS = 1e-12;

let RUNTIME = null;

export async function loadRuntime(base='.') {
  if (RUNTIME) return RUNTIME;
  const getJson = async p => {
    const r = await fetch(`${base}/${p}`); if (!r.ok) throw new Error(`Could not load ${p}: ${r.status}`); return await r.json();
  };
  const [manifest, preprocessor, meta, safety, ood, thresholds, policySpec, safetySpec, weightsResp] = await Promise.all([
    getJson('model/neural_manifest.json'),
    getJson('model/preprocessor.json'),
    getJson('model/runtime_meta.json'),
    getJson('model/safety_models.json'),
    getJson('model/ood_reference.json'),
    getJson('model/uncertainty_thresholds.json'),
    getJson('model/policy_spec.json'),
    getJson('model/safety_spec.json'),
    fetch(`${base}/model/neural_weights.bin`),
  ]);
  if (!weightsResp.ok) throw new Error(`Could not load neural weights: ${weightsResp.status}`);
  const weights = await weightsResp.arrayBuffer();
  const tensors = {};
  for (const [name, spec] of Object.entries(manifest.tensors)) {
    tensors[name] = new Float32Array(weights, spec.offset_bytes, spec.length);
  }
  RUNTIME = {manifest,preprocessor,meta,safety,ood,thresholds,policySpec,safetySpec,tensors};
  return RUNTIME;
}

export function runtimeInfo() { return RUNTIME; }

function clamp(x,a,b){ return Math.max(a,Math.min(b,x)); }
function sigmoid(x){ if (x>=0){const z=Math.exp(-x);return 1/(1+z);} const z=Math.exp(x);return z/(1+z); }
function softmax(x){ const m=Math.max(...x); const e=x.map(v=>Math.exp(v-m)); const s=e.reduce((a,b)=>a+b,0); return e.map(v=>v/s); }
function normalizeMasked(p, mask){ let s=0; const out=p.map((v,i)=>mask[i]?Math.max(0,v):0); for(const v of out)s+=v; if(!(s>0)) return out.map(()=>NaN); return out.map(v=>v/s); }
function argmax(arr){ let j=0,b=-Infinity; for(let i=0;i<arr.length;i++){if(Number.isFinite(arr[i])&&arr[i]>b){b=arr[i];j=i;}} return j; }
function mean(arr){return arr.reduce((a,b)=>a+b,0)/arr.length;}
function sampleSd(arr){if(arr.length<2)return NaN; const m=mean(arr); let s=0; for(const x of arr){const d=x-m;s+=d*d;} return Math.sqrt(s/(arr.length-1));}
function finiteMeanSd(arr){const x=arr.filter(Number.isFinite); if(!x.length)return {mean:NaN,sd:NaN,n:0}; return {mean:mean(x),sd:x.length>=2?sampleSd(x):NaN,n:x.length};}

// High-accuracy erf approximation sufficient for PyTorch GELU parity at browser precision.
function erf(x){
  const sign=x<0?-1:1, ax=Math.abs(x);
  const t=1/(1+0.3275911*ax);
  const y=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t*Math.exp(-ax*ax);
  return sign*y;
}
function gelu(x){ return 0.5*x*(1+erf(x/Math.SQRT2)); }

function tensor(name){ const t=RUNTIME.tensors[name]; if(!t) throw new Error(`Missing tensor ${name}`); return t; }
function shape(name){return RUNTIME.manifest.tensors[name].shape;}
function linear(x, wName, bName){
  const W=tensor(wName), b=tensor(bName), sh=shape(wName), rows=sh[0], cols=sh[1];
  if(x.length!==cols)throw new Error(`linear ${wName}: ${x.length} != ${cols}`);
  const y=new Array(rows);
  for(let r=0;r<rows;r++){let s=b[r], off=r*cols; for(let c=0;c<cols;c++)s+=W[off+c]*x[c]; y[r]=s;}
  return y;
}
function layerNorm(x,wName,bName,eps=1e-5){
  const g=tensor(wName), b=tensor(bName); let m=0; for(const v of x)m+=v; m/=x.length; let vv=0; for(const v of x){const d=v-m;vv+=d*d;} vv/=x.length; const inv=1/Math.sqrt(vv+eps); return x.map((v,i)=>(v-m)*inv*g[i]+b[i]);
}
function embedding(prefix, idx, catIndex){
  const name=`${prefix}.embeddings.${catIndex}.weight`, W=tensor(name), sh=shape(name), rows=sh[0], cols=sh[1];
  const i=(idx>=0&&idx<rows)?idx:0; const off=i*cols; return Array.from(W.subarray(off,off+cols));
}
function encode(prefix, numeric, cats){
  const parts=[...numeric];
  for(let j=0;j<cats.length;j++)parts.push(...embedding(prefix,cats[j],j));
  let h=linear(parts,`${prefix}.input.0.weight`,`${prefix}.input.0.bias`);
  h=layerNorm(h,`${prefix}.input.1.weight`,`${prefix}.input.1.bias`).map(gelu);
  for(let k=0;k<2;k++){
    let r=linear(h,`${prefix}.blocks.${k}.net.0.weight`,`${prefix}.blocks.${k}.net.0.bias`);
    r=layerNorm(r,`${prefix}.blocks.${k}.net.1.weight`,`${prefix}.blocks.${k}.net.1.bias`).map(gelu);
    r=linear(r,`${prefix}.blocks.${k}.net.4.weight`,`${prefix}.blocks.${k}.net.4.bias`);
    h=layerNorm(h.map((v,i)=>v+r[i]),`${prefix}.blocks.${k}.norm.weight`,`${prefix}.blocks.${k}.norm.bias`);
  }
  let z=linear(h,`${prefix}.to_latent.0.weight`,`${prefix}.to_latent.0.bias`);
  z=layerNorm(z,`${prefix}.to_latent.1.weight`,`${prefix}.to_latent.1.bias`).map(gelu);
  return z;
}
function qHidden(z, head){
  let h=linear(z,`critic.${head}.0.weight`,`critic.${head}.0.bias`);
  return layerNorm(h,`critic.${head}.1.weight`,`critic.${head}.1.bias`).map(gelu);
}
function qEvalFromHidden(h,head){return linear(h,`critic.${head}.4.weight`,`critic.${head}.4.bias`);}

export function preprocessState(state){
  const p=RUNTIME.preprocessor; const values=[], missing=[];
  for(const c of p.numeric_cols){
    const key=c.slice(3), med=Number(p.numeric_medians[c]), scale=Number(p.numeric_scales[c]);
    let x=state[key], miss=(x===null||x===undefined||x===''||!Number.isFinite(Number(x)));
    x=miss?med:Number(x); values.push(clamp((x-med)/scale,-p.clip_value,p.clip_value)); missing.push(miss?1:0);
  }
  const cats=[];
  for(const c of p.categorical_cols){
    const key=c.slice(3), mp=p.categorical_vocab[c], val=state[key];
    if(val===null||val===undefined||val==='') cats.push(1); else cats.push(Object.prototype.hasOwnProperty.call(mp,String(val))?mp[String(val)]:0);
  }
  return {numeric:[...values,...missing],cats};
}

function behaviorAndCritic(state){
  const x=preprocessState(state);
  const zBehavior=encode('behavior',x.numeric,x.cats);
  const zCritic=encode('critic.encoder',x.numeric,x.cats);
  const muHigh=softmax(linear(zBehavior,'behavior.high_head.weight','behavior.high_head.bias'));
  const muLow=softmax(linear(zBehavior,'behavior.reduce_head.weight','behavior.reduce_head.bias'));
  const qhHidden=qHidden(zCritic,'q_high'), qlHidden=qHidden(zCritic,'q_low');
  const qHighRaw=qEvalFromHidden(qhHidden,'q_high');
  const qLow=qEvalFromHidden(qlHidden,'q_low');
  return {x,zBehavior,zCritic,muHigh,muLow,qhHidden,qlHidden,qHighRaw,qLow};
}

function supportMasks(muH,muL){
  const ps=RUNTIME.policySpec, hmax=Math.max(...muH), lmax=Math.max(...muL);
  const hm=muH.map(v=>v>=ps.support_contract.high_absolute && v/Math.max(hmax,EPS)>=ps.support_contract.high_relative);
  const joint=muL.map(v=>muH[REDUCE]*v);
  const lm=muL.map((v,i)=>v/Math.max(lmax,EPS)>=ps.support_contract.low_relative && joint[i]>=ps.support_contract.joint_absolute);
  hm[REDUCE]=hm[REDUCE]&&lm.some(Boolean);
  if(!hm.some(Boolean))throw new Error('Frozen support contract yielded zero feasible high-level actions.');
  return {high:hm,low:lm,joint};
}
function restrictBehavior(mu,mask){const p=mu.map((v,i)=>mask[i]?v:0),s=p.reduce((a,b)=>a+b,0);if(!(s>0))throw new Error('Support restriction yielded zero mass');return p.map(v=>v/s);}
function klImprove(mu,q,mask,temp,maxLog){
  const vmu=mu.reduce((s,v,i)=>s+v*q[i],0), adv=q.map(v=>v-vmu), logits=q.map((_,i)=>mask[i]?Math.log(Math.max(mu[i],1e-12))+clamp(adv[i]/temp,-maxLog,maxLog):-1e12);
  let pi=softmax(logits).map((v,i)=>mask[i]?v:0); const den=pi.reduce((a,b)=>a+b,0);pi=pi.map(v=>v/Math.max(den,1e-12)); return {pi,adv,vmu,qpi:pi.reduce((s,v,i)=>s+v*q[i],0)};
}
function hierProb(ph,pl){const o=[ph[0],ph[1]*pl[0],ph[1]*pl[1],ph[1]*pl[2],ph[1]*pl[3],ph[2]],s=ph[0]+ph[1]+ph[2];return o.map(v=>v/s);}
function backbonePolicy(core){
  const ps=RUNTIME.policySpec, masks=supportMasks(core.muHigh,core.muLow), lowActive=masks.low.some(Boolean);
  const muLowSupported=lowActive?restrictBehavior(core.muLow,masks.low):core.muLow.slice();
  const lowImp=lowActive?klImprove(muLowSupported,core.qLow,masks.low,ps.temperature_low,ps.max_log_ratio):{pi:core.muLow.slice(),adv:core.qLow.map((q,i)=>q-core.muLow.reduce((s,v,j)=>s+v*core.qLow[j],0))};
  const piLow=lowImp.pi;
  const qHighEff=core.qHighRaw.slice(); qHighEff[1]=piLow.reduce((s,v,i)=>s+v*core.qLow[i],0);
  const muHighSupported=restrictBehavior(core.muHigh,masks.high);
  const highImp=klImprove(muHighSupported,qHighEff,masks.high,ps.temperature_high,ps.max_log_ratio);
  const muHier=hierProb(core.muHigh,core.muLow), piHier=hierProb(highImp.pi,piLow);
  const leafSupport=[masks.high[0],masks.high[1]&&masks.low[0],masks.high[1]&&masks.low[1],masks.high[1]&&masks.low[2],masks.high[1]&&masks.low[3],masks.high[2]];
  return {masks,muHighSupported,muLowSupported,piHigh:highImp.pi,piLow,qHighEff,muHier,piHier,leafSupport,recommended:HIER_ACTIONS[argmax(piHier)]};
}

function safeLogit(p){p=clamp(p,1e-6,1-1e-6);return Math.log(p/(1-p));}
function safetyOne(bundle,z,treat){
  if(!bundle.valid)return NaN;
  const zs=z.map((v,i)=>(v-bundle.scaler_mean[i])/bundle.scaler_scale[i]);
  let s=bundle.intercept; for(let i=0;i<128;i++)s+=bundle.coef[i]*zs[i]; s+=bundle.coef[128]*(treat?1:0);
  let p=sigmoid(s); if(bundle.calibrator)p=sigmoid(bundle.calibrator.intercept+bundle.calibrator.coef*safeLogit(p)); return clamp(p,1e-6,1-1e-6);
}
function safetyInference(zBehavior,policy){
  const S=RUNTIME.safety, mu=policy.muHier, out={};
  for(const endpoint of ['sofa24','rescue72']){
    out[endpoint]={};
    for(let j=0;j<4;j++){
      const a=`Reduce_A${j+1}`, muM=mu[0], muA=mu[j+1], den=muM+muA, e=den>0?muA/den:NaN;
      const common=policy.leafSupport[0]&&policy.leafSupport[j+1]&&Number.isFinite(e)&&muM>=S.pairwise_action_prob_min&&muA>=S.pairwise_action_prob_min&&e>=S.pairwise_propensity_min&&e<=S.pairwise_propensity_max;
      const r0=[],r1=[],rd=[];
      for(const mem of S.members){const b=mem.models[`${endpoint}|${a}`]; if(common&&b&&b.valid){const p0=safetyOne(b,zBehavior,false),p1=safetyOne(b,zBehavior,true);r0.push(p0);r1.push(p1);rd.push(p1-p0);}}
      const A=finiteMeanSd(r0),B=finiteMeanSd(r1),D=finiteMeanSd(rd);
      out[endpoint][a]={commonSupportAllMembers:common,riskMaintainMean:A.mean,riskMaintainSd:A.sd,riskReduceMean:B.mean,riskReduceSd:B.sd,rdMean:D.mean,rdSd:D.sd,validN:D.n,rdUcb:Number.isFinite(D.sd)?D.mean+S.ucb_z*D.sd:NaN,pairwisePropensity:e};
    }
  }
  const safe=[policy.leafSupport[0],false,false,false,false,policy.leafSupport[5]];
  for(let j=0;j<4;j++){const a=`Reduce_A${j+1}`,x=out.sofa24[a];safe[j+1]=policy.leafSupport[j+1]&&policy.leafSupport[0]&&x.commonSupportAllMembers&&x.validN>=2&&Number.isFinite(x.rdUcb)&&x.rdUcb<=S.primary_margin;}
  const piSafe=normalizeMasked(policy.piHier,safe), nonempty=safe.some(Boolean), rec=nonempty?HIER_ACTIONS[argmax(piSafe)]:'';
  return {endpoints:out,safe,piSafe,nonempty,recommended:rec};
}

function maha(z){const o=RUNTIME.ood,d=z.map((v,i)=>v-o.location[i]);let s=0;for(let i=0;i<128;i++){let t=0;const row=o.precision[i];for(let j=0;j<128;j++)t+=row[j]*d[j];s+=d[i]*t;}return Math.sqrt(Math.max(s,0));}

class XorShift32{constructor(seed){this.x=(seed>>>0)||0x9e3779b9;} next(){let x=this.x;x^=x<<13;x^=x>>>17;x^=x<<5;this.x=x>>>0;return this.x/4294967296;}}
function qDropoutSample(hidden,head,rng,p=0.1){
  const keep=1-p,W=tensor(`critic.${head}.4.weight`),b=tensor(`critic.${head}.4.bias`),sh=shape(`critic.${head}.4.weight`),rows=sh[0],cols=sh[1];
  const dh=new Array(cols);for(let i=0;i<cols;i++)dh[i]=(rng.next()<p)?0:hidden[i]/keep;
  const y=new Array(rows);for(let r=0;r<rows;r++){let s=b[r],off=r*cols;for(let c=0;c<cols;c++)s+=W[off+c]*dh[c];y[r]=s;}return y;
}
function mcDropout(core,piLow,S=64,seed=700043,zcrit=1.645){
  const rng=new XorShift32(seed),hs=[[],[],[]],ls=[[],[],[],[]];
  for(let k=0;k<S;k++){
    const qh=qDropoutSample(core.qhHidden,'q_high',rng), ql=qDropoutSample(core.qlHidden,'q_low',rng); qh[1]=piLow.reduce((s,v,i)=>s+v*ql[i],0);
    for(let j=0;j<3;j++)hs[j].push(qh[j]); for(let j=0;j<4;j++)ls[j].push(ql[j]);
  }
  const H=hs.map(a=>({mean:mean(a),sd:sampleSd(a)})),L=ls.map(a=>({mean:mean(a),sd:sampleSd(a)}));
  H.forEach(x=>{x.lcb=x.mean-zcrit*x.sd;x.ucb=x.mean+zcrit*x.sd;});L.forEach(x=>{x.lcb=x.mean-zcrit*x.sd;x.ucb=x.mean+zcrit*x.sd;});return {high:H,low:L,samples:S,seed};
}
function qOverlap(v3safe,mc){
  const hav=[v3safe[0],v3safe.slice(1,5).some(Boolean),v3safe[5]];
  let best=-Infinity;for(let i=0;i<3;i++)if(hav[i])best=Math.max(best,mc.high[i].lcb);
  const hov=hav.map((v,i)=>v&&mc.high[i].ucb>=best);
  const rs=v3safe.slice(1,5);let bestl=-Infinity;for(let i=0;i<4;i++)if(rs[i])bestl=Math.max(bestl,mc.low[i].lcb);
  const lov=rs.map((v,i)=>v&&mc.low[i].ucb>=bestl);
  return [hov[0],hov[1]&&lov[0],hov[1]&&lov[1],hov[1]&&lov[2],hov[1]&&lov[3],hov[2]];
}
function entropyNorm(pi,mask){const n=mask.filter(Boolean).length;if(n<2)return 0;const p=normalizeMasked(pi,mask);let e=0;for(let i=0;i<p.length;i++)if(mask[i]&&p[i]>0)e-=p[i]*Math.log(Math.max(p[i],1e-12));return e/Math.log(n);}

function uncertaintyInference(core,policy,safety){
  const T=RUNTIME.thresholds, dist=maha(core.zCritic), ood=dist>T.OOD.threshold, mc=mcDropout(core,policy.piLow,T.mc_dropout_samples,700043,T.q_interval_z);
  const assist=qOverlap(safety.safe,mc), support=policy.muHier.map(v=>v>=T.support_floor-1e-7), qhbad=mc.high.map((x,i)=>x.sd>T.Q_high_disagreement_thresholds[HIGH_ACTIONS[i]]), qlbad=mc.low.map((x,i)=>x.sd>T.Q_low_disagreement_thresholds[LOW_ACTIONS[i]]);
  const pent=entropyNorm(safety.piSafe,safety.safe), highEntropy=pent>T.policy_entropy_threshold, robust=assist.slice(); if(ood)for(let i=0;i<6;i++)robust[i]=false;
  robust[0]=robust[0]&&support[0]&&!qhbad[0]; robust[5]=robust[5]&&support[5]&&!qhbad[2];
  const reasonByAction={}; const advisory=new Array(6).fill(false); const advisoryReason={};
  for(let j=0;j<4;j++){
    const a=`Reduce_A${j+1}`, so=safety.endpoints.sofa24[a], rr=safety.endpoints.rescue72[a];
    const sthr=T.SOFA_safety_disagreement_thresholds[a], pthr=T.SOFA_absolute_downside_tail_thresholds[a], rthr=T.rollback_operational_tail_thresholds[a];
    const rq=qhbad[1]||qlbad[j];
    const rs=!Number.isFinite(so.rdSd)||!Number.isFinite(so.validN)||so.validN<2||!Number.isFinite(sthr)||so.rdSd>sthr;
    const rp=!Number.isFinite(so.riskReduceMean)||!Number.isFinite(pthr)||so.riskReduceMean>pthr;
    const ru=!Number.isFinite(rr.riskReduceMean)||!Number.isFinite(rr.validN)||rr.validN<2||!Number.isFinite(rthr);
    const rt=!ru&&rr.riskReduceMean>rthr;
    robust[j+1]=robust[j+1]&&support[j+1]&&!rq&&!rs&&!rp;
    const r=[];if(rq)r.push('HIGH_Q_DISAGREEMENT');if(rs)r.push('HIGH_SAFETY_MODEL_DISAGREEMENT');if(rp)r.push('HIGH_PHYSIOLOGIC_DOWNSIDE_TAIL');if(ru)r.push('ROLLBACK_UNESTIMABLE');if(rt)r.push('HIGH_ROLLBACK_OPERATIONAL_RISK');reasonByAction[a]=r;
    if(robust[j+1]&&(ru||rt)){advisory[j+1]=true;advisoryReason[a]=ru?'ROLLBACK_UNESTIMABLE':'HIGH_ROLLBACK_OPERATIONAL_RISK';}
  }
  const rc=robust.filter(Boolean).length, nosafe=!safety.safe.some(Boolean); let mode='ABSTAIN_UNCERTAINTY';
  if(nosafe)mode='ABSTAIN_NO_SAFE_ACTION'; else if(ood)mode='ABSTAIN_OOD'; else if(rc===1)mode=advisory.some(Boolean)?'SINGLE_ACTION_REVIEW_REQUIRED':'SINGLE_ACTION_CONFIDENT'; else if(rc>=2)mode='SET_VALUED_ASSIST';
  const piRobust=normalizeMasked(safety.piSafe,robust), idx=robust.map((v,i)=>v?i:-1).filter(i=>i>=0); let primary='';if(idx.length===1)primary=HIER_ACTIONS[idx[0]];else if(idx.length>1){let best=idx[0];for(const i of idx)if(piRobust[i]>piRobust[best])best=i;primary=HIER_ACTIONS[best];}
  const reasons=[];if(nosafe)reasons.push('NO_SAFE_ACTION');if(ood)reasons.push('STATE_OOD');if(highEntropy)reasons.push('POLICY_ENTROPY_HIGH');if(assist.filter(Boolean).length>=2)reasons.push('MULTI_ACTION_Q_OVERLAP');if(mode==='SET_VALUED_ASSIST')reasons.push('MULTIPLE_ROBUST_ACTIONS');if(mode==='SINGLE_ACTION_REVIEW_REQUIRED')reasons.push('ROLLBACK_ADVISORY_REVIEW_REQUIRED');if(mode==='SET_VALUED_ASSIST'&&advisory.some(Boolean))reasons.push('ROLLBACK_ADVISORY_PRESENT_IN_SET');if(mode==='ABSTAIN_UNCERTAINTY'&&!reasons.length)reasons.push('ROBUST_SET_EMPTY');
  return {dist,ood,mc,assist,robust,piRobust,pent,highEntropy,qhbad,qlbad,mode,primary,reasons,reasonByAction,advisory,advisoryReason};
}

function normalizeDrugToken(x){return String(x||'').trim().toLowerCase().replace(/[–—-]/g,'_').replace(/[\s/]+/g,'_').replace(/_+/g,'_');}
export function normalizeRegimenSignature(text){const s=String(text||'').trim();if(!s)return '';if(s.toUpperCase()==='NONE')return 'NONE';return s.split(/[|,;+]/).map(normalizeDrugToken).filter(Boolean).sort().join('|');}
export function normalizeBetaIdentity(text){const s=String(text||'').trim();if(!s)return '';return s.split(/[|,;+]/).map(normalizeDrugToken).filter(Boolean).sort().join('|');}

function numericOrNull(x){if(x===null||x===undefined||x==='')return null;const n=Number(x);return Number.isFinite(n)?n:null;}
function tri(x){if(x===true||x==='1'||x===1||x==='yes'||x==='Yes')return 1;if(x===false||x==='0'||x===0||x==='no'||x==='No')return 0;return null;}

export function buildFrozenState(form, timelineRows){
  const p=RUNTIME.preprocessor, state={}; for(const c of p.state_cols)state[c.slice(3)]=null;
  // Frozen MIMIC-IV structural profile from the full-development preprocessing bundle.
  for(const [k,v] of Object.entries(p.mimiciv_structural_defaults||{}))state[k]=v;
  const dh=Number(form.decision_hour); state.decision_hour=dh;
  state.age_years=numericOrNull(form.age_years);state.weight_kg=numericOrNull(form.weight_kg);state.height_cm=numericOrNull(form.height_cm);
  const w=state.weight_kg,h=state.height_cm;state.bmi=(Number.isFinite(w)&&Number.isFinite(h)&&h>0)?w/Math.pow(h/100,2):numericOrNull(form.bmi);
  state.sex_raw=form.sex_raw||null;state.female=form.sex_raw==='Female'?1:form.sex_raw==='Male'?0:null;state.race_ethnicity=form.race_ethnicity||null;state.admission_type=form.admission_type||null;
  for(const k of ['charlson','chronic_kidney_disease','chronic_liver_disease','copd','diabetes','heart_failure','hypertension','immunosuppression','malignancy']) state[k]=(k==='charlson')?numericOrNull(form[k]):tri(form[k]);
  state.current_regimen_signature=normalizeRegimenSignature(form.current_regimen_signature)||null;
  state.current_beta_lactam_identity=normalizeBetaIdentity(form.current_beta_lactam_identity)||null;
  state.current_n_drugs=numericOrNull(form.current_n_drugs);state.current_n_beta_lactams=numericOrNull(form.current_n_beta_lactams);state.current_beta_lactam_masi_min=numericOrNull(form.current_beta_lactam_masi_min);state.current_beta_lactam_masi_max=numericOrNull(form.current_beta_lactam_masi_max);
  // For a single active beta-lactam, users often enter only one MASI value. Mirror it to the other bound.
  if(Number.isFinite(state.current_beta_lactam_masi_min)&&!Number.isFinite(state.current_beta_lactam_masi_max))state.current_beta_lactam_masi_max=state.current_beta_lactam_masi_min;
  if(!Number.isFinite(state.current_beta_lactam_masi_min)&&Number.isFinite(state.current_beta_lactam_masi_max))state.current_beta_lactam_masi_min=state.current_beta_lactam_masi_max;
  state.current_all_antibiotics_on=Number.isFinite(state.current_n_drugs)?(state.current_n_drugs>0?1:0):null;
  for(const k of ['current_is_carbapenem','current_is_anti_pseudomonal_beta_lactam','current_is_anti_mrsa','current_is_anaerobic_addon','current_is_atypical_coverage','current_is_aminoglycoside','current_is_fluoroquinolone','current_is_polymyxin'])state[k]=tri(form[k]);
  state.regimen_state_available=state.current_regimen_signature?1:tri(form.regimen_state_available); if(state.regimen_state_available===null)state.regimen_state_available=1;
  state.regimen_state_uncertain=tri(form.regimen_state_uncertain);if(state.regimen_state_uncertain===null)state.regimen_state_uncertain=0;
  state.interval_actual_discordance_flag=tri(form.interval_actual_discordance_flag);if(state.interval_actual_discordance_flag===null)state.interval_actual_discordance_flag=0;
  state.hours_since_last_regimen_change=numericOrNull(form.hours_since_last_regimen_change);state.same_regimen_streak_hours=Number.isFinite(state.hours_since_last_regimen_change)?state.hours_since_last_regimen_change:numericOrNull(form.same_regimen_streak_hours);state.regimen_change_count_since_t0=numericOrNull(form.regimen_change_count_since_t0);state.regimen_changed_vs_previous_node=tri(form.regimen_changed_vs_previous_node);state.regimen_comparison_available=state.regimen_changed_vs_previous_node===null?tri(form.regimen_comparison_available):1;
  // Timeline: one row per observed measurement. Extra future rows are ignored.
  const grouped={}; const ignoredStructural=[];let usedRows=0;
  for(const row of timelineRows||[]){const t=Number(row.time_from_t0_hours),v=Number(row.value);if(!Number.isFinite(t)||!Number.isFinite(v)||t>dh)continue;const raw=String(row.measurement||'').trim().toLowerCase(), key=RUNTIME.meta.aliases[raw]||RUNTIME.meta.aliases[raw.replace(/\s+/g,' ')]||null;if(!key)continue;const struct=state[`${key}__struct`];if(struct===0){ignoredStructural.push(key);continue;}if(!grouped[key])grouped[key]=[];grouped[key].push({t,v});usedRows++;}
  let observed=0; const prev=dh-24; const trend=['lactate','sofa2','sofa','map','norepi_equiv','creatinine','pafi','safi','platelet','bilirubin'];
  for(const key of Object.keys(RUNTIME.meta.measurements)){
    const ev=(grouped[key]||[]).sort((a,b)=>a.t-b.t), last=ev.length?ev[ev.length-1]:null;
    state[`${key}__obs`]=last?1:0;state[`${key}__new24h`]=last&&last.t>prev?1:0;state[`${key}__value`]=last?last.v:null;state[`${key}__tslm_h`]=last?dh-last.t:null;if(last)observed++;
    if(trend.includes(key)){
      if(dh===24||!last)state[`${key}__delta_prev_node`]=null;else{const pe=ev.filter(x=>x.t<=prev),pl=pe.length?pe[pe.length-1]:null;state[`${key}__delta_prev_node`]=pl?last.v-pl.v:null;}
    }
  }
  state.n_observed_dynamic_variables=observed;
  return {state,audit:{usedTimelineRows:usedRows,observedDynamicVariables:observed,ignoredStructural:[...new Set(ignoredStructural)]}};
}

export function runInference(state){
  if(!RUNTIME)throw new Error('Runtime has not been loaded.');
  const core=behaviorAndCritic(state), policy=backbonePolicy(core), safety=safetyInference(core.zBehavior,policy), unc=uncertaintyInference(core,policy,safety);
  return {core:{zBehavior:core.zBehavior,zCritic:core.zCritic,muHigh:core.muHigh,muLow:core.muLow,qHighRaw:core.qHighRaw,qLow:core.qLow},policy,safety,uncertainty:unc,modelIntegrity:RUNTIME.meta.model_integrity};
}
