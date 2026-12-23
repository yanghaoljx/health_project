'use strict';
const $=id=>document.getElementById(id);
const tr=(en,zh)=>zhMode?zh:en;
let zhMode=false, schema, item, mode='text', results=null, busy=false, selected='cardiovascular', error='';
const sys={
 global:['Whole body','全身','#0b7d72','Activity'],
 metabolic:['Metabolic','代谢','#2a947f','Atom'],
 cardiovascular:['Cardiovascular','心血管','#d16576','HeartPulse'],
 kidney:['Kidney','肾脏','#4785bd','kidneys'],
 liver:['Liver','肝脏','#c17d3c','liver'],
 inflammation:['Inflammation','炎症','#8e74b9','Biohazard'],
 hematology:['Haematology','血液','#ca668f','Droplets'],
 body_function:['Body function','身体功能','#4c8597','PersonStanding']
};
window.paths.kidneys='<path d="M9 6C9 3 6 2 4 4S.5 15 4 17c3 2 6-1 4-4-2-3 1-4 1-7ZM15 6c0-3 3-4 5-2s3.5 11 0 13c-3 2-6-1-4-4 2-3-1-4-1-7Z"/><path d="M8 10q3 0 3 4v6m5-10q-3 0-3 4v6"/>';
window.paths.liver='<path d="M2 16c0-5 0-11 7-11 4 0 8 2 12 2 3 0 0 5-3 6-3 1-6 .5-10 4-3 3-6 3-6-1z"/><path d="M12 6c1 3 0 6-2 9"/>';
const ic=(n,size=17)=>`<svg class="ico" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[n]||''}</svg>`;
const esc=t=>String(t??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const group=g=>tr(sys[g][0],sys[g][1]),sym=(g)=>`<i class="organ" style="--tone:${sys[g][2]}">${ic(sys[g][3],16)}</i>`;
const fmt=(x,p=1)=>x==null?'—':(+x).toFixed(p).replace(/^-/,'−');
const signed=(x,p=1)=>x==null?'—':((x>0&&(+x).toFixed(p)*1>0)?'+':'')+fmt(x,p);
const cn=v=>v.filter(x=>x!=null).length;
async function api(route,body){
  const r=await fetch('/api/'+route,body?{method:'POST',headers:{'Content-Type':'application/json','X-SMAC':'local'},body:JSON.stringify(body)}:{});
  const v=await r.json().catch(()=>null);
  if(!r.ok||!v)throw Error(v?.error||tr('The local service is unavailable. Restart the server.','请重新启动本机服务。'));
  return v
}

const keys=()=>Object.keys(schema.groups);
const opt=(value,label,cur)=>`<option value="${value}" ${value===cur?'selected':''}>${esc(label)}</option>`;
function controls(){
  $('mast').innerHTML=`<nav class="wrap"><div class="logo"><img src="/site/mark.svg" alt="">S-MAC</div><span class="sub">${tr('System-guided Multimodal Ageing Clock','系统引导的多模态衰老时钟')}</span>
  <span id="status" class="${schema.ready?'ready':''}">${schema.ready?ic('LockKeyhole',15)+tr('Local model','本机模型'):ic('Eye',15)+tr('Preview','仅预览')}</span>
  <button id="lang">${ic('Languages')} ${tr('中文','English')}</button></nav>`;
  $('footer').innerHTML=`<span>${ic('ShieldCheck',16)} ${tr('Local processing · Research use only','本机处理 · 仅限科研')}</span>
    <span>${tr('Use de-identified inputs only.','仅限输入去标识化信息。')}</span>`;
  $('lang').onclick=()=>{zhMode=!zhMode;render()};
}
function measurements(){
  $('fields').innerHTML=schema.groups[selected].map(i=>{
    const f=schema.fields[i], name=zhMode?f.feature:f.label;
    return `<label>${esc(name)}<span class="entry"><input type="number" step="any" inputmode="decimal" placeholder="—" data-i="${i}" value="${esc(item.values[i])}" aria-label="${esc(name)}"><small>${f.unit==='Unknown'?tr('unverified','待核'):esc(f.unit)}</small></span></label>`
  }).join('');
  $('fields').scrollTop=0;
  $('fields').oninput=e=>{
    if(!e.target.matches('input'))return;
    const v=e.target.valueAsNumber;
    item.values[Number(e.target.dataset.i)]=Number.isFinite(v)?v:null;
    dirty();
  };
}
function render(){
  document.documentElement.lang=zhMode?'zh-CN':'en';
  controls();
  $('app').innerHTML=`<section class="card inputs">
    <div class="row title"><h1>${tr('Model inputs','模型输入')}</h1><button id="clear">${tr('Clear','清空')}</button></div>
    <form id="form" autocomplete="off">
    <fieldset id="editor" ${busy?'disabled':''}>
     <div class="row sex"><label for="sex">${tr('Sex','性别')}</label>
     <select id="sex">${opt('',tr('Unrecorded','未记录'),item.sex||'')}${opt('F',tr('Female','女'),item.sex)}${opt('M',tr('Male','男'),item.sex)}</select></div>
     <div class="row"><label for="system">${tr('Clinical measurements','临床指标')}</label><span id="count"></span></div>
     <div class="choose">${sym(selected)}<select id="system" aria-label="${tr('Physiological system','生理系统')}">${keys().map(g=>opt(g,group(g),selected)).join('')}</select></div>
     <div id="fields"></div>
     <div class="hint">${tr('Leave missing values blank. † Provisional units, check the source report.','未测指标请留空。† 为暂定单位，请核对原报告。')}</div>
     <div class="row report"><label for="mode">${tr('Examination report','体检报告')}</label>
       <select id="mode">${opt('text',tr('Report text','报告文本'),mode)}${opt('vector',tr('Report vector','报告向量'),mode)}${opt('no_text',tr('No-text model','无文本模型'),mode)}</select></div>
     ${mode==='no_text'?`<div class="plain">${tr('Using the separately trained S-MAC model without report text.','使用单独训练的无文本 S-MAC 模型。')}</div>`:
       `<textarea id="report" aria-label="${tr('Examination report','体检报告')}" spellcheck="false" maxlength="${mode==='text'?4096:500000}" placeholder="${mode==='text'?tr('Enter a de-identified report. Remove ages, dates, identifiers and any information unavailable at the examination.','请输入已去除年龄、日期、身份信息及体检后新增内容的报告。'):tr('Paste a JSON array of 2,560 numbers.','粘贴含 2,560 个数值的 JSON 数组。')}">${esc(mode==='text'?item.text:item.vector)}</textarea>`}
     <div id="message" role="alert"></div>
     <button id="run" type="submit"></button>
    </fieldset></form>
  </section>
  <section class="card outputs">
   <div class="hero"><span>${tr('Whole-body model age','全身模型年龄')}</span><div><strong id="whole">—</strong> ${tr('years','岁')}</div>${petals()}</div>
   <div class="systems">
    <div class="row head"><h2>${tr('Physiological system','生理系统')}</h2><h2>${tr('Model age (years)','模型年龄（岁）')}</h2></div>
    ${keys().map(g=>`<div class="row result"><span>${sym(g)} ${group(g)}</span><b id="age_${g}">—</b></div>`).join('')}
   </div>
   <div class="compare">
    <div><label for="age">${tr('Chronological age','实际年龄')} <em>${tr('Optional','选填')}</em></label>
     <span class="entry"><input type="number" min="18" max="110" step="any" id="age" inputmode="decimal" value="${esc(item.age)}" placeholder="—" autocomplete="off"><small>${tr('years','岁')}</small></span></div>
    <div class="gap"><span>${tr('Age gap','年龄差')}</span><div><strong id="diff">—</strong> ${tr('years','岁')}</div></div>
    <p>${ic('Info',15)} ${tr('For comparison only. Chronological age is excluded from prediction.','实际年龄仅用于与模型年龄对照，不参与预测。')}</p>
   </div>
  </section>`;
  measurements();
  $('sex').onchange=e=>{item.sex=e.target.value||null;dirty()};
  $('system').onchange=e=>{selected=e.target.value;render()};
  $('mode').onchange=e=>{mode=e.target.value;dirty();render()};
  if($('report'))$('report').oninput=e=>{item[mode==='text'?'text':'vector']=e.target.value;dirty()};
  $('clear').onclick=()=>{if(!busy)reset()};
  $('age').oninput=e=>{item.age=e.target.value||null;compare()};
  $('form').onsubmit=e=>{e.preventDefault();predict()};
  update()
}
function petals(){
  return `<svg viewBox="-120 -120 240 240" aria-hidden="true">${Array.from({length:7},(_,i)=>
     `<g transform="rotate(${i*360/7})">${Array.from({length:10},(_,j)=>`<ellipse cx="0" cy="-59" rx="${26-j*1.55}" ry="${53-1.2*j}" transform="rotate(${j*2.3})"/>`).join('')}</g>`).join('')}</svg>`
}
function compare(){
  const age=Number(item.age);
  const valid=age>=18&&age<=110;
  $('age').setAttribute('aria-invalid',String(item.age!=null&&!valid));
  $('diff').textContent=results&&valid?signed(results.global-age):'—';
}
function dirty(){
  results=null;error='';update()
}
function update(){
  $('editor').disabled=busy;
  $('clear').disabled=busy;

  $('message').textContent=error;
  $('count').textContent=cn(item.values)+' / 70';
  $('whole').textContent=fmt(results?.global);
  for(const g of keys())$('age_'+g).textContent=fmt(results?.[g]);
  const reason=unavailable();
  $('run').disabled=busy||!!reason;
  $('run').classList.toggle('busy',busy);
  $('run').innerHTML=reason||(
    busy?tr('Running S-MAC…','正在计算…'):tr('Predict model age','预测模型年龄')+ic('ArrowRight',18));
  compare()
}
function unavailable(){
  if(!schema.ready)return tr('Preview only · Local S-MAC weights required','仅预览 · 预测需要本机 S-MAC 权重');
  if(mode!=='no_text'&&!schema.full)return tr('Full S-MAC weights required','需要完整 S-MAC 模型权重');
  if(mode==='text'&&!schema.encoder)return tr('Local Qwen3 required · Or select report vector','请配置本地 Qwen3 或切换至报告向量');
  if(mode==='no_text'&&!schema.no_text)return tr('No-text model weights required','需要无文本模型权重');
  return '';
}
async function predict(){
  if(busy||unavailable())return;
  busy=true;error='';results=null;update();
  try{
    if(cn(item.values)<5)throw Error(tr('Enter at least five measurements.','请至少填入 5 项临床指标。'));
    let report=null;
    if(mode==='text'){
      report=item.text.trim();
      if(!report)throw Error(tr('Enter a report or select the no-text model.','请填写体检报告或选择无文本模型。'))
    }else if(mode==='vector'){
      try{report=JSON.parse(item.vector)}catch{throw Error(tr('Paste a 2,560-dimensional report vector as a JSON array.','请粘贴 2,560 维的报告向量数组。'))}
    }
    // Whitelist only the model inputs. The age comparison stays in the browser.
    const response=await api('predict',{sex:item.sex,values:item.values,mode,report});
    results=response.ages;
  }catch(e){error=e.message}
  finally{busy=false;update()}
}
function reset(){
  error='';selected='cardiovascular';results=null;
  mode=schema.ready&&!schema.full?'no_text':schema.full&&!schema.encoder?'vector':'text';
  item={values:Array(schema.fields.length).fill(null),age:null,sex:null,text:'',vector:''};
  render();
}
api('schema').then(s=>{schema=s;reset()}).catch(e=>{$('app').textContent=e.message});
