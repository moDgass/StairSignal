'use strict'
const $=id=>document.getElementById(id)
const el=(tag,text)=>Object.assign(document.createElement(tag),{textContent:text})
const count=n=>n.toLocaleString('en-US')
const percent=x=>(100*x).toFixed(2)+'%'
const auc=x=>x.toFixed(6)
const glyph=(kind,attrs)=>{
  const item=document.createElementNS('http://www.w3.org/2000/svg',kind)
  for(const [name,val] of Object.entries(attrs)) item.setAttribute(name,val)
  return item
}
function plot(id,data,offset){
  const svg=$(id), axes=[0,1,2].map(i=>data.map(row=>row[i+offset]))
  const extent=Math.max(.01,Math.ceil(Math.max(...axes.flat().map(Math.abs))*10)/10)
  const x=i=>42+574*i/127, y=v=>61-51*v/extent
  svg.replaceChildren()
  for(let i=0;i<=8;i++){
    const at=42+574*i/8
    svg.append(glyph('path',{d:'M'+at+' 10 V112',stroke:'#324066'}))
  }
  for(const tick of [-extent,0,extent]){
    const axis=glyph('text',{x:35,y:y(tick)+4,fill:'#b9c6e8','font-size':'12','text-anchor':'end'})
    axis.textContent=tick.toFixed(1)
    svg.append(axis,glyph('path',{d:'M42 '+y(tick)+' H616',stroke:tick===0?'#68799b':'#324066'}))
  }
  axes.forEach((points,i)=>svg.append(glyph('polyline',{
    points:points.map((v,k)=>x(k).toFixed(1)+','+y(v).toFixed(2)).join(' '),
    stroke:['#89f1d4','#ffbc86','#93acff'][i],fill:'none','stroke-width':1.55,
    'stroke-linejoin':'round','vector-effect':'non-scaling-stroke'
  })))
}
function tile(id,label,value){
  const tile=el('div',label)
  tile.append(el('b',value))
  $(id).append(tile)
}
function bar(id,name,value,label,active){
  const row=el('div',''),rail=el('div',''),line=el('i','')
  row.className='bar'+(active?' active':'')
  rail.className='rail';line.style.width=100*value+'%'
  rail.append(line); row.append(el('span',name),rail,el('b',label))
  $(id).append(row)
}
function explain({intercept,groups}){
  const labels={magnitude:'Motion magnitude',shape:'Signal shape',frequency:'Frequency bands',
    rhythm:'Repeated motion',coordination:'Axis correlations'}
  const max=Math.max(1,...Object.values(groups).map(Math.abs))
  const signed=v=>(v>0?'+':'')+v.toFixed(2)
  $('evidence').replaceChildren()
  for(const [name,value] of Object.entries(groups)){
    const row=el('div',''), track=el('span',''), fill=el('i','')
    fill.style.width=50*Math.abs(value)/max+'%'
    fill.className=value<0?'negative':'positive'
    track.append(fill)
    row.append(el('b',labels[name]),track,el('output',signed(value)))
    $('evidence').append(row)
  }
  const total=Object.values(groups).reduce((sum,x)=>sum+x,intercept)
  $('intercept').textContent='Log odds of stairs · starting point '+signed(intercept)+' · final '+signed(total)+' · values rounded'
}
function evaluation(test,dev,audit){
  $('population').textContent='Tested on '+count(test.windows)+' walking windows from '+test.participants+
    ' people excluded from training. The model and threshold were frozen using '+dev.training.participants+' other volunteers.'
  for(const [key,value] of [['ROC-AUC',auc(test.roc_auc)],['Accuracy',percent(test.accuracy)],['Stair recall',percent(test.recall)],['Specificity',percent(test.specificity)]]) tile('metrics',key,value)
  const table=el('table','')
  const values=[['Recorded ↓','Level forecast','Stairs forecast'],['Level walking',test.tn,test.fp],['Stairs',test.fn,test.tp]]
  values.forEach((row,i)=>{
    const tr=el('tr','')
    row.forEach((value,j)=>{
      const c=el(i&&j?'td':'th',value)
      if(i===j) c.className='right'
      if(!i||!j) c.scope=i?'row':'col'
      tr.append(c)
    })
    table.append(tr)
  })
  $('matrix').append(table)
  $('misses').textContent='At the fixed threshold of '+test.threshold.toFixed(3)+', the classifier missed '+
    test.fn+' of '+test.stairs+' stair windows and flagged '+test.fp+' of '+test.level+' level windows as stairs. The recordings overlap, so adjacent windows are related.'
  for(const r of audit.rotations) bar('rotation',(r.degrees>0?'+':'')+r.degrees+'°',r.accuracy,percent(r.accuracy),!r.degrees)
  for(const r of dev.candidates) bar('selection',r.name,r.person_auc,auc(r.person_auc),r.name===dev.selected)
  $('caveat').textContent='The model ranked '+count(audit.pairs-audit.reversed)+' of '+count(audit.pairs)+
    ' stair–level pairs correctly. The participant bootstrap interval for ROC-AUC was '+auc(test.roc_auc_interval[0])+
    ' to '+auc(test.roc_auc_interval[1])+'. With just nine test volunteers using the same device and protocol, that narrow interval cannot establish performance in everyday use.'
  function update(original){
    const a=dev.training, level=+$('threshold').value
    const [tp,fp]=original?[a.tp,a.fp]:dev.operating_points[level]
    $('value').textContent=original?dev.threshold.toFixed(3):(level/100).toFixed(2)
    $('sandbox').replaceChildren()
    tile('sandbox','Stair recall',percent(tp/a.stairs))
    tile('sandbox','Specificity',percent(1-fp/a.level))
    tile('sandbox','Missed stair windows',count(a.stairs-tp))
    tile('sandbox','False alerts',count(fp))
  }
  $('default').onclick=()=>{$('threshold').value=Math.round(dev.threshold*100);update(true)}
  $('threshold').oninput=()=>update(false)
  $('default').click()
}
function transfer({waist,pocket,training_people}){
  $('transferNote').textContent='Both models scored the same '+count(pocket.windows)+' non-overlapping windows from '+
    pocket.participants+' unseen volunteers. The second model trained on '+training_people+' other people. Compare balanced accuracy below.'
  bar('transferBars','Waist model',waist.balanced_accuracy,percent(waist.balanced_accuracy),false)
  bar('transferBars','Pocket model',pocket.balanced_accuracy,percent(pocket.balanced_accuracy),true)
  for(const [k,n] of [['Pocket ROC-AUC',pocket.roc_auc.toFixed(3)],['Stair recall',percent(pocket.recall)],
    ['Upstairs',percent(pocket.up_recall)],['Downstairs',percent(pocket.down_recall)]]) tile('splitMetrics',k,n)
  $('pocketMisses').textContent='The pocket model missed '+pocket.fn+' of '+pocket.stairs+' stair windows and flagged '+
    pocket.fp+' of '+pocket.level+' level windows. Its 95% participant bootstrap interval for ROC-AUC was '+
    pocket.auc_interval.map(x=>x.toFixed(3)).join(' to ')+'. With six test volunteers, uncertainty remains.'
}
function demo(waist,pocket){
  let model,example
  function render(){
    const degrees=+$('angle').value
    const rows=StairSignal.tilt(example.values,degrees)
    const result=StairSignal.predict(rows,model)
    plot('accel',rows,0);plot('gyro',rows,3)
    explain(result.log_odds)
    $('prediction').textContent=result.label
    $('score').textContent=result.score.toFixed(4)
    $('degrees').textContent=(degrees>0?'+':'')+degrees+'°'
    $('marker').style.left=model.threshold*100+'%'
    $('cutoff').textContent='Cutoff '+model.threshold.toFixed(3)
    $('fill').style.width=result.score*100+'%'
    $('source').textContent=example.custom?'Local file · '+example.name:'Training example · '+example.name
    Array.from($('examples').children).forEach((b,i)=>b.setAttribute('aria-pressed',model.examples[i]===example))
  }
  function select(value){
    example=value
    $('problem').hidden=true
    $('angle').value=0
    render()
  }
  function choose(placement){
    model=placement==='pocket'?pocket:waist
    $('protocol').textContent=model===pocket?'MotionSense · 98 rotation-invariant inputs':'UCI HAR · 279 motion inputs'
    for(const id of ['waist','pocket']) $(id).setAttribute('aria-pressed',id===placement)
    $('examples').replaceChildren()
    for(const item of model.examples){
      const b=el('button',item.name)
      b.onclick=()=>select(item)
      $('examples').append(b)
    }
    select(model.examples[1])
  }
  for(const id of ['waist','pocket']) $(id).onclick=()=>{
    choose(id)
    const url=new URL(location.href)
    url.searchParams.set('placement',id)
    history.replaceState(null,'',url)
  }
  $('angle').oninput=render
  $('reset').onclick=()=>select(example)
  $('import').onclick=()=>$('file').click()
  $('file').onchange=async event=>{
    const file=event.target.files[0]
    if(!file) return
    event.target.value=''
    try{
      if(file.size>200000) throw Error('Choose a single sample under 200 KB.')
      const active=model
      const text=await file.text()
      if(model===active) select({custom:true,name:file.name,values:StairSignal.parseCSV(text,model.columns)})
    }catch(e){
      $('problem').textContent='File skipped. '+e.message
      $('problem').hidden=false
    }
  }
  $('sample').onclick=()=>{
    const entry=example.custom?model.examples[1]:example
    const csv=[model.columns,...entry.values].map(row=>row.join(',')).join('\r\n')
    const a=el('a','');a.download=entry.name.toLowerCase().replaceAll(' ','-')+'.csv'
    a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),1000)
  }
  choose(new URL(location.href).searchParams.get('placement')==='pocket'?'pocket':'waist')
}
async function start(){
  const [model,dev,test,audit,pocket,comparison]=await Promise.all(['classifier','development','test','audit','pocket','transfer'].map(async name=>{
    const response=await fetch('./'+name+'.json',{cache:'no-cache'})
    if(!response.ok) throw Error('Missing data file')
    if(name!=='pocket') return response.json()
    const text=await response.text(), result=JSON.parse(text)
    if(globalThis.crypto?.subtle){
      const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(text))
      result.sha256=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')
    }
    return result
  }))
  if([dev,test,audit].some(record=>record.model_hash!==model.sha256)) throw Error('Mismatched release')
  evaluation(test,dev,audit)
  if(comparison.waist_hash!==model.sha256 || (pocket.sha256&&comparison.pocket_hash!==pocket.sha256))
    throw Error('Pocket release mismatch')
  transfer(comparison)
  demo(model,pocket)
  $('status').hidden=true;$('loaded').hidden=false
}
start().catch(e=>{$('status').textContent='Unable to load this release. Refresh or open the hosted dashboard.';console.error(e)})
