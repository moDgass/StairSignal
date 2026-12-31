// In-browser equivalent of features.py, evaluated on one complete 50 Hz window.
'use strict'
const StairSignal = (() => {
  const N = 128
  const mean = xs => xs.reduce((a,b)=>a+b,0)/xs.length
  function sd(xs){
    const m=mean(xs)
    return Math.sqrt(mean(xs.map(x=>(x-m)**2)))
  }
  function quantile(ordered,t){
    const i=(ordered.length-1)*t, j=Math.floor(i)
    return ordered[j]+(ordered[Math.ceil(i)]-ordered[j])*(i-j)
  }
  const hann=Array.from({length:N},(_,i)=>.5-.5*Math.cos(2*Math.PI*i/(N-1)))
  const dft=Array.from({length:65},(_,k)=>hann.map((h,i)=>{
    const a=-2*Math.PI*i*k/N
    return [h*Math.cos(a),h*Math.sin(a)]
  }))
  function spectrum(centered){
    const power=dft.map((weights,k)=>{
      if(!k) return 0
      let real=0,imag=0
      for(let i=0;i<N;i++){
        real+=weights[i][0]*centered[i]
        imag+=weights[i][1]*centered[i]
      }
      return real*real+imag*imag
    })
    const energy=Math.max(1e-12,power.reduce((a,b)=>a+b,0))
    const mass=power.map(x=>x/energy)
    const freq=k=>50*k/N
    const dominant=freq(mass.indexOf(Math.max(...mass)))
    const centroid=mass.reduce((acc,v,k)=>acc+v*freq(k),0)
    const cuts=[0,1.4,2.6,5,10,26]
    const bands=cuts.slice(1).map((hi,j)=>mass.reduce((s,v,k)=>
      s+(freq(k)>=cuts[j] && freq(k)<hi?v:0),0))
    return [dominant,centroid,...bands]
  }
  function validate(rows){
    if(!Array.isArray(rows)||rows.length!==N||rows.some(row=>!Array.isArray(row)||row.length!==6||
      row.some(x=>!Number.isFinite(x)||Math.abs(x)>100))) throw Error('Use 128 rows of six finite readings in g and rad/s.')
    if(rows[0].every((_,j)=>sd(rows.map(r=>r[j]))<1e-7)) throw Error('The sample contains no motion.')
    return rows
  }
  function parseCSV(text,columns){
    const lines=text.trim().split(/\r?\n/)
    const header=lines.shift().split(',').map(x=>x.trim())
    if(header.join(',')!==columns.join(',')) throw Error('Keep the six column names and their order from the sample CSV.')
    return validate(lines.map(line=>line.split(',').map(value=>value.trim()?Number(value):NaN)))
  }
  function tilt(rows,degrees){
    const a=degrees*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
    const turn=(x,y,z)=>[c*x+s*z,y,-s*x+c*z]
    return rows.map(([x,y,z,u,v,w])=>[...turn(x,y,z),...turn(u,v,w)])
  }
  function features(rows){
    validate(rows)
    const axes=rows[0].map((_,i)=>rows.map(row=>row[i]))
    const am=rows.map(([x,y,z])=>Math.hypot(x,y,z))
    const gm=rows.map(([,,,x,y,z])=>Math.hypot(x,y,z))
    const gravity=axes.slice(0,3).map(mean)
    const length=Math.max(1e-8,Math.hypot(...gravity))
    const vertical=rows.map(row=>gravity.reduce((s,v,i)=>s+v*row[i],0)/length)
    const horizontal=vertical.map((v,i)=>Math.sqrt(Math.max(0,am[i]**2-v**2)))
    const channels=[...axes,am,gm,vertical,horizontal]
    const blocks=[], standardized=[]
    const output=[mean(am),sd(am),mean(gm),sd(gm)]
    for(const x of channels){
      const avg=mean(x),spread=sd(x),centered=x.map(v=>v-avg)
      const z=centered.map(v=>v/Math.max(spread,1e-8))
      standardized.push(z)
      const diff=x.slice(1).map((v,i)=>v-x[i])
      const ordered=x.slice().sort((a,b)=>a-b)
      const values=[avg,spread,...[.05,.5,.95].map(t=>quantile(ordered,t)),mean(diff.map(Math.abs)),
        sd(diff),mean(z.map(v=>v**3)),mean(z.map(v=>v**4)),...spectrum(centered),
        ...[10,15,20,25,30,40,50].map(lag=>mean(z.slice(lag).map((v,i)=>v*z[i])))]
      values.forEach((value,i)=>(blocks[i]??=[]).push(value))
    }
    output.push(...blocks.flat())
    for(let i=0;i<channels.length;i++){
      for(let j=i+1;j<channels.length;j++){
        output.push(mean(standardized[i].map((v,k)=>v*standardized[j][k])))
      }
    }
    return output
  }
  function predict(rows,model){
    const vector=features(rows)
    if(vector.length!==model.weight.length) throw Error('Unexpected model format.')
    const terms=vector.map((v,i)=>(v-model.mean[i])/model.scale[i]*model.weight[i])
    const margin=terms.reduce((sum,v)=>sum+v,model.bias)
    if(terms.length!==279) throw Error('Unexpected feature groups.')
    const groups={}
    let start=0
    for(const [name,end] of [['magnitude',4],['shape',94],['frequency',164],['rhythm',234],['coordination',279]]){
      groups[name]=model.slope*terms.slice(start,end).reduce((sum,value)=>sum+value,0)
      start=end
    }
    const log_odds={intercept:model.offset+model.slope*model.bias,groups}
    const score=1/(1+Math.exp(-(model.slope*margin+model.offset)))
    return {margin,score,log_odds,label:score>=model.threshold?'Stairs':'Level walking'}
  }
  return {parseCSV,tilt,predict,features}
})()
if(typeof module!=='undefined') module.exports=StairSignal
