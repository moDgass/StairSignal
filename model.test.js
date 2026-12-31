const test = require('node:test')
const assert = require('node:assert/strict')
const signal = require('./site/model')
const model = require('./site/classifier.json')

test('browser predictions match the frozen Python margins',()=>{
  for (const entry of model.examples){
    const result=signal.predict(entry.values,model)
    assert.ok(Math.abs(entry.margin-result.margin)<1e-8)
    assert.equal(result.label,entry.name==='Level walking'?'Level walking':'Stairs')
  }
})
test('the CSV template round-trips and rejects wrong columns, lengths and blanks',()=>{
  const rows=model.examples[0].values
  const csv=[model.columns,...rows].map(row=>row.join(',')).join('\r\n')
  assert.deepEqual(signal.parseCSV(csv,model.columns),rows)
  for(const bad of [csv.slice(2),csv+'\n1,2',csv.replace(String(rows[0][0]),'')]){
    assert.throws(()=>signal.parseCSV(bad,model.columns))
  }
})
test('constant or invalid readings are refused',()=>{
  assert.throws(()=>signal.features(Array(128).fill(Array(6).fill(0))))
  assert.throws(()=>signal.features(Array(128).fill(Array(6).fill(NaN))))
})

test('pocket scores match Python and survive a change of axes',()=>{
  const pocket=require('./site/pocket.json')
  for(const example of pocket.examples){
    for(const angle of [-45,0,31,90]){
      const result=signal.predict(signal.tilt(example.values,angle),pocket)
      assert.ok(Math.abs(example.score-result.score)<1e-8)
    }
  }
})
