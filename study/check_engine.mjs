import fs from 'node:fs';
import assert from 'node:assert/strict';
import {calculate,partialTarget} from '../website/engine.mjs';
const data=JSON.parse(fs.readFileSync(new URL('../website/data.json',import.meta.url)));
let predictions=0;
for(const c of data.cases){
 for(const temperature of [.02,.125,.3,1,2]){
  const actual=calculate(c,temperature);
  actual.forEach((arm,k)=>{
   let reward=0;
   for(let s=0;s<2;s++){
    const row=c.arms[k].scores[s];
    const max=Math.max(...row);
    const weights=row.map(v=>Math.exp((v-max)/temperature)),den=weights.reduce((a,b)=>a+b);
    for(let a=0;a<3;a++){
     assert.ok(Math.abs(arm.probabilities[s][a]-weights[a]/den)<1e-12);
     reward+=arm.probabilities[s][a]*c.rewards[s][a]/2;
     if(temperature===.125)assert.ok(Math.abs(arm.probabilities[s][a]-c.arms[k].probabilities[s][a])<1e-12);
     predictions++;
    }
   }
   assert.ok(Math.abs(arm.value-reward)<1e-12);
   if(temperature===.125)assert.ok(Math.abs(arm.value-c.arms[k].value)<1e-12);
  });
 }
 for(let s=0;s<2;s++)for(let a=0;a<3;a++)for(let k=0;k<3;k++){
  assert.ok(Math.abs(partialTarget(c,s,a,k,4)-c.arms[k].scores[s][a])<1e-12);
  assert.equal(partialTarget(c,s,a,k,0),0);
 }
}
assert.throws(()=>calculate(data.cases[0],0));
assert.throws(()=>calculate(data.cases[0],NaN));
console.log(`PASS: ${predictions} action probabilities at five temperatures, all saved rewards and 2304 full/zero contribution targets.`);
