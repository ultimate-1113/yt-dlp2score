// Exercise report navigation and all chart views from the offline HTML file alone.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import vm from 'node:vm'
const html=readFileSync(process.argv[2],'utf8')
class Field {
 constructor(){this.style={};this.children=[];this.clientWidth=980;this.clientHeight=240;this.classList={toggle(){}}}
 getContext(){return new Proxy({},{get:()=>function(...args){for(const u of args)if(typeof u==='number')assert.ok(Number.isFinite(u))}})}
 replaceChildren(...a){this.children=a}
 append(...a){this.children.push(...a)}
 add(a){this.append(a)}
 insertRow(){const t=new Field();this.append(t);return t}
}
const fields={}
class Option{constructor(t,i){this.textContent=t;this.value=i}}
const window={devicePixelRatio:1,addEventListener(){}}
const document={getElementById:id=>fields[id]??(fields[id]=new Field()),createElement:()=>new Field()}
const scope=vm.createContext({window,document,Option})
const run=s=>vm.runInContext(s,scope)
run(html.split('<script>')[1].split('</script>')[0])
const n=run('N')
let views=0
for(let i=0;i<6;i++){
 fields.metric.value=i
 fields.metric.onchange()
 for(let j=0;j<n;j++){
  fields.bars.children[j].onclick()
  fields.curve.onpointermove({offsetX:50+19*j})
  assert.match(fields.cursor.textContent,new RegExp('第'+(j+1)+'小節'))
  assert.ok(!fields.cursor.textContent.includes('NaN'))
  views++
 }
}
console.log(n,'bars,',views,'chart states,',run('samples.reference.length'),'ticks')
const diffRows=()=>fields.diffTable?.children[0]?.children||[]
const trendRows=()=>fields.cross.children[0].children
assert.equal(diffRows().length,run('P&&meta.differences.length?meta.differences.length+1:0'))
if(diffRows().length){
 const jumps=run('meta.differences')
 for(let j=0;j<jumps.length;j++){
  diffRows()[j+1].children[0].children[0].onclick()
  assert.equal(run('bar'),jumps[j].largest_bar)
  assert.equal(run('index'),({power_db:0,air_ratio_db:1,side_mid_db:3,pan_db:4})[jumps[j].metric])
 }
}
const crossOnly=trendRows().length
assert.equal(crossOnly,1+run('R.trends.filter(t=>t.last_bar>t.bar).length'))
fields.showAll.onclick()
assert.equal(trendRows().length,run('1+R.trends.length'))
for(let j=1;j<trendRows().length;j++){
 const r=trendRows()[j].children
 assert.equal(r.length,run('P?6:4'))
 if(run('!!P'))assert.ok(r[5].textContent)
 if(j<=2||j===trendRows().length-1){r[0].children[0].onclick();assert.equal(run('bar'),run('R.trends['+(j-1)+'].bar'))}
}
fields.showAll.onclick()
assert.equal(trendRows().length,crossOnly)
console.log('Continuous areas and sweep table navigation verified')
