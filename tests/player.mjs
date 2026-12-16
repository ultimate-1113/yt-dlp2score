// Tests state handling without opening a network connection or depending on a browser.
import {readFileSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import vm from 'node:vm'
import assert from 'node:assert/strict'
const dir=process.argv[2]
const html=readFileSync(join(dir,process.argv[3]||'index.html'),'utf8')
const fields={}
class Element{
 constructor(){this.children=[];this.currentTime=0;this.readyState=0;this.paused=true;this.value='';this.seeking=false}
 setAttribute(key,value){this[key]=value}
 add(a){this.append(a);if(this.children.length===1)this.value=a.value}
 append(a){this.children.push(a)}
 pause(){this.paused=true}
 play(){this.paused=false;return Promise.resolve()}
 replaceChildren(){this.children=[];this.value=''}
 load(){this.currentTime=0;this.readyState=0;this.playbackRate=1}
 ready(){this.readyState=1;this.onloadedmetadata()}
}
class Option{constructor(label,value){this.value=String(value);this.label=label}}
const document={addEventListener(){},getElementById:id=>fields[id]??(fields[id]=new Element()),createElement:()=>new Element()}
const sandbox=vm.createContext({document,Option})
const run=code=>vm.runInContext(code,sandbox)
run(html.split('<script>')[1].split('</script>')[0])
const get=id=>document.getElementById(id)
const change=(id,value)=>{get(id).value=String(value);get(id).onchange()}
const scrub=t=>{get('seek').value=String(t);get('seek').oninput();get('seek').onchange()}
const close=(a,b)=>assert.ok(Math.abs(a-b)<.0005,a+' / '+b)
const cfg=run('cfg')
let trials=0
for(const laps of cfg.laps){
 change('mode',laps)
 for(const k of Object.keys(cfg.labels)){
  change('part',k)
  for (const type of ['audio','practice','movie']){
   if(!cfg.passes[laps].files[k][type])continue
   change('which',type)
   const el=run('el')
   assert.ok(existsSync(join(dir,decodeURIComponent(el.src))))
   const start=run('wasBase')
   change('rate',2)
   scrub(start+.1)
   el.ready()
   close(el.currentTime,start+.1)
   assert.equal(el.playbackRate,2)
   for(const pos of [.07,.2,.41,.55,.84,.97]){
    const sec=pos*run('total')
    scrub(sec)
    el.ontimeupdate()
    close(el.currentTime,sec)
    const target=cfg.passes[laps].notes[k].map(x=>x+start).find(v=>v>sec+.025)
    get('next').onclick()
    close(el.currentTime,target??sec)
    trials++
   }
   for(const lap of [1,laps,Math.min(2,laps),1]){
    const b=lap===1?1:cfg.back
    change('bar',cfg.back)
    change('lap',lap)
    change('bar',b)
    close(el.currentTime,start+cfg.bars[b-1][1]+(lap-1)*cfg.period)
    assert.equal(+get('lap').value,lap)
    assert.equal(+get('bar').value,b)
    if(lap>1){
     const at=el.currentTime
     scrub(at-1/48000)
     assert.equal(+get('lap').value,lap-1)
     assert.equal(+get('bar').value,cfg.bars.length)
     scrub(at)
     assert.equal(+get('lap').value,lap)
     assert.equal(+get('bar').value,cfg.back)
    }
    trials++
   }
   get('again').onclick()
   close(el.currentTime,0)
   for(const a of get('links').children)assert.ok(existsSync(join(dir,decodeURIComponent(a.href))))
  }
 }
}
console.log('Player checks',trials)
