// Tests state handling without opening a network connection or depending on a browser.
import {readFileSync,existsSync} from 'node:fs'
import {join} from 'node:path'
import vm from 'node:vm'
import assert from 'node:assert/strict'
const dir=process.argv[2]
const html=readFileSync(join(dir,'index.html'),'utf8')
const fields={}
class Element{
 constructor(){this.children=[];this.currentTime=0;this.readyState=0;this.paused=true;this.value='';this.seeking=false}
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
   assert.ok(existsSync(join(dir,el.src)))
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
   get('again').onclick()
   close(el.currentTime,0)
   for(const a of get('links').children)assert.ok(existsSync(join(dir,a.href)))
  }
 }
}
console.log('Player checks',trials)
