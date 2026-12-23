const fs = require('fs');
const path = require('path');
const root = path.resolve(__dirname, '../data/raw/manual_150');
const tasks = JSON.parse(fs.readFileSync(path.join(root, 'label_studio_import_150.json'), 'utf8'));
const output = [];
let unmatched = [0, 0];
function iou(a, b) {
  if (a.value.rectanglelabels[0] !== b.value.rectanglelabels[0]) return 0;
  const x = a.value, y = b.value;
  if ((x.rotation || 0) !== 0 || (y.rotation || 0) !== 0) throw Error('Rotated box needs special handling');
  const inter = Math.max(0, Math.min(x.x+x.width,y.x+y.width)-Math.max(x.x,y.x)) * Math.max(0, Math.min(x.y+x.height,y.y+y.height)-Math.max(x.y,y.y));
  return inter / (x.width*x.height + y.width*y.height - inter);
}
for (const task of tasks) {
  if (task.annotations.length !== 2) throw Error('Expected two annotations');
  const [a,b] = task.annotations.map(x => x.result.filter(r => r.type === 'rectanglelabels'));
  if (b.length > 20) throw Error('Too many boxes for exact matching');
  const memo = new Map();
  function solve(i,mask) {
    if (i===a.length) return {count:0,sum:0,pairs:[]};
    const key=`${i}:${mask}`; if(memo.has(key)) return memo.get(key);
    let best=solve(i+1,mask);
    for(let j=0;j<b.length;j++) if(!(mask & (1<<j))) {
      const score=iou(a[i],b[j]); if(score<=0) continue;
      const next=solve(i+1,mask | (1<<j));
      const candidate={count:next.count+1,sum:next.sum+score,pairs:[[i,j,score],...next.pairs]};
      if(candidate.count>best.count || (candidate.count===best.count && candidate.sum>best.sum)) best=candidate;
    }
    memo.set(key,best); return best;
  }
  const match=solve(0,0); unmatched[0]+=a.length-match.count; unmatched[1]+=b.length-match.count;
  const name=decodeURIComponent(task.data.image).split(/[\\/]/).pop();
  for(const [i,j,score] of match.pairs) output.push({image:name,cls:a[i].value.rectanglelabels[0],id1:a[i].id,id2:b[j].id,iou:score});
}
const csv = ['image,class,box_id_1,box_id_2,iou',...output.map(x=>[x.image,x.cls,x.id1,x.id2,x.iou.toFixed(8)].join(','))].join('\n')+'\n';
fs.writeFileSync(path.join(__dirname,'iou_manual_150_pairs.csv'),csv);
const vals=output.map(x=>x.iou).sort((a,b)=>a-b), mean=vals.reduce((s,x)=>s+x,0)/vals.length;
const stats={images:tasks.length,pairs:vals.length,unmatched,mean,median:(vals[Math.floor((vals.length-1)/2)]+vals[Math.floor(vals.length/2)])/2,min:vals[0],at_least_085:vals.filter(x=>x>=0.85).length,classes:{}};
for(const cls of [...new Set(output.map(x=>x.cls))]) {const v=output.filter(x=>x.cls===cls);stats.classes[cls]={count:v.length,mean:v.reduce((s,x)=>s+x.iou,0)/v.length};}
fs.writeFileSync(path.join(__dirname,'iou_manual_150_summary.json'),JSON.stringify(stats,null,2)+'\n');
console.log(JSON.stringify(stats,null,2));
