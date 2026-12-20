'use strict';
const $ = id => document.getElementById(id);
const labels = {
  Mentah: ['Mentah','mentah','Simpan di suhu ruang dan cek kembali saat buah mulai melunak.'],
  Matang: ['Matang','matang','Periksa teksturnya. Jika sedikit lunak saat ditekan, alpukat siap diolah.'],
  TerlaluMatang: ['Terlalu matang','terlalu','Periksa bagian dalam buah sebelum dikonsumsi.']
};
const pct = n => (100*n).toFixed(1).replace('.',',')+'%';
let queue = [], page = 0, viewingHistory = false;
function el(tag,text,cls) {
  const node = document.createElement(tag);
  node.textContent = text;
  if(cls) node.className = cls;
  return node;
}
function show(id) {
  for(const key of ['up','busy','out']) $(key).hidden = key!==id;
  for(const key of ['home','history']) {
    $(key).disabled = id==='busy';
    $(key).setAttribute('aria-pressed', String((key==='history')===viewingHistory));
  }
  window.scrollTo(0,0);
}
function home() {
  viewingHistory=false;
  show('up');
}
function drawQueue() {
  $('queue').hidden = !queue.length;
  $('count').textContent = queue.length+' foto dipilih';
  $('start').textContent = 'Scan '+queue.length+' Foto';
  $('files').replaceChildren();
  for(const item of queue) {
    const row = el('div','','file');
    const img = new Image();
    img.loading='lazy';
    img.alt='';
    img.src=item.url;
    const remove = el('button','Hapus','link');
    remove.onclick=()=>{
      URL.revokeObjectURL(item.url);
      queue=queue.filter(q=>q!==item);
      drawQueue();
    };
    row.append(img,el('span',item.file.name),remove);
    $('files').append(row);
  }
}
function clearQueue() {
  queue.forEach(q=>URL.revokeObjectURL(q.url));
  queue=[];
  drawQueue();
  $('err').hidden=true;
}
function add(files) {
  const errors=[];
  for(const file of files) {
    if(file.size>10485760) errors.push(file.name+' melebihi 10 MB.');
    else if(!/image\/(jpeg|png|webp)$/i.test(file.type) && !/\.(jpe?g|webp|png)$/i.test(file.name))
      errors.push(file.name+' tidak didukung.');
    else queue.push({file,url:URL.createObjectURL(file)});
  }
  $('err').hidden=!errors.length;
  $('err').textContent=errors.join(' ');
  drawQueue();
  if(queue.length) $('queue').scrollIntoView({block:'nearest'});
}
async function api(path,method='GET',body) {
  const headers={'X-Alpukat':'1'};
  if(method==='PATCH') headers['Content-Type']='application/json';
  const response=await fetch('/api/'+path,{method,headers,body});
  if(response.status===204) return;
  const data=await response.json().catch(()=>null);
  if(!response.ok || !data) throw Error(data?.error || 'Permintaan gagal. Coba lagi.');
  return data;
}
function card(s) {
  const node=$('card').content.firstElementChild.cloneNode(true);
  const q=selector=>node.querySelector(selector);
  const path='scans/'+s.id;
  q('.name').textContent=s.filename;
  q('img').src='/api/'+path+'/preview';
  const [label,key,tip]=labels[s.prediction];
  const chip=q('.chip');
  chip.textContent=label;
  chip.style.background='var(--'+key+')';
  chip.style.color='var(--on-'+key+')';
  q('.confidence').textContent=pct(s[key]);
  q('.tip').textContent=s[key]<.6?'Keyakinan rendah. Coba foto ulang dengan pencahayaan merata.':tip;
  for(const [name,k] of Object.values(labels)) {
    const bar=el('div','','bar'), track=el('div','','track'), fill=el('div','','fill');
    fill.style.background='var(--'+k+')';
    fill.style.width=(100*s[k])+'%';
    track.append(fill);
    bar.append(el('span',name),track,el('span',pct(s[k])));
    q('.bars').append(bar);
  }
  q('.feedback').textContent=s.correction?'Koreksi Anda · '+labels[s.correction][0]:'';
  for(const correction of [...Object.keys(labels),null]) {
    if(!correction && !s.correction) continue;
    const button=el('button',correction?labels[correction][0]:'Batalkan koreksi','btn alt');
    button.onclick=async()=>{
      try {
        const saved=await api(path,'PATCH',JSON.stringify({correction}));
        node.replaceWith(card(saved));
      } catch(e) { q('.err').textContent=e.message; }
    };
    q('.options').append(button);
  }
  q('.delete').onclick=async()=>{
    if(!confirm('Hapus hasil dan pratinjau foto ini dari riwayat?')) return;
    try {
      await api(path,'DELETE');
      node.remove();
      if(viewingHistory) await historyPage(page);
      else summarize();
    } catch(e) { q('.err').textContent=e.message; }
  };
  return node;
}
function summarize() {
  const count=$('results').querySelectorAll('article').length;
  const errors=$('results').querySelectorAll('.failure').length;
  $('summary').textContent=count+' hasil tersimpan'+(errors?' · '+errors+' gagal':'');
}
function finish(title) {
  $('title').textContent=title;
  show('out');
  $('title').focus();
}
async function scan() {
  if(!queue.length) return;
  const batch=crypto.randomUUID();
  $('progress').max=queue.length;
  $('progress').value=0;
  $('results').replaceChildren();
  $('pager').hidden=true;
  show('busy');
  for(const [i,{file}] of queue.entries()) {
    $('status').textContent='Menganalisis foto '+(i+1)+' dari '+queue.length;
    $('current').textContent=file.name;
    const body=new FormData();
    body.append('photo',file);
    body.append('batch',batch);
    body.append('position',i);
    try {
      const s=await api('scans','POST',body);
      $('results').append(card(s));
    } catch(e) {
      $('results').append(el('div',file.name+' · '+e.message,'failure'));
    }
    $('progress').value=i+1;
  }
  clearQueue();
  summarize();
  finish('Hasil Scan');
}
async function historyPage(n) {
  viewingHistory=true;
  $('status').textContent='Memuat riwayat…';
  $('current').textContent='';
  $('progress').removeAttribute('value');
  show('busy');
  $('results').replaceChildren();
  $('pager').hidden=true;
  try {
    const data=await api('history?page='+n);
    if(!data.items.length && n>0) return historyPage(n-1);
    page=n;
    $('summary').textContent=data.items.length?'Urutan terbaru berdasarkan waktu scan.':'Belum ada foto yang dipindai.';
    for(const batch of data.items) {
      const date=new Date(batch.created).toLocaleString('id-ID',{dateStyle:'medium',timeStyle:'short'});
      $('results').append(el('h2',date+' · '+batch.scans.length+' foto'));
      for(const s of batch.scans) $('results').append(card(s));
    }
    $('pager').hidden=!(page||data.more);
    $('page').textContent='Halaman '+(page+1);
    $('prev').disabled=!page;
    $('next').disabled=!data.more;
  } catch(e) { $('summary').textContent=e.message; }
  finish('Riwayat Scan');
}
$('prev').onclick=()=>historyPage(page-1);
$('next').onclick=()=>historyPage(page+1);
$('history').onclick=()=>historyPage(0);
$('again').onclick=$('home').onclick=home;
$('start').onclick=scan;
$('clear').onclick=clearQueue;
$('gal').onclick=$('drop').onclick=()=>$('fgal').click();
$('cam').onclick=()=>$('fcam').click();
for(const input of [$('fcam'),$('fgal')]) input.onchange=()=>{add(input.files);input.value='';};
$('drop').onkeydown=e=>{
  if(['Enter',' '].includes(e.key)){e.preventDefault();$('fgal').click();}
};
for(const type of ['dragenter','dragover','dragleave','drop']) {
  $('drop').addEventListener(type,e=>{
    e.preventDefault();
    $('drop').classList.toggle('over',type==='dragenter'||type==='dragover');
    if(type==='drop') add(e.dataTransfer.files);
  });
}
home();
