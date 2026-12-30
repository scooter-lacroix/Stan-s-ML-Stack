'use strict';
document.querySelectorAll('.copy').forEach(button=>{
  const code=button.closest('.cmd')?.querySelector('code');
  if(!code||!navigator.clipboard?.writeText)return;
  button.hidden=false;
  button.addEventListener('click',async()=>{
    const status=document.getElementById('copy-status'),label=button.querySelector('span');
    try{await navigator.clipboard.writeText(code.textContent);if(label)label.textContent='Copied';if(status)status.textContent='Command copied.';setTimeout(()=>{if(label)label.textContent='Copy'},1600);}
    catch{if(status)status.textContent='Copy not available. Select the command text to copy it.'; const s=window.getSelection();if(s){s.removeAllRanges();const range=document.createRange();range.selectNodeContents(code);s.addRange(range)}}
  });
});
const filmLink=document.querySelector('.subact[href="#film"]'),film=document.querySelector('#film video');
if(filmLink&&film)filmLink.addEventListener('click',()=>{film.focus({preventScroll:true});film.play().catch(()=>{});});
