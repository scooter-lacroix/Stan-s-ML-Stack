const entities={"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"};
export const esc=value=>String(value??"").replace(/[&<>"']/g,character=>entities[character]);
