"""Report page: all labelled plates with the cross-validated CRNN reading, split into predicted correctly / incorrectly.
Differences are highlighted; labels are editable (download a CSV of the labels you changed).
usage: python make_cv_report.py OUT_DIR   (needs reports/results/finetune_cv_v6_plates.json from finetune_crnn.py cv v6)"""
import base64, csv, difflib, html, json, os, sys
import cv2, plate_utils as pu
CL = pu.load_classes(); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
DELETE = len(sys.argv) > 2 and sys.argv[2] == "delete"
DELBOX = "<div style='padding:8px 14px;background:#fff8e1'>If the download button does nothing, copy the list of deleted plates from this box and paste it in the chat:<br><textarea id=dellist rows=3 style='width:98%' readonly></textarea></div>"
data = json.load(open("reports/results/finetune_cv_v6_plates.json", encoding="utf-8"))
DIG = "०१२३४५६७८९"

def diff_html(label, reading):
    a, b = pu.tokenize(label, CL), pu.tokenize(reading, CL) if reading.replace(" ", "") else []
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False); out = ""
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        seg = "".join(b[j1:j2])
        if op == "equal": out += html.escape(seg)
        elif seg: out += f"<span class=bad>{html.escape(seg)}</span>"
        if op in ("delete", "replace") and i2 > i1 and not seg: out += "<span class=miss>▁</span>"
    # keep the original row separator visible
    return out

def card(n, x):
    im = cv2.imread(f"data/{x['dir']}/{x['file']}"); s = 420 / im.shape[1]
    im = cv2.resize(im, (420, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    b64 = base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
    fmt = "new format" if x["label"][0] in DIG else "zone letter"
    same_chars = x["label"].replace(" ", "") == x["cv_reading"].replace(" ", "")
    note = " <i class=note>only the row split differs</i>" if (not x["correct"] and same_chars) else ""
    rd = html.escape(x["cv_reading"]) if x["correct"] else diff_html(x["label"], x["cv_reading"])
    return (f"""<div class=card data-fmt="{fmt}"><div class=top><b>#{n}</b> <span class=src>{html.escape(x['file'])}</span><span class=tag>{fmt}</span></div>
<img src="data:image/jpeg;base64,{b64}">
<div class=row>model read: <span class=rd>{rd}</span>{note}</div>
<div class=row>label: <input class=txt data-f="{x['file']}" data-dir="{x['dir']}" data-orig="{html.escape(x['label'])}" data-read="{html.escape(x['cv_reading'])}" value="{html.escape(x['label'])}" spellcheck=false>
<button class=use>use model's reading</button></div>"""
    + ("<div class=row><button class=del onclick=toggleDel(this)>🗑 delete this plate</button></div>" if DELETE else "") + "</div>")

ok = [x for x in data if x["correct"]]; bad = [x for x in data if not x["correct"]]
n = 0; secs = ""
for title, items, cls in ((f"Predicted INCORRECTLY ({len(bad)})", bad, "bad"), (f"Predicted CORRECTLY ({len(ok)})", ok, "ok")):
    cards = ""
    for x in items: n += 1; cards += card(n, x)
    secs += f"<h2 class={cls}>{title}</h2><main>{cards}</main>"
def pct(sel, f): s = [x for x in sel if f(x)]; return len([x for x in s if x["correct"]]), len(s)
z = pct(data, lambda x: x["label"][0] not in DIG); nf = pct(data, lambda x: x["label"][0] in DIG)
page = f"""<!doctype html><meta charset=utf-8><title>CRNN v6 cross-validated readings, all {len(data)} plates</title>
<style>body{{font-family:system-ui;margin:0;background:#f3f3f3}}header{{position:sticky;top:0;background:#222;color:#fff;padding:10px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;z-index:5}}
button{{padding:5px 10px;font-size:13px}}main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:12px;padding:12px}}
h2{{margin:14px 12px 0;padding:8px 12px;border-radius:6px;color:#fff}}h2.bad{{background:#c0392b}}h2.ok{{background:#1b9e4b}}
.card{{background:#fff;border-radius:8px;padding:10px;box-shadow:0 1px 3px #0003}}.card img{{width:100%;display:block;border-radius:4px}}
.top{{display:flex;gap:8px;align-items:center;margin-bottom:6px}}.src{{color:#777;font-size:12px}}.tag{{margin-left:auto;font-size:11px;background:#e3e8ef;border-radius:9px;padding:1px 8px}}
.row{{margin-top:6px;font-size:13px;color:#444}}.rd{{font-size:22px;color:#111;font-family:'Noto Sans Devanagari','Kohinoor Devanagari',sans-serif}}
.bad{{color:#d00000;font-weight:700}}.miss{{color:#d00000}}.note{{color:#b36b00}}
.txt{{width:60%;font-size:22px;padding:4px;font-family:'Noto Sans Devanagari','Kohinoor Devanagari',sans-serif}}.txt.changed{{background:#fff3c4}}.hide{{display:none}}.card.deleted{{opacity:.35;outline:3px solid #c0392b}}.card.deleted .del{{background:#ffd54a}}.del{{background:#f4c7c3}}</style>
<header><b>CRNN v6, five-fold cross-validated: {len(ok)}/{len(data)} correct ({len(ok)/len(data):.0%})</b>
<span>zone-letter {z[0]}/{z[1]} ({z[0]/z[1]:.0%}) · new format {nf[0]}/{nf[1]} ({nf[0]/nf[1]:.0%})</span>
<span><button onclick="flt('all')">All</button> <button onclick="flt('zone letter')">Zone letter</button> <button onclick="flt('new format')">New format</button></span>
<span id=cnt></span>{"<b id=delcount style=\"color:#c0392b\">0 deleted</b><button onclick=saveDel()>Download deleted-plates.csv</button>" if DELETE else ""}<button onclick="save()">Download corrected labels.csv</button></header>{DELBOX if DELETE else ""}{secs}
<script>
function flt(f){{document.querySelectorAll('.card').forEach(c=>c.classList.toggle('hide',f!=='all'&&c.dataset.fmt!==f))}}
function cnt(){{document.getElementById('cnt').textContent=document.querySelectorAll('.txt.changed').length+' labels changed'}}
document.querySelectorAll('.card').forEach(c=>{{const t=c.querySelector('.txt'),u=c.querySelector('.use');
 const ch=()=>{{t.classList.toggle('changed',t.value!==t.dataset.orig);cnt()}};t.oninput=ch;u.onclick=()=>{{t.value=t.dataset.read;ch()}}}});cnt();
const DKEY='cv_deleted_v2';let delmap={{}};try{{delmap=Object.assign(JSON.parse(localStorage.getItem('cv_deleted_v1')||'{{}}'),JSON.parse(localStorage.getItem(DKEY)||'{{}}'))}}catch(e){{}}
function refreshDel(){{const n=document.querySelectorAll('.card.deleted').length;document.getElementById('delcount').textContent=n+' deleted';
 const L=[];document.querySelectorAll('.card.deleted').forEach(c=>L.push(c.querySelector('.txt').dataset.f));document.getElementById('dellist').value=L.join('\\n');
 try{{localStorage.setItem(DKEY,JSON.stringify(delmap))}}catch(e){{}}}}
function toggleDel(btn){{const c=btn.closest('.card'),f=c.querySelector('.txt').dataset.f;c.classList.toggle('deleted');
 const d=c.classList.contains('deleted');btn.textContent=d?'↩ undo delete':'🗑 delete this plate';delmap[f]=d?1:0;refreshDel()}}
document.querySelectorAll('.card').forEach(c=>{{const f=c.querySelector('.txt').dataset.f;if(delmap[f]){{c.classList.add('deleted');const b=c.querySelector('.del');if(b)b.textContent='↩ undo delete'}}}});
function saveDel(){{let o='filename,dir,label,deleted\\n';document.querySelectorAll('.card').forEach(c=>{{const t=c.querySelector('.txt');o+=t.dataset.f+','+t.dataset.dir+','+t.value.trim()+','+(c.classList.contains('deleted')?1:0)+'\\n'}});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+o],{{type:'text/csv'}}));a.download='deleted_plates.csv';document.body.appendChild(a);a.click();a.remove()}}
document.getElementById('delcount')&&refreshDel();
function save(){{let o='filename,dir,old_label,label,changed\\n';document.querySelectorAll('.txt').forEach(t=>{{o+=t.dataset.f+','+t.dataset.dir+','+t.dataset.orig+','+t.value.trim()+','+(t.value!==t.dataset.orig?1:0)+'\\n'}});
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\ufeff'+o],{{type:'text/csv'}}));a.download='cv_labels_checked.csv';a.click()}}
</script>"""
open(OUT + ("/plates_cv_delete.html" if DELETE else "/plates_cv_report.html"), "w", encoding="utf-8").write(page)
print("wrote", OUT, len(bad), "incorrect +", len(ok), "correct")
