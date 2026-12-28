"""Compare independently supplied *.ref files and saved OCR API responses offline."""
import difflib
from html import escape
import json
from pathlib import Path
import sys

def distance(a,b):
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        row = [i]
        for j,y in enumerate(b,1):
            row.append(min(prev[j]+1,row[-1]+1,prev[j-1]+(x!=y)))
        prev = row
    return prev[-1]

def score(a,b):
    return distance(a,b),distance("".join(a.split()),"".join(b.split()))

def highlight(a,b):
    chunks = []
    for op,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if op=='equal':
            chunks.append(escape(a[i:j]))
        else:
            chunks.append('<del>'+escape(a[i:j])+'</del><ins>'+escape(b[k:l])+'</ins>')
    return ''.join(chunks)

def report(root, expanded=False):
    rows, sections = [], []
    totals = [0]*5
    groups = {}
    for ref in sorted(root.glob("*.ref")):
        name = ref.stem
        info = json.loads((root/(name+".meta")).read_text(encoding="utf8"))
        expected = ref.read_text(encoding="utf8").rstrip("\n")
        def load(tag):
            return json.loads((root/(name+"."+tag+".json")).read_text(encoding="utf-8-sig"))
        if not expanded and "baseline" not in info:
            continue
        if expanded:
            group = ("1 · Önceki örnekler" if "index" not in info else
                     "2 · Genişletilen test" if info["index"]<24 else "3 · Ayrılan son grup")
            info["baseline"] = "v1" if "index" in info else "final"
            info.setdefault("note","Veri kümesindeki kontrol metni kullanıldı. Üstü çizili yazılar, başlıklar ve satır boşlukları etikette farklı olabilir.")
            info["name"] = group[:1]+" · "+info["name"]
        final = load("v2" if expanded else "final")
        first = load(info["baseline"])
        values = [*score(expected,first["text"]), *score(expected,final["text"])]
        if expanded:
            summary = groups.setdefault(group,[0]*9)
            counts = [1,*values,int(values[2]<values[0]),int(values[2]==values[0]),
                      int(values[2]>values[0]),len(expected)]
            groups[group] = [a+b for a,b in zip(summary,counts)]
        if info["baseline"]=="before":
            totals = [x+y for x,y in zip(totals,values+[len(expected)])]
        print(name, final["language"], values, len(expected))
        label = escape(info["name"])
        key = escape(name)
        old = "Ara sürüm" if info["baseline"]=="after" or info.get("index",0)>=24 else "Önce"
        rows.append(f'<tr><td><a href="#{key}">{label}</a></td><td>{escape(final["language"] or "—")}</td><td>{values[0]} → {values[2]}</td><td>{values[1]} → {values[3]}</td></tr>')
        sections.append(f"""<section id="{key}"><a href="#top">↑ Özet</a>
        <h2>{label}</h2><p>{escape(info["note"])}</p><p>{escape(' '.join(final.get("warnings",[])))}</p>
        <p><a href="{escape(info['source'])}">Kaynak</a> · <a href="{key}">Görseli aç</a> · {final['angle']}° dönüş · {escape(final['style'])}</p>
        <details><summary>Orijinal görüntüyü göster</summary><img loading="lazy" src="{key}" alt="{label}"></details>
        <div><article><h3>Referans</h3><pre>{escape(expected)}</pre></article>
        <article><h3>{old}</h3><pre>{escape(first["text"])}</pre></article>
        <article><h3>Son OCR</h3><pre>{escape(final["text"])}</pre></article></div>
        <h3>Yeni kontrollerin değiştirdiği yerler</h3><pre>{highlight(first["text"],final["text"]) if first["text"]!=final["text"] else "Metin değişmedi."}</pre>
        <h3>Referanstan son OCR’a farklar</h3><pre>{highlight(expected,final["text"])}</pre></section>""")
    print('before/after/length',totals)
    page = """<!doctype html><html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>El yazısı kod testleri</title><style>
    body{font:16px/1.5 system-ui;color:#183045;background:#f4f6f8;margin:4vw auto;width:94%;max-width:1400px}
    section,table{background:white;border:1px solid #dbe3ea;border-radius:12px;padding:18px;margin:24px 0;width:100%;box-sizing:border-box}
    td,th{text-align:left;padding:6px;border-bottom:1px solid #edf1f5}a,summary{color:#075aae;cursor:pointer}div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(340px,100%),1fr));gap:12px}
    pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f8fa;padding:12px;tab-size:4;font-size:14px}
    img{max-width:100%;max-height:76vh}del{background:#ffc6c4}ins{background:#b2f1d8}
    @media(max-width:600px){table{font-size:12px;padding:0}td,th{padding:3px}}
    </style><body id="top"><h1>El yazısı kod testleri</h1>
    <p>Değerler referansa ulaşmak için gereken karakter ekleme, silme veya değiştirme sayısıdır. Düşük değer daha iyi. İlk sütun boşluk, sekme ve satır sonlarını içerir. İkinci ölçüm tüm boşlukları yok sayar, dolayısıyla girinti ve metin sabitleri için yeterli değildir.</p>
    <p>İlk dokuz örnek için ilk ve son sürüm karşılaştırıldı. Shakib ve Sawant örnekleri ara sürümle eklendi ve toplamın dışında tutuldu. Veri kümesi etiketi olmayanlarda görselden elle kontrol metni yazıldı. Yazı sahipliği yalnızca yayımlayanın beyanına dayanır. Test örnekleri geliştirme sırasında incelendi.</p>
    <p><del>Referansta olan</del> · <ins>OCR ile gelen</ins> · Değişmeyen metin renksizdir.</p>
    <table><tr><th>Örnek</th><th>Algılanan dil</th><th>Ham fark</th><th>Boşluksuz fark</th></tr>"""
    page += ''.join(rows) + '</table>' + ''.join(sections) + '</body></html>'
    if expanded:
        summary = "<table><tr><th>Grup</th><th>Görsel</th><th>Ham fark</th><th>Boşluksuz</th><th>İyileşti / Aynı / Kötüleşti</th></tr>"
        for group,(n,a,b,c,d,good,same,bad,length) in sorted(groups.items()):
            print(group,n,a,b,c,d,good,same,bad,length)
            summary += f"<tr><td>{group}</td><td>{n}</td><td>{a} → {c}</td><td>{b} → {d}</td><td>{good} / {same} / {bad}</td></tr>"
        intro = """<p>İlk 11 ve sonraki 20 görsel geliştirmede kullanıldı. Son 10 görselin sonuçları değişiklikler tamamlanana kadar incelenmedi. Üçüncü grup ara sürümden son sürüme geçişi ölçüyor. İlk okumalar sabit tutularak yalnızca yeni doğrulama adımları çalıştırıldı. Gruplar farklı başlangıçlara sahip.</p>
        <p>Durum ham farka göre belirlenir. Referanslardaki boşluklar ve el yazısı yorumları farklılık gösterebilir. Sonuçlar doğrudan yazara veya programın doğru çalışmasına ilişkin bir ölçüm değildir.</p>"""
        page = page[:page.index("<p>İlk dokuz")] + summary+"</table>"+intro+page[page.index("<p><del>"):]
    (root/('karsilastirma.html' if expanded else 'rapor.html')).write_text(page,encoding="utf8")

if __name__ == "__main__":
    report(Path(sys.argv[1]), "--expanded" in sys.argv)
