"""Make a local, single-file reading copy of the generated HTML edition."""

import base64
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"


def pack():
    def css(path):
        def embed(match):
            src = (path.parent / match[1].strip("\"'")).resolve()
            assert src.is_relative_to(SITE)
            data = base64.b64encode(src.read_bytes()).decode()
            return f"url(data:font/{src.suffix[1:]};base64,{data})"

        return re.sub(r"url\(([^)]+)\)", embed, path.read_text(encoding="utf8"))

    pages, assets, licenses = {}, {}, {}
    for f in sorted(SITE.rglob("*")):
        if not f.is_file():
            continue
        name = f.relative_to(SITE).as_posix()
        if f.suffix == ".html":
            pages[name] = f.read_text(encoding="utf8")
        elif f.suffix == ".css":
            assets[name] = css(f)
        elif f.suffix == ".js" and f.name != "local-index.js":
            assets[name] = f.read_text(encoding="utf8")
        elif f.name.endswith("OFL.txt") or f.name == "LICENSE":
            licenses[name] = f.read_text(encoding="utf8")
    licenses["Book"] = (ROOT / "LICENSE").read_text(encoding="utf8")
    return dict(
        pages=pages,
        assets=assets,
        licenses=licenses,
        search=json.loads((SITE / "search-index.json").read_bytes()),
        evidence=json.loads((SITE / "evidence.json").read_bytes()),
    )


SHELL = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hidden Information · Gnomon</title>
<style>
html,body,iframe {margin:0;width:100%;height:100%;border:0;display:block}
body {color:#001a20;background:white}
#atlas-nav {display:flex;gap:1.5rem;background:#063e38;align-items:center;height:2.75rem;padding:0 1rem;font:600 .9rem/1.2 system-ui,sans-serif}
#atlas-nav a {color:#fff;text-underline-offset:.2em}
#atlas-page {height:calc(100% - 2.75rem)}
[hidden],#atlas-nav[hidden] {display:none}
noscript {display:block;font:1.2rem/1.55 Georgia,serif;margin:8vh auto;max-width:34rem;padding:1rem}
</style>
<noscript>This offline edition uses JavaScript for its navigation and typesetting. The continuous Markdown edition is available in the book repository.</noscript>
<iframe title="Hidden Information · reader"></iframe>
<nav id="atlas-nav" aria-label="Return from the atlas" hidden>
  <a href="#/index.html">← Hidden Information</a>
  <a href="#/companion.html#reconstruction-atlas">Research companion</a>
</nav>
<script type="application/json" id="edition">__PACKAGE__</script>
<script>
const data=JSON.parse(document.getElementById("edition").textContent);
const frame=document.querySelector("iframe"), base="https://book.invalid/";
const urls={};
for(const [key,content] of Object.entries(data.assets)){
  urls[key]=URL.createObjectURL(new Blob([content],{type:key.endsWith(".css")?"text/css":"text/javascript"}));
}
// The self-contained atlas has its own hash router and uses replaceState.
// Give it a document URL. An about:srcdoc frame would send its fragment
// links to the book router and lose the selected paper, release or family.
const atlas="labs/reconstruction-atlas.html";
const atlasUrl=Object.hasOwn(data.pages,atlas)?
  URL.createObjectURL(new Blob([data.pages[atlas]],{type:"text/html;charset=utf-8"})):null;
const jsonFile=URL.createObjectURL(new Blob([JSON.stringify(data.evidence,null,2)],{type:"application/json"}));
const licenses=URL.createObjectURL(new Blob([Object.entries(data.licenses).map(([k,v])=>k+"\n\n"+v).join("\n\n")],{type:"text/plain"}));
const own=(o,k)=>Object.prototype.hasOwnProperty.call(o,k);
let current=null;
const atlasNav=document.getElementById("atlas-nav");
let atlasFrame=null;
function anchor(dest){
  const doc=frame.contentDocument;
  if (!doc) return;
  const target=doc.getElementById(dest);
  if(target?.matches(".moved-heading")){
    location.replace("#/"+target.getAttribute("href"));
    return;
  }
  if(!target){frame.contentWindow.scrollTo({top:0,behavior:"instant"});return}
  for(let up=target;up;up=up.parentElement)if(up.tagName==="DETAILS")up.open=true;
  target.scrollIntoView({block:"start",behavior:"instant"});
}
function route(){
  const [requested,id=""]=location.hash.slice(2).split("#");
  const page=own(data.pages,requested)?requested:"index.html";
  // Give the atlas a fresh browsing context. Converting the reader's existing
  // srcdoc frame into a blob in place leaves a blank step in Back history.
  if(atlasFrame){
    atlasFrame.remove();
    atlasFrame=null;
    atlasNav.hidden=true;
    frame.hidden=false;
    document.title=frame.contentDocument?.title||"Hidden Information · Gnomon";
  }
  if(page===atlas && atlasUrl){
    frame.hidden=true;
    atlasNav.hidden=false;
    document.title="What survives? A reading atlas of reconstruction";
    atlasFrame=document.createElement("iframe");
    atlasFrame.id="atlas-page";
    atlasFrame.title=document.title;
    atlasFrame.src=atlasUrl+(id?"#"+id:"");
    atlasNav.after(atlasFrame);
    return;
  }
  if(current===page){anchor(id);return}
  current=page;
  const source=data.pages[page].replace(/(src|href)="([^"]+\.(?:js|css))"/g,(m,attr,ref)=>{
    const key=new URL(ref,base+page).pathname.slice(1);
    return own(urls,key)?attr+'="'+urls[key]+'"':m;
  });
  frame.onload=()=>{
    if(page!==current)return;
    const doc=frame.contentDocument;
    if(!doc || doc.documentElement.dataset.readerPage!==page)return;
    document.title=doc.title;
    doc.addEventListener("click",ev=>{
      const link=ev.target.closest("a[href]");
      if(!link||ev.defaultPrevented||link.hasAttribute("download"))return;
      const raw=link.getAttribute("href");
      if(!raw||/^(?:https?:|mailto:|blob:|data:)/i.test(raw))return;
      const to=new URL(raw,base+page), path=to.pathname.split("/").slice(-2);
      const key=path[0]==="labs"?path.join("/"):path.at(-1);
      if(key==="evidence.json"){
        ev.preventDefault();
        const a=doc.createElement("a");a.download="evidence.json";a.href=jsonFile;a.click();return
      }
      if(!own(data.pages,key))return;
      ev.preventDefault();
      doc.querySelector(".sidebar")?.classList.remove("open");
      const value="#/"+key+to.hash;
      if(ev.ctrlKey||ev.metaKey||ev.shiftKey)window.open(location.href.split("#")[0]+value,"_blank","noopener");
      else if(location.hash===value)anchor(to.hash.slice(1));
      else location.hash=value;
    });
    const footer=doc.querySelector(".site-footer");
    if(footer){
      const l=doc.createElement("a");
      l.href=licenses;l.download="Licenses.txt";l.textContent="Book, fonts and KaTeX licenses";
      footer.append(" · ",l);
    }
    // Wait for the math and body fonts before measuring an anchor near the end.
    doc.fonts.ready.then(()=>{
      if(page===current && doc===frame.contentDocument)
        anchor(location.hash.slice(2).split("#")[1]||"");
    });
  };
  const preload='<script>document.documentElement.dataset.readerPage='+JSON.stringify(page)+';window.localBookIndex=parent.dataIndex;<\/script>';
  // All chapters and labs have a title. Some omit the optional head end tag.
  frame.srcdoc=source.replace("</title>","</title>"+preload);
}
window.dataIndex=data.search;
window.addEventListener("hashchange",route);
route();
</script></html>"""


def main(target):
    data = pack()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    path = Path(target)
    if path.exists():
        raise FileExistsError("Choose a fresh output path for the reader")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(SHELL.replace("__PACKAGE__", payload).encode("utf8"))
    print(len(data["pages"]), "pages and", len(data["assets"]), "assets in", path)


if __name__ == "__main__":
    main(sys.argv[1])
