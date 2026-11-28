"""Render native draw.io XML using the mxGraph engine, without an online editor."""
from pathlib import Path
import json, urllib.request, sys
import xml.etree.ElementTree as ET
from playwright.sync_api import sync_playwright

P=Path(__file__).resolve().parent
NAME=sys.argv[1] if len(sys.argv)>1 else 'can-fl-cloud-flserver-edge-20261126'
xml=(P/(NAME+'.drawio')).read_text(encoding='utf-8')
model=ET.fromstring(xml).find('.//mxGraphModel')
W,H=int(model.get('pageWidth')),int(model.get('pageHeight'))
js=urllib.request.urlopen('https://cdn.jsdelivr.net/npm/mxgraph@4.2.2/javascript/mxClient.min.js',timeout=20).read().decode('utf-8')
with sync_playwright() as p:
    b=p.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True)
    page=b.new_page(viewport={'width':W,'height':H},device_scale_factor=1)
    page.set_content(f'<!doctype html><meta charset="utf-8"><body style="margin:0;background:white"><div id="graph" style="width:{W}px;height:{H}px"></div>')
    page.evaluate('window.mxLoadResources=false;window.mxLoadStylesheets=false;')
    page.add_script_tag(content=js)
    svg=page.evaluate('''args=>{
      const graph=new mxGraph(document.getElementById('graph'));
      graph.setEnabled(false);graph.setHtmlLabels(true);
      const doc=mxUtils.parseXml(args.xml),codec=new mxCodec(doc);
      codec.decode(doc.getElementsByTagName('mxGraphModel')[0],graph.getModel());
      graph.getView().validate();
      const out=mxUtils.createXmlDocument(),svg=out.createElementNS(mxConstants.NS_SVG,'svg');
      svg.setAttribute('xmlns',mxConstants.NS_SVG);svg.setAttribute('xmlns:xlink',mxConstants.NS_XLINK);
      svg.setAttribute('width',args.W);svg.setAttribute('height',args.H);svg.setAttribute('viewBox',`0 0 ${args.W} ${args.H}`);
      svg.setAttribute('style','background:white');
      const canvas=new mxSvgCanvas2D(svg);canvas.foEnabled=true;
      new mxImageExport().drawState(graph.getView().getState(graph.getModel().root),canvas);
      window.checks={cells:Object.keys(graph.getModel().cells).length,bounds:graph.getGraphBounds()};
      return mxUtils.getXml(svg);
    }''',{'xml':xml,'W':W,'H':H})
    (P/(NAME+'.svg')).write_text(svg,encoding='utf-8')
    print('mxGraph native model rendered',page.evaluate('checks'))
    # This preview is rendered from the native model by mxGraph, not hand-redrawn.
    page.set_content('<!doctype html><meta charset="utf-8"><body style="margin:0;background:white">'+svg+'</body>')
    page.screenshot(path=str(P/(NAME+'.png')),timeout=15000)
    print('SVG and PNG complete')
    b.close()
