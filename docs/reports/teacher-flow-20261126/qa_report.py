"""Validate report evidence and browser interactions, saving visual QA images."""
from pathlib import Path
import json, math, hashlib, re
from playwright.sync_api import sync_playwright

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/'evidence.json').read_text(encoding='utf-8'))
assert len(d['selected'])==2
assert len(d['window']['rows'])==128
assert len(d['segments'])==4
assert all(len(s['chosen'])==5 for s in d['segments'])
assert d['selected'][0]['masked'] is False and d['selected'][1]['masked'] is True
for s in d['segments']:
    assert len(s['ids'])==len(s['msg'])==len(s['offsets'])==len(s['tokens'])==len(s['masked_input'])==len(s['labels'])
    assert len(s['char_map'])==len(s['text'])
    assert set(m for m in s['msg'] if m>=0)==set(range(s['index']*32,s['index']*32+32))
    for i,(orig,inp,label,m) in enumerate(zip(s['ids'],s['masked_input'],s['labels'],s['msg'])):
        masked=m in s['chosen']
        assert inp==(d['special']['mask'] if masked else orig)
        assert label==(orig if masked else -100)
    for a,b in s['offsets']: assert 0<=a<=b<=len(s['text'])
assert math.isclose(sum(d['forward']['nll'])/len(d['forward']['nll']),d['forward']['loss'],rel_tol=1e-6)
for x in d['forward']['tokens']:
    assert math.isclose(-math.log(x['probability']),x['nll'],abs_tol=2e-5)
assert len(d['score']['messages'])==128
assert sorted(d['score']['messages'])[-5:]==sorted(d['score']['top5'])
assert math.isclose(sum(d['score']['top5'])/5,d['score']['window'],abs_tol=1e-12)
for m in d['selected']:
    assert len(m['payload'])==8
    assert m['text']==f"{m['can_id']:04x} "+' '.join(f'{x:02x}' for x in m['payload'])+f" {math.floor(m['gap']+.5)}"
    assert math.isclose((m['ts']-m['previous_ts'])*1000,m['gap'],abs_tol=1e-9)
root=HERE.parents[2]
for path,h in d['provenance']['source_hashes'].items():
    assert hashlib.sha256((root/'src/canfl'/path).read_bytes()).hexdigest()==h

out=HERE/'qa';out.mkdir(exist_ok=True)
errors=[];checks=[]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1000},device_scale_factor=1)
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((HERE/'index.html').as_uri());page.wait_for_function('window.reportState && window.reportState.chapters===18')
    page.screenshot(path=str(out/'01-overview-desktop.png'))
    assert page.locator('#raw-cases .rawline').count()==2
    assert all(x['raw'] in page.locator('#raw-cases').inner_text() for x in d['selected'])
    for name in ['raw','text','tokenizer','mapping','mask','forward','scoring','auc']:
        page.evaluate('(id)=>window.scrollTo({top:document.getElementById(id).getBoundingClientRect().top+window.scrollY-document.querySelector("header").offsetHeight,behavior:"instant"})',name)
        page.wait_for_function('(id)=>document.querySelector("#nav a.active")?.getAttribute("href")==="#"+id',arg=name)
        if name in ['raw','mapping','mask','forward','scoring']:
            page.screenshot(path=str(out/f'{name}-desktop.png'))
    # Token selection must change displayed offsets and selected state.
    buttons=page.locator('#token-cases .token'); buttons.nth(1).click()
    assert 'ID' in page.locator('#token-detail').inner_text()
    assert page.locator('#token-cases .token.sel').count()==1
    page.select_option('#map-case','1')
    assert '第 8 筆報文' in page.locator('#mapping-detail').inner_text()
    page.locator('#mapping-tokens .token').nth(2).click()
    assert page.locator('#mapping-chars .active').count()>0
    page.locator('#mask-toggle').click()
    assert page.locator('#mask-grid .masked').count()==5
    assert page.locator('#mask-cases .is-mask').count()>0
    page.locator('#mask').screenshot(path=str(out/'mask-after-desktop.png'))
    page.select_option('#group','3')
    assert page.locator('#group-grid .group-active').count()==4
    assert '3、11、19、27' in page.locator('#group-detail').inner_text()
    page.locator('#threshold-slider').fill('0.9');page.locator('#threshold-slider').dispatch_event('input')
    assert 'TP 0' in page.locator('#confusion').inner_text()
    assert 'AUC = 0.75' in page.locator('#roc').text_content()
    with page.expect_download() as download:
        page.locator('#download').click()
    saved=download.value
    assert saved.suggested_filename=='canfl-teacher-flow-evidence.json'
    page.locator('#present').click()
    assert page.locator('.chapter:visible').count()==1
    page.locator('#nav a').first.click()
    page.locator('#next').click()
    assert page.locator('#raw').is_visible()
    page.keyboard.press('ArrowRight')
    assert page.locator('#frames').is_visible()
    page.keyboard.press('Escape')
    assert not page.locator('body').evaluate('(e)=>e.classList.contains("present-mode")')
    checks.append('desktop: source lines, token selection, mapping, masks, groups, threshold, AUC, JSON download, presentation controls')
    # At every viewport, check whole-page overflow and every section's visible text.
    for width in [1440,1024,768,390,320]:
        page.set_viewport_size({'width':width,'height':900})
        page.wait_for_timeout(150)
        overflow=page.evaluate('document.documentElement.scrollWidth>window.innerWidth+1')
        assert not overflow,f'page overflow at {width}'
        bad=page.evaluate('''() => [...document.querySelectorAll('h1,h2,h3,p,.format-line,.rawline,.tensor,.flow-node,.segmentbox')].filter(e=>{let r=e.getBoundingClientRect();return r.width>0&&(r.right>innerWidth+1||r.left < -1)}).map(e=>e.className+': '+e.textContent.slice(0,60))''')
        assert not bad,f'content overflow at {width}: {bad}'
        if width==390:
            page.evaluate('window.scrollTo({top:0,behavior:"instant"})');page.wait_for_timeout(100);page.screenshot(path=str(out/'overview-mobile.png'))
            page.locator('#mapping').screenshot(path=str(out/'mapping-mobile.png'))
            page.locator('#mask').screenshot(path=str(out/'mask-mobile.png'))
        checks.append(f'viewport {width}: no document or principal content overflow')
    page.set_viewport_size({'width':1440,'height':1000})
    # Wait for animation buttons to complete rather than asserting just presence.
    page.locator('#format-play').click();page.wait_for_function("document.getElementById('format-status').textContent.includes('完成')")
    page.locator('#accum-play').click();page.wait_for_function("document.getElementById('accum-status').textContent.includes('optimizer更新')")
    assert page.locator('[data-bucket].filled').count()==4
    page.locator('#group-play').click();page.wait_for_function("document.getElementById('group').value==='7'")
    checks.append('format, gradient-accumulation teaching, and eight-group animation completed')
    page.emulate_media(reduced_motion='reduce')
    assert page.evaluate("matchMedia('(prefers-reduced-motion: reduce)').matches")
    # PDF verifies the browser print layout; the HTML remains the primary deliverable.
    page.pdf(path=str(out/'print-check.pdf'),format='A4',print_background=True,margin={'top':'12mm','bottom':'12mm','left':'10mm','right':'10mm'})
    browser.close()
assert not errors,errors
result={'status':'pass','evidence_checks':'passed','browser_checks':checks,'page_errors':errors}
(HERE/'qa-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=True))
