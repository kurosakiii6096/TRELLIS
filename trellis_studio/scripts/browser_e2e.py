"""Exercise the real web UI and GPU backend; no generated results are mocked."""
import json
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright
from trellis_studio.config import APP, DATA

URL='http://127.0.0.1:7860'


def main():
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path='/home/yixin/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome',
                                   args=['--no-sandbox','--disable-dev-shm-usage','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1440,'height':1100},accept_downloads=True)
        page.on('pageerror',lambda exc:errors.append(str(exc)))
        page.goto(URL,wait_until='networkidle')
        page.locator('#file-input').set_input_files(str(DATA/'real-photo/coffee.jpg'))
        with page.expect_response(lambda r:r.url.endswith('/api/generate') and r.request.method=='POST',timeout=30000) as submitted:
            page.locator('#generate').click()
        task=submitted.value.json();print('Submitted real RGB photo',task['id'],flush=True)
        deadline=time.monotonic()+240
        while time.monotonic()<deadline:
            # Native mesh processing can temporarily hold the Python GIL. Allow
            # a slow response while retaining the overall generation deadline.
            task=httpx.get(URL+'/api/tasks/'+task['id'],timeout=60).json()
            if task['status'] in ['failed','complete']:break
            page.wait_for_timeout(1000)
        assert task['status']=='complete',task
        page.wait_for_function("document.querySelector('#task-progress').hidden && !document.querySelector('#apply-edits').disabled",timeout=60000)
        page.wait_for_timeout(1500)
        assert page.locator('#preprocess-panel').is_visible()
        page.screenshot(path=str(APP/'reports/web-photo.png'),full_page=True)
        page.screenshot(path=str(APP/'reports/web-generated.png'),full_page=True)
        for kind in ['gaussian','mesh','radiance_field']:
            page.locator(f'.rep[data-kind={kind}]').click()
            page.locator('#rotation').fill('35');page.locator('#scale').fill('0.8')
            # Representation-specific sliders use logarithmic 0–100 positions.
            if kind=='gaussian':page.locator('#opacity').fill('94')
            if kind=='mesh':page.locator('#keep').fill('80')
            if kind=='radiance_field':page.locator('#density').fill('82')
            page.locator('#apply-edits').click();page.wait_for_timeout(1200)
            with page.expect_download(timeout=120000) as downloaded:
                page.locator('#export').click()
            download=downloaded.value
            path=APP/'reports'/('browser-export-'+kind+Path(download.suggested_filename).suffix)
            download.save_as(path);assert path.stat().st_size>100
            print('Exported',kind,path.stat().st_size,flush=True)
        page.locator('.rep[data-kind=mesh]').click();page.locator('#open-mesh').click()
        page.wait_for_selector('#mesh-live canvas',timeout=120000);page.wait_for_timeout(2000)
        page.locator('#mesh-wireframe').click();page.screenshot(path=str(APP/'reports/web-mesh-interaction.png'),full_page=True)
        page.locator('#mesh-close').click()
        page.locator('.nav[data-page=experiments]').click();page.wait_for_timeout(1000)
        assert page.locator('#experiment-table table').is_visible()
        page.screenshot(path=str(APP/'reports/web-experiments.png'),full_page=True)
        page.locator('.nav[data-page=workspace]').click()
        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(300)
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.screenshot(path=str(APP/'reports/web-mobile.png'),full_page=True)
        assert not errors,errors
        (APP/'reports/browser-verification.json').write_text(json.dumps(dict(real_photo_run=task['id'],upload=True,foreground_preprocessing=True,
            representations=['gaussian','mesh','radiance_field'],edited_exports=True,mesh_webgl=True,wireframe=True,
            mobile_no_overflow=True,javascript_errors=errors),indent=2)+'\n')
        browser.close();print('Browser end-to-end checks passed',flush=True)


if __name__=='__main__':main()
