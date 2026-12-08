"""Browser regression: edits visibly change real assets without an Apply click."""
import json
import math
from pathlib import Path

from playwright.sync_api import sync_playwright

from trellis_studio.config import APP

URL = 'http://127.0.0.1:7860'
OUTPUT = APP / 'reports/edit-verification'


def main():
    OUTPUT.mkdir(exist_ok=True)
    errors, requests, results = [], [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path='/home/yixin/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome',
            args=['--no-sandbox', '--disable-dev-shm-usage', '--enable-unsafe-swiftshader'])
        page = browser.new_page(viewport={'width': 1440, 'height': 1100}, accept_downloads=True)
        page.on('pageerror', lambda exc: errors.append(str(exc)))
        page.on('request', lambda r: requests.append(r.post_data_json) if r.url.endswith('/view') else None)

        def settled():
            # Debounced edits schedule both a fast preview and a final frame;
            # an older in-flight render can briefly report "updated" first.
            page.wait_for_timeout(600)
            page.wait_for_function("""() => {
              const s=document.querySelector('#edit-status').textContent;
              return (s.startsWith('已更新') || s.startsWith('预览未更新')) && document.querySelector('#render-busy').hidden;
            }""", timeout=120000)
            status = page.locator('#edit-status').inner_text()
            assert status.startswith('已更新'), status
            page.evaluate("async()=>{await document.querySelector('#render-image').decode();if(!document.querySelector('#original-image').hidden)await document.querySelector('#original-image').decode();}")

        def difference():
            return page.evaluate("""() => {
              function pixels(id){const image=document.getElementById(id),c=document.createElement('canvas');c.width=image.naturalWidth;c.height=image.naturalHeight;const ctx=c.getContext('2d');ctx.drawImage(image,0,0);return ctx.getImageData(0,0,c.width,c.height).data;}
              const a=pixels('original-image'),b=pixels('render-image');let sum=0,changed=0;
              for(let i=0;i<a.length;i+=4){let delta=0;for(let k=0;k<3;k++){let d=Math.abs(a[i+k]-b[i+k]);sum+=d;delta=Math.max(delta,d);}if(delta>8)changed++;}
              return {mean_difference:sum/(a.length/4*3),changed_fraction:changed/(a.length/4)};
            }""")

        def set_value(key, value):
            bounds = {'opacity': (.0001, 1), 'density': (.001, 3), 'keep': (.001, 1)}
            raw = value
            if key in bounds:
                lo, hi = bounds[key]
                raw = round(100*math.log(value/lo)/math.log(hi/lo))
            elif key == 'tint_strength':
                raw = round(100*value)
            page.locator('#'+key).fill(str(raw))

        page.goto(URL, wait_until='networkidle')
        settled()
        task_id = page.locator('.history-item.selected').get_attribute('data-id')
        page.locator('#compare-toggle').click()
        settled()
        assert page.locator('#original-image').is_visible()
        for kind in ['gaussian', 'mesh', 'radiance_field']:
            page.locator(f'.rep[data-kind={kind}]').click()
            settled()
            checks = [('scale', .5), ('rotation', 90), ('crop_max', .1 if kind == 'radiance_field' else 0)]
            checks += {'gaussian': [('opacity', .03)], 'mesh': [('keep', .005)], 'radiance_field': [('density', .005)]}[kind]
            for key, value in checks:
                page.locator('#reset-edits').click()
                settled()
                first_request = len(requests)
                set_value(key, value)
                settled()  # Deliberately never click Apply.
                delta = difference()
                assert delta['mean_difference'] > .3, (kind, key, delta)
                assert delta['changed_fraction'] > .005, (kind, key, delta)
                assert any(r['kind']==kind and abs(r['edits'][key]-value)<.001
                           for r in requests[first_request:]), (kind,key,requests[first_request:])
                results.append(dict(kind=kind, control=key, value=value, **delta))
                print(kind, key, delta, flush=True)
            page.locator('#viewport').screenshot(path=str(OUTPUT / f'web-{kind}-comparison.png'))
            page.screenshot(path=str(OUTPUT / f'web-{kind}-editing.png'), full_page=True)
            with page.expect_download(timeout=120000) as download:
                page.locator('#export').click()
            item = download.value
            target = OUTPUT / ('edited-'+kind+Path(item.suggested_filename).suffix)
            item.save_as(target)
            assert target.stat().st_size > 100
            if kind == 'mesh':
                assert page.locator('#mesh-mode').input_value() == 'overlay'
                preserved = page.locator('#asset-stats').inner_text()
                import re
                match = re.search(r'保留\s+([\d.]+)%', preserved)
                assert match and .1 <= float(match.group(1)) <= .6, preserved
                page.locator('#open-mesh').click()
                page.wait_for_selector('#mesh-live canvas', timeout=120000)
                page.wait_for_timeout(500)
                page.locator('#mesh-wireframe').click()
                page.screenshot(path=str(OUTPUT / 'web-mesh-glb.png'), full_page=True)
                page.locator('#mesh-close').click()

        # Check the normalized color strength, region editing, and history in
        # the actual UI for every representation. The slider is displayed as a
        # percentage but the API stores a 0..1 coefficient.
        for kind in ['gaussian', 'mesh', 'radiance_field']:
            page.locator(f'.rep[data-kind={kind}]').click()
            settled()
            page.locator('#reset-edits').click()
            settled()
            page.locator('#region_enabled').check()
            page.locator('#region_action').select_option('tint')
            set_value('region_width', .9)
            set_value('region_depth', .9)
            set_value('region_height', .9)
            page.locator('#tint').fill('#2b87df')
            set_value('tint_strength', .85)
            settled()
            assert '85%' in page.locator('#tint_strength-value').inner_text()
            assert int(page.locator('#selection-count').inner_text().split('包含 ')[1].split(' 个')[0].replace(',', '')) > 0
            if kind == 'mesh':
                assert page.locator('#mesh-mode').input_value() == 'color'
            tint_request = next(r for r in reversed(requests) if r['kind'] == kind
                                and r['edits']['tint_strength'] > 0)
            assert abs(tint_request['edits']['tint_strength'] - .85) < .001, tint_request
            assert tint_request['edits']['region_action'] == 'tint'
            tint_delta = difference()
            assert tint_delta['mean_difference'] > .3, (kind, tint_delta)
            results.append(dict(kind=kind, control='region_tint', value=.85, **tint_delta))
            page.screenshot(path=str(OUTPUT / f'web-{kind}-region-tint.png'), full_page=True)

            # A centered box removes only part of each asset and leaves a
            # measurable preview change.
            page.locator('#reset-edits').click()
            settled()
            page.locator('#region_enabled').check()
            page.locator('#region_action').select_option('remove')
            region_size = .9 if kind == 'radiance_field' else .4
            set_value('region_width', region_size)
            set_value('region_depth', region_size)
            set_value('region_height', region_size)
            settled()
            remove_delta = difference()
            assert int(page.locator('#selection-count').inner_text().split('包含 ')[1].split(' 个')[0].replace(',', '')) > 0
            assert remove_delta['mean_difference'] > .3, (kind, remove_delta)
            results.append(dict(kind=kind, control='region_remove', value=True, **remove_delta))

            # One transform must be reversible and redoable without reloading
            # the source asset.
            page.locator('#reset-edits').click()
            settled()
            set_value('translate_x', .3)
            set_value('rotation_x', 25)
            set_value('rotation_y', -20)
            settled()
            transformed = difference()
            assert transformed['mean_difference'] > .3, (kind, transformed)
            page.locator('#undo-edit').click()
            settled()
            undone = difference()
            assert undone['mean_difference'] == 0, (kind, undone)
            page.locator('#redo-edit').click()
            settled()
            redone = difference()
            assert redone['mean_difference'] > .3, (kind, redone)
            transform_request = next(r for r in reversed(requests) if r['kind'] == kind
                                     and r['edits']['translate_x'] > 0)
            assert abs(transform_request['edits']['translate_x'] - .3) < .011
            assert abs(transform_request['edits']['rotation_x'] - 25) < 1
            assert abs(transform_request['edits']['rotation_y'] + 20) < 1
            results.append(dict(kind=kind, control='xyz_transform_undo_redo', value=True, **redone))

            if kind == 'mesh':
                page.locator('#reset-edits').click()
                settled()
                set_value('smooth', 4)
                settled()
                smooth_delta = difference()
                assert smooth_delta['mean_difference'] > .03, smooth_delta
                assert any(r['kind'] == 'mesh' and r['edits']['smooth'] == 4 for r in requests)
                results.append(dict(kind=kind, control='taubin_smooth', value=4, **smooth_delta))

        # Exercise a burst of edits and switch away while a render is queued.
        page.locator('.rep[data-kind=mesh]').click()
        settled()
        set_value('keep', .01)
        set_value('keep', .002)
        page.wait_for_timeout(300)  # Let the debounced preview enter the queue before switching.
        page.locator('.rep[data-kind=gaussian]').click()
        settled()
        page.locator('.rep[data-kind=mesh]').click()
        settled()
        latest_mesh_edit = next(r for r in reversed(requests) if r['kind']=='mesh' and r['edits']['keep']<1)
        assert abs(latest_mesh_edit['edits']['keep']-.002) < .0001
        page.locator('#reset-edits').click()
        settled()
        assert difference()['mean_difference'] == 0

        # Presets are a discoverable way to make a large, visible edit.
        for kind in ['gaussian', 'mesh', 'radiance_field']:
            page.locator(f'.rep[data-kind={kind}]').click()
            settled()
            page.locator('#reset-edits').click()
            settled()
            page.locator('#preset-kind').click()
            settled()
            assert difference()['mean_difference'] > .3
        page.set_viewport_size({'width': 390, 'height': 844})
        page.wait_for_timeout(300)
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.screenshot(path=str(OUTPUT/'web-edit-mobile.png'), full_page=True)
        assert not errors, errors
        (OUTPUT/'browser-results.json').write_text(json.dumps(dict(task_id=task_id, edits=results,
            automatic_preview=True, comparison=True, mesh_webgl=True, edited_exports=True,
            rapid_changes_and_switching=True, reset_exact=True, local_tint=True,
            region_remove=True, xyz_transform_undo_redo=True, mesh_smoothing=True,
            mobile_no_overflow=True,
            javascript_errors=errors), ensure_ascii=False, indent=2)+'\n')
        browser.close()
        print('Editing browser checks passed', flush=True)


if __name__ == '__main__':
    main()
