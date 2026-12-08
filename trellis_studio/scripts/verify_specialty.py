"""Exercise the three representation-specific editing workbenches in Chromium."""
import json
import re
import zipfile
import io
from pathlib import Path

import httpx
import numpy as np
import trimesh
from playwright.sync_api import sync_playwright
from plyfile import PlyData
from PIL import Image

from trellis_studio.config import APP, RUNS

URL = 'http://127.0.0.1:7860'
RUN_ID = 'f117ff4da52b4e08'
OUTPUT = APP/'reports/specialty-verification'


def main():
    OUTPUT.mkdir(exist_ok=True)
    errors, edits = [], []
    client = httpx.Client(base_url=URL, timeout=120)

    def view(kind, **kwargs):
        payload=dict(kind=kind,resolution=384,edits={})
        payload.update(kwargs)
        response=client.post(f'/api/tasks/{RUN_ID}/view',json=payload)
        response.raise_for_status()
        return np.asarray(Image.open(io.BytesIO(response.content))),json.loads(response.headers['X-Asset-Stats'])

    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,
            executable_path='/home/yixin/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome',
            args=['--no-sandbox','--disable-dev-shm-usage','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1440,'height':1100},accept_downloads=True)
        page.on('pageerror',lambda exc:errors.append(str(exc)))

        def settled():
            page.wait_for_function("document.querySelector('#edit-status').textContent.startsWith('已更新') && document.querySelector('#render-busy').hidden",timeout=120000)

        def task(name):
            page.locator(f'[data-special-task={name}]').click()
            settled()

        page.goto(URL,wait_until='networkidle')
        page.locator(f'.history-item[data-id={RUN_ID}]').click()
        settled()
        page.locator('#compare-toggle').click();settled()

        # Gaussian: scale/opacity, point pruning, and local spherical-harmonic tint.
        page.locator('.representation-choice[data-choose-kind=gaussian]').click()
        assert page.locator('#gs_size').is_visible() and page.locator('#gs_prune').is_visible()
        task('gaussian-soft')
        assert '1.65×' in page.locator('#specialty-result').inner_text()
        edits.append(dict(kind='gaussian',action='scale_and_opacity',result=page.locator('#specialty-result').inner_text()))
        page.locator('#undo-edit').click();settled()
        assert page.locator('#gs_size-value').inner_text()=='1.00×'
        page.locator('#redo-edit').click();settled()
        assert page.locator('#gs_size-value').inner_text()=='1.65×'
        page.locator('.representation-choice[data-choose-kind=mesh]').click();settled()
        page.locator('.representation-choice[data-choose-kind=gaussian]').click();settled()
        assert page.locator('#gs_size-value').inner_text()=='1.65×'
        edits.append(dict(kind='gaussian',action='undo_redo_and_independent_state',passed=True))
        task('gaussian-prune')
        pruning=page.locator('#specialty-result').inner_text()
        match=re.search(r'点基元：([\d,]+) / ([\d,]+) · 本次清理 ([\d,]+)',pruning)
        assert match and int(match.group(3).replace(',',''))>1000,pruning
        with page.expect_download(timeout=120000) as download:
            page.locator('#export').click()
        path=OUTPUT/'gaussian-pruned.ply';download.value.save_as(path)
        ply=PlyData.read(path,mmap=False)['vertex'].data
        assert len(ply)==int(match.group(1).replace(',',''))
        edits.append(dict(kind='gaussian',action='remove_low_contribution_points',removed=int(match.group(3).replace(',','')),ply_points=len(ply)))
        page.locator('#reset-edits').click();settled()
        task('gaussian-tint')
        assert int(re.search(r'盒形范围包含 ([\d,]+)',page.locator('#selection-count').inner_text()).group(1).replace(',',''))>1000
        with page.expect_download(timeout=120000) as download:
            page.locator('#export').click()
        path=OUTPUT/'gaussian-local-color.ply';download.value.save_as(path)
        tinted=PlyData.read(path,mmap=False)['vertex'].data
        source=PlyData.read(RUNS/RUN_ID/'gaussian.ply',mmap=False)['vertex'].data
        changed=np.any(np.abs(np.stack([tinted[f'f_dc_{i}'] for i in range(3)],axis=1)-
                              np.stack([source[f'f_dc_{i}'] for i in range(3)],axis=1))>1e-4,axis=1)
        assert changed.any()
        edits.append(dict(kind='gaussian',action='local_color',changed_points=int(changed.sum())))
        page.screenshot(path=str(OUTPUT/'gaussian-workbench.png'),full_page=True)

        # Mesh: selected vertices move along the surface normal; export keeps it.
        page.locator('.representation-choice[data-choose-kind=mesh]').click();settled()
        assert page.locator('#mesh_displace').is_visible() and page.locator('#keep').is_visible()
        page.locator('#reset-edits').click();settled()
        with page.expect_download(timeout=120000) as download:
            page.locator('#export').click()
        baseline_path=OUTPUT/'mesh-original.glb';download.value.save_as(baseline_path)
        mesh_baseline=trimesh.load(baseline_path,force='mesh',process=False)
        base,_=view('mesh',mesh_mode='normal')
        task('mesh-bulge')
        bulged,_=view('mesh',mesh_mode='normal',edits={
            'region_enabled':True,'region_x':0,'region_y':0,'region_z':0,
            'region_width':.5,'region_depth':.5,'region_height':.5,
            'region_feather':.25,'mesh_displace':.075})
        difference=float(np.abs(base.astype(float)-bulged.astype(float)).mean())
        assert difference>.1,difference
        with page.expect_download(timeout=120000) as download:
            page.locator('#export').click()
        path=OUTPUT/'mesh-surface-edit.glb';download.value.save_as(path)
        exported=trimesh.load(path,force='mesh',process=False)
        assert len(exported.vertices)==len(mesh_baseline.vertices)
        assert not np.allclose(exported.vertices,mesh_baseline.vertices,atol=.005)
        edits.append(dict(kind='mesh',action='surface_displacement',preview_pixel_difference=difference,glb_vertices=len(exported.vertices)))
        page.locator('#open-mesh').click();page.wait_for_selector('#mesh-live canvas',timeout=120000)
        page.locator('#mesh-wireframe').click();page.screenshot(path=str(OUTPUT/'mesh-workbench.png'),full_page=True);page.locator('#mesh-close').click()

        # Radiance Field: spatial slab, optical accumulation views and local density.
        page.locator('.representation-choice[data-choose-kind=radiance_field]').click();settled()
        assert page.locator('#rf_section_enabled').is_visible() and page.locator('#rf-mode').is_visible()
        task('rf-section')
        section=page.locator('#specialty-result').inner_text()
        m=re.search(r'薄层保留 ([\d,]+)',section);assert m and int(m.group(1).replace(',',''))>0,section
        color,_=view('radiance_field',rf_mode='color')
        alpha,_=view('radiance_field',rf_mode='alpha')
        depth,_=view('radiance_field',rf_mode='depth')
        alpha_diff=float(np.abs(color.astype(float)-alpha.astype(float)).mean())
        depth_diff=float(np.abs(alpha.astype(float)-depth.astype(float)).mean())
        assert alpha_diff>1 and depth_diff>1,(alpha_diff,depth_diff)
        task('rf-density')
        with page.expect_download(timeout=120000) as download:
            page.locator('#export').click()
        path=OUTPUT/'radiance-field-edited.zip';download.value.save_as(path)
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
            scene=json.loads(archive.read('scene.json'))
            assert scene['edits']['rf_section_enabled'] and scene['edits']['density']<1
            assert archive.getinfo('radiance_field.npz').file_size>1000
        edits.append(dict(kind='radiance_field',action='space_slab_density_and_volume_views',
                          section_leaves=int(m.group(1).replace(',','')),color_alpha_difference=alpha_diff,alpha_depth_difference=depth_diff))
        page.screenshot(path=str(OUTPUT/'radiance-field-workbench.png'),full_page=True)

        # Workbench state follows the selected type; local selection is not a screen-space brush.
        page.locator('.representation-choice[data-choose-kind=gaussian]').click();settled()
        assert page.locator('#gs_prune').is_visible() and not page.locator('#rf-mode').is_visible()
        page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(300)
        assert not page.evaluate('document.documentElement.scrollWidth>innerWidth')
        page.screenshot(path=str(OUTPUT/'specialty-mobile.png'),full_page=True)
        assert not errors,errors
        browser.close()

    results=dict(task_id=RUN_ID,workbenches=['gaussian','mesh','radiance_field'],edits=edits,
                 browser_errors=errors,mobile_no_horizontal_overflow=True)
    (OUTPUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(results,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
