import io
from PIL import Image
from fastapi.testclient import TestClient
from trellis_studio.server import app
import trellis_studio.server as server

client=TestClient(app)


def test_input_validation():
    assert client.get('/api/health').status_code==200
    assert client.post('/api/generate',files={'image':('bad.png',b'not an image','image/png')}).status_code==400
    assert client.post('/api/generate',files={'image':('bad.png',b'x','image/png')},data={'options':'{"steps":0}'}).status_code==422
    assert client.post('/api/tasks/invalid/view',json={'kind':'arbitrary'}).status_code==422
    assert client.get('/api/tasks/missing-task').status_code==404


def test_web_and_examples_are_local():
    page=client.get('/')
    assert page.status_code==200 and 'TRELLIS Studio' in page.text
    examples=client.get('/api/examples').json()
    assert len(examples)==20
    assert all(x['synthetic'] for x in examples)
    assert client.get(examples[0]['url']).status_code==200
    assert '多角度照片' in page.text
    assert 'pbr-max-faces' in page.text
    assert 'mesh-brush-apply' in page.text


def test_multi_view_validates_roles_and_accepts_two_views(monkeypatch):
    image=Image.new('RGB',(8,8),(150,90,40))
    stream=io.BytesIO();image.save(stream,format='PNG');content=stream.getvalue()
    monkeypatch.setattr(server,'create_task',lambda image,options,name,source='upload',views=None:
                        {'name':name,'views':[role for role,_,_ in views]})
    files=[('images',('front.png',content,'image/png')),('images',('side.png',content,'image/png'))]
    accepted=client.post('/api/generate-multi',files=files,data={'options':'{}','view_roles':'["正面","左侧"]'})
    assert accepted.status_code==200 and accepted.json()['views']==['正面','左侧']
    duplicate=client.post('/api/generate-multi',files=files,data={'options':'{}','view_roles':'["正面","正面"]'})
    assert duplicate.status_code==422
    one=client.post('/api/generate-multi',files=files[:1],data={'options':'{}','view_roles':'["正面"]'})
    assert one.status_code==422
