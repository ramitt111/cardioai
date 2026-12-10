import sys
import io, zipfile, struct, zlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from fastapi.testclient import TestClient
import app as api
from model import CardioLensCNN1D

def test_end_to_end(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    ck=tmp_path/'model.pt'
    torch.save({'classes':api.CLASSES,'fs':100,'modele':CardioLensCNN1D().state_dict(),'moyennes':[0.]*12,'ecart_types':[1.]*12,'seuils':[.5]*5},ck)
    monkeypatch.setattr(api,'CHECKPOINT',ck); monkeypatch.setattr(api,'DATA',tmp_path)
    x=np.random.default_rng(8).normal(0,.15,(2,12,1000)).astype('float32')
    np.save(tmp_path/'ptbxl_v101_ecg100_complet.npy',x);np.save(tmp_path/'ptbxl_v101_ids_complet.npy',np.array([9,10]))
    np.save(tmp_path/'individual.npy',x[0]);client=TestClient(api.app)
    assert client.get('/api/status').json()['model_ready']
    assert client.get('/api/dataset?q=9').json()['ids']==[9]
    r=client.post('/api/dataset/analyze',data={'ecg_id':'9','target':'2'});assert r.status_code==200,r.text
    d=r.json();assert d['target']==2 and len(d['scores'])==5 and np.asarray(d['heatmap']).shape==(12,1000)
    assert np.isfinite(d['heatmap']).all()
    pdf=client.get('/api/report/'+d['id']);assert pdf.status_code==200 and pdf.content.startswith(b'%PDF')
    with open(tmp_path/'individual.npy','rb') as f: r=client.post('/api/analyze',files={'files':('individual.npy',f)},data={'target':'2'})
    assert r.status_code==200,r.text
    np.testing.assert_allclose(d['scores'],r.json()['scores'])
    assert client.get('/api/report/not-real').status_code==404
    assert client.post('/api/dataset/analyze',data={'ecg_id':'99'}).status_code==400


def _tiny_png():
    def chunk(kind,payload):
        return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload)&0xffffffff)
    return (b'\x89PNG\r\n\x1a\n'+
            chunk(b'IHDR',struct.pack('>IIBBBBB',1,1,8,6,0,0,0))+
            chunk(b'IDAT',zlib.compress(b'\x00\x00\x00\x00\xff'))+
            chunk(b'IEND',b''))


def test_zip_patient_package_with_photo(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    ck=tmp_path/'model.pt'
    torch.save({'classes':api.CLASSES,'fs':100,'modele':CardioLensCNN1D().state_dict(),'moyennes':[0.]*12,'ecart_types':[1.]*12,'seuils':[.5]*5},ck)
    monkeypatch.setattr(api,'CHECKPOINT',ck)
    x=np.random.default_rng(17).normal(0,.15,(12,1000)).astype('float32')
    npy=io.BytesIO();np.save(npy,x)
    photo=_tiny_png()
    package=io.BytesIO()
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('patient-001/ecg.npy',npy.getvalue())
        z.writestr('patient-001/patient.png',photo)
        z.writestr('patient-001/patient.txt','Nom : Nadia Ben Ali\nÂge : 54 ans\nSexe : Femme\nID : PT-204\nDate : 2026-12-09\nDétails : Suivi de contrôle'.encode('utf-8'))
    client=TestClient(api.app)
    response=client.post('/api/analyze',files={'files':('patient-package.zip',package.getvalue(),'application/zip')},data={'target':'2'})
    assert response.status_code==200,response.text
    result=response.json()
    assert result['source']=='Import ZIP local (ECG + photo patient)'
    assert result['patient']['name']=='Nadia Ben Ali'
    assert result['patient']['age']=='54 ans'
    assert result['patient']['patient_id']=='PT-204'
    assert result['patient']['exam_date']=='2026-12-09'
    assert result['patient_image_url']==f"/api/patient-image/{result['id']}"
    image=client.get(result['patient_image_url'])
    assert image.status_code==200
    assert image.headers['content-type']=='image/png'
    assert image.headers['cache-control']=='no-store'
    assert image.content==photo


def test_zip_rejects_path_traversal(tmp_path,monkeypatch):
    ck=tmp_path/'model.pt'
    torch.save({'classes':api.CLASSES,'fs':100,'modele':CardioLensCNN1D().state_dict(),'moyennes':[0.]*12,'ecart_types':[1.]*12,'seuils':[.5]*5},ck)
    monkeypatch.setattr(api,'CHECKPOINT',ck)
    x=np.zeros((12,1000),dtype='float32')
    npy=io.BytesIO();np.save(npy,x)
    package=io.BytesIO()
    with zipfile.ZipFile(package,'w') as z:
        z.writestr('../ecg.npy',npy.getvalue())
    client=TestClient(api.app)
    response=client.post('/api/analyze',files={'files':('unsafe.zip',package.getvalue(),'application/zip')},data={'target':'0'})
    assert response.status_code==400
    assert 'chemin' in response.json()['detail'].lower()


def test_zip_patient_package_accepts_wfdb_pair_and_nested_metadata():
    package=io.BytesIO()
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('case-22/record.hea','record 12 100 1000\n'+'\n'.join(['record.dat 16 200/mV 16 0 0 0 0 '+lead for lead in api.LEADS])+'\n')
        z.writestr('case-22/record.dat',b'\x00'*128)
        z.writestr('case-22/subject.webp',b'RIFF'+b'\x00'*4+b'WEBP'+b'\x00'*8)
        z.writestr('case-22/patient.txt','Name: Lina Haddad\nAge: 41\nSex: Female\nPatient ID: C-22\nExam date: 2026-12-08')
    ecg,image,patient=api.read_patient_zip(package.getvalue())
    assert set(ecg)=={'.hea','.dat'}
    assert image is not None and image[1]=='image/webp'
    assert patient['name']=='Lina Haddad'
    assert patient['age']=='41'
    assert patient['sex']=='Female'
    assert patient['patient_id']=='C-22'
    assert patient['exam_date']=='2026-12-08'


def test_patient_details_rejects_invalid_encoding():
    import pytest
    with pytest.raises(ValueError,match='UTF-8'):
        api.parse_patient_details(b'\xff\xfe\x80')


def test_wfdb_500hz_recording_is_resampled_to_model_rate(monkeypatch):
    import types
    from scipy.signal import resample_poly

    fs=500
    sample_count=5000
    source_names=list(reversed(api.LEADS))
    t=np.arange(sample_count,dtype=np.float32)/fs
    source=np.column_stack([
        (index+1)*0.1 + 0.02*np.sin(2*np.pi*1.2*t)
        for index,_ in enumerate(source_names)
    ]).astype(np.float32)

    def fake_rdsamp(record_path):
        header=Path(str(record_path)+'.hea').read_text()
        assert header.splitlines()[0].split()[2]=='500'
        return source, {'fs':500.0,'sig_name':source_names,'units':['mV']*12}

    monkeypatch.setitem(sys.modules,'wfdb',types.SimpleNamespace(rdsamp=fake_rdsamp))
    header='record 12 500 5000\n'+'\n'.join(
        f'record.dat 16 1000/mV 16 0 0 0 0 {lead}' for lead in source_names
    )+'\n'
    parsed=api.parse_ecg_files({'.hea':header.encode('ascii'),'.dat':b'\x00'*120000})

    assert parsed.shape==(12,1000)
    assert parsed.dtype==np.float32
    for index,lead in enumerate(api.LEADS):
        expected=resample_poly(source[:,source_names.index(lead)],1,5)
        np.testing.assert_allclose(parsed[index],expected,rtol=1e-5,atol=1e-6)
