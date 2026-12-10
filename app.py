from pathlib import Path, PurePosixPath
import io, tempfile, threading, zipfile, stat, re, unicodedata
import numpy as np
import torch
from collections import OrderedDict
from uuid import uuid4
from datetime import datetime, timezone
from fractions import Fraction
from fastapi.responses import Response
from report import make_report
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from model import CardioLensCNN1D

ROOT=Path(__file__).resolve().parent
CHECKPOINT=ROOT/'models/cardiolens_cnn1d_ptbxl_v101.pt'
CLASSES=['NORM','MI','STTC','CD','HYP']
LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
ECG_EXTENSIONS={'.npy','.csv','.hea','.dat'}
IMAGE_EXTENSIONS={'.jpg','.jpeg','.png','.webp'}
MAX_SINGLE_FILE_BYTES=2_000_000
MAX_ZIP_UPLOAD_BYTES=15_000_000
MAX_ZIP_UNCOMPRESSED_BYTES=12_000_000
MAX_ZIP_ENTRIES=32
MAX_PATIENT_IMAGE_BYTES=3_000_000
MAX_PATIENT_DETAILS_BYTES=20_000
app=FastAPI(title='CardioLens AI')
lock=threading.Lock()
results=OrderedDict()
patient_images=OrderedDict()
result_lock=threading.Lock()
DATA=ROOT/'data'

def remember(d,source,patient_image=None,patient=None):
    d.update(id=uuid4().hex, source=source, date=datetime.now(timezone.utc).isoformat())
    if patient:
        d['patient']=patient
    if patient_image is not None:
        d['patient_image_url']=f"/api/patient-image/{d['id']}"
    with result_lock:
        results[d['id']]=d
        if patient_image is not None:
            patient_images[d['id']]=patient_image
        while len(results)>24:
            expired_id,_=results.popitem(last=False)
            patient_images.pop(expired_id,None)
    return d


def image_media_type(content):
    if content.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if content.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    if len(content)>=12 and content[:4]==b'RIFF' and content[8:12]==b'WEBP':
        return 'image/webp'
    raise ValueError('La photo patient doit être une image JPG, PNG ou WEBP valide.')


def parse_ecg_files(data):
    if set(data)=={'.npy'}:
        return np.load(io.BytesIO(data['.npy']),allow_pickle=False)
    if set(data)=={'.csv'}:
        import csv
        rows=list(csv.reader(io.StringIO(data['.csv'].decode('utf-8-sig'))))
        if not rows:
            raise ValueError('Le CSV est vide.')
        names=[v.strip().upper() for v in rows[0]]
        if len(names)!=12 or set(names)!=set(s.upper() for s in LEADS):
            raise ValueError('Le CSV doit contenir les 12 noms de dérivations.')
        return np.asarray(rows[1:],dtype=np.float32)[:,[names.index(s.upper()) for s in LEADS]].T
    if set(data)=={'.hea','.dat'}:
        import wfdb
        with tempfile.TemporaryDirectory() as d:
            lines=data['.hea'].decode('ascii').splitlines()
            if not lines:
                raise ValueError('En-tête WFDB vide.')
            h=lines[0].split()
            if len(h)<4 or h[1]!='12' or '/' in h[0] or '\\' in h[0]:
                raise ValueError('En-tête WFDB non pris en charge.')
            if len(lines)<13:
                raise ValueError('En-tête incomplet.')
            h[0]='record'; out=[' '.join(h)]
            for line in lines[1:13]:
                parts=line.split()
                if len(parts)<2:
                    raise ValueError('Ligne de dérivation WFDB invalide.')
                parts[0]='record.dat'; out.append(' '.join(parts))
            p=Path(d)/'record'
            p.with_suffix('.hea').write_text('\n'.join(out)+'\n')
            p.with_suffix('.dat').write_bytes(data['.dat'])
            try:
                sig,info=wfdb.rdsamp(str(p))
            except Exception as e:
                raise ValueError('Impossible de décoder la paire WFDB. Vérifiez que le fichier .hea correspond bien au fichier .dat.') from e

            names=[v.strip().upper() for v in info.get('sig_name',[])]
            expected={v.upper() for v in LEADS}
            if sig.ndim!=2 or sig.shape[1]!=12:
                raise ValueError(f'WFDB : 12 dérivations requises ; {sig.shape[1] if sig.ndim==2 else 0} détectée(s).')
            if set(names)!=expected or len(names)!=12:
                missing=sorted(expected-set(names))
                extra=sorted(set(names)-expected)
                detail=[]
                if missing: detail.append('manquantes : '+', '.join(missing))
                if extra: detail.append('inconnues : '+', '.join(extra))
                raise ValueError('WFDB : dérivations incompatibles ('+' ; '.join(detail)+').')
            units=info.get('units',[])
            if len(units)!=12 or any(str(v).strip().lower()!='mv' for v in units):
                raise ValueError('WFDB : les 12 dérivations doivent être exprimées en mV.')
            fs=float(info.get('fs',0))
            if not np.isfinite(fs) or fs<=0:
                raise ValueError('WFDB : fréquence d’échantillonnage absente ou invalide.')
            duration=sig.shape[0]/fs
            if not np.isclose(duration,10.0,rtol=0,atol=max(1e-6,0.5/fs)):
                raise ValueError(f'WFDB : durée détectée {duration:.3f} s ; 10 secondes sont requises.')
            if not np.isfinite(sig).all():
                raise ValueError('WFDB : le signal contient des valeurs non finies.')

            # The model was trained at 100 Hz. Convert valid 10-second WFDB
            # recordings to that rate with polyphase anti-alias filtering.
            if not np.isclose(fs,100.0,rtol=0,atol=1e-9):
                from scipy.signal import resample_poly
                source_rate=Fraction(str(fs)).limit_denominator(10000)
                if not np.isclose(float(source_rate),fs,rtol=0,atol=1e-8):
                    raise ValueError(f'WFDB : fréquence source {fs:g} Hz non prise en charge pour le rééchantillonnage.')
                ratio=Fraction(100,1)/source_rate
                sig=resample_poly(sig,ratio.numerator,ratio.denominator,axis=0)
            if sig.shape!=(1000,12):
                raise ValueError(f'WFDB : après conversion à 100 Hz, forme obtenue {sig.shape[0]} × {sig.shape[1]} ; 1 000 × 12 attendue.')
            return sig[:,[names.index(s.upper()) for s in LEADS]].T.astype(np.float32,copy=False)
    raise ValueError('Importez un NPY, un CSV, une paire HEA + DAT, ou un ZIP contenant un seul ECG.')


def _normalise_patient_label(value):
    value=unicodedata.normalize('NFKD',value).encode('ascii','ignore').decode('ascii').lower()
    return re.sub(r'[^a-z0-9]+',' ',value).strip()


def parse_patient_details(content):
    if len(content)>MAX_PATIENT_DETAILS_BYTES:
        raise ValueError('Le fichier patient.txt dépasse la limite de 20 Ko.')
    try:
        raw=content.decode('utf-8-sig')
    except UnicodeDecodeError as e:
        raise ValueError('Le fichier patient.txt doit être encodé en UTF-8.') from e
    fields=[]
    patient={'name':'','age':'','sex':'','patient_id':'','exam_date':'','details':''}
    aliases={
        'name':{'nom','name','full name','nom complet','patient','patient name','nom du patient'},
        'age':{'age','patient age'},
        'sex':{'sexe','sex','gender','genre'},
        'patient_id':{'id','patient id','id patient','identifiant','identifiant patient','code patient'},
        'exam_date':{'date','date examen','date de examen','date de l examen','exam date','date ecg'},
        'details':{'details','detail','notes','note','observations','motif','antecedents','historique'},
    }
    for line in raw.splitlines():
        line=line.strip()
        if not line or line.startswith('#'):
            continue
        if ':' in line:
            label,value=line.split(':',1)
        elif '=' in line:
            label,value=line.split('=',1)
        else:
            label,value='Note',line
        label=label.strip()[:60]
        value=value.strip()[:500]
        if not value:
            continue
        fields.append({'label':label or 'Détail','value':value})
        key=_normalise_patient_label(label)
        for canonical,names in aliases.items():
            if key in names:
                patient[canonical]=value
                break
    if fields:
        patient['fields']=fields[:12]
        return patient
    return None


def read_patient_zip(content):
    try:
        archive=zipfile.ZipFile(io.BytesIO(content))
    except zipfile.BadZipFile as e:
        raise ValueError('Le fichier ZIP est invalide ou endommagé.') from e
    with archive:
        infos=archive.infolist()
        if not infos or len(infos)>MAX_ZIP_ENTRIES:
            raise ValueError(f'Le ZIP doit contenir entre 1 et {MAX_ZIP_ENTRIES} entrées.')
        total_size=0
        ecg_files={}
        image_candidates=[]
        details_candidates=[]
        for info in infos:
            raw_name=info.filename.replace('\\','/')
            path=PurePosixPath(raw_name)
            if path.is_absolute() or '..' in path.parts or (path.parts and ':' in path.parts[0]):
                raise ValueError('Le ZIP contient un chemin de fichier non autorisé.')
            if info.flag_bits & 0x1:
                raise ValueError('Les ZIP chiffrés ne sont pas pris en charge.')
            mode=(info.external_attr >> 16) & 0o170000
            if mode==stat.S_IFLNK:
                raise ValueError('Les liens symboliques ne sont pas autorisés dans le ZIP.')
            if info.is_dir() or '__MACOSX' in path.parts or path.name=='.DS_Store':
                continue
            total_size+=info.file_size
            if info.file_size<0 or total_size>MAX_ZIP_UNCOMPRESSED_BYTES:
                raise ValueError('Le contenu décompressé du ZIP dépasse la limite autorisée (12 Mo).')
            ext=Path(path.name).suffix.lower()
            if ext in ECG_EXTENSIONS:
                if info.file_size>MAX_SINGLE_FILE_BYTES:
                    raise ValueError(f'Le fichier ECG {path.name} dépasse 2 Mo.')
                if ext in ecg_files:
                    raise ValueError(f'Le ZIP contient plusieurs fichiers {ext} : gardez un seul ECG.')
                ecg_files[ext]=archive.read(info)
            elif ext in IMAGE_EXTENSIONS:
                if info.file_size>MAX_PATIENT_IMAGE_BYTES:
                    raise ValueError('La photo patient dépasse la limite de 3 Mo.')
                image_candidates.append((info,Path(path.name).stem.lower()))
            elif ext=='.txt':
                if info.file_size>MAX_PATIENT_DETAILS_BYTES:
                    raise ValueError('Le fichier patient.txt dépasse la limite de 20 Ko.')
                details_candidates.append(info)
        valid_ecg_sets=({'.npy'},{'.csv'},{'.hea','.dat'})
        if set(ecg_files) not in valid_ecg_sets:
            if not ecg_files:
                raise ValueError('Aucun ECG trouvé. Ajoutez un fichier NPY/CSV ou une paire HEA + DAT.')
            raise ValueError('Le dossier ZIP doit contenir un seul ECG : NPY, CSV, ou une paire HEA + DAT.')
        patient_image=None
        if image_candidates:
            preferred=[item for item in image_candidates if item[1] in {'patient','patient_photo','photo_patient','portrait','subject'}]
            if len(preferred)==1:
                selected=preferred[0][0]
            elif len(image_candidates)==1:
                selected=image_candidates[0][0]
            else:
                raise ValueError('Plusieurs images trouvées. Gardez une seule photo ou nommez-la patient.jpg / patient.png / patient.webp.')
            image_bytes=archive.read(selected)
            if len(image_bytes)>MAX_PATIENT_IMAGE_BYTES:
                raise ValueError('La photo patient dépasse la limite de 3 Mo.')
            patient_image=(image_bytes,image_media_type(image_bytes))
        if len(details_candidates)>1:
            raise ValueError('Plusieurs fichiers TXT trouvés. Gardez un seul patient.txt.')
        patient=None
        if details_candidates:
            patient=parse_patient_details(archive.read(details_candidates[0]))
        return ecg_files,patient_image,patient

def dataset():
    x=np.load(DATA/'ptbxl_v101_ecg100_complet.npy',mmap_mode='r',allow_pickle=False)
    ids=np.load(DATA/'ptbxl_v101_ids_complet.npy',allow_pickle=False)
    if x.shape!=(len(ids),12,1000) or x.dtype!=np.float32 or ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or len(np.unique(ids))!=len(ids): raise ValueError('Cache ECG ou identifiants incompatibles.')
    return x,ids

def load_model():
    # Local, trusted checkpoint only. PyTorch pickle can execute code.
    c=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    if list(c['classes'])!=CLASSES or c['fs']!=100: raise ValueError('Checkpoint incompatible avec les classes ou la fréquence.')
    m=CardioLensCNN1D(); m.load_state_dict(c['modele']); m.eval()
    mean=np.asarray(c['moyennes'],dtype=np.float32).reshape(12,1)
    std=np.asarray(c['ecart_types'],dtype=np.float32).reshape(12,1)
    thresholds=np.asarray(c['seuils'],dtype=np.float32)
    if thresholds.shape!=(5,) or not np.isfinite(thresholds).all() or np.any((thresholds<0)|(thresholds>1)) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0): raise ValueError('Statistiques ou seuils du checkpoint invalides.')
    return m,mean,std,thresholds

def infer(raw,target=-1):
    if raw.shape!=(12,1000) or not np.isfinite(raw).all(): raise ValueError('Attendu : 12 × 1 000 échantillons finis en mV.')
    with lock:
        m,mean,std,thresholds=load_model()
        x=torch.tensor(np.clip((raw-mean)/np.maximum(std,1e-8),-10,10)[None],dtype=torch.float32,requires_grad=True)
        logits=m(x); scores=logits.sigmoid().detach().numpy()[0]
        j=int(scores.argmax()) if target==-1 else target
        if j not in range(5): raise ValueError('Classe cible invalide.')
        g=torch.autograd.grad(logits[0,j],x)[0]
        a=(g*x).abs().detach().numpy()[0]
        temporal=np.convolve(a.mean(0),np.ones(15)/15,mode='same'); temporal/=max(temporal.max(),1e-8)
        perlead=a.mean(1); perlead/=max(perlead.max(),1e-8)
        heat=np.stack([np.convolve(row,np.ones(15)/15,mode='same') for row in a]); heat/=max(heat.max(),1e-8)
    return dict(mode='model',signal=raw.tolist(),scores=scores.tolist(),thresholds=thresholds.tolist(),positive=(scores>=thresholds).tolist(),target=j,saliency=temporal.tolist(),lead_importance=perlead.tolist(),heatmap=heat.tolist())

@app.get('/api/status')
def status():
    try:
        _,ids=dataset(); count=len(ids)
    except Exception: count=0
    model_ok=False; message='Checkpoint absent.'
    if CHECKPOINT.is_file():
        try:
            with lock: load_model()
            model_ok=True; message='Modèle chargé et compatible.'
        except Exception as e: message='Checkpoint incompatible ou illisible : '+str(e)
    return {'checkpoint_present':CHECKPOINT.is_file(),'model_ready':model_ok,'message':message,'dataset_count':count}

@app.get('/api/dataset')
def list_dataset(q:str=''):
    try:
        _,ids=dataset(); found=[int(i) for i in ids if q in str(i)]
        return {'ids':found[:100],'total':len(found)}
    except Exception as e: raise HTTPException(400,'Cache ECG absent ou incompatible.') from e

@app.post('/api/dataset/analyze')
def analyze_dataset(ecg_id:str=Form(...),target:int=Form(-1)):
    try:
        x,ids=dataset()
        idx=int(np.random.default_rng().integers(len(ids))) if ecg_id=='random' else int(np.flatnonzero(ids==int(ecg_id))[0])
        return remember(infer(np.array(x[idx],dtype=np.float32),target),f'PTB-XL / ECG {int(ids[idx])}')
    except Exception as e: raise HTTPException(400,'Analyse du cache impossible : '+str(e)) from e

@app.get('/api/report/{analysis_id}')
def report(analysis_id:str):
    with result_lock: d=results.get(analysis_id)
    if d is None: raise HTTPException(404,'Analyse expirée. Relancez le calcul.')
    return Response(make_report(d),media_type='application/pdf',headers={'Content-Disposition':'attachment; filename="CardioLens_rapport.pdf"'})

@app.get('/api/patient-image/{analysis_id}')
def patient_image(analysis_id:str):
    with result_lock: image=patient_images.get(analysis_id)
    if image is None: raise HTTPException(404,'Photo patient indisponible ou analyse expirée.')
    content,media_type=image
    return Response(content,media_type=media_type,headers={'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Content-Disposition':'inline'})

@app.get('/api/metrics')
def metrics():
    import csv
    out={}
    for key,name in [('history','historique_entrainement.csv'),('test','metriques_test.csv')]:
        p=DATA/name
        if p.is_file():
            try:
                with p.open(encoding='utf-8-sig',newline='') as f: out[key]=list(csv.DictReader(f))[:200]
            except Exception: pass
    return out

@app.post('/api/analyze')
async def analyze(files:list[UploadFile]=File(...),target:int=Form(-1)):
    if not CHECKPOINT.is_file(): raise HTTPException(503,'Placez le checkpoint entraîné dans models/.')
    try:
        if len(files) not in (1,2):
            raise ValueError('Importez un fichier NPY/CSV, une paire HEA + DAT, ou un ZIP patient.')
        patient_image=None
        if len(files)==1 and Path((files[0].filename or '').replace('\\','/')).suffix.lower()=='.zip':
            archive_bytes=await files[0].read(MAX_ZIP_UPLOAD_BYTES+1)
            if len(archive_bytes)>MAX_ZIP_UPLOAD_BYTES:
                raise ValueError('Le ZIP dépasse la limite de 15 Mo.')
            data,patient_image,patient=read_patient_zip(archive_bytes)
            source='Import ZIP local (ECG + photo patient)' if patient_image else ('Import ZIP local (ECG + dossier patient)' if patient else 'Import ZIP local (ECG)')
        else:
            patient=None
            data={}
            for f in files:
                b=await f.read(MAX_SINGLE_FILE_BYTES+1)
                if len(b)>MAX_SINGLE_FILE_BYTES:
                    raise ValueError('Fichier supérieur à 2 Mo.')
                ext=Path((f.filename or '').replace('\\','/')).suffix.lower()
                if ext=='.zip':
                    raise ValueError('Importez le ZIP seul, sans le mélanger à des fichiers individuels.')
                if ext in data:
                    raise ValueError('Type de fichier en double.')
                data[ext]=b
            source='Import local (anonymisé)'
        raw=parse_ecg_files(data)
        if raw.shape==(1000,12): raw=raw.T
        return remember(infer(np.asarray(raw,dtype=np.float32),target),source,patient_image,patient)
    except Exception as e:
        raise HTTPException(400,str(e)) from e

app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='ui')
