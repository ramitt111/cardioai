"""Rapport PDF local, exclusivement à partir d'une analyse calculée côté serveur."""
import io
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit

LEADS=['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
CLASSES=['NORM','MI','STTC','CD','HYP']
NAMES=['ECG normal','Infarctus du myocarde','Anomalies ST/T','Troubles de conduction','Hypertrophie']
CLASS_EXPLANATIONS=[
    'ECG annoté comme normal dans la taxonomie PTB-XL. Cette catégorie décrit le libellé de référence appris par le modèle ; elle ne garantit pas à elle seule l’absence de toute affection.',
    'Enregistrements annotés comme infarctus du myocarde. Les ECG associés peuvent présenter des modifications du QRS, du segment ST et/ou de l’onde T. Ce score ne précise ni l’ancienneté, ni le territoire, ni le caractère aigu.',
    'Modifications du segment ST et/ou de l’onde T, liées à la repolarisation. Elles peuvent apparaître dans différents contextes ; cette classe ne détermine pas leur cause.',
    'Anomalies de la conduction électrique, par exemple certains blocs de branche ou auriculo-ventriculaires. Elles peuvent modifier la durée ou la morphologie du QRS et/ou l’intervalle PR ; cette sortie ne précise pas un sous-type.',
    'Signes électriques associés à une hypertrophie cardiaque, notamment ventriculaire. L’ECG peut montrer des critères de voltage ou de repolarisation ; il ne mesure pas directement l’épaisseur ou la masse du myocarde.',
]
NAVY='#162840'; TEAL='#087f83'; MUTED='#51657b'; LIGHT='#e3edf2'; ORANGE='#e88343'


def make_report(d):
    b=io.BytesIO(); c=canvas.Canvas(b,pagesize=A4); W,H=A4
    c.setTitle('CardioLens AI - Rapport de recherche ECG')

    def txt(x,y,s,size=10,color=NAVY,bold=False):
        c.setFillColor(HexColor(color)); c.setFont('Helvetica-Bold' if bold else 'Helvetica',size); c.drawString(x,y,str(s))

    def rect(x,y,w,h,color):
        c.setFillColor(HexColor(color)); c.rect(x,y,w,h,stroke=0,fill=1)

    def para(x,y,s,width=510,size=10,color=MUTED,bold=False,leading=None):
        font='Helvetica-Bold' if bold else 'Helvetica'
        step=leading or size+5
        for line in simpleSplit(s,font,size,width):
            c.setFillColor(HexColor(color)); c.setFont(font,size); c.drawString(x,y,line); y-=step
        return y

    def base(n,title,sub):
        rect(0,H-9,W,9,TEAL); txt(42,H-48,'CardioLens AI',20,TEAL,True); txt(42,H-68,'LABORATOIRE D’INTELLIGENCE CARDIAQUE',9,MUTED)
        txt(42,H-106,title,23,NAVY,True); txt(42,H-126,sub,10,MUTED)
        rect(42,45,W-84,1,LIGHT); txt(42,29,('EXEMPLE FICTIF - ' if d.get('demo') else '')+'CardioLens AI · sorties du modèle calculées pour le signal importé.',8,MUTED); txt(W-65,29,f'{n}/4',9,MUTED)

    def trace(x,y,w,h,s,heat=None,label='',start=0,end=1000):
        sig=np.asarray(s)[start:end]; a=max(.1,float(np.abs(sig).max())); rect(x,y,w,h,'#f7fbfc'); c.setStrokeColor(HexColor(LIGHT)); c.setLineWidth(.35)
        for i in range(11): c.line(x+i*w/10,y,x+i*w/10,y+h)
        for j in range(5): c.line(x,y+j*h/4,x+w,y+j*h/4)
        if heat is not None:
            for k,v in enumerate(np.asarray(heat)[start:end]):
                v=float(v); c.setFillColorRGB(1,1-.30*v,1-.62*v); c.rect(x+k*w/len(sig),y,w/len(sig)+.2,h,stroke=0,fill=1)
        p=c.beginPath(); p.moveTo(x,y+h/2+sig[0]/a*h*.42)
        for k,v in enumerate(sig[1:],1): p.lineTo(x+k*w/(len(sig)-1),y+h/2+v/a*h*.42)
        c.setStrokeColor(HexColor(TEAL)); c.setLineWidth(.75); c.drawPath(p); txt(x+4,y+h-11,label,8,NAVY,True); txt(x+3,y+3,f'{start/100:g} s',7,MUTED); txt(x+w-25,y+3,f'{end/100:g} s',7,MUTED); txt(x+32,y+3,f'±{a:.2f} mV (échelle auto)',6,MUTED)

    # Page 1 — synthesis and actual model outputs.
    base(1,'Synthèse de l’analyse','Classification multilabel | CNN 1D | PTB-XL')
    txt(42,681,d['source'],12,NAVY,True); txt(42,663,'Date UTC : '+d['date'][:19].replace('T',' '),9,MUTED); txt(42,647,'12 dérivations · 100 Hz · 10 s · 1 000 points / dérivation',10,MUTED)
    txt(42,610,'Scores et seuils du modèle',15,NAVY,True)
    rect(42,577,511,24,'#e9f4f5'); txt(50,585,'Classe',9,TEAL,True); txt(282,585,'Score',9,TEAL,True); txt(370,585,'Seuil',9,TEAL,True); txt(449,585,'Décision',9,TEAL,True)
    for i,k in enumerate(CLASSES):
        y=540-i*52; rect(42,y-8,511,48,'#f6f9fb' if i%2==0 else '#ffffff'); txt(50,y+20,k+'  '+NAMES[i],10,NAVY,True); txt(282,y+20,f"{d['scores'][i]*100:.1f} %",10); txt(370,y+20,f"{d['thresholds'][i]*100:.1f} %",10); txt(449,y+20,'Dépassé' if d['positive'][i] else 'Non dépassé',9,TEAL if d['positive'][i] else MUTED)
        rect(50,y+1,210,5,LIGHT); rect(50,y+1,210*d['scores'][i],5,TEAL); rect(50+210*d['thresholds'][i],y-1,1.2,9,ORANGE)
    txt(42,281,'Lecture du résultat',15,NAVY,True)
    y=para(42,260,'Les cinq sorties sigmoïdes sont indépendantes : plusieurs classes peuvent dépasser leur seuil. Les scores ne sont pas des probabilités cliniques calibrées.')
    y=para(42,y-8,'Classe XAI sélectionnée : '+CLASSES[d['target']]+' — '+NAMES[d['target']]+'. Les cartes d’attribution de la dernière page concernent cette classe cible uniquement.')
    para(42,y-8,'Les descriptions des cinq classes et la lecture de leur seuil pour cet ECG figurent à la page suivante.')
    c.showPage()

    # Page 2 — plain-language explanation of every model class, grounded in
    # the model's actual score and checkpoint threshold for this recording.
    base(2,'Comprendre les cinq classes','Définitions des catégories et lecture des sorties pour cet enregistrement')
    para(42,681,'Les libellés correspondent aux cinq superclasses apprises par le modèle sur PTB-XL. Pour chaque classe, le score est comparé au seuil enregistré dans le checkpoint. Cette comparaison décrit la décision du modèle, pas un diagnostic.',width=510,size=9,leading=13)
    for i,(code,name,description) in enumerate(zip(CLASSES,NAMES,CLASS_EXPLANATIONS)):
        top=625-i*108; bottom=top-98
        rect(42,bottom,511,98,'#f6f9fb')
        rect(42,bottom,3,98,TEAL if d['positive'][i] else LIGHT)
        txt(54,top-20,code+'  ·  '+name,10,NAVY,True)
        txt(390,top-20,f"Score {d['scores'][i]*100:.1f} %  |  Seuil {d['thresholds'][i]*100:.1f} %",8,TEAL if d['positive'][i] else MUTED,True)
        para(54,top-41,description,width=480,size=8,leading=10.5)
        status=('Seuil dépassé : cette classe est signalée par la règle de décision du modèle.' if d['positive'][i]
                else 'Seuil non dépassé : cette classe n’est pas retenue par la règle de décision du modèle.')
        txt(54,bottom+9,status,7.5,TEAL if d['positive'][i] else MUTED,True)
    para(42,78,'Important : les explications décrivent le sens général des catégories. Elles ne signifient pas que le CNN a identifié un signe morphologique précis. La carte XAI est calculée uniquement pour la classe cible indiquée page 1.',width=510,size=7.5,leading=9.5)
    c.showPage()

    # Page 3 — ECG signal.
    base(3,'Tracé ECG à 12 dérivations','Signal importé | amplitude en mV | échelles automatiques par dérivation')
    for i,l in enumerate(LEADS): trace(42+(i%2)*260,598-(i//2)*98,251,91,d['signal'][i],label=l)
    para(42,88,'Échelles verticales indépendantes : ne pas comparer directement les hauteurs des tracés. Le signal est échantillonné à 100 Hz.',size=9)
    c.showPage()

    # Page 4 — XAI for the selected target class.
    base(4,'Intelligence artificielle explicable','Gradient × entrée normalisée | classe cible : '+CLASSES[d['target']])
    txt(42,680,'01  Saillance temporelle globale sur la dérivation II',13,NAVY,True)
    trace(42,510,511,150,d['signal'][1],d['saliency'],'II · saillance globale'); txt(42,493,'Orange : importance relative croissante (0 à 1). Moyenne des 12 dérivations.',9,MUTED)
    txt(42,465,'02  Importance relative par dérivation',13,NAVY,True)
    for i,l in enumerate(LEADS):
        x=42+(i//6)*260;y=438-(i%6)*23;v=d['lead_importance'][i];txt(x,y,l,9,NAVY,True);rect(x+30,y,160,7,LIGHT);rect(x+30,y,160*v,7,TEAL);txt(x+195,y,f'{v*100:.0f} %',8,MUTED)
    txt(42,291,'03  Carte d’attribution par dérivation et instant',13,NAVY,True)
    heat=np.asarray(d['heatmap'])
    for i,l in enumerate(LEADS):
        y=274-i*10;txt(42,y,l,7,MUTED)
        for k,v in enumerate(heat[i].reshape(100,10).mean(1)):
            c.setFillColorRGB(1,1-.37*float(v),1-.72*float(v));c.rect(68+k*4.8,y-1,4.9,8,stroke=0,fill=1)
    txt(68,147,'0 s',8,MUTED);txt(526,147,'10 s',8,MUTED)
    txt(42,126,'Comment lire les cartes XAI',11,NAVY,True)
    y=para(42,110,'Gradient × entrée estime, pour la classe cible, quelles valeurs du signal contribuent le plus au score calculé par le modèle. La saillance temporelle résume les attributions sur les 12 dérivations ; la carte spatio-temporelle montre leur répartition par dérivation et dans le temps.',width=510,size=8.5,leading=11)
    para(42,y-3,'Les teintes plus chaudes indiquent une attribution absolue relativement plus élevée. Les attributions sont lissées sur 15 points (150 ms) et normalisées au maximum de la vue : elles décrivent le comportement du modèle sur cet ECG, et non une probabilité ou une mesure clinique.',width=510,size=8.5,leading=11)
    c.save();return b.getvalue()
