# CardioLens AI Studio 2.0

Interface CardioLens en français, serveur FastAPI + PyTorch. Le serveur peut être ouvert aux autres appareils du même réseau local (LAN) ; n'utilisez cette fonction que sur un réseau privé de confiance.

## Installation sous Windows
Décompresser le ZIP et ouvrir CMD dans CardioLens_V2. Si l'ancien environnement virtuel fonctionne, il est possible de réutiliser son interpréteur avec son chemin absolu. Sinon, double-cliquer sur `start.bat` ou exécuter :

```cmd
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Sur le PC serveur, ouvrir http://127.0.0.1:8000. Pour accéder depuis un téléphone ou un autre ordinateur connecté au même routeur/Wi-Fi : lancez `ipconfig` sur le PC serveur, relevez son adresse IPv4 privée (par exemple `192.168.1.25`), puis ouvrez `http://192.168.1.25:8000` sur l'autre appareil. Si Windows demande une autorisation, autorisez Python/Uvicorn uniquement sur les réseaux privés. Ne configurez pas de redirection de port sur le routeur et n'exposez pas l'application à Internet. Aucun service distant, CDN ou clé API requis.

## Vos fichiers
- `models/cardiolens_cnn1d_ptbxl_v101.pt` : checkpoint original complet (cellule 31 du notebook). N'utiliser que votre checkpoint de confiance : `torch.load(weights_only=False)` peut exécuter du code.
- `data/ptbxl_v101_ecg100_complet.npy` et `data/ptbxl_v101_ids_complet.npy` : cache brut en mV et identifiants, lus en mémoire mappée. Ne pas copier le fichier temporaire. La bibliothèque PTB-XL permet la recherche par ID et le tirage aléatoire sans WFDB original.
- `data/historique_entrainement.csv` et `data/metriques_test.csv` : facultatifs. Les KPI restent les résultats historiques du notebook. Le cache peut contenir les folds train, validation et test ; une sélection aléatoire ne constitue pas une évaluation indépendante.

Import individuel : NPY (12,1000) ou (1000,12), CSV avec en-têtes des 12 dérivations, ou paire WFDB HEA/DAT. Le modèle attend 100 Hz et 10 secondes (1 000 points par dérivation), en mV, dans l'ordre I, II, III, aVR, aVL, aVF, V1–V6. Les paires WFDB de 10 secondes sont automatiquement rééchantillonnées à 100 Hz avec un filtre polyphasé anti-repliement ; la fréquence source peut donc être 100, 250, 360, 500 Hz, etc. Les NPY et CSV doivent déjà être au format 100 Hz / 1 000 points. Les valeurs non finies sont refusées. Ne pas importer le cache complet via le formulaire.

### Dossier patient ZIP
L'import accepte un seul fichier `.zip` contenant un enregistrement ECG et, de préférence, la photo et le fichier texte du patient. Structure recommandée :

```text
patient-001.zip
└── patient-001/
    ├── record.hea       # en-tête WFDB
    ├── record.dat       # signal WFDB correspondant
    ├── patient.jpg      # portrait (JPG, PNG ou WEBP)
    └── patient.txt      # nom et informations du patient (UTF-8)
```

Les noms peuvent être différents et les fichiers peuvent se trouver à la racine du ZIP ou dans un sous-dossier. Le couple `.hea` + `.dat` est accepté ; un seul fichier `.npy` ou `.csv` reste également pris en charge. Une seule image est autorisée. Le TXT utilise une ligne par champ, au format `Nom : ...`, `Âge : ...`, `Sexe : ...`, `ID : ...`, `Date : ...`, `Détails : ...`. Les clés anglaises `Name`, `Age`, `Sex`, `Patient ID`, `Exam date`, `Details` sont également reconnues. Les champs supplémentaires sont affichés tels quels dans la fiche patient. Le TXT est facultatif pour conserver la compatibilité avec les anciens ZIP. Le fichier `patient_template.txt` fourni peut être copié dans le dossier patient puis complété et renommé `patient.txt`.

Après l’analyse, la photo et les informations s’affichent automatiquement dans une barre latérale patient à droite, liée à l’ECG. Elle peut être fermée puis rouverte avec le bouton « Patient » dans l’en-tête. La photo et les détails patient sont conservés uniquement en mémoire côté serveur, ne sont pas ajoutés au PDF, et sont supprimés à l'arrêt du serveur ou lorsque l'analyse sort de l'historique mémoire des 24 derniers résultats. Limites : ZIP 15 Mo, contenu décompressé 12 Mo, fichier ECG 2 Mo, photo 3 Mo, TXT 20 Ko, 32 entrées maximum. Les archives chiffrées, liens symboliques et chemins suspects sont refusés.

**Confidentialité LAN :** tout appareil autorisé à joindre le serveur sur le réseau local peut accéder à l'interface et aux données patient chargées. Utilisez uniquement un Wi-Fi/LAN privé de confiance, activez le profil privé du pare-feu Windows, et ne publiez pas le port 8000 sur Internet. Une photo rend les données identifiantes ; importez-la uniquement si vous êtes autorisé à traiter ces informations.

## XAI et rapport
Gradient × entrée normalisée sur le logit de la classe cible. La saillance temporelle est la moyenne absolue des 12 dérivations, lissée sur 15 points puis normalisée au maximum. La carte par dérivation applique le même lissage avec un maximum global. L'importance des dérivations correspond à la moyenne absolue non lissée, normalisée au maximum. Le rapport explique la lecture de ces vues : les intensités sont relatives et décrivent le comportement du modèle sur le signal analysé. Les scores sont des sorties sigmoïdes indépendantes, pas des probabilités cliniques calibrées.

Le PDF de quatre pages reprend le résultat exact conservé côté serveur : synthèse des scores et seuils, explication des cinq classes PTB-XL avec la décision de seuil pour cet ECG, douze tracés, saillance globale sur II, importance par dérivation et carte spatio-temporelle. Les descriptions de classe sont des repères généraux ; elles ne prétendent pas identifier un signe morphologique précis. La XAI reste calculée pour la seule classe cible sélectionnée. Il ne reprend pas les réglages de zoom ou de dérivation de l'interface. Les 24 dernières analyses sont conservées en mémoire jusqu'à arrêt du serveur ; aucune persistance automatique. L'aperçu synthétique n'a ni prédiction ni PDF. Les rapports et JSON peuvent contenir des signaux sensibles ; utiliser des ECG anonymisés uniquement.

## Tests
`.venv\Scripts\python.exe -m pytest` ; checkpoint utilisateur et cache réel non fournis dans le ZIP. Les tests utilisent des poids et données artificiels isolés, sans prétention clinique. Pour une comparaison avec le notebook : ECG 00009_lr, score NORM environ 0,9748 si même checkpoint. Vérifier l'identité des données et les cinq scores avant toute étude.
