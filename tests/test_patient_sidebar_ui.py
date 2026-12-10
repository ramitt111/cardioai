from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_patient_sidebar_and_compact_upload_ui():
    html = (ROOT / 'static' / 'index.html').read_text(encoding='utf-8')
    js = (ROOT / 'static' / 'app.js').read_text(encoding='utf-8')
    css = (ROOT / 'static' / 'style.css').read_text(encoding='utf-8')

    assert 'id="patientCard"' in html
    assert 'id="patientImage"' in html
    assert 'id="patientName"' in html
    assert 'id="patientFields"' in html
    assert 'id="patientDetails"' in html
    assert 'id="patientToggle"' in html
    assert 'id="patientClose"' in html
    assert 'setPatientSidebarOpen(true)' in js
    assert 'patient-sidebar' in css
    assert 'body.patient-open main' in css

    for removed in (
        'FORMAT DU DOSSIER PATIENT',
        'LAN LINK ACTIVE',
        'Les fichiers peuvent être à la racine',
        'Le signal contient 10 s, 12 dérivations standard',
    ):
        assert removed not in html

    assert 'J’autorise le traitement de ces données.' in html
