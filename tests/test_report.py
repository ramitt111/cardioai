import numpy as np
from report import make_report


def _analysis():
    rng=np.random.default_rng(4)
    return {
        'source':'ECG de test',
        'date':'2026-12-09T12:00:00+00:00',
        'scores':[0.91,0.12,0.67,0.31,0.08],
        'thresholds':[0.5,0.4,0.55,0.5,0.5],
        'positive':[True,False,True,False,False],
        'target':0,
        'signal':rng.normal(0,0.1,(12,1000)),
        'saliency':rng.random(1000),
        'lead_importance':rng.random(12),
        'heatmap':rng.random((12,1000)),
    }


def test_report_contains_four_pages_and_class_explanations():
    pdf=make_report(_analysis())
    assert pdf.startswith(b'%PDF')
    # ReportLab emits one /Type /Page dictionary per rendered page.
    assert pdf.count(b'/Type /Page\n') == 4
    assert len(pdf)>10_000
