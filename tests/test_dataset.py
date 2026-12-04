import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import pandas as pd
from pandas.testing import assert_frame_equal
from add_okrugs import assign, OKRUGS
from shapely.geometry import box, mapping
ROOT=Path(__file__).resolve().parents[1]

class DatasetTest(unittest.TestCase):
    def test_snapshot_and_coverage(self):
        d=pd.read_csv(ROOT/'data/raw/2gis/self_service.csv',dtype=str,keep_default_na=False)
        r=json.loads((ROOT/'data/raw/2gis/report.json').read_text())
        self.assertEqual(len(d),403); self.assertTrue(d.id_2gis.is_unique)
        self.assertTrue(d.attributes_json.map(lambda x:'Автомойки самообслуживания для легковых автомобилей' in json.loads(x)).all())
        self.assertEqual(r['n_self_service'],len(d)); self.assertEqual(r['attempts'],53); self.assertEqual(r['issues'],[])
        leaves=[c for c in r['coverage'] if c['status']=='pages_read']
        self.assertEqual(len(leaves),16); self.assertEqual(sum(c['seen'] for c in leaves),403)
        self.assertTrue(all(c['seen']==c['total'] for c in leaves))
    def test_rebuild_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,str(ROOT/'prepare_dataset.py'),'--out',tmp],check=True,capture_output=True)
            for f in Path(tmp).glob('*.csv'):
                a=pd.read_csv(f,dtype=str,keep_default_na=False); b=pd.read_csv(ROOT/'data/processed'/f.name,dtype=str,keep_default_na=False)
                assert_frame_equal(a,b)
            d=pd.read_csv(Path(tmp)/'sites_all.csv',dtype=str)
            self.assertEqual(len(d),399); self.assertTrue(d.site_id.is_unique)
            self.assertEqual(d.site_card_count.astype(int).sum(),403)
            self.assertTrue(d.distance_to_boundary_m.astype(float).ge(0).all())
    def test_okrug_assignment_synthetic(self):
        # Synthetic polygons only; not a live download or proof of real boundaries.
        features=[{'properties':{'code':c},'geometry':mapping(box(i,0,i+1,1))} for i,c in enumerate(OKRUGS)]
        features.append({'properties':{'code':'MOS'},'geometry':mapping(box(0,0,12,1))})
        out=assign(pd.DataFrame({'lon':[.5,1,20],'lat':[.5,.5,.5]}),{'features':features})
        self.assertEqual(out.okrug_status.tolist(),['assigned','boundary_conflict','outside'])
    def test_prices_not_invented(self):
        d=pd.read_csv(ROOT/'data/processed/prices_template.csv',dtype=str,keep_default_na=False)
        self.assertEqual(len(d),399); self.assertTrue(d.price_status.eq('not_collected').all())
        self.assertTrue(d.basket_6min_rub.eq('').all())
    def test_cache_write(self):
        from collection_core import atomic_json
        from collect_selfservice import TargetClient, PILOT
        from unittest.mock import Mock, MagicMock
        with tempfile.TemporaryDirectory() as tmp:
            s=Mock(); r=MagicMock(); r.__enter__.return_value=r; r.status_code=200
            r.json.return_value={'meta':{'code':200},'result':{'total':0,'items':[]}}
            s.get.return_value=r
            c=TargetClient(s,'not-real',1,cache=Path(tmp))
            c.page(PILOT,'автомойка',1); c.page(PILOT,'автомойка',1)
            self.assertEqual(c.attempts,1); self.assertEqual(c.hits,1)
            self.assertEqual(s.get.call_count,1)
