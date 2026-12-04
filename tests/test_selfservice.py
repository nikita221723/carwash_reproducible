import unittest
from unittest.mock import Mock, MagicMock
from collect_selfservice import TargetClient, record, flag_close, TAG, PILOT


def item(id='1', lon=37.411, attrs=None):
    return dict(id=id,type='branch',name='Мойка',point={'lat':55.708,'lon':lon},org={'id':'77','name':'Мойка'},attribute_groups=[{'name':'Автомойка','attributes':[{'name':a} for a in (attrs or ['Автомойки самообслуживания для легковых автомобилей','Мойка автомат','До 6\xa0машин'])]}])

class TargetTest(unittest.TestCase):
    def test_attributes(self):
        r=record(item())
        self.assertTrue(r['is_self_service'] and r['is_automatic'] and r['needs_review'])
        self.assertEqual(r['capacity_total'],6)
        self.assertIsNone(r['n_bays_self_service'])
        self.assertFalse(record(item(attrs=['Автомойка самообслуживания для грузовых автомобилей']))['is_self_service'])
    def test_close_no_merge(self):
        rows=[record(item()),record(item('2',37.4111))]; flag_close(rows)
        self.assertEqual(len(rows),2); self.assertEqual(rows[0]['nearby_ids'],'2')
    def test_live_mock_budget_and_filter(self):
        s=Mock(); r=MagicMock(); r.__enter__.return_value=r; r.status_code=200
        r.json.return_value={'meta':{'code':200},'result':{'total':1,'items':[item()]}}
        s.get.return_value=r
        c=TargetClient(s,'not-real',1); c.scan(PILOT,'автомойка')
        self.assertEqual(c.coverage[0]['status'],'pages_read'); self.assertEqual(len(c.rows),1)
        self.assertEqual(s.get.call_args.kwargs['params'][f'attr[{TAG}]'],'true')
        c.scan(PILOT,'автомойка самообслуживания'); self.assertEqual(c.attempts,1); self.assertEqual(s.get.call_count,1)
    def test_saturation(self):
        c=TargetClient(Mock(),'not-real',10)
        c.page=Mock(side_effect=[{'total':50,'items':[item()]}, *[{'total':0,'items':[]} for _ in range(4)]])
        c.scan(PILOT,'автомойка')
        self.assertEqual(c.page.call_count,5); self.assertEqual(c.coverage[0]['status'],'split')

if __name__=='__main__': unittest.main()
