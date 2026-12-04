"""Shared quota-limited scanner extracted from the tested pilot; no legacy OSM dependencies."""
import json, math
from pathlib import Path
from tempfile import NamedTemporaryFile

MOSCOW_BBOX = (55.54, 37.30, 55.94, 37.90)
PILOT = (55.69, 37.39, 55.73, 37.45)
URL = 'https://catalog.api.2gis.com/3.0/items'
FIELDS = 'items.point,items.rubrics,items.attribute_groups,items.org,items.brand,items.name_ex,items.full_address_name,items.schedule,items.reviews,items.flags,items.description,filters'
PAGE_SIZE = 10
MAX_PAGES = 5

class Stop(Exception):
    pass


def split(box):
    s,w,n,e = box
    lat,lon=(s+n)/2,(w+e)/2
    return [(s,w,lat,lon),(s,lon,lat,e),(lat,w,n,lon),(lat,lon,n,e)]


def atomic_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8',dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump(obj,f,ensure_ascii=False,allow_nan=False)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


class Client:
    def __init__(self, session, key, budget, fields=FIELDS, cache=None):
        self.session, self.key, self.budget = session, key, budget
        self.fields, self.cache = fields, cache
        self.attempts = self.hits = 0
        self.issues, self.coverage = [], []
        self.filters = {}
        self.stop = False

    def scan(self,box,q,depth=0,rubric_id=None):
        if self.stop:
            self.coverage.append({'bbox':box,'query':q,'status':'pending'})
            return
        seen=set();total=None;status='partial'; reason=''
        try:
            for page in range(1,MAX_PAGES+1):
                result=self.page(box,q,page,rubric_id)
                if result.get('filters'): self.filters.setdefault(q,result['filters'])
                items=result['items']
                ids=self.ingest(items,box,q)
                raw_total=result.get('total')
                if type(raw_total) is not int or raw_total<0:
                    reason='Нет корректного total'; break
                if total is not None and raw_total!=total:
                    reason='total изменился при пагинации'; break
                total=raw_total
                if page==1 and total>=PAGE_SIZE*MAX_PAGES:
                    if depth>=5:
                        reason='Насыщение выдачи на максимальной глубине'; break
                    self.coverage.append({'bbox':box,'query':q,'status':'split','total':total})
                    for child in split(box): self.scan(child,q,depth+1,rubric_id)
                    return
                if len(ids)!=len(items) or seen&ids:
                    reason='Повтор ID или некорректная страница'; break
                seen.update(ids)
                if len(seen)==total:
                    status='pages_read'; break
                if len(seen)>total or len(items)<PAGE_SIZE:
                    reason='Недобор/несогласованность total'; break
            else: reason='Лимит страниц'
        except Stop as exc:
            self.stop=True;reason=str(exc)
        entry={'bbox':box,'query':q,'status':status,'total':total,'seen':len(seen)}
        if reason:
            entry['reason']=reason
            self.issues.append(entry.copy())
        self.coverage.append(entry)


def distance_m(a, b):
    lat1, lat2 = math.radians(a["lat"]), math.radians(b["lat"])
    dlon = math.radians(b["lon"] - a["lon"])
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(min(1, h)))

