"""Targeted 2GIS collection. Run from project root; storage requires authorization."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from collections import Counter
from tempfile import NamedTemporaryFile
from datetime import datetime, timezone

import requests
from collection_core import Client, Stop, atomic_json, PILOT, FIELDS, URL, MOSCOW_BBOX, distance_m

TARGET = 'Автомойки самообслуживания для легковых автомобилей'.casefold()
TAG = 'carwash_selfservice_car_selfwash'
# Use the same request parameters as the successful target-filter test; extra fields
# were accepted in the earlier broad request. No automatic parameter fallback.
FIELDS = FIELDS.replace(',filters', '')

def labels(item, group):
    return [a['name'] for g in (item.get('attribute_groups') or [])
            if g.get('name') == group for a in (g.get('attributes') or [])
            if isinstance(a.get('name'), str)]

def record(item):
    point = item.get('point') or {}
    lat, lon = float(point['lat']), float(point['lon'])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or not item.get('id'):
        raise ValueError('invalid point/id')
    attrs = labels(item, 'Автомойка')
    norm = {a.casefold().replace('ё','е') for a in attrs}
    self_service = TARGET in norm or 'автомойка самообслуживания для легковых автомобилей' in norm
    automatic = any(re.search(r'робот|портальн|туннельн|тоннельн|мойка автомат|автоматическ', a) for a in norm)
    org, brand, ex = (item.get(k) or {} for k in ('org','brand','name_ex'))
    reviews = item.get('reviews') or {}
    relevance = labels(item, 'Актуальность данных')
    capacity = next((int(m.group(1)) for a in attrs if (m:=re.fullmatch(r'До\s+(\d+)\s+машин',a,re.I))), None)
    complex_price = next((int(m.group(1).replace(' ','').replace('\xa0','')) for a in attrs if (m:=re.search(r'Комплексная мойка от\s+([\d\s]+)\s*₽',a,re.I))), None)
    name = item.get('name') or ''
    address = item.get('full_address_name') or item.get('address_name') or ''
    reasons = []
    if not self_service: reasons.append('нет явного целевого атрибута')
    if automatic: reasons.append('автоматическая мойка: проверить отдельные посты')
    if not address: reasons.append('нет адреса')
    if re.search(r'автосервис|детейлинг|шиномонтаж', name, re.I): reasons.append('сопутствующий бизнес')
    if any('не подтверждена' in a for a in relevance): reasons.append('актуальность не подтверждена')
    return dict(id_2gis=str(item['id']), name=name, name_primary=ex.get('primary') or '',
                org_id=str(org.get('id') or ''), org_name=org.get('name') or '',
                brand_id=str(brand.get('id') or ''), brand=brand.get('name') or '',
                address=address, lat=lat, lon=lon, is_self_service=self_service,
                is_automatic=automatic, is_warm=any('теплая мойка самообслуживания' in a for a in norm),
                has_vacuum=any('пылесос' in a for a in norm),
                capacity_total=capacity, n_bays_self_service=None, price_self_service=None,
                price_complex_from=complex_price, rating=reviews.get('general_rating'),
                n_reviews=reviews.get('general_review_count'), data_relevance='; '.join(relevance),
                attributes_json=json.dumps(attrs,ensure_ascii=False),
                schedule_json=json.dumps(item.get('schedule'),ensure_ascii=False),
                reviews_json=json.dumps(reviews,ensure_ascii=False),
                needs_review=bool(reasons), review_reason='; '.join(reasons))

class TargetClient(Client):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = {}
        self.raw = {}
    def page(self, box, q, page, rubric_id=None):
        s,w,n,e=box
        params={'q':q,'type':'branch','point1':f'{w},{n}','point2':f'{e},{s}',
                'page':page,'page_size':10,'fields':self.fields}
        if q == 'автомойка': params[f'attr[{TAG}]']='true'
        signature=hashlib.sha256(json.dumps({'url':URL,'params':params},sort_keys=True).encode()).hexdigest()
        path=self.cache/(signature+'.json') if self.cache else None
        if path and path.exists():
            try:
                result=json.loads(path.read_text(encoding='utf-8'))['result']
                if not isinstance(result.get('items'),list): raise ValueError
            except (ValueError,KeyError,TypeError,OSError): raise Stop('Некорректный кэш') from None
            self.hits+=1
            return result
        if self.attempts>=self.budget: raise Stop('Лимит HTTP-попыток исчерпан')
        self.attempts+=1
        try:
            with self.session.get(URL,params={**params,'key':self.key},timeout=(8,30),allow_redirects=False) as res:
                http=res.status_code; body=res.json()
        except (requests.RequestException,ValueError): raise Stop('Сетевая ошибка/JSON; без повторов') from None
        if not isinstance(body,dict): raise Stop('Некорректный ответ')
        meta=body.get('meta') or {}; code=meta.get('code')
        if http in (200,404) and code==404 and (meta.get('error') or {}).get('type') in ('itemNotFound','searchQueryNotFound'):
            result={'items':[],'total':0}
        elif http==200 and code==200 and isinstance((body.get('result') or {}).get('items'),list):
            result=body['result']
        else: raise Stop(f'HTTP {http}, API {code}; без повторов')
        if path: atomic_json(path,{'result':result})
        print(f'HTTP {self.attempts}/{self.budget} | {q} | page {page} | total {result.get("total")}',flush=True)
        return result
    def ingest(self,items,box,q):
        ids=set(); s,w,n,e=box
        for item in items:
            try:
                if item.get('type')!='branch': raise ValueError
                r=record(item)
            except (ValueError,TypeError,KeyError,AttributeError):
                self.issues.append({'bbox':box,'query':q,'reason':'Некорректная карточка'}); continue
            id=r['id_2gis']; ids.add(id)
            if not (s<=r['lat']<=n and w<=r['lon']<=e):
                self.issues.append({'bbox':box,'query':q,'reason':'Точка вне bbox'}); continue
            if id not in self.rows or (r['is_self_service'] and not self.rows[id]['is_self_service']):
                self.rows[id]=r; self.raw[id]=item
            if q=='автомойка' and not r['is_self_service']:
                self.issues.append({'bbox':box,'query':q,'reason':'Фильтр вернул карточку без целевого атрибута','id':id})
        return ids

def flag_close(rows):
    for r in rows: r['nearby_ids']=''
    for i,a in enumerate(rows):
        for b in rows[i+1:]:
            if distance_m(a,b)<=60:
                for x,y in ((a,b),(b,a)):
                    x['nearby_ids']=';'.join(filter(None,[x['nearby_ids'],y['id_2gis']]))
                    x['needs_review']=True
    for r in rows:
        if r['nearby_ids']: r['review_reason']='; '.join(filter(None,[r['review_reason'],'близкая карточка: проверить площадку']))

def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode='w',encoding='utf-8-sig',newline='',dir=path.parent,delete=False) as f:
        p=Path(f.name)
        writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    p.replace(path)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    area=ap.add_mutually_exclusive_group(); area.add_argument('--moscow',action='store_true'); area.add_argument('--bbox',nargs=4,type=float)
    ap.add_argument('--budget',type=int,default=60); ap.add_argument('--live',action='store_true')
    ap.add_argument('--save-results',action='store_true',help='Only with permission to store/export 2GIS data')
    ap.add_argument('--audit-text',action='store_true',help='Optional additional unfiltered target-text search')
    args=ap.parse_args(); box=tuple(args.bbox or (MOSCOW_BBOX if args.moscow else PILOT)); s,w,n,e=box
    if not (-90<=s<n<=90 and -180<=w<e<=180) or args.budget<1: ap.error('Invalid bbox or budget')
    print('bbox:',box,'| budget:',args.budget,'| target:',TAG,'| audit:',args.audit_text)
    if not args.live: print('Dry run: 0 HTTP'); return 0
    if not os.getenv('DGIS_API_KEY'): print('Нет DGIS_API_KEY'); return 2
    base=Path(__file__).resolve().parent/'data'/'raw'/'2gis_runs'
    cache=Path(__file__).resolve().parent/'data'/'raw'/'2gis'/'target_cache' if args.save_results else None
    with requests.Session() as sess:
        client=TargetClient(sess,os.environ['DGIS_API_KEY'],args.budget,FIELDS,cache)
        client.scan(box,'автомойка')
        if args.audit_text: client.scan(box,'автомойка самообслуживания')
    rows=sorted(client.rows.values(),key=lambda x:x['id_2gis']); flag_close(rows)
    target=[r for r in rows if r['is_self_service']]; review=[r for r in rows if r['needs_review']]
    partial=bool(client.issues or any(c['status'] not in ('pages_read','split') for c in client.coverage))
    report=dict(status='partial' if partial else 'pages_read',bbox=box,attempts=client.attempts,cache_hits=client.hits,
                n_all=len(rows),n_self_service=len(target),n_review=len(review),coverage=client.coverage,issues=client.issues,
                collected_at=datetime.now(timezone.utc).isoformat(),audit_text=args.audit_text)
    print('SUMMARY:',{k:v for k,v in report.items() if k not in ('coverage','issues')})
    print('Coverage:',dict(Counter(x['status'] for x in client.coverage)))
    for issue in client.issues[:10]: print('ISSUE:',issue)
    if args.save_results:
        # Separate runs by area and query mode to avoid overwriting city with pilot.
        run=base/('moscow' if args.moscow else 'bbox_'+hashlib.sha256(str(box).encode()).hexdigest()[:10])/('audit' if args.audit_text else 'target')
        columns=list(record({'id':'example','point':{'lat':0,'lon':0}}))+['nearby_ids']
        write_csv(run/'all_candidates.csv',rows,columns); write_csv(run/'self_service.csv',target,columns); write_csv(run/'needs_review.csv',review,columns)
        atomic_json(run/'report.json',report)
        print('OUTPUT:',run)
    else: print('Без сохранения. --save-results только при наличии разрешения.')
    return int(partial)

if __name__=='__main__': sys.exit(main())
