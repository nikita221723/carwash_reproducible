"""Assign Moscow okrugs by OSM polygons, retaining all sites. Run locally with internet."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from pyproj import Geod
from shapely.geometry import Point, shape
from shapely.ops import unary_union
from shapely.validation import make_valid

BBOX = (55.54, 37.30, 55.94, 37.90)
OKRUGS = {'ЦАО':'Центральный','САО':'Северный','СВАО':'Северо-Восточный','ВАО':'Восточный','ЮВАО':'Юго-Восточный','ЮАО':'Южный','ЮЗАО':'Юго-Западный','ЗАО':'Западный','СЗАО':'Северо-Западный','ЗелАО':'Зеленоградский','НАО':'Новомосковский','ТАО':'Троицкий'}
URL='https://nominatim.openstreetmap.org/search'

def boundary_distance(df):
    s,w,n,e=BBOX
    lon=df.lon.to_numpy(float); lat=df.lat.to_numpy(float)
    if not ((lat>=s)&(lat<=n)&(lon>=w)&(lon<=e)).all():
        raise ValueError('Some sites lie outside the original collection bbox')
    g=Geod(ellps='WGS84')
    return np.min(np.vstack([g.inv(lon,lat,lon,np.full(len(df),a))[2] for a in (s,n)]+[g.inv(lon,lat,np.full(len(df),a),lat)[2] for a in (w,e)]),axis=0)

def fetch_polygons(cache, contact):
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf-8'))
    features=[]
    session=requests.Session()
    session.headers['User-Agent']=f'MoscowSelfServiceStudentResearch/1.0 ({contact})'
    for code,name in [*OKRUGS.items(),('MOS','Москва')]:
        full=name if code=='MOS' else name+' административный округ'
        q='Москва, Россия' if code=='MOS' else full+', Москва, Россия'
        r=session.get(URL,params={'q':q,'format':'jsonv2','polygon_geojson':1,'limit':10,'accept-language':'ru','email':contact},timeout=90)
        r.raise_for_status()
        candidates=[x for x in r.json() if x.get('osm_type')=='relation' and x.get('geojson',{}).get('type') in ('Polygon','MultiPolygon') and x.get('name','').casefold()==full.casefold() and x.get('category')=='boundary']
        if len(candidates)!=1:
            raise RuntimeError(f'Expected one exact administrative polygon for {full}, got {len(candidates)}. No classification written.')
        x=candidates[0]
        if code=='MOS' and int(x['osm_id'])!=102269:
            raise RuntimeError('Unexpected Moscow relation')
        features.append({'type':'Feature','properties':{'code':code,'name':full,'osm_id':x['osm_id']},'geometry':x['geojson']})
        print(code,x['osm_id'],flush=True)
        time.sleep(1.1)
    data={'type':'FeatureCollection','features':features,'source':'OpenStreetMap contributors via Nominatim (ODbL)'}
    cache.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8')
    return data

def assign(df,data):
    polys={}
    for f in data['features']:
        code=f['properties']['code']
        if code in polys: raise ValueError(f'Duplicate polygon {code}')
        geom=make_valid(shape(f['geometry']))
        if geom.is_empty or geom.area<=0: raise ValueError(f'Invalid polygon {code}')
        polys[code]=geom
    if set(polys)!=set(OKRUGS)|{'MOS'}: raise ValueError('All 12 okrugs and Moscow boundary required')
    city=polys.pop('MOS')
    # Check coverage of full Moscow, not just the observed rectangle.
    union=unary_union(list(polys.values()))
    if city.symmetric_difference(union).area/city.area>0.02:
        raise ValueError('Moscow and okrug union disagree by more than 2% of city polygon area; inspect geometries')
    codes=[]; statuses=[]; in_city=[]
    for lon,lat in zip(df.lon,df.lat):
        p=Point(lon,lat); inside=city.covers(p); matches=[k for k,g in polys.items() if g.covers(p)]
        in_city.append(inside)
        if inside and len(matches)==1: codes.append(matches[0]); statuses.append('assigned')
        elif not inside and not matches: codes.append('За пределами Москвы'); statuses.append('outside')
        else: codes.append('Не определён'); statuses.append('boundary_conflict')
    out=df.copy(); out['administrative_okrug']=codes; out['inside_moscow']=in_city; out['okrug_status']=statuses
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',default=str(Path(__file__).parent/'data/processed/sites_all.csv')); p.add_argument('--contact'); p.add_argument('--polygons',default=str(Path(__file__).parent/'data/geo/moscow_okrugs_osm.geojson')); a=p.parse_args()
    src=Path(a.input); cache=Path(a.polygons)
    if not cache.exists() and not a.contact: p.error('--contact email is needed for Nominatim download')
    df=pd.read_csv(src,dtype=str); df['lat']=pd.to_numeric(df.lat); df['lon']=pd.to_numeric(df.lon)
    df['distance_to_boundary_m']=boundary_distance(df).round(2)
    out=assign(df,fetch_polygons(cache,a.contact)); assert len(out)==len(df)
    dst=src.with_name('sites_all_with_okrugs.csv'); out.to_csv(dst,index=False,encoding='utf-8-sig')
    counts=out.administrative_okrug.value_counts().reindex([*OKRUGS,'За пределами Москвы','Не определён'],fill_value=0).rename_axis('administrative_okrug').reset_index(name='n_sites')
    counts['share']=counts.n_sites/len(out); counts.to_csv(src.with_name('okrug_summary.csv'),index=False,encoding='utf-8-sig'); print(counts.to_string(index=False))
    print('OSM data © OpenStreetMap contributors, ODbL. Output:',dst)
if __name__=='__main__': main()
