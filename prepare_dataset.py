"""Prepare 2GIS-only branch and coordinate-site tables; no API calls."""
import argparse, json, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from shapely.geometry import Polygon, Point, mapping
from shapely.ops import transform
from pyproj import Transformer
from add_okrugs import boundary_distance


def norm(s):
    return ' '.join(re.sub(r'[^\w]+',' ',unicodedata.normalize('NFKC',s).casefold().replace('ё','е')).split())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('input',type=Path,nargs='?',default=Path(__file__).parent/'data/raw/2gis/self_service.csv'); ap.add_argument('--out',type=Path,default=Path(__file__).parent/'data/processed'); ap.add_argument('--boundary',type=Path,default=Path(__file__).parent/'data/geo/mkad_km.csv'); args=ap.parse_args(); out=args.out;out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(args.input,dtype=str,keep_default_na=False)
    assert d.id_2gis.is_unique and d.id_2gis.ne('').all()
    assert d.is_self_service.eq('True').all() and d.attributes_json.map(lambda x:'Автомойки самообслуживания для легковых автомобилей' in json.loads(x)).all()
    for c in ['lat','lon','capacity_total','rating','n_reviews','price_complex_from','price_self_service','n_bays_self_service']:
        d[c]=pd.to_numeric(d[c],errors='raise')
    assert d[['lat','lon']].notna().all().all() and d.lat.between(55.54,55.94).all() and d.lon.between(37.3,37.9).all()
    b=pd.read_csv(args.boundary); poly=Polygon(b[['lon','lat']].to_numpy());assert poly.is_valid
    project=Transformer.from_crs(4326,32637,always_xy=True).transform; pm=transform(project,poly); xs,ys=project(d.lon.to_numpy(),d.lat.to_numpy()); coords=np.column_stack([xs,ys]); pts=[Point(*p) for p in coords]
    d['x_m']=xs.round(2); d['y_m']=ys.round(2);d['inside_mkad_approx']=[pm.covers(p) for p in pts];d['distance_mkad_m']=[round(pm.boundary.distance(p)*(1 if pm.covers(p) else -1),1) for p in pts];d['near_mkad_250m']=d.distance_mkad_m.abs().le(250)
    d['geo_zone']=np.where(d.near_mkad_250m,'border_250m',np.where(d.inside_mkad_approx,'inside','outside'))
    d['name_norm']=d.name_primary.map(norm); d['address_norm']=d.address.map(norm)
    d['org_name_norm']=d.org_name.map(norm); d['brand_norm']=d.brand.map(norm)
    d['operator_key']='org:'+d.org_id; d.loc[d.org_id.eq(''),'operator_key']='branch:'+d.id_2gis
    d['brand_or_operator_key']=np.where(d.brand_id.ne(''),'brand:'+d.brand_id,d.operator_key)
    d['format_flag']=np.where(d.is_automatic.eq('True'),'self_service_with_automatic_flag','self_service_no_automatic_flag')
    d['robot_name_flag']=d.name.str.contains(r'робот|robot',case=False,regex=True)
    d['source']='2GIS'; d['site_id']=d.groupby(['lat','lon'],sort=True).ngroup().map(lambda i:f'S{i+1:04d}')
    d['site_card_count']=d.groupby('site_id').id_2gis.transform('size'); d['coordinate_collision']=d.site_card_count.gt(1)
    d['operator_label']=d.org_name.where(d.org_name.ne(''),d.name)
    d['brand_or_operator_label']=d.brand.where(d.brand_id.ne(''),d.operator_label)
    # Canonical labels by key (never merge independent organizations by common name).
    for key,label in [('operator_key','operator_label'),('brand_or_operator_key','brand_or_operator_label')]:
        labels=d.groupby(key)[label].agg(lambda a:a.value_counts().sort_index().sort_values(ascending=False,kind='stable').index[0]);d[label]=d[key].map(labels)
    sites=[]
    for sid,g in d.groupby('site_id',sort=True):
        r=g.iloc[0]; sameorg=g.operator_key.nunique()==1; samebrand=g.brand_or_operator_key.nunique()==1
        item={c:r[c] for c in ['site_id','lat','lon','x_m','y_m','inside_mkad_approx','distance_mkad_m','near_mkad_250m','geo_zone','site_card_count','coordinate_collision']}
        item.update({'id_2gis_all':'|'.join(g.id_2gis),'name':' | '.join(dict.fromkeys(g.name)), 'address':' | '.join(dict.fromkeys(x for x in g.address if x)), 'org_ids_all':'|'.join(dict.fromkeys(g.org_id)), 'brands_all':'|'.join(dict.fromkeys(x for x in g.brand if x)), 'operator_key':r.operator_key if sameorg else 'unresolved:'+sid,'operator_label':r.operator_label if sameorg else 'Не определён: '+sid,'brand_or_operator_key':r.brand_or_operator_key if samebrand else 'unresolved:'+sid,'brand_or_operator_label':r.brand_or_operator_label if samebrand else 'Не определён: '+sid, 'is_automatic_any':g.is_automatic.eq('True').any(),'robot_name_any':g.robot_name_flag.any(),'is_warm_any':g.is_warm.eq('True').any(),'has_vacuum_any':g.has_vacuum.eq('True').any(),'capacity_total':r.capacity_total if len(g)==1 else np.nan,'rating':r.rating if len(g)==1 else np.nan,'n_reviews':r.n_reviews if len(g)==1 else np.nan,'data_confirmed_any':g.data_relevance.eq('Данные актуальны').any(),'ownership_unresolved':not sameorg})
        sites.append(item)
    s=pd.DataFrame(sites);dist=cdist(s[['x_m','y_m']],s[['x_m','y_m']]);np.fill_diagonal(dist,np.inf)
    s['nearest_site_id']=s.site_id.to_numpy()[dist.argmin(axis=1)];s['nearest_site_m']=dist.min(axis=1).round(1)
    for radius in [500,1000,2000]:s[f'neighbor_sites_{radius}m']=(dist<=radius).sum(axis=1)
    s['distance_to_boundary_m']=boundary_distance(s).round(2)
    bd=cdist(coords,coords);i,j=np.triu_indices(len(d),1)
    pairs=[]
    for a,z in zip(i,j):
        r,t=d.iloc[a],d.iloc[z];ds=bd[a,z]; sameaddress=bool(r.address_norm and r.address_norm==t.address_norm)
        if ds>50 and not sameaddress:continue
        pairs.append({'site_id_1':r.site_id,'site_id_2':t.site_id,'id_1':r.id_2gis,'id_2':t.id_2gis,'name_1':r['name'],'name_2':t['name'],'address_1':r.address,'address_2':t.address,'distance_m':round(ds,1),'same_org':r.org_id==t.org_id,'same_address':sameaddress,'status':'coordinate_collision' if r.site_id==t.site_id else 'review_no_merge'})
    pairs=pd.DataFrame(pairs)
    stats=[]; rankings=[]
    for unit,df in [('branches',d),('coordinate_sites',s)]:
      for scope,sub in [('all_bbox',df),('inside_mkad_approx',df[df.inside_mkad_approx]),('inside_without_border',df[df.distance_mkad_m>250]),('inside_plus_border',df[df.distance_mkad_m>=-250])]:
       for model,key,label in [('organization','operator_key','operator_label'),('brand_or_organization','brand_or_operator_key','brand_or_operator_label')]:
        counts=sub.groupby([key,label]).size().rename('n').reset_index().sort_values(['n',key],ascending=[False,True]); share=counts.n/len(sub); counts['share_pct']=share*100; counts['unit']=unit;counts['scope']=scope;counts['model']=model;counts=counts.rename(columns={key:'group_key',label:'group_label'});rankings.append(counts)
        stats.append({'unit':unit,'scope':scope,'model':model,'n':len(sub),'groups':len(counts),'HHI_10000':round(10000*(share**2).sum(),2),'CR3_pct':round(100*share.head(3).sum(),2),'CR5_pct':round(100*share.head(5).sum(),2),'CR10_pct':round(100*share.head(10).sum(),2)})
    stat=pd.DataFrame(stats); rank=pd.concat(rankings,ignore_index=True)
    def write(df,name):df.to_csv(out/name,index=False,encoding='utf-8-sig')
    write(d,'branches_clean.csv');write(s,'sites_all.csv');write(s[s.inside_mkad_approx],'sites_inside_mkad.csv');write(s[~s.inside_mkad_approx],'sites_outside_mkad.csv');write(pairs,'duplicate_candidates.csv');write(stat,'concentration.csv');write(rank,'market_groups.csv')
    (out/'mkad_approx.geojson').write_text(json.dumps({'type':'Feature','properties':{'source':'https://yandex.ru/blog/mapsapi/42306','approximate':True},'geometry':mapping(poly)},ensure_ascii=False),encoding='utf8')
    report={'branches':len(d),'sites':len(s),'collision_groups':int(s.coordinate_collision.sum()),'inside_branches':int(d.inside_mkad_approx.sum()),'inside_sites':int(s.inside_mkad_approx.sum()),'outside_sites':int((~s.inside_mkad_approx).sum()),'border_sites':int(s.near_mkad_250m.sum()),'inside_border_sites':int((s.near_mkad_250m&s.inside_mkad_approx).sum()),'outside_border_sites':int((s.near_mkad_250m&~s.inside_mkad_approx).sum()),'duplicate_candidate_pairs':len(pairs),'near_pairs_noncollision':int(pairs.status.eq('review_no_merge').sum()),'automatic_branches':int(d.is_automatic.eq('True').sum()),'robot_named_branches':int(d.robot_name_flag.sum()),'nearest_inside_to_all_median_m':float(s.loc[s.inside_mkad_approx,'nearest_site_m'].median()),'nearest_all_median_m':float(s.nearest_site_m.median()),'confirmed_relevance_branches':int(d.data_relevance.eq('Данные актуальны').sum()),'api_requests':0}
    (out/'quality_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False,indent=2));print(stat.to_string(index=False));print(rank.query("unit=='coordinate_sites' and scope=='inside_mkad_approx' and model=='organization'").head(10).to_string(index=False));print(rank.query("unit=='coordinate_sites' and scope=='inside_mkad_approx' and model=='brand_or_organization'").head(10).to_string(index=False))
if __name__=='__main__':main()
