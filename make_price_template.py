"""Create an empty tariff collection template; never overwrite filled observations."""
from pathlib import Path
import argparse
import pandas as pd
ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'data/processed/prices_template.csv')
    p.add_argument('--input',type=Path,default=ROOT/'data/processed/sites_all.csv')
    a = p.parse_args()
    d = pd.read_csv(a.input,dtype=str,keep_default_na=False)
    t = d[['site_id','name','address','lat','lon']].copy()
    for col in ['water_rub_per_min','foam_rub_per_min','wax_rub_per_min','osmosis_rub_per_min','basket_6min_rub','minimum_payment_rub','tariff_notes','source_url','date_observed','price_status']:
        t[col] = 'not_collected' if col=='price_status' else ''
    a.out.parent.mkdir(parents=True,exist_ok=True)
    t.to_csv(a.out,index=False,encoding='utf-8-sig',mode='x')
    print(f'{len(t)} empty tariff rows -> {a.out}')
if __name__=='__main__':main()
