"""Render a map from the cleaned coordinate-site dataset, no API calls."""
import argparse
import html
from pathlib import Path
import folium
import pandas as pd

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/processed/sites_all.csv')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/maps/sites_all.html')
    args = p.parse_args()
    d = pd.read_csv(args.input, dtype=str, keep_default_na=False)
    m = folium.Map(location=[55.75,37.60], zoom_start=10, tiles='OpenStreetMap', control_scale=True)
    layers = [folium.FeatureGroup(name='Самообслуживание: без признака автомата'), folium.FeatureGroup(name='Самообслуживание: есть признак автомата')]
    for layer in layers: layer.add_to(m)
    for row in d.to_dict('records'):
        mixed = row['is_automatic_any'].lower() == 'true'
        lines = [row['name'], row['address'], 'ID площадки: '+row['site_id'], 'Карточек: '+row['site_card_count'], 'Формат: '+('с признаком автомата' if mixed else 'без признака автомата'), 'Общая вместимость: '+(row['capacity_total'] or 'неизвестно'), 'Рейтинг: '+(row['rating'] or 'неизвестно')]
        color = '#d97706' if mixed else '#1764bb'
        folium.CircleMarker([float(row['lat']),float(row['lon'])], radius=4, color=color, fill=True, fill_opacity=.85, weight=1, tooltip=html.escape(row['name']), popup=folium.Popup('<br>'.join(html.escape(x) for x in lines if x),max_width=340)).add_to(layers[int(mixed)])
    folium.LayerControl().add_to(m)
    m.fit_bounds([[d.lat.astype(float).min(),d.lon.astype(float).min()],[d.lat.astype(float).max(),d.lon.astype(float).max()]])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    m.save(str(args.out))
    print(f'{len(d)} sites -> {args.out}')

if __name__ == '__main__': main()
