"""Read-only diagnosis for Vu Gia–Thu Bon dataset audit issues.

Usage: python audit_8_errors_and_targets.py --root C:\\ThucTap
Output: C:\\ThucTap_AUDIT_DEEP.json (or root sibling). No source files modified.
"""
import argparse
import json
from pathlib import Path
import datetime
import collections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(Path(__file__).resolve().parents[2]))
    a = ap.parse_args()
    root = Path(a.root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = [p for p in root.rglob('*') if p.is_file()]
    report = {'root': str(root), 'scanned_files': len(files),
              'xls': [], 'chirps_years': [], 'hydrologic_assets': {}, 'warnings': [],
              'time_created': datetime.datetime.now().isoformat()}
    for p in files:
        s = p.suffix.lower()
        if s == '.xls' and p.name.lower() == 'vanhanhthuydien.xls':
            with p.open('rb') as f:
                head = f.read(16)
            if head.startswith(bytes.fromhex('D0CF11E0A1B11AE1')):
                kind = 'OLE Compound File (legacy XLS candidate)'
            elif head.startswith(b'PK'):
                kind = 'ZIP container (XLSX/other Office candidate)'
            elif head.startswith((b'<', b'<!')):
                kind = 'HTML/XML mislabeled XLS candidate'
            else:
                kind = 'Unknown; inspect separately'
            report['xls'].append({'path': str(p.relative_to(root)), 'bytes': p.stat().st_size,
                                  'magic_hex': head.hex(' '), 'kind': kind})
        if s == '.nc' and p.name.startswith('chirps-v2.0.'):
            info = {'path': str(p.relative_to(root)), 'exists': p.is_file(), 'size': p.stat().st_size}
            try:
                import xarray as xr
                with xr.open_dataset(p, engine='netcdf4') as ds:
                    info['read_ok'] = True
                    info['dims'] = dict(ds.sizes)
                    info['variables'] = list(ds.data_vars)
                    if 'time' in ds.coords and ds.sizes.get('time', 0):
                        info['first_time'] = str(ds.time.values[0]); info['last_time'] = str(ds.time.values[-1])
            except Exception as exc:
                info['read_ok'] = False
                info['error'] = f'{type(exc).__name__}: {exc}'[:400]
            report['chirps_years'].append(info)
    for s in ('.hdf', '.h5', '.dss', '.gdb', '.gpkg', '.rasmap', '.p01', '.r01', '.g01'):
        if s == '.gdb':
            matches = [str(p.relative_to(root)) for p in root.rglob('*.gdb') if p.is_dir()]
        else:
            matches = [str(p.relative_to(root)) for p in files if p.suffix.lower() == s]
        report['hydrologic_assets'][s] = matches[:50]
    gz = [p for p in files if p.name == 'hydropower_clean_unresolved_flags_2024_2026.csv.gz']
    if gz:
        try:
            import pandas as pd
            hist = pd.read_csv(gz[0], compression='gzip')
            report['history_gz'] = {'rows': len(hist), 'columns': hist.columns.tolist(),
                                    'path': str(gz[0].relative_to(root))}
            for col in ['timestamp', 'DateTime']:
                if col in hist:
                    ts = pd.to_datetime(hist[col], errors='coerce')
                    target = pd.date_range('2025-10-23 00:00:00', '2025-10-27 23:00:00', freq='h')
                    naive = ts.dt.tz_localize(None) if ts.dt.tz is not None else ts
                    report['history_gz'][col] = {
                        'min': str(ts.min()), 'max': str(ts.max()),
                        'demo_distinct_hours': int(naive.dt.floor('h').isin(target).sum()),
                        'demo_unique_hours': int(naive[naive.dt.floor('h').isin(target)].dt.floor('h').nunique()),
                        'note': 'Counts do not prove four-reservoir completeness or resolve conflicting values.'}
        except Exception as exc:
            report['history_gz'] = {'error': repr(exc)}
    # Check CSV date formats by showing examples, without guessing timezone.
    scene = root / 'data' / 'processed' / 'pilot_2025' / 'satellite' / 'sentinel1_scene_catalog.csv'
    if scene.is_file():
        try:
            import pandas as pd
            d = pd.read_csv(scene)
            if 'time_ms' in d:
                real = pd.to_datetime(pd.to_numeric(d.time_ms, errors='coerce'), unit='ms', utc=True)
                report['s1_time_ms_fixed'] = {'earliest': str(real.min()), 'latest': str(real.max())}
        except Exception as exc:
            report['s1_time_ms_fixed_error'] = repr(exc)
    out = Path.home() / 'ThucTap_AUDIT_DEEP.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('DONE:', out)
    print('XLS files:', len(report['xls']))
    print('Multi-year CHIRPS:', len(report['chirps_years']))
    print('HEC-RAS output candidates HDF/H5:', sum(len(report['hydrologic_assets'][s]) for s in ('.hdf','.h5')))
    print('GDB folders:', len(report['hydrologic_assets']['.gdb']))

if __name__ == '__main__':
    main()
