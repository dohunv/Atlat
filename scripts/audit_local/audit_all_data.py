"""Non-destructive data inventory and train-readiness audit for Vu Gia Thu Bon project.
Run: python audit_all_data.py --root C:\\ThucTap
This tool does NOT write inside input folders, and does NOT change source files.
"""
from __future__ import annotations
import argparse, csv, json, os, re, sys, hashlib, traceback
from pathlib import Path
from datetime import datetime

IGNORE_DIRS = {'.git', '.venv', 'venv', 'env', '__pycache__', '.ipynb_checkpoints', 'node_modules', 'site-packages'}
DATE_KEYS = ('datetime','timestamp','date','time','ngay','ngày','thoi_gian','thoigian','thời gian','timestep')
DATA_SUFFIXES = {'.csv','.txt','.xls','.xlsx','.nc','.nc4','.netcdf','.tif','.tiff','.h5','.hdf5','.hdf',
                 '.shp','.geojson','.json','.gpkg','.parquet','.grib','.grb','.asc','.zarr','.zip','.rar'}
MODEL_KEYS = {
 'river_network': ('hydroriver','hydrobasin','river','song','sông','edge_index','graph'),
 'dem': ('fabdem','dem','elevation','cao do','độ cao','dia hinh','địa hình'),
 'roughness_landcover': ('manning','roughness','nham','nhám','landcover','worldcover'),
 'rainfall': ('chirps','mswep','rain','mua','mưa','precip'),
 'hydropower': ('ho thuy dien','hồ thủy điện','hydropower','xaho','xa ho','xả hồ','vanhanh','vận hành','discharge'),
 'flood_target': ('flood','ngap','ngập','emsr','hec ras','hec-ras','depth','inundation'),
}

def load_module(name):
    try: return __import__(name)
    except Exception: return None

def classify(name):
    s=name.lower().replace('_',' ')
    return ', '.join(k for k,words in MODEL_KEYS.items() if any(w in s for w in words)) or 'unclassified'

def walk_files(root):
    for base, dirs, names in os.walk(root):
        kept=[]
        for dirname in dirs:
            p=Path(base)/dirname
            if dirname in IGNORE_DIRS: continue
            if dirname.lower().endswith('.gdb'):
                yield p, 'gdb_folder'
                continue
            kept.append(dirname)
        dirs[:]=kept
        for name in names:
            p=Path(base)/name
            if name.startswith('~$'): continue
            yield p, 'file'

def parse_dates(col):
    pd=load_module('pandas')
    if pd is None: return None
    series=col.dropna()
    if series.empty: return None
    try:
        dt=pd.to_datetime(series, errors='coerce', utc=True)
        if dt.notna().mean() < .45:
            dt=pd.to_datetime(series, errors='coerce', utc=True, dayfirst=True)
        if dt.notna().mean() < .45: return None
        return str(dt.min()), str(dt.max()), int(dt.notna().sum())
    except Exception:
        return None

def audit_table(df, rec, coverage, sample_only):
    pd=load_module('pandas')
    rec['rows_inspected']=len(df)
    rec['columns']=' | '.join(map(str,df.columns[:100]))
    rec['missing_cells_inspected']=int(df.isna().sum().sum())
    rec['sample_or_full']='SAMPLE only' if sample_only else 'FULL (tabular)'
    for col in df.columns:
        if any(k in str(col).lower() for k in DATE_KEYS):
            result=parse_dates(df[col])
            if result:
                mn,mx,n=result
                coverage.append(dict(path=rec['path'],column=str(col),first_observed=mn,
                                     last_observed=mx,parsed_rows=n,
                                     method=rec['sample_or_full'],
                                     note='Date interpretation may require checking time zone and source format'))

def audit_csv(path, rec, coverage):
    pd=load_module('pandas')
    if pd is None: raise RuntimeError('Missing pandas')
    large=path.stat().st_size>30*1024**2
    frames=[]
    last=None
    for encoding in ('utf-8-sig','utf-8','cp1258','cp1252','latin1'):
        try:
            df=pd.read_csv(path, nrows=15000 if large else None, encoding=encoding, sep=None,
                           engine='python', on_bad_lines='skip')
            last=None; break
        except Exception as e: last=e
    if last: raise last
    audit_table(df, rec, coverage, large)
    rec['encoding_used']=encoding

def audit_excel(path, rec, coverage):
    pd=load_module('pandas')
    if pd is None: raise RuntimeError('Missing pandas')
    ef=pd.ExcelFile(path)
    rec['sheets']=' | '.join(ef.sheet_names[:30])
    rec['sample_or_full']='SAMPLE only (up to 5000 rows per sheet)'
    for sheet in ef.sheet_names[:5]:
        df=pd.read_excel(ef,sheet_name=sheet,nrows=5000)
        child=dict(rec)
        child['path']=rec['path']+' :: '+sheet
        audit_table(df, child, coverage, True)
        rec.setdefault('columns_by_sheet',{})[sheet]=child.get('columns','')
    rec['columns']=json.dumps(rec.get('columns_by_sheet',{}),ensure_ascii=False)

def audit_netcdf(path, rec, coverage):
    xr=load_module('xarray')
    if xr is None: raise RuntimeError('Missing xarray')
    with xr.open_dataset(path, decode_times=True) as ds:
        rec['columns']=' | '.join(list(ds.data_vars.keys()))
        rec['dims']=json.dumps({str(k):int(v) for k,v in ds.sizes.items()})
        for key in ds.coords:
            if any(t in key.lower() for t in DATE_KEYS):
                vals=ds.coords[key].values
                if getattr(vals,'size',0):
                    coverage.append(dict(path=rec['path'],column=key,first_observed=str(vals.min()),
                                         last_observed=str(vals.max()),parsed_rows=int(vals.size),
                                         method='FULL temporal coordinate',note='Check calendar and UTC/local time'))

def audit_raster(path, rec):
    rasterio=load_module('rasterio')
    if rasterio is None: raise RuntimeError('Missing rasterio')
    with rasterio.open(path) as src:
        rec.update(crs=str(src.crs),spatial_bounds=str(tuple(src.bounds)),
                   dims=f'{src.width}x{src.height} bands={src.count}',
                   nodata=str(src.nodata),columns=' | '.join(str(v) for v in src.descriptions if v))

def audit_hdf(path, rec, coverage):
    h5py=load_module('h5py')
    if h5py is None: raise RuntimeError('Missing h5py')
    findings=[]
    with h5py.File(path,'r') as f:
        def visitor(name,obj):
            if len(findings)>=200: return
            if isinstance(obj,h5py.Dataset):
                findings.append({'path':name,'shape':str(obj.shape),'dtype':str(obj.dtype)})
        f.visititems(visitor)
    rec['columns']=' | '.join(x['path'] for x in findings[:100])
    rec['dims']=json.dumps(findings[:50],ensure_ascii=False)
    rec['sample_or_full']='Metadata only; HDF5 time values not automatically validated'

def audit_gdb(path, rec):
    pyogrio=load_module('pyogrio')
    if pyogrio is None:
        rec['note']='Install pyogrio to inspect GDB layers; database intact'
        return
    layers=pyogrio.list_layers(path)
    rec['columns']=' | '.join(str(x[0]) for x in layers[:30])
    descriptions=[]
    for name,geom in layers[:6]:
        try:
            info=pyogrio.read_info(path,layer=name)
            descriptions.append({'layer':name,'features':info.get('features'),
                                 'crs':str(info.get('crs')),'bounds':str(info.get('total_bounds')),
                                 'fields':list(map(str,info.get('fields',[])))[:60]})
        except Exception as e:
            descriptions.append({'layer':name,'error':str(e)[:300]})
    rec['dims']=json.dumps(descriptions,ensure_ascii=False)

def audit_geovector(path,rec):
    pyogrio=load_module('pyogrio')
    if pyogrio is None: raise RuntimeError('Missing pyogrio')
    info=pyogrio.read_info(path)
    rec['columns']=' | '.join(map(str,info.get('fields',[])[:100]))
    rec['dims']=str(info.get('features'))
    rec['crs']=str(info.get('crs'))
    rec['spatial_bounds']=str(info.get('total_bounds'))

def audit_parquet(path, rec, coverage):
    pd=load_module('pandas')
    if pd is None: raise RuntimeError('Missing pandas')
    df=pd.read_parquet(path)
    audit_table(df.iloc[:15000],rec,coverage,len(df)>15000)
    rec['total_rows']=len(df)

def audit_source_code(root):
    items=[]
    for p, typ in walk_files(root):
        if typ!='file' or p.suffix.lower() not in {'.py','.ipynb'}: continue
        try:
            if p.stat().st_size>8*1024**2: continue
            text=p.read_text(encoding='utf-8',errors='replace')
            if p.suffix=='.ipynb':
                nb=json.loads(text)
                text='\n'.join(''.join(c.get('source',[])) for c in nb.get('cells',[]) if c.get('cell_type')=='code')
            for line_no,line in enumerate(text.splitlines(),1):
                if ('read_csv' in line or 'read_excel' in line or 'read_file' in line or 'open_dataset' in line
                    or 'rasterio.open' in line or 'read_parquet' in line or 'read_hdf' in line or 'read_raster' in line
                    or 'read_data' in line):
                    items.append(dict(path=str(p.relative_to(root)),line=line_no,code=line.strip()[:280]))
        except Exception: continue
    return items[:2000]

def save_csv(path, rows, headers):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=headers,extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',default=str(Path(__file__).resolve().parents[2]),help='Root folder containing data/ notebooks/ scripts/')
    p.add_argument('--out',default=None,help='Output folder; defaults to C:\\ThucTap_AUDIT_YYYYMMDD_HHMMSS')
    args=p.parse_args()
    root=Path(args.root).expanduser().resolve()
    if not root.is_dir(): raise SystemExit(f'ERROR: Folder does not exist: {root}')
    out=Path(args.out) if args.out else root.parent/('ThucTap_AUDIT_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=True)
    rows=[]; coverage=[]; errors=[]
    print('Auditing:',root,flush=True)
    for i,(path,kind) in enumerate(walk_files(root),1):
        if not path.exists(): continue
        try:
            relative=str(path.relative_to(root))
            st=path.stat()
            rec=dict(path=relative,type='FileGDB' if kind=='gdb_folder' else path.suffix.lower(),
                     size_mb=round(st.st_size/1024**2,3) if kind=='file' else None,
                     role_candidate=classify(relative),columns='',first_observed='',last_observed='',
                     dims='',crs='',spatial_bounds='',nodata='',missing_cells_inspected='',
                     sample_or_full='',status='OK',note='')
            if kind=='gdb_folder': audit_gdb(path,rec)
            elif path.suffix.lower() in {'.csv'}: audit_csv(path,rec,coverage)
            elif path.suffix.lower() in {'.xls','.xlsx'}: audit_excel(path,rec,coverage)
            elif path.suffix.lower() in {'.nc','.nc4','.netcdf'}: audit_netcdf(path,rec,coverage)
            elif path.suffix.lower() in {'.tif','.tiff'}: audit_raster(path,rec)
            elif path.suffix.lower() in {'.h5','.hdf5','.hdf'}: audit_hdf(path,rec,coverage)
            elif path.suffix.lower() in {'.shp','.gpkg','.geojson'}: audit_geovector(path,rec)
            elif path.suffix.lower() in {'.parquet'}: audit_parquet(path,rec,coverage)
            else: rec['status']='Listed only'
            rows.append(rec)
        except Exception as exc:
            msg=f'{type(exc).__name__}: {str(exc)[:300]}'
            errors.append(dict(path=str(path.relative_to(root)),error=msg))
            rows.append(dict(path=str(path.relative_to(root)),type=path.suffix.lower(),
                             size_mb=round(path.stat().st_size/1024**2,3),role_candidate=classify(str(path)),
                             status='UNREADABLE/REQUIRES LIBRARY',note=msg))
        if i%100==0: print('Scanned',i,'files',flush=True)
    code_refs=audit_source_code(root)
    save_csv(out/'01_file_inventory.csv',rows,['path','type','size_mb','role_candidate','columns',
      'dims','crs','spatial_bounds','nodata','missing_cells_inspected','sample_or_full','status','note'])
    save_csv(out/'02_time_coverage.csv',coverage,['path','column','first_observed','last_observed','parsed_rows','method','note'])
    save_csv(out/'03_read_errors.csv',errors,['path','error'])
    save_csv(out/'04_code_read_references.csv',code_refs,['path','line','code'])
    known={k:[r['path'] for r in rows if k in r.get('role_candidate','').split(', ')] for k in MODEL_KEYS}
    notes=[]
    for k,paths in known.items():
        notes.append(f"- **{k}:** {len(paths)} candidate files or folders (names only; not scientific validation)")
    report=f'''# DATA AUDIT — Vu Gia Thu Bon / GNN + TFT\n\nRun: {datetime.now().isoformat(timespec='seconds')}\nRoot: `{root}`\nFiles or GDB folders inspected: {len(rows)}\nRead errors or missing optional libraries: {len(errors)}\n\n## Candidate groups by filename\n{chr(10).join(notes)}\n\n## Interpretation\n- Time bounds in `02_time_coverage.csv` are **not** proof of continuous temporal coverage.\n- Date parsing may need confirmation of timezone (UTC vs Asia/Bangkok) and day/month format.\n- Excel coverage is sampled (at most 5 sheets and 5000 rows per sheet). CSV larger than 30 MiB is sampled.\n- Geodatabase/GIS geometries are inventory only, not a watershed or reservoir topology validation.\n- HEC-RAS HDF5 structures are inventoried; hydrograph/depth labels are **not yet verified**.\n- No training leakage, raster alignment, or GNN target availability is certified by this inventory.\n- The audit does **not modify source data**.\n\n## Files in this folder\n1. `01_file_inventory.csv`: file types, size, columns, CRS, shape.\n2. `02_time_coverage.csv`: dates detected for CSV/Excel/NetCDF.\n3. `03_read_errors.csv`: inaccessible files, missing Python libraries.\n4. `04_code_read_references.csv`: code lines that open input data.\n5. `00_README.md`: this report.\n\n## Demo target\n23/10/2025–27/10/2025 (Vietnam local time). To validate prediction you need one or more time-resolved ground-truth targets measured after the prediction origin, with explicit timestamps.\n'''
    (out/'00_README.md').write_text(report,encoding='utf-8')
    (out/'summary.json').write_text(json.dumps({'root':str(root),'files_seen':len(rows),'errors':len(errors),'candidates':known},ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nCOMPLETE. Reports:',out,flush=True)
    print('Files checked:',len(rows),' Errors:',len(errors),' Time columns:',len(coverage))
    return 0

if __name__=='__main__': sys.exit(main())
