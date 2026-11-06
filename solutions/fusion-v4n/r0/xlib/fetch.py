"""Download the three primary sources of the external reference library (MassBank-data release, GNPS library export, MSnLib Zenodo record) with a PROVENANCE.json each.

usage: python solutions/fusion-v4n/r0/xlib/fetch.py {massbank,gnps,msnlib} [--root data/external]

Each source goes into its own new directory data/external/<source>-<release or date>/. Files are written as bytes and
hashed; nothing downloaded is executed, imported or unpickled. PROVENANCE.json records URL, retrieval time, size,
sha256 (and the server's md5 where Zenodo gives one) and the licence statement with where it was read. A file already
present with the recorded size is not fetched again. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import policy  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
UA = {'User-Agent': 'casmi26-xlib-fetch/1.0 (research; contact via GitHub ilkeryasin8)'}

LICENCE = {
    'massbank': dict(statement='Licence per record in the record field LICENSE (CC BY, CC BY-SA, CC0, DL-DE BY, ...); '
                               'the build copies it into the column licence.',
                     where='MassBank record format, field LICENSE (https://github.com/MassBank/MassBank-web/blob/main/'
                           'Documentation/MassBankRecordFormat.md), read in every record file'),
    'gnps': dict(statement='"All GNPS Reference spectra contributed directly to GNPS by default will have the CC0 '
                           'license. Third party libraries imported may not conform to the CC BY license and should be '
                           'verified by users." Imports are not downloaded.',
                 where='GNPS documentation, section "License" of https://ccms-ucsd.github.io/GNPSDocumentation/batchupload/ '
                       'and https://ccms-ucsd.github.io/GNPSDocumentation/downloadlibraries/ (read 2026-11-06)'),
    'msnlib': dict(statement='CC BY 4.0 (Zenodo record licence field: cc-by-4.0); cite Brungs et al., Nat Methods 22, '
                             '2028-2031 (2025)',
                   where=f'Zenodo API {policy.MSNLIB_API}, metadata.license and description'),
}


def _get(url, timeout=120):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=timeout)


def download(url, dest, expect_size=None, tries=4):
    """Stream url to dest (via .part), return dict(url, path, size, sha256, retrieved, last_modified)."""
    if os.path.exists(dest) and expect_size is None:
        try:   # a file of an earlier run is reused only if its size equals the server's Content-Length
            req = urllib.request.Request(url, headers=UA, method='HEAD')
            with urllib.request.urlopen(req, timeout=120) as r:
                cl = r.headers.get('Content-Length')
            if cl and cl.isdigit() and int(cl) != os.path.getsize(dest):
                print(f'  {os.path.basename(dest)}: {os.path.getsize(dest)} bytes on disk, server {cl}: fetched again')
                os.remove(dest)
        except OSError as e:   # URLError and timeouts: keep the file, say so
            print(f'  {os.path.basename(dest)}: size check against the server failed ({e}); kept as is')
    if os.path.exists(dest) and (expect_size is None or os.path.getsize(dest) == expect_size):
        rec = dict(url=url, path=os.path.basename(dest), size=os.path.getsize(dest), sha256=sha256(dest),
                   retrieved=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(os.path.getmtime(dest))),
                   last_modified=None, note='fetched by an earlier run of this script; retrieved = file mtime')
        return rec
    for k in range(tries):
        try:
            h = hashlib.sha256()
            n = 0
            with _get(url, timeout=300) as r, open(dest + '.part', 'wb') as f:
                lm = r.headers.get('Last-Modified')
                cl = r.headers.get('Content-Length')
                if expect_size is None and cl and cl.isdigit():
                    expect_size = int(cl)
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    n += len(b)
            if expect_size is not None and n != expect_size:
                raise IOError(f'{url}: {n} bytes, expected {expect_size}')
            os.replace(dest + '.part', dest)
            return dict(url=url, path=os.path.basename(dest), size=n, sha256=h.hexdigest(),
                        retrieved=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), last_modified=lm)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise FileNotFoundError(url) from e
            print(f'  retry {k + 1}/{tries} {url}: {e}', flush=True)
            time.sleep(10 * (k + 1))
        except Exception as e:  # network errors: retry with back-off
            print(f'  retry {k + 1}/{tries} {url}: {e}', flush=True)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f'download failed: {url}')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def write_prov(d, source, release, files, extra=None):
    rec = dict(source=source, release=release, licence=LICENCE[source], files=files,
               written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               note='untrusted data: parsed as text by solutions/fusion-v4n/r0/xlib/build.py, never executed')
    if extra:
        rec.update(extra)
    with open(os.path.join(d, 'PROVENANCE.json'), 'w') as f:
        json.dump(rec, f, indent=1)


def gnps_catalogue(html: str):
    """The library_list JSON embedded in the GNPS2 library page (list of dicts with libraryname, type, jsonlink)."""
    m = re.search(r'library_list\s*:\s*(\[.*?\}\])', html, re.S)
    if not m:
        raise ValueError('library_list not found in the GNPS catalogue page')
    out = json.loads(m.group(1))
    exported = re.search(r'Date Last Libraries Fully Exported\s*-\s*([0-9-]+)', re.sub(r'<[^>]+>', ' ', html))
    return out, (exported.group(1) if exported else None)


def fetch_massbank(root):
    d = os.path.join(root, f'massbank-{policy.MASSBANK_TAG}')
    os.makedirs(d, exist_ok=True)
    f = download(policy.MASSBANK_ZIP, os.path.join(d, f'MassBank-data-{policy.MASSBANK_TAG}.zip'))
    write_prov(d, 'massbank', policy.MASSBANK_TAG, [f],
               dict(release_page=f'https://github.com/MassBank/MassBank-data/releases/tag/{policy.MASSBANK_TAG}',
                    what='source archive of the release tag (one text record per spectrum, contributor folders)'))
    return d


def fetch_gnps(root):
    with _get(policy.GNPS_CATALOGUE) as r:
        html = r.read().decode('utf-8', 'replace')
    libs, exported = gnps_catalogue(html)
    d = os.path.join(root, f'gnps-{exported or time.strftime("%Y-%m-%d")}')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'gnpslibrary.html'), 'w') as f:
        f.write(html)
    files, decisions = [], []
    for lib in libs:
        name, kind = lib['libraryname'], lib['type']
        keep, why = policy.gnps_decision(name, kind)
        dec = dict(library=name, type=kind, downloaded=keep, reason=why)
        decisions.append(dec)
        if not keep:
            continue
        url = policy.GNPS_BASE + '/' + name + '.json'
        print('gnps', name, flush=True)
        try:
            files.append(download(url, os.path.join(d, name + '.json')))
        except FileNotFoundError:
            dec.update(downloaded=False, reason='export_missing_404')
            print('  404, no export for', name, flush=True)
    write_prov(d, 'gnps', exported, files,
               dict(catalogue=policy.GNPS_CATALOGUE, catalogue_file='gnpslibrary.html',
                    catalogue_exported=exported, decisions=decisions))
    return d


def fetch_msnlib(root):
    with _get(policy.MSNLIB_API) as r:
        rec = json.loads(r.read().decode())
    date = rec['metadata']['publication_date']
    d = os.path.join(root, f'msnlib-zenodo{policy.MSNLIB_RECORD}-{date}')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'zenodo_record.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    files = []
    for fr in sorted(rec['files'], key=lambda x: x['key']):
        if not fr['key'].endswith('_ms2.mgf'):
            continue
        print('msnlib', fr['key'], flush=True)
        x = download(fr['links']['self'], os.path.join(d, fr['key']), expect_size=fr['size'])
        x['zenodo_checksum'] = fr.get('checksum')
        if (fr.get('checksum') or '').startswith('md5:'):
            h = hashlib.md5()
            with open(os.path.join(d, fr['key']), 'rb') as g:
                for b in iter(lambda: g.read(1 << 22), b''):
                    h.update(b)
            x['md5_ok'] = h.hexdigest() == fr['checksum'][4:]
        files.append(x)
    write_prov(d, 'msnlib', date, files,
               dict(record=f'https://zenodo.org/records/{policy.MSNLIB_RECORD}', license_field=rec['metadata']['license'],
                    what='the *_ms2.mgf files only (MS2 and pseudo-MS2; the MSn files and .json twins are not fetched)'))
    return d


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('source', choices=('massbank', 'gnps', 'msnlib'))
    ap.add_argument('--root', default=os.path.join(REPO, 'data', 'external'))
    a = ap.parse_args(argv)
    d = dict(massbank=fetch_massbank, gnps=fetch_gnps, msnlib=fetch_msnlib)[a.source](a.root)
    print('wrote', d)


if __name__ == '__main__':
    main()
