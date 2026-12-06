"""Audiobookshelf push, OPDS browsing/import and connection settings, against fake local servers.
Run from test/: python -m unittest test_integrations"""
import base64
import cgi
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vibetome.integrations import audiobookshelf as absmod, opds
from vibetome.web import settings as cfg

FIXTURES = Path(__file__).parent / 'fixtures'
sys.path.insert(0, str(FIXTURES))
from build_fixture_epub import build  # noqa: E402

KEY = 'secret-key'


def serve(handler):
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_address[1]}'


class FakeABS(BaseHTTPRequestHandler):
    uploads = []        # (fields, {name: bytes})
    existing = set()    # folders already in the library
    can_scan = False
    log_message = lambda *a: None

    def _auth(self):
        if self.headers.get('Authorization') != f'Bearer {KEY}':
            self.send_response(401)
            self.end_headers()
            return False
        return True

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self._auth():
            return
        if self.path == '/abs/api/me':
            self._json({'username': 'vibe', 'type': 'user', 'permissions': {'upload': True, 'update': False}})
        elif self.path == '/abs/api/libraries':
            self._json({'libraries': [
                {'id': 'lib1', 'name': 'VibeTome', 'mediaType': 'book', 'folders': [{'id': 'fol1', 'fullPath': '/vt'}]},
                {'id': 'pod', 'name': 'Podcasts', 'mediaType': 'podcast', 'folders': []}]})
        else:
            self._json({}, 404)

    def do_POST(self):
        if not self._auth():
            return
        if self.path == '/abs/api/upload':
            length = int(self.headers['Content-Length'])
            body = self.rfile.read(length)
            form = cgi.FieldStorage(fp=io.BytesIO(body), headers=self.headers,
                                    environ={'REQUEST_METHOD': 'POST', 'CONTENT_LENGTH': str(length)})
            fields = {k: form[k].value for k in form.keys() if not form[k].filename}
            files = {form[k].filename: form[k].value for k in form.keys() if form[k].filename}
            folder = (fields.get('author'), fields.get('series'), fields['title'])
            if folder in self.existing and fields.get('overwrite') != 'true':
                self.send_response(409)
                self.end_headers()
                return
            self.existing.add(folder)
            self.uploads.append((fields, files))
            self.send_response(200)
            self.end_headers()
        elif self.path == '/abs/api/libraries/lib1/scan':
            self.send_response(200 if self.can_scan else 403)
            self.end_headers()
        else:
            self._json({}, 404)


class AbsClientTest(unittest.TestCase):
    def setUp(self):
        FakeABS.uploads, FakeABS.existing = [], set()
        self.server, url = serve(FakeABS)
        self.url = url + '/abs/'

    def tearDown(self):
        self.server.shutdown()

    def test_me_libraries_upload_conflict_scan(self):
        c = absmod.Audiobookshelf(self.url, KEY)
        self.assertEqual(c.me(), {'username': 'vibe', 'type': 'user', 'can_upload': True, 'can_replace': False})
        self.assertEqual(c.libraries(), [{'id': 'lib1', 'name': 'VibeTome', 'folders': [{'id': 'fol1', 'path': '/vt'}]}])
        tmp = Path(tempfile.mkdtemp())
        (tmp / 'a.m4b').write_bytes(b'\x00audio' * 50000)
        seen = []
        c.upload('lib1', 'fol1', 'Alice of Oz', [('Alice of Oz.m4b', tmp / 'a.m4b')], author='T. Sullivan',
                 series='Oz', on_progress=lambda s, t: seen.append((s, t)))
        fields, files = FakeABS.uploads[0]
        self.assertEqual(fields, {'title': 'Alice of Oz', 'library': 'lib1', 'folder': 'fol1',
                                  'author': 'T. Sullivan', 'series': 'Oz'})
        self.assertEqual(files['Alice of Oz.m4b'], (tmp / 'a.m4b').read_bytes())
        self.assertEqual(seen[-1][0], (tmp / 'a.m4b').stat().st_size)
        with self.assertRaises(absmod.ABSConflict):
            c.upload('lib1', 'fol1', 'Alice of Oz', [('Alice of Oz.m4b', tmp / 'a.m4b')], author='T. Sullivan', series='Oz')
        c.upload('lib1', 'fol1', 'Alice of Oz', [('Alice of Oz.m4b', tmp / 'a.m4b')], author='T. Sullivan', series='Oz',
                 overwrite=True)
        self.assertEqual(FakeABS.uploads[-1][0]['overwrite'], 'true')
        self.assertFalse(c.scan('lib1'))  # not allowed: reported, not raised
        FakeABS.can_scan = True
        self.assertTrue(c.scan('lib1'))
        FakeABS.can_scan = False

    def test_bad_key_and_url(self):
        with self.assertRaises(absmod.ABSError):
            absmod.Audiobookshelf(self.url, 'wrong').me()
        with self.assertRaises(absmod.ABSError):
            absmod.Audiobookshelf('ftp://x', KEY)
        with self.assertRaises(absmod.ABSError):
            absmod.Audiobookshelf('http://127.0.0.1:9', KEY).me()  # nothing listening

    def test_safe_name(self):
        self.assertEqual(absmod.safe_name('Alice: of/Oz?'), 'Alice of Oz')
        self.assertEqual(absmod.safe_name('...'), 'book')

    def test_jobstore_send(self):
        from vibetome.web.jobs import JobStore, book_series
        tmp = Path(tempfile.mkdtemp())
        store = JobStore(tmp / 'data', ['cpu'], 'cpu')
        job = store.create_from_upload('story.epub', build(FIXTURES / 'emotion_story', tmp / 's.epub').read_bytes())
        jid = job['id']
        with self.assertRaises(ValueError):  # not configured
            store.send_to_abs(jid)
        cfg.update(tmp / 'data', {'abs': {'url': self.url, 'api_key': KEY, 'library_id': 'lib1', 'folder_id': 'fol1'}})
        with self.assertRaises(ValueError):  # not finished
            store.send_to_abs(jid)
        out = store.dir(jid) / 'out'
        out.mkdir()
        (out / 'book.m4b').write_bytes(b'm4b')
        (out / 'book_readalong.epub').write_bytes(b'PKepub')
        store.get(jid)['state'] = 'done'
        self.assertIsNone(book_series(store.dir(jid) / 'book.epub'))

        def wait():
            for _ in range(100):
                if store.get(jid)['abs']['state'] != 'uploading':
                    return store.get(jid)['abs']
                time.sleep(0.05)
            self.fail('upload did not finish')
        store.send_to_abs(jid, include_epub=True)
        st = wait()
        self.assertEqual(st['state'], 'done', st)
        title = store.get(jid)['title']
        self.assertEqual(sorted(FakeABS.uploads[-1][1]), sorted([f'{absmod.safe_name(title)}.m4b', f'{absmod.safe_name(title)}.epub']))
        self.assertIn('scans the library', st['message'])
        store.send_to_abs(jid)
        self.assertEqual(wait()['state'], 'conflict')
        store.send_to_abs(jid, overwrite=True)
        self.assertEqual(wait()['state'], 'done')
        self.assertEqual(len(FakeABS.uploads[-1][1]), 1)  # include_epub defaults to the setting (off)


ATOM = 'xmlns="http://www.w3.org/2005/Atom"'


def feed(*entries, links=''):
    return f'<?xml version="1.0"?><feed {ATOM}><title>Calibre</title>{links}{"".join(entries)}</feed>'.encode()


class FakeOPDS(BaseHTTPRequestHandler):
    log_message = lambda *a: None
    epub = b''

    def do_GET(self):
        expected = 'Basic ' + base64.b64encode(b'reader:pw').decode()
        if self.headers.get('Authorization') != expected:
            self.send_response(401)
            self.send_header('WWW-Authenticate', 'Basic realm="calibre"')
            self.end_headers()
            return
        routes = {
            '/opds': feed(
                f'<entry><title>By Author</title><link rel="subsection" type="application/atom+xml;profile=opds-catalog" href="/opds/authors"/></entry>',
                f'<entry><title>Elsewhere</title><link rel="subsection" type="application/atom+xml" href="http://evil.example/feed"/></entry>',
                links='<link rel="search" type="application/opensearchdescription+xml" href="/opds/search.xml"/>'),
            '/opds/authors': feed(
                '<entry><title>Alice of Oz</title><author><name>Terence Sullivan</name></author>'
                '<summary>A novel.</summary>'
                '<link rel="http://opds-spec.org/acquisition" type="application/epub+zip" href="/get/epub/1"/>'
                '<link rel="http://opds-spec.org/acquisition" type="application/pdf" href="/get/pdf/1"/>'
                '<link rel="http://opds-spec.org/image/thumbnail" type="image/jpeg" href="/thumb/1"/></entry>'
                '<entry><title>Only PDF</title><link rel="http://opds-spec.org/acquisition" type="application/pdf" href="/get/pdf/2"/></entry>',
                links='<link rel="next" type="application/atom+xml" href="/opds/authors?page=2"/>'),
            '/opds/search.xml': (b'<?xml version="1.0"?><OpenSearchDescription xmlns="http://a9.com/-/spec/opensearch/1.1/">'
                                 b'<Url type="application/atom+xml" template="/opds/search?q={searchTerms}"/></OpenSearchDescription>'),
            '/opds/search?q=alice': feed('<entry><title>Alice of Oz</title>'
                                         '<link rel="http://opds-spec.org/acquisition" type="application/epub+zip" href="/get/epub/1"/></entry>'),
        }
        if self.path == '/get/epub/1':
            body, ctype = self.epub, 'application/epub+zip'
            extra = {'Content-Disposition': 'attachment; filename="Alice of Oz - Terence Sullivan.epub"'}
        elif self.path == '/thumb/1':
            body, ctype, extra = b'\xff\xd8jpeg', 'image/jpeg', {}
        elif self.path == '/get/redirect':
            self.send_response(302)
            self.send_header('Location', 'http://evil.example/x.epub')
            self.end_headers()
            return
        elif self.path in routes:
            body, ctype, extra = routes[self.path], 'application/atom+xml', {}
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)


class OpdsTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        FakeOPDS.epub = build(FIXTURES / 'emotion_story', tmp / 's.epub').read_bytes()
        self.server, self.base = serve(FakeOPDS)
        self.client = opds.OPDS(self.base + '/opds', 'reader', 'pw')

    def tearDown(self):
        self.server.shutdown()

    def test_browse_search_download(self):
        root = self.client.feed()
        self.assertEqual(root['entries'][0]['nav'], self.base + '/opds/authors')
        self.assertEqual(root['search'], self.base + '/opds/search.xml')
        books = self.client.feed(root['entries'][0]['nav'])
        alice, pdf = books['entries']
        self.assertEqual((alice['title'], alice['authors'], alice['summary']), ('Alice of Oz', ['Terence Sullivan'], 'A novel.'))
        self.assertEqual(alice['epub'], self.base + '/get/epub/1')
        self.assertEqual(alice['image'], self.base + '/thumb/1')
        self.assertIsNone(pdf['epub'])
        self.assertEqual(pdf['formats'], ['application/pdf'])
        self.assertEqual(books['next'], self.base + '/opds/authors?page=2')
        self.assertEqual(self.client.search('alice')['entries'][0]['epub'], self.base + '/get/epub/1')
        name, data = self.client.download(alice['epub'], 50 << 20)
        self.assertEqual(name, 'Alice of Oz - Terence Sullivan.epub')
        self.assertEqual(data, FakeOPDS.epub)
        with self.assertRaises(opds.OPDSError):
            self.client.download(alice['epub'], 100)  # too large

    def test_stays_on_the_catalog_server(self):
        with self.assertRaises(opds.OPDSError):
            self.client.feed('http://evil.example/feed')
        with self.assertRaises(opds.OPDSError):
            self.client.fetch(self.base + '/get/redirect')
        with self.assertRaises(opds.OPDSError):
            self.client.download(self.base + '/thumb/1', 1 << 20)  # not an EPUB

    def test_login_required(self):
        with self.assertRaises(opds.OPDSError) as e:
            opds.OPDS(self.base + '/opds').feed()
        self.assertIn('login', str(e.exception))


class SettingsTest(unittest.TestCase):
    def test_secrets_are_masked_and_kept(self):
        d = Path(tempfile.mkdtemp())
        cfg.update(d, {'abs': {'url': 'http://abs:13378/', 'api_key': 'k1', 'library_id': 'L'},
                       'opds': {'url': 'http://c/opds', 'password': 'p'}, 'evil': {'x': 1}})
        self.assertEqual(oct(cfg.path(d).stat().st_mode & 0o777), '0o600')
        pub = cfg.public(cfg.load(d))
        self.assertNotIn('api_key', pub['abs'])
        self.assertTrue(pub['abs']['api_key_set'])
        self.assertEqual(pub['abs']['url'], 'http://abs:13378')
        cfg.update(d, {'abs': {'api_key': None, 'url': 'http://abs2'}})  # None keeps the key
        self.assertEqual(cfg.load(d)['abs']['api_key'], 'k1')
        cfg.update(d, {'abs': {'api_key': ''}})  # "" clears it
        self.assertFalse(cfg.public(cfg.load(d))['abs']['api_key_set'])
        self.assertNotIn('evil', cfg.load(d))


class RoutesTest(unittest.TestCase):
    """Every API route the browser calls exists (a large edit once dropped one)."""

    def test_routes(self):
        from vibetome.web.app import app
        have = {(m, r.path) for r in app.routes for m in getattr(r, 'methods', None) or ()}
        for method, path in [
                ('GET', '/api/info'), ('GET', '/api/jobs'), ('POST', '/api/jobs'), ('GET', '/api/jobs/{job_id}'),
                ('POST', '/api/jobs/{job_id}/start'), ('POST', '/api/jobs/{job_id}/cancel'), ('POST', '/api/preview'),
                ('POST', '/api/jobs/{job_id}/free-space'), ('GET', '/api/jobs/{job_id}/cast'),
                ('PUT', '/api/jobs/{job_id}/cast'), ('POST', '/api/jobs/{job_id}/cast/suggest'),
                ('POST', '/api/jobs/{job_id}/cast/describe'), ('POST', '/api/jobs/{job_id}/cast/preview'),
                ('GET', '/api/jobs/{job_id}/chapters/{chapter_index}/text'),
                ('GET', '/api/jobs/{job_id}/chapters/{chapter_index}/annotations'),
                ('GET', '/api/settings'), ('PUT', '/api/settings'), ('POST', '/api/integrations/abs/test'),
                ('POST', '/api/jobs/{job_id}/abs'), ('GET', '/api/opds/feed'), ('GET', '/api/opds/search'),
                ('GET', '/api/opds/image'), ('POST', '/api/opds/import')]:
            self.assertIn((method, path), have)


class ReadalongBitrateTest(unittest.TestCase):
    def test_bitrate_is_validated(self):
        from vibetome import readalong as ra
        self.assertEqual(ra.DEFAULT_AUDIO_BITRATE, '48k')
        with self.assertRaises(ValueError):
            ra._encode_m4a('x.wav', 'y.m4a', '320k')


if __name__ == '__main__':
    unittest.main()
