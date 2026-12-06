"""OPDS 1.x catalog client (Calibre's content server, Calibre-Web, Calibre-Web-Automated, Kavita, …).

Browses navigation and acquisition feeds, follows OpenSearch for search, and downloads EPUBs.
Only URLs on the configured server (same scheme, host and port) are fetched, so a feed can't make
VibeTome request other hosts. HTTP Basic and Digest auth are both supported (Calibre's server
defaults to Digest). Standard library only; XML is parsed without entity expansion.
"""
import re
import urllib.error
import urllib.parse
import urllib.request
from xml.etree import ElementTree as ET

NS = {'atom': 'http://www.w3.org/2005/Atom', 'dc': 'http://purl.org/dc/terms/',
      'os': 'http://a9.com/-/spec/opensearch/1.1/', 'opds': 'http://opds-spec.org/2010/catalog'}
ACQUISITION = 'http://opds-spec.org/acquisition'
IMAGE_RELS = ('http://opds-spec.org/image/thumbnail', 'http://opds-spec.org/thumbnail',
              'http://opds-spec.org/image', 'http://opds-spec.org/cover', 'x-stanza-cover-image-thumbnail',
              'x-stanza-cover-image')
EPUB = 'application/epub+zip'


class OPDSError(Exception):
    pass


def _parse_xml(data):
    if b'<!ENTITY' in data[:4096]:
        raise OPDSError('Refusing an XML document that declares entities')
    try:
        return ET.fromstring(data)
    except ET.ParseError as e:
        raise OPDSError(f'Not an OPDS (Atom XML) feed: {e}')


class OPDS:
    def __init__(self, url, username=None, password=None, timeout=30):
        if not url:
            raise OPDSError('Set the OPDS catalog URL first')
        self.root = url.strip()
        parts = urllib.parse.urlsplit(self.root)
        if parts.scheme not in ('http', 'https') or not parts.netloc:
            raise OPDSError(f'Not an http(s) URL: {url}')
        self.origin = (parts.scheme, parts.netloc.lower())
        self.timeout = timeout
        handlers = []
        if username:
            mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            mgr.add_password(None, f'{parts.scheme}://{parts.netloc}/', username, password or '')
            handlers += [urllib.request.HTTPBasicAuthHandler(mgr), urllib.request.HTTPDigestAuthHandler(mgr)]
        self.opener = urllib.request.build_opener(*handlers)

    def check_url(self, url):
        url = urllib.parse.urljoin(self.root, url or self.root)
        parts = urllib.parse.urlsplit(url)
        if (parts.scheme, parts.netloc.lower()) != self.origin:
            raise OPDSError('That link points to another server; only the configured catalog is followed')
        return url

    def fetch(self, url, max_bytes=8 << 20):
        """(bytes, content type, final URL, headers)."""
        url = self.check_url(url)
        req = urllib.request.Request(url, headers={'User-Agent': 'VibeTome OPDS client',
                                                   'Accept': 'application/atom+xml, application/xml, */*'})
        try:
            with self.opener.open(req, timeout=self.timeout) as resp:
                final = resp.geturl()
                self.check_url(final)  # a redirect must stay on the catalog server too
                data = resp.read(max_bytes + 1)
                if len(data) > max_bytes:
                    raise OPDSError(f'The file is larger than {max_bytes // (1 << 20)} MB')
                return data, resp.headers.get('Content-Type', ''), final, resp.headers
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise OPDSError('The catalog asked for a login (or refused the one in Connections)')
            raise OPDSError(f'The catalog answered {e.code} for {url}')
        except urllib.error.URLError as e:
            raise OPDSError(f'Could not reach the catalog: {e.reason}')

    def feed(self, url=None):
        """A parsed feed: {'title', 'url', 'entries', 'next', 'previous', 'up', 'start', 'search'}.
        Each entry: {'title', 'authors', 'summary', 'image', 'nav' (a feed URL, for navigation entries),
        'epub' (download URL, for books), 'formats'}."""
        data, _, final, _ = self.fetch(url)
        root = _parse_xml(data)
        if root.tag != f'{{{NS["atom"]}}}feed':
            raise OPDSError('Not an OPDS catalog feed (expected an Atom <feed>)')
        out = {'title': _text(root, 'atom:title') or 'Catalog', 'url': final, 'entries': []}
        for link in root.findall('atom:link', NS):
            rel, href, typ = link.get('rel', ''), link.get('href'), link.get('type', '')
            if not href:
                continue
            href = urllib.parse.urljoin(final, href)
            if rel in ('next', 'previous', 'prev', 'up', 'start'):
                out['previous' if rel == 'prev' else rel] = href
            elif rel == 'search':
                out['search'] = href if '{searchTerms}' in href else out.get('search') or href
        for e in root.findall('atom:entry', NS):
            out['entries'].append(self._entry(e, final))
        return out

    def _entry(self, e, base):
        item = {'title': _text(e, 'atom:title') or 'Untitled',
                'authors': [a for a in (_text(x, 'atom:name') for x in e.findall('atom:author', NS)) if a],
                'summary': re.sub(r'<[^>]+>', ' ', _text(e, 'atom:summary') or _text(e, 'atom:content') or '')[:400].strip(),
                'image': None, 'nav': None, 'epub': None, 'formats': []}
        for link in e.findall('atom:link', NS):
            rel, href, typ = link.get('rel', ''), link.get('href'), link.get('type', '')
            if not href:
                continue
            href = urllib.parse.urljoin(base, href)
            if rel.startswith(ACQUISITION):
                fmt = typ.split(';')[0].strip()
                item['formats'].append(fmt)
                if fmt == EPUB and not item['epub']:
                    item['epub'] = href
            elif rel in IMAGE_RELS:
                if not item['image'] or 'thumbnail' in rel:
                    item['image'] = href
            elif 'atom+xml' in typ or rel in ('subsection', 'http://opds-spec.org/sort/new', 'http://opds-spec.org/sort/popular'):
                item['nav'] = item['nav'] or href
        return item

    def search(self, query, feed_url=None):
        """Search through the feed's OpenSearch template. Returns a parsed feed."""
        f = self.feed(feed_url)
        template = f.get('search')
        if not template:
            raise OPDSError('This catalog does not offer search')
        if '{searchTerms}' not in template:  # an OpenSearch description document
            data, _, final, _ = self.fetch(template)
            desc = _parse_xml(data)
            urls = desc.findall('os:Url', NS) or desc.findall('{*}Url')
            pick = next((u for u in urls if 'atom' in (u.get('type') or '')), urls[0] if urls else None)
            if pick is None or not pick.get('template'):
                raise OPDSError('The catalog search description has no URL template')
            template = urllib.parse.urljoin(final, pick.get('template'))
        url = re.sub(r'\{searchTerms\??\}', urllib.parse.quote(query), template)
        url = re.sub(r'\{[^}]+\?\}', '', url)  # drop optional parameters we don't fill
        return self.feed(url)

    def download(self, url, max_bytes):
        """(file name, bytes) for an EPUB acquisition link."""
        data, ctype, final, headers = self.fetch(url, max_bytes=max_bytes)
        if not data.startswith(b'PK'):
            raise OPDSError(f'The download is not an EPUB ({ctype or "unknown type"})')
        name = None
        disp = headers.get('Content-Disposition', '')
        m = re.search(r"filename\*=UTF-8''([^;]+)", disp) or re.search(r'filename="?([^";]+)"?', disp)
        if m:
            name = urllib.parse.unquote(m.group(1)).strip()
        if not name:
            name = urllib.parse.unquote(urllib.parse.urlsplit(final).path.rsplit('/', 1)[-1]) or 'book.epub'
        if not name.lower().endswith('.epub'):
            name += '.epub'
        return name, data


def _text(el, path):
    x = el.find(path, NS)
    return (x.text or '').strip() if x is not None and x.text else ''
