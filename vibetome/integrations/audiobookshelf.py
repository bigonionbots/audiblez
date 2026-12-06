"""Audiobookshelf client: push a finished book into a library.

Uses Audiobookshelf's own upload endpoint (POST /api/upload, as its web "Upload" page does), which
writes the files to <library folder>/<author>/<series>/<title>/, then asks for a library scan so the
item shows up even when the folder watcher is off. Authentication is an API key (Settings → API
Keys) or a user token, sent as a Bearer token; the user needs the upload permission, and replacing
an existing upload also needs update and delete. Standard library only.
"""
import http.client
import json
import mimetypes
import secrets
import urllib.parse
from pathlib import Path


class ABSError(Exception):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class ABSConflict(ABSError):
    """The book's folder (or one of its files) already exists in the library."""


class Audiobookshelf:
    def __init__(self, url, api_key, timeout=60):
        if not url or not api_key:
            raise ABSError('Set the Audiobookshelf URL and API key first')
        parts = urllib.parse.urlsplit(url.strip())
        if parts.scheme not in ('http', 'https') or not parts.netloc:
            raise ABSError(f'Not an http(s) URL: {url}')
        self.scheme, self.netloc = parts.scheme, parts.netloc
        self.base = parts.path.rstrip('/')  # Audiobookshelf can live under a path behind a proxy
        self.api_key = api_key.strip()
        self.timeout = timeout

    def _conn(self, timeout=None):
        cls = http.client.HTTPSConnection if self.scheme == 'https' else http.client.HTTPConnection
        return cls(self.netloc, timeout=timeout or self.timeout)

    def _headers(self, extra=None):
        return dict({'Authorization': f'Bearer {self.api_key}', 'Accept': 'application/json'}, **(extra or {}))

    def _request(self, method, path, body=None, content_type=None):
        conn = self._conn()
        try:
            headers = self._headers({'Content-Type': content_type} if content_type else None)
            conn.request(method, self.base + path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
        except OSError as e:
            raise ABSError(f'Could not reach Audiobookshelf at {self.scheme}://{self.netloc}{self.base}: {e}')
        finally:
            conn.close()
        if resp.status in (401, 403):
            raise ABSError('Audiobookshelf refused the API key (or it lacks permission)', resp.status)
        if resp.status >= 400:
            raise ABSError(f'Audiobookshelf answered {resp.status}: {data[:200].decode("utf-8", "replace")}', resp.status)
        return data

    def _json(self, method, path):
        data = self._request(method, path)
        try:
            return json.loads(data or b'{}')
        except json.JSONDecodeError:
            raise ABSError('Audiobookshelf sent something that is not JSON (is the URL right?)')

    def me(self):
        """{'username', 'type', 'can_upload', 'can_replace'} for the API key's user."""
        user = self._json('GET', '/api/me')
        perms = user.get('permissions') or {}
        admin = user.get('type') in ('admin', 'root')
        return {'username': user.get('username'), 'type': user.get('type'),
                'can_upload': admin or bool(perms.get('upload')),
                'can_replace': admin or (bool(perms.get('update')) and bool(perms.get('delete')))}

    def libraries(self):
        """Book libraries: [{'id', 'name', 'folders': [{'id', 'path'}]}]."""
        data = self._json('GET', '/api/libraries')
        libs = data.get('libraries', data) if isinstance(data, dict) else data
        out = []
        for lib in libs or []:
            if lib.get('mediaType', 'book') != 'book':
                continue
            out.append({'id': lib['id'], 'name': lib.get('name', lib['id']),
                        'folders': [{'id': f['id'], 'path': f.get('fullPath') or f.get('path') or f['id']}
                                    for f in lib.get('folders') or []]})
        return out

    def upload(self, library_id, folder_id, title, files, author=None, series=None, overwrite=False,
               on_progress=None):
        """files: [(file name, local path)]. Streams a multipart upload (the files can be large).
        Raises ABSConflict when the book is already there and overwrite is False."""
        boundary = 'vibetome' + secrets.token_hex(12)
        fields = {'title': title, 'library': library_id, 'folder': folder_id}
        if author:
            fields['author'] = author
        if series:
            fields['series'] = series
        if overwrite:
            fields['overwrite'] = 'true'
        head = b''.join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n'.encode() + str(v).encode('utf-8') + b'\r\n'
            for k, v in fields.items())
        parts = []
        for i, (name, path) in enumerate(files):
            ctype = mimetypes.guess_type(name)[0] or 'application/octet-stream'
            safe = name.replace('"', "'").replace('\r', ' ').replace('\n', ' ')
            parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{i}"; filename="{safe}"\r\n'
                          f'Content-Type: {ctype}\r\n\r\n'.encode('utf-8'), Path(path)))
        tail = f'--{boundary}--\r\n'.encode()
        total = len(head) + sum(len(h) + p.stat().st_size + 2 for h, p in parts) + len(tail)
        conn = self._conn(timeout=max(self.timeout, 600))
        sent = 0
        try:
            conn.putrequest('POST', self.base + '/api/upload')
            for k, v in self._headers({'Content-Type': f'multipart/form-data; boundary={boundary}',
                                       'Content-Length': str(total)}).items():
                conn.putheader(k, v)
            conn.endheaders()
            conn.send(head)
            for header, path in parts:
                conn.send(header)
                with open(path, 'rb') as f:
                    while chunk := f.read(1 << 20):
                        conn.send(chunk)
                        sent += len(chunk)
                        if on_progress:
                            on_progress(sent, total)
                conn.send(b'\r\n')
            conn.send(tail)
            resp = conn.getresponse()
            data = resp.read()
        except OSError as e:
            raise ABSError(f'Upload to Audiobookshelf failed: {e}')
        finally:
            conn.close()
        text = data[:300].decode('utf-8', 'replace')
        if resp.status == 409:
            raise ABSConflict('This book is already in that Audiobookshelf library', 409)
        if resp.status in (401, 403):
            raise ABSError('Audiobookshelf refused the upload: the API key needs the upload permission'
                           + (' (and update + delete to replace a book)' if overwrite else ''), resp.status)
        if resp.status >= 400:
            raise ABSError(f'Audiobookshelf answered {resp.status}: {text}', resp.status)

    def scan(self, library_id):
        """Ask for a library scan. Returns False when the key isn't allowed to (admins only); the
        folder watcher, if on, picks the upload up anyway."""
        try:
            self._request('POST', f'/api/libraries/{urllib.parse.quote(library_id)}/scan')
            return True
        except ABSError as e:
            if e.status in (401, 403):
                return False
            raise


def safe_name(text, fallback='book'):
    """A file name Audiobookshelf (and file systems) accept."""
    keep = ''.join(ch if ch.isalnum() or ch in " .,'-_()&!" else ' ' for ch in (text or ''))
    return ' '.join(keep.split())[:150].strip(' .') or fallback

