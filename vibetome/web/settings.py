"""Connection settings kept in DATA_DIR/settings.json (owner-only file permissions).

    {"abs": {"url", "api_key", "library_id", "folder_id", "include_epub"},
     "opds": {"url", "username", "password"}}

public() never returns secrets, only whether they are set. In update(), a secret of None keeps
the stored one and "" clears it.
"""
import json
import os
from pathlib import Path

SECRETS = {'abs': ('api_key',), 'opds': ('password',)}
FIELDS = {'abs': ('url', 'api_key', 'library_id', 'folder_id', 'include_epub'),
          'opds': ('url', 'username', 'password')}


def path(data_dir):
    return Path(data_dir) / 'settings.json'


def load(data_dir):
    p = path(data_dir)
    data = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    return {k: dict(data.get(k) or {}) for k in FIELDS}


def save(data_dir, data):
    p = path(data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.json.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, p)


def public(data):
    out = {}
    for section, fields in FIELDS.items():
        cur = data.get(section) or {}
        out[section] = {f: cur.get(f) for f in fields if f not in SECRETS[section]}
        for secret in SECRETS[section]:
            out[section][f'{secret}_set'] = bool(cur.get(secret))
    return out


def update(data_dir, changes):
    data = load(data_dir)
    for section, values in (changes or {}).items():
        if section not in FIELDS or not isinstance(values, dict):
            continue
        cur = data[section]
        for field, value in values.items():
            if field not in FIELDS[section]:
                continue
            if field in SECRETS[section] and value is None:
                continue  # keep the stored secret
            if isinstance(value, str):
                value = value.strip()
            if field == 'url' and value:
                value = value.rstrip('/') if section == 'abs' else value
            cur[field] = value
    save(data_dir, data)
    return data
