"""Serve the local DELTA project viewer without running model or repair code."""
from __future__ import annotations
import argparse
import ast
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
PROJECT = Path(__file__).resolve().parent.parent
WEB_ROOT = Path(__file__).resolve().parent
DIRECTORIES = (
    'input_files',
    'output_files',
    'gpt_input',
    'failure_files',
    'repairs',
    'repairs2',
)
RECORD_FILES = (
    'error_info.json',
    'fail_error_info.json',
    'failure_info.json',
)
PUBLIC_FILES = {
    '/': 'index.html',
    '/index.html': 'index.html',
    '/styles.css': 'styles.css',
    '/app.js': 'app.js',
}
def list_files(directory: str) -> list[dict]:
    """List only direct regular files in an explicitly allowed project directory."""
    if directory not in DIRECTORIES:
        return []
    path = PROJECT / directory
    if not path.is_dir():
        return []
    result = []
    for item in sorted(path.iterdir()):
        if item.name.startswith('.') or not item.is_file():
            continue
        if item.is_symlink():
            continue
        if item.suffix.lower() not in {'.h5', '.pkl', '.py'}:
            continue
        result.append({
            'name': item.name,
            'size': item.stat().st_size,
            'extension': item.suffix.lower(),
        })
    return result
def read_record(filename: str) -> dict:
    """Read an allowlisted error record, preserving absent files as empty records."""
    if filename not in RECORD_FILES:
        return {}
    path = PROJECT / filename
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        record = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(record, dict):
        return {}
    cleaned = {}
    for category, groups in record.items():
        if not isinstance(groups, dict):
            continue
        cleaned[category] = {}
        for key, group in groups.items():
            if not isinstance(group, dict):
                continue
            message = str(group.get('message', ''))
            # Strip ANSI display controls, never alter the original record file.
            import re
            message = re.sub(r'\x1b\[[0-9;]*m', '', message)
            models = group.get('models', [])
            cleaned[category][str(key)] = {
                'message': message,
                'models': [str(name) for name in models] if isinstance(models, list) else [],
            }
    return cleaned
def read_source(path: Path, limit: int = 100_000) -> str:
    """Read plain source text; never import or execute a generated Python module."""
    if not path.is_file() or path.is_symlink():
        return ''
    if path.stat().st_size > limit:
        return ''
    try:
        return path.read_text(encoding='utf-8')
    except (OSError, UnicodeError):
        return ''
def repair_scripts() -> list[dict]:
    scripts = []
    for directory in ('repairs', 'repairs2'):
        for file in list_files(directory):
            if file['extension'] != '.py':
                continue
            path = PROJECT / directory / file['name']
            text = read_source(path)
            scripts.append({
                'name': file['name'],
                'path': f"{directory}/{file['name']}",
                'directory': directory,
                'size': file['size'],
                'lines': len(text.splitlines()),
                'content': text,
            })
    return scripts
def project_snapshot() -> dict:
    """Assemble an observational snapshot instead of fabricating repair results."""
    return {
        'software': '基于大语言模型的深度学习库测试脚本自动修复系统',
        'version': 'V1.0',
        'project': PROJECT.name,
        'directories': {name: list_files(name) for name in DIRECTORIES},
        'records': {name: read_record(name) for name in RECORD_FILES},
        'scripts': repair_scripts(),
        'inputCode': read_source(PROJECT / 'generated_input.py'),
        'mode': 'project-file-viewer',
        'executesRepair': False,
    }
class Handler(BaseHTTPRequestHandler):
    def send_payload(self, data: bytes, content_type: str, status: int = 200):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/project':
            payload = json.dumps(project_snapshot(), ensure_ascii=False).encode('utf-8')
            self.send_payload(payload, 'application/json; charset=utf-8')
            return
        filename = PUBLIC_FILES.get(path)
        if filename is None:
            self.send_payload(b'Not found', 'text/plain; charset=utf-8', 404)
            return
        file = WEB_ROOT / filename
        try:
            data = file.read_bytes()
        except OSError:
            self.send_payload(b'File unavailable', 'text/plain; charset=utf-8', 404)
            return
        mime = mimetypes.guess_type(filename)[0] or 'application/octet-stream'
        self.send_payload(data, f'{mime}; charset=utf-8')
    def do_POST(self):
        self.send_payload(b'Read-only project viewer', 'text/plain; charset=utf-8', 405)
    def log_message(self, message, *args):
        print('DELTA viewer:', message % args)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8769)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('port must be between 1024 and 65535')
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'DELTA viewer: http://127.0.0.1:{args.port}', flush=True)
    print('Local read-only file viewer; no repair jobs or external model calls.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
if __name__ == '__main__':
    main()
