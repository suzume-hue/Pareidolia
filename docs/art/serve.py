"""Serves the sketches and saves the rendered figures to docs/figures.

    python docs/art/serve.py      then open http://localhost:8032/art/?figure=architecture&save
"""
import functools
import http.server
import pathlib
import re

DOCS = pathlib.Path(__file__).resolve().parent.parent


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        name = self.path.lstrip("/")
        if not re.fullmatch(r"figures/(frames/)?[a-z0-9-]+\.png", name):
            return self.send_error(400)
        path = DOCS / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    http.server.ThreadingHTTPServer(("127.0.0.1", 8032), functools.partial(Handler, directory=DOCS)).serve_forever()
