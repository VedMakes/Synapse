from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
import unittest

from tools.play import answers


class PlayTests(unittest.TestCase):
    def test_only_a_running_server_answers(self) -> None:
        class Page(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                self.send_response(200)
                self.end_headers()

            def log_message(self, *_args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Page)
        Thread(target=server.serve_forever, daemon=True).start()
        self.assertTrue(answers(server.server_port))
        server.shutdown()
        server.server_close()
        self.assertFalse(answers(server.server_port))


if __name__ == "__main__":
    unittest.main()
