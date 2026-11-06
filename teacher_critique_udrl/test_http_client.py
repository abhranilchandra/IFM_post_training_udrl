"""Local HTTP-contract smoke test for the OpenAI-compatible teacher client."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import Thread
import unittest

from . import teacher_feedback as feedback


class Handler(BaseHTTPRequestHandler):
    request_body = None

    def log_message(self, *_args):
        pass

    def do_GET(self):
        data = {"data": [{"id": feedback.MODEL_ID}]}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def do_POST(self):
        Handler.request_body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        data = {
            "choices": [{"message": {"content": '{"critique":"The arithmetic step is invalid."}'}}]
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())


class TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


class HttpClientTests(unittest.TestCase):
    def test_preflight_and_low_reasoning_critique_request(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/v1"
            feedback.preflight(url)
            critique, tokens = feedback.critique_row(
                url,
                feedback.MODEL_ID,
                {
                    "problem": "What is 1+1?",
                    "completion": "1+1=3",
                    "outcome": "wrong",
                    "gold_solution": "1+1=2",
                },
                TinyTokenizer(),
                20,
                5,
                1,
            )
            self.assertEqual(critique, "The arithmetic step is invalid.")
            self.assertLessEqual(tokens, 20)
            self.assertEqual(Handler.request_body["model"], feedback.MODEL_ID)
            self.assertEqual(Handler.request_body["reasoning_effort"], "low")
            self.assertEqual(Handler.request_body["chat_template_kwargs"], {"thinking": True})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
