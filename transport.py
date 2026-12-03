"""Connection admission for the two loopback-only inference servers."""
import hmac
import os
import re
import threading
from http.server import ThreadingHTTPServer


def local_request(headers):
    return bool(re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", headers.get("Host", ""), re.I)) and not any(
        name in headers for name in ("Origin", "Forwarded", "X-Forwarded-For", "CF-Connecting-IP", "Sec-Fetch-Site")
    )


class LocalHTTPServer(ThreadingHTTPServer):
    def __init__(self, address, handler):
        self.slots = threading.BoundedSemaphore(12)
        super().__init__(address, handler)

    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            request.settimeout(10)
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()


def read_token(setting):
    token = os.environ.get(setting, "")
    if len(token) < 32 or not token.isascii():
        raise ValueError(f"{setting} must be set to a random ASCII token of at least 32 characters")
    return ("Bearer " + token).encode("ascii")


def authorized(headers, expected):
    return hmac.compare_digest(headers.get("Authorization", "").encode("latin-1"), expected)
