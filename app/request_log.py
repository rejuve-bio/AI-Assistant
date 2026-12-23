import logging
import os
from contextlib import contextmanager
from datetime import datetime

_LOG_DIR = "logfiles"
_LINE_FMT = "%(asctime)s  %(levelname)-8s  %(name)-32s  %(message)s"
_DATEFMT = "%Y-%m-%d %H:%M:%S"


class RequestCaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.setFormatter(logging.Formatter(fmt=_LINE_FMT, datefmt=_DATEFMT))
        self.lines = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.lines.append(self.format(record))
        except Exception:
            pass


@contextmanager
def capture_request_trace():
    handler = RequestCaptureHandler()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield handler
    finally:
        root.removeHandler(handler)


def log_request(entry: dict, trace_lines: list = None) -> None:
    now = datetime.now()
    path = os.path.join(_LOG_DIR, f"requests-{now.strftime('%Y-%m-%d')}.log")
    header = (
        f"{'=' * 100}\n"
        f"{now.strftime(_DATEFMT)} | thread={entry.get('thread_id')} | user={entry.get('user_id')}\n"
        f"question: {entry.get('question')}\n"
        f"{'-' * 100}\n"
    )
    body = "\n".join(trace_lines or [])
    footer = (
        f"\n{'-' * 100}\n"
        f"tools_used: {entry.get('tools_used')}\n"
        f"status: {entry.get('status')}\n"
        f"num_proposals: {entry.get('num_proposals')}\n"
        f"final_text: {entry.get('text')}\n"
        f"{'=' * 100}\n\n"
    )
    try:
        os.makedirs(_LOG_DIR, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(header + body + footer)
    except Exception:
        logging.getLogger(__name__).exception("Failed to write request log")
