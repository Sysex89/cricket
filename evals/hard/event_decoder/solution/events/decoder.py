"""Decode the event stream described in SPEC.md."""

MAX_LINE = 65536


class EventDecoder:
    def __init__(self):
        self._line = bytearray()
        self._after_cr = False
        self._first_line = True
        self._id = None
        self._reset()

    def _reset(self):
        self._type = None
        self._data = []

    def feed(self, chunk: bytes) -> list[dict]:
        events = []
        for byte in chunk:
            after_cr, self._after_cr = self._after_cr, byte == 13
            if byte == 10 and after_cr:
                continue
            if byte in (10, 13):
                event = self._end_line()
                if event:
                    events.append(event)
                continue
            self._line.append(byte)
            if len(self._line) > MAX_LINE:
                raise ValueError("line too long")
        return events

    def close(self) -> list[dict]:
        return []

    def _end_line(self):
        raw = bytes(self._line)
        self._line.clear()
        if self._first_line:
            raw = raw.removeprefix(b"\xef\xbb\xbf")
            self._first_line = False
        line = raw.decode("utf-8", "replace")
        if not line:
            event = None
            if self._data:
                event = {"type": self._type or "message", "data": "\n".join(self._data), "id": self._id}
            self._reset()
            return event
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if name == "data":
            self._data.append(value)
        elif name == "event":
            self._type = value
        elif name == "id" and "\0" not in value:
            self._id = value
        return None
