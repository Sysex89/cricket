"""Decode the event stream described in SPEC.md."""


class EventDecoder:
    def __init__(self):
        self._text = ""
        self._id = None
        self._type = "message"
        self._data = []

    def feed(self, chunk: bytes) -> list[dict]:
        self._text += chunk.decode("utf-8", "replace")
        self._text = self._text.replace("\r\n", "\n").replace("\r", "\n")
        *lines, self._text = self._text.split("\n")
        events = []
        for line in lines:
            name, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if not line:
                if self._data:
                    events.append({"type": self._type, "data": "\n".join(self._data), "id": self._id})
                self._type, self._data = "message", []
            elif name == "data":
                self._data.append(value)
            elif name == "event":
                self._type = value
            elif name == "id":
                self._id = value
        return events

    def close(self) -> list[dict]:
        return []
