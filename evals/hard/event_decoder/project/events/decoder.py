"""Decode the event stream described in SPEC.md."""


class EventDecoder:
    def feed(self, chunk: bytes) -> list[dict]:
        raise NotImplementedError

    def close(self) -> list[dict]:
        raise NotImplementedError
