import unittest

from events.decoder import EventDecoder


def decode(chunks):
    decoder = EventDecoder()
    events = [event for chunk in chunks for event in decoder.feed(chunk)]
    return events + decoder.close()


def event(data, type="message", id=None):
    return {"type": type, "data": data, "id": id}


CASES = {
    "endings": (b"data: a\r\ndata: b\rdata: c\n\r\ndata: d\r\rdata: e\n\n", [event("a\nb\nc"), event("d"), event("e")]),
    "characters": ("data: caf\u00e9 \u20ac \U0001f3b5\n\n".encode(), [event("caf\u00e9 \u20ac \U0001f3b5")]),
    "mark at start": (b"\xef\xbb\xbfdata: a\n\n", [event("a")]),
    "mark later": (b"data: a\n\n\xef\xbb\xbfdata: b\n\ndata: c\n\n", [event("a"), event("c")]),
    "comments": (b": hi\ndata: a\n:\ndata: b\n\n", [event("a\nb")]),
    "spaces": (b"data:a\ndata:  b\ndata: c: d\n\n", [event("a\n b\nc: d")]),
    "bare data": (b"data\n\n", [event("")]),
    "two empty": (b"data\ndata:\n\n", [event("\n")]),
    "last type": (b"event: x\nevent: y\ndata: a\n\ndata: b\n\n", [event("a", "y"), event("b")]),
    "id without data": (b"id: 4\n\ndata: a\n\nid\ndata: b\n\n", [event("a", id="4"), event("b", id="")]),
    "id with nul": (b"id: 4\nid: 5\x006\ndata: a\n\n", [event("a", id="4")]),
    "type without data": (b"event: x\n\ndata: a\n\n", [event("a")]),
    "unknown": (b"retry: 5\nDATA: no\ndata : no\ndata: a\n\n", [event("a")]),
    "broken utf-8": (b"data: a\xffb\xe2\x82\ndata: c\n\n", [event("a\ufffdb\ufffd\nc")]),
    "other separators": ("data: a\u2028b\x0bc\x85d\n\n".encode(), [event("a\u2028b\x0bc\x85d")]),
    "unfinished": (b"data: a\n\ndata: b\n", [event("a")]),
}


class SpecTest(unittest.TestCase):
    def test_whole(self):
        for name, (stream, expected) in CASES.items():
            with self.subTest(name):
                self.assertEqual(decode([stream]), expected)

    def test_every_split_in_two(self):
        for name, (stream, expected) in CASES.items():
            for at in range(len(stream) + 1):
                with self.subTest(name, at=at):
                    self.assertEqual(decode([stream[:at], stream[at:]]), expected)

    def test_byte_by_byte(self):
        for name, (stream, expected) in CASES.items():
            with self.subTest(name):
                self.assertEqual(decode([bytes([b]) for b in stream] + [b""]), expected)

    def test_cr_completes_an_event_at_once(self):
        decoder = EventDecoder()
        self.assertEqual(decoder.feed(b"data: a\r\r"), [event("a")])
        self.assertEqual(decoder.feed(b"\ndata: b\n\n"), [event("b")])

    def test_line_limit(self):
        longest = b"data:" + b"x" * (65536 - 5)
        for size in (len(longest) + 4, 1000):
            stream = longest + b"\r\n\r\n"
            chunks = [stream[i:i + size] for i in range(0, len(stream), size)]
            self.assertEqual(len(decode(chunks)), 1)
            stream = longest + b"x\n\n"
            with self.assertRaises(ValueError):
                decode([stream[i:i + size] for i in range(0, len(stream), size)])

    def test_limit_counts_bytes_not_characters(self):
        with self.assertRaises(ValueError):
            decode([b"data:" + "\u20ac".encode() * 22000 + b"\n\n"])


if __name__ == "__main__":
    unittest.main()
