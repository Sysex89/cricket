import unittest

from events.decoder import EventDecoder


class DecoderTest(unittest.TestCase):
    def test_one_event(self):
        self.assertEqual(EventDecoder().feed(b"event: hi\ndata: a\ndata: b\n\n"),
                         [{"type": "hi", "data": "a\nb", "id": None}])

    def test_event_in_two_chunks(self):
        decoder = EventDecoder()
        self.assertEqual(decoder.feed(b"data: he"), [])
        self.assertEqual(decoder.feed(b"llo\n\n"), [{"type": "message", "data": "hello", "id": None}])

    def test_id_is_kept(self):
        events = EventDecoder().feed(b"id: 7\ndata: a\n\ndata: b\n\n")
        self.assertEqual([e["id"] for e in events], ["7", "7"])

    def test_close_discards_an_unfinished_event(self):
        decoder = EventDecoder()
        decoder.feed(b"data: a\n")
        self.assertEqual(decoder.close(), [])


if __name__ == "__main__":
    unittest.main()
