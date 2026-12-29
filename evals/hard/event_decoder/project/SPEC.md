# Event stream

A stream is UTF-8 text made of lines. `EventDecoder.feed(chunk)` takes the next
bytes and returns the list of events they complete. `EventDecoder.close()` is
called at the end of the stream.

1. A line ends with LF, CR, or CR LF. The three may be mixed in one stream.
2. Chunks can split the stream anywhere: inside a character, between CR and LF,
   inside a field name. The events returned over the whole stream must not depend
   on where it was split. An event is returned as soon as the byte that completes
   it has arrived; do not wait for a possible LF after a CR.
3. A byte order mark at the very start of the stream is ignored. Anywhere else it
   is an ordinary character.
4. A blank line completes the current event.
5. A line that starts with a colon is a comment and is ignored.
6. Any other line is a field: the name is everything before the first colon, the
   value everything after it. One space directly after the colon is not part of
   the value; further spaces are. A line without a colon is a field with an empty
   value.
7. Fields:
   - `data`: adds a line to the event's data. Lines are joined with LF.
   - `event`: sets the event's type. The last one counts.
   - `id`: sets the id of this event and of all later events, until another `id`
     changes it. An `id` value that contains a NUL character is ignored.
   - all others are ignored.
8. An event is a dict: `{"type": ..., "data": ..., "id": ...}`. The type is
   `message` when no `event` field set it. The id is `None` until one is set.
9. An event without any `data` field is dropped, but an `id` in it still counts.
   An event whose only `data` field is empty is returned with empty data.
10. `close()` returns an empty list. An event that no blank line completed is
    discarded.
11. Bytes that are not valid UTF-8 are replaced with U+FFFD, as
    `bytes.decode("utf-8", "replace")` does on the whole stream.
12. If a line grows past 65536 bytes, not counting its line ending, `feed` raises
    `ValueError`, at the latest when the line ends. A line of exactly 65536 bytes
    is fine.
