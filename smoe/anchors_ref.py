"""Loop reference for the anchor map (PLAN A2).

Written from the definition in reference/segment_routing.py (prediction_anchors), not from the
vectorized code, so the two can be compared:

- input position t is "active" if the NEXT token is supervised (labels[t+1] != -100) and
  belongs to the same packed sample (position_ids[t+1] != 0);
- a run of consecutive active positions inside one sample is one answer span; it restarts
  at a sample boundary (position_ids[t] == 0);
- inside a span starting at s, position t routes with the experts chosen at
  s + floor((t - s) / S) * S; inactive positions route on their own.

Returns flattened indices (row b, column t -> b * L + t), like the reference.
"""


def anchors_loop(labels, position_ids, segment_length):
    batch, length = len(labels), len(labels[0])
    out = []
    for b in range(batch):
        start = None
        for t in range(length):
            nxt = t + 1
            active = nxt < length and labels[b][nxt] != -100 and position_ids[b][nxt] != 0
            if not active:
                start = None
                out.append(b * length + t)
                continue
            if start is None or position_ids[b][t] == 0:
                start = t
            out.append(b * length + start + (t - start) // segment_length * segment_length)
    return out
