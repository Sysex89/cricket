# TypeSafe Jev reference for Cricket

Original integration research notes, reviewed on 2026-11-01 against the
[official TypeSafe documentation](https://docs.typesafe.ai/). The notes and
synthetic examples are maintained by this project. Cricket's runtime has not
been changed, and no authenticated inference requests were made.

Official documentation is linked below rather than redistributed. Local copies
in `upstream/`, including the downloaded OpenAPI schema and retrieval manifest,
are excluded from Git. A redistribution license or explicit permission is needed
before considering vendoring that material. See [TypeSafe's terms](https://typesafe.ai/legal/terms).

## Start here

| Reference | What to read it for |
| --- | --- |
| [OpenAPI schema](https://api.typesafe.ai/openapi.json) | HTTP contract, authentication, request/response types |
| [System One API](https://docs.typesafe.ai/api/system-one) | Evaluation endpoint and examples |
| [Choice](https://docs.typesafe.ai/primitives/choice) | Fixed-label classification |
| [Confidence](https://docs.typesafe.ai/confidence) | Distribution-derived confidence and thresholds |
| [State](https://docs.typesafe.ai/concepts/state) | Supplying the actual input/context |
| [Intent routing](https://docs.typesafe.ai/patterns/intent-routing) | Classifying before selecting a handler |
| [Confidence routing](https://docs.typesafe.ai/patterns/confidence-routing) | Fallbacks for uncertain decisions |
| [Models](https://docs.typesafe.ai/models) | Versions, aliases, context limits, pricing |
| [Request rules and errors](https://docs.typesafe.ai/api/errors) | Validation, rate limits, overload |
| [SDK retry reference](https://docs.typesafe.ai/sdk/python/api/retries) | SDK retry policy, distinct from our Rust implementation |
| [Jev with coding agents](https://docs.typesafe.ai/introduction/coding-agents) | Where a classifier fits within an agent |
| [Known Jev 1.13 limitations](https://docs.typesafe.ai/model-jaggedness/jev-1.13) | Historical model-specific caveats, not a 1.14 evaluation |
| [Full documentation index](https://docs.typesafe.ai/llms.txt) | Links to other official pages |

## HTTP contract relevant to a classifier

- Evaluation: `POST https://api.typesafe.ai/v1/systemone`.
- Authentication: `Authorization: Bearer <API key>`, with a JSON request body.
- Required request fields: `model`, `state`, and a nonempty `questions` map.
- A `choice` question uses a `criteria` object whose keys are the allowed labels;
  descriptions distinguish the options. The schema permits 1–255 labels.
- Answers return under the question IDs from the request. A Choice answer contains
  `type`, `choice`, `confidence`, and `probabilities`. The top-level response also
  includes `model` and `usage.input_tokens` / `usage.output_tokens`.
- `confidence` describes the concentration of the probability distribution. It is
  not simply the probability assigned to the winning label, nor an independent
  guarantee of correctness. Noul answers have a `noul` probability, without a
  separate confidence field.
- The official SDK convention is `TYPESAFE_API_KEY`; using it in Cricket would be
  a new configuration decision, not an existing supported setting.

The model documentation currently maps `jev-latest` and `jev-preview` to
`jev-1.14.0`. Pinning a model version would make classifier evaluations easier to
compare. Aliases may change after this review.

The documented normal context limits are 64k tokens per request and 32k per
question. Request bodies are limited to 32 MiB. These limits are dated research notes; confirm them before implementing a client. Organization-specific rate
limits are shown in the provider console. The errors page calls for exponential
backoff on 429 and 529; the SDK retry reference also describes Retry-After handling.

## Integration recommendations

A ranked, code-anchored proposal lives in [RECOMMENDATIONS.md](RECOMMENDATIONS.md)
(2026-11-05). The considerations below are the earlier, general notes.

## Proposed Cricket integration considerations

These are engineering suggestions, not TypeSafe guarantees or implemented behavior:

1. Add a separate typed classifier client, alongside the existing conversational
   LLM provider interface. The System One request/response contract differs from chat.
2. Start with intent/model routing or context relevance. Define the actual labels
   and acceptance dataset before integrating. `examples/` illustrates intent routing
   only; it does not decide tool permissions.
3. Validate the returned question ID, answer type, selected label, numeric ranges,
   expected probability keys, and distribution before acting on a response.
4. Measure error rate, coverage, latency, and cost on Cricket examples. Choose
   thresholds from those results; include ambiguous and adversarial inputs.
5. Preserve deterministic approval and confinement rules. Classification should
   not authorize a tool that policy blocks. On uncertainty, timeouts, HTTP errors,
   or invalid responses, retain the existing handler or ask for review as appropriate.
6. Extend credential redaction for the dedicated TypeSafe key if implemented.
   Minimize submitted source/context and keep raw credentials out of state and logs.

## Local examples

[Request](examples/intent-request.json) and [response](examples/intent-response.json)
are illustrative fixtures written for this project, not captured API output. The
response's numbers are synthetic and cannot justify any production threshold.
