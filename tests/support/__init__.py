"""The deterministic services of the engineering tests.

The tests never call a real model and never call a real embedding
service: the model backed paths are exercised by the authorised
development preflight, not by the public test suite.  What the test
suite does exercise is the whole production code path: the same client,
the same request format, the same compiler, the same solver.

The two servers of this package speak the real protocols:

* the chat server answers /v1/chat/completions with the OpenAI shape
  the gateway uses;
* the retrieval server answers /v1/retrieve-rerank with the gzip
  corpus protocol the real semantic service uses.

The answers are deterministic and they are derived from the request, so
a test asserts on the real behaviour of the system and not on a
recorded transcript.
"""
