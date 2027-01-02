# Load testing

This page shows how the API behaves with many users, with one abusive client and with the resources of a free
host. The tests use [Locust](https://locust.io) and are in `loadtests/`.

All figures are from 10 and 11 November 2026, when an answer always took three model calls. Answers with a
second search or a second draft take more, and have not been load-tested.

- [Summary](#summary)
- [Method](#method)
- [Many users](#many-users)
- [One abusive client](#one-abusive-client)
- [On the resources of a free host](#on-the-resources-of-a-free-host)
- [Embedding in batches of eight](#embedding-in-batches-of-eight)
- [One thread for the embedding model](#one-thread-for-the-embedding-model)
- [Run it yourself](#run-it-yourself)

## Summary

| Question | Result |
| --- | --- |
| How many users can one process serve? | 100 busy users without noticeable delay. With 300, the slowest 5% of searches take 0.4 s. No request failed |
| Does a flooding client harm others? | No visitor's request failed. Searches took three to four times as long |
| Is a free host with 0.1 CPU and 512 MB enough? | Yes, for 10 busy users. It needs up to 239 MiB of memory while it answers, and 287 MiB with an ingest |

## Method

- **No real model.** `loadtests/mock_llm.py` answers every model call after 300 ms, so the tests measure
  SCRAG and use no quota.
- **Real search.** Every question is embedded with the deployed model and searched in the sample index.
- **Three kinds of users** (`loadtests/locustfile.py`):

  | User | Behaviour |
  | --- | --- |
  | `Visitor` | Busy: an action every 1 to 3 seconds. Searches, sample answers, status requests and some live questions |
  | `DemoVisitor` | The same at reading speed, every 10 to 20 seconds, each from its own address |
  | `Flooder` | One abusive client that sends requests as fast as it can |

Times are measured at the client. "p95" is the time within which 95% of the requests were answered.

## Many users

One process on a laptop with 12 threads, without rate limits, for two minutes each:

| Users | Requests | Failed | Requests/s | Search, median / p95 | Sample answer, median / p95 | Live answer, median / p95 |
| ---: | ---: | ---: | ---: | --- | --- | --- |
| 20 | 1,140 | 0 | 9.6 | 10 / 18 ms | 6 / 10 ms | 950 / 970 ms |
| 100 | 5,602 | 0 | 47.1 | 11 / 25 ms | 7 / 20 ms | 950 / 980 ms |
| 300 | 16,275 | 0 | 135.6 | 29 / 410 ms | 20 / 390 ms | 1,000 / 1,400 ms |

A live answer takes about 35 ms of the server's own time besides its three model calls. Somewhere between 100
and 300 users, requests begin to wait for each other.

## One abusive client

The same laptop with the limits of the public demo: 30 `DemoVisitor`s and one client that floods the API over
8 connections, for three minutes each.

| Flooded endpoint | Limit for all requests | Flood requests/s | Flood requests served | Visitors' search, median / p95 | Visitors' failures |
| --- | --- | ---: | ---: | --- | ---: |
| none | on | | | 11 / 26 ms | 0 |
| `/search` | off | 697 | 20 of 124,360 | 35 / 72 ms | 0 |
| `/search` | on | 709 | 20 of 126,136 | 46 / 100 ms | 0 |
| `/demo` | off | 901 | 160,900 of 160,900 | 28 / 69 ms | 0 |
| `/demo` | on | 1,551 | 417 of 277,140 | 19 / 27 ms | 0 |

- **Expensive endpoints are protected by their own limit.** Of about 125,000 searches, 20 were served.
- **The limit for all requests protects the endpoints without one of their own,** such as `/demo`. Without it,
  the client got every response. With it, the client got 417, and visitors' searches were faster. Some of these
  endpoints read from the database, so this also protects its free quota. On `/search` it brings no gain.
- **A refused flood still costs time,** because one process has to refuse it. Protection against large
  attacks belongs in front of the API.

## On the resources of a free host

The workflow `.github/workflows/load-test.yml` runs the deployment image in CI with 512 MB of memory and 0.1
CPU, like Render Free:

| Load | Requests/s | Failed | Search, median / p95 | Sample answer, median / p95 | Live answer, median / p95 |
| --- | ---: | ---: | --- | --- | --- |
| 10 `Visitor`s, 0.1 CPU ([run](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42840085231)) | 5.0 | 0 | 7 / 120 ms | 3 / 38 ms | 1,000 / 1,200 ms |
| 20 `Visitor`s, 1 CPU ([run](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42829377689)) | 9.8 | 0 | 3 / 5 ms | 1 / 2 ms | 990 / 1,000 ms |
| 10 `DemoVisitor`s and a flood, 0.1 CPU ([run](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42829377689)) | 354 | 0 of the visitors' | 83 / 390 ms | 49 / 290 ms | 1,111 / 2,200 ms |

The first row uses [one thread](#one-thread-for-the-embedding-model) for the embedding model, like the image.
The other two were measured with one thread for each core.

While it answered, memory reached 237 to 239 MiB of 512
([run](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42833040513)).

## Embedding in batches of eight

ONNX Runtime, which runs the embedding model, keeps the memory of its largest batch. One large batch therefore
makes the process larger for good. Measured with a complete ingest of the sample documents:

| Passages in a batch | 4 | **8, the default** | 16 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Memory that stays in use | +36 MB | **+65 MB** | +137 MB | +229 MB |

In the container with 512 MB, one ingest raised the process to 275 MiB with batches of 8, and to 431 MiB with
batches of 32. The whole container peaked at 287 and 438 MiB
([run](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42833040513)).

## One thread for the embedding model

ONNX Runtime uses one thread for each core, and its threads use CPU time while they wait. On a host that
limits CPU time, that is costly. Measured locally with 300 questions:

| Threads | CPU time for a question | Duration |
| --- | ---: | ---: |
| One for each core | 12.5 ms | 2.1 ms |
| **1** | **3.2 ms** | 3.1 ms |
| 2 | 4.5 ms | 2.3 ms |

In the container with 0.1 CPU and 10 busy users, the difference is large
([run](https://github.com/syed-waleed-ahmed/Self-Correcting-RAG/actions/runs/42840085231)):

| Threads | Requests/s | Search, median / p95 | Live answer, median / p95 |
| --- | ---: | --- | --- |
| One for each core (4) | 3.5 | 990 / 2,300 ms | 3,100 / 5,700 ms |
| **1** | **5.0** | **7 / 120 ms** | **1,000 / 1,200 ms** |

The image therefore sets `SCRAG_EMBEDDING_THREADS=1`. Elsewhere the default is one thread for each core, which
is faster on a computer with free cores.

## Run it yourself

```bash
pip install -e ".[load]"
python loadtests/mock_llm.py --port 8090 --latency-ms 300 &
SCRAG_LLM_API_KEY=mock SCRAG_LLM_BASE_URL=http://127.0.0.1:8090/v1 scrag serve --port 8000 &
locust -f loadtests/locustfile.py --headless -u 20 -r 5 -t 2m \
    --host http://127.0.0.1:8000 --csv out/capacity Visitor
python loadtests/summarize.py out/capacity_stats.csv out/capacity_failures.csv
```

For the test with an abusive client, start the server with `SCRAG_DEMO_MODE=true`,
`SCRAG_FORWARDED_IP_HEADER=x-forwarded-for` and a large `SCRAG_DEMO_DAILY_QUERY_BUDGET`. Then run
`DemoVisitor Flooder` with `FLOOD_CONNECTIONS` set.

**Never run a load test against the public demo.** The [security policy](../SECURITY.md) excludes it.
