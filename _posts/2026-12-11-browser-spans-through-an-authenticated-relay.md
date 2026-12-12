---
title: "Bringing Browser Spans into Your Traces with an Authenticated Relay"
date: 2026-12-11 20:00:00 -0500
categories: [Observability, Tracing]
tags: [opentelemetry, distributed-tracing, browser, otlp, w3c-trace-context, security, cors]
description: "How to get browser spans into the same trace as your backend without an ingest credential in the page or a new public endpoint: post them to your own API with the user's token, and rebuild every span on the server."
mermaid: true
---

Over the past decade, distributed tracing has become one of the standard ways to understand how a request travels through a system of microservices. With OpenTelemetry and the W3C Trace Context standard [1], a trace can be followed across services written in different languages and owned by different teams. In most organizations, however, a trace still starts at the first server that sees the request. The part of the request that the user actually experiences, namely the part in the browser, is missing.

While creating spans in the browser is well supported by the OpenTelemetry JavaScript SDK, getting those spans out of the browser and into the same trace backend has pitfalls and challenges [2–4]. The commonly used solutions either put an ingest credential into the JavaScript bundle, or open a new public endpoint, or forward whatever the browser sends straight into the trace store. In this article, I am going to describe a different pattern, which we call the authenticated trace relay. With this pattern, the browser app posts its finished spans to the API it already calls, with the user's own token. The API checks the caller's permission, rebuilds every span under a server-side policy, and forwards the result to the OpenTelemetry collector over the connection it already uses for its own spans. As a demonstration of the pattern, a reference design together with some sample code in TypeScript and Python is described and discussed.

## 1. The Problem and the Existing Approaches

For a single-page app, every trace in the tracing tool begins at the API. The click, the request leaving the browser, and the time before the server saw the request are all invisible. When several frontends call the same API, their traffic cannot be told apart, and an engineer cannot follow a user's action from the screen through the services.

### 1.1 Design Goals

A good solution to this problem must meet the following four conditions:

1. Each API call from the browser produces a CLIENT span that carries the app's own `service.name`.
2. The `traceparent` header of the call carries the IDs of that span. In other words, the server span of the API becomes its child, followed by every downstream span.
3. The spans of the browser reach the same trace backend as the spans of the backend services, without a credential in the browser and without new public infrastructure.
4. Telemetry never breaks the app, never slows it down, and never shows up in front of the user.

Figure 1 below illustrates the trace we want to get, with the span of the browser as the root and every backend span below it. Without loss of generality, we call the browser app `my-web-app` and its API `my-api` throughout this article.

```mermaid
flowchart TD
    A["<b>my-web-app</b><br/>POST /api/v1/orders<br/><i>CLIENT · browser</i>"]
    B["<b>my-api</b><br/>POST /api/v1/orders<br/><i>SERVER</i>"]
    C["<b>my-api</b><br/>INSERT orders<br/><i>CLIENT · database</i>"]
    D["<b>my-api</b><br/>POST /v1/payments<br/><i>CLIENT · downstream call</i>"]
    E["<b>payments</b><br/>…"]
    A --> B
    B --> C
    B --> D
    D --> E
    classDef browser fill:#e8f1ff,stroke:#3b6fd8,stroke-width:2px
    class A browser
```

*Figure 1. The Target Trace: the Browser Span is the Root of the Backend Spans*

The first two conditions are standard OpenTelemetry in the browser. The hard part is the third one, that is, getting the spans out of the browser. In this article, I will focus on the spans of API calls, and leave full real-user monitoring (page loads, Core Web Vitals, JavaScript errors, session replay) for elsewhere. Telemetry from signed-out pages is not covered either, because the relay depends on the user's token (see section 4).

### 1.2 Why the Browser Cannot Simply Export

A backend service exports its spans over OTLP to a collector at an internal address, often with an ingest credential. A browser can do neither of the two. First, it cannot reach the collector. The collector has only an internal address, and publishing it means a new internet-facing endpoint, with its own CORS policy, authentication, rate limiting and abuse handling. Second, it cannot keep a secret. Anything in a JavaScript bundle is public. Consequently, a "browser ingest token" is a write credential that anyone can copy out of the browser's developer tools and use to fill the trace store with junk.

### 1.3 Existing Approaches

So far, four types of approaches are typically used to get the spans out of the browser. Figure 2 illustrates the four approaches together with the one described in this article, and Table 1 compares them. Next a summary of the four approaches is provided.

```mermaid
flowchart LR
    B["Browser"]
    subgraph A["A. Vendor direct"]
        A1["Vendor intake<br/>(public ingest token)"]
    end
    subgraph Bx["B. Public collector"]
        B1["Collector / receiver<br/>(CORS, rate limits)"]
    end
    subgraph C["C. First-party proxy"]
        C1["Proxy on own domain<br/>(adds the key, body unchanged)"]
    end
    subgraph D["D. Collector + user token"]
        D1["Collector<br/>(OIDC check)"]
    end
    subgraph E["E. Authenticated trace relay (this article)"]
        E1["App's own API<br/>(user + permission,<br/>spans rebuilt)"]
    end
    T[("Trace backend")]
    B -- "token in page" --> A1 --> T
    B -- "optional non-secret key" --> B1 --> T
    B -- "no credential" --> C1 -- "vendor key" --> T
    B -- "user's JWT" --> D1 --> T
    B -- "user's token" --> E1 -- "existing OTLP connection" --> T
    classDef ours fill:#e8f1ff,stroke:#3b6fd8,stroke-width:2px
    class E1 ours
```

*Figure 2. Five Paths from the Browser to the Trace Backend*

#### Vendor Intake with a Public Token

With this approach, the browser sends its telemetry directly to the vendor's intake endpoint, together with a public, ingest-only token that is shipped inside the page. Splunk RUM, Datadog RUM, Grafana Faro and the ingest keys of Honeycomb work this way [5–8]. It is the easiest approach to set up, as no infrastructure of your own is involved. Its major drawback is that a write credential sits in the page, and the spans carry whatever service name the browser claims.

#### Public Collector

With this approach, you publish your own collector or receiver on the internet, and protect it with CORS and rate limits. The OpenTelemetry Collector, the `faro.receiver` of Grafana Alloy [9] and the Elastic APM Server with anonymous authentication [10] can all be used this way. No secret is needed in the browser. The major limitation is that it is a new public endpoint to run and harden, and anyone CORS lets in, plus any client that is not a browser, can send data to it.

#### First-party Proxy

Similar to the public collector, an endpoint on your own domain receives the telemetry. Different from the public collector, the endpoint is only a proxy, which adds the vendor key on the server side and forwards the body unchanged. This approach is recommended by Elastic, Honeycomb and New Relic [11–13], and Datadog's `proxy` option and Sentry's `tunnel` option [14–15] are built for it. While the key is hidden, the payload is still trusted, and anyone who can reach your origin can send it.

#### Collector with User Token

With this approach, the collector itself checks the user's token, for example with the OIDC authenticator extension of the OpenTelemetry Collector [16]. Only signed-in users can send spans. Its major disadvantages are that it still needs a public collector, plus the integration with the identity provider, and that only the token is checked, not the payload.

One more option often comes up as a stopgap, which is to tag the requests instead of exporting spans. The browser adds a marker, such as a `tracestate` entry naming the app, and a collector rule copies it onto the server span. This labels the backend spans with their origin. However, it produces no browser spans at all, it needs a custom collector transform, and the marker can be spoofed.

| Approach | Who may send | What is checked | Gap |
|---|---|---|---|
| A. Vendor intake with a public token | Anyone with the page | The vendor's schema | A write credential in the page; the browser names its own service |
| B. Public collector | Anyone CORS lets in, plus any non-browser client | Schema; sometimes an allowlist of service names | A new public endpoint to run and harden |
| C. First-party proxy | Anyone who can reach your origin | Usually nothing | The key is hidden, but the payload is trusted |
| D. Collector with user token | Signed-in users | The token only | A public collector plus identity-provider integration; the payload is trusted |
| E. Authenticated trace relay (this article) | Signed-in users with a permission | Every span rebuilt, resource forced | See section 4 |

*Table 1. Comparison of the Approaches*

As one may have already noticed, the industry has converged on two points: no real credential in the browser, and a first-party endpoint, meaning one on your own domain. First-party URLs also get past the ad blockers that drop the requests to vendor intake domains. The authenticated trace relay follows this consensus, and adds two things that none of the above approaches combine. It uses the identity and permissions the user already has, and it rewrites the payload instead of trusting it. So far, I have not found a public design that rebuilds the browser spans and forces their service name before they reach the trace store.

## 2. The Authenticated Trace Relay — a Reference Design

In the above section 1, we have summarized the problem and the existing approaches. In this section, we present and discuss the design of the authenticated trace relay together with some sample code.

### 2.1 Overview

The idea behind the design is simple. The browser already calls its API with the user's token. That token proves who is sending, and the API already reaches the collector. Accordingly, the API can serve as the browser's route to the collector. The flow diagram in Figure 3 illustrates the high level architecture of the design.

```mermaid
flowchart TB
    subgraph browser["Browser: my-web-app"]
        call["API call"] --> span["CLIENT span"]
        span --> bsp["Batch span processor"]
        bsp --> exp["Relay exporter"]
    end
    subgraph cluster["Internal network"]
        subgraph api["my-api"]
            routes["Normal routes"]
            relay["POST /api/v1/browser-spans<br/>(relay)"]
            relay --> authz["Authorize<br/>(user token + permission)"]
            authz --> san["Sanitize<br/>(rebuild every span)"]
            san --> otlp["Existing OTLP/HTTP connection"]
        end
        col["OTel collector"]
    end
    tb[("Trace backend")]
    span -. "traceparent" .-> routes
    exp -- "OTLP/JSON + user's token" --> relay
    otlp --> col --> tb
```

*Figure 3. High Level Architecture of the Authenticated Trace Relay*

Now let us go through the work flow of the design before diving into the more detailed discussions on each part. Figure 4 shows one API call and the export that later carries its span.

```mermaid
sequenceDiagram
    autonumber
    participant UI as Browser (my-web-app)
    participant API as my-api
    participant Col as OTel collector
    participant TB as Trace backend
    UI->>UI: Start CLIENT span (new trace)
    UI->>API: POST /api/v1/orders<br/>Authorization + traceparent
    API->>Col: Server spans (its own exporter)
    API-->>UI: 201 Created
    UI->>UI: End span, queue it for the next batch
    Note over UI: Up to 100 spans or a flush interval later
    UI->>API: POST /api/v1/browser-spans<br/>OTLP/JSON + user's token
    API->>API: Authorize, bound size, take a slot,<br/>rebuild spans, force service.name
    API->>Col: Sanitized export (one attempt)
    Col-->>API: 200
    API-->>UI: 200 ExportTraceServiceResponse
    Col->>TB: Browser and server spans, same trace id
```

*Figure 4. Work Flow of One API Call and the Export of its Span*

When the app makes an API call, a CLIENT span is started first, as the root of a new trace. The call is then sent with the user's token and a `traceparent` header built from that span, such that the API continues the same trace and exports its own server spans as usual. Once the response comes back, the span is ended and queued for the next batch. Later, when 100 spans have been collected or the flush interval has passed, the batch is serialized to OTLP/JSON and posted to the relay endpoint of the same API, again with the user's token. The API authorizes the caller, bounds the size of the body, takes a slot, rebuilds the spans with the service name forced, and makes one attempt to forward them to the collector. The collector then delivers both the browser spans and the server spans to the trace backend, where they share the same trace ID.

The design involves three parts, a browser library, a relay endpoint, and a sanitizer. The sample code in the following sections is written in TypeScript for the browser and in Python for the backend. Any language with an OpenTelemetry SDK can implement the same contract.

### 2.2 The Browser Side

#### 2.2.1 One Span per API Call

Every API call goes through a small wrapper, which starts a CLIENT span, runs the request, and ends the span. The code snippet below demonstrates a sample implementation of the wrapper.

```ts
type TraceHeaders = Record<string, string>;

function headersFor(span: Span): TraceHeaders {
  const headers: TraceHeaders = {};
  propagator.inject(trace.setSpan(ROOT_CONTEXT, span), headers, defaultTextMapSetter);
  return headers;
}

function markFailed(span: Span, errorType: string): void {
  span.setAttribute("error.type", errorType);
  span.setStatus({ code: SpanStatusCode.ERROR });
}

export async function withClientSpan<R extends { status: number }>(
  tracer: Tracer,
  method: string,
  url: string,
  run: (headers: () => TraceHeaders) => Promise<R>,
): Promise<R> {
  const { origin, pathname, hostname } = new URL(url);
  const span = tracer.startSpan(
    method,
    {
      kind: SpanKind.CLIENT,
      attributes: {
        "http.request.method": method,
        "url.full": origin + pathname, // no query or fragment
        "server.address": hostname,
      },
    },
    ROOT_CONTEXT, // every call is the root of a new trace
  );

  try {
    const response = await run(() => headersFor(span));
    span.setAttribute("http.response.status_code", response.status);
    if (response.status >= 500) markFailed(span, String(response.status));
    return response;
  } catch (err) {
    markFailed(span, err instanceof Error ? err.name : "Error");
    throw err;
  } finally {
    span.end();
  }
}
```

Several design choices in this snippet need some explanation.

The most important one is that the headers are taken from the span, not from "the active context". The usual way is to make the span active, and let a propagator read the current context when the headers are built. However, many HTTP clients build the headers after one or more `await`s, for example after refreshing a token. In a browser without Zone.js, the active context is gone by then. Building `traceparent` from the span object itself always works. The teams that built their own client tracing reached the same conclusion. Slack passes the trace context explicitly because the implicit context broke under mobile concurrency [2], and Canva does so because the Zone.js needed for the implicit context costs about 33 KB [3].

Secondly, every call starts a new trace. A trace per call is predictable and keeps the traces small. A parent span for a whole user interaction can be added later.

Thirdly, both the query string and the error messages are kept off the span. Queries and fragments often carry user data such as search terms, emails or IDs. Hence `url.full` is only the origin plus the path. For the same reason, only `error.type` (a status code or the class name of an exception) is recorded, as error messages can contain user input.

Finally, a 4xx response is not marked as an error. The server answered, and whether a 404 is a failure is the caller's judgment. Note that the HTTP conventions of OpenTelemetry say a client span should mark a 4xx as an error [17]. So this is a deliberate choice, and it is easy to reverse.

#### 2.2.2 The Exporter

The exporter is a plain OpenTelemetry `SpanExporter`. It serializes a batch of spans to OTLP/JSON, and sends it with a `send` function supplied by the app, which is the same authenticated `fetch` the app uses for every API call. The snippet attached below demonstrates a simplified implementation.

```ts
type Send = (url: string, init: RequestInit) => Promise<Response>;

export class ApiRelayExporter implements SpanExporter {
  constructor(private readonly endpoint: string, private readonly send: Send) {}

  export(batch: ReadableSpan[], resultCallback: (result: ExportResult) => void): void {
    void this.post(batch).then((ok) =>
      resultCallback({ code: ok ? ExportResultCode.SUCCESS : ExportResultCode.FAILED }),
    );
  }

  private async post(batch: ReadableSpan[]): Promise<boolean> {
    try {
      const payload = JsonTraceSerializer.serializeRequest(batch);
      if (!payload) return false;
      const response = await this.send(this.endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
      });
      return response.ok;
    } catch {
      return false; // dropped, never surfaced to the user
    }
  }

  shutdown(): Promise<void> {
    return Promise.resolve();
  }
}
```

The exporter follows four rules:

1. The user's token rides along with the export. There is no separate telemetry credential.
2. Failures are dropped, and never surfaced to the user. If the relay is down, switched off (404) or busy (503), the batch is lost and the next one tries again.
3. Exports are never traced. The `send` function must bypass the traced API wrapper, and the relay route is excluded from tracing on the server. Otherwise every export would create a span, which would in turn create another export.
4. Batches stay small. With 100 spans per export, and well under 2 KiB per request span, a batch stays far below the body limit of the relay.

#### 2.2.3 A Private Tracer

The library builds its own `TracerProvider` with a `BatchSpanProcessor`, and does not register it globally. In this way, other users of OpenTelemetry on the same page, such as a third-party widget or a RUM agent, are not affected. The batch processor in the browser also flushes when the tab is hidden or closed, so the spans from the last few clicks usually make it out.

It is recommended to ship the tracing code as a separate entry point of the app's HTTP client library, with the OpenTelemetry packages as optional peer dependencies, such that the apps that do not trace do not need to install them.

#### 2.2.4 CORS

One detail breaks everything if it is missed. `traceparent` is not a CORS-safelisted request header. Once the browser sends it, every cross-origin API call needs a preflight, and the preflight must list `traceparent` in `Access-Control-Allow-Headers`. If it does not, every API call fails, not just the tracing.

This is better fixed once in the service framework than in each service. Whenever CORS is enabled, the framework adds `traceparent` to the allowed headers. It needs to be added on top of the service's list rather than put into the default list, because a service that configures its own list (to allow `If-Match`, say) replaces the default list and would lose it. On the browser side, sending `traceparent` should have its own switch, so that it is turned on only where the backend is known to accept it. In addition, the header should be sent only to the app's own API origins, as Datadog's `allowedTracingUrls` [6] and OpenTelemetry's `propagateTraceHeaderCorsUrls` do. Otherwise the trace IDs would leak to third parties.

### 2.3 The Relay Endpoint

In section 2.2, we have explained how the browser creates the spans and sends them out. In this section, I am going to focus on the endpoint that receives them. Turning on the relay should take only one call at the place where the service registers its routes, as sketched below.

```python
add_trace_relay(
    app,
    TraceRelayConfig(browser_service_name="my-web-app", permission="orders:read"),
)
```

This adds the route `POST /api/v1/browser-spans`, which handles each export in the following six steps:

1. Authenticate and authorize. The user's token and a permission named by the service are both required. There is no default permission, such that each service decides who may export. A read permission that every role already holds is usually enough.
2. Check the content type. Only OTLP/JSON (`application/json`) is accepted, and anything else gets a 415. Protobuf would be smaller, but JSON is what the browser serializer produces, and it is easier to inspect and sanitize.
3. Bound the body. A declared `Content-Length` over the limit (512 KiB, say) is refused up front with a 413. Then the body is streamed and counted, such that a client that lies about its length is cut off at the same limit. The whole body must arrive within a deadline (15 seconds, say, otherwise 400), so a slow client cannot hold a worker.
4. Take a slot, or shed the load. Only a bounded number of exports (20, say) are handled at once per process. An export that cannot get a slot within a couple of seconds gets a 503 with `Retry-After`. The browser drops that batch, the next batch tries again, and the real traffic of the API is not starved by telemetry.
5. Parse, sanitize, and forward. The sanitizer is discussed in section 2.4.
6. Answer like an OTLP receiver. The response is a 200 with an OTLP `ExportTraceServiceResponse`, and the spans dropped by the sanitizer are reported in `partialSuccess.rejectedSpans`, as defined in the OTLP specification [18].

The code snippet below demonstrates the load-shedding step.

```python
try:
    await asyncio.wait_for(export_slots.acquire(), timeout=MAX_WAIT_FOR_SLOT)
except asyncio.TimeoutError:
    raise HTTPException(
        status_code=503,
        detail="The trace relay is busy; try again shortly",
        headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
    ) from None
try:
    ...  # read body, sanitize, forward
finally:
    export_slots.release()
```

One thing to note with Python's asyncio is that the semaphore should be created when the app starts (in its lifespan hook), not when the route is registered. An asyncio primitive binds to the event loop it first waits on, and that loop does not exist yet at import time.

For the forwarding, the relay uses the same OTLP/HTTP URL as the service's own exporter, computed by the same code, such that the relay cannot drift to a different collector. If the service exports over gRPC, or tracing is turned off, the route is not registered at all. The exports from the browser then get a 404 and are dropped.

The relay makes exactly one attempt to forward. Losing a batch of debugging spans now and then is acceptable, whereas retrying would multiply the load on a collector that is already struggling. For the same reason, a circuit breaker stops the calls to a collector that keeps failing. The outcomes of the collector are mapped to the statuses that tell the browser something useful, as listed in Table 2.

| Situation | Response |
|---|---|
| Every span forwarded | 200 `{}` |
| Some spans dropped by the sanitizer | 200 with `partialSuccess.rejectedSpans` |
| Wrong content type / body too large / body too slow or not JSON / not shaped like an OTLP export | 415 / 413 / 400 / 422 |
| No slot free; collector answered 429 or 503; circuit open | 503 + `Retry-After` |
| Collector timed out | 504 |
| Collector answered 5xx, or unreachable | 502 |
| Collector answered another 4xx | 500 (the relay built a bad request, which is a server bug, not the browser's fault) |

*Table 2. Status Codes Returned by the Relay Endpoint*

### 2.4 The Sanitizer

The sanitizer is the core of the design. Any signed-in user can call the relay, from the real app or with `curl`. In other words, whatever arrives at the relay is attacker-controlled input headed for a shared trace store, even though it comes from your own frontend. Accordingly, the sanitizer never passes a span through. Instead, it builds a new span from the fields it recognizes and checks.

It is recommended to make the sanitizer a pure function, with no I/O and no dependency on the framework, such that it is easy to test exhaustively and to port to other languages. The snippet below shows how it is used.

```python
policy = SpanPolicy(service_name="my-web-app", environment="production")
try:
    outcome = sanitize_export(json.loads(body), policy)
except MalformedExportError as err:
    ...  # 422, naming err.path
if outcome.kept:
    ...  # forward outcome.export; report outcome.dropped as partial success
```

The sanitizer enforces the following eight rules:

1. The resource is replaced, not filtered. `service.name` and `deployment.environment` come from the policy on the server, whatever the browser claimed. Hence a user cannot make the spans appear to come from another service or another environment. Only `service.version` and the `telemetry.sdk.*` identity are copied, and only if they match a strict pattern.
2. Attributes are allowlisted by prefix, for example `http.`, `url.`, `server.`, `network.`, `user_agent.`, `error.`, `exception.`, `component` and `ui.`, plus any prefixes the service adds. Everything else is dropped silently.
3. Only scalar values survive, namely strings, booleans, integers and doubles. Arrays and nested maps are dropped, and strings and names are truncated (to 1024 and 128 characters, say).
4. Counts are capped, for example at most 500 spans per export, and 50 attributes and 20 events per span. The spans past the cap count as rejected.
5. IDs must be well formed, that is, a trace ID of 32 hex characters and a span ID of 16 hex characters, never all zeros.
6. Timestamps must be plausible. The start must be no later than the end, and both must fall within a window around the server's clock (12 hours back and 5 minutes ahead, say). This allows for the clock skew of the browser, but blocks the spans dated 1970 or 2099, which would pollute time-range queries and retention. Events must fall within their span.
7. Links and `traceState` are dropped. Links could point into traces the user has no business touching, and `tracestate` is free-form vendor data.
8. Unknown fields are ignored, not refused. OTLP requires receivers to ignore unknown fields [18], and exporter upgrades add new ones. Refusing them would break every UI at its next dependency upgrade.

A document that is not shaped like an OTLP export at all, such as an array instead of an object, or a `spans` field that is not a list, raises an error naming the offending field, and the relay answers with a 422.

It is also important to understand what the sanitizer cannot do. Within the above bounds, the name, timings, IDs and attribute values of a span are still the sender's word. A malicious user could send fake but well-formed spans under the app's name, or attach spans to a trace ID they observed in their own requests. This holds for every approach discussed in section 1.3, and the relay only narrows what such a span can contain. The spans are labelled as the browser app's, so nobody mistakes them for backend truth. Every export is tied to an authenticated user, and the worst outcome is noise in a debugging tool, not a change in the behavior of the system.

## 3. Putting the Design into Practice

### 3.1 Shared Libraries

The three parts belong in shared code, not in each app. The sanitizer fits in the organization's OpenTelemetry helper library, as a pure function that is tested once. The endpoint, the limits and the forwarding fit in the service framework, behind one call, with the HTTP client it needs put behind an optional extra, such that the services that do not relay do not install it. The browser exporter, the tracer and the per-request span fit in a separate entry point of the frontend HTTP client.

Each app is then left with only a service name, a permission and a feature flag. Input handling that matters for security is the code you most want written and reviewed once. Every team that adopts the pattern inherits the same limits, status mapping and sanitizer rules, instead of each writing slightly different ones.

### 3.2 Rollout

Both halves should be put behind switches, and turned on in the following order:

1. The backend goes first. In each environment, the relay is turned on in the API service. While it is off, the route does not exist.
2. The browser goes next. Span export is turned on in the web app. If the backend is not ready, the exports get a 404 and are dropped. The user sees nothing, and the API calls are not affected.
3. `traceparent` has its own switch, separate from span export. Sending the header needs only the CORS change, while exporting spans needs the relay.

It is recommended to start in the development and test environments. Once a trace started in the UI shows the span of the app in front of the spans of the API and the services it calls, the change can be promoted.

### 3.3 Feasibility

To verify the design, we built a prototype with the stock OpenTelemetry JavaScript packages and a Python backend, and ran it end to end through a real collector. The spans of the browser appeared under the app's own service name, in the same trace as the spans of the backend. Using only the packages needed for request spans added a few tens of kilobytes to the main bundle of the app, and far less once gzipped. For comparison, Canva measured 107 KB for the full stock SDK, and wrote an SDK of its own of 16 KB [3]. The relay endpoint and the sanitizer together came to a few hundred lines of code.

## 4. Trade-offs and Possible Extensions

While the authenticated trace relay avoids the gaps listed in Table 1, it has its own limitations.

The major limitation is that it works for signed-in users only. Login pages, public pages and the errors before sign-in send nothing. This is fine for internal tools and the apps behind a login. A public site would need a second path for its anonymous pages, such as a narrowly scoped, revocable, ingest-only key, kept separate from the relay.

The second limitation is that the API carries the telemetry load. Each export is a request that an API instance must authenticate, parse and forward. The concurrency cap and the fast 503s bound it, and batching keeps it low, but it is real work alongside the real traffic. Approaches A to C put that load on infrastructure built for it.

In addition, one relay is needed per backend stack. Each service framework (each language) needs its own endpoint, while a public collector or a proxy is a single endpoint for the whole organization. Keeping the sanitizer a small pure function makes it cheap to port. Finally, the design covers request spans only. Commercial RUM agents also capture page loads, Core Web Vitals, errors, sessions and replays. The relay can carry more span types, but each of them must be built.

The design can be extended in several directions:

1. Per-user rate limits. The design caps the exports per instance, so one noisy client can use up the slots of an instance (slowing the exports of other users, never their API calls). Elastic limits RUM per client IP [10] and Grafana Alloy per app [9]. For the relay, a limit keyed on the subject of the token fits better, and it cannot be spoofed with `X-Forwarded-For`.
2. Sampling. Every API call produces a span, which is fine at modest volume. Slack sampled the client traces at 1% to match its backend [2], and Canva at 5% while always sending a small summary span, such that the dashboards stay accurate [3]. A busy app can add head sampling in the browser, with the backend honoring the sampled flag in `traceparent`.
3. A shared relay service. Instead of one relay per backend, a single shared service could centralize the limits and the load, at the cost of another hop and a service that must accept the users of every app.
4. User-interaction spans. A click can become a parent span over the API calls it triggers. This needs a way to carry the parent across async UI code without Zone.js.
5. Marking 4xx as errors. As mentioned in section 2.2.1, the HTTP conventions of OpenTelemetry mark a 4xx response as an error on a client span [17], and the browser side can follow them.

## 5. Conclusion

Getting the browser into the trace is a common problem, and the hard part of it is getting the spans out of the browser without a credential in the page or a new public endpoint. In this article, the authenticated trace relay is described as a solution to this problem. The browser sends its spans through the authenticated channel it already has with its API, and the API treats them as untrusted input, rebuilding every span under a server-side policy before forwarding it to the collector. To demonstrate the pattern, a reference design of the browser library, the relay endpoint and the sanitizer is presented and explained, together with some sample code. The practical details that are easy to miss, such as building `traceparent` from the span itself, the CORS preflight, dropping failed exports quietly, never tracing the exports, and rolling out the backend first, are also discussed. The pattern is suitable for the apps behind a login, and its trade-offs and possible extensions are summarized at the end.

## References

1. W3C. Trace Context. W3C Recommendation, https://www.w3.org/TR/trace-context/
2. Slack Engineering. Client Tracing: Understanding Mobile and Desktop Application Performance at Scale. https://slack.engineering/client-tracing-understanding-mobile-and-desktop-application-performance-at-scale/
3. Canva Engineering. End-to-end Tracing. https://www.canva.dev/blog/engineering/end-to-end-tracing/
4. Honeycomb. Observable Frontends: the State of OpenTelemetry in the Browser. https://honeycomb.io/blog/observable-frontends-opentelemetry-browser
5. Splunk. Visibility of RUM Tokens. Splunk Observability Cloud Documentation, https://help.splunk.com/en/splunk-observability-cloud/digital-experience-monitoring/real-user-monitoring/visibility-of-rum-tokens
6. Datadog. Connect RUM and Traces. Datadog Documentation, https://docs.datadoghq.com/real_user_monitoring/correlate_with_other_telemetry/apm/
7. Grafana Labs. Frontend Observability. Grafana Cloud Documentation, https://grafana.com/docs/grafana-cloud/observe-and-act/monitor-applications/frontend-observability/
8. Honeycomb. Ingest-only API Keys. https://www.honeycomb.io/blog/ingest-only-api-keys
9. Grafana Labs. faro.receiver. Grafana Alloy Documentation, https://grafana.com/docs/alloy/latest/reference/components/faro/faro.receiver/
10. Elastic. Configure Anonymous Authentication. Elastic Observability Documentation, https://www.elastic.co/docs/solutions/observability/apm/configure-anonymous-authentication
11. Elastic. EDOT Browser behind a Reverse Proxy. Elastic Documentation, https://www.elastic.co/docs/reference/opentelemetry/edot-sdks/browser/proxy-cors
12. Honeycomb. Honeycomb Distribution for the Browser. Honeycomb Documentation, https://docs.honeycomb.io/send-data/javascript-browser/honeycomb-distribution
13. New Relic. OpenTelemetry Best Practices for Browser Apps. New Relic Documentation, https://docs.newrelic.com/docs/more-integrations/open-source-telemetry-integrations/opentelemetry/best-practices/opentelemetry-best-practices-browser
14. Datadog. Proxy Your Browser RUM Data. Datadog Documentation, https://docs.datadoghq.com/real_user_monitoring/guide/proxy-rum-data/
15. Sentry. Tunneling. Sentry Documentation, https://docs.sentry.io/platforms/javascript/configuration/tunneling/
16. OpenTelemetry. OIDC Authenticator Extension. OpenTelemetry Collector Contrib, https://pkg.go.dev/github.com/open-telemetry/opentelemetry-collector-contrib/extension/oidcauthextension
17. OpenTelemetry. Semantic Conventions for HTTP Spans. https://opentelemetry.io/docs/specs/semconv/http/http-spans/
18. OpenTelemetry. OTLP Specification. https://opentelemetry.io/docs/specs/otlp/
