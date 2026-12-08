---
title: "LLM Gateways: What They Are, Why They Matter, and Whether to Build or Buy"
date: 2026-12-07 20:00:00 -0500
categories: [Machine Learning, LLM]
tags: [llm, llm-gateway, ai-gateway, litellm, portkey, truefoundry, build-vs-buy, observability, guardrails]
description: "What an LLM gateway is, how a request flows through one, why it matters, the trade-offs of building versus buying, and a comparison of four gateways through three lenses: observe, control and secure."
---

## Introduction

Most organizations meet large language models one application at a time. A chat assistant is set up for employees, a coding agent is rolled out to engineers, a support bot is wired into Slack, and a backend service starts summarizing documents in a nightly batch job. Each of these is reasonable on its own. Taken together, they produce a familiar picture: *provider keys copied into every application*, *no single answer to "how much did we spend on models last month, and on what?"*, *guardrails implemented differently, or not at all, in each codebase*, and *an outage at one provider taking down every application that happened to hard-code it*.

The architectural answer to this picture is the ***LLM gateway***: a single entry point through which every model and tool call in the organization passes, and at which the organization can see, control and secure that traffic. The idea is not new. It is the API gateway pattern (Richardson, 2018) applied to a kind of traffic with unusual properties. What has changed over the past two years is that the gateway has gone from a convenience to a necessity, as agents and coding assistants have multiplied the number of callers and the volume of tokens they consume.

In this article, I am going to introduce what an LLM gateway is, walk through the life of a single request inside one, and explain why the component matters. I will then discuss the trade-offs between building a gateway in-house, adopting an open-source one, and buying a commercial product. Finally, I will summarize an evaluation I carried out of four gateway products (Actualyze, Portkey, TrueFoundry and LiteLLM) against seven must-have criteria and three lenses.

## 1. What an LLM gateway is

### 1.1 Definition

An ***LLM gateway*** is a reverse proxy that sits between the applications that call language models and the providers that serve them. Applications send requests to one endpoint, almost always one that speaks the OpenAI-style API, and the gateway forwards each request to the right model deployment, applying policy on the way in and on the way back. In recent products the same endpoint also fronts tools exposed through the Model Context Protocol, MCP (Anthropic, 2024), and agents exposed through the Agent2Agent protocol, A2A (A2A Project, 2025), so that "every model call" increasingly means "every model, tool and agent call".

Three properties follow from that position in the architecture, and the rest of this article depends on them:

- **Single point of enforcement.** Because every request passes through the gateway, a policy configured there applies to every application at once, including applications written by teams who never read the policy.
- **Credential custody.** Applications authenticate to the gateway with their own identity; only the gateway holds the provider credentials. A leaked application key can be revoked in one place and never exposes a provider account.
- **Provider indirection.** Applications ask for a model by name, not for a specific deployment at a specific provider. The gateway is free to route, retry, fail over or switch providers without any client changing.

### 1.2 How it differs from an API gateway

A conventional API gateway already offers authentication, rate limiting and routing, so it is natural to ask why a separate category exists. One major issue is that LLM traffic breaks several assumptions conventional gateways are built on:

- **Cost is measured in tokens, not requests.** Two requests to the same endpoint can differ in cost by three orders of magnitude. Rate limits and budgets must therefore be expressed in tokens per minute (TPM) and in currency, and the true cost of a call is known only after the response arrives.
- **The payload is the risk.** A conventional gateway rarely inspects request bodies. For LLM traffic, the body is where personal data leaks out and where prompt injection comes in (OWASP, 2025), so content inspection on both directions is a core function rather than an add-on.
- **Responses are slow and streamed.** A single call can take tens of seconds and arrive as a stream of server-sent events, which complicates timeouts, retries and any check that needs to see the whole response.
- **Providers fail in model-specific ways.** Throttling (HTTP 429), regional capacity shortfalls and model deprecations are routine. Routing therefore has to understand that two deployments of different models can be acceptable substitutes for each other.

### 1.3 Three lenses: Observe, Control, Secure

Throughout this article we look at gateways through three lenses, and it is worth fixing them now:

- **Observe: see what is going on.** Per-request records of who called which model with how many tokens at what cost; traces and metrics exported to the organization's own observability stack; an audit trail of administrative changes.
- **Control: decide what is allowed to happen.** Which users, teams and keys may use which models; budgets and rate limits; routing, retries, fallbacks and caching.
- **Secure: protect what goes in and out.** Single sign-on and role-based access instead of shared keys; guardrails on input and output; provider credentials that never leave the gateway; control over where prompts and logs are stored.

Two further capabilities belong to none of the lenses but are prerequisites for all of them. For convenience, we call them ***foundations***: an OpenAI-compatible API, so that applications can adopt the gateway by changing a base URL, and native support for the model providers the organization actually depends on.

## 2. The anatomy of a request

### 2.1 The architecture

Figure 1 shows the generic architecture. On the left are the callers: chat assistants, coding agents, messaging bots, backend services and agent frameworks. On the right are the models and tools: hosted model APIs, self-hosted models, MCP tool servers and A2A agents. In the middle, every request passes through seven steps, coloured by the lens each one serves, and the gateway keeps a small amount of state to make those steps possible.

![Architecture of an LLM gateway: callers on the left, models and tools on the right, and seven steps inside the gateway, four on the request path and three on the response path, coloured by the Secure, Control and Observe lenses. Beneath them, the state the gateway keeps, and an observability stack that receives telemetry asynchronously](/assets/img/posts/llm-gateways/fig-1-gateway-architecture.png)
*Figure 1. Generic architecture of an LLM gateway. Steps 1 to 4 run on the request, steps 5 to 7 on the response; each step is coloured by the lens it serves.*

### 2.2 Seven steps

On the way in, the gateway performs four steps:

1. **Authenticate.** The gateway establishes who is calling, from a ***virtual key*** (a gateway-issued key that maps to a user, team or application) or from a single sign-on token issued by the organization's identity provider. The result is an identity with a set of permissions attached.
2. **Input guardrails.** The prompt is checked before any model sees it: personal data may be masked or rejected, prompt-injection attempts blocked, and organization-specific rules applied. Common building blocks include Microsoft Presidio for personal data (Microsoft, 2024) and managed services such as Amazon Bedrock Guardrails (AWS, 2026). My earlier post, [LLM Guardrails: What They Are, Why They Matter, and How to Build Your Own](/posts/llm-guardrails-what-why-how/), covers these checks in depth.
3. **Policy check.** The gateway confirms that this identity may use the requested model, that its budget is not exhausted, and that it is within its TPM and requests-per-minute (RPM) limits.
4. **Route.** The request is forwarded to a concrete deployment, signed with the gateway's own provider credential. Routing may load-balance across regions, retry on transient errors, fall back to a different model, or return a cached response without calling a model at all.

On the way back, three more:

5. **Output guardrails.** The response is checked for leaked personal data, disallowed content or, for structured output, conformance to the expected schema.
6. **Meter usage and cost.** The provider reports token usage; the gateway multiplies it by the price in its model catalogue and attributes the cost to the user, team and application.
7. **Log and trace.** A span, metrics and, where relevant, an audit event are emitted, ideally following the OpenTelemetry semantic conventions for generative AI (OpenTelemetry, 2025) so that they land in the organization's existing observability stack.

The state beneath the steps in Figure 1 is modest but important: *keys, users and teams with their model access lists*, *shared counters for budgets and rate limits plus the response cache*, *provider credentials in a secrets vault*, and *a model catalogue with deployments, regions and prices*. In practice this usually means a relational database and a shared cache such as Redis, which is the first hint of the operational cost we return to in Section 4.

### 2.3 A request in time

Figure 1 shows where things happen; it does not show when. Figure 2 follows a single request through the gateway as a sequence diagram, including the case that justifies much of the gateway's existence: the primary model deployment is throttled, and the request still succeeds.

![Sequence diagram with seven participants: application, LLM gateway, guardrails, policy and spend store, primary model, fallback model and telemetry. The request is authenticated, checked by input guardrails, checked against policy, forwarded to the primary model which returns 429, retried and failed over to the fallback model, checked by output guardrails, metered, returned to the application, and finally traced asynchronously](/assets/img/posts/llm-gateways/fig-2-request-sequence.png)
*Figure 2. One request through the gateway, including a failover from a throttled primary deployment to a fallback. Coloured bands mark the Secure, Control and Observe phases.*

Four design observations follow from the sequence, and each of them is a question worth asking of any gateway:

- **Cheap checks come first.** Authentication, input guardrails and the policy check all run before the first token is purchased. A blocked prompt or an exhausted budget costs nothing, which is exactly why these checks belong in front of the provider rather than behind it.
- **Failover is invisible to the caller.** The application in Figure 2 never learns that deployment A failed. That property only holds if the fallback model is an acceptable substitute, which is a product decision the gateway configuration must encode, not something the gateway can infer.
- **Streaming is in tension with output guardrails.** An output check that needs the whole response cannot run until the stream has finished, by which point the caller has already seen the tokens. Gateways resolve this either by buffering (at a latency cost) or by checking incrementally (at a precision cost), and it is worth knowing which one a product chooses.
- **Telemetry leaves the hot path.** Spend recording must be accurate, but exporting spans and metrics should be asynchronous, so that an outage in the observability stack never becomes an outage of the gateway.

### 2.4 What a gateway is not

Because the gateway sees every request, there is a temptation to make it responsible for everything. It is worth drawing the boundary explicitly. ***Conversation memory***, ***conversation search***, ***agent building*** and ***agent hosting*** are application concerns. A gateway can store memory entries and logs, but deciding what is worth remembering, and what to load back into a given prompt within its token budget, is application logic. Several gateway products have begun to add such features; in our experience they are the least mature parts of each product, and treating them as optional keeps the gateway small, fast and replaceable.

## 3. Why an LLM gateway matters

### 3.1 Life without a gateway

Without a gateway, each of N applications integrates directly with each of the M providers it uses. Every one of those N × M integrations carries its own credential, its own retry logic, its own logging and, if the team was diligent, its own guardrails. The consequences are predictable:

- **Credential sprawl.** Provider keys live in many repositories, CI systems and environment files. Rotating one is a coordination exercise; knowing which application leaked one is often impossible.
- **Unattributable spend.** Provider invoices are aggregated per account. Answering "which team, which application, which user?" requires each application to log its own usage consistently, which in practice none do.
- **Inconsistent safety.** Personal-data masking and injection defences exist where someone remembered to add them, and differ in quality where they exist.
- **Brittle availability.** A throttled or degraded provider becomes an outage for every application that hard-coded it, and switching providers is a code change in N places.

### 3.2 What centralization buys

A gateway converts each of those problems into a configuration change in one place. Through the three lenses:

- **Observe.** Every request produces a record with identity, model, tokens and cost, so spend can be attributed per user, team and application from day one. Exporting traces through OpenTelemetry means the gateway's data joins the rest of the organization's telemetry rather than living in a separate dashboard.
- **Control.** Model access becomes a policy rather than a convention; budgets and rate limits stop a runaway agent loop before it becomes an invoice; routing and fallbacks turn provider incidents into latency blips; a response cache removes the cost of identical requests entirely.
- **Secure.** Users sign in with the company identity provider, so leaving the company revokes model access with everything else. Guardrails apply uniformly. Provider credentials exist in one vault, used by one service.

There is also a strategic benefit that does not fit neatly in any lens: ***optionality***. When every application speaks one API to one endpoint, adopting a new model or provider is a catalogue entry, not a migration.

### 3.3 What it costs

A gateway is not free, and an honest tutorial should say so. Three costs apply whichever way the gateway is obtained:

- **Latency.** Every step in Figure 1 adds time. Authentication and policy checks typically add milliseconds; guardrails that call another model can add hundreds. Measure the overhead at the 50th and 95th percentile on real traffic before committing.
- **A new single point of failure.** If every application depends on the gateway, the gateway must be operated as a tier-one service: multiple replicas behind a load balancer, a highly available database and cache, monitoring and on-call.
- **A concentrated target.** The gateway holds every provider credential and sees every prompt. Its own vulnerabilities, misconfigurations and administrator accounts deserve the scrutiny that position implies.

## 4. Build or buy

### 4.1 The options

Once an organization accepts that it needs a gateway, the question becomes how to obtain one. There are four realistic options:

1. **Build in-house.** Write and operate a gateway tailored to the organization's needs.
2. **Adopt an open-source gateway.** Run an existing project, such as LiteLLM, in the organization's own cloud account, optionally with a commercial licence for enterprise features.
3. **Buy a hybrid product.** The vendor provides a gateway that runs in the organization's account (the ***data plane***) and a management service that runs in the vendor's cloud (the ***control plane***).
4. **Buy a hosted SaaS product.** The vendor runs everything; applications send their traffic to the vendor's endpoint.

The first two options share a deployment model, and the last two differ mainly in where data lives. Figure 3 sets the three deployment models side by side, because for many organizations the location of prompts and logs decides the question before any feature comparison begins.

![Three panels comparing self-hosted, hybrid and hosted SaaS gateways. In self-hosted, apps, gateway, admin and logs all sit in the organization's cloud account and nothing runs in the vendor cloud. In hybrid, the gateway data plane is in the organization's account while the control plane, dashboards and, by default, request logs are in the vendor cloud. In hosted SaaS, every prompt crosses into the vendor cloud](/assets/img/posts/llm-gateways/fig-3-deployment-models.png)
*Figure 3. Three deployment models and where prompts, logs and configuration live in each.*

### 4.2 Building in-house

Building a gateway is attractive for good reasons. A first version that proxies OpenAI-style requests to one provider, authenticates callers and records usage can be written in days, and it fits the organization's identity system, infrastructure and conventions exactly.

**Advantages:**

- **Exact fit.** Domain-specific behaviour, such as custom request transformations, workflow-specific retry semantics or integration with an internal entitlement system, can be implemented directly rather than bent into a vendor's extension points.
- **Full data control.** Prompts, responses and logs stay in the organization's account and in its own schema, with no third party in the path.
- **No licence cost and no vendor risk.** There is no vendor to be acquired, to change its pricing or to discontinue a feature.
- **Deep understanding.** The team that builds the gateway understands every failure mode, which shortens incidents.

**Disadvantages:**

- **The long tail is long.** The first version covers perhaps a third of what a production gateway needs. Per-user budgets, TPM limits backed by shared counters, fallback chains across models, semantic caching, pluggable guardrails, SSO and SCIM, an admin interface, an audit log, MCP and A2A support: each is a project, and the commercial and open-source gateways already have all of them.
- **Provider churn never stops.** New models, new pricing, new API surfaces (the Responses API, batch endpoints, provider-specific features) and deprecations arrive monthly. Keeping the adapter layer and the price catalogue current is permanent work.
- **Security assurance is on the builder.** A component that holds every provider credential needs threat modelling, penetration testing and timely patching, none of which comes for free with home-grown code.
- **Opportunity cost.** Engineers maintaining commodity proxy features are not building the applications that the gateway exists to serve.

Building tends to make sense when the organization's requirements are genuinely unusual, when it has a platform team with the capacity to run a tier-one service indefinitely, or when regulatory constraints rule out every alternative. It makes less sense as a default.

### 4.3 Adopting an open-source gateway

Open-source gateways, of which LiteLLM is the most widely deployed (LiteLLM, 2026; see also my [hands-on LiteLLM tutorial](/posts/litellm-by-worked-example/)), occupy the middle ground. The organization runs the software in its own account, so the data-location properties match an in-house build, but the feature set is inherited.

**Advantages:**

- **Most of the long tail on day one.** Virtual keys, teams, budgets, rate limits, routing with fallbacks, caching, cost tracking, guardrail integrations, an admin interface and MCP and A2A gateways are typically available immediately.
- **Data stays home.** Prompts, logs and spend records live in the organization's own database.
- **Low lock-in.** Clients speak the standard OpenAI-style API, so replacing the gateway later means changing a base URL.
- **Extensible.** Custom authentication hooks, custom guardrails and callbacks allow organization-specific behaviour without forking.

**Disadvantages:**

- **The operating burden remains.** High availability (replicas, database, Redis, load balancer), upgrades, patching and on-call are the organization's responsibility, exactly as with an in-house build.
- **Fast release cadence.** Projects in this space ship very frequently. Pinning an exact version and re-testing before each upgrade is mandatory, and security advisories must be tracked; several have been published for proxy, authentication and MCP code in popular projects.
- **Open-core boundaries.** Many open-source gateways are ***open core***: production use is free, but specific enterprise controls are licensed. For LiteLLM at the time of writing these include SSO beyond a small number of users, SCIM and identity-provider tokens, the audit log of administrative changes, and guardrails configured per key. These are precisely the controls an enterprise tends to need, so the licence question should be settled early.

A common pattern, and one worth considering explicitly, is to adopt an open-source gateway for the commodity core and build only the thin, organization-specific layers around it.

### 4.4 Buying a commercial product

Commercial gateways come in the hybrid and hosted SaaS forms of Figure 3. Both shift most of the engineering and part of the operations to the vendor.

**Advantages:**

- **Fastest time to value.** SSO, dashboards, guardrails and routing are configured rather than built or assembled, and a hosted product needs no infrastructure at all.
- **Less to operate.** The vendor runs the control plane and, for SaaS, the data plane too, including upgrades and much of the security assurance (certifications such as SOC 2 and ISO 27001 are commonly available).
- **Vendor support and roadmap.** New providers and features arrive without internal effort, and there is someone to call during an incident.

**Disadvantages:**

- **Data leaves the account.** In hosted SaaS, every prompt and response passes through the vendor's cloud. In hybrid products, prompts stay in the organization's account, but configuration, key metadata, dashboards and in some products request logs are held by the vendor by default.
- **Vendor risk.** The market is young and consolidating. Vendors are acquired, change pricing or pivot; a gateway in the path of every request makes that risk operational rather than merely commercial.
- **Pricing.** Pricing is frequently by quote, and may be per token processed, per user, or per production gateway instance. Per-token pricing in particular scales with exactly the usage growth the gateway is meant to enable.
- **Fit.** Organization-specific behaviour must be expressed through the vendor's extension points (webhooks, policy languages, plugins), which may or may not be sufficient.

### 4.5 Costs that do not go away

Some costs are frequently attributed to one option when in fact they belong to all of them. Table 1 summarizes which responsibilities each option leaves with the organization.

| Responsibility | Build in-house | Open source, self-hosted | Hybrid | Hosted SaaS |
|---|---|---|---|---|
| Write and maintain features | You | Vendor/community; you build gaps | Vendor | Vendor |
| Run the data plane (HA, scaling) | You | You | You | Vendor |
| Patch and upgrade | You | You (pin and re-test) | Shared | Vendor |
| Keep provider adapters and prices current | You | Community; you verify | Vendor | Vendor |
| Configure policy, budgets, guardrails | You | You | You | You |
| Decide what "acceptable fallback" means | You | You | You | You |
| Monitor latency overhead and availability | You | You | You | You |
| Hold prompts and logs | You | You | You (by default, partly vendor) | Vendor |

*Table 1. Responsibilities left with the organization under each option.*

The last four rows are the important ones. Whatever the option, someone in the organization still owns the policies, still decides which models may substitute for which, and still answers for the gateway's latency and availability. Buying removes engineering work; it does not remove ownership.

### 4.6 A way to decide

Accordingly, we suggest working through four questions in order, since each one can settle the matter before the next is asked:

1. **Where must prompts and logs live?** If they may not leave the organization's account, hosted SaaS is ruled out, and hybrid products must be checked for whether request logs can be kept in the organization's own storage.
2. **Which must-haves are non-negotiable?** Define a short pass/fail list (Section 5.1 gives ours) and eliminate any option that fails it. Features that are "on the roadmap" or "undocumented" count as missing.
3. **Can the organization run a tier-one service?** If there is no team for on-call, patching and upgrades, the self-hosted options carry a risk that no feature list can offset.
4. **What is genuinely unique?** List the behaviours that no product offers. If the list is short, adopt or buy the core and build those behaviours as thin layers around it. If it is long and central to the business, building becomes defensible.

In our own analysis, the gateway core of authentication, policy, routing, metering and tracing turned out to be a commodity that several products implement well. The differentiation, and therefore the case for internal engineering, lay above the gateway: in context management, capability catalogues and the applications themselves.

## 5. Comparing four gateways

### 5.1 Method

The comparison below covers four products: **Actualyze** (hosted SaaS), **Portkey** (hybrid), **TrueFoundry** (hybrid) and **LiteLLM** (self-hosted, with an Enterprise licence). Enterprise plans were assumed throughout. Each product was first checked against seven pass/fail ***must-haves***, where a partial result counts as not met; the three lenses were then rated separately as Strong, Partial or Gap. The ratings are judgment calls based on documentation, vendor conversations and, where noted, our own tests, and they reflect the state of each product in December 2026.

| # | Must-have | What it takes to pass | Lens |
|---|---|---|---|
| 1 | Identity & access | Users sign in with company SSO; permissions decide who may call which models and routes | Secure |
| 2 | API compatibility | OpenAI-compatible API (chat completions and Responses), streaming and batch, so applications switch by changing a URL | Foundation |
| 3 | Routing & fallbacks | Retries plus fallback chains to another model or deployment when a provider fails | Control |
| 4 | Quotas & budgets | Spend and rate limits per user, not only per team or key | Control |
| 5 | Custom guardrails | The organization's own rules on input and output, beyond built-in PII masking | Secure |
| 6 | Primary model sources | Native support for the providers the organization depends on most; in our case, both Amazon Bedrock APIs (Bedrock Runtime and Bedrock Mantle) | Foundation |
| 7 | Observability & audit | OpenTelemetry export into the organization's own stack, plus an audit trail | Observe |

*Table 2. The seven must-haves. Criterion 6 is specific to our environment; readers should substitute their own primary providers.*

### 5.2 How each product implements the seven steps

Table 3 maps each product onto the seven steps of Figure 1. It is the most compact way we found to compare products that describe themselves in very different vocabulary.

| Step | Actualyze | Portkey | TrueFoundry | LiteLLM |
|---|---|---|---|---|
| 1 Authenticate | SSO via SAML/OIDC, SCIM | SSO via OIDC/SAML, RBAC | SSO via OIDC/SAML, SCIM, RBAC | Virtual keys, SSO/JWT, SCIM (Enterprise) |
| 2 Input guardrails | PII masking; custom rules undocumented | Webhook checks, Bedrock Guardrails | Custom hooks, Cedar/OPA policies, Bedrock Guardrails | Presidio PII, custom code |
| 3 Policy check | Team budgets; per-user undocumented | Per-user budgets via metadata policy | Per-user rules with overrides | Model access, budgets, TPM/RPM per key, user, team, org |
| 4 Route | Virtual Models failover, trained smart router | Fallback, retries, load balancing, conditional routing, cache | Routing by weight, latency or priority; cache | Load balancing, retries, fallbacks, cooldowns; cache |
| 5 Output guardrails | PII masking; custom rules undocumented | Webhook and LLM-based checks | Custom hooks, Bedrock Guardrails | Bedrock Guardrails, custom code |
| 6 Meter usage & cost | Own rates; unpriced costs flagged | Model catalogue, custom pricing | Catalogue, custom pricing per model | Spend per key, user, team, org |
| 7 Log & trace | OTLP export to SIEM, append-only audit trail | OpenTelemetry, audit logs | OpenTelemetry metrics and traces, audit logs | OpenTelemetry, Prometheus, audit logs (Enterprise) |
| Runs in | Vendor cloud only | Data plane in your account; control plane in vendor cloud | Data plane in your account; request logs to vendor by default | Entirely in your account |

*Table 3. How each product implements the seven steps of Figure 1, as of December 2026.*

### 5.3 Product notes

**Actualyze: good visibility, but every prompt leaves the account.** Actualyze is offered as hosted SaaS only (Actualyze, 2026), so every prompt and log passes through the vendor's cloud. Its observability is strong: OTLP export to a SIEM, an append-only audit trail, and a model catalogue with the customer's own rates in which unpriced costs are flagged rather than silently zeroed. Its routing is distinctive, with "Virtual Models" that fail over between deployments and a trained router that picks the cheapest capable model per request. Against the must-haves, however, it meets three of seven: Bedrock Mantle is not supported, API compatibility is partial, and per-user budgets and custom guardrail rules are not documented. It lists SOC 2, ISO 27001, HIPAA and GDPR compliance. The vendor is an early-stage startup, and pricing is per token processed, by quote.

**Portkey: all three lenses covered, with one item to confirm.** Portkey's hybrid deployment keeps the gateway and therefore all prompt traffic in the customer's account, while its control plane holds configuration, key metadata and dashboards (Portkey, 2026). It rates Strong on all three lenses: SSO through Okta or Entra with role-based access; guardrails through webhooks, LLM-based checks and Bedrock Guardrails; per-user budgets through a metadata policy on the Enterprise plan; and a full routing feature set including simple and semantic caching. It meets six of seven must-haves, with Bedrock Mantle support undocumented at the time of evaluation and therefore to be confirmed. Two commercial points deserve attention: Portkey has been owned by Palo Alto Networks since May 2026, which ties its roadmap to that company's AI security portfolio, and Enterprise pricing is by quote with an additional fee per production gateway.

**TrueFoundry: all seven must-haves, with a question about logs.** TrueFoundry meets all seven must-haves, and Bedrock Mantle support was verified in our tests (TrueFoundry, 2026). Its policy features are among the most flexible in the comparison: custom guardrail hooks, Cedar and OPA policy languages, and per-user rules with per-user overrides. It also has native support for SageMaker endpoints, including inference components, which matters to organizations hosting their own models on AWS. The caveat is in the Secure lens: although the gateway runs in the customer's account, request logs are stored in TrueFoundry's control plane by default, and whether they can be kept entirely in the customer's own storage needs to be confirmed per contract. Published pricing at the time of writing was $25 per user per month for the Pro tier, with Enterprise by quote.

**LiteLLM: all three lenses covered and nothing leaves the account, but the customer runs it.** LiteLLM meets all seven must-haves, with Bedrock Mantle, SageMaker and Ollama verified in our tests, and it is the only product in the comparison that keeps every component in the customer's account (LiteLLM, 2026). Its controls are the most granular: virtual keys, teams and organizations with model access lists, and budgets and TPM/RPM limits at every one of those levels. Observability includes spend logs in Postgres, OpenTelemetry traces, Prometheus metrics and logging callbacks to tools such as Langfuse, Datadog and S3. The trade-off is the operating burden of Section 4.3: high availability, upgrades, patching and on-call are the customer's, and the project has had several security advisories in its proxy, MCP and authentication code. SSO beyond a few users, SCIM and the audit log require the Enterprise licence, which is priced by scale rather than per token.

### 5.4 The scorecard

Figure 4 brings the must-haves and the lens ratings together.

![Scorecard comparing Actualyze, Portkey, TrueFoundry and LiteLLM on seven must-haves and three lenses. Actualyze meets 3 of 7, Portkey 6 of 7 with one to confirm, TrueFoundry and LiteLLM 7 of 7. Observe is Strong for all four. Control is Partial for Actualyze and Strong for the others. Secure is a Gap for Actualyze, Partial for TrueFoundry and Strong for Portkey and LiteLLM. Actualyze runs in the vendor cloud only, Portkey and TrueFoundry are hybrid, LiteLLM runs entirely in the customer's account](/assets/img/posts/llm-gateways/fig-4-gateway-scorecard.png)
*Figure 4. Must-haves and lens ratings for the four gateways. Enterprise plans assumed; a partial counts as not met.*

Three observations stand out:

- **Observe does not discriminate.** All four products rate Strong on observability. Per-request cost records and OpenTelemetry export have become table stakes, so the decision turns on Control and Secure.
- **Control has largely converged.** Three of the four products rate Strong, and the remaining differences lie in granularity (per user, per team, per key) and in how routing is expressed, rather than in whether a capability exists.
- **Secure is where products differ, and it is mostly about location.** The Secure ratings track Figure 3 closely. The hosted product rates Gap because every prompt leaves the account; one hybrid product rates Partial because request logs leave the account by default; the self-hosted product rates Strong but transfers the patching burden to the customer.

Only TrueFoundry and LiteLLM passed every must-have in our evaluation. Between them, the choice reduces to the build-versus-buy trade-off of Section 4: TrueFoundry offers a managed control plane at the price of sending request logs to the vendor unless that can be changed, while LiteLLM keeps everything in the account at the price of running and patching it. Portkey is close behind and would join them once Bedrock Mantle support is confirmed. Organizations with different primary providers, or with fewer constraints on data location, may well reach a different ranking from the same evidence, which is why the method matters more than the scores.

## 6. Conclusion

In this article, we defined an LLM gateway as the single entry point through which every model and tool call passes, and explained why LLM traffic, with its token-denominated cost, risky payloads, streamed responses and model-specific failure modes, needs a gateway of its own rather than a conventional API gateway. We followed one request through seven steps, four on the way in and three on the way back, organized around three lenses: Observe, Control and Secure. The sequence view showed why the cheap checks come before the provider, why failover is a product decision encoded in configuration, and why telemetry belongs off the hot path.

We then argued that the gateway matters because it converts credential sprawl, unattributable spend, inconsistent safety and brittle availability into configuration in one place, while noting the latency, availability and security costs it introduces. On build versus buy, we found that building offers fit and control at the price of a long and permanent tail of commodity work; that open-source gateways inherit that tail but keep the operating burden; and that commercial products remove most of the engineering while moving some or all data out of the organization's account. Whatever the option, ownership of policy, fallback semantics and availability stays with the organization.

Finally, the comparison of four products showed that observability has become table stakes, that control features have largely converged, and that the meaningful differences lie in where prompts and logs live and who operates the data plane. Two products met all seven must-haves in our evaluation, and the choice between them is the build-versus-buy question in miniature.

## References

- Actualyze (2026). *Actualyze AI gateway*. https://actualyze.ai
- AWS (2026). *Amazon Bedrock Guardrails*. https://aws.amazon.com/bedrock/guardrails/
- A2A Project (2025). *Agent2Agent (A2A) Protocol*. https://a2a-protocol.org
- Anthropic (2024). *Model Context Protocol specification*. https://modelcontextprotocol.io
- LiteLLM (2026). *LiteLLM Proxy documentation*. https://docs.litellm.ai
- Microsoft (2024). *Presidio: data protection and de-identification SDK*. https://microsoft.github.io/presidio/
- OpenTelemetry (2025). *Semantic conventions for generative AI systems*. https://opentelemetry.io/docs/specs/semconv/gen-ai/
- OWASP (2025). *OWASP Top 10 for LLM Applications 2025*. https://genai.owasp.org/llm-top-10/
- Portkey (2026). *Portkey AI Gateway documentation*. https://portkey.ai/docs
- Richardson, C. (2018). *Pattern: API Gateway / Backends for Frontends*. https://microservices.io/patterns/apigateway.html
- TrueFoundry (2026). *TrueFoundry AI Gateway documentation*. https://docs.truefoundry.com
