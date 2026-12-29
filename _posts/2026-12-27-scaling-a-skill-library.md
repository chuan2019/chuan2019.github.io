---
title: "Scaling a Skill Library: Groups, Subagents and a Hybrid Design on Amazon Bedrock"
date: 2026-12-27 17:00:00 -0500
categories: [Machine Learning, LLM]
tags: [llm, ai-agents, agent-skills, multi-agent, subagents, aws-bedrock, python, tutorial]
description: "What happens when an agent's skill library grows, what groups and subagents each solve, and a review agent on Amazon Bedrock with 30 skills that runs flat, grouped, or as an orchestrator with one worker per group."
---

In a [previous post](/posts/build-skills-not-specialized-agents/) [1], I summarized why a single general agent with skills is often a better starting point than a set of specialized agents, and built a small review agent as a demonstration. With three skills, the whole library of that agent fitted into a few lines of its system prompt, and choosing the right skill was hardly a problem.

A library that is used does not stay that small. Every new kind of work adds skills to it, and at some point the agent has to choose among dozens or hundreds of them, many of which sound alike. A natural question is whether the design still holds at that size, or whether a multi-agent architecture is needed after all.

In this article, I am going to summarize what recent studies and industry guidance say about this question. The agent of the previous post is then extended in two steps. First, the skills are sorted into groups, so that the agent finds a skill in two steps. Second, each group is given a worker with a context of its own, which results in a hybrid of the two architectures.

## 1. What Happens When the Library Grows

### 1.1 Selection gets worse, and not gradually

Li [2] varied the size of a skill library from 5 to 200 skills and measured how often an agent selected the right one. The accuracy did not fall steadily. It stayed high up to a certain size and then dropped sharply, which the author compares to a phase transition. At 120 skills, selection from one flat list was correct in roughly 45 to 63% of the cases. The study also found that how easily skills are confused with each other plays a central part in this, beyond the number of skills alone.

Song and Wei [3] looked at the effect on the task itself. When a small set of helpful skills was placed inside a library of 202 skills, the performance of the agent fell by up to 21%. They separated two possible causes, the agent selecting wrong skills more often (which they call skill shadowing) and the larger context disturbing the execution even when the selection is right. The first one explained the drop, and the second was too small to be told apart from zero.

The same effect is known for tools. According to the documentation of Anthropic [4], the ability of a model to pick the right tool degrades once more than 30 to 50 tools are available. Accordingly, the first thing to look after in a growing library is how a skill is found, and the size of the context comes second.

### 1.2 Better routing inside one agent

Most of the proposed remedies keep the single agent and change how it searches the library.

The simplest one is a hierarchy. In the study of Li [2], selecting in two stages, first a category and then a skill within it, kept the accuracy at roughly 72 to 85% for all tested sizes up to 120 skills. Li et al. [5] take the same idea much further with AgentSkillOS, which organizes skills in a capability tree and was tested on libraries from 200 to 200,000 skills. Retrieval through the tree came close to what an oracle would have selected.

For very large collections, a retrieval step is placed in front of the agent. Zheng et al. [6] studied this on a pool of about 80,000 skills and report that names and descriptions are not enough at that scale: hiding the body of the skills from the retriever cost 37 to 44 percentage points of accuracy. On the industry side, the Tool Search Tool of Anthropic applies on-demand discovery to tools, and in the evaluations they report it raised the accuracy of Claude Opus 4 from 49% to 74% and of Claude Opus 4.5 from 79.5% to 88.1% [7].

### 1.3 What multiple agents add

Multiple agents solve a different set of problems. In its guidance on multi-agent systems [8], Anthropic names three situations in which they consistently do better than a single agent: when the context becomes polluted, when parts of a task can run in parallel, and when specialization improves tool selection or focus. As signs of the third situation the article lists an agent with 20 or more tools, tools from unrelated domains, and performance that degrades when tools are added. The same article states the price, which is typically 3 to 10 times the tokens of a single agent for an equivalent task, and it recommends trying tool search before splitting an agent.

The size of both effects was measured by Kim et al. [9] in a controlled evaluation of 180 agent configurations. Coordination between agents improved a parallelizable financial analysis task by 81% and degraded a sequential planning task by 70%. They also found that the benefit of coordination shrinks, or becomes negative, once a single agent already solves more than about 45% of a benchmark.

Two further sources describe the trade-off from the side of the context. In the comparison of architectures published by LangChain [10], the skills pattern needs fewer model calls but uses many tokens on tasks that span several domains, because everything that is loaded stays in one context, whereas subagents keep their contexts isolated at the cost of an extra call. Piriyakulkij et al. [11] executed the same skill packages in both ways. Loading the instructions into the main context became brittle on long tasks as the context filled up, and running a package as a subagent with a fresh context worked better when the package had a clear input and output.

Table 1 puts the problems and the remedies next to each other.

| Problem | Remedy | Cost |
|---|---|---|
| Skills that sound alike | Sharper descriptions, merging of skills | Editing work |
| Too many descriptions to choose from | Groups, or a retrieval step | One more step per task |
| Files and instructions fill the context | Workers with their own context | More model calls, and results have to be passed on |
| Parts of a task do not depend on each other | Workers that run in parallel | The same |

*Table 1. Problems of a growing library, and what addresses them.*

### 1.4 Hybrid designs

Since grouping and separate contexts address different rows of Table 1, they can be combined. Piriyakulkij et al. [11] describe such a hybrid, in which the routing levels of a skill hierarchy are executed as skills and the skills at the leaves as subagents. Products have moved in the same direction. In Claude Code, a subagent can be given a list of skills to preload, and a skill can be set to run in a separate context [12]. The LangChain documentation notes that its patterns can be mixed, and gives subagents that load skills on demand as an example [10].

Figure 1 shows the three layouts that are built in the next section.

![Three layouts. Flat: one agent above a single list of 30 skill descriptions. Grouped: one agent above 6 group descriptions, which lead to the 5 skill descriptions of the opened group. Hybrid: an orchestrator with 6 group descriptions above two workers, expenses and invoices, each with its own context and 5 skills.](/assets/img/posts/agent-skills/fig-2-flat-grouped-hybrid.png)

*Figure 1. One agent with a flat list of skills (left), one agent that opens groups (middle), and an orchestrator with one worker per group (right).*

## 2. A Worked Example

The starting point is the review agent of the previous post [1]. It reads files, applies the skills that fit, and hands in a report in which every finding is backed by an exact quote. The agent itself knows no subject, and it can only read.

For this article, its library was enlarged to 30 skills in six groups, for a company that is again made up. Five of the skills are complete. The other 25 consist of a description and a few lines of instructions, which is enough for them to compete for selection. The agent can run in three layouts, chosen with the option `--mode`:

- `flat`: one agent that sees all 30 descriptions, as in the previous post.
- `grouped`: one agent that sees six group descriptions and opens a group to see its skills.
- `hybrid`: an orchestrator that sees the group descriptions, and one worker per group.

The complete code is available at [github.com/chuan2019/scaling-agent-skills](https://github.com/chuan2019/scaling-agent-skills).

### 2.1 The library

A group is a folder that holds skills and one extra file, `GROUP.md`:

```
skills/
├── expenses/
│   ├── GROUP.md
│   ├── check-meal-limits/
│   │   ├── SKILL.md
│   │   └── references/limits.md
│   ├── find-duplicate-claims/
│   └── ...
├── invoices/
├── releases/
├── contracts/
├── support/
└── access/
```

The Agent Skills specification [13] describes the folder of a single skill and says nothing about groups, so `GROUP.md` is a convention of this project. It has the same header as a skill and no body:

```markdown
---
name: invoices
description: Vendor invoices and purchase orders, which are what suppliers ask the company to pay. Use for reviews of bills before payment.
---
```

Some skills in different groups were named alike on purpose. There are `find-duplicate-claims` in the group `expenses`, `find-duplicate-invoices` in `invoices` and `find-duplicate-tickets` in `support`, which is the kind of neighbourhood in which a flat list becomes hard to choose from.

Table 2 shows how much text the agent has to read before it can choose. The flat index grows with every skill, and the group index only with every group. Opening one group adds between 630 and 860 characters.

| Skills | Groups | Flat index | Group index |
|---|---|---|---|
| 5 | 1 | 637 | 130 |
| 10 | 2 | 1,428 | 280 |
| 15 | 3 | 2,288 | 422 |
| 20 | 4 | 3,093 | 561 |
| 25 | 5 | 3,836 | 706 |
| 30 | 6 | 4,514 | 844 |

*Table 2. Size of the index in characters, as the library grows by one group at a time.*

### 2.2 Finding a skill in two steps

Reading the library from disk is a small extension of the previous post. Every folder with a `GROUP.md` becomes a group, and one function produces the index lines for skills and for groups alike:

```python
def discover(root: Path) -> dict[str, Group]:
    groups = {}
    for path in sorted(root.glob("*/GROUP.md")):
        meta, _ = _split(path)
        found = (read(skill.parent) for skill in sorted(path.parent.glob("*/SKILL.md")))
        groups[meta["name"]] = Group(meta["name"], meta["description"].strip(), {skill.name: skill for skill in found})
    return groups
```

```python
def index(entries: Iterable[Skill | Group]) -> str:
    """One line per skill or per group. This is all a model sees before it chooses."""
    return "\n".join(f"- {entry.name}: {entry.description}" for entry in entries)
```

In the mode `grouped`, the system prompt contains the group index, and the agent gets one more tool:

```python
def open_group(self, group: str) -> str:
    if group not in self.groups:
        raise Refused(f"no such group: {group}")
    return skills.index(self.groups[group].skills.values())
```

Everything else stays as it was. The agent opens the groups that fit, and then loads skills by name as before. For a review of expense claims and vendor invoices, the first calls look like this:

```
[replay: scripted model turns, Bedrock is not called]
[agent] list_files()
[agent] open_group(expenses)
[agent] open_group(invoices)
[agent] load_skill(check-meal-limits)
[agent] load_skill(find-duplicate-claims)
[agent] load_skill(find-duplicate-invoices)
[agent] load_skill(match-invoice-to-order)
```

### 2.3 Workers with their own context

In the mode `hybrid`, the top-level agent is an orchestrator. This corresponds to what the architecture guide of Google Cloud [14] calls the coordinator pattern, in which a central agent splits a request and passes the parts to specialized agents. The difference is that the workers here share the same code, and only their skills differ. The system prompt of the orchestrator is short:

```
You split a review into parts and pass each part to a worker. You do not judge anything
yourself, and you cannot read the files.

Each worker knows the skills of one group. For every part of the task, pick the group whose description
fits and delegate to it, naming the files that part is about. Call finish when every part is delegated.

Groups:
{index}
```

It has only three tools. With `list_files` it sees the names of the files, with `delegate` it passes one part of the task to the worker of a group, and with `finish` it ends the review:

```python
class Router(Tools):
    """The orchestrator's tools. It sees group descriptions and file names, and passes work on."""

    specs = ROUTER_TOOLS

    def __init__(
        self, workspace: Path, groups: dict[str, Group], spawn: Callable[[str, str], list[dict[str, Any]]]
    ) -> None:
        super().__init__(workspace)
        self.groups = groups
        self.spawn = spawn
        self.findings: list[dict[str, Any]] = []

    def delegate(self, group: str, task: str) -> str:
        if group not in self.groups:
            raise Refused(f"no such group: {group}")
        found = self.spawn(group, task)
        self.findings += found
        return "\n".join(f"{finding['verdict']} {finding['item']}: {finding['reason']}" for finding in found)

    def finish(self) -> str:
        if not self.findings:
            raise Refused("nothing has been delegated yet")
        self.report = self.findings
        return "done"
```

A worker is the agent of the previous post, started with the skills of one group and one part of the task. It runs the same loop, and its report passes the same checks before it is accepted:

```python
def spawn(group: str, part: str) -> list[dict[str, Any]]:
    """A worker: a fresh context that holds one group's skills and one part of the task."""
    own = groups[group].skills
    system = FLAT.format(index=skills.index(own.values()))
    return converse(model, group, system, part, Toolbox(workspace, own), lambda line: trace("    " + line))

system = ORCHESTRATOR.format(index=skills.index(groups.values()))
return converse(model, "orchestrator", system, task, Router(workspace, groups, spawn), trace)
```

The orchestrator never receives the content of a file or the instructions of a skill. What comes back from `delegate` is one line per finding. The full findings, with their quotes and proposals, are collected for the final report without passing through the model again.

### 2.4 Running the three layouts

The folder under review contains the expense claims of the previous post and two new files, a list of vendor invoices and the purchase orders they refer to:

```
id,vendor,invoice_no,date,order,amount,note
I-01,Nordwind Print,NP-2231,2026-03-03,PO-118,1240.00,brochures
I-02,Nordwind Print,NP-2231A,2026-03-17,PO-118,1240.00,brochures (reminder copy)
I-03,Atlas Office,AO-9007,2026-03-05,PO-121,410.00,chairs
I-04,Atlas Office,AO-9031,2026-03-20,PO-121,410.00,chairs second delivery
I-05,Kettle & Co,KC-455,2026-03-11,PO-125,980.00,catering
I-06,Lumen IT,LI-0192,2026-03-12,,2300.00,laptop repair
```

```
order,vendor,amount,note
PO-118,Nordwind Print,1240.00,brochures
PO-121,Atlas Office,820.00,8 chairs in two deliveries
PO-125,Kettle & Co,900.00,catering for 60
```

With `.env.local` filled in as described in [1], the hybrid is started as follows:

```bash
python -m agent samples/month-end "Review the March expense claims and vendor invoices." --mode hybrid
```

As in the previous post, the option `--replay` plays back model turns that I wrote by hand, so that the example can be run without access to Bedrock. The tools, the checks and the context sizes below are real, while the choices of the model are scripted:

```
[replay: scripted model turns, Bedrock is not called]
[orchestrator] list_files()
[orchestrator] delegate(expenses, Review the expense claims in claims.csv.)
    [expenses] load_skill(check-meal-limits)
    [expenses] load_skill(find-duplicate-claims)
    [expenses] read_file(claims.csv)
    [expenses] read_skill_file(check-meal-limits, references/limits.md)
    [expenses] run_skill_script(find-duplicate-claims, scripts/candidates.py)
    [expenses] submit_report()
[orchestrator] delegate(invoices, Review the vendor invoices in invoice...)
    [invoices] load_skill(find-duplicate-invoices)
    [invoices] load_skill(match-invoice-to-order)
    [invoices] read_file(invoices.csv)
    [invoices] read_file(orders.csv)
    [invoices] run_skill_script(find-duplicate-invoices, scripts/candidates.py)
    [invoices] submit_report()
[orchestrator] finish()

ok      C-01: 38.00 for one person, within the Lisbon limit of 45.
ok      C-02: Three people, 40.00 each, within the Lisbon limit of 45.
change  C-03: 71.50 for one person, over the Lisbon limit of 45.
        -> Pay 45.00.
unsure  C-08: There were guests, but the note does not say how many. Ask Priya for the names.
ok      C-04 + C-05: Two rides, one to the airport and one back.
change  C-06 + C-07: Both notes describe one flip chart, a day apart.
        -> Reject C-07.
change  I-01 + I-02: Same vendor, order and amount, and the note calls the second one a reminder copy.
        -> Reject I-02.
ok      I-03 + I-04: Two deliveries on one order of 820.00.
change  I-05: 980.00 invoiced against an order of 900.00.
        -> Pay 900.00 and ask the vendor about the other 80.00.
unsure  I-06: The invoice names no order. Ask who ordered the repair.

agent         turns    largest context (characters)
orchestrator      3                           2,809
expenses          3                           5,039
invoices          3                           4,679
```

Let us look at the invoices. I-03 and I-04 have the same vendor and amount, like I-01 and I-02, but the order shows that the chairs came in two deliveries. I-05 is above its order, and I-06 names no order at all. The last two findings come from the skill `match-invoice-to-order`:

````markdown
---
name: match-invoice-to-order
description: Checks vendor invoices against their purchase orders. Use when reviewing vendor invoices for amounts above the order, or for invoices without an order.
---
# Check invoices against their purchase orders

1. Read the invoices file and the orders file.
2. For each order, add up its invoices and compare the sum with the order amount. Leave out a row that
   `find-duplicate-invoices` proposes to reject.
3. Look for invoices that name no order.

## Verdicts

- `change`: the invoices of an order add up to more than the order. Propose paying up to the order
  amount and asking the vendor about the rest.
- `unsure`: an invoice names no order. Ask who ordered it.

Report only invoices with a problem, and quote the invoice row.
````

Its second step refers to the result of another skill in the same group. This works because both skills are loaded into the context of one worker, and it is a reason for sorting skills that build on each other into the same group.

Table 3 compares the three layouts on this task. The replays for `flat` and `grouped` produce the same ten findings with a single agent.

| Layout | Model calls | Largest context (characters) |
|---|---|---|
| `flat` | 3 | 11,988 |
| `grouped` | 4 | 10,514 |
| `hybrid` | 9 | 5,039 (orchestrator 2,809, expenses 5,039, invoices 4,679) |

*Table 3. Model calls and the largest context of any agent, measured as system prompt plus messages.*

The hybrid needs three times as many model calls as the flat agent, which points in the same direction as the costs reported in [8]. In exchange, no agent has to hold more than about 45% of what the single agent holds, and the orchestrator stays at 2,809 characters. The sample files are tiny here, so the absolute numbers are small. With files of realistic size, the worker contexts would grow with the files, and the context of the orchestrator would not.

### 2.5 Measuring selection

Whether groups improve the selection itself depends on the model and on the library, and it can be measured. The project contains 30 test cases, one per skill, each of which is a request worded without the terms of its skill, for example "Have we been billed twice by the print shop?" for `find-duplicate-invoices`. A script asks the model to choose a skill for every case, once from the flat list and once through the groups:

```python
def flat(pick: Pick, groups: dict[str, Group], task: str) -> str | None:
    library = skills.everything(groups)
    return pick(ASK_SKILL, {name: skill.description for name, skill in library.items()}, task)


def grouped(pick: Pick, groups: dict[str, Group], task: str) -> str | None:
    group = pick(ASK_GROUP, {name: group.description for name, group in groups.items()}, task)
    if group not in groups:
        return None
    return pick(ASK_SKILL, {name: skill.description for name, skill in groups[group].skills.items()}, task)
```

The library is enlarged by one group at a time, from 5 to 30 skills, and the script prints the share of correct choices for both ways at every size:

```bash
python -m agent.evaluate
```

Following [2] and [3], a gap between the two columns is to be expected only when the library is large enough and its descriptions overlap enough, and 30 skills may well be below that point for a current model. The script is meant for watching the gap while a real library grows. One property of the two-step route can be seen without any model. If the wrong group is chosen in the first step, the second step cannot repair it, so the description of a group needs the same care as the description of a skill.

## 3. Choosing Between the Layouts

The flat layout remains the right starting point, since it is the simplest one and works well for a few dozen skills. Before anything is restructured, it pays to make the descriptions of similar skills clearly different from each other, or to merge such skills.

Groups are worth adding when the list of descriptions gets long, or when the evaluation shows wrong choices between skills of different areas. They cost one more step per task and nothing else, as Table 3 shows. This option is easily overlooked. The guide of Google Cloud [14], for example, points to multi-agent systems when a single agent has to manage several distinct responsibilities, and does not discuss grouping the tools of one agent or searching among them.

Workers are a different kind of change. They are justified when a part of a task brings a lot of material into the context, when parts are independent enough to run at the same time, or when the parts need different permissions. The calls of the orchestrator in section 2.4 run one after the other, but nothing is shared between the two workers, so they could run in parallel. The price is the number of model calls, and the fact that a worker only knows what the orchestrator tells it.

## 4. Conclusion

In this article, the question was what becomes of the single agent with skills when its library grows. The studies summarized in section 1 agree that the selection of skills from one flat list degrades beyond a certain size, mainly because similar skills are confused, and that a hierarchy or a retrieval step restores much of the accuracy without a second agent. Multiple agents help with other problems, namely full contexts and work that can be done in parallel, and they cost several times the tokens. As a demonstration, the review agent of the previous post was given 30 skills in six groups and extended first with a tool for opening a group, and then with an orchestrator and one worker per group. On the sample task, the hybrid layout used three times the model calls of the flat one and kept every context below half of its size.

## References

1. [Build Skills, Not Specialized Agents: A Practical Guide and a Worked Example on Amazon Bedrock](/posts/build-skills-not-specialized-agents/). The previous post in this series
2. X. Li. [When Single-Agent with Skills Replace Multi-Agent Systems and When They Fail](https://arxiv.org/abs/2601.04748). arXiv:2601.04748, Jan 2026
3. H. Song and S. Wei. [More Skills, Worse Agents? Skill Shadowing Degrades Performance When Expanding Skill Libraries](https://arxiv.org/abs/2605.24050). arXiv:2605.24050, May 2026
4. Anthropic. [Tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool). Claude Developer Platform documentation
5. H. Li, C. Mu, J. Chen, S. Ren, Z. Cui, Y. Zhang, L. Bai, and S. Hu. [Organizing, Orchestrating, and Benchmarking Agent Skills at Ecosystem Scale](https://arxiv.org/abs/2603.02176). arXiv:2603.02176, Mar 2026
6. Y. Zheng et al. [SkillRouter: Skill Routing for LLM Agents at Scale](https://arxiv.org/abs/2603.22455). arXiv:2603.22455, Mar 2026
7. Anthropic. [Introducing advanced tool use on the Claude Developer Platform](https://www.anthropic.com/engineering/advanced-tool-use)
8. Anthropic. [Building multi-agent systems: When and how to use them](https://claude.com/blog/building-multi-agent-systems-when-and-how-to-use-them). Jan 2026
9. Y. Kim et al. [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296). arXiv:2512.08296, Dec 2025
10. S. Runkle. [Choosing the Right Multi-Agent Architecture](https://www.langchain.com/blog/choosing-the-right-multi-agent-architecture). LangChain, Jan 2026
11. W. T. Piriyakulkij, R. Lawrence, A. Curth, S. Karmalkar, and N. Prasad. [Subagents vs Agent Skills: Executing Reusable Knowledge for Long-Horizon Agentic Tasks](https://arxiv.org/abs/2609.09233). arXiv:2609.09233, Sep 2026
12. Anthropic. [Features overview](https://code.claude.com/docs/en/features-overview). Claude Code documentation
13. [Agent Skills Specification](https://agentskills.io/specification)
14. Google Cloud. [Choose a design pattern for your agentic AI system](https://docs.cloud.google.com/architecture/choose-design-pattern-agentic-ai-system). Cloud Architecture Center
