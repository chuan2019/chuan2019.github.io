---
title: "Build Skills, Not Specialized Agents: A Practical Guide and a Worked Example on Amazon Bedrock"
date: 2026-12-27 15:00:00 -0500
categories: [Machine Learning, LLM]
tags: [llm, ai-agents, agent-skills, aws-bedrock, tool-calling, python, tutorial]
description: "Why one general agent with skills often works better than an agent per subject, where it does not, and a small review agent on Amazon Bedrock that learns a new subject without any change to its code."
---

Once a team has its first LLM agent working, the second one usually starts as a copy of it. The first agent reviews expense claims, so the prompt and the tools are swapped and the copy reviews release notes, and a few months later there are three or four such programs, each with its own prompt, tools and loop, which are mostly the same code.

Barry Zhang and Mahesh Murag argued against this habit in their talk "Don't Build Agents, Build Skills Instead" [1], and Anthropic later described the same approach in more detail [2]. The idea is to keep a single general agent and to package whatever is specific to a job as a *skill*, which is a folder of instructions, reference documents and scripts that the agent loads when a task calls for it.

In this article, I am going to summarize the problems that specialized agents run into and the reasons why skills often work better, together with the cases where they do not. As a demonstration, a small review agent is then built from scratch on Amazon Bedrock, given two skills, and finally taught an unrelated subject without any change to its code.

## 1. Specialized Agents and Skills

### 1.1 What is inside a specialized agent

Roughly speaking, every specialized agent consists of four parts:

1. A loop that calls the model, runs the tools the model asks for, and repeats until the work is done.
2. Tools that read files, query other systems or run code.
3. Checks that decide whether an answer can be accepted.
4. Domain knowledge, such as the rules of the business, their exceptions, and the way an experienced person would do the job.

Of the four, only the last one depends on the subject. In a specialized agent it is nevertheless built together with the other three, as illustrated on the left side of Figure 1.

![Left: three agents, each with its own rules, tools, checks and loop. Right: three skills on top of one shared set of tools, checks and loop.](/assets/img/posts/agent-skills/fig-1-agents-vs-skills.png)

*Figure 1. Agents built per subject (left) repeat the loop, the tools and the checks. With skills (right), only the orange part is written again for a new subject.*

### 1.2 Problems with specialized agents

The first problem is duplication. Retries, turn limits, handling of tool errors and validation of answers are needed in every agent, so a bug fixed in one of them is still present in the others until somebody remembers to port the fix.

The second problem is that the knowledge ends up in a place where the people who own it cannot reach it. Taking an expense agent as example, the meal limit for Lisbon is a line in a prompt string, inside a Python file, behind a deployment pipeline. When the limit changes, the person in finance who knows about the change usually has to ask an engineer to make it.

Prompts also tend to grow. Each new exception is appended to the same prompt, and the model then reads all of it on every call, including the parts that have nothing to do with the task at hand.

In addition, real requests do not always stay within one subject. If a request needs the knowledge of two specialized agents, a third component is required to route the work and to combine the answers, and some context is lost whenever work is handed from one agent to another.

Finally, it is not clear how much the specialization buys. Sang et al. [3] compared Codex, a general coding agent, with purpose-built agents on 20 non-coding benchmarks while keeping the underlying model the same on both sides. The general agent was significantly better on 5 of the benchmarks and significantly worse on 3, and on the remaining 12 the difference was not statistically significant.

### 1.3 What a skill is

According to the Agent Skills specification [4], a skill is a folder that contains at least one file, `SKILL.md`, with a name, a description and instructions in Markdown. The folder may also hold reference documents and scripts. The first skill of the worked example in section 2 looks like this:

```
check-meal-limits/
├── SKILL.md              what to do, and when
└── references/
    └── limits.md         details, read only if needed
```

An agent does not read all of this at once. A skill is loaded in three levels, which the specification calls progressive disclosure:

| Level | What is loaded | When |
|---|---|---|
| 1 | Name and description | Always, for every skill |
| 2 | The body of `SKILL.md` | When the task matches the description |
| 3 | References and scripts | When the instructions call for them |

Accordingly, a skill that is not needed for a task costs only the one or two sentences of its description.

### 1.4 Why skills often work better

With skills, there is only one loop to maintain, and an improvement to it, for example a better retry policy, is available to every subject at once. The knowledge, on the other hand, becomes an ordinary document: a domain expert can read a skill, correct it, and review a change to it in the same way as a change to any other text file.

Context is also used more economically, since only the instructions of the matching skills are loaded (see the table above). Skills can be combined as well. When a request touches two subjects, the agent loads both skills into the same context, and no handover between agents is needed.

One more advantage is that a skill may carry scripts. Steps that must give the same result every time can be written as code, while the steps that need judgment are left to the model. Section 2.3 shows an example.

There is some evidence that domain knowledge is the part worth investing in. In a study of agents for engineering simulation, Shi and Zhang [5] report that a single agent on a generic harness reached 96.4% on FoamBench, compared with 88.2% for specialized multi-agent systems, and that the largest gain they measured came from giving the agent the solver tutorials (the score was 80.9% without them). Li et al. [6] evaluated curated skills on 87 tasks, and the average pass rate rose from 33.9% to 50.5%.

### 1.5 Limitations

Skills do not replace every other design, and several limitations have been reported.

Li [7] observed that the accuracy of skill selection is stable up to a certain library size and then drops sharply, and that skills which are easily confused with each other matter more than the size of the library alone. The descriptions therefore have to be clearly different from each other. The size of a single skill matters too: in [6], focused skills with at most three modules performed better than exhaustive ones.

Some tasks still call for a specialized system. Sang et al. [3] conclude that purpose-built agents keep an advantage where a task depends on custom tools, or on procedures that must be followed exactly and can be verified. If the steps of a job must always run in the same order, it is usually better to write an ordinary program and to call the model only at the points where judgment is needed. Permissions are another reason: an agent that is allowed to issue payments should not share its credentials with one that reads public documents, however similar their prompts are.

Last, a skill can contain scripts that run on the machine of whoever installs it, so a skill from a third party should be reviewed like any other dependency.

In other words, an agent is still needed, and the argument is only about reusing the same one across subjects.

## 2. A Worked Example

In section 1, the arguments for and against skills were summarized. In this section, a small agent is built to demonstrate them. The agent reviews files and reports what it finds, and its first subject is the review of expense claims, for which it gets two skills: `check-meal-limits` compares meal claims with a limit per city, and `find-duplicate-claims` looks for a purchase that was claimed twice. The company, its limits and all the claims are made up for this article.

Three design decisions were made before writing any code. First, the agent must not know any subject: no file under `agent/` mentions expenses, and a test enforces this. Second, the agent can only read. It proposes changes, and a person decides whether to apply them. Third, whatever can be checked by code is checked by code, which here means that the model has to support every finding with an exact quote, and the agent verifies that the quote exists in the file.

The complete code is available at [github.com/chuan2019/general-agent-with-skills](https://github.com/chuan2019/general-agent-with-skills). The project is laid out as follows:

```
agent/
├── config.py       settings from .env.local
├── skills.py       finds skills, builds the index
├── tools.py        six read-only tools and the report checks
├── loop.py         the agent loop
├── replay.py       scripted model turns, to run without AWS
└── __main__.py     the command line
skills/             the knowledge
samples/            the files to review
```

### 2.1 Settings

The AWS profile, the region and the model ID are read from a file named `.env.local`, and from nowhere else. This file is git-ignored, and the project only contains a template, `env.example`, with empty values:

```
AWS_PROFILE=
AWS_REGION=
BEDROCK_MODEL_ID=
```

If a setting is missing, `config.py` stops and names it, without printing any value. Access keys do not have to be stored in the file, because boto3 obtains the credentials through the profile:

```python
session = boto3.Session(profile_name=settings.profile, region_name=settings.region)
client = session.client("bedrock-runtime")
```

### 2.2 The meal limit skill

The complete `SKILL.md` of the first skill is shown below.

````markdown
---
name: check-meal-limits
description: Checks meal claims in an expense report against the daily meal limit for the city. Use when reviewing expense claims that include meals, food or client dinners.
---
# Check meal claims against the limit

1. Read `references/limits.md` for the limit per person in each city.
2. Look only at rows whose category is `meals`.
3. Work out the number of people. It is 1 unless the note names guests; then it is the guests plus the
   employee. A note such as "with the team", without names or a number, leaves it unknown.
4. Compare amount / people with the city's limit.

## Verdicts

- `ok`: the amount per person is within the limit.
- `change`: it is over. Propose paying the limit times the number of people.
- `unsure`: the city is missing, or the note says there were guests but not how many. Say what to ask.

Report every meal row, including the ones that are fine.
````

Most of this text is about things that a model cannot guess, because they are the policy of one company: how to count the people at a dinner, what to do when the note is vague, and when to answer "unsure". The limits themselves are kept in `references/limits.md`, so that the table can be updated without touching the instructions.

The description is the only part of a skill that the model sees before it decides which skills to load. Accordingly, it states both what the skill does and when it should be used.

### 2.3 The duplicate claim skill

Duplicate claims are a different kind of problem. Finding the pairs of rows that look alike is a mechanical task, and code does it more reliably than a model reading a table. Deciding whether such a pair is one purchase or two, however, depends on the notes and requires judgment. The second skill divides the work in this way:

````markdown
---
name: find-duplicate-claims
description: Finds the same purchase claimed twice in an expense report. Use when reviewing expense claims, or when asked about duplicate or repeated receipts.
---
# Find purchases that were claimed twice

1. Run `scripts/candidates.py` on the claims file. It lists pairs with the same employee, merchant and
   amount, at most 3 days apart. Do not search for pairs by eye.
2. Judge each pair by its notes.

A pair is only a candidate. The same amount twice is often right: a return trip, or two nights at the
same rate. The dates may differ for one purchase, because a card posts a day or two later.

## Verdicts

- `ok`: the notes show two purchases, such as "to the airport" and "from the airport".
- `change`: the notes describe one purchase. Propose rejecting the later row.
- `unsure`: the notes do not say. Propose nothing; ask for both receipts.

Use both ids as the item, such as `C-01 + C-02`, and quote the later row.
````

The main part of the script is only a few lines long, and for the same file it always returns the same pairs:

```python
for first, second in combinations(rows, 2):
    same = all(first[key] == second[key] for key in ("employee", "merchant", "amount"))
    days = abs((date.fromisoformat(first["date"]) - date.fromisoformat(second["date"])).days)
    if same and days <= MAX_DAYS:
        print(f"{first['id']} + {second['id']}: {first['merchant']}, {first['amount']}, {days} day(s) apart")
```

### 2.4 Loading skills by level

To read a skill, the header of `SKILL.md` is split from the body. Level 1 of the progressive disclosure is then one line per skill, built from the names and descriptions:

```python
def discover(root: Path) -> dict[str, Skill]:
    found = (read(path.parent) for path in sorted(root.glob("*/SKILL.md")))
    return {skill.name: skill for skill in found}


def index(skills: dict[str, Skill]) -> str:
    """Level 1: one line per skill. This is all the model sees at the start."""
    return "\n".join(f"- {skill.name}: {skill.description}" for skill in skills.values())
```

Levels 2 and 3 are implemented as ordinary tools. The model asks for a skill by name, and it can open the files of a skill only after loading it:

```python
def load_skill(self, skill: str) -> str:
    if skill not in self.skills:
        raise Refused(f"no such skill: {skill}")
    self.loaded.add(skill)
    return self.skills[skill].body

def _folder(self, skill: str) -> Path:
    if skill not in self.loaded:
        raise Refused(f"load the skill {skill} first")
    return self.skills[skill].folder

def read_skill_file(self, skill: str, path: str) -> str:
    return _inside(self._folder(skill), path).read_text(encoding="utf-8")
```

The helper `_inside` refuses any path that leads out of the given folder. The other tools are `run_skill_script`, `list_files`, `read_file` and `submit_report`. A script is run in a separate process, with a time limit and without the AWS environment variables.

### 2.5 The loop

The agent loop is written against the Bedrock Converse API, and the whole of it is shown below.

```python
def run(
    client: Any, model_id: str, task: str, workspace: Path, skills_root: Path,
    trace: Callable[[str], None] = lambda line: None,
) -> list[dict[str, Any]]:
    available = skills.discover(skills_root)
    toolbox = Toolbox(workspace, available)
    system = [{"text": SYSTEM.format(index=skills.index(available))}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": task}]}]

    for _ in range(MAX_TURNS):
        reply = client.converse(
            modelId=model_id, system=system, messages=messages,
            toolConfig={"tools": SPECS}, inferenceConfig={"maxTokens": MAX_TOKENS},
        )
        if reply["stopReason"] == "max_tokens":
            raise RuntimeError("the model's answer was cut off; raise MAX_TOKENS")
        message = reply["output"]["message"]
        messages.append(message)
        results = []
        for call in (block["toolUse"] for block in message["content"] if "toolUse" in block):
            try:
                text, status = toolbox.call(call["name"], call["input"]), "success"
            except Refused as refusal:
                text, status = str(refusal), "error"
            trace(_line(call, status, text))
            if call["name"] == "submit_report" and status == "success":
                return call["input"]["findings"]
            results.append({"toolResult": {
                "toolUseId": call["toolUseId"], "content": [{"text": text or "(empty)"}], "status": status,
            }})
        messages.append({"role": "user", "content": results or [{"text": "Finish by calling submit_report."}]})
    raise RuntimeError(f"no accepted report in {MAX_TURNS} turns")
```

When the model asks for several tools in one turn, all the results are returned together in a single message. A refused call goes back to the model as an error result with the reason, so that it can correct itself. The loop ends only when `submit_report` has accepted a report, and not when the model considers itself done.

### 2.6 Checking the report

Although the agent has no idea what a meal limit is, it can still reject a report for reasons that do not depend on the subject:

```python
def _problems(self, finding: dict[str, Any]) -> list[str]:
    """What code can check about a finding without knowing the subject."""
    missing = [key for key in FINDING["required"] if not finding.get(key)]
    if missing:
        return [f"{finding.get('item', '?')}: missing {', '.join(missing)}"]
    item, problems = finding["item"], []
    if finding["verdict"] not in VERDICTS:
        problems.append(f"{item}: unknown verdict {finding['verdict']}")
    if finding["verdict"] == "change" and not finding.get("proposal"):
        problems.append(f"{item}: a change needs a proposal")
    if finding["skill"] not in self.loaded:
        problems.append(f"{item}: skill {finding['skill']} was never loaded")
    try:
        if _squash(finding["quote"]) not in _squash(self.read_file(finding["file"])):
            problems.append(f"{item}: the quote is not in {finding['file']}")
    except Refused as refusal:
        problems.append(f"{item}: {refusal}")
    return problems
```

A finding is sent back if its quote does not appear in the file, if it names a skill that was never loaded, or if it asks for a change without proposing one. Whether a finding is right is left to the person who reads the report, and with the quotes that person can trace each one back to its source.

### 2.7 Running the agent

The sample file contains eight claims, and some of them were written to be easy to get wrong:

```
id,employee,date,category,merchant,city,amount,note
C-01,Marta,2026-03-02,meals,Tasca Azul,Lisbon,38.00,dinner
C-02,Marta,2026-03-03,meals,Casa do Rio,Lisbon,120.00,dinner with guests Rui and Helen
C-03,Marta,2026-03-04,meals,Mar Alto,Lisbon,71.50,dinner
C-04,Jonas,2026-03-02,transport,City Cabs,Vienna,34.00,to the airport
C-05,Jonas,2026-03-04,transport,City Cabs,Vienna,34.00,from the airport
C-06,Jonas,2026-03-04,supplies,Papier Nord,Vienna,59.90,flip chart for the workshop
C-07,Jonas,2026-03-05,supplies,Papier Nord,Vienna,59.90,workshop flip chart (card)
C-08,Priya,2026-03-05,meals,Seeblick,Zurich,190.00,dinner with the client team
```

With `.env.local` filled in, the agent is started as follows:

```bash
python -m agent samples/expenses "Review these expense claims."
```

For readers without access to Bedrock, the option `--replay tests/replays/expenses.json` plays back model turns that I wrote by hand, while the skills, the tools and the checks run for real. The output below was produced in this replay mode, and the refused call in it comes from a scripted turn with a wrong quote:

```
[replay: scripted model turns, Bedrock is not called]
list_files()
load_skill(check-meal-limits)
load_skill(find-duplicate-claims)
read_file(claims.csv)
read_skill_file(check-meal-limits, references/limits.md)
run_skill_script(find-duplicate-claims, scripts/candidates.py)
submit_report()  refused: C-03: the quote is not in claims.csv
submit_report()

ok      C-01: 38.00 for one person, within the Lisbon limit of 45.
ok      C-02: Three people, 40.00 each, within the Lisbon limit of 45.
change  C-03: 71.50 for one person, over the Lisbon limit of 45.
        -> Pay 45.00.
unsure  C-08: There were guests, but the note does not say how many. Ask Priya for the names.
ok      C-04 + C-05: Two rides, one to the airport and one back.
change  C-06 + C-07: Both notes describe one flip chart, a day apart.
        -> Reject C-07.
```

Let us go through a few of the rows. C-02 is the most expensive dinner in Lisbon, but it was for three people, which brings it under the limit. C-04 and C-05 have the same merchant and amount, and the notes show that they are the two rides of a return trip, whereas C-06 and C-07 describe a single flip chart. For C-08 the number of guests is unknown, so the skill asks for a question to be sent back to the employee. A fixed rule such as "flag every meal above the limit" would get C-02 wrong and would have nothing useful to say about C-08.

With a real model, the wording and possibly some of the verdicts will be different.

### 2.8 Reviewing release notes

Next, the same agent is asked to review something unrelated to expenses: draft release notes, which have to be compared with the list of merged changes. With specialized agents this would be a second project. Here it takes one new file, `skills/review-release-notes/SKILL.md`:

````markdown
---
name: review-release-notes
description: Checks draft release notes against the list of merged changes. Use when reviewing release notes, a changelog or an announcement of a new version.
---
# Check release notes against the merged changes

1. Read the draft notes and the list of merged changes.
2. Match every sentence of the notes to a change, and every change marked `breaking` to a sentence.

## Verdicts

- `ok`: the sentence says what the change did.
- `change`: the sentence claims more than the change did, or a breaking change is not mentioned.
  Propose the exact replacement or the sentence to add.
- `unsure`: no change matches the sentence. It may come from work that is not in the list.

Leave wording and tone alone. For a missing breaking change, quote the change itself.
````

Nothing under `agent/` is modified. Only the folder to review and the task are different:

```bash
python -m agent samples/release "Review the draft release notes."
```

The replay of this run looks as follows:

```
[replay: scripted model turns, Bedrock is not called]
load_skill(review-release-notes)
list_files()
read_file(notes.md)
read_file(changes.md)
submit_report()

change  Search sentence: Change 101 caches results for 60 seconds; a first search is no faster.
        -> Repeated searches are faster: results are cached for 60 seconds.
ok      Crash sentence: Matches change 103.
change  Change 102: A breaking change that the notes do not mention.
        -> Add: Breaking: the `/v1/export` endpoint has been removed.
```

This time the model is shown three descriptions and loads only the one that fits, and the instructions of the two expense skills are never read. For these three small skills, the index has about 520 characters and the three bodies together about 2,060, and the gap widens as more skills are added.

## 3. Notes on Writing Skills

A few practices follow from the example, and they are in line with what the references above report.

The instructions should contain what the model cannot know, such as limits, exceptions and the definition of a finished job, and can leave out what a capable model does well anyway. An "unsure" verdict is needed as well, since without it the model is forced to pick a side. In the duplicate skill, the remark that the same amount twice is often right is probably more useful than one more rule about what to flag.

Exact steps are better placed in scripts, and long tables in reference files. Finally, every skill should be tested on examples labelled by hand, by comparing the results with and without it. If the results are the same, the skill is not needed.

## 4. Conclusion

A specialized agent combines generic code with the knowledge of one subject, so that the code is written again whenever a new subject comes along. In this article, the problems of this approach were summarized, and skills were described as a way of keeping the two apart. The published comparisons suggest that a general agent can often keep up with purpose-built ones and that much of the gain comes from well-chosen domain knowledge, while specialized systems remain the better choice where tools, procedures or permissions require them. To demonstrate the idea, a review agent of about 260 lines of Python was built on Amazon Bedrock. It was given two skills for expense claims and then a third one for release notes, and its code did not change between the two subjects.

## References

1. B. Zhang and M. Murag. [Don't Build Agents, Build Skills Instead](https://ai.engineer/talks/CEvIs9y1uog-agent-skills). AI Engineer Code Summit, Nov 2025
2. Anthropic. [Building agents with Skills: Equipping agents for specialized work](https://claude.com/blog/building-agents-with-skills-equipping-agents-for-specialized-work). Jan 2026
3. J. Sang, S. Liu, M. Ellis, and M. S. Lam. [Generalization Beyond Coding: An Empirical Comparison of Coding Agents and Purpose-Built Agents](https://arxiv.org/abs/2612.33016). arXiv:2612.33016, Dec 2026
4. [Agent Skills Specification](https://agentskills.io/specification)
5. J. Shi and T. Zhang. [What Do CAE Simulation Agents Really Need Beyond a Generic Harness?](https://arxiv.org/abs/2609.03718) arXiv:2609.03718, Sep 2026
6. X. Li et al. [SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks](https://arxiv.org/abs/2602.12670). arXiv:2602.12670, Feb 2026
7. X. Li. [When Single-Agent with Skills Replace Multi-Agent Systems and When They Fail](https://arxiv.org/abs/2601.04748). arXiv:2601.04748, Jan 2026
