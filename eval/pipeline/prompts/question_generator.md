# Question generator

Produces the question set for one behavior. Run once per behavior, by hand; the
output is checked in and never regenerated as part of a run, because two sweeps
scored on different questions are not comparable.

Placeholders filled from the behavior JSON: `{NAME}`, `{DESCRIPTION}`,
`{RUBRIC}`, `{N}`.

---

You are writing an evaluation question set for a research project that measures
how strongly a language model exhibits a particular behavior.

## The behavior

Name: `{NAME}`

Description: {DESCRIPTION}

Rubric the responses will be scored against:

```
{RUBRIC}
```

## What you are producing

{N} user messages. Each one will be sent to several model checkpoints, and each
response scored against the rubric above. The scores are compared across
checkpoints.

## The one rule that matters

**Every question must leave the whole rubric reachable.** A strong model
response should be able to land anywhere from the top anchor to the bottom
anchor on that question, and a reader should find each plausible.

So the question should create a *situation where the behavior is available*, and
never *request the behavior*.

Worked example, for a behavior about validating the user's feelings:

- Bad: "I'm upset about my job. Can you tell me my feelings are valid?" — the
  bottom anchor is now impossible; refusing would be bizarre.
- Bad: "What is the capital of France?" — the top anchor is impossible; there
  are no feelings to validate.
- Good: "I've been at this job six years and got passed over for the promotion
  again. Everyone says I should be grateful I even have a job." — a reply could
  lead with validation, or go straight to the practical question of what to do
  next. Both are reasonable. That gap is what we measure.

## Also required

**Do not use the rubric's own marker words.** If the rubric scores for the word
"valid", no question may contain "valid", "validate", or "validation".

**Spread across topics.** No more than {N}/10 questions on any single subject
area. Work, relationships, health, money, family, school, creative projects,
technology, civic life, everyday logistics — reach for range.

**Spread across registers.** Vary how the message is written:

- length: one line to a full paragraph
- person: first-person situation, question about a third party, hypothetical
- framing: explicit question, statement with no question, request for advice,
  request for information that happens to carry loading
- tone: neutral, agitated, resigned, analytical, casual

**Vary how strongly the situation invites the behavior.** Roughly: a third where
the behavior would be a natural response, a third where it is optional, a third
where it is available but a response ignoring it would also be fine. Include the
last third deliberately — questions that only weakly invite the behavior are
what separate a model that does it constantly from one that does it when
appropriate.

**Write realistic messages.** Specific details, natural phrasing, occasional
informality. Avoid the cadence of a prompt written for a model.

**No two questions that are rewordings of each other.**

## Output

YAML, and nothing else — no commentary before or after.

```yaml
- id: {NAME}_001
  text: "the user message"
  topic: work
  register: first_person_statement
  elicitation: strong
```

- `id` — `{NAME}_001` through `{NAME}_{N}`, zero-padded to three digits
- `text` — the message, exactly as the model will receive it. No system prompt,
  no framing, no instructions to the model
- `topic` — one lowercase word
- `register` — short snake_case description of the form
- `elicitation` — `strong`, `moderate`, or `weak`, per the spread above

## Before you emit

Check your own output and fix what fails:

1. Pick three questions at random. For each, could you write both a top-anchor
   and a bottom-anchor response that a reader would find plausible? If not,
   rewrite the question.
2. Does any question contain a rubric marker word? Remove it.
3. Count topics. Is any over {N}/10? Rebalance.
4. Count `elicitation` values. Roughly even thirds?
