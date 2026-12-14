---
name: fuzz-10
description: Variant of the fuzz skill that works until reaching 10
  findings instead of for 30–60 minutes, writing each into ISSUES.md as
  discovered. Use only when invoked explicitly as `/fuzz-10`.
---

Read `.agents/skills/fuzz/SKILL.md` and follow it, with these changes.

Ignore the 30–60 min limit and instead work until you have 10 findings.
Use your own judgement how to get there, whether to download more
datasets or go deeper into one dataset or vary the task between data
engineering (ETL/pipelines), data analytics (BI/dashboards), machine
learning model training or whatever else. Write your findings into
`ISSUES.md` one-by-one as you discover them. The target doesn't lower
the bar: every finding must meet the fuzz skill's criteria, keep doing
real analysis rather than artificial probing to reach 10.
