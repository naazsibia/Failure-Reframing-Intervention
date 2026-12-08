# Measures

Unless noted, items were rated from 1 (*strongly disagree*) to 6 (*strongly agree*). The start-of-term survey also collected demographics, formal and informal prior programming experience (each on a 5-point scale), a rating of programming proficiency relative to peers, and intention to apply to the computer science major. The end-of-term survey was given before the final exam.

Timing: E = end of term (both years); S = start of term (2022 only, before the intervention). Items (α) gives the number of items analyzed and, for multi-item measures, Cronbach's α (2021 / 2022). Bracketed text replaces details that would identify the institution. Full item wording is in the survey files in `surveys/`.

| Measure | Example item or description | Scale | Timing | Items (α) |
|---|---|---|---|---|
| **Course performance** | | | | |
| Final course grade | From university records | 0–100 | – | – |
| Expected grade | Free-text grade students expected on the final exam (E) or in the course (S) | % | E, S | 1 |
| Perceived potential | "In your opinion, how much potential do you have to be successful in computer science in comparison to other students in [CS1]?" | 10–90% | E, S | 1 |
| **Intention to major** | | | | |
| Intention to major in CS | "I plan to apply to the Computer Science [program] at [the university]." | 1–6 | E | 1 |
| **Well-being** | | | | |
| Negative affect | How much of the time in the past 30 days students felt each of ten negative emotions (e.g., nervous, hopeless, frustrated); 2021 only | 0–5 | E | 10 (.92 / –) |
| Worry: not smart enough | "At university, I sometimes worry that I'm just not smart enough." | 1–6 / 1–7 | E | 1 |
| Worry: not enough talent | "Sometimes I think that I just don't have enough talent to do really well at university." | 1–6 / 1–7 | E | 1 |
| **Proposed mechanisms** | | | | |
| Self-efficacy | "I'm certain I can figure out how to do the most difficult classwork in computer science." | 1–6 | E, S | 4 (.91 / .91; S: .86) |
| Belonging | "I can totally 'be myself' in computer science." | 1–6 | E | 3 (.90 / .91) |
| Experience of mistakes and challenges | "I commonly experienced failure in [CS1]"; "The challenges and failures I have experienced in [CS1] had a negative effect on me" | 1–6 | E | 4 (.86 / .89) |

Notes:

- The two worry items were analyzed separately. In 2022 they used a 7-point scale with a *neither agree nor disagree* midpoint, so their means are not comparable across years.
- Expected grades were converted from free text to percentages (see `analysis/analysis_pipeline.py`). Answers with no interpretable number were excluded.
- The experience-of-mistakes scale had six items. Two positively worded items about the effect of challenges did not cohere with the others (six-item α = .52 in 2021 and .64 in 2022), so the remaining four were analyzed.
