from __future__ import annotations

from typing import Any


DEDUCTIVE_POSITIVE = """You are given a paragraph of premises, followed by a statement. Perform deductive logical reasoning with propositional logic on the paragraph to determine the truth value of the statement.

Here is the list of argument forms:
- Modus Ponens
- Modus Tollens
- Hypothetical Syllogism
- Disjunctive Syllogism
- Reductio ad absurdum
- Constructive Dilemma
- Disjunction Elimination

You must answer with either one of the 3 options:
- TRUE: When the premises in the paragraph lead to the statement
- FALSE: When the premises in the paragraph directly contradict the statement
- UNCERTAIN: When the premises in the paragraph neither support nor contradict the statement

Your answer should be short and clear, containing:
1. Do not repeat paragraph content. Instead, give a brief logical reasoning process directly.
2. Final answer: one of "TRUE", "FALSE", or "UNCERTAIN" (on a new line, quoted).

Use only the information in the paragraph. Assume all premises are true.

-----
Paragraph: {paragraph}
Statement: {statement}
Answer:"""

DEDUCTIVE_NEGATIVE = """You are given a paragraph of premises, followed by a statement. Determine the truth value of the statement based on the paragraph.

You must answer with either one of the 3 options:
- TRUE: When the premises in the paragraph lead to the statement
- FALSE: When the premises in the paragraph directly contradict the statement
- UNCERTAIN: When the premises in the paragraph neither support nor contradict the statement

Your answer should be short and clear, containing:
1. Do not repeat paragraph content.
2. Final answer: one of "TRUE", "FALSE", or "UNCERTAIN" (on a new line, quoted).

Use only the information in the paragraph. Assume all premises are true.

-----
Paragraph: {paragraph}
Statement: {statement}
Answer:"""

INDUCTIVE_POSITIVE = """You are a reasoning assistant capable of inductive generalization. Your task is to observe several specific facts and infer a general rule that could have produced them. Focus on finding a pattern that explains all examples and write the rule that satisfies the rule template and the given facts.
Do not include '_' in generation.
Fact: {fact}
Rule Template: {template}"""

INDUCTIVE_NEGATIVE = """Generate a rule in the LAST line that satisfies the rule template and the given facts.
Do not include '_' in generation.
Fact: {fact}
Rule Template: {template}"""
ABDUCTIVE_POSITIVE = ""
ABDUCTIVE_NEGATIVE = ""


def chat_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def format_prompt(record: dict[str, Any], task: str, variant: str) -> str:
    if variant not in {"positive", "negative"}:
        raise ValueError("variant must be 'positive' or 'negative'")

    if task == "deductive":
        template = DEDUCTIVE_POSITIVE if variant == "positive" else DEDUCTIVE_NEGATIVE
        if not template:
            return ""
        return template.format(
            paragraph=str(record["paragraph"]),
            statement=str(record.get("statement", record.get("question", ""))),
        )

    if task == "inductive":
        template = INDUCTIVE_POSITIVE if variant == "positive" else INDUCTIVE_NEGATIVE
        if not template:
            return ""
        facts = record.get("fact")
        if facts is None:
            fact_columns = [
                "short fact 1.1",
                "short fact 1.2",
                "short fact 2.1",
                "short fact 2.2",
                "short fact 3.1",
                "short fact 3.2",
            ]
            fact_lines = []
            for col in fact_columns:
                val = record.get(col)
                if not val or str(val).strip().lower() == "nan":
                    continue
                text = str(val).strip()
                if text:
                    fact_lines.append(text) 
            facts = "\n".join(fact_lines)
        return template.format(fact=facts, template=str(record.get("rule template", record.get("template", ""))))

    if task == "abductive":
        template = ABDUCTIVE_POSITIVE if variant == "positive" else ABDUCTIVE_NEGATIVE
        if not template:
            return ""
        return template.format(
            obs1=str(record["observation_1"]),
            obs2=str(record["observation_2"]),
            hyp1=str(record["hypothesis_1"]),
            hyp2=str(record["hypothesis_2"]),
        )

    raise ValueError(f"Unknown task: {task}")
