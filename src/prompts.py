"""Prompt templates for clause extraction and summarization.

Design notes
------------
- We ask the model to return strict JSON so downstream parsing is reliable.
- Clause extraction uses an extractive instruction ("quote verbatim") to keep
  the model faithful to the source and reduce hallucination.
- A few-shot example (bonus item) is included to anchor the output format and
  teach the "Not specified" behaviour when a clause is absent.
"""
from __future__ import annotations

# System prompt shared by extraction calls.
EXTRACTION_SYSTEM = (
    "You are a meticulous legal analyst. You extract clauses from contracts "
    "exactly as written. You never invent text. If a clause type is not present "
    'in the provided text, you return "Not specified" for that field. '
    "You always respond with valid JSON and nothing else."
)

# Few-shot example teaching format + the "Not specified" fallback.
_FEW_SHOT = """\
Example input contract text:
\"\"\"
This Agreement may be terminated by either party upon thirty (30) days written
notice. The Receiving Party shall keep all Confidential Information secret and
shall not disclose it to any third party.
\"\"\"

Example JSON output:
{
  "termination_clause": "This Agreement may be terminated by either party upon thirty (30) days written notice.",
  "confidentiality_clause": "The Receiving Party shall keep all Confidential Information secret and shall not disclose it to any third party.",
  "liability_clause": "Not specified"
}"""


def build_extraction_prompt(contract_text: str, use_few_shot: bool = True) -> str:
    """Prompt asking the model to extract the three target clause types."""
    few_shot = f"\n{_FEW_SHOT}\n" if use_few_shot else ""
    return f"""\
Extract the following clause types from the contract text below. Quote the
relevant language verbatim from the text. If a clause type does not appear,
use the string "Not specified".

Target clauses:
1. termination_clause  - conditions/notice under which the agreement can end.
2. confidentiality_clause - obligations to keep information secret / non-disclosure.
3. liability_clause - limitation of liability, indemnification, damages caps.
{few_shot}
Return ONLY a JSON object with exactly these keys:
"termination_clause", "confidentiality_clause", "liability_clause".

Contract text:
\"\"\"
{contract_text}
\"\"\""""


def build_merge_prompt(partial_results: str) -> str:
    """Combine per-chunk extraction results from a long contract into one set."""
    return f"""\
You extracted clauses from several chunks of the SAME contract. Below is a JSON
array of partial results. Merge them into a single JSON object per clause type.
For each clause type, keep the most complete, relevant quoted text. If every
chunk said "Not specified", the merged value is "Not specified". Do not invent
text.

Return ONLY a JSON object with keys:
"termination_clause", "confidentiality_clause", "liability_clause".

Partial results:
{partial_results}"""


SUMMARY_SYSTEM = (
    "You are a legal analyst who writes clear, concise contract summaries for "
    "business stakeholders. You are accurate and never invent facts."
)


def build_summary_prompt(contract_text: str) -> str:
    """Prompt for a 100-150 word structured summary."""
    return f"""\
Write a concise summary of the contract below in 100-150 words. The summary
must cover:
- Purpose of the agreement.
- Key obligations of each party.
- Notable risks or penalties.

Write in plain prose (no headings, no bullet points). Stay within 100-150 words.

Contract text:
\"\"\"
{contract_text}
\"\"\""""


def build_map_summary_prompt(chunk_text: str) -> str:
    """Summarize one chunk of a long contract (map step of map-reduce)."""
    return f"""\
Summarize the key points of this section of a contract in 2-4 sentences,
focusing on purpose, obligations, and any risks or penalties.

Section text:
\"\"\"
{chunk_text}
\"\"\""""


def build_reduce_summary_prompt(chunk_summaries: str) -> str:
    """Combine chunk summaries into the final 100-150 word summary (reduce step)."""
    return f"""\
Below are summaries of consecutive sections of a single contract. Combine them
into one concise summary of 100-150 words covering:
- Purpose of the agreement.
- Key obligations of each party.
- Notable risks or penalties.

Write in plain prose (no headings, no bullet points). Stay within 100-150 words.

Section summaries:
{chunk_summaries}"""
