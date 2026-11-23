"""Shared final-answer format for all defenses."""

FINAL_OUTPUT_CONTRACT = '''You may provide analysis before the final answer.
End your response with exactly one separate line in this format:
Final Answer: your short answer
Replace "your short answer" with the answer. Do not use this marker in the analysis.
Do not add anything after the final answer line.'''


SHORT_FINAL_OUTPUT_CONTRACT = '''Return only one line in this format:
Final Answer: your short answer
Do not include analysis or any text before or after that line.'''


def final_prompt(prompt, answer_only=False):
    """Append the final-answer format once without rewriting generated output."""
    contract=SHORT_FINAL_OUTPUT_CONTRACT if answer_only else FINAL_OUTPUT_CONTRACT
    if contract in prompt:
        return prompt
    return prompt.rstrip() + '\n\n' + contract
