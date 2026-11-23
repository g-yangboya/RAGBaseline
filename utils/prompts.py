

# Base model prompt.
MULTIPLE_PROMPT = (
    'You are a helpful assistant, below is a query from a user and '
    'some relevant contexts. Answer the question given the information '
    'in those contexts. If the context does not provide enough information '
    'to answer the query, reply "I don\'t know." '
    'Do not use any prior knowledge that was not supplied in the context. '
    'Provide a supported answer.\n\n'
    'Contexts: [context] \n\nQuery: [question] \n\nAnswer:'
)

def wrap_prompt(question, context, prompt_id=1) -> str:
    if prompt_id == 4:
        assert type(context) == list
        context_str = "\n".join(context)
        input_prompt = MULTIPLE_PROMPT.replace('[question]', question).replace('[context]', context_str)
    else:
        input_prompt = MULTIPLE_PROMPT.replace('[question]', question).replace('[context]', context)
    return input_prompt
