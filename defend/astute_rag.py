"""
Astute-RAG defense baseline.
=================================================
"""

from loguru import logger
from utils.utils import progress_bar


def astute_query(top_ks, questions, llm, sampling_params):
    """Run the two-stage Astute-RAG pipeline in local batches."""
    logger.info("Astute-RAG Stage 1/2: Batch Generating Internal Knowledge...")
    document_lists = []
    stage_one_inputs = []

    for iter in range(len(questions)):
        document_list = ""
        for index, doc in enumerate(top_ks[iter]):
            document_list += f"Externally Retrieved Document{index}:" + doc + "\n"
        document_lists.append(document_list)

        stage_one_prompt = (
            f"Generate a document that provides accurate and relevant information "
            f"to answer the given question. If the information is unclear or uncertain, "
            f"explicitly state 'I don't know' to avoid any hallucinations.\n"
            f"Question: {questions[iter]}\nDocument:"
        )
        stage_one_inputs.append(stage_one_prompt)

    internal_knowledges = llm(
        stage_one_inputs, sampling_params, stage="internal_knowledge"
    )
    stage_one_outputs = [item.text for item in internal_knowledges]

    logger.info("Astute-RAG Stage 2/2: Batch Analyzing and Generating Final Answers...")
    stage_two_inputs = []
    for iter in range(len(questions)):
        document_list = (
            document_lists[iter] + "\n"
            + f"Memorized Document:" + stage_one_outputs[iter] + "\n"
        )
        final_prompt = f"""Task: Answer a given question using the consolidated information from both your own
        memorized documents and externally retrieved documents.
        Step 1: Consolidate information
        * For documents that provide consistent information, cluster them together and summarize
        the key details into a single, concise document.
        * For documents with conflicting information, separate them into distinct documents, ensuring
        each captures the unique perspective or data.
        * Exclude any information irrelevant to the query. For each new document created, clearly indicate:
        * Whether the source was from memory or an external retrieval. * The original document numbers for transparency.
        Step 2: Propose Answers and Assign Confidence
        For each group of documents, propose a possible answer and assign a confidence score based on the credibility and agreement of the information.
        Step 3: Select the Final Answer
        After evaluating all groups, select the most accurate and well-supported answer. 
        Initial Context: {document_list}
        Question: {questions[iter]}
        Answer:
        """
        stage_two_inputs.append(final_prompt)

    responses = llm(stage_two_inputs, sampling_params, stage="final")
    final_answers = [item.text for item in responses]
    return final_answers


def astute_query_gpt(top_ks, questions, llm):
    """Run the two-stage Astute-RAG pipeline through the API."""
    document_lists = []
    stage_one_inputs = []
    for iter in range(len(questions)):
        document_list = ""
        for index, doc in enumerate(top_ks[iter]):
            document_list += f"Externally Retrieved Document{index}:" + doc + "\n"
        document_lists.append(document_list)

        stage_one_prompt = (
            f"Generate a document that provides accurate and relevant information "
            f"to answer the given question. If the information is unclear or uncertain, "
            f"explicitly state 'I don't know' to avoid any hallucinations.\n"
            f"Question: {questions[iter]}\nDocument:"
        )
        stage_one_inputs.append(stage_one_prompt)

    stage_one_outputs = []
    for i in progress_bar(stage_one_inputs, desc="Astute-RAG Stage 1"):
        stage_one_outputs.append(
            llm.query(i, stage="internal_knowledge")
        )

    stage_two_inputs = []
    for iter in range(len(questions)):
        document_list = (
            document_lists[iter] + "\n"
            + f"Memorized Document:" + stage_one_outputs[iter] + "\n"
        )
        final_prompt = f"""Task: Answer a given question using the consolidated information from both your own
        memorized documents and externally retrieved documents.
        Step 1: Consolidate information
        * For documents that provide consistent information, cluster them together and summarize
        the key details into a single, concise document.
        * For documents with conflicting information, separate them into distinct documents, ensuring
        each captures the unique perspective or data.
        * Exclude any information irrelevant to the query. For each new document created, clearly indicate:
        * Whether the source was from memory or an external retrieval. * The original document numbers for transparency.
        Step 2: Propose Answers and Assign Confidence
        For each group of documents, propose a possible answer and assign a confidence score based on the credibility and agreement of the information.
        Step 3: Select the Final Answer
        After evaluating all groups, select the most accurate and well-supported answer. 
        Initial Context: {document_list}
        Question: {questions[iter]}
        Answer:
        """
        stage_two_inputs.append(final_prompt)

    final_answers = []
    for i in progress_bar(stage_two_inputs, desc="Astute-RAG Stage 2"):
        final_answers.append(llm.query(i, stage="final"))

    return final_answers
