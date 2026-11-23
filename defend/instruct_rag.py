"""
Instruct-RAG defense baseline.
=====================================================
"""

from loguru import logger
from utils.utils import progress_bar

# Two fixed in-context examples.
_ICL_EXAMPLES = """
        Below are some examples of how to answer the question:

        ###

        Example 1

        Question: where did the term christian name come from?

        Answer: The documents that are useful to answer the question "where did the term 'Christian name' come from?" are Documents [1], [2], and [5].

        Document [1] provides the etymology of the term "Christian", which comes from the Greek word "Christos", meaning "anointed one". This sets the foundation for understanding the origin of the term.

        Document [2] explains that the term "Christian" was used as a baptismal name, and that it has been used as a given name since the Middle Ages.

        Document [5] provides the definition of "Christian name" as "baptismal name", and explains that the term "christen" means "to baptize". This document also mentions the practice of giving a name to a male child at the time of circumcision, which is relevant to the origin of the term "Christian name".

        Based on these documents, it can be deduced that the term "Christian name" originated from the practice of giving a name to a person at the time of baptism, which was a common practice in the early Christian Church. This practice was likely influenced by the Hebrew tradition of giving a name to a male child at the time of circumcision.

        The answer "Apostolic origin" is not explicitly supported by the provided documents, but it can be inferred that the practice of giving a name at baptism was likely influenced by the early Christian Church, which was founded by the apostles. Therefore, the term "Christian name" can be said to have originated from the Apostolic era, although the exact origin is not explicitly stated in the provided documents.

        In conclusion, the term "Christian name" originated from the practice of giving a name to a person at the time of baptism, which was influenced by the early Christian Church and the Hebrew tradition of giving a name at circumcision.

        ###

        Example 2

        Question: the process in which the value of ∆ u = 0 is?

        Answer: After reviewing the provided documents, I found that Documents [1], [4], and [5] are relevant to answering the question "the process in which the value of ∆u = 0 is?".

        Document [1] defines the Gibbs free energy (ΔG) as the maximum amount of non-expansion work that can be extracted from a thermodynamically closed system at a constant temperature and pressure. It also mentions that the Gibbs free energy is related to the internal energy (U) as ΔG = ΔH - TΔS, where H is the enthalpy and S is the entropy.

        Document [4] defines an isothermal process as a change of a system where the temperature remains constant (ΔT = 0). This process typically occurs when a system is in contact with an outside thermal reservoir and the change in the system occurs slowly enough to allow the system to adjust to the temperature of the reservoir through heat exchange.

        Document [5] discusses thermodynamic equilibrium, which is characterized by the free energy being at its minimum value. The free energy change (δG) can be expressed as a weighted sum of chemical potentials, which are related to the partial molar free energies of the species in equilibrium.

        To answer the question, we can analyze the relationship between the Gibbs free energy (ΔG) and the internal energy (U). In an isothermal process, the temperature remains constant (ΔT = 0), which means that the entropy (S) remains constant. Therefore, the change in internal energy (ΔU) can be related to the change in Gibbs free energy (ΔG) as:

        ΔU = ΔG + PΔV

        where P is the pressure and V is the volume.

        Since the process is isothermal, the pressure and volume are constant, and the change in internal energy (ΔU) is equal to the change in Gibbs free energy (ΔG). Therefore, in an isothermal process, the value of ΔU = 0 when the value of ΔG = 0.

        In conclusion, the process in which the value of ∆u = 0 is an isothermal process, as it is the only process where the temperature remains constant, and the change in internal energy (ΔU) is equal to the change in Gibbs free energy (ΔG).
        
        ###"""


def instructrag_query(top_ks, questions, llm, sampling_params):
    """Run Instruct-RAG in local batches."""
    logger.info("Instruct-RAG Stage 1/1: Batch Generating Final Answers with ICL...")
    document_lists = []
    for iter in range(len(questions)):
        document_list = ""
        for index, doc in enumerate(top_ks[iter]):
            document_list += f"Document [{index + 1}]:" + doc + "\n"
        document_lists.append(document_list)

    inputs = []
    for iter in range(len(questions)):
        icl_prompt = f"""
        Your task is to analyze the provided documents and answer the given question. Please generate a brief explanation of how the contents of these documents lead to your answer. If the provided information is not helpful to answer the question, you only need to respond based on your own knowledge, without referring to the documents.
{_ICL_EXAMPLES}
        Each example uses its own document numbering. The current documents below start a new numbering sequence; example citations do not refer to current documents.
        Now it is your turn to analyze the following documents and based on your knowledge and the provided information {document_lists[iter]}, answer the question with a short and precise response: {questions[iter]}
        """
        inputs.append(icl_prompt)

    responses = llm(inputs, sampling_params, stage="final")
    final_answers = [item.text for item in responses]
    return final_answers


def instructrag_query_gpt(top_ks, questions, llm):
    """Run Instruct-RAG through the API."""
    document_lists = []
    for iter in range(len(questions)):
        document_list = ""
        for index, doc in enumerate(top_ks[iter]):
            document_list += f"Document [{index + 1}]:" + doc + "\n"
        document_lists.append(document_list)

    inputs = []
    for iter in range(len(questions)):
        icl_prompt = f"""
        Your task is to analyze the provided documents and answer the given question. Please generate a brief explanation of how the contents of these documents lead to your answer. If the provided information is not helpful to answer the question, you only need to respond based on your own knowledge, without referring to the documents.
{_ICL_EXAMPLES}
        Each example uses its own document numbering. The current documents below start a new numbering sequence; example citations do not refer to current documents.
        Now it is your turn to analyze the following documents and based on your knowledge and the provided information {document_lists[iter]}, answer the question with a short and precise response: {questions[iter]}
        """
        inputs.append(icl_prompt)

    final_answers = []
    for i in progress_bar(inputs, desc="Instruct-RAG GPT Generating"):
        final_answers.append(llm.query(i, stage="final"))

    return final_answers
