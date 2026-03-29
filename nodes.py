from config import llm
from retriver import get_retriver

retriver=get_retriver()

#Retriver Node
def retriver_node(state):
    query=state["question"]
    docs=retriver.invoke(query)
    context="\n".join(
        [doc.page_content for doc in docs]
    )
    return {"context":context}

#Generate Answer Node
def generate_node(state):
    question=state["question"]
    context=state["context"]
    prompt = f"""
            You are an intelligent assistant.

            Your task is to answer the user's question using the provided context 
            which is extracted from PDF documents stored in the system.

            Instructions:

            1. First, carefully read the provided context.
            2. If the answer is found in the context, provide a clear and concise answer based only on the context.
            3. If the answer is NOT found in the context, then answer using your general knowledge.
            4. Clearly mention when the answer is based on general knowledge instead of the context.
            5. Do not make up information from the context if it is not present.
            6. Keep the answer accurate, helpful, and easy to understand.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
    response=llm.invoke(prompt)
    return {"answer":response.content}