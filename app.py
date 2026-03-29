import streamlit as st 
from ingest import ingest_pdf
from graph import build_graph

graph=build_graph()

st.title("AI Document Q&A System")

#Upload PDF
upload_file=st.file_uploader(
    "Upload PDF",
    type="pdf"
)

if upload_file:
    file_path=f"data/{upload_file.name}"
    with open(file_path,"wb") as f:
        f.write(upload_file.read())
    st.success(
        ingest_pdf(file_path)
    )

#Ask question
question=st.text_input(
    "Ask a question from the document"
)

if question:
    result=graph.invoke(
        {
            "question":question
        }
    )
    st.write("Answer:")
    st.write(result["answer"])