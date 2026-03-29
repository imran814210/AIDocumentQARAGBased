from langgraph.graph import StateGraph, END
from nodes import retriver_node,generate_node
from typing import TypedDict

class RAGState(TypedDict):
    question:str
    context:str
    answer:str

def build_graph():
    workflow=StateGraph(RAGState)
    workflow.add_node("retrieve",retriver_node)
    workflow.add_node("generate",generate_node)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve","generate")
    workflow.add_edge("generate",END)
    return workflow.compile()