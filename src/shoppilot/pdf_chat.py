"""Chat with a PDF, with follow-up questions: makes a sample product manual, loads it with PyPDFLoader,
splits it, searches it and answers with the conversation history.

Run:  setup/py.sh -m src.shoppilot.pdf_chat
The manual is invented for the demo. Any other PDF works: answer_pdf(path, questions, llm).
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.paths import ROOT
from src.shoppilot import rag

MANUAL = ROOT / "3-shoppilot" / "manuals" / "led-lantern-manual.pdf"
PAGES = [
    ("LED Garden Lantern - user manual (sample)",
     "The lantern runs on three AA batteries, which are not included. Open the base by turning it anticlockwise. "
     "Insert the batteries with the plus ends as marked. A fresh set lasts about 40 hours of light."),
    ("Using the timer",
     "Move the switch under the base to TIMER. The lantern then stays on for 6 hours and off for 18 hours, every day. "
     "Move the switch to ON for constant light, or OFF to save the batteries."),
    ("Care and safety",
     "The lantern is splash resistant but must not be put under water. Bring it indoors when the temperature drops below "
     "minus 5 degrees. Remove the batteries before storing it for more than a month. It is not a toy."),
]


def make_manual(path=MANUAL):
    from fpdf import FPDF
    pdf = FPDF()
    for title, body in PAGES:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.multi_cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 12)
        pdf.multi_cell(0, 8, body, new_x="LMARGIN", new_y="NEXT")
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))
    return path


def load_chunks(path):
    from langchain_community.document_loaders import PyPDFLoader
    pages = PyPDFLoader(str(path)).load()
    chunks = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60).split_documents(pages)
    for i, c in enumerate(chunks):
        c.metadata.update({"id": i, "doc": f"manual page {c.metadata.get('page', 0) + 1}"})
    return chunks


def answer_pdf(path, questions, llm):
    searcher = rag.VectorSearch(load_chunks(path))
    history, out = [], []
    for q in questions:
        a = rag.answer(q, llm, searcher=searcher, history=history, k=2)
        history += [HumanMessage(q), AIMessage(a["answer"])]
        out.append({"question": q, **a})
    return out


def main():
    from src.shoppilot.llm import get_model
    path = make_manual()
    for turn in answer_pdf(path, ["What batteries does the lantern need?", "How long do they last?",
                                  "And can I leave it out in the rain?"], get_model()):
        print(f"\nQ: {turn['question']}\n   (searched for: {turn['standalone_question']})\nA: {turn['answer']}  {turn['sources']}")


if __name__ == "__main__":
    main()
