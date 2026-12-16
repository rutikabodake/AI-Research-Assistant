
import io
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Research Assistant")
st.write("Upload research papers or resumes and ask questions using AI.")

MODEL_NAME = "openai/gpt-oss-20b"


# ---------------- PDF PROCESSING ----------------

@st.cache_data
def process_pdfs(files):
    chunks = []

    for file_name, file_bytes in files:
        reader = PdfReader(io.BytesIO(file_bytes))

        for page_no, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            for start in range(0, len(page_text), 1200):
                part = page_text[start:start + 1200]

                if part.strip():
                    chunks.append({
                        "text": part,
                        "page": page_no,
                        "file": file_name
                    })

    return chunks


# ---------------- GROQ AI FUNCTION ----------------

def get_ai_response(prompt):
    if "GROQ_API_KEY" not in st.secrets:
        st.error("Groq API key is missing. Please add it in Streamlit Secrets.")
        return None

    client = Groq(api_key=st.secrets["GROQ_API_KEY"])

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI research assistant. "
                    "Answer clearly using only the supplied document content. "
                    "Do not invent facts. If the answer is not in the documents, "
                    "say that it was not found. Mention the source file and page "
                    "number whenever possible."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        max_completion_tokens=700
    )

    return response.choices[0].message.content


# ---------------- PDF UPLOAD ----------------

uploaded_files = st.file_uploader(
    "Upload PDF research papers or resumes",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:

    file_data = [
        (file.name, file.getvalue())
        for file in uploaded_files
    ]

    with st.spinner("Reading your PDF files..."):
        chunks = process_pdfs(file_data)

    if not chunks:
        st.error(
            "No readable text found. Your PDF may contain scanned images."
        )
        st.stop()

    st.success(
        f"Successfully extracted text from {len(uploaded_files)} PDF file(s)!"
    )

    documents = [chunk["text"] for chunk in chunks]

    # ---------------- DOCUMENT PREVIEW ----------------

    st.subheader("📖 Document Preview")

    st.text_area(
        "Extracted PDF text",
        "\n".join(documents),
        height=250
    )

    # ---------------- SEARCH ----------------

    st.divider()
    st.subheader("🤖 Ask Your Research Assistant")

    question = st.text_input(
        "Enter your question:",
        placeholder="Example: What does this person study?"
    )

    if st.button("Get AI Answer", disabled=not question.strip()):

        with st.spinner("Searching documents and generating your answer..."):

            try:
                vectorizer = TfidfVectorizer(stop_words="english")
                vectors = vectorizer.fit_transform(documents)

                question_vector = vectorizer.transform([question])

                scores = cosine_similarity(
                    question_vector,
                    vectors
                )[0]

                # Always provide the best available chunks.
                # This avoids rejecting questions just because
                # their wording differs from the document.
                top_indices = scores.argsort()[-4:][::-1]

                context_parts = []

                for index in top_indices:
                    chunk = chunks[index]

                    context_parts.append(
                        f"Source file: {chunk['file']}\n"
                        f"Page: {chunk['page']}\n"
                        f"Content: {chunk['text']}"
                    )

                context = "\n\n".join(context_parts)

            except ValueError:
                context = "\n\n".join(
                    f"File: {chunk['file']}, "
                    f"Page: {chunk['page']}\n{chunk['text']}"
                    for chunk in chunks[:4]
                )

            try:
                answer = get_ai_response(
                    "Use the following document sections to answer "
                    "the question. The question may use different wording "
                    "from the document. Read the meaning carefully.\n\n"
                    f"DOCUMENT CONTENT:\n{context}\n\n"
                    f"QUESTION: {question}"
                )

                if answer:
                    st.subheader("💡 AI Answer")
                    st.write(answer)

            except Exception as error:
                st.error(f"AI Error: {error}")

    # ---------------- SUMMARY ----------------

    st.divider()
    st.subheader("📝 Research Summary")

    if st.button("Generate Summary"):

        with st.spinner("Creating your summary..."):

            full_text = "\n\n".join(documents)[:12000]

            try:
                summary = get_ai_response(
                    "Summarize the following document in simple English. "
                    "Organize the summary into these sections where relevant: "
                    "Objective, Education or Background, Methodology, "
                    "Important Findings, and Conclusion. "
                    "Only include information actually present in the document.\n\n"
                    + full_text
                )

                if summary:
                    st.write(summary)

                    st.download_button(
                        "Download Summary",
                        data=summary,
                        file_name="research_summary.txt",
                        mime="text/plain"
                    )

            except Exception as error:
                st.error(f"Summary Error: {error}")

else:
    st.info("Upload one or more PDF files to get started.")

    st.markdown(
        """
        ### Features
        - 📄 Upload multiple PDF documents
        - 🔍 Search document content
        - 🤖 Ask questions using AI
        - 📝 Generate document summaries
        - 📥 Download summaries
        """
    )
