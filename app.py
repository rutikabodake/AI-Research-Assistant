
import streamlit as st
import io
from groq import Groq
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Research Assistant")
st.write("Upload research papers and ask questions using AI.")


@st.cache_data
def process_pdfs(files):
    chunks = []

    for file_name, file_bytes in files:
        reader = PdfReader(io.BytesIO(file_bytes))

        for page_no, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""

            for i in range(0, len(text), 1200):
                part = text[i:i + 1200]

                if part.strip():
                    chunks.append({
                        "text": part,
                        "page": page_no,
                        "file": file_name
                    })

    return chunks


files = st.file_uploader(
    "Upload research papers",
    type=["pdf"],
    accept_multiple_files=True
)

if files:
    file_data = [(f.name, f.getvalue()) for f in files]
    chunks = process_pdfs(file_data)

    if not chunks:
        st.error("No readable text found in PDFs.")
        st.stop()

    st.success(f"{len(files)} PDF(s) uploaded successfully!")

    documents = [c["text"] for c in chunks]

    st.subheader("📖 Research Paper Preview")

    st.text_area(
        "Extracted text",
        "\n".join(documents),
        height=200
    )

    try:
        vectorizer = TfidfVectorizer(stop_words="english")
        vectors = vectorizer.fit_transform(documents)

    except ValueError:
        st.error("Not enough readable text to search.")
        st.stop()

    st.divider()
    st.subheader("🤖 Ask Your Research Assistant")

    question = st.text_input("Enter your question:")

    if st.button("Get AI Answer", disabled=not question.strip()):
        with st.spinner("AI is thinking..."):
            q_vector = vectorizer.transform([question])
            scores = cosine_similarity(q_vector, vectors)[0]
            top = scores.argsort()[-2:][::-1]

            context = "\n".join(
                f"File: {chunks[i]['file']}, Page: {chunks[i]['page']}\n"
                f"{chunks[i]['text']}"
                for i in top if scores[i] > 0
            )

            if not context:
                st.warning("No relevant information found in the papers.")

            else:
                try:
                    client = Groq(
                        api_key=st.secrets["GROQ_API_KEY"]
                    )

                    response = client.chat.completions.create(
                        model="llama-3.3-70b-versatile",
                        messages=[
                            {
                                "role": "system",
                                "content": (
                                    "Answer using only the research paper content. "
                                    "Mention the file name and page number. "
                                    "If the answer is unavailable, say so."
                                )
                            },
                            {
                                "role": "user",
                                "content": (
                                    context + "\n\nQuestion: " + question
                                )
                            }
                        ],
                        max_completion_tokens=400
                    )

                    st.subheader("💡 AI Answer")
                    st.write(response.choices[0].message.content)

                except Exception as e:
                    st.error(f"AI Error: {e}")

    st.divider()
    st.subheader("📝 Research Summary")

    if st.button("Generate Summary"):
        with st.spinner("Creating summary..."):
            text = "\n".join(documents)[:6000]

            try:
                client = Groq(
                    api_key=st.secrets["GROQ_API_KEY"]
                )

                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {
                            "role": "user",
                            "content": (
                                "Summarize the objective, methodology, findings "
                                "and conclusion in simple English:\n\n" + text
                            )
                        }
                    ],
                    max_completion_tokens=500
                )

                summary = response.choices[0].message.content

                st.write(summary)

                st.download_button(
                    "Download Summary",
                    data=summary,
                    file_name="research_summary.txt",
                    mime="text/plain"
                )

            except Exception as e:
                st.error(f"Summary Error: {e}")

else:
    st.info("Upload one or more research papers to begin.")
