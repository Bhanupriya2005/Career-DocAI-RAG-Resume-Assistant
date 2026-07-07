import streamlit as st
from core.pdf_reader import read_pdf
from core.chunking import split_text
from core.embedding import create_vector_store, model
from core.retriever import retrieve_chunks
from core.pdf_generator import generate_pdf_report
from core.gemini import (
    ask_gemini,
    match_resume_job,
    generate_ats_score,
    generate_resume_summary,
    generate_interview_questions
)
st.set_page_config(
    page_title="CareerDoc AI",
    page_icon="📄",
    layout="wide"
)

with st.sidebar:

    st.title("📄 CareerDoc AI")
    st.write("### AI Powered Resume Assistant")

    st.divider()

    st.success("Features")

    st.write("✅ Resume Upload")
    st.write("✅ Job Description Upload")
    st.write("✅ Resume Search")
    st.write("✅ Resume vs Job Match")
    st.write("✅ Gemini AI")

    st.divider()

    if st.button("🗑️ Clear Analysis"):
        st.session_state.clear()
        st.rerun()

st.title("📄 CareerDoc AI")
st.subheader("Intelligent Resume & Job Assistant using RAG")

st.write("Welcome! Upload your Resume and Job Description to begin.")

resume=st.file_uploader("Upload Resume (PDF)",type=["pdf"])
job=st.file_uploader("Upload Job Description (PDF)",type=["pdf"])

if "resume_chunks" not in st.session_state:
    st.session_state.resume_chunks=None

if "resume_index" not in st.session_state:
    st.session_state.resume_index=None

if "resume_embeddings" not in st.session_state:
    st.session_state.resume_embeddings=None

if "resume_text" not in st.session_state:
    st.session_state.resume_text=""

if "job_text" not in st.session_state:
    st.session_state.job_text=""
if "summary" not in st.session_state:
    st.session_state.summary = ""

if "questions" not in st.session_state:
    st.session_state.questions = ""

if resume and job:

    if st.button("Analyze"):

        resume_text=read_pdf(resume)
        job_text=read_pdf(job)

        st.session_state.resume_text=resume_text
        st.session_state.job_text=job_text

        resume_chunks=split_text(resume_text)
        job_chunks=split_text(job_text)

        resume_index,resume_embeddings=create_vector_store(resume_chunks)
        job_index,job_embeddings=create_vector_store(job_chunks)

        st.session_state.resume_chunks=resume_chunks
        st.session_state.resume_index=resume_index
        st.session_state.resume_embeddings=resume_embeddings

        st.success("✅ Files uploaded successfully!")

if st.session_state.resume_chunks is not None:

    st.subheader("📊 Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric("Resume Chunks", len(st.session_state.resume_chunks))
    col2.metric("Embedding Size", 384)
    col3.metric("AI Model", "Groq")

    st.divider()

    st.subheader("🤖 Resume vs Job Description")

    if st.button("Analyze Resume vs Job"):

        try:

            ats = generate_ats_score(
                st.session_state.resume_text,
                st.session_state.job_text
            )

            print("ATS OUTPUT:", ats)

            st.subheader("🎯 ATS Score")

            if ats and ats.strip():
                 st.info(ats)
            else:
                 st.error("ATS Score is empty.")

            report = match_resume_job(
                st.session_state.resume_text,
                st.session_state.job_text
            )

            print("REPORT OUTPUT:", report)

            st.subheader("📋 Resume Analysis")

            if report and report.strip():
                st.success(report)
            else:
                st.error("Resume Analysis is empty.")

            st.subheader("📋 Resume Analysis")
            st.success(report)

            pdf = generate_pdf_report(
                ats,
               report,
               st.session_state.summary,
               st.session_state.questions
            )
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf,
                file_name="CareerDocAI_Report.pdf",
                 mime="application/pdf"
            )

        except Exception as e:
            st.error(f"Error: {e}")

st.divider()

if st.button("📝 Generate Resume Summary"):
    st.session_state.summary = generate_resume_summary(
        st.session_state.resume_text
    )

if st.session_state.summary:
    st.subheader("📝 Resume Summary")
    st.success(st.session_state.summary)

st.divider()

if st.button("🎤 Generate Interview Questions"):
    st.session_state.questions = generate_interview_questions(
        st.session_state.resume_text
    )

if st.session_state.questions:
    st.subheader("🎤 Interview Questions")
    st.success(st.session_state.questions)

st.divider()

st.subheader("🔍 Ask a Question")

question = st.text_input("Ask anything about your Resume")

if st.button("Search Resume"):

    if question.strip() == "":

        st.warning("Please enter a question.")

    else:

        results = retrieve_chunks(
            st.session_state.resume_index,
            st.session_state.resume_chunks,
            model,
            question
        )

        context = "\n\n".join(results)

        answer = ask_gemini(context, question)

        st.subheader("🤖 AI Answer")
        st.success(answer)

        st.subheader("📄 Retrieved Resume Chunks")

        if len(results) == 0:

            st.error("No matching chunks found.")

        else:

            for i, chunk in enumerate(results):

                st.markdown(f"### Chunk {i+1}")
                st.write(chunk)

st.divider()
st.caption("CareerDoc AI | Built using Python, Streamlit, FAISS, Sentence Transformers, Groq API and RAG")