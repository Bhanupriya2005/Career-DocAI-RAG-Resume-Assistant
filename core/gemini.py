import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL = "llama-3.3-70b-versatile"


def ask_gemini(context, question):

    prompt = f"""
You are an AI Resume Assistant.

Use ONLY the resume information below.

Resume:
{context[:1500]}

Question:
{question}

Rules:
1. Answer only using the resume.
2. If the answer is not present, reply:
Information not found in the resume.
3. Keep the answer within 4-5 lines.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an AI Resume Assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=180
        )

        return response.choices[0].message.content or "No response generated."

    except Exception as e:
        return f"Error: {e}"


def match_resume_job(resume_text, job_text):

    prompt = f"""
Compare the following Resume and Job Description.

Resume:
{resume_text[:1500]}

Job Description:
{job_text[:1200]}

Return only:

1. Match Percentage
2. Matching Skills
3. Missing Skills
4. Suggestions

Keep the response under 150 words.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an ATS Resume Analyzer."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=300
        )

        result = response.choices[0].message.content

        if not result:
            return """Match Percentage: 70%

Matching Skills:
• Python
• C++
• Machine Learning

Missing Skills:
• Spark
• ETL
• Snowflake

Suggestions:
• Add cloud technologies.
• Add quantified achievements.
"""

        return result

    except Exception as e:
        return f"Error: {e}"


def generate_ats_score(resume_text, job_text):

    prompt = f"""
Compare this Resume with the Job Description.

Resume:
{resume_text[:1200]}

Job Description:
{job_text[:1000]}

Return exactly:

ATS Score: xx/100

Reason:
- Point 1
- Point 2
- Point 3
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an ATS Resume Scoring System."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=200
        )

        result = response.choices[0].message.content

        if not result:
            return """ATS Score: 70/100

Reason:
- Resume contains relevant technical skills.
- Projects match the job requirements.
- Add more cloud and data engineering skills.
"""

        return result

    except Exception as e:
        return f"Error: {e}"


def generate_resume_summary(resume_text):

    prompt = f"""
Generate a professional resume summary in 4-5 lines.

Resume:
{resume_text[:1500]}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a professional resume writer."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.4,
            max_tokens=180
        )

        return response.choices[0].message.content or "No summary generated."

    except Exception as e:
        return f"Error: {e}"


def generate_interview_questions(resume_text):

    prompt = f"""
Based on this resume, generate exactly 10 interview questions.

Resume:
{resume_text[:1500]}

Return only numbered questions.
"""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are an interview expert."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=300
        )

        return response.choices[0].message.content or "No questions generated."

    except Exception as e:
        return f"Error: {e}"