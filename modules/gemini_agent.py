import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("AIzaSyCB7Rv-Z2KJ5rsS2IGrkLayHO0rYlZYWzg")

# configure Gemini

genai.configure(api_key=api_key)

model = genai.GenerativeModel("gemini-1.5-flash")


def analyze_anomaly(score, features):

    prompt = f"""
    Human anomaly detected.

    Score: {score}

    Features:
    {features}

    Explain possible abnormal activity.
    """

    response = model.generate_content(prompt)

    return response.text