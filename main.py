

import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

## Langsmith Tracking
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Simple Q&A Chatbot With Groq"

## Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the user queries"),
        ("user", "Question:{question}")
    ]
)

def generate_response(question, model_name, temperature, max_tokens, api_key):
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens
    )
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({'question': question})
    return answer

## Title of the app
st.title("AI Buddy")

## Sidebar for API Key
st.sidebar.header("Configuration")

# Try to get API key from .env file first
groq_api_key = os.getenv("GROQ_API_KEY")

# If not found, ask user to input it
if not groq_api_key:
    groq_api_key = st.sidebar.text_input("Enter your Groq API Key:", type="password")
    if groq_api_key:
        st.sidebar.success("API Key loaded!")
    else:
        st.sidebar.warning("Please enter your Groq API Key to continue")
else:
    st.sidebar.success("API Key loaded from environment!")

## Select the Groq model
llm = st.sidebar.selectbox("Select Groq Model", [
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama-3.1-8b-instant",
    "mixtral-8x7b-32768",
    "gemma2-9b-it"
])

## Adjust response parameters
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=1000, value=150)

## Main interface for user input
st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if user_input:
    if groq_api_key:
        try:
            response = generate_response(user_input, llm, temperature, max_tokens, groq_api_key)
            st.write(response)
        except Exception as e:
            st.error(f"Error: {str(e)}")
    else:
        st.warning("Please enter your Groq API Key in the sidebar")
else:
    st.write("Please provide the user input")
