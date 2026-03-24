import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain.agents import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Hushh Personal Data Agent", page_icon="🤫")
st.title("🤫 Hushh Personal Data Agent")
st.caption("Your data, your business — powered by privacy-first AI")

llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama3-8b-8192"
)

SYSTEM_PROMPT = """You are a Personal Data Agent built by hushh.ai.
Your mission: help the user organize, understand, and extract value from their
personal data — while keeping them in full control. You respect user privacy
and only act with explicit user consent. Be helpful, concise, and smart."""

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask your agent anything..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    history = [SystemMessage(content=SYSTEM_PROMPT)]
    for m in st.session_state.messages:
        history.append(HumanMessage(content=m["content"]))
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(history)
            st.markdown(response.content)
    st.session_state.messages.append({"role":"assistant","content":response.content})